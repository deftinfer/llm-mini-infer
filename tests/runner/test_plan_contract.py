"""The CUDA runners' plan contract on CPU (`sched.plan`; the tiny checkpoints, fp32), as one table over both runners:
plans that break it raise PlanError, plans that reuse a slot pass, and the mirror check sees device tables that
disagree. Each family's runner is configured once and reset between cases.

A row's id is `{family}-{case}`: `qwen` for the Qwen runner (`runner.cuda.runner.CudaRunner`), `gemma` for Gemma 4's
(`runner.cuda.gemma.GemmaRunner`). The `qwen-` rows' cases were tests/runner/test_cuda_runner.py's and the `gemma-`
rows' tests/models/test_gemma4_runner.py's, under the same case names; that file's untitled
`test_drafts_without_mtp_raise` is `drafts-without-mtp` and `test_plan_violations_raise` is
`device-input-before-sample` and `pos0-not-seq-len`. A check both runners make (`runner.cuda.plan_checks`) has a
shared row, the same plan and message for each family; a family's own checks (Qwen's state slots, Gemma 4's two kinds
of page) have its rows only."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from llm_mini_infer.runner.base import PlanError
from llm_mini_infer.runner.cuda.step import check_mirror
from llm_mini_infer.sched.plan import ADMIT_LOGPROBS, LOGPROBS, MASKED, PRECISE, SAMPLE, STATE_ZERO, PlanBuilder

from ..support import tiny_gemma, tiny_qwen
from ..support.mtp_common import seq
from ..support.token_ids import ids

GREEDY = (0.0, 1.0, 0, 0.0, 1)
W = 8  # the tiny Gemma 4's window
TOKENS = np.arange(5, dtype=np.int32)


class Family:
    """One family's runner, configured once (4 slots, a budget of 64 tokens), and its plans' helpers; without
    `grammar` its steps are fused."""

    def __init__(self, name: str, path, grammar: bool = True) -> None:
        self.name = name
        if name == "qwen":
            self.pc = tiny_qwen.pools(max_num_seqs=4, budget=64)
            self.r = tiny_qwen.cpu_runner(tiny_qwen.make_tiny_model(path, seed=1), self.pc, grammar=grammar)
        else:
            self.pc = tiny_gemma.gemma_pools(budget=64, page_size=4)
            self.r = tiny_gemma.gemma_cpu_runner(tiny_gemma.make_tiny_gemma(path, window=W), self.pc, grammar=grammar)

    def reset(self):
        self.r.logits_hook = None
        self.r.reset()
        return self.r

    def builder(self) -> PlanBuilder:
        pc = self.pc
        if self.name == "qwen":
            return PlanBuilder(pc.max_num_seqs, pc.max_num_batched_tokens, pc.page_size)
        return PlanBuilder(pc.max_num_seqs, pc.max_num_batched_tokens, pc.page_size, pc.max_model_len, 0, W,
                           pc.window_page_size)

    def admit(self, b: PlanBuilder, slot: int, page: int, seq_len: int = 0, flags: int = 0) -> None:
        """ADMIT `slot` (its own state slot) with pages from `page`: two for Qwen; for Gemma 4 full page `page` and
        window pages `page` + 1 and + 2 (one arena: distinct ids across slots)."""
        b.add_admit(slot, slot, seq_len, *GREEDY, flags=flags)
        if self.name == "qwen":
            b.add_pages(slot, 0, [page, page + 1])
        else:
            b.add_pages(slot, 0, [page])
            b.add_wpages(slot, 0, [page + 1, page + 2])

    def run_one_step(self) -> None:
        """A step that samples slot 1 and admits slot 2 mid-prompt."""
        if self.name == "qwen":
            tiny_qwen.Driver(self.r, self.pc).run([tiny_qwen.Step(
                rows=[tiny_qwen.Row(1, seq(20), 0), tiny_qwen.Row(2, seq(30, 1)[:10], 0, sample=False)],
                admit=[(1, 1, GREEDY), (2, 2, GREEDY)])])
        else:
            tiny_gemma.GDriver(self.r, self.pc, window=W).run([dict(rows=[(1, ids(20, 5), 0, True),
                                                                          (2, ids(10, 6), 0, False)],
                                                                    admit=[(1, GREEDY), (2, GREEDY)])])


@pytest.fixture(scope="module")
def built() -> dict[str, Family]:
    return {}


@pytest.fixture
def family(request, built, tmp_path_factory) -> Family:
    """The row's family (`request.param`; "qwen:fused", its runner without grammar masks), its runner built once for
    the module."""
    name, _, mode = request.param.partition(":")
    if request.param not in built:
        built[request.param] = Family(name, tmp_path_factory.mktemp(name), grammar=mode != "fused")
    return built[request.param]


def row(b: PlanBuilder, slot: int, flags: int = STATE_ZERO | SAMPLE, pos0: int = 0, tokens=TOKENS) -> None:
    b.add_explicit_row(slot, np.asarray(tokens, np.int32), pos0, flags)


def then(**fields) -> Callable:
    """A build's return value: set these fields of the finished plan (a plan the builder cannot make)."""
    def fix(plan) -> None:
        for name, value in fields.items():
            setattr(plan, name, value)
    return fix


def launch(f: Family, builds: list[Callable], masks: int = 0, internal: bool = False) -> None:
    """One plan per function in `builds`, in the engine's call order (launch N+1, wait N, sample N+1); the last step
    samples with `masks` grammar masks. `internal`: the runner's own profile, warm-up or capture plan."""
    r, b = f.reset(), f.builder()
    prev = None
    for step, build in enumerate(builds, 1):
        b.begin()
        fix = build(b)
        plan = b.finish(step)
        if callable(fix):
            fix(plan)
        h = r.launch_forward(plan, _internal=internal)
        if prev is not None:
            r.wait(prev)
        r.launch_sample(h, masks if step == len(builds) else 0)
        prev = h
    if prev is not None:
        r.wait(prev)


def both(case: str, builds: Callable, match: str, fused: bool = False, **kw) -> list:
    """A shared row: `builds(f)`, the plans for family `f`, raise `match` on either runner (`fused`: built without
    grammar masks)."""
    return [pytest.param(f"{name}:fused" if fused else name, builds, match, kw, id=f"{name}-{case}")
            for name in ("qwen", "gemma")]


def only(name: str, case: str, builds: Callable, match: str, **kw):
    return pytest.param(name, builds, match, kw, id=f"{name}-{case}")


RAISE = [
    # SCHED rows. `seen[slots] += 1` counted a repeated index once, so the old check never saw a slot twice
    *both("sched-slot-twice", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1), row(b, 1))],
          "a slot appears twice in SCHED"),
    *both("sched-slot-not-admitted", lambda f: [lambda b: row(b, 2)],
          r"^step \d+: SCHED rows for slots that are not admitted: \[2\]$"),
    *both("query-token-budget", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, tokens=[]))],
          r"^step \d+: 0 query tokens \(budget 64\)$"),
    *both("positions-past-max-model-len",
          lambda f: [lambda b: (f.admit(b, 1, 1, seq_len=1020), row(b, 1, SAMPLE, 1020))],
          r"^step \d+: positions beyond max_model_len 1024$"),
    *both("device-input-before-sample", lambda f: [lambda b: (f.admit(b, 1, 1),
                                                              b.add_device_rows(np.array([1], np.int32)))],
          "device input before a SAMPLE"),
    *both("pos0-not-seq-len", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, SAMPLE, 3))], "pos0"),
    *both("state-zero-off-position-0", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, SAMPLE))],
          r"^step \d+: STATE_ZERO must be set exactly on the chunk at position 0$"),
    *both("explicit-tokens-out-of-range",
          lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1), then(sched_tok_off=np.array([1], np.int32)))[-1]],
          r"^step \d+: explicit tokens out of range$"),
    *both("token-out-of-vocabulary", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, tokens=[1, 2, 3, 4, 600]))],
          r"^step \d+: token out of vocabulary$"),
    *both("precise-without-block-fp8",
          lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, STATE_ZERO | SAMPLE | PRECISE))],
          r"^step \d+: PRECISE rows, but this runner computes none \(no block-FP8 projections, or "
          r"runner\.cuda\.fp8_cold_prefill fp8\)$"),
    *both("masked-without-sample", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, STATE_ZERO | MASKED))],
          r"^step \d+: MASKED on a row without SAMPLE$"),
    *both("logprobs-off", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, STATE_ZERO | SAMPLE | LOGPROBS))],
          r"^step \d+: LOGPROBS rows, but this runner was built without logprobs$"),
    # FREE, ADMIT, PAGES, KV_COPY and STATE_COPY
    *both("free-twice", lambda f: [lambda b: f.admit(b, 1, 1), lambda b: (b.add_free(1), b.add_free(1))],
          r"a slot appears twice in FREE: \[1, 1\]"),
    *both("admit-twice", lambda f: [lambda b: (f.admit(b, 1, 1), b.add_admit(1, 2, 0, *GREEDY))],
          r"a slot appears twice in ADMIT: \[1, 1\]"),
    *both("free-not-admitted", lambda f: [lambda b: b.add_free(2)],
          r"^step \d+: FREE of a slot that is not admitted: \[2\]$"),
    *both("admit-into-a-slot-in-use", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)), lambda b: f.admit(b, 1, 9)],
          r"^step \d+: ADMIT into a slot in use: \[1\]$"),
    *both("admit-seq-len-past-max-model-len", lambda f: [lambda b: b.add_admit(1, 1, 1024, *GREEDY)],
          r"^step \d+: ADMIT with seq_len \[1024\]$"),
    *both("admit-logprobs-off", lambda f: [lambda b: f.admit(b, 1, 1, flags=ADMIT_LOGPROBS)],
          r"^step \d+: ADMIT_LOGPROBS, but this runner was built without logprobs$"),
    *both("kv-copy-of-the-null-page", lambda f: [lambda b: (f.admit(b, 1, 1), b.add_kv_copy(0, 5))],
          r"^step \d+: KV_COPY page out of range$"),
    # slot -1 wrapped to the last slot (4), whose page table took the entry
    only("qwen", "pages-slot-minus-1",
         lambda f: [lambda b: (f.admit(b, 1, 1), b.add_admit(4, 2, 0, *GREEDY), b.add_pages(4, 0, [3, 4]),
                               b.add_pages(-1, 1, [5]))],
         "PAGES out of range or for a slot that is not admitted"),
    only("qwen", "pages-slot-past-max", lambda f: [lambda b: (f.admit(b, 1, 1), b.add_pages(5, 0, [5]))],
         "PAGES out of range or for a slot that is not admitted"),
    only("qwen", "pages-entry-twice",
         lambda f: [lambda b: (f.admit(b, 1, 1), b.add_pages(1, 0, [4]))],
         r"a \(slot, page index\) pair appears twice in PAGES"),
    only("qwen", "admit-state-slot-in-use",
         lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)), lambda b: b.add_admit(2, 1, 0, *GREEDY)],
         r"^step \d+: ADMIT with a state slot in use: \[1\]$"),
    only("qwen", "admit-state-slot-twice",
         lambda f: [lambda b: (b.add_admit(1, 1, 0, *GREEDY), b.add_admit(2, 1, 0, *GREEDY))],
         r"^step \d+: ADMIT with a state slot in use: \[1, 1\]$"),
    only("qwen", "state-copy-destination-twice", lambda f: [lambda b: (b.add_state_copy(1, 3), b.add_state_copy(2, 3))],
         r"two STATE_COPYs into one slot: \[3, 3\]"),
    only("qwen", "spans-refused", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1), b.add_span(0, 0, 5))],
         r"SPANS, but this model's image spans are causal"),
    only("gemma", "full-pages-slot-minus-1",
         lambda f: [lambda b: (f.admit(b, 1, 1), f.admit(b, 4, 4), b.add_pages(-1, 1, [7]))],
         "full PAGES out of range or for a slot that is not admitted"),
    only("gemma", "full-pages-slot-past-max", lambda f: [lambda b: (f.admit(b, 1, 1), b.add_pages(5, 0, [7]))],
         "full PAGES out of range or for a slot that is not admitted"),
    only("gemma", "full-pages-entry-twice",
         lambda f: [lambda b: (f.admit(b, 1, 1), b.add_pages(1, 0, [4]))],
         r"a \(slot, page index\) pair appears twice in full PAGES"),
    only("gemma", "window-pages-slot-minus-1",
         lambda f: [lambda b: (f.admit(b, 1, 1), f.admit(b, 4, 4), b.add_wpages(-1, 2, [7]))],
         "window PAGES out of range or for a slot that is not admitted"),
    only("gemma", "window-pages-slot-past-max", lambda f: [lambda b: (f.admit(b, 1, 1), b.add_wpages(5, 0, [7]))],
         "window PAGES out of range or for a slot that is not admitted"),
    only("gemma", "window-pages-entry-twice",
         lambda f: [lambda b: (f.admit(b, 1, 1), b.add_wpages(1, 0, [4]))],
         r"a \(slot, page index\) pair appears twice in window PAGES"),
    # The launches: drafts to verify, and the grammar masks a step takes: none for a fused step (a runner without
    # them); one per sample token of its MASKED rows for a split one (every step with rows on a runner with them)
    *both("drafts-without-mtp",
          lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1), then(sched_n_draft=np.array([1], np.int32)))[-1]],
          "MTP is off"),
    *both("masks-without-masked-rows", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1))],
          r"^step \d+: 1 masks for a step without MASKED rows$", fused=True, masks=1),
    *both("masks-for-a-split-step-without-masked-rows", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1))],
          r"^step \d+: 1 masks for MASKED rows that draw 0$", masks=1),
    *both("masks-for-masked-rows", lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1, STATE_ZERO | SAMPLE | MASKED))],
          r"^step \d+: 2 masks for MASKED rows that draw 1$", masks=2),
]


@pytest.mark.parametrize(("family", "builds", "match", "kw"), RAISE, indirect=["family"])
def test_plans_that_break_the_contract_raise(family, builds, match, kw) -> None:
    """Each plan breaks one rule of the contract and raises PlanError with its message: a slot twice in SCHED, FREE
    or ADMIT, PAGES of a slot outside 1..max_num_seqs, and the rest of the checks both runners make, each on either
    runner with the same message."""
    with pytest.raises(PlanError, match=match):
        launch(family, builds(family), **kw)


PASS = [
    only("qwen", "free-and-admit-one-slot",
         lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)),
                    lambda b: (b.add_free(1), b.add_admit(1, 2, 0, *GREEDY), b.add_pages(1, 0, [3, 4]), row(b, 1))],
         None),
    only("qwen", "state-copy-into-the-admits-state-slot",
         lambda f: [lambda b: (b.add_admit(1, 2, 0, *GREEDY), b.add_pages(1, 0, [1, 2]), b.add_state_copy(3, 2),
                               row(b, 1))],
         None),
    only("qwen", "state-copy-into-a-readmitted-state-slot",
         lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)),
                    lambda b: (b.add_free(1), b.add_admit(2, 1, 0, *GREEDY), b.add_pages(2, 0, [3, 4]),
                               b.add_state_copy(3, 1), row(b, 2))],
         None),
    only("qwen", "internal-admits-sharing-a-state-slot",
         lambda f: [lambda b: (b.add_admit(1, 1, 0, *GREEDY), b.add_admit(2, 1, 0, *GREEDY))],
         None, internal=True),
    only("gemma", "free-and-admit-one-slot",
         lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)), lambda b: (b.add_free(1), f.admit(b, 1, 4), row(b, 1))],
         None),
    only("gemma", "window-release-of-a-freed-slot",
         lambda f: [lambda b: (f.admit(b, 1, 1), row(b, 1)), lambda b: (b.add_free(1), b.add_wpages(1, 0, [0]))],
         None),
]


@pytest.mark.parametrize(("family", "builds", "match", "kw"), PASS, indirect=["family"])
def test_plans_that_reuse_a_slot_pass(family, builds, match, kw) -> None:
    """The checks are within one list: a FREE and an ADMIT of one slot in one plan pass; on Qwen a STATE_COPY into the
    state slot an ADMIT takes, and one into a state slot freed and admitted again in the same plan; on Gemma 4 window
    PAGES of page id 0 (a release) for a slot the same plan FREEs."""
    launch(family, builds(family), **kw)


@pytest.mark.parametrize(("family", "build", "match"), [
    pytest.param("qwen", lambda b: b.add_encode(1, 4, (1, 2, 2), (8, 8), 0, np.arange(4)),
                 r"^step \d+: ENCODE, but this runner has no vision tower$", id="qwen-encode-without-a-vision-tower"),
    pytest.param("gemma", lambda b: b.add_fold(1, 1),
                 r"^step \d+: FOLD for an attention-only model \(its MTP rollback is a truncation\)$", id="gemma-fold"),
], indirect=["family"])
def test_a_refused_plan_leaves_the_runner_as_it_was(family, build, match) -> None:
    """A plan the family cannot run (Qwen: ENCODE without a vision tower; Gemma 4: FOLD) is refused before anything is
    staged: its FREE leaves the slot admitted, and the staging buffer it would have taken stays the next step's."""
    r, b = family.reset(), family.builder()
    family.run_one_step()
    flip, admitted = r._flip, r.mirror.admitted.copy()
    b.begin()
    b.add_free(1)
    build(b)
    with pytest.raises(PlanError, match=match):
        r.launch_forward(b.finish(9))
    assert r._flip == flip and np.array_equal(r.mirror.admitted, admitted) and admitted[1]


@pytest.mark.parametrize("family", ["qwen", "gemma"], indirect=True)
def test_the_mirror_check_sees_device_tables_that_disagree(family) -> None:
    """`check_mirror` (dev.runner.cuda.check) after a step that samples slot 1 and admits slot 2 mid-prompt: a pending
    token for the slot that has not sampled, none for the one that has, or a seq_len outside the host mirror's range
    each raise."""
    r = family.reset()
    family.run_one_step()
    tb, m = r.tables, r.mirror
    assert m.sampled[1] and not m.sampled[2] and m.admitted[1:3].all()
    check_mirror(tb, m, r.cuda)
    for table, slot, bad, what in ((tb.pending, 2, 5, "pending"), (tb.pending, 1, -1, "pending"),
                                   (tb.seq_len, 1, 99, "seq_len")):
        with torch.inference_mode():
            good = int(table[slot])
            table[slot] = bad
        with pytest.raises(AssertionError, match=what):
            check_mirror(tb, m, r.cuda)
        with torch.inference_mode():
            table[slot] = good
    check_mirror(tb, m, r.cuda)

