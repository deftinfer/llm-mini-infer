"""A resume at a shared prefix's fork after the cache evicted its checkpoints and kept its KV (architecture.md,
"Checkpoints" and "Batch invariance"), on the tiny FP8 models with CUDA graphs and batch invariance on. Three requests
share a 300-token prompt, one at a time: the second takes the branch checkpoint, the third resumes there. Then every
checkpoint is evicted and the KV stays, which the cache's counters show. Then a repeat of the first, which matches past
the fork along its own earlier copy and takes the fork's checkpoint, a near-repeat of the second and a repeat of the
third, one at a time: the last two resume at the fork's checkpoint, placed on the grid of the repeat's chunk (Gemma 4:
the window page, 16 here; Qwen3.8: 64), and every request has the bits of its cold run, the same request alone on an
empty cache. Without the fork's target the last two run cold. Variants: each prompt marks a hint after the fork (an
exact cut that ends the repeat's chunk), and on Qwen3.8 a hint at 37 in the shared prompt, which the eviction keeps, so
the repeat resumes off the grid and places the fork's checkpoint on its chunk's grid from there (37 + 4·64 = 293).

CUDA, the kernel library, the CUTLASS library and FlashInfer only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from llm_mini_infer.engine.messages import CHECKPOINT_SOURCES

from ..scripts.numerics_forced import admission
from ..support.forced import Bits, ForcedRun, QwenForcedRun
from ..support.gemma_gpu import W
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture: an FP8 target and its BF16 assistant
from ..support.invariance import logits_compared
from ..support.tiny_qwen import QWEN38_ATTN, make_tiny_fp8_model

pytestmark = [pytest.mark.gpu,
              pytest.mark.cutlass(reason="needs a CUDA GPU, the kernel library and the CUTLASS library")]

GEMMA = dict(sparse_head=True, draft_universe=True, pdl=True, attn512_split_keys=32, window_split_keys=16,
             head_fixed_m=True, encode_per_image=True, batch_invariant=True, window=W, wps=16)
QWEN = dict(sparse_head=True, draft_universe=True, pdl=True, batch_invariant=True, attn_split_keys=64, page_size=16,
            ckpt_slots=8)
N = 6  # requests: three that share the prompt, then after the eviction a repeat, a near-repeat and a repeat


def tokens(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()  # below both models' image tokens


SHARED = tokens(300, 90)
TAILS = [tokens(120, 300 + i) for i in range(3)]  # each prompt's end lies more than a grid past every fork point
PROMPTS = {0: SHARED + TAILS[0], 1: SHARED + TAILS[1], 2: SHARED + TAILS[2], 3: SHARED + TAILS[0],
           4: SHARED + TAILS[1][:10] + tokens(30, 400), 5: SHARED + TAILS[2]}
ANSWERS = {i: tokens(24, 500 + i) for i in range(N)}
HINTS = {"plain": [], "hint-after": [307], "off-grid": [37]}
# (model, variant): the repeat's hit (0: it runs cold) and where it places the fork's checkpoint
WANT = {("gemma", "plain"): (0, 288), ("gemma", "hint-after"): (0, 288), ("qwen", "plain"): (0, 256),
        ("qwen", "hint-after"): (0, 256), ("qwen", "off-grid"): (37, 293)}


@pytest.fixture(scope="module")
def qwen_model(tmp_path_factory):
    return make_tiny_fp8_model(tmp_path_factory.mktemp("forkq"), seed=5, mtp=True, gpu=True, attn=QWEN38_ATTN)[0]


def fork_run(model: Any, case: str, variant: str, warm: bool, device: str = "cuda",
             switches: dict | None = None) -> tuple[dict[int, Bits], list[dict[str, Any]], Any, dict[str, int]]:
    """The six requests' bits, their admissions in order, the scheduler and the cache's counts around the eviction.
    `warm`: the run above; else each request alone on an empty cache (its cold run)."""
    common = dict(device=device, arena=False, max_num_seqs=8, budget=256, num_pages=2048, max_model_len=512,
                  caching=True)
    sw = switches if switches is not None else (QWEN if case == "qwen" else GEMMA)
    f = (QwenForcedRun if case == "qwen" else ForcedRun)(model, {i: [p] for i, p in PROMPTS.items()}, ANSWERS,
                                                         **common, **sw)
    s, cache = f.run.sched, f.run.sched.cache
    admits: list[dict[str, Any]] = []
    admit = s._admit_one

    def recorded(req: Any) -> Any:
        h0 = s.prefix_hits + s.readmit_hits
        got = admit(req)
        if got == 0:  # Admit.ADMITTED
            admits.append({"rid": int(req.rid), **admission(req, s.step_id + 1, s.prefix_hits + s.readmit_hits - h0)})
        return got

    s._admit_one = recorded
    counts: dict[str, int] = {}
    for i in range(N):
        if not warm:
            cache.clear()  # alone on an empty cache
        elif i == 3:  # every checkpoint evicted but a hint's (the off-grid variant's), the KV kept
            kept = [n.ckpt for n in nodes(cache) if n.ckpt and variant == "off-grid" and n.ckpt_src == HINT]
            counts = dict(ckpts=cache.num_ckpts, kept=len(kept), nodes=cache.num_nodes, pages=cache.cached_pages,
                          evicted_nodes=cache.evicted_nodes, evicted_ckpts=cache.evicted_ckpts)
            cache._pinned.update(kept)
            cache.evict_checkpoints(1 << 62, s.step_id + 1)
            cache.unpin_checkpoints()
            counts.update(after_ckpts=cache.num_ckpts, after_nodes=cache.num_nodes, after_pages=cache.cached_pages,
                          after_evicted_nodes=cache.evicted_nodes, after_evicted_ckpts=cache.evicted_ckpts)
        f.add(i, hints=HINTS[variant])
        f.finish(i)
    return f.all_bits(list(range(N))), admits, s, counts


def nodes(cache: Any) -> list:
    out, stack = [], list(cache.roots.values())
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(n.children.values())
    return out


HINT, FORK = CHECKPOINT_SOURCES.index("hint"), CHECKPOINT_SOURCES.index("fork")


@pytest.fixture(scope="module")
def runs(fp8_pair, qwen_model):
    """`get(case, variant, warm)`: that run, once for the module's tests."""
    done: dict[tuple, Any] = {}
    models = {"gemma": fp8_pair, "qwen": qwen_model}

    def get(case: str, variant: str, warm: bool) -> Any:
        key = (case, variant, warm)
        if key not in done:
            done[key] = fork_run(models[case], case, variant, warm)
        return done[key]

    return get


def assert_same(a: Bits, b: Bits, rid: int) -> None:
    common = sorted(set(a.hidden) & set(b.hidden))
    assert len(common) >= len(ANSWERS[rid]) - 1, (rid, len(common))
    bad = [p for p in common if not np.array_equal(a.hidden[p], b.hidden[p])]
    assert not bad, f"request {rid}: {len(bad)} positions' states differ, the first at {min(bad)}"
    n, _, ldiff = logits_compared(a, b, common)
    assert n >= len(common) and not ldiff, f"request {rid}: {len(ldiff)} of {n} logits differ, {ldiff[:1]}"


def check_turnover(counts: dict[str, int]) -> None:
    """The eviction took every checkpoint but the kept ones and kept every node and its KV."""
    assert counts["ckpts"] > counts["kept"] and counts["after_ckpts"] == counts["kept"], counts
    assert counts["after_evicted_ckpts"] - counts["evicted_ckpts"] == counts["ckpts"] - counts["kept"], counts
    assert counts["after_nodes"] == counts["nodes"] and counts["after_pages"] == counts["pages"] > 0, counts
    assert counts["after_evicted_nodes"] == counts["evicted_nodes"], counts


@pytest.mark.parametrize("case, variant", sorted(WANT))
def test_a_resume_at_the_fork_after_turnover_has_its_cold_bits(runs, case, variant) -> None:
    """The warm run's admissions: the first three as before the eviction (the third resumes at the branch point), the
    turnover by the counters, then the repeat at its hit (cold, or the kept hint), taking the fork's checkpoint, and
    the near-repeat and the last repeat resumed there; every request's bits are its cold run's."""
    cold, cold_admits, _, _ = runs(case, variant, False)
    warm, admits, s, counts = runs(case, variant, True)
    hit0, fork = WANT[(case, variant)]
    check_turnover(counts)
    got = {a["rid"]: a["cached"] for a in admits}
    assert len(admits) == N and all(a["from"] in (None, "fp8") for a in admits), admits
    assert got[1] == hit0 and got[2] == fork, admits  # the branch point, before the eviction
    assert got[3] == hit0 and got[4] == got[5] == fork, admits
    assert s.ckpts_taken["fork"] == 1 and s.ckpt_resumes[FORK] == 2, admits
    assert all(a["cached"] == 0 for a in cold_admits), cold_admits
    for rid in range(N):
        assert_same(cold[rid], warm[rid], rid)
