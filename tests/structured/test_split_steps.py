"""Split steps in GemmaRunner on CPU (architecture.md, "CUDA graphs"): with grammar masks on, every step with rows runs
as a forward and a sampling part, masked or not. Against the same runner with its steps without masks fused
(`mtp_common.fused_unmasked`, a test's rule), constrained requests, whose masked steps the unconstrained ones' steps
surround, give the same tokens, finishes, drafts accepted and head counters, greedy and seeded: splitting a step
without masks changes no state carried between steps (the sparse head's ids, the draft universe, the masks' event).
A step without masks samples on the dense head and moves none of the grammar heads' counters; a runner without grammar
masks fuses every step, with the same tokens; on CPU no step reports a forward still running (`forward_pending`). The
torch reference kernels in fp32 (`test_gemma4_mtp`'s tiny pair, the scheduler in window mode and the engine loop); the
graphs' twin is `test_split_steps_gpu.py`."""

from __future__ import annotations

import pytest

from llm_mini_infer.grammar.engine import Grammars

from ..support.fake_grammar import FakeGrammar
from ..support.gemma_heads import VOCAB, json_like
from ..support.gemma_heads import pair as pair  # the fixture: a tiny target and its assistant
from ..support.gemma_mtp import Run
from ..support.mtp_common import EOS, fused_unmasked, seq


def requests(constrained: bool) -> list[dict]:
    """Four requests, two past the window; with `constrained`, the first two under a JSON-like grammar, and the others
    longer (steps without masks after the masked ones)."""
    out = []
    for i, n in enumerate((11, 23, 4, 30)):
        q = {"rid": i, "prompt": seq(n, i + 1), "max_tokens": 12 if i < 2 else 24}
        if constrained and i < 2:
            q["grammar"] = json_like(i, 4, 10)
        out.append(q)
    return out


def go(pair, k: int, reqs: list[dict], *, split: bool, temperature: float = 0.0, grammar: bool = True) -> Run:
    """The requests through the engine loop on a runner with grammar masks (`split`: as it runs them, every step
    split; else its steps without masks fused) or, without `grammar`, one without them; `splits`: per launched step,
    whether it split."""
    r = Run(pair, k, grammars=Grammars(FakeGrammar(VOCAB, (EOS,))) if grammar else None, caching=False,
            sparse_head=grammar, draft_universe=grammar and k > 0, grammar=grammar)
    if not split:
        fused_unmasked(r.r)
    r.splits = []
    launch = r.r.launch_forward

    def spy(plan, *a, **kw):
        h = launch(plan, *a, **kw)
        r.splits.append(h.split is not None)
        return h

    r.r.launch_forward = spy
    for q in reqs:
        r.add(q["rid"], q["prompt"], max_tokens=q["max_tokens"], temperature=temperature, ignore_eos=False,
              grammar=q.get("grammar", ""))
    r.run()
    assert not grammar or r.sched.grammars.errors == 0
    return r


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("constrained", [False, True])
def test_split_steps_give_the_fused_paths_tokens(pair, k, constrained) -> None:
    for temperature in (0.0, 0.8):
        fused = go(pair, k, requests(constrained), split=False, temperature=temperature)
        split = go(pair, k, requests(constrained), split=True, temperature=temperature)
        assert split.out == fused.out and split.finish == fused.finish, (k, constrained, temperature)
        assert split.sched.spec_accepted == fused.sched.spec_accepted
        assert all(split.splits) and len(split.splits) == len(fused.splits)
        # fused, only the steps with masks split, among unsplit ones; the heads' counters count those alone either way
        assert any(fused.splits) == constrained and not all(fused.splits)
        assert split.r.head_counters() == fused.r.head_counters()


def test_a_cpu_step_never_reports_its_forward_running(pair) -> None:
    r = go(pair, 3, requests(False), split=True)
    assert not r.r.capabilities().forward_end  # no device: nothing to plan around
    assert r.r.forward_pending(r.r._staging[0].handle) is False


@pytest.mark.parametrize("k", [0, 3])
def test_a_runner_without_grammar_masks_fuses_every_step(pair, k) -> None:
    for temperature in (0.0, 0.8):
        split = go(pair, k, requests(False), split=True, temperature=temperature)
        fused = go(pair, k, requests(False), split=False, temperature=temperature, grammar=False)
        assert split.out == fused.out and split.finish == fused.finish, (k, temperature)
        assert split.sched.spec_accepted == fused.sched.spec_accepted
        assert all(split.splits) and not any(fused.splits) and len(split.splits) == len(fused.splits)
