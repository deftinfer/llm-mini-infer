"""Split graphs in the Qwen runner on CUDA (`CudaRunner`; architecture.md, "CUDA graphs"): BF16 with our kernels and
CUDA graphs on `qwen_gpu`'s tiny Qwen with its MTP layer, and the block-FP8 one with a block-FP8 MTP layer (the real
FP8 checkpoints' shape), through the scheduler and the engine loop: with grammar masks, the scheduler's grammar
switches (the forced prefix, the EOS-free finish) and the grammar-aware heads on; without them, none.

- **Bit for bit:** a runner with grammar masks runs every step with rows as a forward graph and a sampling graph, a
  prompt's chunk without sample rows included, and captures no fused graph; one without them runs every step as a
  fused graph and captures no split graph. On requests without a grammar every step's tokens, counts and drafts
  (accepted or not), the finishes and the drafts accepted are the same exactly (the same kernels at the same shapes:
  the sampling graph reads the forward's hidden states from a copy), greedy and seeded, MTP on and off: a request gets
  the same tokens from a server with structured output on and one with it off. (Masked steps among unmasked ones on
  one runner: `test_qwen_split_steps.py`, on CPU.)
- **No forward end:** a split step's sampling part is timed (`StepResult.gpu_sample_ns`; a fused step has none), but
  the Qwen runner reports no forward's end (`Capabilities.forward_end`: `engine.plan_at_boundary` stays Gemma 4's).

Gemma 4's twin is test_split_steps_gpu.py. CUDA only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm_mini_infer.grammar.engine import Grammars

from ..support.fake_grammar import FakeGrammar
from ..support.mtp_common import EOS, seq
from ..support.qwen_gpu import VOCAB, gpu_run
from ..support.qwen_gpu import tiny as tiny  # the fixture: the tiny Qwen with its MTP layer, kernel-sized, in BF16
from ..support.qwen_mtp import BUDGET, Run, requests
from ..support.tiny_qwen import make_tiny_fp8_model

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")
LEAD = 200_000_000  # a device sleep of about 70-100 ms ahead of a step (runner.cuda.step._LEAD_CYCLES)


@pytest.fixture(scope="module")
def fp8(tmp_path_factory):
    """The tiny Qwen in block-FP8 with its block-FP8 MTP layer, kernel-sized."""
    return make_tiny_fp8_model(tmp_path_factory.mktemp("qwenfp8gpu"), seed=5, mtp=True, gpu=True)[0]


def run(model, k: int, reqs: list[dict], *, grammar: bool, temperature: float = 0.0) -> Run:
    """The requests through the engine loop on a runner with grammar masks or one without them; `steps`: per launched
    step, (split, rows, sample rows); `results`: per waited step, its `StepResult`."""
    r = gpu_run(model, k, budget=BUDGET, grammars=Grammars(FakeGrammar(VOCAB, (EOS,))) if grammar else None,
                forced_prefix=True, eos_free_finish=True, sparse_head=grammar, draft_universe=grammar and k > 0,
                grammar=grammar)
    r.steps, r.results = [], []
    launch, wait = r.r.launch_forward, r.r.wait

    def spy(plan, *a, **kw):
        h = launch(plan, *a, **kw)
        r.steps.append((h.split is not None, h.n_sched, h.n_sample))
        return h

    def waited(h):
        res = wait(h)
        r.results.append(res)
        return res

    r.r.launch_forward, r.r.wait = spy, waited
    for q in reqs:
        r.add(q["rid"], q["prompt"], max_tokens=q["max_tokens"], temperature=temperature, ignore_eos=False,
              grammar=q.get("grammar", ""))
    r.run()
    assert not grammar or r.sched.grammars.errors == 0
    return r


def same(fused: Run, split: Run) -> None:
    """The split run (grammar masks) is the fused run's (none), bit for bit (module docstring); both runners shut down
    after."""
    assert split.out == fused.out and split.finish == fused.finish
    assert (split.sched.spec_drafts, split.sched.spec_accepted) == (fused.sched.spec_drafts, fused.sched.spec_accepted)
    assert [s[1:] for s in split.steps] == [s[1:] for s in fused.steps]  # the same plans
    assert len(split.results) == len(fused.results)
    for a, b in zip(split.results, fused.results):  # every step's tokens, counts and drafts
        assert np.array_equal(a.tokens, b.tokens) and np.array_equal(a.n_out, b.n_out)
        assert (a.drafts is None) == (b.drafts is None) and (a.drafts is None or np.array_equal(a.drafts, b.drafts))
    assert all(s for s, n, _ in split.steps if n) and any(n and not ns for _, n, ns in split.steps)
    assert not any(s for s, _, _ in fused.steps)
    assert split.sizes == fused.sizes  # the same graphs' kinds and buckets
    assert {"decode", "break"} <= set(split.modes) and "eager" not in split.modes, split.modes
    c = split.r.head_counters()  # a step without masks moves no head's counter
    assert (c.sparse, c.dense_off, c.dense_unconstrained, c.universe_steps, sum(c.union_counts)) == (0,) * 5, c
    assert not [key for key in split.r._graphs if key[0] in ("decode", "break")], "a fused graph was captured"
    assert not [key for key in fused.r._graphs if key[0] not in ("decode", "break")], "a split graph was captured"
    gs, gf = split.r.stats["graphs"], fused.r.stats["graphs"]
    assert gs["fused"] == gf["split"] == 0 and gs["split"] == gf["fused"] > 0  # a forward for each fused graph
    assert (gs["decode"], gs["break"]) == (gf["decode"], gf["break"])
    assert gs["sampling_variants"] == split.r.gs.variants
    assert all(res.gpu_sample_ns > 0 for res in split.results if res.n_out.any())
    assert all(res.gpu_sample_ns == 0 for res in fused.results)  # fused graphs: no sampling part
    split.r.shutdown()
    fused.r.shutdown()


@pytest.mark.parametrize("k", [0, 3])
def test_split_graphs_give_the_fused_graphs_tokens(tiny, k) -> None:
    for temperature in (0.0, 0.8):
        reqs = requests(False)
        fused = run(tiny, k, reqs, grammar=False, temperature=temperature)
        split = run(tiny, k, reqs, grammar=True, temperature=temperature)
        same(fused, split)
        assert split.r.gs.variants == (["s", "q", "p"] if k else ["s", "q"])


@pytest.mark.gpu
@pytest.mark.cutlass(reason="needs the CUTLASS library (block-FP8 GEMMs)")
def test_split_graphs_on_fp8_give_the_fused_graphs_tokens(fp8) -> None:
    """The real FP8 checkpoints' shape: the FP8 GEMMs and the quantizing producers in both parts' graphs, k = 3."""
    for temperature in (0.0, 0.8):
        reqs = requests(False)
        fused = run(fp8, 3, reqs, grammar=False, temperature=temperature)
        split = run(fp8, 3, reqs, grammar=True, temperature=temperature)
        assert split.r.stats["fp8_projections"] > 0
        same(fused, split)


def test_a_split_step_reports_no_forward_end(tiny) -> None:
    """A split step queued behind a device sleep: its forward has not run when its turn ends, yet the Qwen runner
    reports nothing to wait for (`forward_pending`; `engine.plan_at_boundary` stays Gemma 4's: a breakable graph's
    eager GDN and attention breaks take host time the step in flight's outputs would wait for) and no split's costs
    (`Capabilities.sample_step_ms`, `launch_step_ms`); its sampling part is timed all the same."""
    r = gpu_run(tiny, 3, grammars=Grammars(FakeGrammar(VOCAB, (EOS,))), check=False)
    caps = r.r.capabilities()
    assert not caps.forward_end and caps.sample_step_ms == 0 and caps.launch_step_ms == 0
    r.add(0, seq(20, 1), max_tokens=40)
    for _ in range(3):
        r.core.step()
    torch.cuda.synchronize()
    torch.cuda._sleep(LEAD)  # the next step's forward waits behind it
    r.core.step()
    h = r.core._inflight[1]
    assert h.fwd_end is not None and not h.fwd_end.query()  # a split step whose forward is still to run
    assert r.r.forward_pending(h) is False
    torch.cuda.synchronize()
    r.run()
    assert r.core.gpu_sample_ns > 0
    r.r.shutdown()
