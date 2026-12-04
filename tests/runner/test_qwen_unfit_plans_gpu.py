"""The Qwen runner's decode graphs on FlashInfer (no batch invariance) under MTP, where a step's attention plan fits no
safe KV split (`kernels.flashinfer.UnfitPlan`; tests/kernels/test_flashinfer_selfcheck.py sweeps the planner's model,
tests/kernels/test_flashinfer_lengths.py runs the kernel): 64 requests of short contexts on a tiny Qwen with
Qwen3.8 27B's attention heads (24 query and 4 KV heads of 256), through the scheduler and the engine loop, CUDA graphs
on, every answer forced by its grammar (`QwenForcedRun`), so every run's inputs are the same tokens and each sample
token's final hidden state can be compared across runs.

- **Against a run without graphs** (eager steps plan safely at any lengths): the hidden states agree within BF16's
  noise between a graph's shapes and an eager step's, in the run whose unfit plans wait for the step in flight and plan
  again from exact lengths (`waited` counts them; the chain's one-query plans stay, `kept_exact`), and in one where
  every uncertain plan is declared unfit, under the sync check at error.
- **The comparison sees the defect:** with the first plan run as it was (what `plan_graph` did before it raised), the
  hidden states are far off.

CUDA, the kernel library and FlashInfer only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ..support.forced import QwenForcedRun
from ..support.tiny_qwen import make_tiny_model

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

SEQS, K = 64, 3
ATTN = (24, 4, 256)  # Qwen3.8 27B's full attention: FlashInfer plans its rows as the real model's
# The bars on the largest difference between two runs' hidden states, relative to the state's largest entry: BF16's
# noise between a decode graph's shapes and an eager step's on the same tokens stays under NOISE; a row that attended
# wrongly, and every later position of its request, is past WRONG
NOISE, WRONG = 0.1, 0.5


def tokens(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()


# Contexts of 90 to 200 positions while the 64 rows decode together: a few pages each, where FlashInfer's chunk of at
# least 8 pages leaves many steps without a safe split (the planner's model: about 3 plans in 10 at 64 rows)
PROMPTS = {r: [tokens(90 + (r * 37) % 61, r)] for r in range(SEQS)}
ANSWERS = {r: tokens(48, 100 + r) for r in range(SEQS)}


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return make_tiny_model(tmp_path_factory.mktemp("qunfit"), seed=4, mtp=True, gpu=True, bf16=True, attn=ATTN)


class Forced(QwenForcedRun):
    """`QwenForcedRun` with the runner's `check` chosen: off arms the sync check (`dev.runner.cuda.check` syncs every
    step, so a runner with it is never armed)."""

    check = True

    def _runner(self, model_dir: Path, pc: Any, **kw: Any) -> Any:
        from llm_mini_infer.runner.cuda.runner import CudaRunner

        return CudaRunner(model_dir, device="cuda", max_num_seqs=pc.max_num_seqs,
                          max_num_batched_tokens=pc.max_num_batched_tokens, max_model_len=pc.max_model_len,
                          memory_gb=1.0, check=self.check, mtp_k=pc.mtp_k, **kw)


class Outcome:
    hidden: dict[tuple[int, int], np.ndarray]  # (request, position) -> a sample token's final hidden state
    kinds: list[str]  # each launched step's body
    target: Any  # the target's FlashInfer attention and the chain's, after the run
    chain: Any
    sync: Any  # the runner's sync check


def run(model: Path, graphs: bool, check: bool = True) -> Outcome:
    """Every request added at once, run to the end: a dozen steps of prefill beside the first decode rows, then steps
    of all 64 rows decoding (a decode graph of 64 rows with `graphs`)."""
    cls = type("Run", (Forced,), {"check": check})
    f = cls(model, PROMPTS, ANSWERS, device="cuda", k=K, max_num_seqs=SEQS, budget=1024, num_pages=2048, page_size=16,
            graphs=graphs, batch_invariant=False)
    r = f.run.r
    out = Outcome()
    out.kinds, mode = [], r._mode

    def spy(lay: Any, split: bool = False) -> tuple[str, int]:
        m = mode(lay, split)
        out.kinds.append(f"{m[0]}{m[1]}" if m[0] == "decode" else m[0])
        return m

    r._mode = spy
    for rid in PROMPTS:
        f.add(rid)
    f.run.run()
    assert f.run.sched.grammars.errors == 0
    assert all(f.run.out[q][:len(a)] == a for q, a in ANSWERS.items())  # every answer the forced one
    out.hidden = {}
    f.cap.drain(out.hidden)
    out.target, out.chain, out.sync = r.attn, r.chain_attn, r._sync
    assert type(out.target).__name__ == "FlashInferAttention" and out.target.kept == out.chain.kept == 0
    r.shutdown()
    return out


def worst(a: Outcome, b: Outcome) -> tuple[float, int]:
    """(the largest difference between the two runs' hidden states, relative to the state's largest entry; how many
    states both hold)."""
    def f32(bits: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).float()

    both = sorted(set(a.hidden) & set(b.hidden))
    rel = [float((f32(a.hidden[key]) - f32(b.hidden[key])).abs().max() / f32(b.hidden[key]).abs().max())
           for key in both]
    return max(rel), len(both)


@pytest.fixture(scope="module")
def eager(model) -> Outcome:
    out = run(model, graphs=False)
    assert set(out.kinds) == {"eager"} and (out.target.waited, out.target.kept_exact) == (0, 0)
    return out


def test_unfit_plans_wait_and_the_run_equals_one_without_graphs(model, eager) -> None:
    out = run(model, graphs=True)
    known = torch.cuda.get_device_properties(0).multi_processor_count in (170, 188)
    assert out.kinds.count("decode64") >= 10, out.kinds
    assert out.target.waited > 0 or not known, (out.target.waited, out.target.replans, out.kinds)
    assert out.target.waited < out.kinds.count("decode64")  # some steps of 64 rows fit a safe split
    assert out.target.kept_exact == 0 and out.chain.waited == 0
    diff, n = worst(out, eager)
    assert n >= SEQS * 40 and diff < NOISE, (diff, n, out.target.waited)


def test_every_plan_declared_unfit_waits_under_the_sync_check(model, eager, monkeypatch) -> None:
    """The fit decision forced: no chunk size safe for any plan of uncertain lengths. Every decode graph's target plan
    waits, the chain's stays and counts as exact, an eager plan drops its split; with the sync check at error (the
    suite's), which the wait's host read must not trip."""
    from llm_mini_infer.kernels import flashinfer as fl

    monkeypatch.setattr(fl, "unsafe_chunks", lambda *a, **kw: True)
    monkeypatch.setattr(fl, "safe_chunk_pages", lambda *a, **kw: None)
    out = run(model, graphs=True, check=False)
    assert out.sync is not None and out.sync.mode == "error"
    decodes = sum(kind.startswith("decode") for kind in out.kinds)
    assert decodes >= 20 and out.target.waited >= decodes // 2, (out.target.waited, decodes)  # a step in flight each
    assert out.chain.kept_exact >= decodes // 2 and out.target.kept_exact == out.chain.waited == 0
    assert out.target.replans == out.chain.replans == 0
    diff, n = worst(out, eager)
    assert n >= SEQS * 40 and diff < NOISE, (diff, n)


def test_the_comparison_sees_a_plan_run_unfit(model, eager, monkeypatch) -> None:
    """What `plan_graph` did before it raised: FlashInfer's first plan, made for the upper bounds, run at the true
    lengths. The rows whose true length drops a planned chunk attend wrongly, and the hidden states show it."""
    from llm_mini_infer.kernels import flashinfer as fl

    plan_graph, unfit = fl.FlashInferAttention.plan_graph, []

    def keeping(self, meta, *, lb=None, waited=False, **kw):
        try:
            return plan_graph(self, meta, lb=lb, **kw)
        except fl.UnfitPlan:
            unfit.append(len(kw["kv_lens"]))
            return plan_graph(self, meta, lb=None, **kw)

    def no_wait(*a, **kw):
        raise AssertionError("the plan was kept: nothing reads the exact lengths")

    monkeypatch.setattr(fl.FlashInferAttention, "plan_graph", keeping)
    monkeypatch.setattr("llm_mini_infer.runner.cuda.runner.exact_kv_lens", no_wait)
    try:
        out = run(model, graphs=True)
    except AssertionError as e:  # a wrong row may also fail the run's own checks (a NaN, a rejected token)
        assert "the plan was kept" not in str(e)
        return
    if torch.cuda.get_device_properties(0).multi_processor_count in (170, 188):
        assert unfit, out.kinds
    if unfit:
        diff, _ = worst(out, eager)
        assert diff > WRONG, (diff, unfit)
