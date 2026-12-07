"""The Qwen runner's decode graphs on FlashInfer (no batch invariance) under MTP, where a step's attention plan fits no
safe KV split (`kernels.flashinfer.UnfitPlan`; tests/kernels/test_flashinfer_selfcheck.py sweeps the planner's model,
tests/kernels/test_flashinfer_lengths.py runs the kernel): 64 requests of short contexts on a tiny Qwen with
Qwen3.8 27B's attention heads (24 query and 4 KV heads of 256), through the scheduler and the engine loop, CUDA graphs
on, as `unfit_plans.forced_run` runs them.

- **Against a run without graphs** (eager steps plan safely at any lengths): the hidden states agree within BF16's
  noise between a graph's shapes and an eager step's, in the run whose unfit plans wait for the step in flight and plan
  again from exact lengths (`waited` counts them; the chain's one-query plans stay, `kept_exact`), and in one where
  every uncertain plan is declared unfit, under the sync check at error.
- **The comparison sees the defect:** with the first plan run as it was (what `plan_graph` did before it raised), the
  hidden states are far off.

CUDA, the kernel library and FlashInfer only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ..support.forced import QwenForcedRun
from ..support.tiny_qwen import make_tiny_model
from ..support.unfit_plans import Outcome, forced_run, worst

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

SEQS, K = 64, 3
ATTN = (24, 4, 256)  # Qwen3.8 27B's full attention: FlashInfer plans its rows as the real model's
# The bars on the largest difference between two runs' hidden states, relative to the state's largest entry. Measured
# on an RTX PRO 6000 (188 SMs) over 5,824 states: BF16's noise between a decode graph's shapes and an eager step's on
# the same tokens reaches 0.020, with 33 plans waiting; with the first plan run as it was on those 33 steps the
# largest difference is 0.89, and 116 states are past 0.1
NOISE, WRONG = 0.1, 0.5


def tokens(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()


# Prompts of 20 to 140 tokens drawn at random: the 64 rows then decode together a token a step, a few pages each,
# where FlashInfer's chunk of at least 8 pages leaves many steps without a safe split (on 188 SMs: of the 87 steps of
# 64 rows, 33 wait and 36 are planned again and fit)
PROMPTS = {r: [tokens(n, r)] for r, n in enumerate(np.random.default_rng(0).integers(20, 141, SEQS).tolist())}
ANSWERS = {r: tokens(90, 100 + r) for r in range(SEQS)}


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return make_tiny_model(tmp_path_factory.mktemp("qunfit"), seed=4, mtp=True, gpu=True, bf16=True, attn=ATTN)


def run(model: Path, graphs: bool, check: bool = True) -> Outcome:
    """A few steps of prefill beside the first decode rows, then steps of all 64 rows decoding (a decode graph of 64
    rows with `graphs`)."""
    out = forced_run(QwenForcedRun, model, PROMPTS, ANSWERS, graphs=graphs, attns=("attn", "chain_attn"), check=check,
                     k=K, max_num_seqs=SEQS, budget=1024, num_pages=2048, page_size=16)
    target, chain = out.attn["attn"], out.attn["chain_attn"]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert target.cls == "FlashInferAttention" and target.kept == chain.kept == 0
    assert (target.split_items, chain.split_items) == (2 * sms // ATTN[1] if graphs else 0, 0)
    return out


@pytest.fixture(scope="module")
def eager(model) -> Outcome:
    out = run(model, graphs=False)
    assert set(out.kinds) == {"eager"} and (out.attn["attn"].waited, out.attn["attn"].kept_exact) == (0, 0)
    return out


def test_unfit_plans_wait_and_the_run_equals_one_without_graphs(model, eager) -> None:
    out = run(model, graphs=True)
    target, chain = out.attn["attn"], out.attn["chain_attn"]
    known = torch.cuda.get_device_properties(0).multi_processor_count in (170, 188)
    decodes = sum(kind.startswith("decode") for kind in out.kinds)
    assert out.kinds.count("decode64") >= 10, out.kinds
    assert not known or 3 <= target.waited < decodes, (target.waited, target.replans, out.kinds)  # some steps fit
    assert target.kept_exact == 0 and chain.waited == 0
    diff, n = worst(out, eager)
    assert n >= SEQS * 60 and diff < NOISE, (diff, n, target.waited)


def test_every_plan_declared_unfit_waits_under_the_sync_check(model, eager, monkeypatch) -> None:
    """The fit decision forced: no chunk size safe for any plan of uncertain lengths. Every decode graph's target plan
    waits, the chain's stays and counts as exact, an eager plan drops its split; with the sync check at error (the
    suite's), which the wait's host read must not trip."""
    from llm_mini_infer.kernels import flashinfer as fl

    monkeypatch.setattr(fl, "unsafe_chunks", lambda *a, **kw: True)
    monkeypatch.setattr(fl, "safe_chunk_pages", lambda *a, **kw: None)
    out = run(model, graphs=True, check=False)
    target, chain = out.attn["attn"], out.attn["chain_attn"]
    assert out.sync is not None and out.sync.mode == "error"
    decodes = sum(kind.startswith("decode") for kind in out.kinds)
    assert decodes >= 20 and target.waited >= decodes // 2, (target.waited, decodes)  # a step in flight each
    assert chain.kept_exact >= decodes // 2 and target.kept_exact == chain.waited == 0
    assert target.replans == chain.replans == 0
    diff, n = worst(out, eager)
    assert n >= SEQS * 60 and diff < NOISE, (diff, n)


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

    monkeypatch.setattr(fl.FlashInferAttention, "plan_graph", keeping)
    out = run(model, graphs=True)
    if torch.cuda.get_device_properties(0).multi_processor_count not in (170, 188):
        pytest.skip("the unfit steps were located with the planner's model for 170 and 188 SMs")
    assert len(unfit) >= 3 and out.attn["attn"].waited == 0, (unfit, out.kinds)
    diff, _ = worst(out, eager)
    assert diff > WRONG, (diff, unfit)
