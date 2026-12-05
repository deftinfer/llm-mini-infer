"""Gemma 4's runner with its sliding layers on FlashInfer (no batch invariance) under MTP, when a decode graph's
attention plan fits no safe KV split (`kernels.flashinfer.UnfitPlan`): the twin of test_qwen_unfit_plans_gpu.py on the
tiny Gemma 4 pair, whose window (40 positions) the requests pass, so the rows' KV is named from their first window
page. Every plan of uncertain lengths is declared unfit: the verify rows' plans wait for the step in flight and are
made again from the exact lengths (`GemmaRunner._plan_decode_graph`), the drafter's one-query plans stay
(`kept_exact`), under the sync check at error; the hidden states agree with a run without graphs within BF16's noise.

CUDA, the kernel library and FlashInfer only."""

from __future__ import annotations

import numpy as np
import pytest

from ..support.forced import ForcedRun
from ..support.gemma_gpu import W
from ..support.gemma_gpu import pair as pair  # the fixture: the tiny Gemma 4 and its assistant, in BF16
from ..support.unfit_plans import Outcome, forced_run, worst

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

SEQS, K = 8, 3
NOISE = 0.1  # as test_qwen_unfit_plans_gpu.py's


def tokens(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()


PROMPTS = {r: [tokens(12 + 17 * r, r)] for r in range(SEQS)}  # 12 to 131 tokens: most pass the window
ANSWERS = {r: tokens(60, 100 + r) for r in range(SEQS)}


def run(pair, graphs: bool, check: bool = True) -> Outcome:
    out = forced_run(ForcedRun, pair, PROMPTS, ANSWERS, graphs=graphs, attns=("attn_w", "attn_dw"), check=check, k=K,
                     window=W, wps=16, max_num_seqs=SEQS, budget=256, num_pages=1024, max_model_len=512)
    assert out.attn["attn_w"].cls == "FlashInferWindowAttention" and out.attn["attn_w"].kept == 0
    return out


def test_every_plan_declared_unfit_waits_and_equals_a_run_without_graphs(pair, monkeypatch) -> None:
    from llm_mini_infer.kernels import flashinfer as fl

    eager = run(pair, graphs=False)
    assert set(eager.kinds) == {"eager"} and eager.attn["attn_w"].waited == 0
    monkeypatch.setattr(fl, "unsafe_chunks", lambda *a, **kw: True)
    monkeypatch.setattr(fl, "safe_chunk_pages", lambda *a, **kw: None)
    out = run(pair, graphs=True, check=False)
    target, drafter = out.attn["attn_w"], out.attn["attn_dw"]
    assert out.sync is not None and out.sync.mode == "error"
    decodes = sum(kind.startswith("decode") for kind in out.kinds)
    assert decodes >= 20 and target.waited >= decodes // 2, (target.waited, decodes, out.kinds)
    assert drafter.kept_exact >= decodes // 2 and target.kept_exact == drafter.waited == 0
    diff, n = worst(out, eager)
    assert n >= SEQS * 40 and diff < NOISE, (diff, n)
