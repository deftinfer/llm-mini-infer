"""Batch invariance's head (docs/architecture.md, "Batch invariance"): on Gemma 4's runner and on Qwen3.8's, both of the
target's heads and the logits hook run `kernels.ops.invariant_logits` (with Gemma 4's softcap), the sparse head at the
step's sample rows over its gathered rows; with the switch off, the head logits before it (Gemma 4's `linear` and BF16
softcap, cuBLAS). On CPU (the torch references, fp32) the calls are spied; the bits are the GPU tests'
(tests/kernels/test_invariant_gemm_gpu.py, tests/runner/test_batch_invariance_gpu.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm_mini_infer.kernels import ops
from llm_mini_infer.models.gemma4 import model as gemma_model
from llm_mini_infer.models.gemma4.model import Gemma4Config
from llm_mini_infer.models.qwen3_5 import model as qwen_model

from ..support.forced import ForcedRun, QwenForcedRun
from ..support.mtp_common import seq
from ..support.tiny_gemma import GREEDY, GDriver, gemma_cpu_runner, gemma_pools, make_tiny_assistant, make_tiny_gemma
from ..support.tiny_qwen import Driver, Row, Step, cpu_runner, make_tiny_model, pools

VOCAB, ROWS, K, SEQS = 512, 64, 3, 4  # the tiny models' vocabulary; the sparse head's rows; drafts; max_num_seqs


def text(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()


PROMPTS = {0: [text(40, 1)], 1: [text(23, 2)]}
ANSWERS = {0: text(18, 3), 1: text(12, 4)}


@pytest.fixture(scope="module")
def gemma_pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("inv_head_gemma")
    target = make_tiny_gemma(d / "target", window=8, seed=5)
    return target, make_tiny_assistant(d / "assistant", target, seed=6)


@pytest.fixture(scope="module")
def qwen(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("inv_head_qwen"), seed=1, mtp=True)


@pytest.fixture
def calls(monkeypatch) -> list[tuple[int, int]]:
    """Each `ops.invariant_logits` call's (rows, outputs), from a runner built after the patch (it binds it)."""
    seen, real = [], ops.invariant_logits

    def spy(x, w, **kw):
        seen.append((x.shape[0], w.shape[0]))
        return real(x, w, **kw)

    monkeypatch.setattr(ops, "invariant_logits", spy)
    return seen


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("inv", [False, True], ids=["off", "invariant"])
@pytest.mark.parametrize("model", ["gemma", "qwen"])
def test_both_heads_take_the_invariant_gemm(gemma_pair, qwen, calls, model, inv, sparse) -> None:
    """Two forced requests at k = 3 (every step split, every sample token masked), the sparse head on (a union of at
    most `ROWS` tokens) or off: under batch invariance each step's head calls the invariant head logits (Gemma 4's
    with its softcap), the sparse head at the step's sample rows (fewer than `max_num_seqs` × (1 + k)) over its `ROWS`
    gathered rows, the dense head over the vocabulary; with the switch off, never: the model's head logits are the
    ones before them."""
    kw = dict(device="cpu", k=K, max_num_seqs=SEQS, budget=128, num_pages=512, sparse_head=sparse,
              sparse_head_rows=ROWS, batch_invariant=inv)
    if model == "gemma":
        f = ForcedRun(gemma_pair, PROMPTS, ANSWERS, invariant_head=inv, **kw)
        bound = f.run.r.model.head_logits
        cap = Gemma4Config.from_dir(gemma_pair[0]).final_logit_softcapping
        assert (bound.func, bound.keywords) == ((ops.invariant_logits, {"softcap": cap}) if inv else
                                                (gemma_model.head_logits, {"cap": cap}))
    else:
        f = QwenForcedRun(qwen, PROMPTS, ANSWERS, **kw)
        assert f.run.r.model.head_logits is (ops.invariant_logits if inv else qwen_model.head_logits)
    r = f.run.r
    assert r.gs.logits is r.model.head_logits
    calls.clear()  # the warm-up's internal steps
    f.add(0)
    f.add(1)
    heads = f.all_bits([0, 1])[0].heads
    assert (heads.sparse > 0) is sparse and heads.dense_unconstrained == heads.dense_over_cap == 0, heads
    if not inv:
        assert calls == []
        return
    assert calls and {n for _, n in calls} == {ROWS if sparse else VOCAB}, sorted(set(calls))
    assert all(m <= SEQS * (1 + K) for m, _ in calls) and min(m for m, _ in calls) < SEQS * (1 + K)


@pytest.mark.parametrize("inv", [False, True], ids=["off", "invariant"])
@pytest.mark.parametrize("model", ["gemma", "qwen"])
def test_the_logits_hook_takes_the_invariant_gemm(gemma_pair, qwen, calls, model, inv) -> None:
    """The logits hook (every computed position's logits, eager) scores through the model's head logits: the invariant
    ones under batch invariance, at every token of the step (and the dense head at its 2 sample rows); with the switch
    off, the ones before them."""
    a, b = seq(30, 2), seq(12, 4)
    if model == "gemma":
        pc = gemma_pools(max_num_seqs=SEQS, budget=64, page_size=4, num_pages=64)
        drv = GDriver(gemma_cpu_runner(gemma_pair[0], pc, invariant_head=inv), pc, window=8)
        calls.clear()  # the warm-up's
        drv.run([dict(rows=[(1, a, 0, True), (2, b, 0, True)], admit=[(1, GREEDY), (2, GREEDY)])])
    else:
        r = cpu_runner(qwen, pools(max_num_seqs=SEQS, budget=128), batch_invariant=inv)
        drv = Driver(r, r.pc)
        calls.clear()
        drv.run([Step(rows=[Row(1, a, 0), Row(2, b, 0)], admit=[(1, 1, GREEDY), (2, 2, GREEDY)])])
    assert len(drv.logits) == len(a) + len(b)
    if not inv:
        assert calls == []
        return
    assert (len(a) + len(b), VOCAB) in calls and (2, VOCAB) in calls, calls  # the hook's, the sampling's


def test_the_reference_is_the_fp32_product_rounded_once() -> None:
    """On CPU `ops.invariant_gemm` is its own reference: the fp32 product, rounded once to the inputs' dtype (within one
    BF16 ulp of the fp64 product rounded once, mostly equal); fp32 inputs stay fp32; a K that does not match is
    refused."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn((7, 64), generator=g).to(torch.bfloat16)
    w = (torch.randn((300, 64), generator=g) * 0.05).to(torch.bfloat16)
    got = ops.invariant_gemm(x, w)
    assert got.dtype == torch.bfloat16 and got.shape == (7, 300)
    assert torch.equal(got, torch.nn.functional.linear(x.float(), w.float()).to(torch.bfloat16))
    d = (got.view(torch.int16).int() - (x.double() @ w.double().t()).to(torch.bfloat16).view(torch.int16).int()).abs()
    assert int(d.max()) <= 1 and float((d == 0).float().mean()) > 0.99
    assert ops.invariant_gemm(x.float(), w.float()).dtype == torch.float32
    with pytest.raises(ValueError, match="invariant_gemm"):
        ops.invariant_gemm(x, w[:, :32])


def test_the_head_logits_reference() -> None:
    """On CPU `ops.invariant_logits` is `invariant_gemm`'s reference, then Gemma 4's softcap as its model computes it
    (three ops in the inputs' dtype) and the widening to fp32; into `out`'s first rows when given."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn((5, 64), generator=g).to(torch.bfloat16)
    w = (torch.randn((300, 64), generator=g) * 0.2).to(torch.bfloat16)
    y = ops.invariant_gemm(x, w)
    capped = gemma_model.softcap(y, 3.0)
    assert torch.equal(ops.invariant_logits(x, w), y.float())
    assert torch.equal(ops.invariant_logits(x, w, softcap=3.0), capped.float())
    assert not torch.equal(capped, y)  # the cap changes the logits at this scale
    out = torch.full((8, 300), float("nan"))
    got = ops.invariant_logits(x, w, softcap=3.0, out=out)
    assert got.data_ptr() == out.data_ptr() and torch.equal(got, capped.float()) and out[5:].isnan().all()
