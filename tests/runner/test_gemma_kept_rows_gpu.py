"""Gemma 4's last layer on the kept rows (`runner.cuda.gemma`, the module docstring: `_forward_kept`) against the stock
full forward (`GemmaRunner.kept_rows` off), bit for bit, and its fallbacks. CUDA, the kernel library and CUTLASS.

- **Forced runs** (tests/runner/test_batch_invariance_gpu.py's `run`: CUDA graphs, every step split into its forward
  and sampling graphs, MTP k = 3): request 0's final hidden states and logits at every captured position, alone and
  beside, for text, long contexts (the full layers' splits from 16 keys, a prefill query's past 64 keys: many splits
  a query), an image and text over an FP8 KV cache; the kept path ran in every case, and also with every fixed-split
  launch that holds decode rows folding its merge (`kernels.attn512.FOLD_GROUPS` 1), the kept plan's launches too.
- **Explicit steps, eagerly** (no logits hook, k = 0, the fixed split at 16 keys): each step's sample rows' final hidden
  states and logits, every row's last token's final hidden state and its NaN flag (`out_nf`), in steps mixing sampling
  and non-sampling prefill chunks and device rows; with PRECISE rows (`fp8_cold_prefill bf16`) such a step takes the
  full forward, the others the kept path.
- **Fallbacks** (the full forward): a logits hook and BF16 activations (eager steps); the wave split, BF16 projections
  and FP8 GEMMs off CUTLASS (the whole runner).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm_mini_infer.kernels import attn512 as am
from llm_mini_infer.kernels import fp8 as kfp8
from llm_mini_infer.runner.cuda.gemma import GemmaRunner

from ..support.gemma_gpu import W, cuda_runner
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture
from ..support.gemma_gpu import pair as pair  # the fixture: a BF16 target
from ..support.tiny_gemma import GREEDY, GDriver, gemma_pools
from . import test_batch_invariance_gpu as binv
from .test_batch_invariance_gpu import mm_pair as mm_pair  # the fixture

pytestmark = [pytest.mark.gpu, pytest.mark.cutlass(reason="needs a CUDA GPU, the kernel library and CUTLASS")]

CASES = {"text": ("text", {}), "long": ("long", binv.LONG), "image": ("image", {}),
         "text-kvfp8": ("text", {"kv_cache_dtype": "fp8"})}
SPLIT = dict(attn512_split_keys=16, attn512_prefill=(64, 16))  # the fixed split at small sizes: many splits a query


@pytest.fixture
def kept_count(monkeypatch):
    """The steps planned on the kept rows (`GemmaRunner._plan_kept`) once a runner is configured (not its warm-up or
    graph captures), counted across runners: [steps, of which the kept plan folds a launch]."""
    n = [0, 0]
    plan = GemmaRunner._plan_kept

    def counted(self, meta, *a, **kw):
        plan(self, meta, *a, **kw)
        if self._ready:
            n[0] += 1
            n[1] += any(r[6] for r in meta.kept[0].full_plan[4])

    monkeypatch.setattr(GemmaRunner, "_plan_kept", counted)
    return n


def _bits_equal(a, b) -> list[str]:
    bad = []
    if set(a.hidden) != set(b.hidden):
        bad.append(f"positions differ: {sorted(set(a.hidden) ^ set(b.hidden))[:5]}")
    bad += [f"hidden at {p}" for p in sorted(set(a.hidden) & set(b.hidden))
            if not np.array_equal(a.hidden[p], b.hidden[p])]
    if set(a.logits) != set(b.logits):
        bad.append("logit positions differ")
    for p in sorted(set(a.logits) & set(b.logits)):
        if not (np.array_equal(a.logits[p][0], b.logits[p][0]) and np.array_equal(a.logits[p][1], b.logits[p][1])):
            bad.append(f"logits at {p}")
    for p in sorted(set(a.images) & set(b.images)):
        if not np.array_equal(a.images[p], b.images[p]):
            bad.append(f"image rows at {p}")
    return bad


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("name", [*CASES, "long-folded"])
def test_the_kept_rows_give_the_stock_bits_in_forced_runs(name, beside, fp8_pair, mm_pair, kept_count,
                                                          monkeypatch) -> None:
    if name == "long-folded":  # every fixed-split launch with decode rows folds, the kept plan's too
        monkeypatch.setattr(am, "FOLD_GROUPS", 1)
    case, switches = CASES[name.removesuffix("-folded")]
    got = {}
    for kept in (False, True):
        monkeypatch.setattr(GemmaRunner, "kept_rows", kept)
        before, folded = kept_count
        got[kept] = binv.run(mm_pair if case == "image" else fp8_pair, case, beside, **switches)
        assert (kept_count[0] > before) is kept, (kept, kept_count[0] - before)
        if kept and beside and name.endswith("-folded"):  # beside, the kept plans hold decode rows: they fold
            assert kept_count[1] > folded
    bad = _bits_equal(got[False], got[True])
    assert len(got[False].hidden) > 10
    assert not bad, f"{len(bad)} differences, the first: {bad[:5]}"


class _Recorder:
    """Per step: the sample rows' final hidden states and logits (the model's `logits`), every row's last token's
    final hidden state and its NaN flag (`_check_rows`)."""

    def __init__(self, r, logits_too: bool = True) -> None:
        self.steps: list[dict] = []
        logits, check = r.model.logits, r._check_rows

        def rec_logits(hidden, out=None):
            y = logits(hidden, out)
            self.steps[-1]["hidden"] = hidden.clone()
            self.steps[-1]["logits"] = y.clone()
            return y

        def rec_check(full, rp):
            check(full, rp)
            s = r.static
            last = (s.r_start[:rp] + s.r_nq[:rp] - 1).clamp(min=0)
            self.steps.append({"last": full.index_select(0, last).clone(), "nf": s.out_nf[:rp].clone()})

        if logits_too:  # not under a logits hook, which calls the model's `logits` itself
            r.model.logits = rec_logits
        r._check_rows = rec_check


def _explicit(fp8_dir, kept: bool, monkeypatch, precise: bool = False, hook: bool = False, bf16: bool = False):
    """Six steps on a fresh eager runner (the fixed split at small sizes), the last layer on the kept rows or not:
    (each step's records, the steps planned on the kept rows). `precise`: the first step's two prefill rows PRECISE;
    `hook`: the driver's logits hook kept; `bf16`: every step under BF16 activations."""
    monkeypatch.setattr(GemmaRunner, "kept_rows", kept)
    pc = gemma_pools(max_num_seqs=4, budget=256, page_size=16, num_pages=256)
    r = cuda_runner(fp8_dir, pc, graphs=False, fp8_cold_prefill="bf16" if precise else "reuse", **SPLIT)
    assert (r.attn_k is not None) is kept
    rec = _Recorder(r, logits_too=not hook)
    drv = GDriver(r, pc, window=W)
    if not hook:
        r.logits_hook = None  # the recorder captures instead
    rng = np.random.default_rng(5)
    a, b, c = (rng.integers(10, 400, n).tolist() for n in (70, 33, 150))
    steps = [dict(rows=[(1, a[:40], 0, False), (2, b, 0, True, precise), (3, c[:120], 0, False, precise)],
                  admit=[(1, GREEDY), (2, GREEDY), (3, GREEDY)]),
             dict(rows=[(2, None, 33, True), (1, a[40:], 40, True), (3, c[120:], 120, True)])] + \
        [dict(rows=[(1, None, 70 + i, True), (2, None, 34 + i, True), (3, None, 150 + i, True)]) for i in range(4)]
    before = r.kept_steps
    folds = [0]
    plan = r._plan_kept

    def counted(meta, *a, **kw):
        plan(meta, *a, **kw)
        folds[0] += any(run[6] for run in meta.kept[0].full_plan[4])

    r._plan_kept = counted
    try:
        if bf16:
            with kfp8.bf16_activations():
                drv.run(steps)
        else:
            drv.run(steps)
        torch.cuda.synchronize()
        out = [{k: v.cpu() for k, v in st.items()} for st in rec.steps]
    finally:
        r.shutdown()
        torch.cuda.empty_cache()
    return out, r.kept_steps - before, folds[0]


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("precise", [False, True])
def test_the_kept_rows_give_the_stock_bits_in_explicit_eager_steps(precise, folded, fp8_pair, monkeypatch) -> None:
    """Every step's sample rows' final hidden states and logits, its rows' last tokens' final hidden states and NaN
    flags: the same bits with the last layer on the kept rows as with the stock forward; a step holding PRECISE rows
    takes the full forward."""
    if folded:
        monkeypatch.setattr(am, "FOLD_GROUPS", 1)
    got = {}
    for kept in (False, True):
        got[kept], n, folds = _explicit(fp8_pair[0], kept, monkeypatch, precise)
        assert n == (6 - precise if kept else 0), (kept, n)
        # the device rows' groups split: they fold where every launch with decode rows does (here, or a whole run's)
        assert (folds > 0) is (kept and am.FOLD_GROUPS == 1), (kept, folds)
    assert len(got[False]) == len(got[True]) == 6
    for i, (x, y) in enumerate(zip(got[False], got[True])):
        for k in ("last", "nf", "hidden", "logits"):
            assert torch.equal(x[k].view(torch.uint8), y[k].view(torch.uint8)) if x[k].dtype != torch.bool else \
                torch.equal(x[k], y[k]), (i, k)


def test_a_logits_hook_and_bf16_activations_take_the_full_forward(fp8_pair, monkeypatch) -> None:
    """An eager step under a logits hook (it reads every row's logits) or with BF16 activations runs the full
    forward."""
    for kw in ({"hook": True}, {"bf16": True}):
        _, n, _ = _explicit(fp8_pair[0], True, monkeypatch, **kw)
        assert n == 0, kw


def test_the_whole_runner_takes_the_full_forward_where_bits_are_not_shown(fp8_pair, pair, monkeypatch) -> None:
    """The wave split (batch invariance off), a BF16 checkpoint and FP8 GEMMs off CUTLASS: no kept-row plan, and the
    reason in the stats."""
    pc = gemma_pools(max_num_seqs=4, budget=256, page_size=16, num_pages=256)
    for model, kw, why in ((fp8_pair[0], {}, "the wave split"), (pair[0], SPLIT, "BF16 projections")):
        r = cuda_runner(model, pc, graphs=False, **kw)
        try:
            assert r.attn_k is None and why in r.stats["last_layer"], r.stats["last_layer"]
        finally:
            r.shutdown()
    r = cuda_runner(fp8_pair[0], pc, graphs=False, **SPLIT)
    try:
        assert r.attn_k is not None and r.stats["last_layer"] == "kept rows" and r._full_last_layer() is None
        table = kfp8.table()
        try:
            kfp8.table([*table[:-1], (kfp8.BIG, kfp8.BIG, "torch", 0)])
            assert r._full_last_layer() == "every row (FP8 GEMMs off CUTLASS)"
        finally:
            kfp8.table(table)
    finally:
        r.shutdown()
        torch.cuda.empty_cache()
