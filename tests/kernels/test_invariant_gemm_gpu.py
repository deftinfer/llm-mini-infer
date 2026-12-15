"""`ops.invariant_gemm` (csrc/linear.cu's `invariant_gemm`, the LM head's GEMM under batch invariance): every output's
bits depend on its row of x, its row of w and K alone. Checked through the test-only `variant` argument, every tile
shape and the kernel's own choice, at the real models' K (Gemma 4 31B's 5,376, Qwen3.8 27B's 5,120) over their whole
heads' rows and at the tiny models' K (256, 128) over theirs: every element the same at every M from 1 to 64, then
96, 128, 384, 512 and 513, from the first rows and from the last (its place among the M rows); over gathered subsets of
the head's rows in any order (1 to 65,536 of them, odd counts too); and replayed in a CUDA graph, with programmatic
dependent launch off and on. Against the fp64 product rounded once, by the repo's standard: at least 99.9% exact, not
below today's head (`models.gemma4.model.linear` for Gemma 4's K, `F.linear` for Qwen3.8's) by more than 0.01 points,
at most 0.01% of outputs further off than it by more than 16 ulps, and every output within the bound of an fp32 sum
(`kernel_cases.gemm_exactness`). `ops.invariant_logits`, the same kernel with the head's epilogue: every BF16 value
through it equals torch's softcap and widening on it, and its logits equal the GEMM's output after torch's ops at every
M, place, tile shape and gathered subset, into a caller's buffer and in a graph. CUDA only."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from llm_mini_infer.kernels import build, ops
from llm_mini_infer.kernels.launch import p as _p
from llm_mini_infer.kernels.launch import stream as _stream
from llm_mini_infer.models.gemma4.model import linear, softcap

from ..support.kernel_cases import BF, DEV, gemm_exactness

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

# (K, the head's rows, today's head GEMM): Gemma 4 31B, Qwen3.8 27B, the tiny Gemma 4 and the tiny Qwen
SHAPES = [(5_376, 262_144, linear), (5_120, 248_320, F.linear), (256, 512, linear), (128, 512, F.linear)]
MS = [*range(1, 65), 96, 128, 384, 512, 513]
ROWS = 513  # x's rows: every M above is a slice of them
VARIANTS = [None, *range(ops.INVARIANT_GEMM_VARIANTS)]  # the kernel's choice, then each tile shape


@pytest.fixture(scope="module", params=SHAPES, ids=lambda s: f"k{s[0]}")
def head(request):
    """(x [513, K], w [N, K], x @ wᵀ through tile shape 0, today's head GEMM) in BF16, the weights at a head's scale."""
    k, n, today = request.param
    g = torch.Generator(device=DEV).manual_seed(k)
    w = (torch.randn((n, k), generator=g, device=DEV) * 0.02).to(BF)
    x = torch.randn((ROWS, k), generator=g, device=DEV).to(BF)
    yield x, w, ops.invariant_gemm(x, w, variant=0), today


def test_every_tile_shape_gives_a_row_its_bits_at_any_m(head) -> None:
    """Every element at every M, from the first rows and from the last, in every tile shape and the kernel's choice,
    has the bits of the same row at M = 513 in tile shape 0."""
    x, w, full, _ = head
    for m in MS:
        for lo in sorted({0, ROWS - m}):
            for v in VARIANTS:
                assert torch.equal(ops.invariant_gemm(x[lo:lo + m], w, variant=v), full[lo:lo + m]), (m, lo, v)


@pytest.mark.parametrize("n", [1, 64, 77, 300, 1_000, 1_024, 65_536])
def test_a_gathered_subset_of_rows_has_the_whole_heads_bits(head, n) -> None:
    """The sparse head's case: `n` of the head's rows gathered in a random order (an odd count stores its outputs one
    at a time), at several M and in every tile shape: each output has the bits of its row's column of the whole head."""
    x, w, full, _ = head
    n = min(n, len(w))
    g = torch.Generator(device=DEV).manual_seed(n)
    idx = torch.randperm(len(w), generator=g, device=DEV)[:n]
    sub = w.index_select(0, idx)
    for m in (1, 6, 64, 384, 513):
        want = full[:m].index_select(1, idx)
        for v in VARIANTS:
            assert torch.equal(ops.invariant_gemm(x[:m], sub, variant=v), want), (m, v)


@pytest.fixture(params=[False, True], ids=["serialized", "pdl"])
def pdl(request) -> bool:
    """The kernel library's PDL flag (csrc/common.cuh), off then on; the conftest restores it after the test."""
    assert ops.set_pdl(request.param) is request.param
    return request.param


def test_a_graph_replays_the_eager_bits(head, pdl) -> None:
    """Captured in a CUDA graph (its output allocated in the graph's pool) and replayed on other rows: the eager bits,
    in the kernel's choice and two tile shapes."""
    x, w, full, _ = head
    for m, v in ((24, None), (24, 0), (384, 4), (7, 5)):
        xs = x[:m].clone()
        ops.invariant_gemm(xs, w, variant=v)  # its tile shape's shared memory set before the capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = ops.invariant_gemm(xs, w, variant=v)
        xs.copy_(x[ROWS - m:])
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, full[ROWS - m:]), (m, v)


@pytest.mark.parametrize("m", [1, 6, 64, 384])
def test_at_least_as_exact_as_todays_head(head, m) -> None:
    """Against the fp64 product (over every head row up to 6 rows of x, where 0.01 points is 25 outputs or more, else
    over the head's first 16,384 rows), by the repo's standard: at least 99.9% of the outputs equal it rounded once to
    BF16, not fewer than today's head on the same inputs by more than 0.01 points; at most 0.01% more than 16 ulps off
    and further off than today's head; every output within the bound any fp32 summation order keeps
    (`kernel_cases.gemm_exactness`; the largest distances, printed, are a near-cancelling sum's and are not
    compared)."""
    x, w, full, today = head
    cols = len(w) if m <= 6 else min(16_384, len(w))
    r = gemm_exactness(full[:m, :cols], today(x[:m], w)[:, :cols], x[:m], w[:cols])
    print(f"m {m} K {x.shape[1]}: {r}")
    assert r["got_exact"] >= max(0.999, r["old_exact"] - 1e-4) and r["worse"] <= 1e-4 and r["outside"] == 0, r


def test_the_wrappers_edges() -> None:
    """What the kernel does not take falls back to `F.linear` (another dtype, a K off the 64-element stages, an input
    off 16 bytes, the kernels off), and a forced tile shape there or out of range is refused; a strided x (rows 16-byte
    aligned) takes the kernel with the contiguous rows' bits; M = 0 gives an empty result; the launcher's table has
    `INVARIANT_GEMM_VARIANTS` shapes."""
    g = torch.Generator(device=DEV).manual_seed(3)
    w = (torch.randn((300, 128), generator=g, device=DEV) * 0.05).to(BF)
    x = torch.randn((5, 128), generator=g, device=DEV).to(BF)
    assert torch.equal(ops.invariant_gemm(x.float(), w.float()), F.linear(x.float(), w.float()))
    x96, w96 = x[:, :96].contiguous(), w[:, :96].contiguous()
    assert torch.equal(ops.invariant_gemm(x96, w96), F.linear(x96, w96))
    off = torch.empty(5 * 128 + 1, dtype=BF, device=DEV)[1:].view(5, 128)
    off.copy_(x)
    assert off.data_ptr() % 16 and torch.equal(ops.invariant_gemm(off, w), F.linear(off, w))
    ops.enabled(False)
    try:
        assert torch.equal(ops.invariant_gemm(x, w), F.linear(x, w))
    finally:
        ops.enabled(True)
    for bad in ((x96, w96, 0), (x, w, -1), (x, w, ops.INVARIANT_GEMM_VARIANTS)):
        with pytest.raises(ValueError, match="variant"):
            ops.invariant_gemm(bad[0], bad[1], variant=bad[2])
    with pytest.raises(ValueError, match="invariant_gemm"):
        ops.invariant_gemm(x, w[:, :64])
    wide = torch.randn((5, 128 + 64), generator=g, device=DEV).to(BF)[:, 64:]
    assert wide.stride(0) == 192 and torch.equal(ops.invariant_gemm(wide, w), ops.invariant_gemm(wide.contiguous(), w))
    assert ops.invariant_gemm(x[:0], w).shape == (0, 300)
    out = torch.empty((5, 300), dtype=BF, device=DEV)
    lib = build.load()
    for v, rc in ((ops.INVARIANT_GEMM_VARIANTS - 1, 0), (ops.INVARIANT_GEMM_VARIANTS, -1)):
        assert lib.lmk_invariant_gemm(_p(x), 128, _p(w), 128, _p(out), 300, 5, 300, 128, v, 0, 0.0, 0.0,
                                      _stream(x)) == rc, v


def _capped(y: torch.Tensor, cap: float | None) -> torch.Tensor:
    """torch's ops after the head's GEMM: Gemma 4's BF16 softcap (`models.gemma4.model.softcap`), the widening."""
    return softcap(y, cap).float() if cap else y.float()


@pytest.mark.parametrize("cap", [None, 30.0, 3.0, 50.0, 30.72])
def test_the_logits_epilogue_is_torchs_ops_on_every_bf16_value(cap) -> None:
    """Every BF16 bit pattern as the GEMM's output (x one-hot rows, each row of w one value at k = 0): the epilogue's
    logits equal torch's ops on `invariant_gemm`'s output (a NaN where it is), in every tile shape: the division by a
    host scalar, tanh and the product, each rounded to BF16, then widened (30.72: a cap whose reciprocal fp32 cannot
    hold, as torch takes it)."""
    w = torch.zeros((65_536, 64), dtype=BF, device=DEV)
    w[:, 0] = torch.arange(65_536, dtype=torch.int32, device=DEV).to(torch.int16).view(BF)
    x = torch.zeros((3, 64), dtype=BF, device=DEV)
    x[:, 0] = 1.0
    want = _capped(ops.invariant_gemm(x, w), cap)
    nan = want.isnan()
    assert nan.any() and not nan.all()
    for v in VARIANTS:
        got = ops.invariant_logits(x, w, softcap=cap, variant=v)
        assert got.dtype == torch.float32 and torch.equal(got.isnan(), nan), v
        assert torch.equal(got[~nan], want[~nan]), (v, int((got[~nan] != want[~nan]).sum()))


@pytest.mark.parametrize("cap", [None, 30.0])
def test_the_logits_are_the_gemms_after_torchs_ops(head, cap) -> None:
    """At several M from the first rows and the last, in every tile shape, and over gathered subsets (odd ones store
    one output at a time): `invariant_logits` equals torch's ops on the GEMM's output, row for row and column for
    column."""
    x, w, full, _ = head
    want = _capped(full, cap)
    for m in (1, 6, 64, 384, 513):
        for lo in sorted({0, ROWS - m}):
            for v in VARIANTS:
                assert torch.equal(ops.invariant_logits(x[lo:lo + m], w, softcap=cap, variant=v), want[lo:lo + m]), \
                    (m, lo, v)
    g = torch.Generator(device=DEV).manual_seed(7)
    for n in (77, 1_024):
        idx = torch.randperm(len(w), generator=g, device=DEV)[:min(n, len(w))]
        for v in VARIANTS:
            got = ops.invariant_logits(x[:6], w.index_select(0, idx), softcap=cap, variant=v)
            assert torch.equal(got, want[:6].index_select(1, idx)), (n, v)


def test_the_logits_go_into_a_buffer_and_replay_in_a_graph(pdl) -> None:
    """Into a caller's fp32 buffer (the logprobs' rows: more rows than M, and a row stride wider than N): its first M
    rows, returned, the rest untouched; captured in a CUDA graph with the buffer and replayed on other rows."""
    g = torch.Generator(device=DEV).manual_seed(5)
    w = (torch.randn((1_000, 256), generator=g, device=DEV) * 0.05).to(BF)
    x = torch.randn((40, 256), generator=g, device=DEV).to(BF)
    store = torch.full((32, 1_064), float("nan"), device=DEV)
    buf = store[:, :1_000]
    assert buf.stride(0) == 1_064
    got = ops.invariant_logits(x[:24], w, softcap=30.0, out=buf)
    assert got.data_ptr() == buf.data_ptr() and torch.equal(got, _capped(ops.invariant_gemm(x[:24], w), 30.0))
    assert store[24:].isnan().all() and store[:, 1_000:].isnan().all()
    xs = x[:24].clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.invariant_logits(xs, w, softcap=30.0, out=buf)
    xs.copy_(x[16:])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(store[:24, :1_000], _capped(ops.invariant_gemm(x[16:], w), 30.0))


def test_the_logits_wrappers_edges() -> None:
    """Where the kernel does not take the inputs (the kernels off, another dtype, a buffer with another layout), torch's
    ops on the GEMM's fallback; the buffer's first rows still hold the result."""
    g = torch.Generator(device=DEV).manual_seed(9)
    w = (torch.randn((300, 128), generator=g, device=DEV) * 0.05).to(BF)
    x = torch.randn((5, 128), generator=g, device=DEV).to(BF)
    ops.enabled(False)
    try:
        assert torch.equal(ops.invariant_logits(x, w, softcap=30.0), _capped(F.linear(x, w), 30.0))
    finally:
        ops.enabled(True)
    assert torch.equal(ops.invariant_logits(x.float(), w.float()), F.linear(x.float(), w.float()))
    cols = torch.full((300, 8), float("nan"), device=DEV).t()  # unit row stride: not the kernel's layout
    got = ops.invariant_logits(x, w, softcap=30.0, out=cols)
    assert torch.equal(got, _capped(ops.invariant_gemm(x, w), 30.0)) and cols[5:].isnan().all()
