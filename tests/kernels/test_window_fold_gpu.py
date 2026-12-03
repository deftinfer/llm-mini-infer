"""The sliding layers' last-arriver merge (`kernels.attn_window`, `WindowAttention`, `counters`): steps run with every
decode launch folding (`FOLD_GROUPS` 1) give the bits of the same steps with none folding (the merge kernel), over
their whole output, eagerly and captured in a CUDA graph; a captured bucket replayed after its row table and its true
lengths are rewritten (fewer real rows, other lengths) gives the bits of the same table run eagerly; and many folding
launches back to back on shared counters, PDL off and on, give their references' bits. Every output is finite, every
counter 0 after each launch, each launch given the counters exactly when its plan folds, and an eager folding launch
runs the fold instantiation and no merge kernel (the profiler's kernel names).

CUDA and the kernel library only."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ..support.kernel_cases import BF, DEV, _stage, _window_setup

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

H, HKV, D, PS, W, QO = 32, 16, 256, 16, 1024, 6  # Gemma 4's sliding layers: window 1,024, 6 splits a group
LENS = [6, 30, 300, 1030, 2700, 3001, 900, 2100, 1500, 4000]  # slots 1..
LAYER = SimpleNamespace(index=0)
FOLD_KERNEL = re.compile(r"attn_window_kernel(<false, true>|ILb0ELb1E)")
PLAIN_KERNEL = re.compile(r"attn_window_kernel(<false, false>|ILb0ELb0E)")


class _Spy:
    """The kernel library, recording whether each `lmk_attn_window` call was given counters (its second-to-last
    argument)."""

    def __init__(self, lib):
        self._lib, self.folds = lib, []

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def lmk_attn_window(self, *args):
        self.folds.append(args[-2].value is not None)
        return self._lib.lmk_attn_window(*args)


@pytest.fixture
def spy(monkeypatch) -> _Spy:
    from llm_mini_infer.kernels import build

    s = _Spy(build.load())
    monkeypatch.setattr(build, "load", lambda: s)
    return s


def _attn():
    from llm_mini_infer.kernels.attn_window import WindowAttention

    pool, table = _window_setup(LENS, HKV, D, PS, seed=21)
    a = WindowAttention(SimpleNamespace(wkv=pool[None], page_size=PS), H, HKV, D, torch.device(DEV), W,
                        max_tokens=4096, max_rows=24, qo_per_row=QO, split_keys=256)
    return a, table


def _q(rows, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    n = rows[-1][1] + rows[-1][2]
    return (torch.randn(n, H, D, device=DEV) * 0.06).to(BF)


def _plan(a, table, rows, decode: int, bucket: int, true=None):
    """`rows` (slot, first token, queries, KV length planned); `true`: the KV lengths written on the device before the
    launch (MTP: rows planned for an upper bound), in a static buffer of the plan's."""
    r = np.asarray(rows, np.int32)
    meta = SimpleNamespace(wpage_table=table, fix_len=true is not None, n_rows=len(r))
    if true is not None:
        meta.kv_len_dev = torch.as_tensor(np.asarray(true), dtype=torch.int64, device=DEV)
    if bucket:
        a.plan_graph(meta, bucket=bucket, rows=r, stage=_stage)
    else:
        a.plan(meta, parity=0, rows=r, stage=_stage, fixed_rows=decode)
    return meta


def _eager(a, meta, q) -> tuple[torch.Tensor, list[str]]:
    """The launch, and the kernels it ran (the profiler's names)."""
    from torch.profiler import ProfilerActivity, profile

    out = torch.full_like(q, float("nan"))
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        a.run(meta, LAYER, q, out)
        torch.cuda.synchronize()
    return out, [e.name for e in prof.events()]


def _capture(a, meta, q) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    """A warm-up on a side stream (the kernels' attributes are set outside the capture), then the capture."""
    out = torch.full_like(q, float("nan"))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        a.run(meta, LAYER, q, out)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a.run(meta, LAYER, q, out)
    return g, out


def _check(a, spy, out, fold: bool, what, names=None) -> None:
    """After a launch: its output finite, every counter 0, every call since the last check given counters exactly when
    the plan folds, and (`names`: an eager launch's kernels) the fold instantiation without the merge kernel, or the
    other way round."""
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), what
    assert not a.counters.any(), what
    assert spy.folds and all(f is fold for f in spy.folds), (what, spy.folds)
    spy.folds.clear()
    if names is not None:
        merge = any("attn_window_merge_kernel" in n for n in names)
        folded = any(FOLD_KERNEL.search(n) for n in names)
        plain = any(PLAIN_KERNEL.search(n) for n in names)
        assert (folded, plain, merge) == (fold, not fold, not fold), (what, sorted(set(names)))


def _same(x: torch.Tensor, y: torch.Tensor) -> bool:
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


@pytest.mark.parametrize("graph", [False, True])
def test_window_last_arriver_merge_gives_the_merge_kernels_bits(graph, spy, monkeypatch) -> None:
    """Eager decode rows of 1 to 6 queries from 6 keys (empty splits) to past the window, beside prefill rows; rows of 7
    and 8 queries (a tile's 16 rows full) and of 10 (two tiles a row); rows planned 3 keys above their true lengths
    (written on the device); a decode bucket's tables with padding rows; each eagerly and captured (two replays on the
    same counters)."""
    from llm_mini_infer.kernels import attn_window as aw

    a, table = _attn()
    steps = [  # (rows (slot, first token, queries, KV length), decode rows, bucket, true lengths)
        ([(1, 0, 6, 6), (2, 6, 6, 30), (3, 12, 1, 300), (4, 13, 6, 1030), (5, 19, 3, 2700), (6, 22, 6, 3001),
          (7, 28, 6, 900), (8, 34, 6, 2100), (9, 40, 5, 1500), (10, 45, 6, 4000)], 10, 0, None),
        ([(4, 0, 6, 1030), (6, 6, 6, 3001), (2, 12, 6, 30), (8, 18, 300, 2100), (9, 318, 77, 1400)], 3, 0, None),
        ([(2, 0, 8, 30), (4, 8, 8, 1030), (6, 16, 10, 3001), (10, 26, 10, 4000), (3, 36, 7, 300), (8, 43, 8, 2100),
          (9, 51, 40, 1500)], 6, 0, None),
        ([(5, 0, 6, 2700), (10, 6, 6, 3990), (7, 12, 6, 890), (1, 18, 6, 6)], 4, 0, [2697, 3987, 887, 6]),
        ([(2, 0, 6, 30), (5, 6, 6, 2700), (10, 12, 6, 4000), (3, 18, 6, 300), (7, 24, 6, 900),
          (0, 30, 6, 6), (0, 36, 6, 6), (0, 42, 6, 6)], 8, 8, None),
    ]
    for i, (rows, decode, bucket, true) in enumerate(steps):
        q = _q(rows, 22 + i)
        got = {}
        for groups in (1 << 30, 1):
            monkeypatch.setattr(aw, "FOLD_GROUPS", groups)
            meta = _plan(a, table, rows, decode, bucket, true)
            fold = meta.window_plan[-1]
            assert fold is (groups == 1), (i, groups)
            names = None
            if not graph:
                out, names = _eager(a, meta, q)
            else:
                g, out = _capture(a, meta, q)
                out.fill_(float("nan"))
                g.replay()
                g.replay()  # a second replay on the same counters
            _check(a, spy, out, fold, (i, groups), names)
            got[groups] = out
        assert _same(got[1], got[1 << 30]), i


def test_a_captured_window_bucket_replays_after_its_rows_are_rewritten(spy, monkeypatch) -> None:
    """A decode bucket of 8 rows captured once (its rows planned 3 keys above their true lengths, which the graph
    writes from a static buffer), then replayed after `plan_graph` rewrites its row table and the buffer: the captured
    rows; 3 real rows (other slots and lengths) and 5 padding rows; 8 real rows at other lengths. Folded and not, each
    replay gives the bits of the same table at the true lengths run eagerly without the fold, and every counter is 0
    after each."""
    from llm_mini_infer.kernels import attn_window as aw

    a, table = _attn()
    replays = [  # the bucket's rows (slot, first token, queries, true KV length); padding: slot 0's null page, 6 keys
        [(2, 0, 6, 27), (5, 6, 6, 2697), (10, 12, 6, 3997), (3, 18, 6, 297), (7, 24, 6, 897), (1, 30, 6, 6),
         (4, 36, 6, 1027), (6, 42, 6, 2998)],
        [(9, 0, 6, 1497), (8, 6, 6, 2097), (10, 12, 6, 3500), *[(0, 18 + 6 * j, 6, 6) for j in range(5)]],
        [(6, 0, 6, 2950), (4, 6, 6, 1000), (2, 12, 6, 25), (8, 18, 6, 2050), (5, 24, 6, 2690), (9, 30, 6, 1490),
         (3, 36, 6, 296), (7, 42, 6, 880)],
    ]

    def planned(rows):  # 3 keys above the true lengths (padding rows exact)
        return [(s, t, n, kv + 3 * (s > 0)) for s, t, n, kv in rows]

    q = _q(replays[0], 41)
    monkeypatch.setattr(aw, "FOLD_GROUPS", 1 << 30)
    want = []
    for rows in replays:
        out, names = _eager(a, _plan(a, table, rows, 8, 8), q)
        _check(a, spy, out, False, ("eager", rows), names)
        want.append(out)
    assert not _same(want[0], want[1]) and not _same(want[0], want[2])
    for groups in (1 << 30, 1):
        monkeypatch.setattr(aw, "FOLD_GROUPS", groups)
        meta = _plan(a, table, planned(replays[0]), 8, 8, [r[3] for r in replays[0]])
        fold = meta.window_plan[-1]
        assert fold is (groups == 1), groups
        g, out = _capture(a, meta, q)
        _check(a, spy, out, fold, ("capture", groups))
        for k, rows in enumerate(replays):
            again = _plan(a, table, planned(rows), 8, 8)  # the bucket's static tables, its row table rewritten
            assert again.window_plan[-1] is fold and again.window_plan[0] is meta.window_plan[0]
            meta.kv_len_dev.copy_(torch.as_tensor([r[3] for r in rows], dtype=torch.int64))
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert not a.counters.any(), (groups, k)
            assert _same(out, want[k]), (groups, k)
        assert not spy.folds  # replays call nothing


@pytest.mark.parametrize("pdl", [False, True])
def test_folded_launches_back_to_back_on_shared_counters(pdl, spy, monkeypatch) -> None:
    """Two instances sharing partials and counters (as the runner's draft widths do: 1 + 5 and 1 + 3 queries a row)
    launch folding steps alternately, 24 of each back to back on one stream with no synchronisation between them, then
    as one captured graph of both replayed 24 times: each output gives its no-fold reference's bits, and every counter
    is 0 at the end, PDL off and on."""
    from llm_mini_infer.kernels import attn_window as aw
    from llm_mini_infer.kernels import ops
    from llm_mini_infer.kernels.attn_window import WindowAttention

    a, table = _attn()
    b = WindowAttention(a.pools, H, HKV, D, torch.device(DEV), W, max_tokens=4096, max_rows=24, qo_per_row=4,
                        split_keys=256, share=a)
    assert b.counters is a.counters and b.o_part is a.o_part and b.ml_part is a.ml_part
    rows_a = [(s, 6 * i, 6, max(6, LENS[s - 1] - 1 - i)) for i, s in enumerate(range(1, 11))]
    rows_b = [(s, 4 * i, 4, LENS[s - 1] - 2) for i, s in enumerate(range(10, 0, -1))]
    qa, qb = _q(rows_a, 51), _q(rows_b, 52)
    monkeypatch.setattr(aw, "FOLD_GROUPS", 1 << 30)
    ref_a, _ = _eager(a, _plan(a, table, rows_a, 10, 0), qa)
    ref_b, _ = _eager(b, _plan(b, table, rows_b, 10, 0), qb)
    spy.folds.clear()
    monkeypatch.setattr(aw, "FOLD_GROUPS", 1)
    ma, mb = _plan(a, table, rows_a, 10, 0), _plan(b, table, rows_b, 10, 0)
    assert ma.window_plan[-1] and mb.window_plan[-1]
    was = ops.pdl()
    try:
        assert ops.set_pdl(pdl) is pdl
        outs = []
        for _ in range(24):
            oa, ob = torch.full_like(qa, float("nan")), torch.full_like(qb, float("nan"))
            a.run(ma, LAYER, qa, oa)
            b.run(mb, LAYER, qb, ob)
            outs.append((oa, ob))
        torch.cuda.synchronize()
        assert not a.counters.any()
        assert all(_same(oa, ref_a) and _same(ob, ref_b) for oa, ob in outs)
        oa, ob = torch.full_like(qa, float("nan")), torch.full_like(qb, float("nan"))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            a.run(ma, LAYER, qa, oa)
            b.run(mb, LAYER, qb, ob)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            a.run(ma, LAYER, qa, oa)
            b.run(mb, LAYER, qb, ob)
        oa.fill_(float("nan"))
        ob.fill_(float("nan"))
        for _ in range(24):
            g.replay()
        torch.cuda.synchronize()
        assert not a.counters.any()
        assert _same(oa, ref_a) and _same(ob, ref_b)
    finally:
        ops.set_pdl(was)
    assert spy.folds and all(spy.folds)
