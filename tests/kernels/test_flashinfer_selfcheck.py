"""The FlashInfer self-check's reading of the plan info (`kernels/flashinfer.py`), against stand-in wrappers on CPU:
FlashInfer 0.7.7's layout (the plan info reads the same from 0.6.18) passes; a moved chunk-size offset, a missing split
flag, a missing plan argument or plans that do not alternate the wrapper's two page-locked buffers are reported (the
runner then plans uncertain lengths without a split). `check_buffers` refuses a wrapper without the two buffers, and
`_plan` counts the plans that wait for one. Then the rules a split plan for uncertain lengths follows, at k = 3 and 5,
and a sweep of the sliding layers' decode-graph plans under MTP (k up to 7, verify and drafter rows, every decode bucket
up to 64 rows) against a model of FlashInfer's CUDA-graph planner (`graph_plan`).
tests/kernels/test_flashinfer_lengths.py runs the real FlashInfer on a GPU, and checks the model against it."""

from __future__ import annotations

import functools
import itertools
import types
from collections import Counter
from typing import Any

import numpy as np
import pytest
import torch

from llm_mini_infer.kernels import flashinfer as fl

from ..support.flashinfer_plan import (
    BUCKETS,
    DEFAULT_BUCKETS,
    HKV,
    HQ,
    PS,
    QWEN_BUCKETS,
    QWEN_HKV,
    QWEN_HQ,
    GraphPlan,
    W,
    graph_plan,
)


class Event:
    """A stand-in for `torch.cuda.Event`: complete until a test says otherwise (`done`), as CUDA's is before its first
    record and as a copy on the CPU is once queued. `synchronize` is the host's wait: it counts in `syncs`."""

    def __init__(self) -> None:
        self.done, self.records, self.syncs = True, 0, 0

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.syncs += 1
        self.done = True

    def record(self) -> None:
        self.records += 1


class Pinned:
    """FlashInfer 0.7.7's double buffering of a wrapper's plans (flashinfer-ai/flashinfer#7157): two page-locked
    buffers of `size` bytes, an event for each and the index of the next. `take` is what plan() does before the
    planner writes: wait on the host for the next buffer's last copy, point `_pin_memory_int_workspace_buffer` at it;
    `planned` after its copy is queued: record the event, advance the index. `pinning` simulates another version: "one
    buffer" (0.7.2's: every plan into the buffer the caller set, the index never advances) and "no alternation" (the
    index advances, every plan takes the first buffer)."""

    def __init__(self, size: int = 4096, pinning: str = "0.7.7"):
        self.pinning = pinning
        self._pin_memory_int_workspace_buffers = [torch.zeros(size, dtype=torch.uint8) for _ in range(2)]
        self._pin_memory_copy_events = [Event(), Event()]
        self._pin_buffer_idx = 0
        self._pin_memory_int_workspace_buffer = self._pin_memory_int_workspace_buffers[0]

    def take(self) -> torch.Tensor:
        if self.pinning == "one buffer":
            return self._pin_memory_int_workspace_buffer
        i = self._pin_buffer_idx % 2
        if not self._pin_memory_copy_events[i].query():
            self._pin_memory_copy_events[i].synchronize()
        self._pin_memory_int_workspace_buffer = self._pin_memory_int_workspace_buffers[
            0 if self.pinning == "no alternation" else i]
        return self._pin_memory_int_workspace_buffer

    def planned(self) -> None:
        if self.pinning == "one buffer":
            return
        self._pin_memory_copy_events[self._pin_buffer_idx % 2].record()
        self._pin_buffer_idx += 1


class Wrapper(Pinned):
    """FlashInfer's plan() (0.7.7; the plan info reads the same from 0.6.18): a 15-entry plan info, the work items
    (query tiles times chunks) at 0, the query tile at 3, the split flag at 14, the chunk size (tokens) written at the
    offset entry 9 names into the page-locked buffer the plan takes (`Pinned`). `layout` shifts things to simulate
    another version."""

    def __init__(self, layout: str = "0.7.7", size: int = 4096, pinning: str = "0.7.7"):
        super().__init__(size, pinning)
        self.layout = layout
        self._plan_info = None

    def plan(self, qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv, d, page_size, causal=False,
             q_data_type=None, kv_data_type=None, non_blocking=True, seq_lens=None, max_token_per_sequence=None,
             fixed_split_size=None, disable_split_kv=False):
        info = [0] * 15
        pages = int(kv_indptr[-1])
        chunk = pages if disable_split_kv or not fixed_split_size else fixed_split_size
        split = int(not disable_split_kv and chunk < pages)
        off = 48
        self.take()[off:off + 4].view(torch.int32)[0] = chunk * page_size
        self.planned()
        tile = 16 if int(qo_indptr[-1]) * hq // hkv <= 16 else 64
        info[0] = -(-int(qo_indptr[-1]) * hq // hkv // tile) * -(-pages // chunk)
        info[3], info[9], info[14] = tile, off, split
        if self.layout == "offset moved":
            info[9] = off + 4
        elif self.layout == "flag moved":
            info[14], info[13] = 0, split
        elif self.layout == "longer":
            info.append(0)
        elif self.layout == "tile moved":
            info[3], info[4] = 0, tile
        elif self.layout == "work moved":
            info[0], info[1] = 0, info[0]
        self._plan_info = info


class OldWrapper(Wrapper):
    def plan(self, qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv, d, page_size, causal=False,
             q_data_type=None, kv_data_type=None, non_blocking=True, seq_lens=None, max_token_per_sequence=None,
             fixed_split_size=None):
        return super().plan(qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv, d, page_size,
                            fixed_split_size=fixed_split_size)


def attn_with(wrapper: Wrapper):
    return types.SimpleNamespace(wrappers=[wrapper], pools=types.SimpleNamespace(page_size=16), qo_per_row=4,
                                 int_workspace=torch.zeros(8, dtype=torch.uint8), hq=8, hkv=2, d=128,
                                 dtype=torch.bfloat16)


@pytest.fixture(autouse=True)
def unpinned(monkeypatch) -> None:
    """Pinning opens a CUDA context on a GPU host: the check's index tensors stay unpinned."""
    monkeypatch.setattr(fl, "_pinned32", lambda a: torch.as_tensor(np.asarray(a, np.int32)))


def test_the_0_7_7_layout_passes() -> None:
    assert fl.check_plan_info(attn_with(Wrapper())) is None


def test_other_layouts_are_reported() -> None:
    assert "chunk size at offset" in fl.check_plan_info(attn_with(Wrapper("offset moved")))
    assert "split_kv" in fl.check_plan_info(attn_with(Wrapper("flag moved")))
    assert "16 entries" in fl.check_plan_info(attn_with(Wrapper("longer")))
    assert "query tile" in fl.check_plan_info(attn_with(Wrapper("tile moved")))
    assert "work items" in fl.check_plan_info(attn_with(Wrapper("work moved")))
    assert "disable_split_kv" in fl.check_plan_info(attn_with(OldWrapper()))


def test_plans_that_do_not_alternate_their_buffers_are_reported() -> None:
    """A wrapper that plans into one buffer (0.7.2's), one that advances its index but always takes the first buffer,
    and one whose two buffers are one: the chunk size `_plan_safely` reads would not be the plan's."""
    for pinning in ("one buffer", "no alternation"):
        assert fl.check_plan_info(attn_with(Wrapper(pinning=pinning))) == \
            "a plan did not take the next of the wrapper's two page-locked buffers", pinning
    w = Wrapper()
    w._pin_memory_int_workspace_buffers[1] = w._pin_memory_int_workspace_buffers[0]
    assert fl.check_plan_info(attn_with(w)) == "two plans in a row used the same page-locked buffer"


def test_check_buffers_refuses_a_wrapper_without_two_buffers(monkeypatch) -> None:
    """`check_buffers` passes 0.7.7's wrapper, and refuses, naming 0.7.7, one without the two buffers (0.7.2's), without
    their events, with one buffer twice, or with buffers smaller than the int workspace."""
    monkeypatch.setattr(fl, "versions", lambda: {"flashinfer": "0.7.2"})
    full = fl.INT_WORKSPACE_BYTES
    fl.check_buffers(Wrapper(size=full))
    old, no_events, twice = Wrapper(size=full), Wrapper(size=full), Wrapper(size=full)
    del old._pin_memory_int_workspace_buffers
    del no_events._pin_memory_copy_events
    twice._pin_memory_int_workspace_buffers[1] = twice._pin_memory_int_workspace_buffers[0][:]
    for w in (old, no_events, twice, Wrapper(size=full - 1)):
        with pytest.raises(RuntimeError, match=r"FlashInfer 0\.7\.2: .* use flashinfer-python 0\.7\.7"):
            fl.check_buffers(w)


def test_a_plan_that_waits_for_its_buffer_is_counted(monkeypatch) -> None:
    """`_plan` counts a plan whose next buffer's last copy has not run (`buffer_waits`) and reports it to the sync
    check, before FlashInfer waits for it on the host; a plan into a buffer whose copy ran is not counted."""
    from llm_mini_infer.runner.cuda import sync_check

    reported: list[str] = []
    monkeypatch.setattr(sync_check, "blocked", reported.append)
    attn = graph_attn(4, 188, fl.FlashInferAttention, QWEN_HQ, QWEN_HKV)
    w = Wrapper()
    events = w._pin_memory_copy_events
    args = (_i32([0, 4]), _i32([0, 9]), None, _i32([1]), QWEN_HQ, QWEN_HKV, 256, PS)
    events[0].done = False  # the next buffer's copy is still queued
    attn._plan(w, *args, causal=True)
    assert attn.buffer_waits == 1 and len(reported) == 1 and "FlashInferAttention._plan" in reported[0]
    assert events[0].syncs == 1 and w._pin_buffer_idx == 1
    events[0].done = False  # the copy of the plan just made is queued
    attn._plan(w, *args, causal=True)  # the other buffer's copy ran: a queued copy of the first buffer does not count
    assert attn.buffer_waits == 1 and len(reported) == 1
    for e in events:  # each buffer's copy has run
        e.done = True
    for _ in range(3):
        attn._plan(w, *args, causal=True)
    assert attn.buffer_waits == 1 and len(reported) == 1
    assert [e.syncs for e in events] == [1, 0] and w._pin_buffer_idx == 5


def test_plans_made_through_plan_safely_are_counted(monkeypatch) -> None:
    """A decode graph's plan, made through `plan_graph` and `_plan_safely`, goes through `_plan`: with the next buffer's
    copy still queued it counts once (`buffer_waits`) and is reported to the sync check once."""
    from llm_mini_infer.runner.cuda import sync_check

    reported: list[str] = []
    monkeypatch.setattr(sync_check, "blocked", reported.append)
    attn = qwen_attn("target", 188)
    lb, ub = qwen_bounds("target", np.full(8, 3), np.zeros(8, np.int64), 8)
    w = plan_bucket(attn, 8, 4, lb, ub)
    assert attn.buffer_waits == 0 and not reported
    w._pin_memory_copy_events[w._pin_buffer_idx % 2].done = False
    plan_bucket(attn, 8, 4, lb, ub)
    assert attn.buffer_waits == 1 and len(reported) == 1


def stub_checks(monkeypatch, info: list[str | None], lengths) -> list[str]:
    """`self_check` over stand-in checks: the plan info's findings in call order, the length check's per caller
    (`lengths(attn)`). Returns the checks' calls."""
    runs: list[str] = []
    found = iter(info)
    monkeypatch.setattr(fl, "_checked", {})
    monkeypatch.setattr(fl, "_plan_info_ok", True)
    monkeypatch.setattr(fl, "versions", lambda: {"flashinfer": "0.7.7"})
    monkeypatch.setattr(fl, "check_plan_info", lambda attn: runs.append("info") or next(found))
    monkeypatch.setattr(fl, "check_lengths", lambda attn, kv_dtype: runs.append("lengths") or lengths(attn))
    return runs


def test_a_failed_self_check_fails_every_call(monkeypatch) -> None:
    """The self-check runs once per process and kind of caller, and a later call fails as the first did: a length
    rewrite that does not take, and, for a caller with decode graphs, an unreadable plan info."""
    graphs = types.SimpleNamespace(max_rows=16)
    runs = stub_checks(monkeypatch, [None], lambda attn: "the rewrite did not take")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="the rewrite did not take"):
            fl.self_check(graphs, torch.bfloat16)
    assert runs == ["info", "lengths"]
    stub_checks(monkeypatch, ["the chunk size moved"], lambda attn: None)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="decode graphs"):
            fl.self_check(graphs, torch.bfloat16)
    assert not fl._plan_info_ok


def test_a_graph_caller_is_checked_after_a_graphless_one(monkeypatch) -> None:
    """The length check of a caller with decode graphs also reads its graph wrappers' buffers: a graph-less caller's
    pass does not stand for it. The plan info is the first caller's: a later kind's finding leaves `_plan_info_ok`."""
    plain, graphs = types.SimpleNamespace(max_rows=0), types.SimpleNamespace(max_rows=16)
    runs = stub_checks(monkeypatch, [None, "the chunk size moved"],
                       lambda attn: "a wrapper's buffer is not its own" if attn.max_rows else None)
    first = fl.self_check(plain, torch.bfloat16)
    assert first == {"flashinfer": "0.7.7", "plan_info": "ok", "lengths": "ok"}
    first["lengths"] = "changed by its caller"
    assert fl.self_check(plain, torch.bfloat16)["lengths"] == "ok"  # a copy each time
    for _ in range(2):
        with pytest.raises(RuntimeError, match="a wrapper's buffer is not its own"):
            fl.self_check(graphs, torch.bfloat16)
    assert runs == ["info", "lengths"] * 2 and fl._plan_info_ok


def test_unsafe_chunks_and_safe_sizes() -> None:
    """The split rule the self-check protects: a chunk boundary inside some row's [lb, ub) is unsafe."""
    lb, ub = np.asarray([128]), np.asarray([131])
    assert fl.unsafe_chunks(lb, ub, 16, 8)
    c = fl.safe_chunk_pages(lb, ub, 16, 8)
    assert c > 8 and not fl.unsafe_chunks(lb, ub, 16, c)


def _direct_unsafe(lb: np.ndarray, ub: np.ndarray, ps: int, chunk: int) -> bool:
    """The rule without a window, stated directly: a chunk start c x chunk >= lb that the plan made, on uncertain
    rows."""
    u = lb < ub
    if not u.any():
        return False
    first = np.maximum(-(-lb[u] // (chunk * ps)), 1)
    return bool((first * chunk < -(-ub[u] // ps)).any())


def test_without_a_window_the_rule_is_the_direct_one() -> None:
    """Full attention (Qwen's layers): the kernel's chunks start at 0, so the rule is a planned chunk start between a
    row's bounds (`_direct_unsafe`), and the safe size an eager plan gets is the smallest from the plan's own up that
    has none."""
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(1, 9))
        ub = rng.integers(1, 3000, n)
        lb = np.maximum(ub - rng.integers(0, 8, n), 1)
        chunk = int(rng.integers(1, 40))
        assert fl.unsafe_chunks(lb, ub, 16, chunk) == _direct_unsafe(lb, ub, 16, chunk)
        if _direct_unsafe(lb, ub, 16, chunk):
            direct = chunk
            while direct < int((-(-ub // 16)).max()) and _direct_unsafe(lb, ub, 16, direct):
                direct += 1
            assert fl.safe_chunk_pages(lb, ub, 16, chunk) == direct


def test_a_window_caps_the_lengths_that_matter() -> None:
    """With a window, the kernel counts a row's chunks over at most window_left + query tile positions: a boundary
    between the lower and upper bound past that cap changes nothing (Gemma 4's sliding layers: 1,023 + 64)."""
    lb, ub = np.asarray([1102]), np.asarray([1105])
    assert fl.unsafe_chunks(lb, ub, 16, 23)  # without a window the boundary at 3 x 368 = 1,104 matters
    assert not fl.unsafe_chunks(lb, ub, 16, 23, window_left=1023, cta_tile_q=64)
    lb, ub = np.asarray([1038]), np.asarray([1041])  # the boundary at 1,040 lies below the cap: it matters
    assert fl.unsafe_chunks(lb, ub, 16, 65, window_left=1023, cta_tile_q=64)
    assert not fl.unsafe_chunks(lb, ub, 16, 65, window_left=1023, cta_tile_q=16)  # cap 1,039


def test_a_graph_keeps_its_split_within_its_grid() -> None:
    """16 decode rows of 65 and 66 window pages, each known within 3 positions: FlashInfer's 23 work items fit only
    chunks of 65 pages, whose boundary at 1,040 falls inside some rows' bounds, and no other chunking keeps a split
    there; the sliding layers' larger grid fits chunks of 64. An eager plan may drop the split (66: one chunk each)."""
    lay = dict(window_left=1023, cta_tile_q=64)
    ub = np.asarray([1042, 1030] * 8)
    lb = ub - 3
    assert fl.unsafe_chunks(lb, ub, 16, 65, **lay)
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=23, tiles=1, **lay) is None
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=50, tiles=1, **lay) == 64
    assert fl.safe_chunk_pages(lb, ub, 16, 65, **lay) == 66


def test_a_graph_keeps_its_split_within_its_grid_at_k_5() -> None:
    """k = 5: verify rows of 6 queries, each known within 5 positions, and the drafter's rows of one, within 10. 16
    verify rows of 65 and 66 window pages: FlashInfer's 23 work items fit only chunks of 65 pages (its own choice on
    188 SMs), whose boundary at 1,040 falls inside some rows' bounds, and no other chunking keeps a split there; the
    16-row graphs' grid (49 work items, `graph_wrapper`) fits chunks of 64. The drafter's rows whose lower bound is the
    window's 1,024 positions make 64 unsafe too: 63."""
    lay = dict(window_left=1023, cta_tile_q=64)
    ub = np.asarray([1042] * 4 + [1035] * 12)
    lb = ub - 5
    assert graph_plan(np.full(16, 6), -(-ub // 16), 1088, 188).chunk == 65  # 1,088: the 16-row graphs' row bound
    assert fl.unsafe_chunks(lb, ub, 16, 65, **lay)
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=23, tiles=1, **lay) is None
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=49, tiles=1, **lay) == 64
    ub = np.asarray([1042] * 4 + [1034] * 12)
    lb = ub - 10
    assert graph_plan(np.ones(16), -(-ub // 16), 1088, 188).chunk == 65
    assert fl.unsafe_chunks(lb, ub, 16, 65, **lay) and fl.unsafe_chunks(lb, ub, 16, 64, **lay)
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=23, tiles=1, **lay) is None
    assert fl.safe_chunk_pages(lb, ub, 16, 65, keep_split=True, max_work=49, tiles=1, **lay) == 63


# -- FlashInfer's CUDA-graph plan on CPU (0.7.7) -----------------------------------------------------------------------


class GraphWrapper(Pinned):
    """A CUDA-graph wrapper whose plan() is `graph_plan` on a GPU of `sms` SMs: the plan info, the chunk size in the
    page-locked buffer the plan takes (as `Wrapper`), the row bound and the refusals as FlashInfer's; `plans` records
    every plan."""

    def __init__(self, sms: int, *args: Any, **bufs: Any):
        super().__init__(64)
        self.sms = sms
        self._max_total_num_rows: int | None = None
        self._plan_info: list[int] | None = None
        self.plans: list[GraphPlan] = []
        self.pages: list[np.ndarray] = []  # each plan's pages per row

    def plan(self, qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv, d, page_size, *, window_left=-1,
             fixed_split_size=None, disable_split_kv=False, **kw):
        assert d == 256 and not disable_split_kv  # what `graph_plan` models
        qo, pages = np.diff(qo_indptr.numpy()), np.diff(kv_indptr.numpy())
        if self._max_total_num_rows is None:
            self._max_total_num_rows = int(qo.sum())
        assert qo.sum() <= self._max_total_num_rows  # FlashInfer raises
        p = graph_plan(qo, pages, self._max_total_num_rows, self.sms, fixed_split_size or 0, window_left=window_left,
                       hq=hq, hkv=hkv, ps=page_size)
        assert p.work <= p.padded, f"FlashInfer refuses {p.work} work items in a grid of {p.padded}: {p}"
        off = 48
        self.take()[off:off + 4].view(torch.int32)[0] = p.chunk * page_size
        self.planned()
        info = [0] * fl._PLAN_INFO_LEN
        info[fl._PLAN_PADDED], info[fl._PLAN_CTA_TILE_Q] = p.padded, p.tile
        info[fl._PLAN_CHUNK_SIZE_OFFSET], info[fl._PLAN_SPLIT_KV] = off, int(p.split)
        self._plan_info = info
        self.plans.append(p)
        self.pages.append(pages)


def graph_attn(qo: int, sms: int, cls: type = fl.FlashInferWindowAttention, hq: int = HQ, hkv: int = HKV,
               upper_bounds: bool = True) -> Any:
    """The sliding layers' attention of decode rows of `qo` queries under MTP (`upper_bounds`) without CUDA or
    FlashInfer: what `graph_wrapper`, `plan_graph` and `_plan_safely` read, set as `__init__` sets it on a GPU of `sms`
    SMs, with decode-graph wrappers that plan as FlashInfer does (`GraphWrapper`). `cls`, `hq`, `hkv`: another class
    and heads (Qwen3.8's full attention: `qwen_attn`)."""
    a = object.__new__(cls)
    a.pools, a.hq, a.hkv, a.d, a.dtype = types.SimpleNamespace(page_size=PS), hq, hkv, 256, torch.bfloat16
    a.window, a.scale, a.qo_per_row = W, 1.0, qo
    a.workspace, a.int_workspace = None, torch.zeros(8, dtype=torch.uint8)
    a.replans = a.kept = a.kept_exact = a.waited = a.unsplit = a.buffer_waits = 0
    a.g_qo = a.g_kv_indptr = a.g_last = a.g_kv_indices = torch.zeros(QWEN_BUCKETS[-1] + 1, dtype=torch.int32)
    a.g_wrappers, a.split_items = {}, 2 * sms // hkv if upper_bounds else 0
    a._cls = functools.partial(GraphWrapper, sms)
    return a


def mtp_bounds(seq: np.ndarray, slack: np.ndarray, k: int, drafter: bool) -> tuple[np.ndarray, np.ndarray]:
    """Decode rows' lowest and highest KV lengths under MTP, from the window page of each row's lowest first query, as
    `GemmaRunner._layout` and `_stage_mtp` stage them: `seq` committed positions on the host (the device is up to
    `slack` ahead: k while the previous step is in flight, else 0). A verify row of 1 + k queries holds KV
    [seq + 1 + k, seq + slack + 1 + k]; the drafter's row, one query at the last committed position, [seq + 1,
    seq + slack + k + 1]."""
    base = np.maximum(seq - W + 1, 0) // PS * PS
    lb = seq + (1 if drafter else 1 + k) - base
    return lb, lb + slack + (k if drafter else 0)


def plan_bucket(attn: Any, rows: int, qo: int, lb: np.ndarray, ub: np.ndarray, true: np.ndarray | None = None) -> Any:
    """`attn.plan_graph` of a decode bucket's rows as the runners make it (`GemmaRunner._plan_decode_graph`,
    `_drafter_meta`; `CudaRunner._plan_decode_graph`, `_chain_meta`): lb only when some row is uncertain; a plan of
    several-query rows that fits no safe split (`UnfitPlan`) made again for the rows' `true` lengths, without bounds
    (None: raised on). Returns the bucket's wrapper."""
    i32 = lambda a: torch.as_tensor(np.asarray(a, np.int32))  # noqa: E731 (host tensors; nothing is copied)

    def plan(kv: np.ndarray, lb: np.ndarray | None, waited: bool = False) -> None:
        npg = -(-kv // PS)
        attn.plan_graph(None, rows=rows, qo_indptr=i32(np.arange(rows + 1) * qo),
                        kv_indptr=i32(np.concatenate([[0], np.cumsum(npg)])), last_page_len=i32(kv - (npg - 1) * PS),
                        kv_lens=i32(kv), max_q=qo, lb=lb, waited=waited)

    try:
        plan(ub, lb if (lb < ub).any() else None)
    except fl.UnfitPlan:
        if true is None:
            raise
        assert (lb <= true).all() and (true <= ub).all()
        plan(true, None, waited=True)
    return attn.g_wrappers[rows]


def _draws(rng: np.random.Generator, rows: int, prev: int, k: int):
    """(the lengths' kind, real rows, committed positions, slack) of the decode steps of a bucket above `prev` rows (the
    rest are padding rows): long ones, past the window (every row at each offset in its first window page, then
    offsets and slack drawn per row), lengths across [0, 2 × window), and every row at one drawn length."""
    for r in range(PS):
        yield "long", rows, np.full(rows, W - 1 + r + 7 * PS), np.full(rows, k)
    for _ in range(12):
        n = int(rng.integers(prev + 1, rows + 1))
        slack = np.where(rng.random(n) < 0.75, k, 0)
        yield "long", n, rng.integers(W, 8 * W, n), slack
        yield "uniform", n, rng.integers(0, 2 * W, n), slack
        yield "equal", n, np.full(n, rng.integers(0, 2 * W)), np.full(n, k)


def test_decode_graph_replans_always_find_a_split_that_fits() -> None:
    """The sliding layers' decode graphs under MTP (k = 3, 5 and 7) on 188 SMs (an RTX PRO 6000) and 170 (an RTX 5090),
    every bucket with its padding rows, verify rows (lengths known within k) and the drafter's (within 2k), at lengths
    past the window and others: wherever FlashInfer's own plan (`graph_plan`) could lose a chunk to the true lengths,
    `plan_graph` plans again with a chunk count none changes, keeping the captured split and fitting the captured grid;
    no plan is kept or waits (contexts of a few pages are `test_gemma_short_contexts_wait_or_stay_exact`'s). The 12- and
    16-row graphs' grids hold two chunks per row (49 work items at 16 rows on 188 SMs,
    `graph_wrapper`); buckets of 24 rows or more exceed FlashInfer's split work items, so its own plans give one chunk
    per row, which no true length changes."""
    rng = np.random.default_rng(8)
    replans: Counter[tuple[int, str]] = Counter()
    for sms, k, drafter in itertools.product((188, 170), (3, 5, 7), (False, True)):
        qo = 1 if drafter else 1 + k
        for rows in BUCKETS:
            prev = max((b for b in DEFAULT_BUCKETS if b < rows), default=0)  # 16 rows: 9-16 real, as served
            attn = graph_attn(qo, sms)
            seq = np.full(rows, 3)  # the capture's plan (`_decode_capture_plan`): the row bound, unless preset
            w = plan_bucket(attn, rows, qo, *mtp_bounds(seq, np.zeros(rows, np.int64), k, drafter))
            if rows < attn.split_items < 2 * rows:  # the 12- and 16-row buckets
                assert w.plans[0].padded >= 2 * rows, (sms, k, drafter, rows, w.plans[0])
            assert (rows, sms) != (16, 188) or w.plans[0].padded == 49, (k, drafter, w.plans[0])
            for mode, n, seq, slack in _draws(rng, rows, prev, k):
                lb, ub = (np.concatenate([b, np.full(rows - n, qo)]) for b in mtp_bounds(seq, slack, k, drafter))
                before = len(w.plans)
                plan_bucket(attn, rows, qo, lb, ub)
                own, last = w.plans[before], w.plans[-1]
                ctx = (sms, k, "drafter" if drafter else "target", rows, mode, lb[:n].tolist(), ub[:n].tolist(), own)
                unsafe = fl.unsafe_chunks(lb, ub, PS, own.chunk, window_left=W - 1, cta_tile_q=own.tile)
                assert (len(w.plans) > before + 1) == unsafe, ctx  # planned again exactly where FlashInfer's was unsafe
                assert last.split and (last.tile, last.padded) == (own.tile, own.padded), (ctx, last)
                assert not fl.unsafe_chunks(lb, ub, PS, last.chunk, window_left=W - 1, cta_tile_q=last.tile), \
                    (ctx, last)
                assert np.array_equal(last.counts, fl.chunk_counts(ub, PS, last.chunk, W - 1, last.tile)), (ctx, last)
                assert rows < 24 or own.counts.max() == 1, ctx
                replans[rows, mode] += unsafe
            assert attn.kept == attn.kept_exact == attn.waited == 0, (sms, k, drafter, rows)
    assert replans[16, "long"] > 0 and replans[12, "long"] > 0, replans


def test_gemma_short_contexts_wait_or_stay_exact() -> None:
    """The sliding layers' decode graphs on contexts of a few pages (every row between 40 and 130 positions, 8 to 22
    rows; k = 3, 5 and 7; 188 and 170 SMs), which `test_decode_graph_replans_always_find_a_split_that_fits` does not
    draw. FlashInfer's own chunk is 8 pages at least, so a re-plan has chunks of 1 to 7 pages to choose from, and rows
    that end just past several of those boundaries leave none safe. The verify rows' plan is then not run: it is made
    again for the true lengths (`waited`). The drafter's stays, exact (`kept_exact`). No plan of several queries is
    left on a split a true length can change."""
    rng = np.random.default_rng(5)
    seen: Counter[tuple[bool, str]] = Counter()
    for sms, k, drafter in itertools.product((188, 170), (3, 5, 7), (False, True)):
        qo = 1 if drafter else 1 + k
        for rows in (8, 12, 16, 24):
            attn = graph_attn(qo, sms)
            w = plan_bucket(attn, rows, qo, *mtp_bounds(np.full(rows, 3), np.zeros(rows, np.int64), k, drafter))
            for _ in range(60):
                n = int(rng.integers(rows // 2 + 1, rows + 1))
                slack = np.where(rng.random(n) < 0.9, k, 0)
                lb, ub = (np.concatenate([b, np.full(rows - n, qo)])
                          for b in mtp_bounds(rng.integers(40, 131, n), slack, k, drafter))
                if not (lb < ub).any():
                    continue
                true = lb + rng.integers(0, 1 << 30, rows) % (ub - lb + 1)
                before = len(w.plans), attn.waited, attn.kept_exact
                plan_bucket(attn, rows, qo, lb, ub, true)
                ctx = (sms, k, "drafter" if drafter else "target", rows, lb[:n].tolist(), ub[:n].tolist())
                seen[drafter, _check_plan(attn, w, not drafter, lb, ub, true, before, ctx, window_left=W - 1)] += 1
            assert attn.kept == 0
    assert seen[False, "waited"] > 20 and seen[False, "fit"] > 20 and seen[False, "exact"] == 0, seen
    assert seen[True, "exact"] > 0 and seen[True, "waited"] == 0, seen


def test_the_real_classes_set_what_the_model_instances_set(monkeypatch) -> None:
    """`graph_attn` builds its instances without `__init__`. The real constructors, over a stand-in for FlashInfer's
    wrapper on the CPU and a device of 188 SMs: only an instance with decode graphs and `upper_bounds` counts
    FlashInfer's split work items, and its wrappers of 48 rows and more get the larger row bound, in the base class
    and in the window class; the counters start at 0."""
    import sys

    class Stub(Pinned):
        def __init__(self, *args: Any, **kw: Any):
            super().__init__(fl.INT_WORKSPACE_BYTES)
            self._max_total_num_rows = None

    empty = torch.empty
    monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=Stub))
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))  # no CUDA to pin for
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: types.SimpleNamespace(multi_processor_count=188))
    monkeypatch.setattr(fl, "WORKSPACE_BYTES", 64)
    monkeypatch.setattr(fl, "INT_WORKSPACE_BYTES", 64)
    pools, cpu = types.SimpleNamespace(page_size=PS), torch.device("cpu")

    def qwen(**kw: Any) -> fl.FlashInferAttention:
        return fl.FlashInferAttention(pools, QWEN_HQ, QWEN_HKV, 256, torch.bfloat16, cpu, **kw)

    target = qwen(max_rows=64, max_pages=8, qo_per_row=4, upper_bounds=True)
    assert (target.replans, target.kept, target.kept_exact, target.waited, target.unsplit, target.buffer_waits) == \
        (0,) * 6
    assert target.split_items == 94
    assert [target.graph_wrapper(rows)._max_total_num_rows for rows in (1, 32, 48, 64)] == [None, None, 1046, 1387]
    for other in (qwen(max_rows=64, max_pages=8), qwen(qo_per_row=4, upper_bounds=True)):  # the chain's; no graphs
        assert other.split_items == 0
    assert qwen(max_rows=64, max_pages=8).graph_wrapper(48)._max_total_num_rows is None
    window = fl.FlashInferWindowAttention(pools, HQ, HKV, 256, torch.bfloat16, cpu, W, max_rows=64, max_pages=8,
                                          qo_per_row=4, upper_bounds=True)
    assert window.split_items == 23 and window.graph_wrapper(16)._max_total_num_rows == 1088
    assert window.graph_wrapper(24)._max_total_num_rows is None and window.kept_exact == window.waited == 0


def test_the_real_constructor_refuses_a_wrapper_without_two_buffers(monkeypatch) -> None:
    """`FlashInferAttention.__init__` runs `check_buffers` on its wrapper: a wrapper of one buffer (0.7.2's: no buffers
    list, no events) is refused, naming the double buffering; 0.7.7's constructs."""
    import sys

    class Current(Pinned):
        def __init__(self, *args: Any, **kw: Any):
            super().__init__(fl.INT_WORKSPACE_BYTES)

    class OneBuffer:
        def __init__(self, *args: Any, **kw: Any):
            self._pin_memory_int_workspace_buffer = torch.zeros(fl.INT_WORKSPACE_BYTES, dtype=torch.uint8)

    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))
    monkeypatch.setattr(fl, "WORKSPACE_BYTES", 64)
    monkeypatch.setattr(fl, "INT_WORKSPACE_BYTES", 64)
    monkeypatch.setattr(fl, "versions", lambda: {"flashinfer": "0.7.2"})
    pools, cpu = types.SimpleNamespace(page_size=PS), torch.device("cpu")
    for cls, ok in ((Current, True), (OneBuffer, False)):
        monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=cls))
        if ok:
            assert len(fl.FlashInferAttention(pools, QWEN_HQ, QWEN_HKV, 256, torch.bfloat16, cpu).wrappers) == 2
        else:
            with pytest.raises(RuntimeError, match="double-buffer"):
                fl.FlashInferAttention(pools, QWEN_HQ, QWEN_HKV, 256, torch.bfloat16, cpu)


# -- Qwen3.8's full attention: the base class at 24 query and 4 KV heads, k = 3 ---------------------------------------

K3 = 3


def qwen_attn(role: str, sms: int) -> fl.FlashInferAttention:
    """`CudaRunner`'s FlashInfer instances without batch invariance, as `graph_attn` builds them: the target's (verify
    rows of 1 + k queries, grids with room: `upper_bounds`) or the drafter's chain's (one query a row)."""
    target = role == "target"
    return graph_attn(1 + K3 if target else 1, sms, fl.FlashInferAttention, QWEN_HQ, QWEN_HKV, upper_bounds=target)


def qwen_bounds(role: str, seq: np.ndarray, slack: np.ndarray, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """A decode bucket's lowest and highest KV lengths as `CudaRunner._layout` makes them from each real row's
    committed positions `seq` on the host and its `slack` (k while the step before is in flight): a verify row of 1 + k
    queries holds [seq + 1 + k, seq + slack + 1 + k], the chain's row, planned for its last step, [seq + 2,
    seq + slack + 2k]; then the padding rows (their own queries on the null page)."""
    lb = seq + (1 + K3 if role == "target" else 2)
    ub = seq + slack + (1 + K3 if role == "target" else 2 * K3)
    pad = np.full(rows - len(seq), 1 + K3 if role == "target" else 1)
    return np.concatenate([lb, pad]), np.concatenate([ub, pad])


def _qwen_draws(rng: np.random.Generator, rows: int, prev: int, n_each: int):
    """(the lengths' kind, committed positions per real row, slack) of a bucket's decode steps: rows that started
    together and stay within a few tokens ("wave": near 256 to 512 positions, and near 4,096 to 8,192), rows anywhere
    in a reply ("chat"), short contexts (every row between 5 and 250 positions: across a range of 100 drawn there, in
    20 to 140 and in 100 to 200), and rows that each end just under a page boundary drawn from the first 24 pages
    ("straddle")."""
    for _ in range(n_each):
        n = rows if rng.random() < 0.5 else int(rng.integers(prev + 1, rows + 1))
        slack = np.where(rng.random(n) < 0.9, K3, 0)
        yield "wave", 256 + int(rng.integers(0, 256)) + rng.integers(0, 8, n), slack
        yield "wave", 4096 + int(rng.integers(0, 4096)) + rng.integers(0, 8, n), slack
        yield "chat", rng.integers(1036, 1548, n), slack
        lo = int(rng.integers(5, 151))
        for a, b in ((lo, lo + 101), (20, 141), (100, 201)):
            yield "short", rng.integers(a, b, n), slack
        yield "straddle", rng.integers(1, 25, n) * PS - (1 + K3) - rng.integers(0, 3, n), np.full(n, K3)


def _same(a: GraphPlan, b: GraphPlan) -> bool:
    return (a.split, a.padded, a.tile, a.chunk, a.work) == (b.split, b.padded, b.tile, b.chunk, b.work) and \
        np.array_equal(a.counts, b.counts)


def _check_plan(attn: Any, w: GraphWrapper, several: bool, lb: np.ndarray, ub: np.ndarray, true: np.ndarray,
                before: tuple[int, int, int], ctx: Any, window_left: int = -1) -> str:
    """One decode plan's outcome, checked: "fit" (FlashInfer's own split or a re-plan's: no true length changes its
    chunk count), "waited" (rows of `several` queries that fit no safe split: FlashInfer's plan of the true lengths) or
    "exact" (one-query rows left on a split a true length can change)."""
    n_plans, waited, kept_exact = before
    own, last = w.plans[n_plans], w.plans[-1]
    win = dict(window_left=window_left, cta_tile_q=last.tile)
    assert own.split and last.split and (last.tile, last.padded) == (own.tile, own.padded), (ctx, own, last)
    unsafe = fl.unsafe_chunks(lb, ub, PS, last.chunk, **win)
    assert attn.kept == 0, ctx
    if attn.waited > waited:  # planned again for the true lengths, without bounds: nothing left to change
        assert several and attn.waited == waited + 1 and attn.kept_exact == kept_exact, ctx
        assert fl.unsafe_chunks(lb, ub, PS, own.chunk, **win), (ctx, own)
        assert np.array_equal(w.pages[-1], -(-true // PS)), ctx
        assert np.array_equal(last.counts, fl.chunk_counts(true, PS, last.chunk, window_left, last.tile)), (ctx, last)
        return "waited"
    if attn.kept_exact > kept_exact:  # one query a row: its partial lies where the merge reads it at any count
        assert not several and unsafe and attn.kept_exact == kept_exact + 1, ctx
        assert np.array_equal(w.pages[-1], -(-ub // PS)) and _same(last, own), (ctx, own, last)
        return "exact"
    assert not unsafe, (ctx, last)
    assert np.array_equal(last.counts, fl.chunk_counts(ub, PS, last.chunk, window_left, last.tile)), (ctx, last)
    return "fit"


@pytest.mark.parametrize("sms", [188, 170])
@pytest.mark.parametrize("role", ["target", "chain"])
def test_no_qwen_plan_of_several_queries_runs_on_an_unsafe_split(role, sms) -> None:
    """Qwen3.8's decode graphs without batch invariance under MTP (k = 3), on 188 SMs (an RTX PRO 6000) and 170 (an RTX
    5090), every decode bucket up to 64 rows and 80 with its padding rows, against the model of FlashInfer's planner:
    the target's verify rows (4 queries, each length known within 3 positions) and the chain's (one query, within 6).

    FlashInfer's own chunk is at least 128 positions, so rows a few pages long, or of near-equal lengths in a bucket
    its work items hold only once, can leave no chunk size whose count every true length keeps. No target plan then
    runs: it is planned again for the true lengths (`waited`); the chain's is exact and stays (`kept_exact`); `kept`
    never counts. The target's grids at 48 rows and more hold two chunks per row, which fits every wave and chat draw
    and every bucket of equal rows that straddle a page boundary, on both SM counts; FlashInfer's own plan does not
    change with the grid. Short contexts and rows that all straddle some page boundary still find no safe split in
    some draws, whatever the grid: those wait."""
    rng = np.random.default_rng(sms + (role == "target"))
    qo = 1 + K3 if role == "target" else 1
    seen: Counter[tuple[int, str, str]] = Counter()
    for rows in QWEN_BUCKETS:
        prev = max((b for b in QWEN_BUCKETS if b < rows), default=0)
        attn = qwen_attn(role, sms)
        w = plan_bucket(attn, rows, qo, *qwen_bounds(role, np.full(rows, 3), np.zeros(rows, np.int64), rows))
        grown = role == "target" and rows < 2 * sms // QWEN_HKV < 2 * rows
        assert grown == (role == "target" and rows >= 48) and (w.plans[0].padded >= 2 * rows) >= grown, w.plans[0]
        assert rows > 1 or w._max_total_num_rows == qo  # a row alone: the grid FlashInfer gives it
        equal = ((np.full(rows, p * PS - 1 - qo), np.full(rows, K3)) for p in (*range(1, 130), *range(130, 1025, 5)))
        draws = itertools.chain((("equal", s, k) for s, k in equal), _qwen_draws(rng, rows, prev, 40))
        for mode, seq, slack in draws:
            lb, ub = qwen_bounds(role, seq, slack, rows)
            true = lb + rng.integers(0, 1 << 30, rows) % (ub - lb + 1)
            before = len(w.plans), attn.waited, attn.kept_exact
            plan_bucket(attn, rows, qo, lb, ub, true)
            ctx = (sms, role, rows, mode, lb[:len(seq)].tolist(), ub[:len(seq)].tolist())
            own = w.plans[before[0]]
            if (lb < ub).any():  # the grid's room changes no plan of FlashInfer's own
                plain = graph_plan(np.full(rows, qo), -(-ub // PS), rows * qo, sms, window_left=-1, hq=QWEN_HQ,
                                   hkv=QWEN_HKV)
                assert (own.chunk, own.tile) == (plain.chunk, plain.tile) and (own.counts == plain.counts).all(), ctx
                seen[rows, mode, _check_plan(attn, w, role == "target", lb, ub, true, before, ctx)] += 1
    waits = Counter({(r, m): n for (r, m, what), n in seen.items() if what == "waited"})
    if role == "chain":
        assert not waits and sum(n for (_, _, what), n in seen.items() if what == "exact") > 0, seen
        return
    assert not any(n for (r, m), n in waits.items() if m in ("equal", "wave", "chat")), waits
    assert not any(n for (r, m), n in waits.items() if r <= 8), waits  # few rows: two chunks each always fit
    assert waits[64, "short"] > 0 and waits[64, "straddle"] > 0, waits
    assert any(n for (r, m), n in waits.items() if r < 48), waits  # below the grown grids too


def test_the_grown_grid_fits_what_flashinfers_own_does_not() -> None:
    """48 verify rows that end within a page of each other, half of them across the boundary of FlashInfer's own
    chunk (18 pages, 72 work items of its 94 on 188 SMs): two chunks for every row need 96. The target's grid has
    room (146) and plans chunks of 17 pages; a grid without it finds no safe split, and the plan is not run."""
    lb = np.r_[np.full(24, 284), np.full(24, 286)]
    ub = lb + K3
    true = np.full(48, 286)
    for sms in (188, 170):
        grown, plain = qwen_attn("target", sms), qwen_attn("target", sms)
        plain.split_items = 0  # as a wrapper without `upper_bounds`
        for attn in (grown, plain):
            plan_bucket(attn, 48, 4, *qwen_bounds("target", np.full(48, 3), np.zeros(48, np.int64), 48))
        w = plan_bucket(grown, 48, 4, lb, ub, true)
        assert (w.plans[1].chunk, w.plans[1].work) == (18, 72) and w.plans[1].padded == 146, w.plans[1]
        assert (w.plans[-1].chunk, w.plans[-1].work) == (17, 96) and (grown.replans, grown.waited) == (1, 0)
        with pytest.raises(fl.UnfitPlan, match="no safe KV split"):
            plan_bucket(plain, 48, 4, lb, ub)
        assert (plain.replans, plain.waited, plain.kept) == (0, 0, 0)
        w = plan_bucket(plain, 48, 4, lb, ub, true)
        assert w.plans[1].padded == 2 * sms // QWEN_HKV and (plain.replans, plain.waited, plain.kept) == (0, 1, 0)
        assert w.plans[-1].counts.tolist() == [1] * 48  # the true lengths: 18 pages each, FlashInfer's own chunk


class _OtherChunk(GraphWrapper):
    """A planner that does not take the chunk size it is asked for: one page more."""

    def plan(self, *args: Any, fixed_split_size: int | None = None, **kw: Any) -> None:
        super().plan(*args, fixed_split_size=fixed_split_size + 1 if fixed_split_size else None, **kw)


def test_a_replan_that_did_not_take_its_chunk_is_not_run() -> None:
    """`_plan_safely` reads a re-plan's chunk size back. A planner that reports another one leaves a split nobody
    checked: a graph's rows of several queries are not run on it (`UnfitPlan`), rows of one query keep the first
    plan."""
    lb = np.full(16, 255)  # FlashInfer's own chunk of 8 pages ends at 256; chunks of 9 pages are safe
    ub = lb + K3
    for role, qo in (("target", 4), ("chain", 1)):
        attn = qwen_attn(role, 188)
        w = plan_bucket(attn, 16, qo, lb, ub)
        assert [p.chunk for p in w.plans] == [8, 9] and attn.replans == 1  # a planner that takes it
        attn = qwen_attn(role, 188)
        attn._cls = functools.partial(_OtherChunk, 188)
        w = plan_bucket(attn, 16, qo, lb, ub, ub)
        if role == "target":
            assert (attn.waited, attn.kept, attn.kept_exact) == (1, 0, 0) and np.array_equal(w.pages[-1], -(-ub // PS))
            assert [p.chunk for p in w.plans] == [8, 10, 8]
        else:
            assert (attn.waited, attn.kept, attn.kept_exact) == (0, 0, 1) and _same(w.plans[-1], w.plans[0])


def test_an_eager_plan_without_a_safe_chunk_drops_the_split(monkeypatch) -> None:
    """An eager plan always has a safe chunk (one a row). Were none found, or the re-plan's chunk not the one asked
    for, the plan is made without a split, whose rows have no chunk count to change."""
    calls: list[dict[str, Any]] = []

    class Eager(Wrapper):
        def plan(self, *args: Any, **kw: Any) -> None:
            calls.append(dict(kw))
            fixed = kw.pop("fixed_split_size", None)  # FlashInfer's own chunk: 8 pages
            super().plan(*args, **kw, fixed_split_size=fixed + moved if fixed else 8)

    attn = graph_attn(4, 188, fl.FlashInferAttention, QWEN_HQ, QWEN_HKV)
    w = Eager()
    i32 = lambda a: torch.as_tensor(np.asarray(a, np.int32))  # noqa: E731
    lb, ub = np.asarray([126, 300]), np.asarray([129, 303])
    args = (i32([0, 4, 8]), i32([0, 9, 28]), None, i32([1, 15]), QWEN_HQ, QWEN_HKV, 256, PS)
    for moved, none_safe in ((0, False), (1, False), (0, True)):
        calls.clear()
        attn.replans = attn.unsplit = 0
        if none_safe:
            monkeypatch.setattr(fl, "safe_chunk_pages", lambda *a, **kw: None)
        attn._plan_safely(w, lb, ub, *args, causal=True)
        if moved or none_safe:
            assert calls[-1].get("disable_split_kv") and attn.unsplit == 1, (moved, none_safe, calls)
            assert attn.replans == (0 if none_safe else 1)
        else:
            assert calls[-1].get("fixed_split_size") == 9 and (attn.replans, attn.unsplit) == (1, 0), calls


# -- the runners' fallback over the model ----------------------------------------------------------------------------


def _i32(a: Any) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, np.int32))


def test_exact_kv_lens_reads_the_device_lengths_and_checks_the_bounds() -> None:
    from llm_mini_infer.runner.cuda.step import exact_kv_lens

    seq_len = torch.tensor([0, 280, 282, 99, 283, 290])
    lb, ub = np.asarray([284, 286, 285]), np.asarray([287, 289, 288])
    assert exact_kv_lens(seq_len, torch.tensor([1, 2, 4]), 4, lb, ub).tolist() == [284, 286, 287]
    for slots in ([1, 2, 3], [5, 2, 4]):  # below a row's bounds; above them
        with pytest.raises(RuntimeError, match="outside the host's bounds"):
            exact_kv_lens(seq_len, torch.tensor(slots), 4, lb, ub)


def test_the_qwen_runner_plans_an_unfit_bucket_again_from_the_device_lengths() -> None:
    """`CudaRunner._plan_decode_graph` over the planner's model: 48 verify rows whose bounds fit no safe split on a
    grid without room (`test_the_grown_grid_fits_what_flashinfers_own_does_not`) are planned again for the lengths the
    device holds (its `seq_len` plus the row's 4 queries), padding rows as they were; with the grid's room the bounds'
    plan stands and nothing is read."""
    from llm_mini_infer.runner.cuda.runner import CudaRunner

    lb = np.r_[np.full(24, 284), np.full(24, 286)]
    for rows in (48, 64):  # a full bucket, and one with 16 padding rows
        attn = qwen_attn("target", 188)
        attn.split_items = 0
        w = plan_bucket(attn, rows, 4, *qwen_bounds("target", np.full(rows, 3), np.zeros(rows, np.int64), rows))
        seq_len = torch.zeros(65, dtype=torch.int64)
        seq_len[1:49] = torch.as_tensor(lb - 4 + np.arange(48) % 4)  # each row's true length: its lb + 0..3
        runner = types.SimpleNamespace(ps=PS, L=4, inv=False, attn=attn, tables=types.SimpleNamespace(seq_len=seq_len),
                                       static=types.SimpleNamespace(r_slot=torch.arange(1, 65)))
        lay = types.SimpleNamespace(n=48, r_kv=lb + K3, r_kv_lb=lb)
        st = types.SimpleNamespace(put32=_i32)
        CudaRunner._plan_decode_graph(runner, None, lay, st, 0, rows)
        true = np.r_[lb + np.arange(48) % 4, np.full(rows - 48, 4)]
        assert (attn.waited, attn.kept) == (1, 0) and np.array_equal(w.pages[-1], -(-true // PS))
        if rows == 48:
            grown = qwen_attn("target", 188)
            plan_bucket(grown, 48, 4, *qwen_bounds("target", np.full(48, 3), np.zeros(48, np.int64), 48))
            runner.attn, runner.tables = grown, None  # nothing reads the device
            CudaRunner._plan_decode_graph(runner, None, lay, st, 0, 48)
            assert (grown.waited, grown.replans) == (0, 1)


def test_the_gemma_runner_plans_an_unfit_bucket_again_from_the_device_lengths(monkeypatch) -> None:
    """`GemmaRunner._plan_decode_graph` over the planner's model, on its FlashInfer sliding instance: short verify rows
    that fit no safe split are planned again for the device's lengths; and, with every plan declared unfit, rows past
    the window too, whose KV is named from their first window page (`lay.wlo`)."""
    from llm_mini_infer.runner.cuda.gemma import GemmaRunner

    k, rows = 7, 8
    qo = 1 + k

    def plan(seq: np.ndarray, adv: np.ndarray) -> tuple[Any, GraphWrapper, np.ndarray]:
        """The bucket planned through the runner for rows at committed positions `seq` (the host's), each `adv`
        further on the device. Returns the attention, its wrapper and the rows' true KV lengths from their window
        pages."""
        n = len(seq)
        attn = graph_attn(qo, 188)
        attn.g_first = torch.zeros(rows, dtype=torch.int64)
        w = plan_bucket(attn, rows, qo, *mtp_bounds(np.full(rows, 3), np.zeros(rows, np.int64), k, False))
        wlo = np.maximum(seq - W + 1, 0) // PS  # each row's first window page (`GemmaRunner._layout`)
        lb, ub = mtp_bounds(seq, np.full(n, k), k, False)
        seq_len = torch.zeros(rows + 1, dtype=torch.int64)
        seq_len[1:n + 1] = torch.as_tensor(seq + adv)
        full = types.SimpleNamespace(plan_graph=lambda *a, **kw: None)
        runner = types.SimpleNamespace(ps=PS, _attn_v={k: (attn, full)}, window_split_keys=0,
                                       tables=types.SimpleNamespace(seq_len=seq_len),
                                       static=types.SimpleNamespace(r_slot=torch.arange(1, rows + 1)))
        lay = types.SimpleNamespace(n=n, v=k, full_rows=np.zeros((n, 4), np.int32), w=(None,) * 4 + (ub,), wlo=wlo,
                                    r_kv_lb=lb + wlo * PS, r_kv=ub + wlo * PS, g_first=0)
        st = types.SimpleNamespace(put32=_i32, i=lambda o, m: torch.zeros(m, dtype=torch.int64))
        GemmaRunner._plan_decode_graph(runner, types.SimpleNamespace(), lay, st, 0, rows)
        return attn, w, np.r_[lb + adv, np.full(rows - n, qo)]

    attn, w, true = plan(np.asarray([116, 52, 68, 84, 100]), np.asarray([0, 7, 3, 1, 5]))
    assert (attn.waited, attn.kept, attn.replans) == (1, 0, 0) and np.array_equal(w.pages[-1], -(-true // PS))
    monkeypatch.setattr(fl, "unsafe_chunks", lambda *a, **kw: True)
    monkeypatch.setattr(fl, "safe_chunk_pages", lambda *a, **kw: None)
    attn, w, true = plan(np.asarray([3000, 1100, 5000, 700, 1023, 2047]), np.asarray([1, 0, 7, 2, 4, 6]))
    assert (attn.waited, attn.kept) == (1, 0) and np.array_equal(w.pages[-1], -(-true // PS))
    assert int(w.pages[-1].max()) <= -(-(W + PS + 2 * qo) // PS) + 1  # named from the window's pages, not from 0
