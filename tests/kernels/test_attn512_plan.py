"""attn512's work planning (`kernels.attn512`; architecture.md, "Kernels"), on the CPU: the split, the item and group
tables, and the decode graphs' per-replay tables. The kernel's numerics against the reference are
tests/kernels/test_gemma_kernels.py's (GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from llm_mini_infer.kernels import attn512 as am

SMS, RESIDENT = 188, 376  # the RTX PRO 6000's SMs, and attn512's CTAs at once (2 an SM: 45 KiB of shared memory each)
G, HKV = 8, 4  # Gemma 4 31B's full layers: 32 query heads over 4 KV heads
ITEMS = 740  # Attn512's split partials there: 9 × resident // 5 + 2 × MAX_SPLITS


def direct_items(nq: np.ndarray, group: int, kv_heads: int, n_splits: int) -> np.ndarray:
    """The items of one split count, enumerated directly: (row, tile, KV head, split), the split varying fastest."""
    t = -(-nq * group // am.ROWS)
    row = np.repeat(np.arange(len(nq)), t * kv_heads * n_splits)
    starts = np.concatenate([[0], np.cumsum(t)[:-1]])
    flat = np.arange(int(t.sum()) * kv_heads * n_splits) - np.repeat(starts * kv_heads * n_splits,
                                                                      t * kv_heads * n_splits)
    split = flat % n_splits
    kvh = (flat // n_splits) % kv_heads
    tile = flat // (n_splits * kv_heads)
    return np.stack([row, tile, kvh, split], axis=1).astype(np.int32)


@pytest.mark.parametrize("nq", [[1, 1, 1], [6, 6], [8, 3, 64, 1], [130]])
@pytest.mark.parametrize("splits", [1, 2, 5, 32])
def test_uniform_items_are_the_direct_enumeration(nq, splits) -> None:
    """One split count for every group (an eager plan's): the directly enumerated items (the split word's low 16 bits),
    each carrying its group's count, and groups at multiples of it."""
    nq = np.asarray(nq, np.int64)
    items, groups = am.plan_items(nq, G, HKV, splits)
    direct = direct_items(nq, G, HKV, splits)
    assert np.array_equal(items[:, :3], direct[:, :3])
    assert np.array_equal(items[:, 3] & 0xFFFF, direct[:, 3]) and (items[:, 3] >> 16 == splits).all()
    assert np.array_equal(groups[:, 0], np.arange(len(groups)) * splits) and (groups[:, 1] == splits).all()


def test_mixed_items_and_their_groups() -> None:
    """A split count per row: each group's items consecutive, its first item and count in the group table, the rows'
    groups in (row, tile, KV head) order."""
    nq = np.asarray([6, 6, 6], np.int64)
    items, groups = am.plan_items(nq, G, HKV, [7, 1, 3])
    per_row = am.tiles(6, G) * HKV
    assert len(groups) == 3 * per_row and len(items) == per_row * (7 + 1 + 3)
    for g, (first, n) in enumerate(groups.tolist()):
        row, local = divmod(g, per_row)
        assert n == (7, 1, 3)[row]
        span = items[first:first + n]
        assert (span[:, 0] == row).all() and (span[:, 1] == local // HKV).all() and (span[:, 2] == local % HKV).all()
        assert np.array_equal(span[:, 3] & 0xFFFF, np.arange(n)) and (span[:, 3] >> 16 == n).all()
    assert groups[-1, 0] + groups[-1, 1] == len(items)


def test_the_wave_split_at_gemma_4s_decode_shapes() -> None:
    """k = 5 (a verify row: 3 tiles of 16 rows per KV head, 12 groups) and the assistant's draft rows (one query: 4
    groups), every row real: one wave of the 376 resident CTAs unless it would be under 60% full (whole-KV groups at 16
    to 18 rows), then 5 × 376 / (3 × groups) splits rounded, about 5/3 of a wave (3 at 16-18 rows: 1.5-1.7 waves). A
    sweep of split counts on SM120 put these within 2 µs of the fastest at every shape it timed (7% at one draft row),
    within 3% from 8 rows on."""
    target, draft = am.tiles(6, G) * HKV, am.tiles(1, G) * HKV
    assert (target, draft) == (12, 4)
    got = {rows: am.choose_splits(rows * target, 1 << 20, SMS, RESIDENT)
           for rows in (1, 2, 4, 8, 9, 12, 15, 16, 17, 18, 19, 24, 32)}
    assert got == {1: 31, 2: 15, 4: 7, 8: 3, 9: 3, 12: 2, 15: 2, 16: 3, 17: 3, 18: 3, 19: 1, 24: 1, 32: 1}
    for rows, s in got.items():
        n = rows * target * s
        assert n <= RESIDENT or (16 <= rows <= 18 and n <= 9 * RESIDENT // 5) or s == 1, (rows, n)
    got = {rows: am.choose_splits(rows * draft, 1 << 20, SMS, RESIDENT) for rows in (1, 2, 4, 8, 16, 24, 32, 48)}
    assert got == {1: 32, 2: 32, 4: 23, 8: 11, 16: 5, 24: 3, 32: 2, 48: 3}
    # eager plans keep MIN_SPLIT_KEYS of the longest row per split
    assert am.choose_splits(12, 2700, SMS, RESIDENT) == 2700 // am.MIN_SPLIT_KEYS


def test_split_launches_fit_the_partials() -> None:
    """On any SM count and occupancy a split launch plans at most 9 × resident // 5 items (one wave, or 3 splits of
    fewer than 0.6 × resident groups): `Attn512`'s split partials hold that and 2 × MAX_SPLITS more."""
    for sms in (1, 2, 3, 46, 84, 132, 170, 188):
        for occupancy in (1, 2, 3, 4):
            r = occupancy * sms
            for groups in range(1, r + 1):
                s = am.choose_splits(groups, 1 << 20, sms, r)
                assert s == 1 or groups * s <= 9 * r // 5, (sms, occupancy, groups, s)


def test_graph_splits_follow_the_real_rows() -> None:
    """A decode graph's replay splits its real rows' groups by their own count, not the bucket's: its padding rows'
    items (one a group, on the null page's few keys) cost next to nothing. 3 real rows of bucket 4 split 10 ways
    (the bucket's 4 rows would split 7), 5 of bucket 8 split 6 ways; within the partials buffer (`ITEMS`)."""
    per_row = 12
    for real in range(1, 65):
        s = am.bucket_splits(real, per_row, SMS, RESIDENT, ITEMS)
        assert s == min(am.choose_splits(real * per_row, 1 << 20, SMS, RESIDENT), ITEMS // (real * per_row)) or s == 1
        assert real * per_row * s <= ITEMS or s == 1
    assert am.bucket_splits(3, per_row, SMS, RESIDENT, ITEMS) == 10
    assert am.bucket_splits(5, per_row, SMS, RESIDENT, ITEMS) == 6
    assert am.bucket_splits(9, per_row, SMS, RESIDENT, ITEMS) == 3
    assert am.bucket_splits(13, per_row, SMS, RESIDENT, ITEMS) == 2
    assert am.bucket_splits(16, per_row, SMS, RESIDENT, ITEMS) == 3
    assert am.bucket_splits(18, per_row, SMS, RESIDENT, ITEMS) == 3  # 648 items: 1.7 waves
    assert am.bucket_splits(32, per_row, SMS, RESIDENT, ITEMS) == 1


def test_graph_capacity_covers_every_real_count() -> None:
    """A bucket's captured launch has items for any real row count (`bucket_capacity`), and splits whenever some count
    does; buckets whose every count makes whole-KV groups run the kernel that writes its output directly."""
    for per_row in (4, 12, 16):
        for bucket in (1, 2, 4, 8, 16, 24, 32, 48, 64):
            cap, split = am.bucket_capacity(bucket, per_row, SMS, RESIDENT, ITEMS)
            for real in range(1, bucket + 1):
                s = am.bucket_splits(real, per_row, SMS, RESIDENT, ITEMS)
                assert real * per_row * s + (bucket - real) * per_row <= cap
                if per_row == 12:
                    items, groups = am.plan_items(np.full(bucket, 6), G, HKV, [s] * real + [1] * (bucket - real))
                    assert len(items) <= cap and len(groups) == bucket * per_row
                assert split or s == 1
            assert cap <= max(ITEMS + bucket * per_row, bucket * per_row)


def test_the_fixed_split_sizes_a_query_from_its_own_position() -> None:
    """The fixed split (answer reproducibility): a query's split is 256 keys while its keys fit 32 of them, then doubles
    (at most 32 splits), whatever the context; a prefill query takes its keys whole up to PREFILL_FROM."""
    assert am.SPLIT_KEYS == 256 and am.PREFILL_FROM == 8192
    np.testing.assert_array_equal(am.split_size([0, 8191, 8192, 16383, 16384, 262143], 256),
                                  [256, 256, 512, 512, 1024, 8192])
    np.testing.assert_array_equal(am.query_splits([0, 255, 256, 2699, 4101, 8191, 8192, 262143], 256),
                                  [1, 1, 2, 11, 17, 32, 17, 32])
    # today's counts at up to 8,192 keys: a row of KV length kv took ceil(kv / 256)
    kv = np.arange(1, 8193)
    np.testing.assert_array_equal(am.query_splits(kv - 1, 256), -(-kv // 256))
    # a prefill query: whole up to 8,192 keys, past it from its own base
    np.testing.assert_array_equal(am.query_splits([8191, 8192, 32767, 131071], 2048, 8192), [1, 5, 16, 32])
    np.testing.assert_array_equal(am.query_splits([8191, 8192, 32767, 131071], 8192, 8192), [1, 2, 4, 16])


def test_a_rows_count_is_the_most_over_its_possible_positions() -> None:
    """Under MTP a verify row's queries lie anywhere from its lowest possible length to its planned one: across a size
    boundary the count is the 32 of the position just before it, not the planned length's (17 there)."""
    pos = np.arange(0, 40000)
    q = am.query_splits(pos, 256)
    for lo, hi in ((8180, 8195), (8191, 8192), (8192, 8200), (100, 106), (16380, 16390), (0, 39999)):
        assert am.range_splits(lo, hi, 256) == q[lo:hi + 1].max()
    assert am.range_splits(8187, 8195, 256) == 32 and am.query_splits(8195, 256) == 17
    # a decode bucket's per-row counts from (lowest, planned) KV lengths: past the boundary 17; a row whose 6 queries
    # (positions kv - 6 to kv - 1) straddle it, or whose lowest length lies before it, 32
    nq, ub = np.asarray([6, 6, 6, 6]), np.asarray([8205, 300, 8196, 8205])
    np.testing.assert_array_equal(am.range_splits(np.asarray([8205, 300, 8196, 8195]) - nq, ub - 1, 256),
                                  [17, 2, 32, 32])


def test_prefill_tiles_take_the_splits_their_positions_meet() -> None:
    """A prefill row's tiles of 2 positions (G = 8): one split while a tile's keys are at most PREFILL_FROM, then each
    tile its own count, a tile straddling the threshold taking its last position's."""
    nq, kv = np.asarray([8]), np.asarray([8196])  # positions 8188-8195
    first, last = am.tile_positions(nq, kv, G)
    np.testing.assert_array_equal(first, [8188, 8190, 8192, 8194])
    np.testing.assert_array_equal(last, [8189, 8191, 8193, 8195])
    np.testing.assert_array_equal(am.range_splits(first, last, 2048, 8192), [1, 1, 5, 5])
    items, groups = am.tile_items(nq, G, HKV, am.range_splits(first, last, 2048, 8192))
    assert len(groups) == 4 * HKV and list(groups[:, 1]) == [1] * 8 + [5] * 8 and len(items) == 8 + 40
    np.testing.assert_array_equal(am.tile_positions(np.asarray([1, 5]), np.asarray([10, 300]), 6, 64)[0], [9, 295])


def test_a_steps_split_items_past_the_partials_run_in_more_launches() -> None:
    """Each launch's groups' items sit within the partials when indexed from its first item; a step whose groups never
    split is one launch, however many items."""
    groups = np.stack([np.arange(100), np.ones(100, np.int64)], axis=1)
    assert am.launches(groups, 10) == [(0, 100, 0, 100)]
    n = np.asarray([3, 5, 1, 1, 8, 2, 7, 1])
    groups = np.stack([np.cumsum(n) - n, n], axis=1)
    runs = am.launches(groups, 10)
    assert runs == [(0, 10, 0, 4), (10, 10, 4, 2), (20, 8, 6, 2)]
    assert am.launches(groups, 1000) == [(0, int(n.sum()), 0, len(n))]


def test_a_split_launch_walks_every_groups_first_split_first() -> None:
    """The launch order of split items: every group's split 0, then every split 1, ..., each in the items' order (the
    items, and their partials' slots, stay group-major)."""
    items, _ = am.tile_items(np.asarray([8]), G, HKV, [1, 3, 2, 3])
    order = am.split_major(items)
    split = items[order, 3] & 0xFFFF
    assert sorted(order.tolist()) == list(range(len(items))) and (np.diff(split) >= 0).all()
    for s in range(3):
        idx = order[split == s]
        assert (np.diff(idx) > 0).all()  # within a split, the items' own order


def _fold_attn(monkeypatch, split_keys: int = am.SPLIT_KEYS, qo: int = 6) -> am.Attn512:
    """Gemma 4's full layers (32 query, 4 KV heads; 64 rows of `qo` queries) at a context of 262,144, on the CPU."""
    import torch

    from llm_mini_infer.kernels import build

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=SMS))
    monkeypatch.setattr(build, "load", lambda: None)
    rot = SimpleNamespace(cos={"full_attention": None}, sin={"full_attention": None})
    return am.Attn512(None, rot, G * HKV, HKV, 128, torch.device("cpu"), max_tokens=4096, max_rows=64, qo_per_row=qo,
                      split_keys=split_keys, max_kv=262_144 + qo)


def _verify_rows(n: int, qo: int, kv: int, prefill: tuple[int, int] | None = None) -> np.ndarray:
    """n verify rows of `qo` queries at KV length `kv` after the step, then optionally a prefill row of (queries, KV
    length after the step)."""
    rows = [(i + 1, i * qo, qo, kv) for i in range(n)]
    if prefill is not None:
        rows.append((n + 1, n * qo, prefill[0], prefill[1]))
    return np.asarray(rows, np.int32)


@pytest.mark.parametrize(("n", "folds"), [(1, False), (16, False), (19, False), (20, True), (64, True)])
def test_a_launch_merges_in_the_split_kernel_from_enough_decode_groups(n, folds, monkeypatch) -> None:
    """The last-arriver merge, under the fixed split: a step's split launch folds at `FOLD_GROUPS` (240) decode-row
    groups or more (verify rows of 1 + 5 queries: 3 tiles × 4 KV heads a row, so from 20 rows), walking its items in
    `FOLD_ORDER`; below, it keeps the merge kernel and the split-major order. Under the wave split no launch folds."""
    rows = _verify_rows(n, 6, 4100)
    a = _fold_attn(monkeypatch)
    meta = SimpleNamespace()
    a.plan(meta, parity=0, rows=rows, stage=_recording_stage()[1], fixed_rows=n)
    (run,) = meta.full_plan[4]
    assert run[4] == 1 and run[6] is folds  # split, and folded or not
    order = meta.full_plan[5][:run[1]].numpy()
    items = a.items[0][:run[1]].numpy()
    want = am.fold_order(items, am.FOLD_ORDER) if folds else am.split_major(items)
    assert np.array_equal(order, want)
    wave = _fold_attn(monkeypatch, split_keys=0)
    meta = SimpleNamespace()
    wave.plan(meta, parity=0, rows=rows, stage=_recording_stage()[1], fixed_rows=n)
    assert not any(r[6] for r in meta.full_plan[4])


@pytest.mark.parametrize("apart", [True, False])
@pytest.mark.parametrize("history", [6144, 32768])
def test_a_folding_launchs_prefill_groups_run_apart(apart, history, monkeypatch) -> None:
    """64 verify rows beside a 2,048-token chunk over a long history (its queries past `PREFILL_FROM` keys split; over
    32k the step's split items pass the partials together): with `FOLD_PREFILL_APART` the decode rows' groups fold in
    one launch and the chunk's run in one launch of their own, with the merge kernel (the partials cut each part
    apart); without, the first launch folds both. Either way the launches hold the step's groups in order, each once."""
    monkeypatch.setattr(am, "FOLD_PREFILL_APART", apart)
    a = _fold_attn(monkeypatch)
    meta = SimpleNamespace()
    rows = _verify_rows(64, 6, 4100, prefill=(2048, history + 2048))
    a.plan(meta, parity=0, rows=rows, stage=_recording_stage()[1], fixed_rows=64)
    runs = meta.full_plan[4]
    items = a.items[0].numpy()
    n_dec, n_groups = 64 * 3 * HKV, (64 * 3 + am.tiles(2048, G)) * HKV
    assert [r[2] for r in runs] == list(np.cumsum([0] + [r[3] for r in runs[:-1]]))
    assert [r[0] for r in runs] == list(np.cumsum([0] + [r[1] for r in runs[:-1]]))
    assert sum(r[3] for r in runs) == n_groups
    first = runs[0]
    assert first[6] and first[2] == 0
    if apart:
        assert len(runs) == 2 and first[3] == n_dec and (items[:first[1], 0] < 64).all()
        assert all(not r[6] and (items[r[0]:r[0] + r[1], 0] == 64).all() for r in runs[1:])
    else:
        assert first[3] > n_dec


def test_a_launch_whose_decode_groups_do_not_split_stays_whole(monkeypatch) -> None:
    """64 short verify rows (one split a group) beside a chunk whose queries split: nothing folds, and the step stays
    one launch with the merge kernel (the prefill-apart split only cuts a launch that folds)."""
    a = _fold_attn(monkeypatch)
    meta = SimpleNamespace()
    a.plan(meta, parity=0, rows=_verify_rows(64, 6, 100, prefill=(2048, 34816)), stage=_recording_stage()[1],
           fixed_rows=64)
    (run,) = meta.full_plan[4]
    assert run[4] == 1 and not run[6]


def test_a_decode_bucket_folds_by_its_own_groups(monkeypatch) -> None:
    """A decode graph's launch folds by its bucket's group count, fixed at capture whatever its real rows (the 24-row
    bucket, 288 groups, folds; the 16-row one, 192, does not), under the fixed split only."""
    for split_keys in (am.SPLIT_KEYS, 0):
        a = _fold_attn(monkeypatch, split_keys=split_keys)
        for bucket, real in ((24, 24), (24, 17), (16, 16), (64, 3)):
            meta = SimpleNamespace()
            a.plan_graph(meta, bucket=bucket, rows=_graph_rows(bucket, 6, 4100), stage=_recording_stage()[1], real=real)
            (run,) = meta.full_plan[4]
            assert run[6] is (bool(split_keys) and bucket * 3 * HKV >= am.FOLD_GROUPS), (split_keys, bucket, real)


def test_a_fold_order_walks_unsplit_groups_first_then_row_head_split() -> None:
    """`FOLD_ORDER`'s order of a launch's items: a permutation, every group of one split first, then the rest by (row,
    KV head, split, tile)."""
    items, _ = am.tile_items(np.asarray([6, 6, 1]), G, HKV, [4, 4, 4, 1, 1, 1, 2])
    order = am.fold_order(items, "unsplit-first-row-head")
    assert sorted(order.tolist()) == list(range(len(items)))
    ns = items[order, 3] >> 16
    one = int((ns <= 1).sum())
    assert (ns[:one] <= 1).all() and (ns[one:] > 1).all()
    rest = items[order[one:]]
    key = list(zip(rest[:, 0], rest[:, 2], rest[:, 3] & 0xFFFF, rest[:, 1]))
    assert key == sorted(key)
    assert am.fold_order(items, "group") is None and np.array_equal(am.fold_order(items, "split"),
                                                                   am.split_major(items))


def test_the_window_kernels_splits_cover_a_tile() -> None:
    """The sliding window on our kernel (answer reproducibility): a tile of 8 query positions sees at most window + 7
    keys, which meet at most ceil(that / split_keys) + 1 absolute splits (`kernels.attn_window`)."""
    from llm_mini_infer.kernels.attn_window import splits_per_tile

    assert splits_per_tile(1024, 8, 256) == 6 and splits_per_tile(1024, 8, 128) == 10
    assert splits_per_tile(64, 8, 16) == 6 and splits_per_tile(1024, 1, 1024) == 2
    for window, split in ((1024, 256), (64, 16), (1000, 48)):
        most = max(len(range(lo // split, (lo + window + 7 - 1) // split + 1)) for lo in range(0, 4 * split))
        assert most <= splits_per_tile(window, 8, split), (window, split, most)


def _counting_stage() -> tuple[list[int], object]:
    """A plan's `stage` that counts the int32 it puts in the runner's page-locked staging (`put32`)."""
    import torch

    used = [0]

    def stage(a):
        a = np.ascontiguousarray(a, dtype=np.int32).reshape(-1)
        used[0] += a.size
        return torch.from_numpy(a.copy())

    return used, stage


def _steps(budget: int, rows: int, qo: int, ctx: int) -> list[tuple[np.ndarray, int]]:
    """A step's rows at a context of `ctx` (slot, first token, queries, KV length after): a prefill chunk of the whole
    budget ending at several points, alone and after `rows` − 1 verify rows of `qo` queries at the context."""
    out = []
    for end in sorted({budget, ctx // 4, ctx // 2, ctx - 1000, ctx}):
        out.append((np.array([[0, 0, budget, max(end, budget)]], np.int32), 0))
        n_dec = rows - 1
        chunk = budget - n_dec * qo
        dec = [[1 + i, i * qo, qo, ctx] for i in range(n_dec)]
        out.append((np.array([*dec, [0, n_dec * qo, chunk, max(end, chunk)]], np.int32), n_dec))
    return out


@pytest.mark.parametrize("budget", [2048, 8192, 32768])
@pytest.mark.parametrize("prefill_from", [2048, 8192])
def test_a_full_attention_plan_stages_within_its_bound(budget, prefill_from) -> None:
    """Qwen3.8's full layers (24 query, 4 KV heads; 64 rows of 1 + 3 queries) at a context of 262,144: a prefill
    chunk of the whole budget ending anywhere, alone or after the verify rows, stages no more int32 than
    `FullAttention.staging_bound`, which sizes the runner's page-locked staging (the prefill split's split-major orders
    counted: a tile there takes 31 or 32 splits)."""
    import torch

    from llm_mini_infer.kernels.attn_window import FullAttention

    rows, qo, ctx = 64, 4, 262_144
    fa = FullAttention(None, 24, 4, 256, torch.device("cpu"), max_tokens=budget, max_rows=rows, max_kv=ctx + qo,
                       scale=1.0, qo_per_row=qo, prefill_from=prefill_from)
    bound = FullAttention.staging_bound(rows, budget, 6, 4, qo, fa.split_keys, ctx + qo)
    for step, fixed in _steps(budget, rows, qo, ctx):
        used, stage = _counting_stage()
        fa.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed)
        assert used[0] <= bound, (step[-1].tolist(), fixed, used[0], bound)


def test_full_attention_refuses_a_threshold_below_its_prefill_split() -> None:
    """A query between `prefill_from` and `prefill_keys` would take one split, on the unsplit kernel or in the splits by
    the tile it lands in (bits that follow its tile-mates): FullAttention refuses such a pair."""
    import torch

    from llm_mini_infer.kernels.attn_window import FullAttention

    def make(prefill_from: int, prefill_keys: int) -> FullAttention:
        return FullAttention(None, 24, 4, 256, torch.device("cpu"), max_tokens=256, max_rows=4, max_kv=4096,
                             scale=1.0, prefill_from=prefill_from, prefill_keys=prefill_keys)

    make(64, 16), make(2048, 2048)
    with pytest.raises(ValueError, match=r"prefill queries whole up to 2047 keys, below the prefill split's 2048"):
        make(2047, 2048)


@pytest.mark.parametrize("budget", [2048, 8192])
def test_an_attn512_plan_stages_within_its_bound(budget, monkeypatch) -> None:
    """Gemma 4's full layers (32 query, 4 KV heads; 64 rows of 1 + 5 queries) at a context of 262,144 under the fixed
    split: a prefill chunk alone or after the verify rows stages no more int32 than its row table and
    `Attn512.staging_bound` (the split-major orders counted), what the Gemma runner sizes its staging by; also with a
    prefill split of 16 keys (every group at 32 splits)."""
    import torch

    from llm_mini_infer.kernels import build

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=SMS))
    monkeypatch.setattr(build, "load", lambda: None)
    rot = SimpleNamespace(cos={"full_attention": None}, sin={"full_attention": None})
    rows, qo, ctx = 64, 6, 262_144
    bound = 4 * (rows + 1) + am.Attn512.staging_bound(rows, budget, G, HKV)
    for pkeys in (am.PREFILL_KEYS, 16):
        a = am.Attn512(None, rot, G * HKV, HKV, 128, torch.device("cpu"), max_tokens=budget, max_rows=rows,
                       qo_per_row=qo, split_keys=am.SPLIT_KEYS, max_kv=ctx + qo, prefill_keys=pkeys)
        for step, fixed in _steps(budget, rows, qo, ctx):
            used, stage = _counting_stage()
            a.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed)
            assert used[0] <= bound, (pkeys, step[-1].tolist(), fixed, used[0], bound)


def _recording_stage() -> tuple[list[np.ndarray], object]:
    """A plan's `stage` that records every array it is given."""
    import torch

    seen: list[np.ndarray] = []

    def stage(a):
        a = np.ascontiguousarray(a, dtype=np.int32).reshape(-1)
        seen.append(a.copy())
        return torch.from_numpy(a.copy())

    return seen, stage


def _graph_rows(bucket: int, qo: int, kv0: int) -> np.ndarray:
    """A decode bucket's row table: slot, first token, queries and KV length after, the lengths all different."""
    rows = np.zeros((bucket, 4), np.int32)
    rows[:, 0] = np.arange(bucket)
    rows[:, 1] = np.arange(bucket) * qo
    rows[:, 2] = qo
    rows[:, 3] = kv0 + 1013 * np.arange(bucket)
    return rows


def _same_graph_plan(make, bucket: int, qo: int, real_counts, lows, attr: str = "full_plan") -> None:
    """`plan_graph` of a graph-only instance and an ordinary one: the same arrays staged and the same plan."""
    import torch

    ordinary, graph_only = make(False), make(True)
    for real, low in zip(real_counts, lows):
        rows = _graph_rows(bucket, qo, 9000)
        kwargs = {}
        if real is not None:
            kwargs = {"real": real, "lb": None if low is None else rows[:, 3] - low}
        got = []
        for inst in (ordinary, graph_only):
            meta, (seen, stage) = SimpleNamespace(), _recording_stage()
            inst.plan_graph(meta, bucket=bucket, rows=rows, stage=stage, **kwargs)
            got.append((getattr(meta, attr), seen))
        (plan_a, seen_a), (plan_b, seen_b) = got
        assert len(seen_a) == len(seen_b)
        assert all(np.array_equal(x, y) for x, y in zip(seen_a, seen_b)), (bucket, real, low)
        assert len(plan_a) == len(plan_b)
        for x, y in zip(plan_a, plan_b):
            if isinstance(x, torch.Tensor):
                assert torch.equal(x, y), (bucket, real, low)
            else:
                assert x == y, (bucket, real, low)


@pytest.mark.parametrize("qo", [2, 6])
@pytest.mark.parametrize("split_keys", [am.SPLIT_KEYS, 0])
def test_a_graph_only_attn512_holds_no_eager_tables_and_plans_the_same_graphs(qo, split_keys, monkeypatch) -> None:
    """Gemma 4's full layers (32 query, 4 KV heads; 64 rows of `qo` queries), fixed or wave split: an instance for
    decode graphs only holds no eager tables (the ordinary one's follow `max_tokens`), plans no eager step, and plans
    each bucket's graph as the ordinary one does: every array staged and every table of `full_plan`, with all rows
    real, with fewer, and (fixed split) with lowest possible lengths below the planned ones."""
    import torch

    from llm_mini_infer.kernels import build

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=SMS))
    monkeypatch.setattr(build, "load", lambda: None)
    rot = SimpleNamespace(cos={"full_attention": None}, sin={"full_attention": None})

    def make(graph_only: bool) -> am.Attn512:
        return am.Attn512(None, rot, G * HKV, HKV, 128, torch.device("cpu"), max_tokens=32768, max_rows=64,
                          qo_per_row=qo, split_keys=split_keys, max_kv=262_144 + qo, graph_only=graph_only)

    ordinary, graph_only = make(False), make(True)
    for name in ("rows", "items", "orders", "groups"):
        assert len(getattr(ordinary, name)) == 2 and getattr(graph_only, name) == []
    assert ordinary.items[0].shape[0] >= 32768 // 2 and graph_only.graph_only
    with pytest.raises(RuntimeError, match="decode graphs only"):
        graph_only.plan(SimpleNamespace(), parity=0, rows=_graph_rows(2, qo, 5000), stage=_recording_stage()[1])
    for bucket in (1, 8, 64):
        reals = [None, bucket, max(1, bucket // 2), 1]
        lows = [None, None, None, 3000] if split_keys else [None] * 4
        if split_keys:
            reals, lows = [*reals, bucket], [*lows, 4000]
        _same_graph_plan(make, bucket, qo, reals, lows)


@pytest.mark.parametrize("qo", [2, 6])
def test_a_graph_only_window_attention_holds_no_eager_tables_and_plans_the_same_graphs(qo) -> None:
    """Gemma 4's sliding layers (32 query, 16 KV heads, head dim 256), the same as for `Attn512`: no eager tables, no
    eager plan, and each bucket's graph planned as the ordinary instance does."""
    import torch

    from llm_mini_infer.kernels import attn_window as aw

    def make(graph_only: bool) -> aw.WindowAttention:
        return aw.WindowAttention(None, 32, 16, 256, torch.device("cpu"), 1024, max_tokens=32768, max_rows=64,
                                  qo_per_row=qo, graph_only=graph_only)

    ordinary, graph_only = make(False), make(True)
    for name in ("rows", "items", "groups", "p_items", "kend"):
        assert len(getattr(ordinary, name)) == 2 and getattr(graph_only, name) == []
    assert ordinary.kend[0].shape[0] == 32768
    with pytest.raises(RuntimeError, match="decode graphs only"):
        graph_only.plan(SimpleNamespace(), parity=0, rows=_graph_rows(2, qo, 5000), stage=_recording_stage()[1])
    for bucket in (1, 8, 64):
        _same_graph_plan(make, bucket, qo, [None, None], [None, None], "window_plan")


@pytest.mark.parametrize("qo", [2, 6, 8])
def test_a_window_decode_launch_folds_from_enough_groups(qo) -> None:
    """The sliding layers' last-arriver merge (`kernels.attn_window`): an eager step's decode launch folds at
    `FOLD_GROUPS` (192) groups or more (16 KV heads, a verify row of up to 8 queries one tile: from 12 rows), with or
    without a prefill row beside it; a decode graph by its bucket's groups from twice that, whatever lengths its rows
    hold (the 24-row bucket folds, whose fewest real rows hold 272 groups; the 16-row one, which replays 9 real rows
    too, does not). An instance built with `share` takes its counters with its partials; one whose partials the shared
    ones cannot hold has its own, all 0."""
    import torch

    from llm_mini_infer.kernels import attn_window as aw

    assert aw.FOLD_GROUPS == 192
    cpu = torch.device("cpu")
    a = aw.WindowAttention(None, 32, 16, 256, cpu, 1024, max_tokens=8192, max_rows=64, qo_per_row=qo)
    stage = _recording_stage()[1]
    for n, folds in ((1, False), (11, False), (12, True), (64, True)):
        for prefill in (None, (2048, 6000)):
            meta = SimpleNamespace()
            a.plan(meta, parity=0, rows=_verify_rows(n, qo, 4100, prefill), stage=stage, fixed_rows=n)
            assert meta.window_plan[4] == 16 * n and meta.window_plan[-1] is folds, (n, prefill)
    for bucket, folds in ((8, False), (16, False), (24, True), (64, True)):
        for kv0 in (7, 4100):
            meta = SimpleNamespace()
            a.plan_graph(meta, bucket=bucket, rows=_graph_rows(bucket, qo, kv0), stage=stage)
            assert meta.window_plan[-1] is folds, (bucket, kv0)
    b = aw.WindowAttention(None, 32, 16, 256, cpu, 1024, max_tokens=8192, max_rows=64, qo_per_row=qo, share=a,
                           graph_only=True)
    assert b.counters is a.counters and b.o_part is a.o_part and b.ml_part is a.ml_part
    big = aw.WindowAttention(None, 32, 16, 256, cpu, 1024, max_tokens=8192, max_rows=64, qo_per_row=10, share=a)
    assert big.counters is not a.counters and big.o_part is not a.o_part
    assert big.counters.shape == (big.max_split_items,) and big.counters.dtype == torch.int32
    assert not big.counters.any() and not a.counters.any()


def _window_steps(budget: int, rows: int, qo: int) -> list[tuple[np.ndarray, int]]:
    """Sliding-layer steps: all decode rows; decode rows and one prefill chunk filling the budget; many small
    prefills; one-token prefills."""
    steps = []
    if rows * qo <= budget:
        steps.append((np.array([[i, i * qo, qo, 50_000] for i in range(rows)], np.int32), rows))
    n_dec = rows - 1
    chunk = budget - n_dec * qo
    if chunk > 0:
        dec = [[i, i * qo, qo, 50_000] for i in range(n_dec)]
        steps.append((np.array([*dec, [n_dec, n_dec * qo, chunk, chunk + 7]], np.int32), n_dec))
    per = budget // rows
    steps.append((np.array([[i, i * per, per, per + 3] for i in range(rows)], np.int32), 0))
    steps.append((np.array([[i, i, 1, 9] for i in range(rows)], np.int32), 0))
    return steps


@pytest.mark.parametrize("window", [512, 1024])
@pytest.mark.parametrize("budget", [379, 2048, 8192])
@pytest.mark.parametrize("qo", [1, 6])
def test_a_window_attention_plan_stages_within_its_bound(window, budget, qo) -> None:
    """Gemma 4's sliding layers (32 query heads over 16 KV heads, head dim 256) at the fixed split: decode rows, decode
    rows with a prefill chunk filling the budget, many small prefills and one-token prefills, with and without image
    spans, stage no more int32 than `WindowAttention.staging_bound`, which sizes the runner's page-locked staging."""
    import torch

    from llm_mini_infer.kernels import attn_window as aw

    rows = min(64, budget // qo)
    a = aw.WindowAttention(None, 32, 16, 256, torch.device("cpu"), window, max_tokens=budget, max_rows=rows,
                           qo_per_row=qo)
    bound = aw.WindowAttention.staging_bound(rows, budget, 2, 16, qo, window, aw.SPLIT_KEYS)
    for step, fixed in _window_steps(budget, rows, qo):
        for spans in (False, True):
            used, stage = _counting_stage()
            span_end = np.zeros(int(step[:, 2].sum()), np.int32) if spans else None
            a.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed, span_end=span_end)
            assert used[0] <= bound, (window, budget, qo, fixed, spans, used[0], bound)


@pytest.mark.parametrize("budget", [2048, 8192])
def test_the_gemma_runners_staging_covers_a_steps_attention_plans(budget, monkeypatch) -> None:
    """The int32 `attention_staging` sizes the Gemma runner's staging by (Gemma 4 31B: 32 heads over 4 full and 16
    sliding KV heads, 1 + 5 queries, 64 slots, a context of 262,144, MTP) is at least what a step stages: the target's
    full and sliding plans on the same rows and the drafter's full plan on one query a sample row; without our sliding
    kernel it is smaller by exactly that kernel's bound."""
    import torch

    from llm_mini_infer.kernels import attn_window as aw
    from llm_mini_infer.kernels import build
    from llm_mini_infer.runner.cuda.gemma import attention_staging

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=SMS))
    monkeypatch.setattr(build, "load", lambda: None)
    rot = SimpleNamespace(cos={"full_attention": None}, sin={"full_attention": None})
    cpu, slots, L, ctx, window = torch.device("cpu"), 64, 6, 262_144, 1024
    full = am.Attn512(None, rot, 32, 4, 128, cpu, max_tokens=budget, max_rows=slots, qo_per_row=L,
                      split_keys=am.SPLIT_KEYS, max_kv=ctx + L)
    sliding = aw.WindowAttention(None, 32, 16, 256, cpu, window, max_tokens=budget, max_rows=slots, qo_per_row=L)
    draft = am.Attn512(None, rot, 32, 4, 128, cpu, max_tokens=64, max_rows=slots, qo_per_row=1, share=full,
                       max_kv=ctx + L)
    total = attention_staging(slots, budget, 32, 4, 16, L, window, aw.SPLIT_KEYS, 0, True)
    for step, fixed in _steps(budget, slots, L, ctx):
        used, stage = _counting_stage()
        full.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed)
        sliding.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed)
        one = np.array([[i, i, 1, ctx] for i in range(slots)], np.int32)
        draft.plan(SimpleNamespace(), parity=0, rows=one, stage=stage, fixed_rows=slots)
        assert used[0] <= total, (step[-1].tolist(), fixed, used[0], total)
    assert total - attention_staging(slots, budget, 32, 4, 16, L, window, 0, 0, True) == \
        aw.WindowAttention.staging_bound(slots, budget, 2, 16, L, window, aw.SPLIT_KEYS)


@pytest.mark.parametrize("budget", [2048, 8192])
def test_the_gemma_runners_staging_covers_the_kept_rows_plan(budget, monkeypatch) -> None:
    """With the last layer on the kept rows (`runner.cuda.gemma`, at most 1 + k tokens a row), `attention_staging`
    also covers that layer's second plan, its rows and the kept tokens' indices, beside the step's full plan: each
    verify row keeps its window, a prefill row its last token."""
    import torch

    from llm_mini_infer.kernels import build
    from llm_mini_infer.runner.cuda.gemma import attention_staging

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=SMS))
    monkeypatch.setattr(build, "load", lambda: None)
    rot = SimpleNamespace(cos={"full_attention": None}, sin={"full_attention": None})
    cpu, slots, L, ctx, window = torch.device("cpu"), 64, 6, 262_144, 1024
    full = am.Attn512(None, rot, 32, 4, 128, cpu, max_tokens=budget, max_rows=slots, qo_per_row=L,
                      split_keys=am.SPLIT_KEYS, max_kv=ctx + L)
    kept = am.Attn512(None, rot, 32, 4, 128, cpu, max_tokens=slots * L, max_rows=slots, qo_per_row=L,
                      split_keys=am.SPLIT_KEYS, max_kv=ctx + L, share=full)
    with_kept = attention_staging(slots, budget, 32, 4, 16, L, window, 0, 0, False, slots * L)
    assert with_kept - attention_staging(slots, budget, 32, 4, 16, L, window, 0, 0, False) == \
        am.Attn512.staging_bound(slots, slots * L, G, HKV) + 4 * slots + slots * L
    for step, fixed in _steps(budget, slots, L, ctx):
        used, stage = _counting_stage()
        full.plan(SimpleNamespace(), parity=0, rows=step, stage=stage, fixed_rows=fixed)
        base = used[0]
        nk = np.where(np.arange(len(step)) < fixed, step[:, 2], 1)
        rows = step.copy()
        rows[:, 1], rows[:, 2] = np.cumsum(nk) - nk, nk
        stage(np.zeros(int(nk.sum()), np.int32))  # the runner stages the kept tokens' indices too
        kept.plan(SimpleNamespace(), parity=0, rows=rows, stage=stage, fixed_rows=fixed)
        assert 0 < used[0] - base <= with_kept - attention_staging(slots, budget, 32, 4, 16, L, window, 0, 0, False)
        assert used[0] <= with_kept, (step[-1].tolist(), fixed, used[0], with_kept)
