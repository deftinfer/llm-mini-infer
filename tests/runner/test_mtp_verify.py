"""MTP verification (`runner.cuda.step.mtp_verify`) called directly on CPU, on the runners' own static block
(`step._Static`) and Gemma 4's slot tables, with planted drafts and samples. Each case pins one term of the accept
scan: a verify row accepts the leading run of its drafts that equal the target's samples, carry no stop token, keep the
bonus below `max_len`, have status 0 and lie inside the row's own width. A right draft after a wrong one is never
accepted. Every case asserts each row's accepted count, every slot's `seq_len` and pending token, and each sample row's
outputs. The expected values are written out, not computed by a second scan."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from llm_mini_infer.runner.cuda.gemma import _Tables
from llm_mini_infer.runner.cuda.penalties import COUNT, TERM_PEN, PenaltyTables
from llm_mini_infer.runner.cuda.step import _NO_SAMPLE, _SAMPLE, _VERIFY, _Static, mtp_verify

K = 3  # the tables' and the static block's draft width
SLOTS = 5  # slot 0 is padding
LEN = 100  # every slot's seq_len before the step
BIG = 1 << 20  # a max_len that caps nothing (the tables start at 0, which caps every draft)
CPU = torch.device("cpu")


@dataclass
class Row:
    kind: int
    slot: int
    nq: int
    s0: int = 0  # its first sample token


@dataclass
class Step:
    s: _Static
    tb: _Tables
    a: list[int]
    ver: list[bool]
    sampled: list[bool]


def run(rows: list[Row], y: list[int], drafts: dict[int, list[int]], *, y_st: list[int] | None = None,
        stop: dict[int, list[int]] | None = None, max_len: dict[int, int] | None = None, k: int = K,
        c_row: list[int] | None = None, pen: list[int] | None = None) -> Step:
    """One verification: `rows` in plan order, the step's samples `y` (statuses `y_st`), each slot's drafts and stop
    tokens. The static block holds exactly len(y) samples, so a window that is not clamped reads past them."""
    st, rp = len(y), len(rows)
    c_row = [i for i, r in enumerate(rows) if r.kind != _NO_SAMPLE] if c_row is None else c_row
    s = _Static(max(sum(r.nq for r in rows), st), rp, st, 1 + K, K, 1, torch.float32, CPU)
    tb = _Tables(SLOTS, 1, 1, CPU, K)
    tb.seq_len.fill_(LEN)
    tb.pending.copy_(torch.arange(SLOTS) + 900)  # kept where no row samples
    tb.max_len.fill_(BIG)
    for slot, d in drafts.items():
        tb.drafts[slot, :len(d)] = torch.tensor(d)
    for slot, t in (stop or {}).items():
        tb.stop[slot, :len(t)] = torch.tensor(t)
    for slot, n in (max_len or {}).items():
        tb.max_len[slot] = n
    if pen is not None:
        tb.pen = PenaltyTables(SLOTS, 1000, CPU)
        tb.pen.terms[pen] = TERM_PEN
    for f, vals in (("r_kind", [r.kind for r in rows]), ("r_slot", [r.slot for r in rows]),
                    ("r_nq", [r.nq for r in rows]), ("r_s0", [r.s0 for r in rows]), ("c_row", c_row)):
        getattr(s, f)[:len(vals)] = torch.tensor(vals, dtype=torch.int64)
    s.y[:] = torch.tensor(y)
    s.y_st[:] = torch.tensor(y_st if y_st is not None else [0] * st)
    s.out.fill_(-7)
    a, ver, sampled = mtp_verify(s, tb, s.r_slot[:rp], rp, len(c_row), st, k)
    return Step(s, tb, a.tolist(), ver.tolist(), sampled.tolist())


def check(r: Step, a: list[int], seq_len: dict[int, int], pending: dict[int, int],
          outs: list[tuple[list[int], int]], skip_pending: tuple[int, ...] = ()) -> None:
    """The rows' accepted counts; every slot's seq_len and pending token (the slots not named unchanged); each sample
    row's outputs: its committed tokens (the first out_n of its window) and status."""
    assert r.a == a
    want_len = [seq_len.get(i, LEN) for i in range(SLOTS)]
    assert r.tb.seq_len.tolist() == want_len
    want_pend = [pending.get(i, 900 + i) for i in range(SLOTS)]
    got_pend = r.tb.pending.tolist()
    for i in skip_pending:
        want_pend[i] = got_pend[i]
    assert got_pend == want_pend
    got = [(r.s.out_tok[i, :int(r.s.out_n[i])].tolist(), int(r.s.out_st[i])) for i in range(len(outs))]
    assert got == outs


def test_a_right_draft_after_a_wrong_one_is_not_accepted() -> None:
    """Slot 1: draft 1 is wrong, draft 2 right; slot 2: draft 0 wrong, drafts 1 and 2 right. A count of all matches
    would accept 2 on each."""
    y = [10, 11, 12, 13, 20, 21, 22, 23]
    r = run([Row(_VERIFY, 1, 4, 0), Row(_VERIFY, 2, 4, 4)], y, {1: [10, 99, 12], 2: [98, 21, 22]})
    check(r, [1, 0], {1: LEN + 2, 2: LEN + 1}, {1: 11, 2: 20}, [([10, 11], 0), ([20], 0)])
    assert r.ver == [True, True] and r.sampled == [True, True]


def test_all_drafts_right_are_all_accepted() -> None:
    y = [10, 11, 12, 13]
    r = run([Row(_VERIFY, 3, 4, 0)], y, {3: [10, 11, 12]})
    check(r, [3], {3: LEN + 4}, {3: 13}, [([10, 11, 12, 13], 0)])


def test_a_stop_token_ends_the_run_and_is_the_bonus() -> None:
    """Slot 1's sample at window index 1 is its stop token: draft 1 (equal to it) is refused, so the stop token is the
    bonus; the draft after it matches too. Slot 2's own stop token comes one position later, and each row reads its own
    slot's stop tokens."""
    y = [10, 11, 12, 13, 20, 21, 22, 23]
    r = run([Row(_VERIFY, 1, 4, 0), Row(_VERIFY, 2, 4, 4)], y, {1: [10, 11, 12], 2: [20, 21, 22]},
            stop={1: [5, 11], 2: [22]})
    check(r, [1, 2], {1: LEN + 2, 2: LEN + 3}, {1: 11, 2: 22}, [([10, 11], 0), ([20, 21, 22], 0)])


@pytest.mark.parametrize("status", [1, 2])
def test_a_nonzero_status_ends_the_run_and_is_reported(status: int) -> None:
    """A non-zero status at window index 1 (a non-finite sample or an empty mask): the run stops there and the row
    reports the bonus's status. The drafts after it match too."""
    y = [10, 11, 12, 13]
    r = run([Row(_VERIFY, 1, 4, 0)], y, {1: [10, 11, 12]}, y_st=[0, status, 0, 0])
    check(r, [1], {1: LEN + 2}, {1: 11}, [([10, 11], status)])


def test_accepted_drafts_and_a_nonzero_status_at_the_bonus() -> None:
    """Two drafts accepted, then status 2 at the bonus (index 2): the row reports 2, not the status at index 0."""
    y = [10, 11, 12, 13]
    r = run([Row(_VERIFY, 1, 4, 0)], y, {1: [10, 11, 99]}, y_st=[0, 0, 2, 0])
    check(r, [2], {1: LEN + 3}, {1: 12}, [([10, 11, 12], 2)])


@pytest.mark.parametrize("cap,accepted", [(LEN + 2, 0), (LEN + 3, 1), (LEN + 4, 2), (LEN + 5, 3)])
def test_max_len_caps_the_accepted_drafts(cap: int, accepted: int) -> None:
    """Slot 2's draft j is accepted only while seq_len + 2 + j ≤ max_len − 1, so the bonus stays below max_len. Slot 1,
    in the same step, has no cap."""
    y = [20, 21, 22, 23, 10, 11, 12, 13]
    r = run([Row(_VERIFY, 1, 4, 0), Row(_VERIFY, 2, 4, 4)], y, {1: [20, 21, 22], 2: [10, 11, 12]}, max_len={2: cap})
    check(r, [3, accepted], {1: LEN + 4, 2: LEN + 1 + accepted}, {1: 23, 2: y[4 + accepted]},
          [(y[:4], 0), (y[4:5 + accepted], 0)])


def test_a_row_narrower_than_k_verifies_its_own_drafts_only() -> None:
    """Slot 1's row holds 1 draft (2 tokens) with k = 3: its window's columns 2 and 3 read the next row's samples. Its
    draft 1 equals the sample read at index 1 (its own bonus) and draft 2 the next row's first sample: neither counts.
    The last row is narrow too, and its window clamps to the step's last sample."""
    y = [10, 11, 20, 21, 22, 23, 30, 31]
    rows = [Row(_VERIFY, 1, 2, 0), Row(_VERIFY, 2, 4, 2), Row(_VERIFY, 3, 2, 6)]
    r = run(rows, y, {1: [10, 11, 20], 2: [20, 21, 22], 3: [30, 31, 31]})
    check(r, [1, 3, 1], {1: LEN + 2, 2: LEN + 4, 3: LEN + 2}, {1: 11, 2: 23, 3: 31},
          [([10, 11], 0), ([20, 21, 22, 23], 0), ([30, 31], 0)])


def test_a_decode_graph_call_with_fewer_drafts_than_the_tables() -> None:
    """A decode graph verifies v = 2 drafts with tables 3 wide: the call's k is 2, the third draft column is never read
    and the outputs' last column is never written."""
    y = [10, 11, 12, 20, 21, 22]
    rows = [Row(_VERIFY, 1, 3, 0), Row(_VERIFY, 2, 3, 3)]
    r = run(rows, y, {1: [10, 11, 99], 2: [20, 98, 22]}, k=2)
    check(r, [2, 1], {1: LEN + 3, 2: LEN + 2}, {1: 12, 2: 21}, [([10, 11, 12], 0), ([20, 21], 0)])
    assert r.s.out_tok[:2, 3].tolist() == [-7, -7]


def test_a_mixed_step_explicit_rows_and_a_verify_row() -> None:
    """A prefill chunk without a sample (slot 2), a SAMPLE row 3 tokens wide (slot 3) and a verify row (slot 1).
    The chunk advances by its n_query and keeps its pending token; the SAMPLE row advances by its n_query, its sample
    becomes pending, and it accepts nothing although its slot's drafts equal the samples its window reads. The outputs
    are the sample rows' (rows 1 and 2), in order."""
    y = [40, 10, 11, 12, 13]
    rows = [Row(_NO_SAMPLE, 2, 5, 0), Row(_SAMPLE, 3, 3, 0), Row(_VERIFY, 1, 4, 1)]
    r = run(rows, y, {1: [10, 11, 77], 2: [40, 10, 11], 3: [40, 10, 11]})
    check(r, [0, 0, 2], {1: LEN + 3, 2: LEN + 5, 3: LEN + 3}, {1: 12, 3: 40}, [([40], 0), ([10, 11, 12], 0)])
    assert r.ver == [False, False, True] and r.sampled == [False, True, True]


def test_decode_graph_padding_rows_change_nothing() -> None:
    """A decode graph pads with verify rows on slot 0 whose drafts (zeros, as the tables start) equal their samples:
    they accept nothing and no slot's seq_len moves. Slot 0's pending token is scratch."""
    y = [10, 11, 12, 13, 0, 0, 0, 0]
    rows = [Row(_VERIFY, 1, 4, 0), Row(_VERIFY, 0, 4, 4)]
    r = run(rows, y, {1: [10, 99, 12]})
    check(r, [1, 0], {1: LEN + 2}, {1: 11}, [([10, 11], 0), ([0], 0)], skip_pending=(0,))
    assert r.ver == [True, False]


def test_penalised_slots_count_their_committed_samples_only() -> None:
    """With penalties on slots 1, 3 and 4: the verify row's accepted drafts' samples and its bonus count, the rest of
    its window does not; the SAMPLE row's one sample counts; the prefill chunk without a sample counts nothing. Slot 2
    is not penalised."""
    y = [40, 10, 11, 12, 13, 50, 51, 52, 53]
    rows = [Row(_NO_SAMPLE, 4, 4, 0), Row(_SAMPLE, 3, 1, 0), Row(_VERIFY, 1, 4, 1), Row(_VERIFY, 2, 4, 5)]
    r = run(rows, y, {1: [10, 99, 12], 2: [50, 51, 52]}, pen=[1, 3, 4])
    check(r, [0, 0, 1, 3], {1: LEN + 2, 2: LEN + 4, 3: LEN + 1, 4: LEN + 4}, {1: 11, 2: 53, 3: 40},
          [([40], 0), ([10, 11], 0), ([50, 51, 52, 53], 0)])
    cnt = (r.tb.pen.cnt & COUNT).to(torch.int64)
    counted = {i: {t: int(cnt[i, t]) for t in torch.nonzero(cnt[i])[:, 0].tolist()} for i in range(SLOTS)}
    assert counted == {0: {}, 1: {10: 1, 11: 1}, 2: {}, 3: {40: 1}, 4: {}}
