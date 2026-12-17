"""Admission that counts what a request will come to hold (`dev.scheduler.admission_need`; architecture.md, "The
scheduler"), against the validating fake runner: every run checks each request's output against the fake's
prediction, and the accounting at every turn."""

from __future__ import annotations

import numpy as np
import pytest

from llm_mini_infer.engine.messages import FinishReason
from llm_mini_infer.sched.scheduler import ADMISSION_NEEDS, RECENT_REPLIES, REPLY_CLIP, Scheduler, derive_admission_need

from ..support.harness import ADMISSION_NEED_ENV, Harness, Spec
from ..support.sched_cases import VOCAB, shared, stem
from ..support.window_workloads import harness as window_harness


def closed_loop(h: Harness, specs: list[Spec], clients: int, max_turns: int = 50_000) -> list[int]:
    """`clients` requests outstanding at all times, a new one as one finishes (a load's closed loop); returns the
    running requests after each turn."""
    queue, live, running = list(specs), set(), []
    while h.turn < max_turns:
        while queue and len(live) < clients:
            s = queue.pop(0)
            h.add(s)
            live.add(s.rid)
        report = h.core.step()
        if report is not None:
            h.collect(report)
        h.sched.check_accounting()
        running.append(h.sched.num_running)
        live = {r for r in live if not h.results[r].finish}
        h.turn += 1
        if not queue and not live and not h.core.busy:
            return running
    raise AssertionError(f"not idle after {max_turns} turns")


def recomputed(s: Scheduler) -> int:
    """Tokens computed again: those readmissions computed."""
    return s.recomputed_tokens


def issue(need: str, num_pages: int) -> Harness:
    """#53's reproduction: 12 requests of 200 prompt tokens and 120 output tokens at 12 slots."""
    specs = [Spec(rid=i, prompt_len=200, max_tokens=120, seed=i, ignore_eos=True) for i in range(12)]
    return Harness(max_model_len=512, page_size=16, max_num_seqs=12, num_pages=num_pages, specs=specs,
                   admission_need=need)


def twin(need: str, num_pages: int, k: int = 0, n: int = 48, **kw) -> tuple[Harness, list[Spec]]:
    """Gemma 4 31B's chat load at a quarter of its positions: a window of 256 in 4-position window pages, 80-position
    full pages, prompts of 262 tokens and replies of 64, 16 slots."""
    specs = [Spec(rid=i, prompt_len=262, max_tokens=64, seed=1000 + i, ignore_eos=True) for i in range(n)]
    extra = dict(mtp_k=k, draft_kv=False) if k else {}
    h = window_harness(specs, window=256, page_size=4, full=80, num_pages=num_pages, max_tokens=512,
                       max_model_len=1024, max_num_seqs=16, admission_need=need, **extra, **kw)
    return h, specs


@pytest.mark.parametrize("pages", [2000, 110])
def test_the_issues_reproduction(pages) -> None:
    """#53: the small pool preempted. Counting the replies, nothing is preempted or computed again; counting the known
    tokens alone, fewer requests are preempted, at the decode rows' growth. With pages enough no value defers an
    admission and the plans are those without the rule."""
    runs = {}
    for need in ("off", "sequence", "traffic"):
        h = issue(need, pages)
        h.run(check_every_turn=True)
        h.check()
        runs[need] = h
    off, seq, on = runs["off"].sched, runs["sequence"].sched, runs["traffic"].sched
    if pages == 110:
        assert off.num_preemptions > 0 and recomputed(off) > 0
        assert on.num_preemptions == recomputed(on) == 0 and on.admissions_deferred > 0
        assert 0 < seq.num_preemptions <= off.num_preemptions // 2 and seq.preempted_by == [seq.num_preemptions, 0]
        assert on.page_waits_by[0] >= on.admissions_deferred
    else:
        assert on.admissions_deferred == seq.admissions_deferred == 0
        assert runs["off"].plans == runs["traffic"].plans == runs["sequence"].plans


@pytest.mark.parametrize(("k", "pages"), [(0, 760), (0, 830), (5, 725), (5, 795)])
def test_a_window_pool_that_preempted_no_longer_does(pages, k) -> None:
    """The twin's closed loop at page counts where admitting on the first chunk preempted: the decode rows' crossing
    of a full page takes the pages that requests still in prefill needed (a running prefill's chunk then preempts),
    and readmissions recompute. With the rule, none, and as many tokens a step."""
    out = {}
    for need in ("off", "traffic"):
        h, specs = twin(need, pages, k, n=96)
        closed_loop(h, specs, 16)
        h.check()
        out[need] = h.sched
    off, on = out["off"], out["traffic"]
    assert off.num_preemptions > 0 and on.num_preemptions == 0 and recomputed(on) == 0 < recomputed(off)
    assert on.generation_tokens == off.generation_tokens


def own_pages(s: Scheduler, slot: int) -> int:
    """The pages the request in `slot` holds of its own: its full pages past its hit's, and its window pages from its
    first own one on (`Scheduler.wown0`)."""
    req = s.slot_req[slot]
    own = int(s.num_pages[slot]) - (req.hit // s.ps - int(bool(s.draft_kv and req.hit and not req.hit % s.ps)))
    if s.window:
        own += int(s.num_wpages[slot] - max(s.wlo[slot], s.wown0[slot]))
    return own


@pytest.mark.parametrize("geometry", ["plain", "plain-mtp", "window", "window-mtp", "window-images"])
def test_the_need_covers_what_a_request_comes_to_hold(geometry) -> None:
    """Under "reply", with replies that run to max_tokens: the pages a request holds of its own at each turn never
    exceed the need its admission counted, over hits on a shared prefix and readmissions after preemption, and over
    bidirectional image spans that a chunk takes whole past the chunk cap (Gemma 4's)."""
    k = 3 if geometry.endswith("mtp") else 0
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(48, 20 + 7 * i, i), max_tokens=30 + 9 * i, seed=300 + i,
                  ignore_eos=True, arrive=3 * i, preempt_at=40 + 5 * i if i % 4 == 1 else None) for i in range(12)]
    if geometry == "window-images":
        specs = [Spec(rid=i, prompt_len=0, prompt=stem(i, 90), max_tokens=20 + 3 * i, seed=300 + i, ignore_eos=True,
                      arrive=2 * i, images=[(10, 16, 16, 50 + i)]) for i in range(10)]
        h = window_harness(specs, window=16, page_size=4, full=20, num_pages=400, max_tokens=96, max_model_len=256,
                           max_num_seqs=3, chunk_cap=8, bidirectional=True, encoder_rows=512, encoder_budget=128,
                           admission_need="reply")
    elif geometry.startswith("window"):
        h = window_harness(specs, window=16, page_size=4, full=20, num_pages=400, max_tokens=64, max_model_len=256,
                           max_num_seqs=4, mtp_k=k, draft_kv=False, admission_need="reply")
    else:
        h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=400, max_num_seqs=4, max_tokens=64,
                    max_model_len=256, checkpoint_slots=8, grid=8, mtp_k=k, admission_need="reply")
    s = h.sched
    counted: dict[int, int] = {}  # aid -> its need at the last point (its peak)
    need = s._admission_need

    def spy(req, m):
        n = need(req, m)
        counted[s._next_aid] = int(n[-1])
        return n

    s._admission_need = spy
    schedule, held = s._schedule, {}

    def watch():
        plan = schedule()
        for slot in np.flatnonzero(s.aid > 0).tolist():
            aid = int(s.aid[slot])
            held[aid] = max(held.get(aid, 0), own_pages(s, slot))
        return plan

    s._schedule = watch
    h.run(check_every_turn=True)
    h.check()
    checked = [aid for aid in held if aid in counted]
    assert len(checked) >= 8, "too few admissions counted with something running"
    assert all(held[aid] <= counted[aid] for aid in checked), {a: (held[a], counted[a]) for a in checked}
    if geometry == "window-images":  # its prompt's peak is counted with chunks past the cap: not tight
        assert s.encoder_images > 0
    else:  # tight; drafts: two pages of slack
        assert min(counted[aid] - held[aid] for aid in checked) <= (2 if k else 0)


def test_a_lone_request_is_admitted_whatever_it_may_hold() -> None:
    """A request whose reply could outgrow the pool is admitted when nothing runs, with the cache full of other
    requests' prefixes, and a second one waits for it; both finish as without the rule. A prompt the pool cannot hold
    is refused, as without it."""
    warm = [Spec(rid=i, prompt_len=0, prompt=stem(i, 60), max_tokens=4, seed=i) for i in range(3)]
    big = [Spec(rid=10 + i, prompt_len=0, prompt=stem(10 + i, 40), max_tokens=400, seed=10 + i, eos_after=12,
                arrive=60 + i) for i in range(2)]
    never = [Spec(rid=99, prompt_len=0, prompt=stem(99, 320), max_tokens=4, seed=99, arrive=5)]  # past the pool
    h = Harness(specs=warm + big + never, vocab=VOCAB, page_size=4, num_pages=80, max_num_seqs=4, max_tokens=64,
                max_model_len=512, checkpoint_slots=4, grid=8, admission_need="traffic")
    s = h.sched
    h.run(check_every_turn=True)
    h.check(failed_ok=True)
    assert h.rejected == {99} and h.results[99].finish == FinishReason.ERROR  # refused, as before
    assert s.cache.evicted_pages > 0  # the prefixes filled the pool
    assert s.admissions_deferred > 0 and s.num_preemptions == 0
    assert all(len(h.results[sp.rid].tokens) == 13 for sp in big)


def reference_room(s: Scheduler) -> np.ndarray:
    """`Scheduler._admission_room` recounted request by request."""
    r, ps = s.reserve, s.ps
    wcap = -(-(s.window + r + s.wps - 2) // s.wps) if s.window else 0
    # free: the pages no running request's table holds, less the window pages only the cache holds on a running
    # request's path in a window another request resumed from or below which the tree forks
    tables = {p for req in s.slot_req if req is not None for p in [*req.pages, *(q for q in req.wpages if q)]}
    free = s.kv.num_pages - 1 - len(tables)
    kept: set[int] = set()  # the pages of windows other requests may resume from, on the running requests' paths
    locked: dict[int, int] = {}  # the tree's pages on those paths: how many running requests' paths hold each
    for req in s.slot_req:
        node, path = (req.lock if req is not None else None), set()
        while node is not None:
            if not node.dead:  # a rollback removed it: the tree holds none of its pages
                path |= {*node.pages, node.tail} - {0}  # a node's partial tail is the next one's first page
                if s.window and node.ckpt and (node.served or s.cache.forks(node)):
                    kept |= set(s.windows.get(node.ckpt)[1])
            node = node.parent
        for p in path:
            locked[p] = locked.get(p, 0) + 1
    free -= len((kept | set(locked)) - tables)
    rows, prefill = [], []
    for slot, req in enumerate(s.slot_req):
        if req is None:
            continue
        n_out, left = int(s.n_out[slot]), int(s.max_out[slot] - s.n_out[slot])
        known = req.prompt_len + n_out
        share = min(max(left, 0), REPLY_CLIP)
        if s.need_mode == 1:
            share = 0
        elif s.need_mode == 3 and not req.ignore_eos:
            share = min(share, max(s.reply_tokens - n_out, 0))
        end = known + share
        own0, wlo = int(s.wown0[slot]), int(s.wlo[slot])

        def at(n: int, own0: int = own0) -> int:
            pages = -(-(n + r) // ps)
            return pages + (min(-(-(n + r) // s.wps) - own0, wcap) if s.window else 0)

        others = [p for other in s.slot_req if other is not None and other is not req
                  for p in [*other.pages, *(q for q in other.wpages if q)]]
        own_w = [q for q in req.wpages[max(wlo, own0):] if q and q not in others and q not in kept]
        held = int(s.num_pages[slot]) + len(own_w)  # its window pages: those it holds alone
        if s.decoding[slot]:  # its finish frees what no other running request holds or locks
            freed = sum(1 for p in req.pages if p not in others and p not in kept and locked.get(p, 0) < 2) + len(own_w)
            rows.append((left, held, freed, lambda t, known=known, end=end, at=at: at(min(known + t, end))))
            continue
        floor = at(known)  # in prefill: at the prompt's end, decoding from there one token a step, never finished
        if s.window:
            total = int(s.total[slot])
            chunk = min(total - int(s.num_sched[slot]), s.max_tokens,
                        (1 << 40 if s.bidi and req.images else s.chunk_cap) or 1 << 40)
            seq = -(-(total + r) // s.wps)
            pcap = -(-(s.window + chunk + r + s.wps - 2) // s.wps)
            floor = max(floor, -(-(total + r) // ps) + min(seq - wlo, pcap, seq - own0))
        prefill.append((held, lambda t, known=known, end=end, at=at, floor=floor: max(floor, at(min(known + t, end)))))
    grid = [*sorted({left for left, _, _, _ in rows}), 1 << 40]
    return np.asarray([free - sum(max(f(g) - held, 0) for held, f in prefill)
                       - sum(-freed if left < g else max(f(g) - held, 0) for left, held, freed, f in rows)
                       for g in grid], np.int64)


@pytest.mark.parametrize("geometry", ["plain", "window"])
def test_the_room_is_recounted_at_each_pass(geometry) -> None:
    """The room the rule leaves, at every turn of a run with aborts, a failure and preemptions, equals its recount
    request by request; with nothing running, it is the free pages alone: nothing promised survives a request."""
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(40, 10 + 9 * i, i), max_tokens=40 + 5 * i, seed=500 + i,
                  arrive=2 * i, abort_at=30 + i if i % 5 == 2 else None, nonfinite_after=6 if i == 9 else None,
                  preempt_at=25 + i if i % 5 == 3 else None, ignore_eos=i % 2 == 0, eos_after=None if i % 2 else 25)
             for i in range(12)]
    if geometry == "window":
        h = window_harness(specs, window=16, page_size=4, full=20, num_pages=300, max_tokens=48, max_model_len=256,
                           max_num_seqs=5, admission_need="traffic")
    else:
        h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=160, max_num_seqs=5, max_tokens=48,
                    max_model_len=256, checkpoint_slots=8, grid=8, admission_need="traffic")
    s, seen = h.sched, {"running": 0, "idle": 0, "kept": 0, "carried": 0}
    step = h.core.step

    def check():
        report = step()
        s._room = None
        room = s._admission_room()
        assert room.tolist() == reference_room(s).tolist(), (h.turn, room, reference_room(s))
        seen["kept"] += len(s._kept_wpages) > 0
        if s.num_running == 0:
            assert room.tolist() == [s._free_pages()] and not len(s._kept_wpages)
            seen["idle"] += 1
        else:
            seen["running"] += 1
        s._room = None
        return report

    admit = s._admit

    def carried(admitted):  # what a pass leaves, against a recount once it ends
        admit(admitted)
        if admitted and s._room is not None and all(r.slot and not s.decoding[r.slot] for r in admitted):
            room, grid = s._room.copy(), s._grid.copy()
            s._room = None
            new = s._admission_room()
            assert np.array_equal(s._grid, grid), (h.turn, grid, s._grid)
            # never more than a recount: the need counts all of the tree's pages on its matched path, and a request's
            # remaining chunks, shorter by its first, may peak lower
            assert (new >= room).all(), (h.turn, room, new)
            seen["carried"] += 1

    s._admit = carried
    h.core.step = check
    h.run(check_every_turn=True)
    h.check(failed_ok=True)
    assert seen["running"] > 50 and seen["idle"] > 0 and s.num_aborts > 0 and s.num_failed > 0
    assert seen["carried"] > 0
    assert s.num_preemptions > 0 and (geometry == "plain" or seen["kept"] > 0)


def test_replies_far_shorter_than_max_tokens_do_not_hold_the_pool_empty() -> None:
    """Requests that ask for 700 tokens and stop after 21: "reply" holds pages for all 700 and runs fewer at once;
    "traffic" learns the share recent requests generated and runs as many as admitting on the first chunk does, with
    no preemption."""
    def go(need: str) -> tuple[Scheduler, float]:
        specs = [Spec(rid=i, prompt_len=262, max_tokens=700, seed=1000 + i, eos_after=20) for i in range(160)]
        h = window_harness(specs, window=256, page_size=4, full=80, num_pages=840, max_tokens=512,
                           max_model_len=1024, max_num_seqs=16, admission_need=need)
        running = closed_loop(h, specs, 16)
        h.check()
        return h.sched, float(np.mean(running[len(running) // 2:-100]))

    (_, a), (_, b), (traffic, c) = go("off"), go("reply"), go("traffic")
    assert traffic.num_preemptions == 0 and traffic.reply_tokens == 21  # the replies: 20 tokens and the EOS
    assert b < a - 1 and c >= a - 0.25, (a, b, c)


def test_the_default_follows_the_pool(monkeypatch) -> None:
    """With no value given, a scheduler counts replies ("traffic") on a sliding-window pool and the known tokens
    alone ("sequence") elsewhere (`derive_admission_need`); a value given is kept."""
    monkeypatch.delenv(ADMISSION_NEED_ENV, raising=False)  # a campaign's value would stand in for the default
    assert derive_admission_need(1024)[0] == "traffic" and derive_admission_need(0)[0] == "sequence"
    plain = Harness(admission_need=None).sched
    window = window_harness([], window=256, page_size=4, full=80, admission_need=None).sched
    assert (plain.window, ADMISSION_NEEDS[plain.need_mode]) == (0, "sequence")
    assert (window.window, ADMISSION_NEEDS[window.need_mode]) == (256, "traffic")
    assert ADMISSION_NEEDS[window_harness([], window=256, page_size=4, full=80, admission_need="off").sched.need_mode] \
        == "off"


def test_the_reply_counted() -> None:
    """At most REPLY_CLIP reply tokens count; under "traffic" up to the longest of the last replies, less what the
    request generated, and an ignore_eos request's whole reply."""
    s = Harness(admission_need="traffic").sched
    for n in (40, 7, 60):
        s._heard(n)
        assert s.reply_tokens == REPLY_CLIP  # too few heard yet: the whole reply
    s._heard(3)
    assert s.reply_tokens == 60
    for _ in range(RECENT_REPLIES - 2):
        s._heard(5)
    assert s.reply_tokens == 60  # still among the last RECENT_REPLIES
    left, n_out = np.asarray([10, 9000, 9000, -3, 100]), np.asarray([0, 0, 0, 0, 70])
    ign = np.asarray([False, False, True, False, False])
    assert s._reply(left, n_out, ign).tolist() == [10, 60, REPLY_CLIP, 0, 0]
    s._heard(5)
    assert s.reply_tokens == 5
    s.need_mode = 2  # reply
    assert s._reply(left, n_out, ign).tolist() == [10, REPLY_CLIP, REPLY_CLIP, 0, 100]


def traffic_loop(specs: list[Spec], need: str, stop_at: int | None = None, pages: int = 300,
                 max_model_len: int = 8192) -> tuple[Scheduler, float]:
    """A plain pool of 16-token pages, 16 clients in a closed loop; `stop_at`: the frontend aborts a request once it
    has that many tokens (its stop string). Returns the scheduler and the mean running requests over the run's second
    half, but its last turns (where the clients run out)."""
    from llm_mini_infer.engine.messages import ABORT_STOP, Abort

    h = Harness(specs=specs, vocab=VOCAB, page_size=16, num_pages=pages, max_num_seqs=16, max_tokens=512,
                max_model_len=max_model_len, checkpoint_slots=8, grid=16, admission_need=need)
    queue, live, running = list(specs), set(), []
    while h.turn < 60_000:
        while queue and len(live) < 16:
            sp = queue.pop(0)
            h.add(sp)
            live.add(sp.rid)
        report = h.core.step()
        if report is not None:
            h.collect(report)
        if stop_at is not None:
            stop = [r for r in live if not h.results[r].finish and len(h.results[r].tokens) >= stop_at]
            if stop:
                h.core.handle(Abort(rids=stop, reason=ABORT_STOP))
                for r in stop:
                    h.results[r].finish = FinishReason.ABORT
        h.sched.check_accounting()
        running.append(h.sched.num_running)
        live = {r for r in live if not h.results[r].finish}
        h.turn += 1
        if not queue and not live and not h.core.busy:
            h.check()
            return h.sched, float(np.mean(running[len(running) // 2:-60]))
    raise AssertionError("not idle")


@pytest.mark.parametrize("case", ["mixed", "stop strings", "past the clip"])
def test_traffic_counts_the_replies_requests_generate(case) -> None:
    """Replies that stop far below max_tokens: a quarter of the requests are calls with max_tokens 4 that end there,
    and the others stop after 41 tokens of 4,000; or every reply ends on a frontend's stop string (an abort) after 20;
    or every reply is 301 tokens of 32,000 (past REPLY_CLIP). "reply" holds pages for the whole replies and runs one
    request at a time. Once "traffic" has heard the replies, it runs as many as admitting on the first chunk does in
    the first two, and counts the 301 tokens in the third, with no preemption: there the pool holds 11 replies at
    once, and the first chunk alone runs 15 by preempting."""
    stop_at, max_model_len = None, 8192
    if case == "mixed":
        specs = [Spec(rid=i, prompt_len=100, max_tokens=4, seed=1000 + i) if i % 4 == 0 else
                 Spec(rid=i, prompt_len=100, max_tokens=4000, seed=1000 + i, eos_after=40) for i in range(200)]
    elif case == "stop strings":
        specs = [Spec(rid=i, prompt_len=100, max_tokens=4000, seed=1000 + i, stop_strings=True) for i in range(120)]
        stop_at = 20
    else:
        specs = [Spec(rid=i, prompt_len=100, max_tokens=32000, seed=1000 + i, eos_after=300) for i in range(120)]
        max_model_len = 33000
    off, a = traffic_loop(specs, "off", stop_at, max_model_len=max_model_len)
    _, b = traffic_loop(specs, "reply", stop_at, max_model_len=max_model_len)
    traffic, c = traffic_loop(specs, "traffic", stop_at, max_model_len=max_model_len)
    assert traffic.num_preemptions == 0 and b < 1.5, (a, b, c)
    if case == "past the clip":
        assert traffic.reply_tokens == 301 and off.num_preemptions > 0 and c > 9, (a, b, c)
    else:
        assert c >= 0.97 * a, (a, b, c)


def test_traffic_learns_longer_replies() -> None:
    """Replies of 21 tokens, then of 301: the requests admitted on the short ones' count grow past it, a decode row
    short of pages preempts and counts twice the longest reply, and the preemptions stop once the long replies are
    heard."""
    specs = [Spec(rid=i, prompt_len=100, max_tokens=4000, seed=1000 + i, eos_after=20 if i < 64 else 300)
             for i in range(200)]
    bumps, short = [], []
    heard, decode = Scheduler._heard, Scheduler._decode_with_preemption

    def spy(self, n):
        if short:  # a decode row short of pages: twice its length so far
            bumps.append(n)
        heard(self, n)

    def watch(self, *a, **kw):
        short.append(1)
        try:
            return decode(self, *a, **kw)
        finally:
            short.pop()

    Scheduler._heard, Scheduler._decode_with_preemption = spy, watch
    try:
        s, _ = traffic_loop(specs, "traffic", pages=200)
    finally:
        Scheduler._heard, Scheduler._decode_with_preemption = heard, decode
    assert 0 < s.preempted_by[0] == s.num_preemptions <= 16 and s.reply_tokens == 301
    # each twice a row's length past the count (21), not twice the count again: it never ratchets to REPLY_CLIP
    assert bumps and all(42 < n <= 2 * 301 for n in bumps), bumps


def test_traffic_hears_no_ignore_eos_reply() -> None:
    """An ignore_eos request's reply is its max_tokens, counted whole: it tells nothing of where others stop, and the
    rule counts the others at the replies that stopped on their own (the chat and the scene halves of a mixed load)."""
    specs = [Spec(rid=i, prompt_len=60, max_tokens=120, seed=1000 + i, ignore_eos=True) if i % 2 else
             Spec(rid=i, prompt_len=60, max_tokens=4000, seed=1000 + i, eos_after=10) for i in range(40)]
    s, _ = traffic_loop(specs, "traffic", pages=600)
    assert s.reply_tokens == 11


def test_the_window_bound_is_the_largest_a_row_holds() -> None:
    """`Scheduler._wpeak`: over every length a row reaches and every offset of the window pages, the most window pages
    a decode row or a prefill chunk holds is the bound, which it reaches."""
    for window, wps, k in ((16, 4, 0), (16, 4, 3), (256, 4, 5), (1024, 16, 5), (24, 8, 2)):
        h = window_harness([], window=window, page_size=wps, full=5 * wps, mtp_k=k, draft_kv=False,
                           max_model_len=4 * window + 64)
        s, r = h.sched, h.sched.reserve
        for chunk in (0, 1, wps, 3 * wps + 1, window):
            held = [-(-(end + r) // wps) - max(0, end - chunk - window + 1) // wps
                    for end in range(chunk, 3 * window + chunk)]  # a row's pages to end + reserve, from its query on
            assert max(held) == s._wpeak(chunk), (window, wps, k, chunk, max(held), s._wpeak(chunk))


@pytest.mark.parametrize("pages", range(104, 120, 3))
def test_a_finish_frees_only_the_pages_no_other_request_holds(pages) -> None:
    """Two requests on one 64-token prefix and a third: when the first, short one finishes, the prefix pages it shared
    stay held by the second. The rule credits only its own pages, so nothing is preempted."""
    specs = [Spec(rid=0, prompt_len=0, prompt=shared(64, 4, 0), max_tokens=8, seed=11, ignore_eos=True),
             Spec(rid=1, prompt_len=0, prompt=shared(64, 4, 1), max_tokens=200, seed=12, ignore_eos=True),
             Spec(rid=2, prompt_len=0, prompt=stem(7, 8), max_tokens=200, seed=13, ignore_eos=True, arrive=4)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=pages, max_num_seqs=4, max_tokens=64,
                max_model_len=512, checkpoint_slots=8, grid=8, hybrid=False, admission_need="reply")
    h.run(check_every_turn=True)
    h.check()
    assert h.sched.num_preemptions == 0 and h.sched.prefix_hits >= 64


def test_a_waiting_request_evicts_nothing_for_the_rule() -> None:
    """An admission the rule defers evicts no cached page: it counts the pages only the cache holds as free, and
    leaves them cached for the requests that hit them. Admitting on the first chunk alone, the same request evicts
    for its first chunk where the cache filled the pool."""
    warm = [Spec(rid=i, prompt_len=0, prompt=stem(i, 70), max_tokens=4, seed=i) for i in range(6)]
    later = [Spec(rid=10 + i, prompt_len=0, prompt=stem(10 + i, 30), max_tokens=200, seed=10 + i, ignore_eos=True,
                  arrive=40 + i) for i in range(2)]
    calls = {}
    for need in ("off", "traffic"):
        h = Harness(specs=warm + later, vocab=VOCAB, page_size=4, num_pages=110, max_num_seqs=4, max_tokens=64,
                    max_model_len=512, checkpoint_slots=4, grid=8, admission_need=need)
        s, log = h.sched, []
        admit_one = s._admit_one

        def watch(req, s=s, log=log, admit_one=admit_one):
            before, deferred = s.cache.evicted_pages, s.admissions_deferred
            out = admit_one(req)
            log.append((req.rid, s.admissions_deferred > deferred, s.cache.evicted_pages - before))
            return out

        s._admit_one = watch
        h.run(check_every_turn=True)
        h.check()
        calls[need] = log
    deferred = [e for rid, d, e in calls["traffic"] if d]
    assert len(deferred) > 5 and not any(deferred), deferred  # deferred, and nothing evicted for it
    assert any(rid == 11 and e > 0 for rid, d, e in calls["off"])  # the first chunk alone evicts for it at once


def test_a_readmission_counts_its_whole_sequence() -> None:
    """A preempted request's readmission counts its prompt and what it generated, as a request of those tokens."""
    specs = [Spec(rid=0, prompt_len=20, max_tokens=60, seed=7, ignore_eos=True, preempt_at=30),
             Spec(rid=1, prompt_len=20, max_tokens=60, seed=8, ignore_eos=True)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=200, max_num_seqs=2, max_tokens=64,
                max_model_len=256, checkpoint_slots=4, grid=8, admission_need="reply")
    s, seen = h.sched, []
    need = s._admission_need

    def spy(req, m):
        n = need(req, m)
        seen.append((req.rid, len(req.tokens), req.n_out, m.hit, int(n[-1])))
        return n

    s._admission_need = spy
    h.run(check_every_turn=True)
    h.check()
    readmit = [x for x in seen if x[0] == 0 and x[2] > 0]
    assert readmit, seen
    _, tokens, n_out, hit, counted = readmit[0]
    assert tokens == 20 + n_out and hit > 20
    assert s.num_preemptions == 1 and s.recomputed_tokens == tokens - hit  # its chunks computed again what it held
    # its whole sequence and the rest of its reply: its own pages past its hit, and the hit's, which only the cache
    # holds since its preemption, with the tree's page of the hit's partial last one, which its lock keeps
    assert counted == -(-(20 + 60 + s.reserve) // 4) + (1 if hit % 4 else 0)


def test_arrival_order_is_kept() -> None:
    """A head the rule defers stops the pass: a later request that would fit waits behind it, as behind a head
    whose first chunk does not fit."""
    specs = [Spec(rid=0, prompt_len=40, max_tokens=100, seed=1, ignore_eos=True),
             Spec(rid=1, prompt_len=40, max_tokens=100, seed=2, ignore_eos=True, arrive=1),
             Spec(rid=2, prompt_len=4, max_tokens=2, seed=3, ignore_eos=True, arrive=2)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=60, max_num_seqs=3, max_tokens=64,
                max_model_len=256, checkpoint_slots=4, grid=8, admission_need="traffic")
    s, order = h.sched, []
    admit = s._admit

    def watch(admitted):
        admit(admitted)
        order.extend(r.rid for r in admitted)

    s._admit = watch
    h.run(check_every_turn=True)
    h.check()
    assert s.admissions_deferred > 0 and order == [0, 1, 2] and s.num_preemptions == 0


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_hit_on_a_decoding_requests_prefix(hybrid) -> None:
    """A request admitted on a hit of a prefix that a decoding request holds alone: that request's finish frees the
    prefix pages in the room, but the newcomer keeps them, so its need counts them from that finish on."""
    for pages in range(86, 106, 2):
        specs = [Spec(rid=0, prompt_len=0, prompt=shared(64, 4, 0), max_tokens=8, seed=11, ignore_eos=True),
                 Spec(rid=1, prompt_len=0, prompt=stem(5, 40), max_tokens=150, seed=12, ignore_eos=True),
                 Spec(rid=2, prompt_len=0, prompt=shared(64, 4, 1), max_tokens=150, seed=13, ignore_eos=True,
                      arrive=4)]
        h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=pages, max_num_seqs=4, max_tokens=64,
                    max_model_len=512, checkpoint_slots=8 if hybrid else 0, grid=8, hybrid=hybrid,
                    admission_need="reply")
        h.run(check_every_turn=True)
        h.check()
        assert h.sched.num_preemptions == 0 and h.sched.prefix_hits >= 64, pages


def test_a_resume_from_a_running_writers_window() -> None:
    """Requests resume from a window checkpoint whose pages the request that wrote it, still decoding, holds: when it
    slides past them they stay taken, so it takes new pages in their place. Its held pages and the newcomers' needs
    count that, and nothing is preempted."""
    sufs, mts, arr = [7, 11, 15, 3], [259, 44, 277, 129], [28, 36, 62, 77]
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(100, sufs[i], i), max_tokens=mts[i], seed=11 + i,
                  ignore_eos=True, arrive=arr[i], hints=[100]) for i in range(4)]
    specs.append(Spec(rid=4, prompt_len=0, prompt=stem(7, 50), max_tokens=200, seed=50, ignore_eos=True))
    h = window_harness(specs, window=256, page_size=4, full=80, num_pages=148, max_tokens=64, max_model_len=1024,
                       max_num_seqs=4, admission_need="reply")
    h.run(check_every_turn=True)
    h.check()
    assert h.sched.num_preemptions == 0 and sum(h.sched.ckpt_resumes) > 0


@pytest.mark.parametrize("first", range(0, 240, 40))
def test_counting_the_replies_nothing_is_preempted(first) -> None:
    """Random workloads under "reply" with replies that run to max_tokens and no drafts, where every request
    advances one token a step: shared prefixes and their hits, matches past a hit, client hints, aborts, a test's
    preemptions, chunk caps, small pools on every geometry. Nothing else is preempted."""
    import random

    for seed in range(first, first + 40):
        rng = random.Random(seed)
        geom = rng.choice(["plain", "hybrid", "window", "window", "nocache"])
        n, prefix, budget = rng.randint(2, 12), rng.randint(4, 80), rng.choice([8, 16, 32, 64, 128])
        specs = []
        for i in range(n):
            kind = rng.choice(["shared", "shared", "stem", "rand"])
            if kind == "shared":
                prompt = shared(prefix, rng.randint(1, 40), i)
            elif kind == "stem":
                prompt = stem(rng.randint(0, 3), rng.randint(4, 120))
            else:
                prompt = [rng.randint(1, VOCAB - 2) for _ in range(rng.randint(2, 100))]
            mt = min(rng.randint(1, 256 - len(prompt)), rng.choice([4, 16, 40, 100, 200]))
            r = rng.random()
            specs.append(Spec(rid=i, prompt_len=0, prompt=prompt, max_tokens=mt, ignore_eos=True,
                              seed=1000 + i + 100 * rng.randint(0, 9), arrive=rng.choice([0, 0, rng.randint(0, 60)]),
                              abort_at=rng.randint(1, 120) if r < 0.15 else None,
                              preempt_at=rng.randint(1, 120) if 0.15 <= r < 0.3 else None))
        kw = dict(max_tokens=budget, max_model_len=256, max_num_seqs=rng.randint(2, 6), admission_need="reply",
                  chunk_cap=rng.choice([0, 0, 8, 16]))
        if geom == "window":
            window, wps = rng.choice([1, 2, 5, 8, 16, 33, 64]), rng.choice([1, 2, 4, 8])
            full = wps * rng.choice([1, 2, 3, 5])
            lone = -(-(256 + 4) // full) + -(-(window + budget + 4 + wps) // wps) + 4
            h = window_harness(specs, window=window, page_size=wps, full=full, num_pages=rng.randint(lone, 3 * lone),
                               **kw)
        else:
            ps = rng.choice([1, 2, 4, 8, 16])
            lone = -(-(256 + 4) // ps) + 2
            h = Harness(specs=specs, vocab=VOCAB, page_size=ps, num_pages=rng.randint(lone, 3 * lone),
                        checkpoint_slots=8 if geom == "hybrid" else 0, hybrid=geom == "hybrid",
                        grid=ps * rng.choice([1, 2, 4]), prefix_caching=geom != "nocache", **kw)
        h.run(max_turns=20_000, check_every_turn=True)
        h.check()
        assert h.sched.preempted_by == [0, 0], (seed, geom, h.sched.preempted_by)


def test_a_match_into_a_long_cached_reply_counts_only_what_it_reaches() -> None:
    """A newcomer matches a few tokens past its hit into a long cached prompt: its insert splits that node where they
    part, and locks only the tree's pages up to there. It counts those, not the long prompt's other pages, and is
    admitted beside a long running request at once."""
    x = stem(3, 160)
    specs = [Spec(rid=0, prompt_len=0, prompt=shared(64, 0, 0) + x, max_tokens=2, seed=11),
             Spec(rid=1, prompt_len=0, prompt=stem(5, 20), max_tokens=300, seed=12, ignore_eos=True, arrive=20),
             Spec(rid=2, prompt_len=0, prompt=shared(64, 0, 0) + x[:6] + stem(9, 10), max_tokens=10, seed=13,
                  ignore_eos=True, arrive=40)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=120, max_num_seqs=4, max_tokens=64,
                max_model_len=512, hybrid=False, admission_need="reply")
    s, need = h.sched, h.sched._admission_need
    counted = []

    def spy(req, m):
        n = need(req, m)
        if req.rid == 2:
            counted.append((m.hit, m.kv_len, int(n[-1])))
        return n

    s._admission_need = spy
    h.run(check_every_turn=True)
    h.check()
    hit, kv_len, n = counted[0]
    assert (hit, kv_len) == (68, 70) and s.admissions_deferred == 0 and s.num_preemptions == 0, counted
    # its own pages, its hit's (the cache's alone since the first request finished), and the one page past its hit
    assert n == -(-(80 + 10 + s.reserve) // 4) + 1, counted
