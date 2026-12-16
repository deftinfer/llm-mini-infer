"""Admission that counts what a request will come to hold (`dev.scheduler.admission_need`; architecture.md, "The
scheduler"), against the validating fake runner: every run checks each request's output against the fake's
prediction, and the accounting at every turn."""

from __future__ import annotations

import numpy as np
import pytest

from llm_mini_infer.engine.messages import FinishReason
from llm_mini_infer.sched.scheduler import REPLY_CLIP, Scheduler

from ..support.harness import Harness, Spec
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
    """Prompt tokens computed more than once: computed, less those of first admissions the cache did not serve."""
    return s.prompt_tokens - (s.prefix_queries - s.prefix_hits)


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
    """#53: the small pool preempted 11 times. With the rule nothing is preempted or recomputed; with pages enough the
    rule defers nothing and the plans are those without it."""
    runs = {}
    for need in ("off", "traffic"):
        h = issue(need, pages)
        h.run(check_every_turn=True)
        h.check()
        runs[need] = h
    off, on = runs["off"].sched, runs["traffic"].sched
    assert on.num_preemptions <= off.num_preemptions // 2 and recomputed(on) <= recomputed(off)
    if pages == 110:
        assert off.num_preemptions == 11 and on.num_preemptions == 0 and on.admissions_deferred > 0
        assert on.page_waits_by[0] >= on.admissions_deferred
    else:
        assert on.admissions_deferred == 0 and runs["off"].plans == runs["traffic"].plans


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


@pytest.mark.parametrize("geometry", ["plain", "plain-mtp", "window", "window-mtp"])
def test_the_need_covers_what_a_request_comes_to_hold(geometry) -> None:
    """Under "reply", with replies that run to max_tokens: the pages a request holds of its own at each turn never
    exceed the need its admission counted, over hits on a shared prefix and readmissions after preemption."""
    k = 3 if geometry.endswith("mtp") else 0
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(48, 20 + 7 * i, i), max_tokens=30 + 9 * i, seed=300 + i,
                  ignore_eos=True, arrive=3 * i, preempt_at=40 + 5 * i if i % 4 == 1 else None) for i in range(12)]
    if geometry.startswith("window"):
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
    assert min(counted[aid] - held[aid] for aid in checked) <= (2 if k else 0)  # tight; drafts: two pages of slack


def test_a_lone_request_is_admitted_whatever_it_may_hold() -> None:
    """A request whose reply could outgrow the pool is admitted when nothing runs, with the cache full of other
    requests' prefixes, and a second one waits for it; both finish as without the rule. A prompt the pool cannot hold
    is refused, as without it."""
    warm = [Spec(rid=i, prompt_len=0, prompt=stem(i, 60), max_tokens=4, seed=i) for i in range(3)]
    big = [Spec(rid=10 + i, prompt_len=0, prompt=stem(10 + i, 40), max_tokens=400, seed=10 + i, eos_after=12,
                arrive=60 + i) for i in range(2)]
    never = [Spec(rid=99, prompt_len=0, prompt=stem(99, 320), max_tokens=4, seed=99, arrive=5)]  # past the pool
    h = Harness(specs=warm + big + never, vocab=VOCAB, page_size=4, num_pages=80, max_num_seqs=4, max_tokens=64,
                max_model_len=512, checkpoint_slots=4, grid=8)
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
    if s.window:
        kept = set()
        for req in s.slot_req:
            node = req.lock if req is not None else None
            while node is not None:
                if node.ckpt and (node.served or s.cache.forks(node)):
                    kept |= {p for p in s.windows.get(node.ckpt)[1] if p not in tables}
                node = node.parent
        free -= len(kept)
    rows, prefill = [], 0
    for slot, req in enumerate(s.slot_req):
        if req is None:
            continue
        n_out, left = int(s.n_out[slot]), int(s.max_out[slot] - s.n_out[slot])
        known = req.prompt_len + n_out
        share = min(max(left, 0), REPLY_CLIP)
        if s.need_mode == 1:
            share = 0
        elif s.need_mode == 3 and not req.ignore_eos:
            share = int(np.ceil(share * s.reply_share))
        end = known + share
        own0, wlo = int(s.wown0[slot]), int(s.wlo[slot])

        def at(n: int, own0: int = own0) -> int:
            pages = -(-(n + r) // ps)
            return pages + (min(-(-(n + r) // s.wps) - own0, wcap) if s.window else 0)

        held = int(s.num_pages[slot]) + (int(s.num_wpages[slot]) - max(wlo, own0) if s.window else 0)
        if s.decoding[slot]:
            rows.append((left, held, lambda t, known=known, end=end, at=at: at(min(known + t, end))))
            continue
        peak = at(end)
        if s.window:
            total = int(s.total[slot])
            chunk = min(total - int(s.num_sched[slot]), s.max_tokens, s.chunk_cap or 1 << 40)
            seq = -(-(total + r) // s.wps)
            pcap = -(-(s.window + chunk + r + s.wps - 2) // s.wps)
            peak = max(peak, -(-(total + r) // ps) + min(seq - wlo, pcap, seq - own0))
        prefill += max(peak - held, 0)
    grid = [*sorted({left for left, _, _ in rows}), 1 << 40]
    return np.asarray([free - prefill - sum(-held if left < g else max(f(g) - held, 0) for left, held, f in rows)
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
                           max_num_seqs=5)
    else:
        h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=160, max_num_seqs=5, max_tokens=48,
                    max_model_len=256, checkpoint_slots=8, grid=8)
    s, seen = h.sched, {"running": 0, "idle": 0, "kept": 0}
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

    h.core.step = check
    h.run(check_every_turn=True)
    h.check(failed_ok=True)
    assert seen["running"] > 50 and seen["idle"] > 0 and s.num_aborts > 0 and s.num_failed > 0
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
    assert traffic.num_preemptions == 0 and traffic.reply_share < 0.05
    assert b < a - 1 and c >= a - 0.25, (a, b, c)


def test_the_reply_counted_is_clipped() -> None:
    """At most REPLY_CLIP reply tokens count, and under "traffic" an ignore_eos request's whole reply."""
    s = Harness(admission_need="traffic").sched
    s.reply_share = 0.25
    left = np.asarray([10, 9000, 9000, -3])
    assert s._reply_share(left, np.asarray([False, False, True, False])).tolist() == [3, 1024, REPLY_CLIP, 0]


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
    # its whole sequence and the rest of its reply: its own pages past its hit, and the hit's, which only the cache
    # holds since its preemption
    assert counted == -(-(20 + 60 + s.reserve) // 4)


def test_arrival_order_is_kept() -> None:
    """A head the rule defers stops the pass: a later request that would fit waits behind it, as behind a head
    whose first chunk does not fit."""
    specs = [Spec(rid=0, prompt_len=40, max_tokens=100, seed=1, ignore_eos=True),
             Spec(rid=1, prompt_len=40, max_tokens=100, seed=2, ignore_eos=True, arrive=1),
             Spec(rid=2, prompt_len=4, max_tokens=2, seed=3, ignore_eos=True, arrive=2)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=60, max_num_seqs=3, max_tokens=64,
                max_model_len=256, checkpoint_slots=4, grid=8)
    s, order = h.sched, []
    admit = s._admit

    def watch(admitted):
        admit(admitted)
        order.extend(r.rid for r in admitted)

    s._admit = watch
    h.run(check_every_turn=True)
    h.check()
    assert s.admissions_deferred > 0 and order == [0, 1, 2] and s.num_preemptions == 0
