"""Draft overrides at the grammar's forced positions (`dev.speculative.draft_overrides`; `sched.forced_table`,
`runner.cuda.overrides`) in GemmaRunner on CPU, through the real scheduler and the engine loop, on the torch reference
kernels in fp32 (`test_gemma4_heads`' tiny pair).

The forced grammar (`tests.support.forced`: the reference's next token alone at every position) makes every position
forced, so a second pass of a request finds every key its first pass taught, and its drafts must be the reference's;
the tiny assistant is random, so without the table almost no draft is accepted. The promises under test: outputs never
change; the table's tokens replace the drafts where their key is live, the chain's last draft included; the staged
context is the reply's last tokens through the pending one, across the forced prefix, the ring's rows, a preemption
with a step in flight and its readmission, a request without a grammar and one past its grammar's end; grammars keep
their own keys, and so do `cache_salt` values; a key the traffic contradicts dies and its override stops; the device's
table follows the host's through a cap on the changes a step installs; every draft count below k (adaptive drafts)
drafts the table's tokens. The host table alone: its hash, its life cycle and its ageing (a full probe window gives the
stalest key's slot to a new key)."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from llm_mini_infer.grammar.engine import Grammars
from llm_mini_infer.sched import forced_table as ft

from ..support.fake_grammar import FakeGrammar, spec
from ..support.forced import Forced
from ..support.gemma_heads import VOCAB
from ..support.gemma_heads import pair as pair  # the fixture
from ..support.gemma_mtp import Run
from ..support.mtp_common import EOS, seq

K = 3


def ref_of(seed: int, n: int) -> list[int]:
    """A reference of distinct tokens (no 4-token context repeats, so no key dies within it)."""
    return [int(x) for x in np.random.default_rng(seed).permutation(np.arange(3, 500))[:n]]


def forced_run(pair, refs: dict[int, list[int]], *, ov: bool, **kw) -> Run:
    r = Run(pair, K, grammars=Grammars(Forced(VOCAB, EOS, refs, forced=2)), sparse_head=True, draft_universe=True,
            draft_overrides=ov, forced_prefix=True, **kw)
    r.drafted = []  # each step's SAMPLE rows: (rid, its drafts)
    r.drafted_at = []  # ... and (rid, the reply index its first draft is for, the step's draft count, its drafts)
    process = r.sched.process

    def spy(inf, tokens, n_out, gpu_busy_ns, status=None, drafts=None, *a, **kw2):
        if drafts is not None:
            for i in np.flatnonzero(inf.sample & (r.sched.aid[inf.slots] == inf.aids)).tolist():
                slot = int(inf.slots[i])
                rid, d = r.sched.slot_req[slot].rid, np.asarray(drafts[i]).tolist()
                r.drafted.append((rid, d))
                r.drafted_at.append((rid, int(r.sched.n_out[slot]) + int(n_out[i]), r.sched._d(inf), d))
        return process(inf, tokens, n_out, gpu_busy_ns, status, drafts, *a, **kw2)

    r.sched.process = spy
    return r


def passes(r: Run, prompt: list[int], gram: str, n: int, max_tokens: int, rid0: int = 10) -> list[tuple[int, int]]:
    """n passes of one request, each run to its end: (drafts accepted, verify rows) per pass."""
    out = []
    for p in range(n):
        a0, v0 = r.sched.spec_accepted, r.sched.spec_drafts
        r.add(rid0 + p, prompt, max_tokens=max_tokens, grammar=gram, ignore_eos=False)
        r.run()
        out.append((r.sched.spec_accepted - a0, r.sched.spec_drafts - v0))
    return out


def test_a_learned_table_drafts_the_forced_tokens_and_changes_no_output(pair) -> None:
    """A second pass of a request drafts the reference's tokens at every position its first pass taught, the chain's
    last draft too, so it accepts nearly every draft where the random assistant accepts none; the outputs are those of
    the setting off; the counters count every override."""
    ref = ref_of(1, 40)
    off, on = forced_run(pair, {0: ref}, ov=False), forced_run(pair, {0: ref}, ov=True)
    a_off, a_on = passes(off, seq(9, 1), "forced:0", 2, 60), passes(on, seq(9, 1), "forced:0", 2, 60)
    assert on.out == off.out and on.out[10] == on.out[11] == [*ref, EOS]
    assert a_off[1][0] <= 2 and a_on[1][0] >= 3 * (a_on[1][1] - 2), (a_off, a_on)  # every row but the last ones
    assert a_on[1][1] < a_off[1][1] // 2
    full = [*ref, EOS]
    rows = [d for rid, d in on.drafted if rid == 11]
    at = 3  # the second pass's first SAMPLE row drafts from reply index 3 (2 forced, 1 sampled)
    checked = 0
    for d in rows:
        want = full[at:at + K]
        if len(want) == K and EOS not in want:
            assert d == want, (at, d, want)  # every draft, the last of the chain included
            checked += 1
        at += K + 1  # every draft accepted: the bonus too
    assert checked >= 6
    c, t = on.r.head_counters(), on.sched.ftable
    assert c.overrides >= 3 * checked and c.overrides_changed > 0, c
    # every sampled position (the forced prefix's 2 are context only), and the EOS's position: a grammar's end
    assert len(t.live) == len(ref) - 2 and t.killed == 0 and len(t.dead) == 1
    c0 = off.r.head_counters()
    assert c0.overrides == 0 and off.sched.ftable is None and off.r.ov is None


@pytest.mark.parametrize("schedule", [(3, 2, 1), ()])
def test_every_draft_count_drafts_the_tables_tokens(pair, schedule) -> None:
    """With draft counts below k (counts 1 and 2 at k = 3: a descending schedule, which drafts every count in turn
    since a count above what the rows hold is a raise that drafts k; and `dev.speculative.adaptive`'s policy where the
    schedule is empty), a second pass drafts the reference's tokens at every taught position whatever the step's
    count, the last draft of each count's chain included, and −1 past the count; the outputs are the setting off's,
    the reference."""
    ref = ref_of(60, 40)
    kw = dict(caching=False, draft_counts=(1, 2), count_schedule=schedule, adaptive=not schedule)
    off = forced_run(pair, {0: ref}, ov=False, **kw)
    on = forced_run(pair, {0: ref}, ov=True, **kw).check_drafts()
    passes(off, seq(9, 1), "forced:0", 2, 60)
    passes(on, seq(9, 1), "forced:0", 2, 60)
    assert on.out == off.out and on.out[11] == [*ref, EOS]
    full, checked = [*ref, EOS], {}
    for rid, at, d, dr in on.drafted_at:
        want = full[at:at + d]
        if rid == 11 and len(want) == d and EOS not in want:
            assert dr[:d] == want and all(x == -1 for x in dr[d:]), (at, d, dr, want)
            checked[d] = checked.get(d, 0) + 1
    assert sum(checked.values()) >= 6 and (set(checked) == {1, 2, 3} if schedule else min(checked) < K), checked
    assert on.r.head_counters().overrides >= sum(d * n for d, n in checked.items())


def test_choice_positions_never_change_an_output(pair) -> None:
    """Under the fake grammar's JSON-like masks (about 8 tokens a state) with forced runs at its start and its end
    (`spec`'s lead and tail: a forced token there depends on the whole state, as a JSON key's), repeated requests
    teach the table what they can: the outputs are the setting off's, greedy and seeded, and the greedy passes repeat
    their replies, so their overrides fire."""
    def go(ov: bool, temperature: float) -> Run:
        r = Run(pair, K, grammars=Grammars(FakeGrammar(VOCAB, (EOS,))), caching=False, sparse_head=True,
                draft_universe=True, draft_overrides=ov)
        for p in range(3):
            for i in range(3):
                r.add(10 * p + i, seq(9 + 2 * i, i), max_tokens=24,
                      grammar=spec(40 + i, 8, 20, one_in=16, universe=128, lead=4, tail=3),
                      seed=7 + i if temperature else 0, temperature=temperature, ignore_eos=False)
            r.run()
        return r

    for temperature in (0.0, 0.8):
        off, on = go(False, temperature), go(True, temperature)
        assert (on.out, on.finish) == (off.out, off.finish)
        t = on.sched.ftable
        assert t.learned > 0 and len(t.dead) > 0, (t.learned, len(t.dead))
        assert on.r.head_counters().overrides > 0


def test_staged_contexts_are_the_replies_last_tokens(pair) -> None:
    """Every staged row's context is the last CONTEXT tokens of its reply through the pending one (START before the
    reply): after the forced prefix, across the output ring's rows (a reply past 256 tokens, at its first positions of a
    row), through preemptions with a step in flight (the held row's tokens) and readmissions, one of them where the
    readmitted reply's length is just past a ring row, beside a request without a grammar and one whose grammar ended
    under ignore_eos (staged with grammar id 0). The oracle is the forced grammar's own position: its reference's
    first n tokens are the reply. A step whose held rows are delivered learns them with its other rows, in one call
    of the table's `observe` (its ageing spares every key the step sights)."""
    from llm_mini_infer.sched.scheduler import RUNNING

    refs = {i: ref_of(10 + i, 300 - 20 * i) for i in range(3)}
    r = forced_run(pair, refs, ov=True, max_model_len=640, max_num_seqs=4)
    seen = {"rows": 0, "cross": 0, "gated": 0}
    fill = r.sched.fill_masks

    def check(inf, buf, ob=None):
        n = fill(inf, buf, ob)
        for _mi, row in enumerate(inf.masked.tolist()):
            slot = int(inf.slots[row])
            req = r.sched.slot_req[slot]
            staged = ob.ctx[slot].tolist()
            if staged[ft.CONTEXT] == 0:
                seen["gated"] += 1
                continue
            assert req is not None and r.sched.aid[slot] == inf.aids[row] and req.matcher is not None
            m = req.matcher
            want = ([ft.START] * ft.CONTEXT + m.seq[:m.n])[-ft.CONTEXT:]
            assert staged[:ft.CONTEXT] == want, (req.rid, m.n, staged, want)
            assert staged[ft.CONTEXT] == ft.grammar_id(req.grammar)
            seen["rows"] += 1
            seen["cross"] += int(m.n >= 256 and m.n % 256 < ft.CONTEXT)
        return n

    r.sched.fill_masks = check
    observe, deliver, steps, held = r.sched.ftable.observe, r.sched._deliver_held, [], [0]

    def observed(h, tok, forced, step):
        steps.append(step)
        return observe(h, tok, forced, step)

    def delivered(*a):
        n = deliver(*a)
        held[0] += n
        return n

    r.sched.ftable.observe, r.sched._deliver_held = observed, delivered
    plan, turn, done = r.sched._schedule, [0], set()

    def preempting(plan=plan):  # a preemption with a step in flight, twice at a reply just past a ring row
        turn[0] += 1
        for rid in (0, 1):
            req = r.sched.reqs.get(rid)
            if req is None or req.status != RUNNING:
                continue
            n = int(r.sched.n_out[req.slot])
            if (rid, 1) not in done and n >= 40:
                done.add((rid, 1))
                r.sched._preempt(req.slot)
            elif (rid, 2) not in done and n >= 257 and n % 256 < ft.CONTEXT - 1:
                done.add((rid, 2))
                r.sched._preempt(req.slot)
        return plan()

    r.sched._schedule = preempting
    for i in range(3):
        r.add(i, seq(9 + i, i), max_tokens=400, grammar=f"forced:{i}", ignore_eos=i == 2)
    r.add(5, seq(30, 5), max_tokens=40)  # no grammar: its rows are not MASKED
    r.run()
    assert r.out[0] == refs[0] + [EOS] and r.out[1] == refs[1] + [EOS] and r.out[2][:len(refs[2])] == refs[2]
    assert r.sched.num_preemptions >= 3 and len(done) >= 3, (r.sched.num_preemptions, done)
    assert seen["rows"] > 100 and seen["cross"] > 0 and seen["gated"] > 0, seen
    assert held[0] > 0 and len(steps) == len(set(steps)), (held, len(steps), len(set(steps)))  # one call a step


def test_grammars_keep_their_own_keys_and_a_contradicted_key_dies(pair) -> None:
    """Two grammars with the same 4 tokens followed by different forced tokens both keep their key (the grammar's id is
    part of it); a grammar whose own reply repeats 4 tokens before another token kills that key, and the device's
    table drops it, so a later pass draws there what the drafter drew."""
    shared = [301, 302, 303, 304]
    a = ref_of(20, 10) + shared + [401] + ref_of(21, 10)
    b = ref_of(22, 10) + shared + [402] + ref_of(23, 10)
    c = ref_of(24, 10) + shared + [403] + ref_of(25, 5) + shared + [404] + ref_of(26, 5)
    r = forced_run(pair, {0: a, 1: b, 2: c}, ov=True, caching=False)
    for i in range(3):
        r.add(i, seq(9 + i, i), max_tokens=60, grammar=f"forced:{i}", ignore_eos=False)
    r.run()
    t = r.sched.ftable
    ctx = np.array([shared] * 3, np.int64)
    gids = np.array([ft.grammar_id(f"forced:{i}") for i in range(3)], np.int64)
    h = ft.hashes(ctx, gids)
    assert t.lookup(h).tolist() == [401, 402, -1] and t.killed == 1 and int(h[2]) in t.dead
    passes(r, seq(9, 0), "forced:2", 1, 60, rid0=20)  # one more step installs what is left; the table follows
    dev = r.r.ov.table.numpy()
    assert int(h[2]) not in dev[:, 0].tolist()
    for k, (tok, slot) in t.live.items():
        assert dev[slot].tolist() == [k, tok]
    assert r.out[20] == [*c, EOS]


def test_salts_keep_their_own_keys(pair) -> None:
    """Requests with one grammar and different `cache_salt` values never share a key: a pass under a salt teaches that
    salt's keys alone, so a pass under another salt, under none or under "" drafts as with an empty table (no
    override), and a second pass under the first salt finds every key; the outputs are the reference."""
    ref = ref_of(40, 30)
    r = forced_run(pair, {0: ref}, ov=True, caching=False)
    t = r.sched.ftable

    def go(rid: int, salt: str | None) -> int:
        o0 = r.r.head_counters().overrides
        r.add(rid, seq(9, 1), max_tokens=60, grammar="forced:0", ignore_eos=False, cache_salt=salt)
        r.run()
        assert r.out[rid] == [*ref, EOS]
        return r.r.head_counters().overrides - o0

    assert go(10, "a") == 0
    per = len(t.live)
    assert per == len(ref) - 2 and t.killed == 0
    assert [go(11, "b"), go(12, None), go(13, "")] == [0, 0, 0]
    assert len(t.live) == 4 * per and t.killed == 0  # four salts' keys, none shared
    assert go(14, "a") >= 3 * K
    assert len(t.live) == 4 * per and t.killed == 0


def test_the_device_table_follows_through_a_cap_on_changes(pair, monkeypatch) -> None:
    """With at most 2 table changes a step (the rest wait for the next steps), every change reaches the device in
    order: after the traffic, the device's table is the host's, and no step sent more than 2."""
    from llm_mini_infer.sched import scheduler

    monkeypatch.setattr(scheduler, "MAX_DELTAS", 2)
    refs = {i: ref_of(30 + i, 30) for i in range(3)}
    r = forced_run(pair, refs, ov=True)
    sent, waiting = [], []
    fill = r.sched.fill_masks

    def watch(inf, buf, ob=None):
        n = fill(inf, buf, ob)
        sent.append(int(ob.n_deltas[0]))
        waiting.append(len(r.sched.ftable.pending))
        return n

    r.sched.fill_masks = watch
    for p in range(2):
        for i in range(3):
            r.add(10 * p + i, seq(5 + i, i), max_tokens=40, grammar=f"forced:{i}", ignore_eos=False)
        r.run()
    t = r.sched.ftable
    assert max(sent) == 2 and max(waiting) > 10, (max(sent), max(waiting))
    dev = r.r.ov.table.numpy()
    for k, (tok, slot) in t.live.items():
        if slot not in t.pending:
            assert dev[slot].tolist() == [k, tok]
    assert sum(sent) >= t.learned - len(t.pending)


def test_the_tables_clock_is_the_step_id(pair) -> None:
    """The table learns each step's positions at that step's id (the ageing's clock): rising, from the first step."""
    ref = ref_of(41, 20)
    r = forced_run(pair, {0: ref}, ov=True, caching=False)
    observe, steps = r.sched.ftable.observe, []

    def clocked(h, tok, forced, step):
        steps.append(step)
        return observe(h, tok, forced, step)

    r.sched.ftable.observe = clocked
    passes(r, seq(9, 1), "forced:0", 2, 40)
    assert steps == sorted(steps) and 0 < steps[0] < steps[-1] <= r.sched.step_id and len(set(steps)) > 10


# -- the host table and the device's form, alone -------------------------------------------------------------------


def test_a_grammars_id_folds_its_salt_and_is_never_zero(monkeypatch) -> None:
    """No salt keeps the grammar's own id (main's before salts, fixed here); a salt gives another id, "" one of its own,
    and the salt's length keeps a salt and a text apart where their bytes run together; an id is never 0."""
    assert ft.grammar_id("forced:0") == ft.grammar_id("forced:0", None) == 6771150239253883509
    ids = [ft.grammar_id("forced:0", s) for s in (None, "", "a", "b", "forced:0")]
    assert len(set(ids)) == len(ids)
    assert len({ft.grammar_id("bc", "a"), ft.grammar_id("c", "ab"), ft.grammar_id("abc", ""),
                ft.grammar_id("abc")}) == 4

    class Zero:  # a hash of 0
        def __init__(self, *a, **kw) -> None:
            pass

        def digest(self) -> bytes:
            return bytes(8)

    monkeypatch.setattr(ft.hashlib, "blake2b", Zero)
    assert ft.grammar_id("x") == ft.grammar_id("x", "s") == 1


def test_the_hash_is_horners_sum_with_int64_wraparound() -> None:
    rng = np.random.default_rng(0)
    ctx = rng.integers(-1, 262144, (64, ft.CONTEXT))
    gid = rng.integers(-2**63, 2**63 - 1, 64, dtype=np.int64)

    def horner(c, g):
        x = int(g)
        for t in c:
            x = (x * ft.MUL + int(t) + ft.TOK_OFF) % (1 << 64)
        return ft._i64(x * ft.MUL % (1 << 64))

    assert ft.hashes(ctx, gid).tolist() == [horner(c, g) for c, g in zip(ctx, gid)]
    h = torch.as_tensor(ft.hashes(ctx, gid))
    assert ((h >> ft.SHIFT) & (ft.CAPACITY - 1)).tolist() == ft.base_slot(h.numpy()).tolist()


def test_the_table_learns_kills_coalesces_and_forgets(caplog) -> None:
    t = ft.ForcedTable(capacity=16, max_dead=3)
    h = np.array([1 << 41, 2 << 41, 3 << 41], np.int64)
    t.observe(h[:2], np.array([7, 8]), np.array([True, True]), 1)
    assert t.lookup(h).tolist() == [7, 8, -1] and t.learned == 2
    t.observe(h[:1], np.array([9]), np.array([True]), 1)  # another token: dead
    t.observe(h[1:3], np.array([8, 5]), np.array([False, True]), 1)  # a choice: dead; a new key
    assert t.lookup(h).tolist() == [-1, -1, 5] and t.killed == 2
    d = t.deltas(2)
    assert d[:, 1].tolist() == [0, 0] and d[:, 2].tolist() == [-1, -1]  # clears first; learned-then-killed: clears only
    assert t.deltas().tolist() == [[6, 3 << 41, 5]] and not t.pending  # its base slot: bits 40 up
    t.observe(h[2:], np.array([6]), np.array([True]), 1)
    t.observe(h[2:], np.array([6]), np.array([True]), 1)  # it stays dead
    assert t.lookup(h[2:]).tolist() == [-1]
    for x in range(4, 8):  # the oldest dead keys are forgotten, and may be learned again
        t.observe(np.array([x << 41], np.int64), np.array([1]), np.array([False]), 1)
    assert t.forgotten > 0 and int(h[0]) not in t.dead
    t.observe(h[:1], np.array([4]), np.array([True]), 1)
    assert t.lookup(h[:1]).tolist() == [4]
    full = ft.ForcedTable(capacity=8)  # one base slot: PROBES - 1 room past slot 0's skip, then full
    keys = [(x << 3) | (1 << 40) for x in range(8)]
    with caplog.at_level(logging.INFO, logger=ft.log.name):
        for x in keys:
            full.observe(np.array([x], np.int64), np.array([1]), np.array([True]), 1)
    assert [(r.levelno, "refused a live key" in r.getMessage()) for r in caplog.records] == [(logging.INFO, True)]
    assert full.learned == ft.PROBES
    refused = [x for x in keys if x not in full.live]
    assert full.full == len(refused) and set(full.refused) == set(refused)
    full.observe(np.array(refused[:1], np.int64), np.array([2]), np.array([True]), 1)  # another token: dead
    assert refused[0] in full.dead and refused[0] not in full.refused
    t0 = ft.ForcedTable()
    t0.observe(np.array([0], np.int64), np.array([5]), np.array([True]), 1)  # an empty slot's key: never learned
    assert not t0.live and not t0.pending and not t0.dead


def test_the_oldest_dead_and_refused_keys_are_forgotten_first_at_the_bound() -> None:
    """The dead keys and the live keys refused a probe slot are each remembered up to `max_dead`, in the order they
    came: one more forgets the oldest (counted in `forgotten` for the dead), which may then be learned again; the others
    keep their order."""
    t = ft.ForcedTable(capacity=16, max_dead=3)
    keys = [x << 41 for x in range(1, 7)]
    for k in keys:  # each seen at a choice: dead
        t.observe(np.array([k], np.int64), np.array([1]), np.array([False]), 1)
    assert list(t.dead) == keys[3:] and t.forgotten == 3
    t.observe(np.array(keys[:2], np.int64), np.array([5, 5]), np.array([True, True]), 1)  # forgotten: learned again
    t.observe(np.array(keys[3:], np.int64), np.array([5, 5, 5]), np.array([True, True, True]), 1)  # remembered: dead
    assert t.lookup(np.array(keys, np.int64)).tolist() == [5, 5, -1, -1, -1, -1] and list(t.dead) == keys[3:]
    full = ft.ForcedTable(capacity=8, max_dead=2)
    same = [(x << 3) | (1 << 40) for x in range(1, 8)]  # one base slot: the first PROBES are learned, then refused
    for k in same:
        full.observe(np.array([k], np.int64), np.array([2]), np.array([True]), 1)
    assert list(full.live) == same[:ft.PROBES] and full.full == len(same) - ft.PROBES
    assert list(full.refused.items()) == [(k, 2) for k in same[-2:]] and not full.dead


def one_window(n: int) -> list[int]:
    """n keys whose probe window, in an 8-slot table, is slots 1 to 4 (base slot 1)."""
    return [(x << 3) | (1 << 40) for x in range(1, n + 1)]


def see(t: ft.ForcedTable, keys: list[int], tok: int, step: int, forced: bool = True) -> None:
    t.observe(np.array(keys, np.int64), np.full(len(keys), tok), np.full(len(keys), forced), step)


def test_a_full_window_ages_its_stalest_key_and_the_aged_key_may_come_back() -> None:
    """A key whose probe slots are all taken takes the slot of the key seen longest ago once that key has gone `age`
    steps unseen (a forced sighting with its token renews it); before that the new key is refused, as without ageing.
    The aged key moves to `refused` with its token, neither dead nor counted as killed: a forced sighting with its
    token learns it again (where a slot is free or stale), one with another token or at a choice buries it. The device
    gets one row for the slot: the new key over the old."""
    t = ft.ForcedTable(capacity=8, age=10)
    k = one_window(7)
    for i in range(4):  # slots 1 to 4, learned at 1, 2, 3 and 4
        see(t, k[i:i + 1], 2, 1 + i)
    t.deltas()
    see(t, k[:1], 2, 9)  # renewed
    see(t, k[4:5], 5, 11)  # the stalest, k1 (seen at 2), unseen for 9 steps: refused
    assert (t.full, t.aged) == (1, 0) and t.refused[k[4]] == 5
    see(t, k[4:5], 5, 12)  # k1 unseen for 10 steps: k4 takes its slot
    assert k[1] not in t.live and t.refused[k[1]] == 2 and k[1] not in t.dead and k[4] not in t.refused
    assert (t.aged, t.killed, t.full, t.learned) == (1, 0, 1, 5)
    assert t.deltas().tolist() == [[2, k[4], 5]]
    see(t, k[1:2], 2, 13)  # its token: learned again, in the slot of k2 (seen at 3), now the stalest
    assert t.lookup(np.array(k[1:3], np.int64)).tolist() == [2, -1] and t.refused[k[2]] == 2 and t.aged == 2
    see(t, k[2:3], 7, 14)  # an aged key with another token: buried, not killed
    assert k[2] in t.dead and k[2] not in t.refused and t.killed == 0
    see(t, k[5:6], 5, 15)  # k3 (seen at 4) ages
    see(t, k[3:4], 2, 16, forced=False)  # an aged key at a choice: buried
    assert k[3] in t.dead and k[3] not in t.refused and (t.aged, t.killed) == (3, 0)
    see(t, k[6:7], 5, 17)  # every key seen within 10 steps: refused
    assert t.full == 2 and k[6] in t.refused and len(t.live) == 4


def test_ageing_spares_the_steps_own_keys_and_waits_for_an_install(monkeypatch) -> None:
    """A stale key sighted anywhere in the same step is not aged, even after the new key in the step's order; and while
    a step's install of changes waits (`MAX_DELTAS`), nothing ages: the new key is refused until the device has taken
    them."""
    t = ft.ForcedTable(capacity=8, age=10)
    k = one_window(5)
    for i in range(4):
        see(t, k[i:i + 1], 2, 1)
    t.deltas()
    t.observe(np.array([k[4], k[0], k[1], k[2]], np.int64), np.array([5, 2, 2, 2]), np.full(4, True), 20)
    assert t.aged == 1 and t.refused[k[3]] == 2 and all(x in t.live for x in [*k[:3], k[4]])
    monkeypatch.setattr(ft, "MAX_DELTAS", 4)
    t = ft.ForcedTable(capacity=8, age=10)
    for i in range(4):
        see(t, k[i:i + 1], 2, 1)
    see(t, k[4:5], 5, 20)  # 4 changes wait
    assert (t.full, t.aged) == (1, 0)
    t.deltas()
    see(t, k[4:5], 5, 21)
    assert (t.full, t.aged) == (1, 1)


def test_a_table_with_room_ages_nothing() -> None:
    """Ageing acts only on a key whose probe slots are all taken: random traffic (keys renewed, killed at a choice or by
    another token, refused, forgotten) gives step for step the same changes, live keys and counts at any `age` as with
    ageing off, on a table with room; and on a small full one whose keys never go `age` steps unseen."""
    rng = np.random.default_rng(3)
    for cap, n_keys, ages in ((1 << 16, 3000, (0, 1, 50)), (64, 400, (0, 10 ** 9))):
        pool = rng.integers(1, 1 << 62, n_keys)
        tabs = [ft.ForcedTable(capacity=cap, max_dead=256, age=a) for a in ages]
        for step in range(1, 301):
            i = np.minimum(rng.zipf(1.3, 24) - 1, n_keys - 1)
            h, tok = pool[i], (pool[i] % 7).astype(np.int64)
            tok[rng.random(24) < 0.02] += 1  # another token now and then
            forced = rng.random(24) < 0.9
            c = int(rng.integers(1, 9)) if step % 3 else 1 << 20  # the changes a step installs
            out = []
            for t in tabs:
                t.observe(h, tok, forced, step)
                out.append((t.deltas(c).tolist(), dict(t.live), (t.learned, t.killed, t.full, t.forgotten, t.aged)))
            assert all(o == out[0] for o in out[1:]), (cap, step)
        assert tabs[0].learned > 100 and tabs[-1].aged == 0 and (cap > 64 or tabs[0].full > 0)


def test_the_override_is_the_host_tables_answer() -> None:
    """The device's torch form against the host: the worked example (a verify row that accepted 2 drafts, its staged
    context the 4 tokens through its pending one), a SAMPLE row (a = 0), and rows gated by an unmasked first sample
    token or a grammar id of 0; every draft's key slides over the drafts before it, the last draft included."""
    from types import SimpleNamespace

    from llm_mini_infer.runner.cuda.overrides import DraftOverrides

    k, n, slots = 4, ft.CONTEXT, 6
    rng = np.random.default_rng(3)
    host = ft.ForcedTable()
    ov = DraftOverrides(torch.device("cpu"), k)
    ov.allocate(slots)
    gid = ft.grammar_id("g")
    # rows: (slot, its context, a, its window's samples y0..yk, masked, grammar id)
    rows = [(1, [6, 7, 8, 9], 2, [10, 11, 12, 50, 51], True, gid),  # the worked example: drafts index 13 first
            (2, [ft.START, ft.START, 20, 21], 0, [22, 60, 61, 62, 63], True, gid),  # a SAMPLE row after a prefill
            (3, [30, 31, 32, 33], 1, [34, 35, 70, 71, 72], False, gid),  # unmasked this step: gated
            (4, [40, 41, 42, 43], 1, [44, 45, 80, 81, 82], True, 0)]  # grammar id 0: gated
    true_next = {}  # each row's reference continuation after its new pending token
    for slot, ctx, a, y, _, _ in rows:
        seqv = ctx + y[:a + 1]
        cont = [int(x) for x in rng.integers(100, 200, k)]
        true_next[slot] = cont
        full = seqv + cont
        for j in range(k):  # teach every draft position's key but row 1's draft 2
            if slot == 1 and j == 2:
                continue
            key = np.array([full[len(seqv) + j - n:len(seqv) + j]], np.int64)
            host.observe(ft.hashes(key, gid), np.array([cont[j]]), np.array([True]), 1)
    d = host.deltas(1 << 20)
    ov.table.index_copy_(0, torch.as_tensor(d[:, 0]), torch.as_tensor(d[:, 1:]))
    for slot, ctx, *_r, g in rows:
        ov.ctx[slot] = torch.tensor([*ctx, g])
    st = sum(1 + k for _ in rows)
    s_mask = [m for i, r in enumerate(rows) for m in [i if r[4] else -1] * (1 + k)]
    s = SimpleNamespace(c_row=torch.arange(4), c_slot=torch.tensor([r[0] for r in rows]),
                        r_s0=torch.tensor([i * (1 + k) for i in range(4)]), s_mask=torch.tensor(s_mask),
                        y=torch.tensor([x for r in rows for x in r[3]]), arange64=torch.arange(64),
                        drafts=torch.full((k, 4), 499, dtype=torch.int64))
    a = torch.tensor([r[2] for r in rows])
    for j in range(k):
        s.drafts[j] = 499 - j  # what the drafter drew
        ov.apply_ref(s, a, st, 4, j, k)
    got = s.drafts.t().tolist()
    # draft 2's key was not taught: the drafter's; so draft 3's key holds that token, unseen: the drafter's too
    assert got[0] == [*true_next[1][:2], 497, 496]
    assert got[1] == true_next[2]  # every draft, the last included
    assert got[2] == [499, 498, 497, 496] and got[3] == [499, 498, 497, 496]  # gated
    assert ov.count.tolist() == [2 + 4, 2 + 4]


@pytest.mark.parametrize("n_rows", [1, 3])
def test_learning_reads_the_masks_verification_read(pair, n_rows) -> None:
    """The scheduler learns, at each verify row, the masks before its committed tokens only: with the table on, the
    rows' learned keys are exactly the reference's positions they committed (every position forced), never a mask past
    the accepted drafts (`Inflight.ov_read`)."""
    refs = {i: ref_of(40 + i, 24) for i in range(n_rows)}
    r = forced_run(pair, refs, ov=True)
    for i in range(n_rows):
        r.add(i, seq(7 + i, i), max_tokens=40, grammar=f"forced:{i}", ignore_eos=False)
    r.run()
    t = r.sched.ftable
    want = set()
    for i in range(n_rows):
        full = [ft.START] * ft.CONTEXT + refs[i]
        for q in range(2, len(refs[i])):  # the forced prefix (2 tokens) is context only
            want.add(int(ft.hashes(np.array([full[q:q + ft.CONTEXT]], np.int64),
                                   ft.grammar_id(f"forced:{i}"))[0]))
    assert set(t.live) == want and t.killed == 0


def test_override_inputs_that_break_the_contract_raise(pair, monkeypatch) -> None:
    """The late input's checks (`plan_checks.check_overrides`, in `launch_sample`): a context token or a table token
    outside the vocabulary, a change to slot 0, past the table or twice, too many changes; a runner without the setting
    takes no override input; and a bad change the scheduler stages fails the step that carries it."""
    from llm_mini_infer.runner.base import OverrideBuffer, PlanError
    from llm_mini_infer.runner.cuda.plan_checks import check_overrides
    from llm_mini_infer.runner.fake import FakeRunner

    def buf(ctx=0, deltas=()) -> OverrideBuffer:
        b = OverrideBuffer(ctx=np.full((5, ft.CONTEXT + 1), ctx, np.int64), n_deltas=np.array([len(deltas)]),
                           deltas=np.zeros((8, 3), np.int64))
        if deltas:
            b.deltas[:len(deltas)] = deltas
        return b

    check_overrides(1, buf(-1, [(1, 5, 7), (2, 0, -1)]), VOCAB, 16, 8)
    for b, match in ((buf(VOCAB), "context token out of vocabulary"), (buf(-2), "context token out of vocabulary"),
                     (buf(0, [(0, 5, 7)]), "slots out of range or repeated"),
                     (buf(0, [(16, 5, 7)]), "slots out of range or repeated"),
                     (buf(0, [(3, 5, 7), (3, 6, 8)]), "slots out of range or repeated"),
                     (buf(0, [(3, 5, VOCAB)]), "table token out of vocabulary"),
                     (buf(0, [(3, 5, -1)]), "table token out of vocabulary"),
                     (buf(0, [(3, 0, 4)]), "table token out of vocabulary")):
        with pytest.raises(PlanError, match=match):
            check_overrides(1, b, VOCAB, 16, 8)
    with pytest.raises(PlanError, match="9 draft-override table changes"):
        check_overrides(1, OverrideBuffer(ctx=np.zeros((2, ft.CONTEXT + 1), np.int64), n_deltas=np.array([9]),
                                          deltas=np.zeros((9, 3), np.int64)), VOCAB, 16, 8)
    plain = Run(pair, K)
    with pytest.raises(PlanError, match="takes no draft overrides"):
        plain.r.override_buffer(None)
    with pytest.raises(PlanError, match="takes no draft overrides"):
        FakeRunner(vocab_size=VOCAB, max_positions=1024, mtp_k=K).override_buffer(None)
    r = forced_run(pair, {0: ref_of(60, 20)}, ov=True)
    monkeypatch.setattr(r.sched.ftable, "deltas", lambda cap: np.array([[5, 123, VOCAB]], np.int64))
    r.add(0, seq(9, 0), max_tokens=30, grammar="forced:0", ignore_eos=False)
    with pytest.raises(PlanError, match="table token out of vocabulary"):
        r.run()
