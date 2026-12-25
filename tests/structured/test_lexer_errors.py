"""A grammar the library cannot lex within its limits fails its requests visibly, and the next request with it compiles
it afresh.

llguidance's Python `deep_copy` is a shallow clone, so every request on one compiled grammar shares its lexer, and the
lexer's error at its limits (its states, or one mask's fuel, which `grammar.spec` sets) is sticky. A matcher's own
error flag rises at the call that fails the lexer, and on a failed one only at its own next mask or token that needs
it; its mask then allows the EOS alone and it reads as stopped. Before the fix, a request whose lexer failed ended as
an ordinary stop with a document its grammar never finished (or went on unconstrained under ignore_eos), and every
later request on the same text ended after one EOS, with no counter moved. Now the scheduler reads the flags of the
matchers that computed a step's masks (`grammar_fault`), and of a request's matcher after its lookahead walk
(`end_drafts`): a request that sampled where its grammar failed fails with the engine's error, counted once, and the
failed compile leaves the caches by identity (`Grammars.drop`), builds of its prefix in flight included.
- On the fake grammar (`fake_grammar.spec(..., fail=)`: a lexer shared by a compile's matchers that fails at a token
  count), through the engine loop: a failure mid-document; at a request's first mask; inside a verify row's walk, the
  target rejecting the walked draft; past the tokens a row could deliver; in the lookahead walk, before the EOS-free
  finish; under ignore_eos; around a preemption; with a build of the prefix in flight; and an old request failing after
  a fresh compile. Requests on other texts, and those whose document finished first, are untouched; a request after
  the failure compiles again and completes.
- On llguidance with Gemma 4's tokenizer: a schema whose integer `multipleOf` has a large range runs out of the lexer's
  fuel at the mask after its first digit 1 (`{"s":1`), at the server's limits (its text is built without the server's
  checks, which refuse it); the scheduler's own calls are driven as a step drives them (as in
  `test_masks_after_drafts.py`), with the failure at a row's first mask and inside a walk.
- The library's behaviour itself (`test_llguidance_shares_a_lexer_and_keeps_its_error`), so that the eviction is
  revisited when a release gives each copy a lexer of its own.
"""

from __future__ import annotations

import json
import logging
import random
from typing import Any

import numpy as np
import pytest

from llm_mini_infer.engine.messages import AddRequest, FinishReason
from llm_mini_infer.grammar.engine import Grammars, words
from llm_mini_infer.grammar.spec import _guidance_text, json_schema_grammar
from llm_mini_infer.runner.fake import unpack_mask
from llm_mini_infer.sched import scheduler as sched_mod
from llm_mini_infer.sched.scheduler import Inflight, Req, Scheduler, eos_only

from ..support.compile_jobs import manual
from ..support.fake_grammar import FakeGrammar, FakeMatcher, spec
from ..support.harness import EOS, Harness, Spec
from ..support.paths import MODELS_DIR
from ..support.sched_cases import VOCAB

ERROR, STOP, LENGTH = FinishReason.ERROR, FinishReason.STOP, FinishReason.LENGTH
F = 12  # the fake lexer fails at a mask or token at this many output tokens
T = spec(21, 2, 40, fail=F)
OTHER = spec(22, 2, 40)


# -- the fake grammar, through the engine loop ------------------------------------------------------------------------


class Run:
    """A harness whose finished requests are kept, to check that their matchers are gone. `step` runs one turn, its
    accounting checked; `check` checks a finished run: the requests that failed and nothing else, each counted once,
    their tokens a prefix of the fake's prediction from a fresh compile but for a last EOS their failed mask allowed
    alone, then the harness's own checks (pages, slots, the cache)."""

    def __init__(self, specs: list[Spec] = (), **kw: Any):
        self.h = Harness(specs=list(specs), vocab=VOCAB, **kw)
        self.finished: list[Req] = []
        to_finished = self.h.sched._to_finished

        def keep(req: Req) -> None:
            self.finished.append(req)
            to_finished(req)

        self.h.sched._to_finished = keep

    @property
    def g(self) -> Grammars:
        return self.h.sched.grammars

    def add(self, s: Spec) -> None:
        """A request arriving now (the harness reads its specs' EOS positions only at its start)."""
        self.h.specs[s.rid] = s
        if s.eos_after is not None:
            self.h.runner.eos_at.setdefault(s.seed, set()).add(s.prompt_len + s.eos_after)
        self.h.add(s)

    def step(self) -> None:
        rep = self.h.core.step()
        if rep is not None:
            self.h.collect(rep)
        self.h.sched.check_accounting(full=True)

    def until(self, rid: int, turns: int = 300) -> None:
        for _ in range(turns):
            self.step()
            if self.h.results[rid].finish:
                return
        raise AssertionError(f"request {rid} did not finish")

    def finish(self, jobs: Any = None, turns: int = 500) -> None:
        """Steps until idle (requests added with `add`; `jobs`: their builds, completed each turn)."""
        for _ in range(turns):
            if jobs is not None:
                jobs.complete_all()
            self.step()
            if not self.h.core.busy:
                return
        raise AssertionError("not idle")

    def check(self, failed: set[int]) -> None:
        h, s = self.h, self.h.sched
        got = {rid for rid, r in h.results.items() if r.finish == ERROR}
        assert got == failed, f"failed {sorted(got)}, expected {sorted(failed)}"
        assert (self.g.errors, s.num_failed) == (len(failed), len(failed)), "each failed request counted once"
        for rid in failed:
            r = h.results[rid]
            exp = h.expected(h.specs[rid])
            n = len(r.tokens)
            if n and r.tokens[-1] == EOS and exp[n - 1] != EOS:
                r.tokens = r.tokens[:-1]  # its failed mask's EOS, where the prediction's fresh lexer allows more
            assert r.tokens == exp[:len(r.tokens)], f"request {rid}: tokens differ from the prediction"
        h.check(failed_ok=True)
        assert not s.masked.any() and s.n_masked == 0, "a slot left masked"
        assert all(r.matcher is None and r.aside is None for r in self.finished), "a matcher left behind"


@pytest.mark.parametrize("mtp_k", [0, 3])
def test_a_lexer_that_fails_mid_document_fails_its_requests_and_the_next_compiles_afresh(mtp_k: int) -> None:
    """The request whose mask fails the lexer, and one in flight on the same compile, fail with the error, counted
    once each; one whose document finished first, one on another text and one arriving after the failure (on a compile
    of its own) complete."""
    r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T),
             Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=T, eos_after=4),  # complete before the failure
             Spec(rid=2, prompt_len=12, max_tokens=25, seed=3, grammar=OTHER),
             Spec(rid=3, prompt_len=13, max_tokens=30, seed=4, grammar=T, arrive=2),  # in flight at the failure
             Spec(rid=4, prompt_len=14, max_tokens=30, seed=5, grammar=T, arrive=60, eos_after=6)], mtp_k=mtp_k)
    r.h.run()
    res = r.h.results
    assert (res[1].finish, res[2].finish, res[4].finish) == (STOP, LENGTH, STOP)
    assert r.g.compiles == 3, "T, OTHER, and T afresh after the failure"
    r.check({0, 3})


@pytest.mark.parametrize("forced", [False, True])
def test_a_request_waiting_on_a_failed_compile_fails_at_its_first_mask(forced: bool) -> None:
    """A request that took the compile before its lexer failed, admitted after with no other compile of its text
    cached: its first mask fails (with a forced prefix, its matcher first refuses the prefix, with no error, and its
    chunk samples). A request arriving later compiles afresh and completes."""
    t = spec(23, 2, 40, lead=2, fail=F) if forced else T
    r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=t),
             Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=t, arrive=1, eos_after=5),  # waits: one slot
             Spec(rid=2, prompt_len=12, max_tokens=30, seed=3, grammar=t, arrive=60, eos_after=5)],
            max_num_seqs=1, forced_prefix=forced)
    r.h.run()
    assert r.h.results[2].finish == STOP and r.h.results[1].tokens in ([], [EOS])
    assert r.g.compiles == 2
    r.check({0, 1})


def test_a_request_waiting_on_a_failed_compile_takes_a_fresh_one_at_its_admission() -> None:
    """The text compiled afresh while a request holding the failed compile waits: its admission takes the fresh one,
    and it completes."""
    r = Run(max_num_seqs=1)
    r.add(Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T))
    r.add(Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=T, eos_after=5))  # waits: one slot
    x = r.h.sched.reqs[1].compiled
    r.until(0)
    r.add(Spec(rid=2, prompt_len=12, max_tokens=30, seed=3, grammar=T, eos_after=6))  # compiles afresh, and waits
    assert r.g._cache[T] is not x
    r.finish()
    assert (r.h.results[1].finish, r.h.results[2].finish) == (STOP, STOP) and r.g.compiles == 2
    r.check({0})


def test_a_lexer_failing_inside_a_walk_fails_the_request_that_keeps_the_copy() -> None:
    """Under MTP the matcher that walks a row's drafts is set aside, and a copy taken before the walk stands in for it:
    when the lexer fails inside the walk, only the walker's flag rises, and the target, whose mask after the failed
    draft allows the EOS alone, rejects the next walked draft, so the request keeps the copy. It fails all the same, and
    the rows the walk left after the failed one allow the EOS alone, as the masks nobody reads do."""
    r = Run([Spec(rid=i, prompt_len=9 + i, max_tokens=30, seed=40 + i, grammar=spec(30 + i, 2, 40, fail=F))
             for i in range(12)], mtp_k=3, accept_p=0.95)
    sched, be = r.h.sched, r.g.backend
    walks: list[tuple[int, int]] = []  # each failed walk's first row and rows
    seen = {"walker failed": 0, "copy healthy": 0, "draft rejected": 0}
    fill, fill_masks = be.fill, sched.fill_masks

    def watch_fill(singles, drafts, buf):
        fill(singles, drafts, buf)
        for m, i, ds in drafts:
            if m.is_error():
                walks.append((i, 1 + len(ds)))
                seen["walker failed"] += 1
                req = next(q for q in sched.slot_req if q is not None and q.aside is not None and q.aside[1] is m)
                seen["copy healthy"] += not req.matcher.is_error()

    def watch_fill_masks(inf, buf, ob=None):
        n = fill_masks(inf, buf, ob)
        for i, rows in walks:
            allowed = [np.flatnonzero(unpack_mask(buf[i + j], VOCAB)).tolist() for j in range(rows)]
            j = allowed.index([EOS])  # the failed row
            seen["draft rejected"] += j < rows - 1
            assert all(a == [EOS] for a in allowed[j:]), "a row after the failure left as it was"
        walks.clear()
        return n

    be.fill, sched.fill_masks = watch_fill, watch_fill_masks
    r.h.run()
    assert seen["walker failed"] and seen["copy healthy"] and seen["draft rejected"], seen
    r.check(set(range(12)))


def test_a_walk_on_a_lexer_failed_earlier_in_its_fill_fails_its_request() -> None:
    """A request a few tokens into its grammar's forced opening when another request fails their shared lexer: as
    llguidance's, the fake then serves the forced token as its row-0 mask, unflagged, and the walk of its drafts (the
    forced tokens, as a drafter drafts them: scripted samples) fails in the consume of the first, leaving its other rows
    as the buffer held them. Here they hold what an earlier step could have left: a row that allows the EOS among
    others, then the EOS alone. After the fill those rows allow the EOS alone and the walk is cut to its first draft at
    most, so no row the walk left is read; the request fails."""
    t = spec(26, 2, 40, lead=6, fail=F)  # positions 0 to 5 forced
    m = FakeGrammar(VOCAB, (EOS,)).instance(FakeGrammar(VOCAB, (EOS,)).compile(t))
    opening = []
    for _ in range(6):
        opening.append(m.forced_token())
        m._step(opening[-1])
    shapes = 0
    for arrive in range(1, 16):
        r = Run([Spec(rid=0, prompt_len=10, max_tokens=40, seed=3, grammar=t),
                 Spec(rid=1, prompt_len=6, max_tokens=40, seed=4, grammar=t, arrive=arrive)], mtp_k=3, accept_p=0.95)
        r.h.runner.scripts[4] = (6, opening)
        sched, be = r.h.sched, r.g.backend
        walks: list[tuple[int, int, Any]] = []  # each walk failed in a consume: its first row, its rows, its matcher

        def stale(singles: Any, drafts: Any, buf: np.ndarray, fill: Any = be.fill, walks: list = walks) -> None:
            for _, i, ds in drafts:
                buf[i + 1] = -1
                buf[i + 2:i + 1 + len(ds)] = eos_only(buf.shape[1], EOS)
            fill(singles, drafts, buf)
            walks.extend((i, 1 + len(ds), w) for w, i, ds in drafts if w.is_error() and w.n and w.c.forced_at(w.n))

        def watch(inf: Any, buf: np.ndarray, ob: Any = None, fill_masks: Any = sched.fill_masks, walks: list = walks,
                  sched: Scheduler = sched) -> int:
            nonlocal shapes
            n = fill_masks(inf, buf, ob)
            for i, rows, w in walks:
                assert all(np.flatnonzero(unpack_mask(buf[i + j], VOCAB)).tolist() == [EOS] for j in range(1, rows)), \
                    "a row the walk left is read"
                q = next(x for x in sched.slot_req if x is not None and x.aside is not None and x.aside[1] is w)
                assert len(q.aside[2]) <= 1
                shapes += 1
            walks.clear()
            return n

        be.fill, sched.fill_masks = stale, watch
        r.h.run()
        res = r.h.results
        assert res[0].finish == ERROR, arrive
        r.check({rid for rid, x in res.items() if x.finish == ERROR})
    assert shapes, "no walk failed in a consume"


def test_a_request_arriving_in_the_turn_after_the_failing_fill_compiles_afresh() -> None:
    """The compile whose lexer a fill fails leaves the cache at that fill, not when the step's tokens come back: a
    request that arrives in the next turn compiles afresh and completes."""
    r = Run()
    r.add(Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T))
    x = r.h.sched.reqs[0].compiled
    be, failed = r.g.backend, []

    def watch(singles: Any, drafts: Any, buf: np.ndarray, fill: Any = be.fill) -> None:
        fill(singles, drafts, buf)
        failed.extend(m for m, *_ in (*singles, *drafts) if m.is_error())

    be.fill = watch
    for _ in range(100):
        r.step()
        if failed:
            break
    assert failed and not r.h.results[0].finish
    r.add(Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=T, eos_after=5))
    assert r.h.sched.reqs[1].compiled is not x
    r.finish()
    assert r.h.results[1].finish == STOP and r.g.compiles == 2
    r.check({0})


def test_a_failed_row_is_told_by_every_eos_id() -> None:
    """A failed mask allows every EOS id of the grammar: with several (one at bit 31 of a word), a walk whose first
    mask failed is read as failed there, and its request fails at the EOS it sampled."""
    eos_only_row = sched_mod.eos_only_row
    words_ = np.zeros(4, np.int32)
    for t in (31, 63, 100):
        words_.view(np.uint32)[t >> 5] |= np.uint32(1 << (t & 31))
    assert eos_only_row(words_, frozenset({31, 63, 100})) and not eos_only_row(words_, frozenset({31}))
    more = words_.copy()
    more.view(np.uint32)[0] |= np.uint32(1 << 5)
    assert not eos_only_row(more, frozenset({31, 63, 100})) and eos_only_row(np.zeros(4, np.int32), frozenset())
    ids = (31, 63, 999)
    rig = Rig(Grammars(FakeGrammar(VOCAB, ids)), k=3, text=spec(27, 2, 40, fail=F))
    req = rig.admit(0)
    m = req.matcher
    for _ in range(F):  # to the state whose mask fails the lexer
        assert m.consume_tokens([next(t for t in np.flatnonzero(m._allowed()).tolist() if t not in ids)])
    c, drafts = m.deep_copy(), []
    for _ in range(3):
        drafts.append(next(t for t in np.flatnonzero(c._allowed()).tolist() if t not in ids))
        c._step(drafts[-1])
    rows = rig.fill(0, drafts)
    assert rig.allowed(rows[0]) == list(ids) and req.aside[1].is_error() and req.aside[2] == []
    assert rig.deliver(0, [31]) == ERROR and rig.g.errors == 1


@pytest.mark.parametrize("silent", [False, True])
def test_with_several_mask_threads_a_walk_another_thread_cut_short_fails(silent: bool) -> None:
    """With more than one mask thread (`dev.structured_output.threads`) llguidance fills a step's walks in parallel:
    another thread can fail the shared lexer between a walk's mask and its next draft, which is then refused without a
    flag (away from a forced position), so the walk stops short, unflagged, and leaves its other rows as the buffer held
    them. The fill below replays that order on the fake: the other thread's mask fails the lexer and flags its own
    request, or (`silent`) fails it with no flag anywhere, as a forced position's mask can. Each compile among the walks
    is tried once and every walk on one that failed is taken as failed: its rows after the first allow the EOS alone,
    and the request that takes its draft and samples the EOS there fails."""
    g = Grammars(FakeGrammar(VOCAB, (EOS,)))
    rig = Rig(g, k=3, text=spec(28, 2, 40, fail=F))
    a, b = rig.admit(0), rig.admit(1)
    for m, n in ((a.matcher, F), (b.matcher, 3)):
        for _ in range(n):
            assert m.consume_tokens([next(t for t in np.flatnonzero(m._allowed()).tolist() if t != EOS)])
    c, d = b.matcher.deep_copy(), []
    for _ in range(3):
        d.append(next(t for t in np.flatnonzero(c._allowed()).tolist() if t != EOS))
        c._step(d[-1])

    def racing(singles: Any, drafts: Any, buf: np.ndarray) -> None:
        ((mb, ib, db),) = drafts
        buf[ib] = mb.words()  # B's first mask; then another thread fails the lexer; then B's next draft
        if silent:
            mb.c.lexer.error = "lexer error: too many expressions constructed"
        else:
            ((ma, ia),) = singles
            buf[ia] = ma.words()
            assert ma.is_error()
        assert mb.try_consume_tokens(db[:1]) == 0 and not mb.is_error()

    g.backend.fill, g.backend.threads = racing, 2
    stale = np.stack([np.zeros(rig.words, np.int32), np.full(rig.words, -1, np.int32), eos_only(rig.words, EOS),
                      eos_only(rig.words, EOS)])
    rows = rig.fill_rows({1: d} if silent else {0: None, 1: d}, {1: stale})[1]
    assert rig.allowed(rows[0]) and all(rig.allowed(r) == [EOS] for r in rows[1:]), "a row the walk left is read"
    toks = {1: [d[0], EOS]} if silent else {0: [EOS], 1: [d[0], EOS]}
    assert set(rig.deliver_rows(toks).values()) == {ERROR} and g.errors == len(toks) and rig.text not in g._cache


@pytest.mark.parametrize("threads", [1, 2])
def test_with_several_mask_threads_each_compile_is_tried_once_a_fill(threads: int, monkeypatch) -> None:
    """The try of the several-threads branch costs one copy and one consume per compile a fill, never one per walked
    row, and nothing with one thread: four walked rows on one healthy compile make the four copies their walks need,
    and with two threads one copy and one consume more (counted outside the backend's own fill)."""
    g = Grammars(FakeGrammar(VOCAB, (EOS,)))
    g.backend.threads = threads
    rig = Rig(g, k=3, text=spec(29, 2, 40, fail=F))
    reqs = [rig.admit(s) for s in range(4)]
    drafts = {}
    for s, q in enumerate(reqs):
        m = q.matcher
        for _ in range(2):
            assert m.consume_tokens([next(t for t in np.flatnonzero(m._allowed()).tolist() if t != EOS)])
        c, drafts[s] = q.matcher.deep_copy(), []
        for _ in range(3):
            drafts[s].append(next(t for t in np.flatnonzero(c._allowed()).tolist() if t != EOS))
            c._step(drafts[s][-1])
    n, inside = {"copy": 0, "consume": 0}, [False]
    deep_copy, consume = FakeMatcher.deep_copy, FakeMatcher.consume_tokens

    def counted_copy(self: FakeMatcher) -> FakeMatcher:
        n["copy"] += not inside[0]
        return deep_copy(self)

    def counted_consume(self: FakeMatcher, tokens: list[int]) -> bool:
        n["consume"] += not inside[0]
        return consume(self, tokens)

    def walled(singles: Any, walks: Any, buf: np.ndarray, fill: Any = g.backend.fill) -> None:
        inside[0] = True
        try:
            fill(singles, walks, buf)
        finally:
            inside[0] = False

    monkeypatch.setattr(FakeMatcher, "deep_copy", counted_copy)
    monkeypatch.setattr(FakeMatcher, "consume_tokens", counted_consume)
    g.backend.fill = walled
    rig.fill_rows(drafts)
    assert all(q.aside is not None and len(q.aside[2]) == 3 for q in reqs), "four walks"
    assert (n["copy"], n["consume"]) == ((5, 1) if threads > 1 else (4, 0)), n


@pytest.mark.parametrize("mtp_k", [0, 3])
def test_a_request_fails_when_it_samples_past_the_failure(mtp_k: int) -> None:
    """The lexer fails at the mask after F tokens. A request that samples there fails. One whose max_tokens stops it
    before ends LENGTH with its document, though a verify row's walk went past the end and failed the lexer, unless
    that row took more than its first token: a failed walk's rows after its first are not trusted (`fill_masks`), so
    that request fails too. Without drafts no mask looks past a request's tokens."""
    past = 0  # runs whose request ended LENGTH after a walk failed the lexer past its tokens
    for seed in range(1, 9):
        for max_tokens in range(F - 3, F + 3):
            r = Run([Spec(rid=0, prompt_len=10, max_tokens=max_tokens, seed=seed, grammar=T)], mtp_k=mtp_k,
                    accept_p=0.95)
            lexer = r.g.compile(T).lexer
            r.h.run()
            res = r.h.results[0]
            failed = lexer.error != ""
            assert res.finish == (ERROR if max_tokens > F else LENGTH) or (mtp_k and failed and res.finish == ERROR), \
                (seed, max_tokens, res.finish)
            r.check({0} if res.finish == ERROR else set())
            assert failed == (max_tokens > F) or mtp_k, max_tokens
            past += failed and res.finish == LENGTH
            assert not failed or T not in r.g._cache, "a failed compile left cached"
    assert past or not mtp_k, "no walk went past a request's last token"


def test_a_lexer_failing_in_the_lookahead_walk_fails_the_request_before_the_eos_free_finish(monkeypatch) -> None:
    """At its state limit the lexer can fail in any call, `try_consume_tokens` too: the lookahead walk over a row's next
    drafts (`end_drafts`, after its tokens are taken) then leaves the request's matcher failed, reading as stopped,
    before the EOS-free finish picks the rows whose grammar stopped. The request fails instead."""
    walked: list[bool] = []
    end_drafts = sched_mod.end_drafts

    def watch(m, drafts):
        out = end_drafts(m, drafts)
        walked.append(m.is_error())
        return out

    monkeypatch.setattr(sched_mod, "end_drafts", watch)
    specs = [Spec(rid=i, prompt_len=9 + i, max_tokens=30, seed=60 + i, grammar=spec(40 + i, 2, 40, fail=-F))
             for i in range(6)]
    r = Run(specs, mtp_k=3, accept_p=0.95, eos_free_finish=True)
    r.h.run()
    assert any(walked), "no lookahead walk failed the lexer"
    r.check(set(range(6)))
    assert not any(s.grammar in r.g._cache for s in specs), "a compile whose lexer failed left cached"


def test_an_abort_after_a_failed_mask_still_drops_the_compile() -> None:
    """Aborted at every turn around its lexer's failure, the abort crossing the step that read the failed mask too:
    the compile leaves the cache whenever a failed matcher leaves with its request, so a request after it compiles
    afresh and completes."""
    crossed = 0  # runs whose abort took a request whose matcher had failed
    for at in range(1, 40):
        r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T, abort_at=at),
                 Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=T, arrive=40, eos_after=5)])
        s = r.h.sched

        def watch(rids: list[int], *a: Any, s: Scheduler = s, abort: Any = s.abort) -> None:
            nonlocal crossed
            q = s.reqs.get(rids[0])
            m = q.matcher if q is not None else None
            crossed += m is not None and m.is_error()
            abort(rids, *a)

        s.abort = watch
        r.h.run()
        res = r.h.results
        assert res[0].finish in (ERROR, FinishReason.ABORT) and res[1].finish == STOP, at
        r.check({0} if res[0].finish == ERROR else set())
    assert crossed, "no abort crossed the failed mask"


@pytest.mark.parametrize(("mtp_k", "fail"), [(0, F), (3, -F)])
def test_under_ignore_eos_a_failed_lexer_fails_the_request_instead_of_unmasking_it(mtp_k: int, fail: int) -> None:
    """Under ignore_eos the EOS its failed mask allows would end its grammar (a failed matcher reads as stopped) and
    the request would go on unconstrained: it fails. At the state limit under MTP, with no lookahead walk under
    ignore_eos, the walk that fails the lexer is the one counting a row's drafts the grammar takes (`validate_tokens`,
    before the masks): the matcher that walks then fails, and its copy with it."""
    r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=spec(21, 2, 40, fail=fail), ignore_eos=True)],
            mtp_k=mtp_k, accept_p=0.95)
    r.h.run()
    r.check({0})


def test_a_held_sample_from_before_the_failed_mask_leaves_its_request_waiting() -> None:
    """A request preempted while a verify row is in flight whose walk failed the lexer past the tokens the target took:
    that sample came from masks before the failure, so it is delivered and the request waits for its readmission (which
    fails it there, on the failed compile). Searched over a few runs; at least one must be such a sample."""
    went_on = 0
    for accept_p in (0.5, 0.7):
        for seed in range(1, 7):
            for at in range(4, 10):
                r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=seed, grammar=T, preempt_at=at),
                         Spec(rid=1, prompt_len=6, max_tokens=30, seed=seed + 50, grammar=T)], mtp_k=3,
                        accept_p=accept_p)
                s = r.h.sched

                def watch(inf: Any, *a: Any, s: Scheduler = s, deliver: Any = s._deliver_held) -> int:
                    nonlocal went_on
                    faults = dict(getattr(s, "_held_fault", {}))
                    held = {aid: q for aid, q in s._held.items() if aid in faults}
                    errors = s.grammars.errors
                    n = deliver(inf, *a)
                    went_on += any(q.status == sched_mod.WAITING for q in held.values()) and s.grammars.errors == errors
                    return n

                s._deliver_held = watch
                r.h.run()
                r.check({0, 1})
    assert went_on, "no held sample from before a failed mask"


@pytest.mark.parametrize("mtp_k", [0, 3])
def test_a_preemption_around_the_failure_fails_the_request_once(mtp_k: int) -> None:
    """Preempted at every turn around its lexer's failure: with the failed mask's sample in flight (delivered to it
    while it waits: it fails there), before (its readmission's replay or first mask fails), or after another request
    failed the shared lexer. It fails, once, every time."""
    held = 0  # runs that preempted it with its failed mask's sample in flight
    for at in range(1, 60):
        r = Run([Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T, preempt_at=at),
                 Spec(rid=1, prompt_len=6, max_tokens=30, seed=2, grammar=T)], mtp_k=mtp_k)
        s = r.h.sched

        def watch(slot: int, path: int = -1, s: Scheduler = s, preempt: Any = s._preempt) -> None:
            nonlocal held
            q = s.slot_req[slot]
            m, a = q.matcher, q.aside
            held += s.pending[slot] == 1 and m is not None and (m.is_error() or (a is not None and a[1].is_error()))
            preempt(slot, path)

        s._preempt = watch
        r.h.run()
        if not s.num_preemptions:
            break  # it had finished by then, and at every later turn
        r.check({0, 1})
    assert at > 5 and held, (at, held)


def test_a_build_of_the_prefix_in_flight_at_the_eviction_is_not_shared_after_it() -> None:
    """A request that wants the forced prefix of a cached grammar whose prefix is not cached shares a build of the
    prefix alone, which walks the cached compile. Its lexer fails meanwhile: the request already sharing that build gets
    the failed compile from it (and the fresh one at its admission), one arriving after the eviction builds a compile of
    its own, and no prefix walked on the failed compile is stored."""
    t = spec(24, 2, 40, lead=2, fail=F)
    r = Run(forced_prefix=True, max_num_seqs=2)
    jobs, g, h = manual(r.g), r.g, r.h
    r.add(Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=t, stop_strings=True))  # no prefix wanted
    jobs.complete()
    r.step()
    x = h.sched.reqs[0].compiled
    r.add(Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=t, eos_after=6))  # a build of x's prefix
    shared = h.sched.reqs[1].future
    assert len(jobs) == 1 and g.building == 1
    r.until(0)
    assert t not in g._cache and g.building == 1
    r.add(Spec(rid=2, prompt_len=12, max_tokens=30, seed=3, grammar=t, eos_after=5))
    assert len(jobs) == 2 and h.sched.reqs[2].future is not shared, "a build of its own"
    jobs.complete(1)  # the fresh compile settles first: the prefix walked on x after it must not replace its own
    jobs.complete(0)
    r.step()
    y = g._cache[t]
    assert shared.result()[0] is x and h.sched.reqs[2].compiled is y is not x and g._forced[t] == g._prefix(y)
    r.finish(jobs)
    assert (h.results[1].finish, h.results[2].finish) == (STOP, STOP) and g.compiles == 2
    assert g.building == 0 and not getattr(g, "_walks", ()) and not getattr(g, "_detached", ())
    r.check({0})


def test_a_build_of_the_prefix_settled_before_the_eviction_leaves_nothing_behind() -> None:
    """The same, but the build of the prefix settles while the compile is healthy: the prefix is cached, the eviction
    then drops it with the compile, and a request after it builds both afresh."""
    t = spec(25, 2, 40, lead=2, fail=F)
    r = Run(forced_prefix=True, max_num_seqs=2)
    jobs, g, h = manual(r.g), r.g, r.h
    r.add(Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=t, stop_strings=True))  # no prefix wanted
    jobs.complete()
    r.step()
    x = h.sched.reqs[0].compiled
    r.add(Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=t, eos_after=6))  # a build of x's prefix
    jobs.complete()
    r.step()
    assert g._forced[t] == g._prefix(x) and g.building == 0
    r.until(0)
    assert t not in g._cache and t not in g._forced
    r.add(Spec(rid=2, prompt_len=12, max_tokens=30, seed=3, grammar=t, eos_after=5))
    r.finish(jobs)
    assert (h.results[1].finish, h.results[2].finish) == (STOP, STOP) and g.compiles == 2
    assert g.building == 0 and not getattr(g, "_walks", ()) and not getattr(g, "_detached", ())
    r.check({0})


def test_an_old_request_failing_after_a_fresh_compile_leaves_it_cached() -> None:
    """Two requests on one compile fail in different steps, and the text's fresh compile settles between the two
    failures: the second evicts nothing (by identity), so a request after it takes the fresh compile without a build."""
    r = Run(max_num_seqs=1)
    jobs, g, h = manual(r.g), r.g, r.h
    r.add(Spec(rid=0, prompt_len=10, max_tokens=30, seed=1, grammar=T))
    jobs.complete()
    r.add(Spec(rid=1, prompt_len=11, max_tokens=30, seed=2, grammar=T))  # waits, holding the compile
    r.until(0)
    r.add(Spec(rid=2, prompt_len=12, max_tokens=30, seed=3, grammar=T, eos_after=4))  # its build waits
    r.step()  # request 1's admission, on the failed compile: no other is cached
    assert h.sched.reqs[1].compiled is not None and T not in g._cache
    jobs.complete()
    r.until(1)
    y = g._cache[T]
    assert h.sched.reqs[2].compiled is y
    r.add(Spec(rid=3, prompt_len=13, max_tokens=30, seed=4, grammar=T, eos_after=5))
    assert h.sched.reqs[3].compiled is y and len(jobs) == 0
    r.finish()
    assert (h.results[2].finish, h.results[3].finish) == (STOP, STOP) and g.compiles == 2
    r.check({0, 1})


# -- llguidance --------------------------------------------------------------------------------------------------------

GEMMA = MODELS_DIR / "gemma-4-31b-it"
# An integer whose multipleOf has a large range: at the server's limits (`grammar.spec.MASK_FUEL`) the mask after its
# first digit 1 runs out of the lexer's fuel; the only multiple in range that starts with 1 is 129600. The server
# refuses this step (`grammar.steps`), so `Rig` builds the grammar's text without its checks
SCHEMA = {"type": "object", "required": ["s"], "additionalProperties": False,
          "properties": {"s": {"type": "integer", "multipleOf": 129600, "minimum": 0, "maximum": 1000000}}}
FUEL = "lexer error: too many expressions constructed"


@pytest.fixture(scope="module")
def gemma() -> Grammars:
    if not (GEMMA / "tokenizer.json").exists():
        pytest.skip("tests/.fixtures/models/gemma-4-31b-it is absent: uv run tests/scripts/fetch_fixtures.py")
    from llm_mini_infer.grammar.engine import LLGuidance

    return Grammars(LLGuidance(GEMMA / "tokenizer.json", 262144, "<eos>"))


class Rig:
    """A scheduler whose slots hold hand-set requests on one grammar (the schema's, or `text`), driven as a step drives
    them (as `test_masks_after_drafts.Plan`): `fill_masks` over a plan of rows, then `_advance_grammars` over the
    tokens each delivered, with the finish `process` set (a sampled EOS: STOP)."""

    def __init__(self, g: Grammars, k: int = 0, schema: dict | None = None, text: str = ""):
        self.g, self.k = g, k
        self.text = text or _guidance_text(json.dumps(schema or SCHEMA), True)
        g._cache.pop(self.text, None)  # a compile of its own: another test's may have failed
        self.eos = min(g.eos)
        self.vocab = g.backend.vocab_size
        self.words = words(self.vocab)
        self.sched = Scheduler(max_num_seqs=4, max_num_batched_tokens=1024, max_model_len=1024, page_size=16,
                               num_pages=64, num_state_slots=5, eos_token_ids=tuple(sorted(g.eos)), mtp_k=k,
                               grammars=g)

    def ids(self, s: str) -> list[int]:
        return self.g.backend.tokenizer.tokenize_bytes(s.encode())

    def admit(self, slot: int) -> Req:
        """A request on the text's cached compile (a fresh one when none is cached) in `slot`."""
        msg = AddRequest(rid=slot, prompt=np.zeros(4, np.int32), max_tokens=64, temperature=0.0, top_p=1.0, top_k=0,
                         min_p=0.0, seed=slot, stop_token_ids=[], ignore_eos=False, grammar=self.text)
        req = Req(msg, slot, slot, 1024)
        req.compiled = self.g.compile(self.text)
        req.matcher = self.g.matcher(req.compiled)
        self.sched.slot_req[slot], self.sched.aid[slot] = req, 1000 + slot
        return req

    def fill(self, slot: int, drafts: list[int] | None = None) -> np.ndarray:
        """One row's masks: one at its state, or one more after each of `drafts` (k)."""
        return self.fill_rows({slot: drafts})[slot]

    def fill_rows(self, rows: dict[int, list[int] | None], stale: dict[int, np.ndarray] | None = None
                  ) -> dict[int, np.ndarray]:
        """One plan's masks, each slot's row in order (`rows`: its drafts, or None for one mask). The buffer starts as
        rows no mask is, or as `stale` gives a slot's rows (what an earlier step left there), so a row the fill leaves
        as it was shows."""
        slots, k = list(rows), self.k
        device = [d is not None for d in rows.values()]
        for s, d in rows.items():
            if d is not None:
                assert len(d) == k
                self.sched.drafts[s, :k] = d
        n = len(slots)
        inf = Inflight(step_id=1, slots=np.asarray(slots), aids=1000 + np.asarray(slots), sample=np.ones(n, bool),
                       device=np.asarray(device), n_tokens=0, masked=np.arange(n), v=k)
        off = np.cumsum([0, *(1 + k if dv else 1 for dv in device)])
        buf = np.full((int(off[-1]), self.words), 0x55555555, np.int32)
        for i, s in enumerate(slots):
            if stale is not None and s in stale:
                buf[off[i]:off[i + 1]] = stale[s]
        assert self.sched.fill_masks(inf, buf) == len(buf)
        return {s: buf[off[i]:off[i + 1]] for i, s in enumerate(slots)}

    def deliver(self, slot: int, toks: list[int], finish: int = 0) -> int:
        """A row's tokens through `_advance_grammars`, finished STOP when they end with an EOS (`process`, `_cut`) or
        as given; returns the finish it leaves."""
        return self.deliver_rows({slot: toks}, finish)[slot]

    def deliver_rows(self, toks: dict[int, list[int]], finish: int = 0) -> dict[int, int]:
        """A step's tokens, each slot's (`deliver`), in one call."""
        slots = list(toks)
        f = np.asarray([STOP if t[-1] in self.g.eos else finish for t in toks.values()], np.uint8)
        self.sched._advance_grammars(np.asarray(slots), np.arange(len(slots)),
                                     np.asarray([x for t in toks.values() for x in t], np.int32),
                                     np.asarray([len(t) for t in toks.values()]) if self.k else None, f)
        return {s: int(f[i]) for i, s in enumerate(slots)}

    def walk(self, slot: int, s: str) -> None:
        """The row's tokens of `s` one a step, each under its mask."""
        for t in self.ids(s):
            assert self.allowed(self.fill(slot)[0]).count(t)
            assert self.deliver(slot, [t]) == 0

    def allowed(self, row: np.ndarray) -> list[int]:
        return np.flatnonzero(unpack_mask(row, self.vocab)).tolist()


@pytest.mark.parametrize("step", [3_600, 7_200, 10_000, 12_000])
def test_llguidance_fills_every_mask_of_a_round_step(gemma: Grammars, step: int) -> None:
    """A round `multipleOf` up to the server's cap (`grammar.steps.MAX_VALUE_STEPS`) beside the bounds a schema gives
    it: the server's fuel fills each mask on the way through its numbers."""
    r = random.Random(step)
    for top in (step * 7, step * 100, 10 ** 9):
        for lo in ({"minimum": 0}, {"minimum": step}, {}, {"minimum": -top}):
            v = {"type": "number", "multipleOf": step, "maximum": top, **lo}
            c = gemma.backend.compile(json_schema_grammar({"type": "array", "items": v}, "guidance", True))
            m, one = c.deep_copy(), np.zeros((1, words(gemma.backend.vocab_size)), np.int32)
            sign = [1, -1] if lo == {"minimum": -top} else [1]
            n = [step * r.choice(sign) * r.randint(1, top // step) for _ in range(4)]
            for t in gemma.backend.tokenizer.tokenize_bytes(json.dumps(n, separators=(",", ":")).encode()):
                gemma.backend.fill([(m, 0)], [], one)
                assert not m.is_error(), (v, n, m.get_error())
                assert m.consume_tokens([t]), (v, n)


def test_llguidance_shares_a_lexer_and_keeps_its_error(gemma: Grammars) -> None:
    """llguidance 1.11.0's behaviour the eviction answers (`Grammars.drop`): copies of a compiled grammar share its
    lexer; its fuel error is sticky, and a copy made before or after it reads it at its own next mask or token, the
    flag rising only then (a refused forced prefix leaves it down); the compile reads no error; a fresh compile of the
    text lexes. When a release gives each copy a lexer of its own, the eviction can go."""
    rig = Rig(gemma)
    c = gemma.backend.compile(rig.text)
    before, m = c.deep_copy(), c.deep_copy()
    one = np.zeros((1, rig.words), np.int32)
    for t in rig.ids('{"s":1'):
        gemma.backend.fill([(m, 0)], [], one)
        assert m.consume_tokens([t]) and not m.is_error()
    gemma.backend.fill([(m, 0)], [], one)
    assert m.is_error() and m.get_error().split("\n")[0] == FUEL and m.is_stopped() and rig.allowed(one[0]) == [rig.eos]
    after = c.deep_copy()
    assert not c.is_error() and not before.is_error() and not after.is_error() and not after.is_stopped()
    assert after.try_consume_tokens(rig.ids('{"s":')) == 0 and not after.is_error()
    gemma.backend.fill([(after, 0)], [], one)
    assert after.is_error() and rig.allowed(one[0]) == [rig.eos]
    assert not before.consume_tokens(rig.ids('{"')) and before.is_error()
    fresh = gemma.backend.compile(rig.text).deep_copy()
    assert fresh.consume_tokens(rig.ids('{"s":0}')) and fresh.is_stopped() and not fresh.is_error()


def test_llguidance_a_request_failing_at_a_mask_fails_and_the_next_compiles_afresh(gemma: Grammars, caplog) -> None:
    """The request whose mask fails the lexer, and one on the same compile at its first mask, fail with the error, the
    log line giving the library's reason and none of the document; the compile leaves the cache; a request after them
    compiles afresh and completes."""
    rig = Rig(gemma)
    errors = gemma.errors
    a, b = rig.admit(0), rig.admit(1)
    x = a.compiled
    rig.walk(0, '{"s":1')
    assert rig.allowed(rig.fill(0)[0]) == [rig.eos]
    with caplog.at_level(logging.ERROR, logger="llm_mini_infer.sched.scheduler"):
        assert rig.deliver(0, [rig.eos]) == ERROR
    assert rig.text not in gemma._cache and gemma.errors == errors + 1
    assert FUEL in caplog.text and "Tokens" not in caplog.text and '"s"' not in caplog.text
    c = rig.admit(2)
    assert c.compiled is not x and gemma._cache[rig.text] is c.compiled
    assert rig.allowed(rig.fill(1)[0]) == [rig.eos] and rig.deliver(1, [rig.eos]) == ERROR  # its first mask
    assert gemma._cache[rig.text] is c.compiled and gemma.errors == errors + 2, "the fresh compile stays"
    rig.walk(2, '{"s":0}')
    assert c.matcher.is_stopped() and not c.matcher.is_error() and b.compiled is x and rig.sched.num_failed == 2


def test_llguidance_a_lexer_failing_inside_a_walk_fails_the_request_that_samples_there(gemma: Grammars) -> None:
    """A verify row walking the drafts 1 2 9 (129600): the mask after the first fails the walker's lexer, while the copy
    standing in for it reads no error, and the rows the library left after the failed one allow the EOS alone. The
    target takes the first draft and samples the EOS, rejecting the second: the request fails. One whose row ends at
    the first draft (max_tokens) never sampled there: it ends LENGTH, and the compile goes all the same."""
    for took in ("eos", "length"):
        rig = Rig(gemma, k=3)
        d = rig.admit(0)
        x = d.compiled
        rig.walk(0, '{"s":')
        drafts = rig.ids("1") + rig.ids("2") + rig.ids("9")
        assert len(drafts) == 3
        buf = rig.fill(0, drafts)
        assert d.aside[1].is_error() and not d.matcher.is_error()
        assert [rig.allowed(r) == [rig.eos] for r in buf] == [False, True, True, True]
        if took == "eos":
            assert rig.deliver(0, [drafts[0], rig.eos]) == ERROR
        else:
            assert rig.deliver(0, [drafts[0]], LENGTH) == LENGTH and rig.sched.num_failed == 0
        assert rig.text not in gemma._cache and d.aside is None
        e = rig.admit(1)
        assert e.compiled is not x
        rig.walk(1, '{"s":0}')
        assert e.matcher.is_stopped() and not e.matcher.is_error()


# A schema with keys before the one whose value fails: a request at a key's start sits at a forced position
KEYS = {"type": "object", "required": ["a", "b", "c", "t", "s"], "additionalProperties": False, "properties": {
    "a": {"type": "integer"}, "b": {"type": "boolean"}, "c": {"enum": ["red", "green", "blue"]},
    "t": {"type": "string", "maxLength": 6}, "s": SCHEMA["properties"]["s"]}}


def test_llguidance_a_walk_failing_in_a_consume_fails_its_request(gemma: Grammars) -> None:
    """Two requests on one compile in one fill. A's single mask fails the lexer (singles fill first). B, at a key's
    start (`{"a":5,"b":false,"`), gets the key's forced token as its row-0 mask, unflagged, and its walk fails in the
    consume of that draft, leaving its other rows as the buffer held them two steps before: here a row that allows the
    EOS among others (all ones, or no mask at all) or the EOS alone, then the EOS alone. The target takes the draft and
    samples the EOS at row 1: B fails, for every layout, and each failure is counted once."""
    for stale in ("ones", "sentinel", "eosonly"):
        rig = Rig(gemma, k=3, schema=KEYS)
        errors = gemma.errors
        a, b = rig.admit(0), rig.admit(1)
        rig.walk(0, '{"a":1,"b":true,"c":"red","t":"x","s":1')
        rig.walk(1, '{"a":5,"b":false,"')
        d = rig.ids('c":"blue')[:3]
        row1 = {"ones": np.full(rig.words, -1, np.int32), "sentinel": np.full(rig.words, 0x55555555, np.int32),
                "eosonly": eos_only(rig.words, rig.eos)}[stale]
        layout = np.stack([np.full(rig.words, 0x55555555, np.int32), row1, eos_only(rig.words, rig.eos),
                           np.full(rig.words, 0x55555555, np.int32)])
        masks = rig.fill_rows({0: None, 1: d}, {1: layout})
        assert a.matcher.is_error() and b.aside[1].is_error() and not b.matcher.is_error()
        assert rig.allowed(masks[1][0]) == [d[0]], "row 0: the key's token, from the failed lexer"
        assert all(rig.allowed(row) == [rig.eos] for row in masks[1][1:]), (stale, "a row the walk left")
        assert rig.deliver_rows({0: [rig.eos], 1: [d[0], rig.eos]}) == {0: ERROR, 1: ERROR}, stale
        assert gemma.errors == errors + 2 and rig.sched.num_failed == 2 and rig.text not in gemma._cache


def test_llguidance_a_rejected_token_leaves_no_output_in_the_log(gemma: Grammars, caplog) -> None:
    """llguidance's message for a token its grammar rejects quotes the token, and the tokens it parsed: the log line
    names the request and where, and keeps the message out (only a lexer error's reason is logged)."""
    rig = Rig(gemma, schema={"type": "object", "required": ["secret"], "additionalProperties": False,
                             "properties": {"secret": {"type": "integer"}}})
    rig.admit(0)
    rig.walk(0, '{"secret":')
    (bad,) = rig.ids("hunter")
    with caplog.at_level(logging.ERROR, logger="llm_mini_infer.sched.scheduler"):
        assert rig.deliver(0, [bad]) == ERROR
    assert "request 0: its grammar rejected a token at output" in caplog.text
    assert "hunter" not in caplog.text and "secret" not in caplog.text and "Parser" not in caplog.text

