"""A grammar the library cannot lex within its limits fails its requests visibly, and the next request with it compiles
it afresh.

llguidance's Python `deep_copy` is a shallow clone, so every request on one compiled grammar shares its lexer, and the
lexer's error at the library's limits (its states, or one mask's fuel) is sticky. A matcher's own error flag rises at
the call that fails the lexer, and on a failed one only at its own next mask or token that needs it; its mask then
allows the EOS alone and it reads as stopped. Before the fix, a request whose lexer failed ended as an ordinary stop
with a document its grammar never finished (or went on unconstrained under ignore_eos), and every later request on the
same text ended after one EOS, with no counter moved. Now the scheduler reads the flags of the matchers that computed a
step's masks (`grammar_fault`), and of a request's matcher after its lookahead walk (`end_drafts`): a request that
sampled where its grammar failed fails with the engine's error, counted once, and the failed compile leaves the caches
by identity (`Grammars.drop`), builds of its prefix in flight included.
- On the fake grammar (`fake_grammar.spec(..., fail=)`: a lexer shared by a compile's matchers that fails at a token
  count), through the engine loop: a failure mid-document; at a request's first mask; inside a verify row's walk, the
  target rejecting the walked draft; past the tokens a row could deliver; in the lookahead walk, before the EOS-free
  finish; under ignore_eos; around a preemption; with a build of the prefix in flight; and an old request failing after
  a fresh compile. Requests on other texts, and those whose document finished first, are untouched; a request after
  the failure compiles again and completes.
- On llguidance with Gemma 4's tokenizer: a schema whose integer `multipleOf` has a large range runs out of the lexer's
  fuel at the mask after its first digit 1 (`{"s":1`), at the default limits; the scheduler's own calls are driven as a
  step drives them (as in `test_masks_after_drafts.py`), with the failure at a row's first mask and inside a walk.
- The library's behaviour itself (`test_llguidance_shares_a_lexer_and_keeps_its_error`), so that the eviction is
  revisited when a release gives each copy a lexer of its own.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from llm_mini_infer.engine.messages import AddRequest, FinishReason
from llm_mini_infer.grammar.engine import Grammars, words
from llm_mini_infer.grammar.spec import json_schema_grammar
from llm_mini_infer.runner.fake import unpack_mask
from llm_mini_infer.sched import scheduler as sched_mod
from llm_mini_infer.sched.scheduler import Inflight, Req, Scheduler

from ..support.compile_jobs import manual
from ..support.fake_grammar import spec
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


@pytest.mark.parametrize("mtp_k", [0, 3])
def test_a_request_fails_exactly_when_it_samples_past_the_failure(mtp_k: int) -> None:
    """The lexer fails at the mask after F tokens. A request whose max_tokens stops it before that mask ends LENGTH
    with its document, though a verify row's walk went past the end and failed the lexer; one that samples there fails.
    """
    past = 0  # runs whose request ended LENGTH after a walk failed the lexer past its tokens
    for seed in range(1, 9):
        for max_tokens in range(F - 3, F + 3):
            r = Run([Spec(rid=0, prompt_len=10, max_tokens=max_tokens, seed=seed, grammar=T)], mtp_k=mtp_k,
                    accept_p=0.95)
            lexer = r.g.compile(T).lexer
            r.h.run()
            r.check({0} if max_tokens > F else set())
            failed = lexer.error != ""
            assert failed == (max_tokens > F) or mtp_k, max_tokens  # one mask a step never looks past its tokens
            past += failed and max_tokens <= F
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

        def watch(slot: int, s: Scheduler = s, preempt: Any = s._preempt) -> None:
            nonlocal held
            q = s.slot_req[slot]
            m, a = q.matcher, q.aside
            held += s.pending[slot] == 1 and m is not None and (m.is_error() or (a is not None and a[1].is_error()))
            preempt(slot)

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
# An integer whose multipleOf has a large range: at the default limits the mask after its first digit 1 runs out of
# the lexer's fuel; the only multiple in range that starts with 1 is 172800
SCHEMA = {"type": "object", "required": ["s"], "additionalProperties": False,
          "properties": {"s": {"type": "integer", "multipleOf": 86400, "minimum": 0, "maximum": 1000000}}}
FUEL = "lexer error: too many expressions constructed"


@pytest.fixture(scope="module")
def gemma() -> Grammars:
    if not (GEMMA / "tokenizer.json").exists():
        pytest.skip("tests/.fixtures/models/gemma-4-31b-it is absent: uv run tests/scripts/fetch_fixtures.py")
    from llm_mini_infer.grammar.engine import LLGuidance

    return Grammars(LLGuidance(GEMMA / "tokenizer.json", 262144, "<eos>"))


class Rig:
    """A scheduler whose slots hold hand-set requests on the schema's grammar, driven as a step drives them (as
    `test_masks_after_drafts.Plan`): `fill_masks` over one row, then `_advance_grammars` over the tokens it delivered,
    with the finish `process` set (a sampled EOS: STOP)."""

    def __init__(self, g: Grammars, k: int = 0):
        self.g, self.k = g, k
        self.text = json_schema_grammar(SCHEMA, "guidance", True)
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
        """One row's masks: one at its state, or one more after each of `drafts`. The buffer starts as rows no mask
        is, so a row the fill leaves as it was shows."""
        k = len(drafts) if drafts else 0
        if drafts:
            self.sched.drafts[slot, :k] = drafts
        inf = Inflight(step_id=1, slots=np.asarray([slot]), aids=np.asarray([1000 + slot]), sample=np.ones(1, bool),
                       device=np.asarray([bool(drafts)]), n_tokens=0, masked=np.arange(1), v=k)
        buf = np.full((1 + k, self.words), 0x55555555, np.int32)
        assert self.sched.fill_masks(inf, buf) == 1 + k
        return buf

    def deliver(self, slot: int, toks: list[int], finish: int = 0) -> int:
        """A row's tokens through `_advance_grammars`, finished STOP when they end with the EOS (`process`, `_cut`) or
        as given; returns the finish it leaves."""
        f = np.asarray([STOP if toks[-1] == self.eos else finish], np.uint8)
        self.sched._advance_grammars(np.asarray([slot]), np.arange(1), np.asarray(toks, np.int32),
                                     np.asarray([len(toks)]) if self.k else None, f)
        return int(f[0])

    def walk(self, slot: int, s: str) -> None:
        """The row's tokens of `s` one a step, each under its mask."""
        for t in self.ids(s):
            assert self.allowed(self.fill(slot)[0]).count(t)
            assert self.deliver(slot, [t]) == 0

    def allowed(self, row: np.ndarray) -> list[int]:
        return np.flatnonzero(unpack_mask(row, self.vocab)).tolist()


def test_llguidance_shares_a_lexer_and_keeps_its_error(gemma: Grammars) -> None:
    """llguidance 1.9.1's behaviour the eviction answers (`Grammars.drop`): copies of a compiled grammar share its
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
    """A verify row walking the drafts 1 7 2 (172800): the mask after the first fails the walker's lexer, while the copy
    standing in for it reads no error, and the rows the library left after the failed one allow the EOS alone. The
    target takes the first draft and samples the EOS, rejecting the second: the request fails. One whose row ends at
    the first draft (max_tokens) never sampled there: it ends LENGTH, and the compile goes all the same."""
    for took in ("eos", "length"):
        rig = Rig(gemma, k=3)
        d = rig.admit(0)
        x = d.compiled
        rig.walk(0, '{"s":')
        drafts = rig.ids("1") + rig.ids("7") + rig.ids("2")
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
