"""The scheduler's side of batch invariance (`Scheduler.batch_invariant`; architecture.md, "Batch invariance"): on a
GDN model every prefill chunk is a whole number of grids from where its prompt's computation started (its hit, or the
last exact cut: a refine's end, an image the step cannot have; a hint cuts nothing), which the strict fake checks on
every plan, with every resume off the absolute grid; on
every model a final chunk takes its forced prefix whole, as many tokens as the request alone decides. Outputs are the
sampled path's either way (the harness predicts them)."""

from __future__ import annotations

import pytest

from llm_mini_infer.engine.messages import CHECKPOINT_SOURCES, FinishReason
from llm_mini_infer.sched.plan import reserve_positions
from llm_mini_infer.sched.scheduler import Scheduler

from ..support.fake_grammar import spec
from ..support.forced_cases import MODES, Probe, forced_of, make, row_at, run
from ..support.harness import Harness, Spec
from ..support.sched_cases import VOCAB, output_of, stem
from ..support.window_workloads import harness as window_harness


def cuts(h: Harness) -> dict[int, list[tuple[int, int]]]:
    """Each request's explicit rows that do not sample, (first position, end), by its slot's admissions in order."""
    out: dict[int, list[tuple[int, int]]] = {}
    for p in h.plans:
        for slot, p0, nq, dev, sm in zip(p["slots"], p["pos0"], p["n_query"], p["device"], p["sample"]):
            if not dev and not sm:
                out.setdefault(slot, []).append((p0, p0 + nq))
    return out


def anchored(h: Harness, grid: int, exact: set[int]) -> bool:
    """Whether every explicit row that does not sample ends a whole number of grids past where its prompt's computation
    started: its hit (the row's first position after an ADMIT), or an exact cut before it."""
    anchor: dict[int, int] = {}
    for p in h.plans:
        for slot, h0 in zip(p["admit"], p["seq_len"]):
            anchor[slot] = h0
        for slot, p0, nq, dev, sm in zip(p["slots"], p["pos0"], p["n_query"], p["device"], p["sample"]):
            if dev or sm:
                continue
            end = p0 + nq
            if (end - anchor[slot]) % grid:
                if end not in exact:
                    return False
                anchor[slot] = end
    return True


@pytest.mark.parametrize("caching", [True, False])
def test_every_cut_lies_on_the_grid_from_where_the_prompt_started(caching) -> None:
    """A long prompt prefilled under a small budget beside requests that decode (they take its budget each step), with
    a hint at 37: off, its budget cuts fall wherever the step's budget ends (or on the absolute grid while checkpoints
    lie ahead), and the hint is an exact cut; on, every cut is a whole number of grids from position 0, the hint's
    checkpoint lies on the grid below it (32) and cuts nothing, and a later request resumes there. The strict fake
    checks every plan; outputs are the sampled path's."""
    p = stem(6, 150)

    def specs() -> list[Spec]:
        return [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=4, seed=91, hints=[37], arrive=3),
                Spec(rid=1, prompt_len=0, prompt=stem(7, 9), max_tokens=60, seed=92),
                Spec(rid=2, prompt_len=0, prompt=stem(8, 11), max_tokens=60, seed=93),
                Spec(rid=3, prompt_len=0, prompt=[*p[:120], 1, 2, 3], max_tokens=2, seed=94, arrive=40)]

    def harness(on: bool) -> Harness:
        h = Harness(specs=specs(), vocab=VOCAB, max_tokens=50, page_size=4, num_pages=300, checkpoint_slots=6,
                    grid=16, max_model_len=256, prefix_caching=caching, row_tokens=60, batch_invariant=on)
        h.run(check_every_turn=True)
        h.check()
        return h

    off, on = harness(False), harness(True)
    assert on.runner.aligned and on.sched.aligned and not off.sched.aligned
    assert not anchored(off, 16, {37}) and anchored(on, 16, set())
    if caching:
        assert on.results[3].cached == 32 and off.results[3].cached in (37, 117)  # the hint's checkpoint, or past it
    assert {r: x.tokens for r, x in on.results.items()} == {r: x.tokens for r, x in off.results.items()}


def test_a_chunk_short_of_a_grid_waits() -> None:
    """A step that leaves a prefill less than a grid gives it nothing: its next chunk comes with the next step whose
    budget holds a grid, not a few tokens now (which would move its cuts with the rows beside it). Two 90-token prompts
    arrive together beside a decode row under a budget of 20, without the prefix cache (no checkpoint target rounds a
    cut): off, chunks take what the step leaves (19), and the second prompt starts on the 5 tokens the first's final
    chunk leaves; on, chunks of 16, and the second prompt waits for the step after that final chunk."""
    def specs() -> list[Spec]:
        return [Spec(rid=0, prompt_len=0, prompt=stem(1, 5), max_tokens=40, seed=1),
                Spec(rid=1, prompt_len=0, prompt=stem(2, 90), max_tokens=2, seed=2, arrive=2),
                Spec(rid=2, prompt_len=0, prompt=stem(3, 90), max_tokens=2, seed=3, arrive=2)]

    def explicit(on: bool) -> list[list[tuple[int, bool]]]:
        """Each plan's explicit rows: (n_query, samples)."""
        h = Harness(specs=specs(), vocab=VOCAB, max_tokens=20, page_size=4, num_pages=200, checkpoint_slots=4, grid=16,
                    max_model_len=256, prefix_caching=False, batch_invariant=on)
        h.run(check_every_turn=True)
        h.check()
        assert anchored(h, 16, set()) == on
        return [[(nq, bool(sm)) for nq, dev, sm in zip(p["n_query"], p["device"], p["sample"]) if not dev]
                for p in h.plans]

    off, on = explicit(False), explicit(True)
    assert [(19, False)] in off and [(14, True), (5, False)] in off
    assert all(nq == 16 for rows in on for nq, sm in rows if not sm)
    i = on.index([(10, True)])  # the first prompt's final chunk leaves 9 tokens: the second prompt waits
    assert on[i + 1] == [(16, False)]


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("mode", MODES)
def test_a_final_chunk_takes_its_forced_prefix_whole(mode, k) -> None:
    """Under a chunk cap of 24, prompts of 48, 47 and 46 end on chunks of 24, 23 and 22: off, a final chunk takes the
    forced tokens its cap leaves room for (0, 1 and 2); on, each takes them whole (the request decides how many: its
    forced run, within max_tokens and the positions it reserved less its drafter's chain), and a final chunk without
    room for them is cut short of the prompt's end and takes them in a later step. Outputs are the sampled path's."""
    def specs() -> list[Spec]:
        return [Spec(rid=i, prompt_len=0, prompt=stem(20 + i, n), max_tokens=20, seed=0xB0D + i, arrive=6 * i,
                     grammar=spec(30 + i, 6, 6, lead=3, tail=1)) for i, n in enumerate((48, 47, 46))]

    got = {}
    for on in (False, True):
        h = make(mode, specs(), k, max_num_seqs=1, chunk_cap=24, forced_prefix=True, batch_invariant=on)
        h.probe = Probe(h)
        run(h)
        assert h.sched.forced_whole == on and not h.sched.forced_declined
        got[on] = ([h.probe.forced.get(i, (0,))[0] for i in range(3)], {r: x.tokens for r, x in h.results.items()})
    whole = min(len(forced_of(spec(30, 6, 6, lead=3, tail=1))), reserve_positions(2, k) - (
        k - 1 if k and mode in ("gdn", "attention") else 0))
    assert got[False][0] == [0, 1, 2] and got[True][0] == [whole] * 3 and got[True][1] == got[False][1]


@pytest.mark.parametrize("k", [0, 3])
def test_a_branch_point_at_a_forcing_rows_off_grid_end(k) -> None:
    """Qwen's shape (grid 8): a constrained request resumes at 24 and its final chunk is the rest of its prompt, 30; a
    request extending that prompt, admitted after it in the same plan, waits for a branch checkpoint off.
    Off, the writer's row takes it at its prompt's end, 6 into the row and off its grid, and so samples its forced
    tokens (`forced_declined`); on, a branch point there would not replay a computation from the grid, so no
    checkpoint goes there: the writer takes its forced tokens, and the waiter resumes at 24 and computes the rest."""
    def specs() -> list[Spec]:
        a = Spec(rid=0, prompt_len=0, prompt=stem(33, 30), max_tokens=20, seed=0x4B0, arrive=20,
                 grammar=spec(33, 8, 8, lead=2, tail=1))
        return [Spec(rid=2, prompt_len=0, prompt=[*a.prompt[:24], 1, 2, 3], max_tokens=4, seed=0x4B2), a,
                Spec(rid=1, prompt_len=0, prompt=[*a.prompt, 5, 6, 7], max_tokens=8, seed=0x4B1, arrive=20)]

    for on in (False, True):
        h = make("gdn", specs(), k, forced_prefix=True, batch_invariant=on)
        h.probe = Probe(h)
        run(h)
        assert h.sched.forced_declined == (not on)
        assert h.results[0].cached == 24 and h.results[1].cached == (24 if on else 30)
        if on:
            assert row_at(h, 24) == (6 + 2, []) and h.probe.forced == {0: (2, "_admit_one")}


def test_the_switch_needs_a_budget_a_prefill_progresses_in() -> None:
    """Refused at construction: a budget whose decode rows (max_num_seqs − 1 of 1 + k tokens) leave a prefill less than
    a grid and a final chunk's forced prefix, and a chunk cap below the grid; a sliding-window model (not aligned) needs
    only one token and the forced prefix."""
    from llm_mini_infer.grammar.engine import Grammars

    from ..support.fake_grammar import FakeGrammar

    base = dict(max_model_len=256, page_size=4, num_pages=100, num_state_slots=10, eos_token_ids=(511,),
                checkpoint_grid=16, forced_prefix=True, grammars=Grammars(FakeGrammar(512, (511,))))
    Scheduler(max_num_seqs=8, max_num_batched_tokens=16 + 8 + 7 * 4, mtp_k=3, batch_invariant=True, **base)
    with pytest.raises(ValueError, match="leaves 23 tokens next to 7 decode rows of 4, under the 24"):
        Scheduler(max_num_seqs=8, max_num_batched_tokens=16 + 8 + 7 * 4 - 1, mtp_k=3, batch_invariant=True, **base)
    with pytest.raises(ValueError, match="long_prefill_token_threshold 15 is below the 16-token grid"):
        Scheduler(max_num_seqs=8, max_num_batched_tokens=256, mtp_k=3, batch_invariant=True,
                  long_prefill_token_threshold=15, **base)
    Scheduler(max_num_seqs=8, max_num_batched_tokens=256, mtp_k=3, batch_invariant=False,
              long_prefill_token_threshold=15, **base)


def test_the_strict_fake_refuses_a_cut_off_the_grid() -> None:
    """The fake's check itself: the scheduler's aligned cuts made plain (`aligned` off in the scheduler, on in the
    fake), a budget cut off the grid fails the plan."""
    from llm_mini_infer.runner.base import PlanError

    specs = [Spec(rid=0, prompt_len=0, prompt=stem(1, 60), max_tokens=2, seed=1)]
    h = Harness(specs=specs, vocab=VOCAB, max_tokens=20, page_size=4, num_pages=100, checkpoint_slots=4, grid=16,
                max_model_len=128, prefix_caching=False, batch_invariant=False)
    h.runner.aligned = True  # the fake checks; the scheduler cuts at 20 tokens a step
    with pytest.raises(PlanError, match="a prefill cut at 20, off the 16-token grid from 0"):
        h.run()


@pytest.mark.parametrize("k", [0, 3])
def test_the_strict_fake_refuses_an_off_grid_resume_from_prefill_rows(k) -> None:
    """The fake's other check: a resume off the absolute grid must continue a state that is off it already (a decode
    or verify row, a PRECISE row or an exact cut reached it). R0's 20-token prompt ends its request at its first token,
    and the scheduler made plain (`aligned` off; on in the fake) leaves a finish checkpoint at 20, off the 8-token
    grid, from which R1, its prompt and 12 more tokens, resumes: the plan fails. Two resumes off the grid pass with
    batch invariance on: a conversation's next turn (R2 decodes 6 tokens, and R3, its prompt, that answer and more,
    resumes at 25, the end of what R2 computed in decode or verify rows), and one from PRECISE rows (bf16's cold
    prompt in chunks of 19: R5 resumes at the precise checkpoint R4's first chunk ends at)."""
    from llm_mini_infer.runner.base import PlanError

    p = stem(5, 20)
    two = [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=1, seed=1),
           Spec(rid=1, prompt_len=0, prompt=[*p, *stem(9, 12)], max_tokens=2, seed=2, arrive=10)]
    kw = dict(vocab=VOCAB, max_tokens=64, page_size=4, num_pages=100, checkpoint_slots=4, grid=8, max_model_len=128,
              mtp_k=k)
    h = Harness(specs=two, batch_invariant=False, **kw)
    h.runner.aligned = True
    with pytest.raises(PlanError, match="a resume at 20, off the 8-token grid, from a state that prefill rows on the"):
        h.run()
    r2 = Spec(rid=2, prompt_len=0, prompt=p, max_tokens=6, seed=3)
    turn = [r2, Spec(rid=3, prompt_len=0, prompt=[*p, *output_of(r2), *stem(9, 12)], max_tokens=2, seed=4, arrive=20)]
    h = Harness(specs=turn, batch_invariant=True, **kw)
    h.run(check_every_turn=True)
    h.check()
    assert h.runner.aligned and h.results[3].cached == 25  # 20 + 6 answer tokens, less the last one sampled
    q = stem(6, 20)
    precise = [Spec(rid=4, prompt_len=0, prompt=q, max_tokens=3, seed=5),
               Spec(rid=5, prompt_len=0, prompt=[*q[:19], *stem(7, 12)], max_tokens=2, seed=6, arrive=20)]
    h = Harness(specs=precise, batch_invariant=True, precise="bf16", max_num_seqs=2, **{**kw, "max_tokens": 19})
    h.run(check_every_turn=True)
    h.check()
    assert h.runner.aligned and h.results[5].cached == 19


def ckpts(h: Harness) -> list[tuple[str, int]]:
    """The checkpoints the cache held at the end (`qwen`), or holds: (source, position), by position."""
    if hasattr(h, "ckpts"):
        return h.ckpts
    out, stack = [], list(h.sched.cache.roots.values())
    while stack:
        n = stack.pop()
        if n.parent is not None and n.ckpt:
            out.append((CHECKPOINT_SOURCES[n.ckpt_src], n.end))
        stack.extend(n.children.values())
    return sorted(out, key=lambda c: c[1])


def qwen(specs: list[Spec], on: bool, window: bool = False) -> Harness:
    """Qwen3.8's geometry (a 64-token grid, a budget of 256, pages of 16), or Gemma 4's window mode, run and checked;
    `ckpts` the checkpoints its cache held at the end."""
    if window:
        h = window_harness(specs, window=16, page_size=16, max_tokens=256, batch_invariant=on)
    else:
        h = Harness(specs=specs, vocab=VOCAB, max_tokens=256, page_size=16, num_pages=200, checkpoint_slots=8,
                    grid=64, max_model_len=512, max_num_seqs=8, batch_invariant=on)
    h.run(check_every_turn=True)
    h.ckpts = ckpts(h)
    h.check()
    return h


HINTED = stem(11, 200)


@pytest.mark.parametrize("on", [True, False], ids=["invariant", "plain"])
def test_a_hint_off_the_grid_checkpoints_on_the_grid_below_it(on: bool) -> None:
    """The GPU pinning test's case (tests/runner/test_qwen_batch_invariance_gpu.py): request 0 marks 100 with a cache
    hint in the 120 tokens it shares with request 3, which has none; 0's end-of-prefill checkpoint (128) lies past
    the shared part. With batch invariance the hint cuts nothing and checkpoints at 64, the grid point below it, so 3
    resumes there and counts its chunks from the grid; without it the hint is exact (a cut and a checkpoint at 100),
    and so it is on Gemma 4's window mode, which no cut changes."""
    specs = [Spec(rid=0, prompt_len=0, prompt=[*HINTED[:120], *stem(12, 30)], max_tokens=4, seed=1, hints=[100]),
             Spec(rid=3, prompt_len=0, prompt=[*HINTED[:120], *stem(13, 25)], max_tokens=4, seed=2, arrive=20)]
    h = qwen(specs, on)
    assert h.results[3].cached == (64 if on else 100)
    assert [c for c in ckpts(h) if c[0] in ("hint", "prefill")] == (  # 0's and 3's ends of prefill at 128 (0's 149
        [("hint", 64), ("prefill", 128), ("prefill", 128)] if on else [("hint", 100)])  # lies within G of 100 plain)
    assert cuts(h).get(1, []) == ([] if on else [(0, 100)])  # request 0's slot: its one cut
    if on:
        w = qwen(specs, on, window=True)
        assert w.results[3].cached == 100 and ("hint", 100) in ckpts(w)


@pytest.mark.parametrize("on", [True, False], ids=["invariant", "plain"])
def test_a_hinted_request_resumes_on_the_grid_past_its_hint(on: bool) -> None:
    """The reverse: request 0, without a hint, leaves its end-of-prefill checkpoint at 192 in the 200 tokens it shares
    with request 3, which marks 100. 3 resumes at 192 and its chunks stay on the grid; alone, it would have cut
    nowhere either under batch invariance (its hint's checkpoint at 64), so both runs compute the same chunks. Without
    batch invariance it cuts at 100 alone."""
    specs = [Spec(rid=0, prompt_len=0, prompt=[*HINTED, *stem(14, 30)], max_tokens=4, seed=1),
             Spec(rid=3, prompt_len=0, prompt=[*HINTED, *stem(15, 25)], max_tokens=4, seed=2, hints=[100], arrive=20)]
    h = qwen(specs, on)
    assert h.results[3].cached == 192  # one chunk from 192: on the grid (the strict fake checks every cut and resume)
    alone = qwen(specs[1:], on)
    assert cuts(alone).get(1, []) == ([] if on else [(0, 100)])
    assert ("hint", 64 if on else 100) in ckpts(alone)


def test_two_off_grid_hints_on_one_prefix_share_their_grid_checkpoint() -> None:
    """Two requests share 125 tokens and mark 100 and 120 in them: both hints snap to 64, the second request resumes
    from the first one's hint checkpoint there, and its own adds nothing (it lies at its hit)."""
    specs = [Spec(rid=0, prompt_len=0, prompt=[*HINTED[:125], *stem(16, 5)], max_tokens=4, seed=1, hints=[100]),
             Spec(rid=1, prompt_len=0, prompt=[*HINTED[:125], *stem(17, 20)], max_tokens=4, seed=2, hints=[120],
                  arrive=20)]
    h = qwen(specs, True)
    assert h.results[1].cached == 64 and h.sched.ckpts_taken["hint"] == 1
    assert [c for c in ckpts(h) if c[0] in ("hint", "prefill")] == [("hint", 64), ("prefill", 128), ("prefill", 128)]


@pytest.mark.parametrize("on", [True, False], ids=["invariant", "plain"])
def test_where_a_hint_lands(on: bool) -> None:
    """An on-grid hint (128) is taken where it is either way, mid-chunk, with no cut. A hint whose grid point lies at
    the request's hit (195, the hit 192) adds nothing. A hint that snaps where the request's branch point and its
    prompt's end land too (140, beside 150 and 189: all at 128) takes that one checkpoint, labelled "hint"; without
    batch invariance it is exact, and it cuts there."""
    grid = Spec(rid=0, prompt_len=0, prompt=[*HINTED, *stem(18, 30)], max_tokens=2, seed=1, hints=[128])
    h = qwen([grid], on)
    assert ("hint", 128) in ckpts(h) and cuts(h).get(1, []) == []
    hit = [Spec(rid=0, prompt_len=0, prompt=[*HINTED, *stem(19, 30)], max_tokens=2, seed=1),
           Spec(rid=1, prompt_len=0, prompt=[*HINTED, *stem(20, 25)], max_tokens=2, seed=2, hints=[195], arrive=20)]
    h = qwen(hit, on)
    assert h.results[1].cached == 192 and h.sched.ckpts_taken["hint"] == (0 if on else 1)
    same = [Spec(rid=0, prompt_len=0, prompt=[*HINTED[:150], *stem(21, 50)], max_tokens=2, seed=1),
            Spec(rid=1, prompt_len=0, prompt=[*HINTED[:150], *stem(22, 40)], max_tokens=2, seed=2, hints=[140],
                 arrive=20)]
    h = qwen(same, on)
    assert h.results[1].cached == 0
    taken = {k: v for k, v in h.sched.ckpts_taken.items() if v and k in ("hint", "branch", "prefill")}
    assert taken == {"hint": 1, "prefill": 1}  # request 0's end of prefill (192), request 1's one at 128 (or 140)
    assert ("hint", 128 if on else 140) in ckpts(h)


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("how", ["finish", "preempt", "abort"])
def test_no_checkpoint_off_the_grid_where_a_prefill_ends(how: str, k: int) -> None:
    """R0's 20-token prompt (an 8-token grid) leaves no checkpoint at 20 with batch invariance when it leaves before
    any decode row: its first token ends it (max_tokens 1), it is preempted with its final chunk's sample in flight
    (and readmitted), or aborted after its one-chunk prompt. R1, R0's prompt and 12 more tokens, then resumes at the
    prefill's grid checkpoint below it (16), not at 20, where it would count its chunks from another start than alone.
    Without batch invariance the checkpoint at 20 is kept. MTP or not."""
    p = stem(5, 20)
    kw = {"finish": dict(max_tokens=1), "preempt": dict(max_tokens=3, preempt_at=1),
          "abort": dict(max_tokens=30, abort_at=1)}[how]
    for on in (True, False):
        specs = [Spec(rid=0, prompt_len=0, prompt=p, seed=1, **kw),
                 Spec(rid=1, prompt_len=0, prompt=[*p, *stem(9, 12)], max_tokens=2, seed=2, arrive=20)]
        h = Harness(specs=specs, vocab=VOCAB, max_tokens=64, page_size=4, num_pages=100, checkpoint_slots=4, grid=8,
                    max_model_len=128, mtp_k=k, batch_invariant=on)
        h.run(check_every_turn=True)
        h.check()
        assert h.results[1].cached == (16 if on else 20)
        assert h.sched.ckpts_off_grid == on and h.sched.num_preemptions == (how == "preempt")
        assert h.results[0].finish == (FinishReason.ABORT if how == "abort" else FinishReason.LENGTH)
