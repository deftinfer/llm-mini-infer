"""NaN safety of the prefix cache through the scheduler and the validating fake.

A row whose state or KV is non-finite poisons everything computed from it: a cached entry that holds such KV, a state
or a window fails every request that resumes from it. The fake marks what NaN poisoned (`nonfinite_after`: a SAMPLE
row; `nonfinite_write`: the row that computes a prompt position, sampling or not) and spreads it to every row that reads
it; `poisoned_entries` finds it in the cache. By default only SAMPLE rows report NONFINITE, as on the Qwen runner, so a
prefill chunk that is not its prompt's last writes NaN unseen, and the request's next SAMPLE row reports it
(`report_unsampled`: a runner that checks every row, as Gemma 4's does; a NaN it cannot see, one the FP8 path's
activation quantizer turns finite, still goes unseen). The rules under test (`sched.scheduler`, Rollback;
architecture.md, "Failures and rollback"):
- a NaN fails its request and removes what it wrote, but no request that only shares a cached prefix with it: the tree
  never adopts a request's copy of the page holding its hit into the node the hit ends in (the junction keeps its tail
  page and its stamp), and only requests whose hit read a rolled-back write fail with it;
- an empty grammar mask fails its request alone;
- what a request's prefill wrote stays unverified until its next finite SAMPLE row, and is removed when that row is
  NaN, when the request is aborted, and, at a readmission, as far as the readmission does not read it; the tree never
  takes unverified pages in for the pages it holds verified, so a removal takes only the request's own nodes (and the
  checkpoints it attached): nothing it only shared.
The cache suites draw NaN into their workloads; `test_random_nan_workloads` (the campaign suite `nan`) aims small ones
at these classes.
"""

from __future__ import annotations

import pytest
from hypothesis import given

from llm_mini_infer.engine.messages import FinishReason

from ..support.fuzzing import campaign_settings, saved_on_failure
from ..support.harness import Harness, Spec, poisoned_entries
from ..support.nan_cases import nan_workloads, run_nan_workload
from ..support.sched_cases import VOCAB, shared, stem
from ..support.window_workloads import harness as window_harness

LENGTH, ERROR, ABORT = FinishReason.LENGTH, FinishReason.ERROR, FinishReason.ABORT
MODES = ["fp8", "window"]  # GDN and window mode (Gemma 4's)


def make(mode: str, specs: list[Spec], **kw) -> Harness:
    """GDN mode with pages of 4, or window mode with window pages of 4 and full pages of 20."""
    if mode == "window":
        return window_harness(specs, window=16, page_size=4, **kw)
    return Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=300, checkpoint_slots=6, grid=16, max_tokens=256,
                   **kw)


def finishes(h: Harness) -> list[int]:
    return [h.results[rid].finish for rid in sorted(h.results)]


def junction(mode: str, **last) -> Harness:
    """W computes a 47-token prompt with a hint at 42, inside a page of either pool. R1 resumes from it, then R2 and
    R3 (which decode long), then R4 after R1 left: each copies the page holding 42 (KV_COPY)."""
    specs = [Spec(rid=0, prompt_len=0, prompt=shared(42, 5, 0), hints=[42], max_tokens=2, seed=10)]
    for i, (arrive, n) in enumerate(((10, 3), (11, 40), (11, 40), (22, 3)), 1):
        specs.append(Spec(rid=i, prompt_len=0, prompt=shared(42, 5, i), max_tokens=n, seed=10 + i, arrive=arrive,
                          ignore_eos=n == 40, **(last if i == 4 else {})))
    return make(mode, specs, max_num_seqs=4)


@pytest.mark.parametrize("mode", MODES)
def test_a_nan_at_the_junction_fails_only_its_request(mode: str) -> None:
    """R4's first sample is NaN: what R4 wrote leaves the cache, and R4 fails alone. Were each hitter's insert to
    adopt its copy of the junction's page as the junction's tail, stamping the junction with its own step, R4's
    rollback would remove the junction's whole subtree, and R2 and R3 (decoding on branches below it) would fail with
    it."""
    h = junction(mode, nonfinite_after=0)
    h.run(check_every_turn=True)
    assert finishes(h) == [LENGTH] * 4 + [ERROR]
    assert h.sched.num_failed == 1 and not poisoned_entries(h)
    h.check(failed_ok=True)


@pytest.mark.parametrize("mode", MODES)
def test_an_empty_mask_fails_its_request_without_rollback(mode: str) -> None:
    """R4's grammar mask allows nothing at its first sample (MASK_EMPTY): its token is invalid, but nothing it computed
    is, so it fails alone and nothing is rolled back."""
    h = junction(mode, grammar="fake:7:3:10", mask_empty_after=0)
    h.run(check_every_turn=True)
    assert finishes(h) == [LENGTH] * 4 + [ERROR]
    assert h.sched.num_failed == 1 and h.sched.cache.rolled_back == 0
    h.check(failed_ok=True)


@pytest.mark.parametrize("mode", MODES)
def test_a_hit_inside_a_page_never_restamps_the_junction(mode: str) -> None:
    """R1 and R2 arrive together after W finished and both resume from its hint at 42, inside a page: the junction keeps
    its tail page and its stamp, so R2 resumes in the same plan as R1 (were R1's insert to adopt its copy as the
    junction's tail, R2 would wait a step for it)."""
    specs = [Spec(rid=0, prompt_len=0, prompt=shared(42, 5, 0), hints=[42], max_tokens=2, seed=10)]
    specs += [Spec(rid=i, prompt_len=0, prompt=shared(42, 5, i), max_tokens=3, seed=10 + i, arrive=10) for i in (1, 2)]
    h = make(mode, specs, max_num_seqs=4)
    cache, swaps = h.sched.cache, []
    adopt = cache._adopt

    def record(node, *a, **kw):
        before = node.tail, node.ready, node.writer
        adopt(node, *a, **kw)
        if node.end == 42 and (node.tail, node.ready, node.writer) != before:
            swaps.append((before, (node.tail, node.ready, node.writer)))

    cache._adopt = record
    h.run(check_every_turn=True)
    h.check()
    assert [h.results[i].cached for i in (1, 2)] == [42, 42]
    assert h.sched.cache_waits == 0 and not swaps, swaps


@pytest.mark.parametrize("mode", ["fp8", "window"])
def test_a_rollback_spares_requests_that_only_locked_the_removed_node(mode: str) -> None:
    """Pages of one position (no copy-on-write anywhere). X recomputes the 50 tokens it shares with R0 while R0 holds
    them, so it keeps its own pages and locks the tree's; R0 leaves. H resumes from X's checkpoint at 48 and adopts its
    own pages into the node [48, 50), which only the tree referenced; H's first sample is NaN, and its rollback removes
    that node with X's locked branch below it. X read nothing H wrote: it runs on (and caches nothing more), not
    failed for its lock alone."""
    x = stem(31, 69)
    specs = [Spec(rid=0, prompt_len=0, prompt=x, max_tokens=10, seed=1287, ignore_eos=True),
             Spec(rid=1, prompt_len=0, prompt=x[:50] + [(j * 11 + 294) % (VOCAB - 1) for j in range(87)],
                  max_tokens=40, seed=5287, arrive=6, ignore_eos=True),
             Spec(rid=2, prompt_len=0, prompt=x[:50] + [(j * 13 + 77) % (VOCAB - 1) for j in range(20)],
                  max_tokens=3, seed=6287, arrive=30, nonfinite_after=0)]
    kw = dict(grid=8, max_model_len=160, max_num_seqs=3, max_tokens=64, num_pages=400)
    h = Harness(specs=specs, vocab=VOCAB, page_size=1, checkpoint_slots=4, **kw) if mode == "fp8" else \
        window_harness(specs, window=16, page_size=1, full=1, **kw)
    s, nocache = h.sched, []
    mark = s._mark_nocache

    def record():
        mark()
        nocache.extend(r.rid for r in s.slot_req if r is not None and r.nocache and r.rid not in nocache)

    s._mark_nocache = record
    h.run(check_every_turn=True)
    assert h.sched.prefix_hits == 48 and h.sched.cache.rolled_back > 0  # H resumed from X's checkpoint
    assert finishes(h) == [LENGTH, LENGTH, ERROR] and h.sched.num_failed == 1 and nocache == [1]
    assert not poisoned_entries(h)
    h.check(failed_ok=True)


def test_a_rollback_spares_a_hit_that_read_none_of_its_pages() -> None:
    """Attention-only, pages of 4. C computes 30 tokens; D and E branch off them at 10 and 8, so [8, 10) is a node whose
    only page is the tail of index 2 (its child holds C's own page of that index). R resumes at 8, computes on its own
    pages from there and branches off at 11: its insert adopts its page as the tails of [8, 10) and [10, 11), stamping
    them with its step. Z resumes at 20 in the next plan, reading C's pages only; R's first sample is NaN, and its
    rollback takes those nodes and the path below them. Z runs on: a hit depends on the nodes whose pages it reads,
    not on every node of its path stamped with a step in flight."""
    c = stem(40, 30)
    specs = [Spec(rid=0, prompt_len=0, prompt=c, max_tokens=2, seed=900),
             Spec(rid=1, prompt_len=0, prompt=[*c[:10], 1, 2, 3], max_tokens=2, seed=901, arrive=8),
             Spec(rid=2, prompt_len=0, prompt=[*c[:8], 4, 5, 6], max_tokens=2, seed=902, arrive=16),
             Spec(rid=3, prompt_len=0, prompt=[*c[:11], 7, 8, 9, 10, 11], max_tokens=2, seed=903, arrive=30,
                  nonfinite_after=0),
             Spec(rid=4, prompt_len=0, prompt=[*c[:20], 12, 13, 14, 15], max_tokens=3, seed=904, arrive=31)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=200, hybrid=False, max_num_seqs=4)
    h.run(check_every_turn=True)
    assert [h.results[i].cached for i in (1, 2, 4)] == [8, 8, 20] and h.sched.cache.rolled_back > 0
    assert finishes(h) == [LENGTH] * 3 + [ERROR, LENGTH] and not h.cascaded
    assert not poisoned_entries(h)
    h.check(failed_ok=True)


def test_a_node_split_off_a_writes_node_goes_with_its_rollback() -> None:
    """GDN, one slot. W's 34-token prompt runs in one chunk, which writes NaN at 12; W is preempted with that step in
    flight, and R (W's first 19 tokens, a higher priority) takes its slot and computes its prompt from position 0: its
    insert adopts its pages of [0, 16) into W's node [0, 32), stamping it with R's step, and splits it at 19, the node
    [0, 19) keeping W's page of index 2 as its tail. W's sample reports the NaN, and the rollback of its step takes that
    node too (R, which locked it, caches nothing more). Were a node split off recorded under its node's last stamp only
    (R's), W's poisoned page would stay in the cache."""
    p = stem(3, 34)
    specs = [Spec(rid=0, prompt_len=0, prompt=p, hints=[32], max_tokens=3, seed=100, priority=1, nonfinite_write=12,
                  preempt_at=1),
             Spec(rid=1, prompt_len=0, prompt=p[:19], max_tokens=3, seed=101, arrive=1)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=8, grid=8, max_num_seqs=1, policy="priority", max_tokens=64,
                max_model_len=96, num_pages=40, checkpoint_slots=2)
    s, nocache = h.sched, []
    mark = s._mark_nocache

    def record():
        mark()
        nocache.extend(r.rid for r in s.slot_req if r is not None and r.nocache and r.rid not in nocache)

    s._mark_nocache = record
    h.run(check_every_turn=True)
    assert s.num_preemptions == 1 and nocache == [1] and finishes(h) == [ERROR, LENGTH]  # W recomputes its NaN
    assert not poisoned_entries(h)
    h.check(failed_ok=True)


@pytest.mark.parametrize("report", [False, True])
@pytest.mark.parametrize("how", ["", "abort", "preempt"])
@pytest.mark.parametrize("mode", MODES)
def test_nan_in_a_non_final_chunk_leaves_the_cache(mode: str, how: str, report: bool) -> None:
    """W's 100-token prompt runs in chunks of 16 with a hint at 64 (60 in window mode: page-aligned in both pools, so no
    copy-on-write is involved); its chunk [16, 32) writes NaN and reports nothing (it does not sample). W then fails
    at its final chunk (which reads the NaN), is aborted mid-prefill, or is preempted mid-prefill (a higher-priority
    request takes its slot) and fails after its readmission. R1-R4 share W's 64 first tokens and arrive later: what W
    wrote never reaches them, and the cache still serves them (W's completed chunks and its donation, left in the
    cache, would fail every later hitter). `report`: a runner that reports NONFINITE on rows that do not sample
    (Gemma 4's) fails W at the chunk itself; such a runner alone closes the hazard."""
    hit = 60 if mode == "window" else 64
    specs = [Spec(rid=0, prompt_len=0, prompt=shared(64, 36, 0), hints=[hit], max_tokens=3, seed=500, priority=1,
                  nonfinite_write=20, abort_at=4 if how == "abort" else None,
                  preempt_at=4 if how == "preempt" else None)]
    specs += [Spec(rid=i, prompt_len=0, prompt=shared(64, 6, i), max_tokens=3, seed=500 + i, arrive=20 + 10 * i)
              for i in range(1, 5)]
    if how == "preempt":
        specs.append(Spec(rid=5, prompt_len=0, prompt=stem(9, 10), max_tokens=2, seed=505, arrive=4))
    h = make(mode, specs, max_num_seqs=1, chunk_cap=16, policy="priority", report_unsampled=report)
    h.run(check_every_turn=True)
    assert h.results[0].finish == (ABORT if how == "abort" and not report else ERROR)
    assert finishes(h)[1:5] == [LENGTH] * 4
    if how == "preempt" and not report:
        assert h.sched.num_preemptions >= 1  # (a runner that checks every row fails W before)
    assert not poisoned_entries(h)
    assert max(h.results[i].cached for i in (2, 3, 4)) > 0
    h.check(failed_ok=True)


def test_a_reader_of_an_unverified_write_does_not_reinsert_it() -> None:
    """GDN, MTP with a drafter that writes KV. R1's chunk [0, 1) (a hint) writes NaN unseen. R0 and R2 resume from R1's
    checkpoint at 1 once that step completed, so they depend on no write in flight; R0 copies R1's page 0 (its drafter's
    KV at 0 depends on the token at 1). R1's final chunk is NaN, and what it wrote leaves the cache, with R0's and R2's
    nodes below it. R0 read R1's NaN, but its next chunk would insert the pages it holds again, R1's copied page among
    them: a request whose cached path a removal took caches nothing more."""
    specs = [Spec(rid=0, prompt_len=0, prompt=stem(0, 20), hints=[4], max_tokens=4, seed=100, arrive=2, priority=2),
             Spec(rid=1, prompt_len=0, prompt=[5, 36, 67, 0, 0, 0], hints=[1], max_tokens=4, seed=101,
                  nonfinite_write=0),
             Spec(rid=2, prompt_len=0, prompt=[5, 36, 3], max_tokens=4, seed=102, arrive=2)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=1, grid=8, max_num_seqs=3, max_tokens=16, num_pages=171,
                checkpoint_slots=3, policy="priority", mtp_k=3, accept_p=1.0, max_model_len=160)
    h.run(check_every_turn=True)
    assert [h.results[i].cached for i in (0, 2)] == [-1, -1]  # failed before their first token
    assert finishes(h) == [ERROR] * 3
    assert not poisoned_entries(h)
    h.check(failed_ok=True)


FIRST_CHUNK = (4, 16)  # a first chunk of 16 tokens: 4 full pages of 5 positions and 16 window pages of 1


def readmission_harness(specs: list[Spec]) -> Harness:
    """The readmission tests' pool (window mode, full pages of 5), where R0 (`preempt_at`, `preempt_pages`) is
    preempted for R1's first chunk's pages, and the cache evicts for a first chunk's pages again when the next plan
    starts, R0's donated window among them (as any request's page need would)."""
    h = Harness(specs=specs, vocab=VOCAB, window=2, window_page_size=1, page_size=5, grid=1, max_tokens=16,
                num_pages=54, policy="priority", max_model_len=160)
    s, plan, turn = h.sched, h.sched._schedule, specs[0].preempt_at + 1

    def evicting() -> object:
        if h.turn == turn:
            assert s._ensure_pages(*FIRST_CHUNK)
        return plan()

    s._schedule = evicting
    return h


def test_a_readmission_that_resumes_elsewhere_drops_its_unverified_writes() -> None:
    """Window mode, full pages of 5. R0's first chunk writes NaN unseen, and every later chunk reads it; R0 is preempted
    at 96, before its final chunk, for the pages of a higher-priority request R1's first chunk (R0's first 42 tokens,
    then another). R0's window is evicted, R1 recomputes its prompt cleanly and leaves a branch window at 42, and R0's
    readmission resumes there, inside a page: it copies R1's page, and its finite samples read nothing R0 wrote before.
    Its old writes must leave the cache: the tree takes R0's copy into the node starting at the hit, [42, 48), so R0's
    new pages replace its old ones there, and the readmission's removal takes what they do not (a tree that took no copy
    would keep R0's old page in that node)."""
    p = stem(0, 97)
    specs = [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=4, seed=200, priority=1, nonfinite_write=0, preempt_at=6,
                  preempt_pages=FIRST_CHUNK),
             Spec(rid=1, prompt_len=0, prompt=[*p[:42], 0], max_tokens=4, seed=201, arrive=4)]
    h = readmission_harness(specs)
    h.run(check_every_turn=True)
    assert h.sched.num_preemptions >= 1 and h.sched.readmit_hits == 42
    assert finishes(h) == [LENGTH, LENGTH]
    assert not poisoned_entries(h)
    h.check()


@pytest.mark.parametrize("mode", ["attention", "window"])
def test_a_stateless_resume_does_not_inherit_a_nan_flag(mode: str) -> None:
    """The fake: one slot; B's first sample is NaN; C then resumes from A's prefix in the slot B left. Without recurrent
    state (attention-only and window mode) the fake must not hand C the NaN flag of the slot's previous occupant."""
    specs = [Spec(rid=0, prompt_len=0, prompt=[5, 0, 1, 2], max_tokens=2, seed=1),
             Spec(rid=1, prompt_len=0, prompt=[9, 9], max_tokens=2, seed=2, arrive=4, nonfinite_after=0),
             Spec(rid=2, prompt_len=0, prompt=[5, 0, 1, 2, 3, 4], max_tokens=2, seed=3, arrive=8)]
    h = Harness(specs=specs, vocab=VOCAB, max_num_seqs=1, page_size=2, hybrid=False) if mode == "attention" else \
        window_harness(specs, window=4, page_size=2, max_num_seqs=1)
    h.run(check_every_turn=True)
    assert finishes(h) == [LENGTH, ERROR, LENGTH] and h.results[2].cached > 0
    h.check(failed_ok=True)


# -- what a removal takes: the nodes holding the request's unverified pages, nothing it only shared --------------------


@pytest.mark.parametrize("how", ["abort", "nan"])
@pytest.mark.parametrize("mode", ["fp8", "window"])
def test_an_unverified_prefill_leaves_what_others_cached(mode: str, how: str) -> None:
    """U (100 tokens) is cached; R, a cold 200-token prompt that shares only U's first 5 tokens, runs in chunks of 32
    and is aborted mid-prefill, or writes NaN in a chunk before its last. What R wrote leaves the cache, and nothing
    else does: U's repeat still resumes 96 tokens deep. Were R's chunks to swap their pages into the node [0, 5) that
    U's path shares (the tree alone references U's), or the removal to take everything on R's path from position 0,
    U's entry would go, and with it every prompt sharing R's first token."""
    u, r = stem(0, 5) + stem(3, 95), stem(0, 5) + stem(7, 195)
    specs = [Spec(rid=0, prompt_len=0, prompt=u, max_tokens=2, seed=1),
             Spec(rid=1, prompt_len=0, prompt=r, max_tokens=2, seed=2, arrive=10,
                  abort_at=14 if how == "abort" else None, nonfinite_write=150 if how == "nan" else None),
             Spec(rid=2, prompt_len=0, prompt=u, max_tokens=2, seed=3, arrive=40)]
    h = make(mode, specs, chunk_cap=32, max_num_seqs=2)
    h.run(check_every_turn=True)
    assert finishes(h) == [LENGTH, ABORT if how == "abort" else ERROR, LENGTH]
    assert h.results[2].cached == 96 and not poisoned_entries(h)
    h.check(failed_ok=True)


@pytest.mark.parametrize("nan", [False, True])
def test_a_readmission_elsewhere_removes_only_what_it_wrote_before(nan: bool) -> None:
    """The readmission test above, then R1's prompt and R0's again. R0's readmission resumes from R1's branch window at
    42: the pages below 42 it reads are R1's (R1's insert replaced R0's unverified ones there), and what R0 wrote past
    42 before its preemption leaves the cache. Nothing else does: R1's entry stays, and R0, whose insert after its
    readmission replaced its old pages with its new ones, caches its prompt and answer (R0's repeat resumes 96 deep).
    A removal of everything on R0's path from position 0 would take R1's entry, and with it the node R0 has locked
    since its readmission, so R0 would cache nothing more. Without NaN anywhere (`nan` False) as with it."""
    p = stem(0, 97)
    specs = [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=4, seed=200, priority=1,
                  nonfinite_write=0 if nan else None, preempt_at=6, preempt_pages=FIRST_CHUNK),
             Spec(rid=1, prompt_len=0, prompt=[*p[:42], 0], max_tokens=4, seed=201, arrive=4),
             Spec(rid=2, prompt_len=0, prompt=[*p[:42], 0], max_tokens=4, seed=202, arrive=80),
             Spec(rid=3, prompt_len=0, prompt=p, max_tokens=4, seed=203, arrive=90)]
    h = readmission_harness(specs)
    h.run(check_every_turn=True)
    assert h.sched.num_preemptions >= 1 and h.sched.readmit_hits == 42
    assert finishes(h) == [LENGTH] * 4
    assert [h.results[i].cached for i in (2, 3)] == [42, 96] and not poisoned_entries(h)
    h.check()


def test_an_attention_only_readmission_keeps_what_it_reads() -> None:
    """Attention-only (no checkpoints: a hit is the page-aligned KV match): R's 100 tokens run in chunks of 16, and it
    is preempted mid-prefill for a higher-priority request. R's readmission resumes from its own KV, which its next
    SAMPLE row reads: it stays, R finishes caching its prompt, and its repeat resumes 100 deep (were only a donated
    checkpoint R's own, the readmission's removal would take what it reads, and R would cache nothing more)."""
    p = stem(0, 100)
    specs = [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=4, seed=1, priority=1, preempt_at=4),
             Spec(rid=1, prompt_len=0, prompt=stem(9, 30), max_tokens=3, seed=2, arrive=4),
             Spec(rid=2, prompt_len=0, prompt=[*p, 7, 7], max_tokens=2, seed=3, arrive=40)]
    h = Harness(specs=specs, vocab=VOCAB, page_size=4, num_pages=40, hybrid=False, max_num_seqs=1, chunk_cap=16,
                policy="priority", max_model_len=160, max_tokens=64)
    h.run(check_every_turn=True)
    assert h.sched.num_preemptions == 1 and h.sched.readmit_hits == 64
    assert finishes(h) == [LENGTH] * 3 and h.results[2].cached == 100
    h.check()


@pytest.mark.parametrize("mode", ["fp8", "window"])
def test_a_removal_drops_the_checkpoints_it_attached_where_it_only_shared(mode: str) -> None:
    """U's 60 tokens are cached with no checkpoint below 20, where R branches off, so R computes its prompt from
    position 0, in chunks of 16, and its hint at 12 puts its checkpoint on U's node there. R writes NaN at 5: its final
    chunk fails it, its own nodes go, and so does that checkpoint, though the node holding it stays (U's). V branches
    off at 15: it resumes from no NaN (with the checkpoint left in the tree, V failed reading it)."""
    u = stem(0, 60)
    specs = [Spec(rid=0, prompt_len=0, prompt=u, max_tokens=2, seed=1),
             Spec(rid=1, prompt_len=0, prompt=u[:20] + stem(5, 60), hints=[12], max_tokens=2, seed=2, arrive=10,
                  nonfinite_write=5),
             Spec(rid=2, prompt_len=0, prompt=u[:15] + stem(6, 10), max_tokens=2, seed=3, arrive=40)]
    h = make(mode, specs, chunk_cap=16, max_num_seqs=2)
    h.run(check_every_turn=True)
    assert finishes(h) == [LENGTH, ERROR, LENGTH] and h.sched.prefix_hits == 0
    assert not poisoned_entries(h)
    h.check(failed_ok=True)


@pytest.mark.parametrize("mode", ["fp8", "window"])
def test_the_tree_takes_a_verified_requests_pages_at_once(mode: str) -> None:
    """R recomputes U's cached 20 first positions (no checkpoint of U lies on R's path below 20) in chunks of 16: while
    they are unverified the tree keeps U's pages there and R holds its own. R's first sample verifies them, and the tree
    takes R's pages at once (U's go back to the pool), not only when R finishes."""
    u = stem(0, 60)
    specs = [Spec(rid=0, prompt_len=0, prompt=u, max_tokens=2, seed=1),
             Spec(rid=1, prompt_len=0, prompt=u[:20] + stem(5, 40), max_tokens=40, seed=2, arrive=10, ignore_eos=True)]
    h = make(mode, specs, chunk_cap=16, max_num_seqs=2)
    s, seen = h.sched, []
    step = h.core.step

    def check():
        out = step()
        r = s.reqs.get(1)
        if r is not None and r.slot and h.results[1].tokens and not seen:  # R decodes: its first sample is in
            path = s.cache.match(None, s._key(r), 1 << 62, 16).path
            seen.append([p for n in path if n.end <= 16 for p in n.pages] == r.pages[:16 // s.ps])
        return out

    h.core.step = check
    h.run(check_every_turn=True)
    assert h.sched.prefix_hits == 0 and seen == [True]
    h.check()


# -- fuzzing: the NaN classes the cache suites reach rarely ------------------------------------------------------------


@campaign_settings(300)
@given(nan_workloads())
def test_random_nan_workloads(w) -> None:
    with saved_on_failure("nan", w):
        run_nan_workload(w)


@pytest.mark.parametrize("how", ["running", "waiting", "nan", "orphan", "verified"])
def test_removed_unverified_writes_undo_the_demotions_they_caused(how: str) -> None:
    """R0's 24-token prompt (max_tokens 1) leaves a finish checkpoint at 24, on the 8-token grid. R1 extends it by 40
    tokens with a hint at 40: it resumes at 24, and its first chunk's checkpoint at 40 demotes the one it resumed from
    (architecture.md, "Eviction"). Its writes stay unverified until its final chunk's sample. When they are removed, the
    demotion goes with them and the checkpoint at 24 is live again: an abort mid-prefill (`running`), an abort while it
    waits after a preemption (`waiting`: backpressure holds its readmission), a NaN in the sample it had in flight when
    preempted (`nan`: `_deliver_held`; then aborted before its readmission), and a readmission whose grammar no longer
    parses its tokens (`orphan`: `_grammar_start`'s failure, stood in for here, since it needs tokens generated before
    the preemption and unverified writes after them). Once its sample has verified them (an abort while it decodes,
    `verified`), the demotion stays."""
    from llm_mini_infer.sched.scheduler import GrammarStart, Unverified

    from ..support.fake_grammar import spec

    p = stem(3, 24)
    kw = {"running": dict(abort_at=12), "waiting": dict(preempt_at=11, abort_at=12),
          "nan": dict(preempt_at=13, nonfinite_after=0, abort_at=14), "orphan": dict(preempt_at=11),
          "verified": dict(abort_at=16)}[how]
    specs = [Spec(rid=0, prompt_len=0, prompt=p, max_tokens=1, seed=1),
             Spec(rid=1, prompt_len=0, prompt=[*p, *stem(4, 40)], max_tokens=20, seed=2, hints=[40], arrive=10,
                  grammar=spec(5, 30, 40) if how == "orphan" else "", **kw)]
    h = Harness(specs=specs, vocab=VOCAB, max_tokens=16, page_size=4, num_pages=200, checkpoint_slots=8, grid=8,
                max_model_len=256)
    s, step, start = h.sched, h.core.step, h.sched._grammar_start

    def stepped():
        s.paused = how == "waiting" and h.turn == 11  # backpressure: the plan that preempts it readmits nothing
        return step()

    def fails(req):  # at its readmission: as `_grammar_start` when its tokens no longer parse
        if not req.num_preemptions:
            return start(req)
        s._extra.append((req.rid, ERROR))
        s.num_failed += 1
        s._to_finished(req)
        s._settle_unverified(req, Unverified.ORPHAN)
        return GrammarStart.FAILED, None

    h.core.step, s._grammar_start = stepped, fails
    h.run(check_every_turn=True)
    at24 = [n for n in nodes(s.cache) if n.ckpt and n.end == 24]
    assert h.results[1].cached == (24 if how == "verified" else -1)
    assert h.results[1].finish == (ERROR if how == "orphan" else ABORT)
    assert s.num_preemptions == (how in ("waiting", "nan", "orphan"))
    assert len(at24) == 1 and at24[0].demoted == (how == "verified")


def nodes(cache) -> list:
    out, stack = [], list(cache.roots.values())
    while stack:
        n = stack.pop()
        if n.parent is not None:
            out.append(n)
        stack.extend(n.children.values())
    return out
