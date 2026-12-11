"""The checkpoint at a shared prefix's fork comes back after the cache evicted its checkpoints but kept its KV: a
prefill's checkpoint targets include the deepest fork on its path (`Scheduler._targets`, source "fork"), placed on its
chunk's grid like the other branch point, after the chunk's other targets."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from llm_mini_infer.cache.radix import is_precise
from llm_mini_infer.engine.messages import CHECKPOINT_SOURCES
from llm_mini_infer.sched.scheduler import Admit

from ..support.harness import Harness, Spec
from ..support.sched_cases import VOCAB, shared, stem
from ..support.window_workloads import arena_bound, harness

EVICT = 100  # the loop turn at which `run` evicts the checkpoints and keeps the KV (the first phase is done by then)
HYBRID = dict(page_size=4, num_pages=256, checkpoint_slots=8, grid=4, max_tokens=256, max_model_len=256,
              max_num_seqs=2)


def run(specs: list[Spec], *, window: bool = False, fork: bool = True, evict: int = EVICT, idle: bool = True,
        keep=lambda node: False, hook=None, **kw) -> Harness:
    """Run `specs` (window mode on `window_workloads.harness`, else a hybrid model on HYBRID's pools, `kw` over
    either), evicting every checkpoint but those `keep(node)` names at loop turn `evict` (`idle`: with nothing running)
    while the KV stays; `hook(h)` runs before every turn. `fork` False runs main's targets, without the fork (the
    comparison). The harness gets `events`: every admission, ("admit", step, rid, hit), and every checkpoint attached,
    ("ckpt", step, rid, source, position, precise namespace), in order; `forks_by_aid`: the fork checkpoints of each
    admission; `fork_nodes`: their nodes; `demoted`: the nodes whose checkpoint was demoted; `evicted`: the nodes and
    the checkpoints evicted before the end (the eviction at `evict` aside)."""
    if window:
        h = harness(specs, **{"max_num_seqs": 2, **kw})
    else:
        h = Harness(specs=specs, vocab=VOCAB, **{**HYBRID, **kw})
    s, cache = h.sched, h.sched.cache
    if not fork:
        targets = s._targets
        s._targets = lambda req, hit, kv_len, total, fork=0: targets(req, hit, kv_len, total)
    h.events, h.forks_by_aid, h.slots, h.fork_nodes, h.demoted = [], Counter(), [], [], []
    attach, admit_one, step, demote = cache.attach, s._admit_one, h.core.step, cache.demote

    def logged_demote(node):
        done = demote(node)
        if done:
            h.demoted.append(node)
        return done


    def logged_attach(node, slot, st, aid, source, on_precise=False):
        rid = next((r.rid for r in s.slot_req if r is not None and int(s.aid[r.slot]) == aid), None)
        h.events.append(("ckpt", st, rid, source, node.end, is_precise(node.ns)))
        h.forks_by_aid[aid] += source == "fork"
        if source == "fork":
            h.fork_nodes.append(node)
        return attach(node, slot, st, aid, source, on_precise=on_precise)

    def logged_admit(req):
        out = admit_one(req)
        if out == Admit.ADMITTED:
            h.events.append(("admit", s.step_id + 1, req.rid, req.hit))
            h.slots.append((s.step_id + 1, req.slot, req.rid))
        return out

    def evicting(*a, **k):
        if hook is not None:
            hook(h)
        if h.turn == evict:
            assert not (idle and h.core.busy), "the first phase is still running"
            kept = [n.ckpt for n in nodes(cache) if n.ckpt and keep(n)]
            cache._pinned.update(kept)  # spared, as the plan under construction's reads are
            h.evicted_at = cache.evict_checkpoints(1 << 62, s.step_id + 1)
            cache.unpin_checkpoints()
            assert cache.num_ckpts == len(kept) or not idle
        return step(*a, **k)

    cache.attach, s._admit_one, h.core.step, cache.demote = logged_attach, logged_admit, evicting, logged_demote
    h.evicted_at = 0
    h.run(check_every_turn=True)
    h.evicted = (cache.evicted_nodes, cache.evicted_ckpts - h.evicted_at)
    h.check()  # it clears the cache
    return h


def nodes(cache) -> list:
    out, stack = [], list(cache.roots.values())
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(n.children.values())
    return out


def hits(h: Harness, n: int) -> list[int]:
    return [h.results[i].cached for i in range(n)]


def taken(h: Harness) -> dict[str, int]:
    return {k: v for k, v in h.sched.ckpts_taken.items() if v}


def served(h: Harness) -> dict[str, int]:
    return {CHECKPOINT_SOURCES[i]: n for i, n in enumerate(h.sched.ckpt_resumes) if n}


def forks(h: Harness) -> list[tuple[int, int, bool]]:
    """The fork checkpoints taken: (rid, position, precise namespace)."""
    return [(e[2], e[4], e[5]) for e in h.events if e[0] == "ckpt" and e[3] == "fork"]


def ckpts(h: Harness, rid: int) -> list[tuple[str, int, bool]]:
    return [(e[3], e[4], e[5]) for e in h.events if e[0] == "ckpt" and e[2] == rid]


def rows(h: Harness, rid: int) -> list[tuple[int, int]]:
    """Request `rid`'s host rows (its prefill chunks, its first sample): (first position, tokens), in plan order."""
    out = []
    for i, (st, slot, r) in enumerate(h.slots):
        if r != rid:
            continue
        until = next((st2 for st2, slot2, _ in h.slots[i + 1:] if slot2 == slot), 1 << 62)
        for p in h.plans:
            if st <= p["step"] < until:
                out += [(p0, nq) for sl, p0, nq, dev in zip(p["slots"], p["pos0"], p["n_query"], p["device"])
                        if sl == slot and not dev]
    return out


def family(n_prefix: int, n_suffix: int, keep: int | None = None, gap: int = 20, **kw) -> list[Spec]:
    """Three prompts that share `n_prefix` tokens, one at a time; after the eviction three more, each the first `keep`
    tokens of one of them and a new end (a repeat when `keep` is the whole prompt)."""
    total = n_prefix + n_suffix
    keep = total if keep is None else keep

    def prompt(i: int) -> list[int]:
        p = shared(n_prefix, n_suffix, i % 3)
        return p if i < 3 else p[:keep] + [(i * 37 + j) % 997 for j in range(total - keep)]

    return [Spec(rid=i, prompt_len=0, prompt=prompt(i), max_tokens=3, seed=1000 + i,
                 arrive=gap * i + (EVICT if i >= 3 else 0), **kw) for i in range(6)]


@pytest.mark.parametrize("window", [True, False], ids=["window", "hybrid"])
@pytest.mark.parametrize("keep", [110, 105], ids=["repeat", "near-repeat"])
def test_a_repeat_takes_the_shared_prefix_checkpoint_again(window: bool, keep: int) -> None:
    """Three prompts share a 100-token prefix, one at a time: the second takes a checkpoint at the branch point and the
    third resumes there. Then the checkpoints are evicted and the KV stays (page pressure takes windows before full
    pages; a hybrid model's checkpoint budget turns over without page pressure). Three prompts again, each the first
    `keep` tokens of one of them and a new end: each one's KV match runs past the shared prefix along its own earlier
    copy, to a divergence no other prompt shares; the first also takes a checkpoint at the deepest fork it passes, the
    shared prefix, and the next two resume there. Without the fork's target (main) they run cold."""
    h = run(family(100, 10, keep), window=window)
    assert hits(h, 6) == [0, 0, 100, 0, 100, 100]
    assert forks(h) == [(3, 100, False)] and served(h).get("fork") == 2
    assert hits(run(family(100, 10, keep), window=window, fork=False), 6) == [0, 0, 100, 0, 0, 0]


@pytest.mark.parametrize("window", [True, False], ids=["window", "hybrid"])
def test_the_fork_window_lies_far_below_its_chunks_end(window: bool) -> None:
    """A 200-token suffix after the fork: the first repeat's one chunk (a 512-token budget) takes the fork's checkpoint
    200 positions below its end (a window from pages it still holds), and the next repeats resume there."""
    h = run(family(100, 200), window=window, max_model_len=512, max_tokens=512,
            **({} if window else {"num_pages": 512}))
    assert rows(h, 3)[0] == (0, 300)
    assert hits(h, 6) == [0, 0, 100, 0, 100, 100] and forks(h) == [(3, 100, False)]


@pytest.mark.parametrize("invariant", [True, False], ids=["invariant", "plain"])
@pytest.mark.parametrize("hint", [0, 37], ids=["cold", "off-grid-hit"])
def test_the_fork_checkpoint_goes_on_its_chunks_grid(invariant: bool, hint: int) -> None:
    """Qwen3.8's geometry (a 16-token grid here, 64 there), with batch invariance on and off. The fork at 100 is placed
    as the other branch point is: on the grid of the chunk that holds it, from where that chunk starts, at most G − 1
    below. From position 0: 96. From an off-grid hit (a hint's checkpoint at 37, the one the eviction keeps; without
    batch invariance, where a hint is exact): 85 = 37 + 3·16, so the row's cuts stay whole grids from its start; with
    it the hint's checkpoint lies on the grid below it (32), and the fork at 96. The strict fake checks every plan's
    cuts and resumes. The fork adds a checkpoint and changes no cut."""
    at = hint - hint % 16 if invariant else hint
    want = 96 if not at % 16 else 85
    kw = dict(grid=16, page_size=16, num_pages=128, batch_invariant=invariant)
    specs = family(100, 30, hints=[hint] if hint else [])
    keep = lambda n: CHECKPOINT_SOURCES[n.ckpt_src] == "hint"  # noqa: E731
    h, main = (run(specs, keep=keep, fork=f, **kw) for f in (True, False))
    assert forks(h) == [(3, want, False)] and (want - at) % 16 == 0 and 100 - want < 16
    assert hits(h, 6) == [0, at, want, at, want, want] and hits(main, 6)[3:] == [at] * 3
    assert rows(h, 3) == rows(main, 3)  # the repeat's chunks: the same cuts


def test_a_budget_cut_just_below_the_fork_takes_it_at_the_chunk_end() -> None:
    """A 97-token budget and a 200-token prompt: its first chunk is cut on the grid at 96, and the fork (100) lies less
    than G past that cut, where the next chunk could place it only at its own start. The cut takes it as an
    end-of-chunk checkpoint, once: the next chunk passes it over, and the repeats after it resume at 96."""
    h = run(family(100, 100), grid=16, max_tokens=97, max_num_seqs=1)
    assert forks(h) == [(3, 96, False)] and taken(h).get("fork") == 1
    assert rows(h, 3)[0] == (0, 96) and hits(h, 6) == [0, 0, 96, 0, 96, 96]


@pytest.mark.parametrize("n_suffix, grid", [(1, 4), (4, 16)], ids=["at-the-last-token", "same-grid-point"])
def test_a_fork_where_the_prompt_ends_keeps_the_prefill_label(n_suffix: int, grid: int) -> None:
    """The repeat's fork lies at its last prompt token (101-token prompts), or on the same grid point as that token
    (104-token prompts, a 16-token grid: both at 96). Its end-of-prefill checkpoint is taken there as on main, labelled
    "prefill"; the fork adds nothing, and every plan is main's."""
    h, main = (run(family(100, n_suffix), grid=grid, fork=f) for f in (True, False))
    assert not forks(h) and taken(h) == taken(main) and h.plans == main.plans and h.events == main.events
    assert ("prefill", 100 // grid * grid, False) in ckpts(h, 3)


def test_under_bf16_a_repeat_from_a_precise_hint_checkpoints_the_fp8_fork() -> None:
    """`fp8_cold_prefill: bf16`: cold prompts are computed in PRECISE rows into the precise namespace, and a request
    with a hit continues in FP8 rows into the FP8 one. Three prompts with a hint at 36 share 100 tokens: the first runs
    cold (its hint's checkpoint is precise), the second resumes at the hint and continues in FP8, taking the branch
    checkpoint at 100 there, and the third resumes at 100: the shared prefix forks at 100 in the FP8 tree. After the
    eviction (the hint's checkpoint kept), a repeat of the first resumes at the precise hint and computes [36, 110) in
    FP8 rows; its fork's checkpoint goes into the FP8 namespace, and the next repeats resume there."""
    specs = family(100, 10, hints=[36])
    keep = lambda n: CHECKPOINT_SOURCES[n.ckpt_src] == "hint"  # noqa: E731
    h, main = (run(specs, precise="bf16", keep=keep, fork=f) for f in (True, False))
    assert forks(h) == [(3, 100, False)]
    assert hits(h, 6) == [0, 36, 100, 36, 100, 100] and hits(main, 6) == [0, 36, 100, 36, 36, 36]


def test_a_fork_only_the_precise_tree_holds_is_checkpointed_where_the_request_computes() -> None:
    """`fp8_cold_prefill: bf16`: A and B share 100 tokens and run cold, in PRECISE rows, and D shares their first 50
    and marks a hint at 36 (a precise checkpoint). Each one's decode continues in FP8 rows, whose insert adopts the
    precise copy: the FP8 tree holds every finished path, so both trees fork at 100. Then the FP8 copies of B's and
    D's branches go (page eviction takes FP8 and precise nodes apart) and every checkpoint but the hint: only the
    precise tree forks at 100. A repeat of A resumes at the precise hint and computes [36, 110) in FP8 rows: the fork
    it passes is the precise tree's (`max(m.fork, pm.fork)`), and its checkpoint goes into the FP8 namespace, where it
    computes; a repeat of B resumes there, deeper than the precise hint. The FP8 tree's own fork would be none."""
    a, b = shared(100, 10, 0), shared(100, 10, 1)
    d = stem(0, 50) + [(j * 13 + 7) % 997 for j in range(60)]
    specs = [Spec(rid=0, prompt_len=0, prompt=a, max_tokens=3, seed=2100, arrive=0),
             Spec(rid=1, prompt_len=0, prompt=b, max_tokens=3, seed=2101, arrive=20),
             Spec(rid=2, prompt_len=0, prompt=d, max_tokens=3, seed=2102, arrive=40, hints=[36]),
             Spec(rid=3, prompt_len=0, prompt=a, max_tokens=3, seed=2103, arrive=EVICT + 20),
             Spec(rid=4, prompt_len=0, prompt=b, max_tokens=3, seed=2104, arrive=EVICT + 40)]
    keep = lambda n: CHECKPOINT_SOURCES[n.ckpt_src] == "hint"  # noqa: E731

    def prune_fp8(h: Harness) -> None:  # the FP8 tree keeps A's path only
        if h.turn != EVICT:
            return
        cache, node, pos = h.sched.cache, h.sched.cache.roots[None], 0
        while node is not None and pos < len(a):
            on = None
            for child in list(node.children.values()):
                if int(child.key[0]) == a[pos]:
                    on = child
                else:
                    cache.remove_subtree(child)
            node, pos = on, on.end if on is not None else pos

    h, main = (run(specs, precise="bf16", keep=keep, fork=f, hook=prune_fp8) for f in (True, False))
    assert ("branch", 100, True) in ckpts(h, 1)  # the precise tree's branch point, before the eviction
    assert forks(h) == [(3, 100, False)]
    assert hits(h, 5) == [0, 0, 0, 36, 100] and hits(main, 5) == [0, 0, 0, 36, 36]


@pytest.mark.parametrize("hint, fork_ckpt", [(97, False), (96, True)], ids=["within-a-grid", "a-grid-below"])
def test_a_checkpoint_less_than_a_grid_below_the_fork_covers_it(hint: int, fork_ckpt: bool) -> None:
    """`fp8_cold_prefill: reuse` (a 4-token grid): A marks a hint at 97 or 96, an FP8 checkpoint on the shared prefix
    below the fork (100); B resumes there; a repeat of A resumes at A's end of prefill, which then has served a resume.
    After the eviction of every checkpoint at 100, a repeat of A without the hint refines A's end of prefill: its hit
    is its precise start (0), below the hint's FP8 checkpoint. At 97 (less than a grid below the fork) that checkpoint
    covers the fork, so the refiner takes none; at 96 (a grid below) it takes the fork's, in its PRECISE rows."""
    a = shared(100, 10, 0)
    specs = [Spec(rid=0, prompt_len=0, prompt=a, max_tokens=3, seed=2200, arrive=0, hints=[hint]),
             Spec(rid=1, prompt_len=0, prompt=shared(100, 10, 1), max_tokens=3, seed=2201, arrive=20),
             Spec(rid=2, prompt_len=0, prompt=a, max_tokens=3, seed=2202, arrive=40),
             Spec(rid=3, prompt_len=0, prompt=a, max_tokens=3, seed=2203, arrive=EVICT + 20)]
    keep = lambda n: n.end != 100  # noqa: E731
    h, main = (run(specs, precise="reuse", keep=keep, fork=f) for f in (True, False))
    assert hits(h, 4)[1] == hint and h.sched.refines == main.sched.refines == 1
    assert forks(h) == ([(3, 100, True)] if fork_ckpt else [])
    assert fork_ckpt or (h.plans == main.plans and h.events == main.events)


@pytest.mark.parametrize("pruned", [True, False], ids=["other-paths-evicted", "fork-kept"])
def test_a_fork_checkpoint_is_demoted_once_the_tree_no_longer_forks_there(pruned: bool) -> None:
    """A fork checkpoint is the request's own, as a branch checkpoint is (architecture.md, "Eviction"): after the
    eviction, a repeat of A takes the fork's checkpoint at 100; while it decodes, page eviction takes the other
    prompts' paths below the fork (`pruned`), so the tree no longer forks at 100, and the repeat's finish checkpoint
    demotes it. With the other paths kept, the tree forks there and the fork's checkpoint stays live."""
    def prune(h: Harness) -> None:
        r = h.sched.reqs.get(3)
        if pruned and h.fork_nodes and r is not None and not h.results[3].finish and not getattr(h, "pruned", False):
            h.pruned = True
            h.sched.cache.evict_pages(1 << 30)  # every unlocked leaf: the other prompts' paths below the fork
            assert len(h.fork_nodes[0].children) == 1

    h = run(family(100, 10)[:4], hook=prune)
    assert forks(h) == [(3, 100, False)] and getattr(h, "pruned", False) == pruned
    assert (h.fork_nodes[0] in h.demoted) == pruned


def test_a_refiners_fork_below_its_refine_goes_into_the_precise_copy() -> None:
    """`fp8_cold_prefill: reuse`: a repeat resumes from the first prompt's end-of-prefill checkpoint (108), which then
    has served a resume. The fork's checkpoint (100) is evicted, the rest kept. The next repeat refines 108: its PRECISE
    rows [0, 108) take the fork's checkpoint at 100 in the precise namespace, and a new sibling resumes there."""
    a, b, c = (shared(100, 10, i) for i in range(3))
    specs = [Spec(rid=i, prompt_len=0, prompt=p, max_tokens=3, seed=2000 + i, arrive=t)
             for i, (p, t) in enumerate([(a, 0), (b, 20), (a, 40), (a, EVICT + 20), (c, EVICT + 40)])]
    keep = lambda n: n.end != 100  # noqa: E731
    h, main = (run(specs, precise="reuse", keep=keep, fork=f) for f in (True, False))
    assert forks(h) == [(3, 100, True)] and taken(h)["refine"] == taken(main)["refine"] == 1
    assert ("refine", 108, True) in ckpts(h, 3)
    assert hits(h, 5) == [0, 0, 108, 0, 100] and hits(main, 5) == [0, 0, 108, 0, 0]


def test_a_fork_at_the_refine_is_the_refines_checkpoint() -> None:
    """`fp8_cold_prefill: reuse`: the shared prefix's branch checkpoint (100) has served a resume and is kept, every
    other one evicted. A repeat resumes there and refines it: its fork is its refine, which keeps the "refine" label;
    the fork adds nothing, and every plan is main's."""
    keep = lambda n: n.end == 100  # noqa: E731
    h, main = (run(family(100, 10), precise="reuse", keep=keep, fork=f) for f in (True, False))
    assert not forks(h) and ("refine", 100, True) in ckpts(h, 3)
    assert h.plans == main.plans and h.events == main.events


def test_a_refiner_adds_nothing_at_a_fork_whose_fp8_checkpoint_is_live() -> None:
    """`fp8_cold_prefill: reuse`: A and B share 40 tokens (B's branch checkpoint at 40, in the FP8 namespace, stays
    live); A2 extends A and resumes at A's end (60); D extends A otherwise and refines 60, so its hit is its precise
    start, 0, below the fork. The fork already holds a checkpoint (the FP8 one at 40, which D's hit passes over): D's
    targets are main's, and a new sibling resumes from that FP8 checkpoint as on main."""
    a = shared(40, 20, 0)
    a2, d = (a + [(j * k + 3) % 997 for j in range(8)] for k in (7, 11))
    prompts = [a, shared(40, 20, 1), a2, d, shared(40, 20, 3)]
    specs = [Spec(rid=i, prompt_len=0, prompt=p, max_tokens=1, seed=5000 + i, arrive=20 * i)
             for i, p in enumerate(prompts)]
    kw = dict(precise="reuse", checkpoint_slots=16, max_tokens=128, evict=-1)
    h, main = (run(specs, fork=f, **kw) for f in (True, False))
    assert h.sched.refines == 1 and not forks(h) and h.plans == main.plans and h.events == main.events
    assert ("branch", 40, False) in ckpts(h, 1) and hits(h, 5) == [0, 0, 60, 0, 40]


@pytest.mark.parametrize("invariant", [True, False], ids=["invariant", "plain"])
def test_a_hint_after_the_fork_keeps_its_place(invariant: bool) -> None:
    """Each prompt marks a hint at 106, in its own suffix after the fork (off the 16-token grid). Without batch
    invariance the repeat's chunk ends exactly at the hint as without the fork, and the fork takes its checkpoint
    inside that chunk, on its grid (96). With it the hint cuts nothing and its checkpoint lies on the grid below it,
    96, where the fork lies too: the hint takes that placement, so the fork adds nothing, and the second prompt already
    resumes there (the prompts share 100 tokens)."""
    kw = dict(grid=16, page_size=16, num_pages=128, batch_invariant=invariant)
    h, main = (run(family(100, 10, hints=[106]), fork=f, **kw) for f in (True, False))
    assert rows(h, 3) == rows(main, 3) and hits(h, 6)[3:] == [0, 96, 96]
    if invariant:
        assert not forks(h) and ("hint", 96, False) in ckpts(h, 3) and rows(h, 3) == [(0, 110)]
        assert hits(h, 6) == hits(main, 6) == [0, 96, 96, 0, 96, 96]
    else:
        assert forks(h) == [(3, 96, False)] and ("hint", 106, False) in ckpts(h, 3) and rows(h, 3)[0] == (0, 106)


def test_two_forks_on_one_path_take_only_the_deeper() -> None:
    """Prompts X0-X2 share 100 tokens, Y0-Y1 share their first 48 with the Xs: the path forks at 48 and at 100. After
    the eviction, a repeat of X0 passes both forks and takes the deeper one only (100), so X1's repeat resumes there
    (main: at the Y family's 48 at most); a new prompt of the Y family finds no checkpoint at 48 (the limit: one fork
    per admission) and takes its own branch checkpoint there, from which the next Y prompts resume."""
    xs = [shared(100, 10, i) for i in range(3)]
    ys = [stem(0, 48) + [(i * 11 + j * 5 + 3) % 997 for j in range(62)] for i in range(4)]
    order = [xs[0], xs[1], xs[2], ys[0], ys[1], xs[0], ys[2], xs[1], ys[3], ys[0]]
    specs = [Spec(rid=i, prompt_len=0, prompt=p, max_tokens=3, seed=3000 + i, arrive=20 * i + (EVICT if i >= 5 else 0))
             for i, p in enumerate(order)]
    h, main = (run(specs, fork=f) for f in (True, False))
    assert forks(h) == [(5, 100, False)]
    assert hits(h, 10)[5:] == [0, 0, 100, 48, 48] and hits(main, 10)[5:] == [0, 0, 48, 48, 48]


def test_with_no_checkpoint_slot_to_spare_the_fork_is_skipped_and_nothing_else_changes() -> None:
    """One checkpoint slot: each repeat's end-of-prefill checkpoint takes it, and its fork target, placed after it,
    finds none (the slot holds this plan's write): skipped, counted, and every plan is main's."""
    h, main = (run(family(100, 10), checkpoint_slots=1, fork=f) for f in (True, False))
    assert not forks(h) and h.plans == main.plans and h.events == main.events
    assert h.sched.ckpts_skipped - main.sched.ckpts_skipped == 3


def families(seed: int) -> list[Spec]:
    """Random families of prompts (repeats, near-repeats, new siblings of a few shared prefixes), arriving at random."""
    rng = random.Random(seed)
    prefixes = [stem(40 + k, rng.randrange(20, 120)) for k in range(rng.randrange(1, 4))]
    made: list[list[int]] = []
    specs = []
    for i in range(rng.randrange(10, 24)):
        if made and rng.random() < 0.5:
            p = list(rng.choice(made))
            cut = rng.randrange(len(p) // 2, len(p) + 1)
            p = p[:cut] + [rng.randrange(997) for _ in range(len(p) - cut)]
        else:
            p = rng.choice(prefixes) + [rng.randrange(997) for _ in range(rng.randrange(5, 60))]
        made.append(p)
        specs.append(Spec(rid=i, prompt_len=0, prompt=p, max_tokens=rng.randrange(1, 6), seed=4000 + i,
                          arrive=rng.randrange(0, 2 * EVICT)))
    return specs


@pytest.mark.parametrize("window", [True, False], ids=["window", "hybrid"])
@pytest.mark.parametrize("seed", range(12))
def test_a_fork_adds_one_checkpoint_at_most_and_changes_nothing_else(window: bool, seed: int) -> None:
    """Random families of prompts at up to three in flight, every checkpoint evicted once mid-run with the KV kept,
    pools with room for every entry (no pressure evicts anything else). Each admission takes at most one fork
    checkpoint. Against main (the same run without the fork's target), every admission is the same, in order, up to
    the first whose hit differs, and every step before it attaches main's checkpoints (by namespace and position:
    another request of the step may take one as its fork's) and fork ones only; that hit is deeper, at a fork
    checkpoint taken before it. No request's hit is shallower than main's."""
    at = random.Random(seed).randrange(EVICT // 2, EVICT * 3 // 2)
    kw = dict(window=window, max_num_seqs=3, idle=False, evict=at, num_pages=4096,
              **({} if window else {"checkpoint_slots": 1024}))
    specs = families(seed)
    h, main = (run(specs, fork=f, **kw) for f in (True, False))
    assert h.evicted == main.evicted == (0, 0)
    assert all(x >= y for x, y in zip(hits(h, len(specs)), hits(main, len(specs))))
    assert max(h.forks_by_aid.values(), default=0) <= 1
    mine, theirs = ([e for e in x.events if e[0] == "admit"] for x in (h, main))
    k = next((i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y), None)
    until = min(mine[k][1], theirs[k][1]) if k is not None else 1 << 62
    for st in sorted({e[1] for e in h.events + main.events if e[1] < until}):
        a, b = (Counter((e[5], e[4]) for e in x.events if e[0] == "ckpt" and e[1] == st) for x in (h, main))
        extra = Counter((e[5], e[4]) for e in h.events if e[0] == "ckpt" and e[1] == st and e[3] == "fork")
        assert not b - a and not a - b - extra, (st, a, b)
    if k is None:
        assert len(mine) == len(theirs)
        return
    _, _, rid, low = theirs[k]
    st, deeper = next((e[1], e[3]) for e in mine[k:] if e[2] == rid)
    assert deeper > low and any(e[0] == "ckpt" and e[3] == "fork" and e[4] == deeper and e[1] < st for e in h.events)


@pytest.mark.parametrize("window", [True, False], ids=["window", "hybrid"])
def test_under_pressure_a_fork_still_adds_one_checkpoint_at_most(window: bool) -> None:
    """The same workloads on small pools (eight checkpoint slots; window mode: the arena's startup bound, room for one
    request of the context), where page or slot pressure evicts entries in most of them: each admission still takes at
    most one fork checkpoint, and every harness check holds. (A checkpoint more in a full pool moves the next evictions
    earlier, so a later hit can come out shallower or deeper than main's: the cost that docs/architecture.md's
    "Checkpoints" accepts.)"""
    pressed = 0
    for seed in range(12):
        at = random.Random(seed).randrange(EVICT // 2, EVICT * 3 // 2)
        kw = {"num_pages": arena_bound(16, 4, 20, 256, 512)} if window else {}
        h = run(families(seed), window=window, max_num_seqs=3, idle=False, evict=at, **kw)
        assert max(h.forks_by_aid.values(), default=0) <= 1, seed
        pressed += h.evicted != (0, 0)
    assert pressed >= 6, pressed
