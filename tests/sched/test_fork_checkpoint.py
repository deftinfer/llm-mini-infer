"""The checkpoint at a shared prefix's fork comes back after the cache evicted its checkpoints but kept its KV: a
prefill's checkpoint targets include the deepest fork on its path (`Scheduler._targets`, source "fork"), placed on its
chunk's grid like the other branch point, after the chunk's other targets."""

from __future__ import annotations

import random
from collections import Counter

import pytest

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
    ("ckpt", step, rid, source, position), in order; `forks_by_aid`: the fork checkpoints of each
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


    def logged_attach(node, slot, st, aid, source):
        rid = next((r.rid for r in s.slot_req if r is not None and int(s.aid[r.slot]) == aid), None)
        h.events.append(("ckpt", st, rid, source, node.end))
        h.forks_by_aid[aid] += source == "fork"
        if source == "fork":
            h.fork_nodes.append(node)
        return attach(node, slot, st, aid, source)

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


def forks(h: Harness) -> list[tuple[int, int]]:
    """The fork checkpoints taken: (rid, position)."""
    return [(e[2], e[4]) for e in h.events if e[0] == "ckpt" and e[3] == "fork"]


def ckpts(h: Harness, rid: int) -> list[tuple[str, int]]:
    return [(e[3], e[4]) for e in h.events if e[0] == "ckpt" and e[2] == rid]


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
    assert forks(h) == [(3, 100)] and served(h).get("fork") == 2
    assert hits(run(family(100, 10, keep), window=window, fork=False), 6) == [0, 0, 100, 0, 0, 0]


@pytest.mark.parametrize("window", [True, False], ids=["window", "hybrid"])
def test_the_fork_window_lies_far_below_its_chunks_end(window: bool) -> None:
    """A 200-token suffix after the fork: the first repeat's one chunk (a 512-token budget) takes the fork's checkpoint
    200 positions below its end (a window from pages it still holds), and the next repeats resume there."""
    h = run(family(100, 200), window=window, max_model_len=512, max_tokens=512,
            **({} if window else {"num_pages": 512}))
    assert rows(h, 3)[0] == (0, 300)
    assert hits(h, 6) == [0, 0, 100, 0, 100, 100] and forks(h) == [(3, 100)]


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
    assert forks(h) == [(3, want)] and (want - at) % 16 == 0 and 100 - want < 16
    assert hits(h, 6) == [0, at, want, at, want, want] and hits(main, 6)[3:] == [at] * 3
    assert rows(h, 3) == rows(main, 3)  # the repeat's chunks: the same cuts


def test_a_budget_cut_just_below_the_fork_takes_it_at_the_chunk_end() -> None:
    """A 97-token budget and a 200-token prompt: its first chunk is cut on the grid at 96, and the fork (100) lies less
    than G past that cut, where the next chunk could place it only at its own start. The cut takes it as an
    end-of-chunk checkpoint, once: the next chunk passes it over, and the repeats after it resume at 96."""
    h = run(family(100, 100), grid=16, max_tokens=97, max_num_seqs=1)
    assert forks(h) == [(3, 96)] and taken(h).get("fork") == 1
    assert rows(h, 3)[0] == (0, 96) and hits(h, 6) == [0, 0, 96, 0, 96, 96]


@pytest.mark.parametrize("n_suffix, grid", [(1, 4), (4, 16)], ids=["at-the-last-token", "same-grid-point"])
def test_a_fork_where_the_prompt_ends_keeps_the_prefill_label(n_suffix: int, grid: int) -> None:
    """The repeat's fork lies at its last prompt token (101-token prompts), or on the same grid point as that token
    (104-token prompts, a 16-token grid: both at 96). Its end-of-prefill checkpoint is taken there as on main, labelled
    "prefill"; the fork adds nothing, and every plan is main's."""
    h, main = (run(family(100, n_suffix), grid=grid, fork=f) for f in (True, False))
    assert not forks(h) and taken(h) == taken(main) and h.plans == main.plans and h.events == main.events
    assert ("prefill", 100 // grid * grid) in ckpts(h, 3)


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
    assert forks(h) == [(3, 100)] and getattr(h, "pruned", False) == pruned
    assert (h.fork_nodes[0] in h.demoted) == pruned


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
        assert not forks(h) and ("hint", 96) in ckpts(h, 3) and rows(h, 3) == [(0, 110)]
        assert hits(h, 6) == hits(main, 6) == [0, 96, 96, 0, 96, 96]
    else:
        assert forks(h) == [(3, 96)] and ("hint", 106) in ckpts(h, 3) and rows(h, 3)[0] == (0, 106)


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
    assert forks(h) == [(5, 100)]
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
    the first whose hit differs, and every step before it attaches main's checkpoints (by position: another request of
    the step may take one as its fork's) and fork ones only; that hit is deeper, at a fork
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
        a, b = (Counter(e[4] for e in x.events if e[0] == "ckpt" and e[1] == st) for x in (h, main))
        extra = Counter(e[4] for e in h.events if e[0] == "ckpt" and e[1] == st and e[3] == "fork")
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
