"""The draft overrides' fuzz suite (`fuzz_campaign`'s `draft_overrides`; tests/structured/test_fill_masks.py draws its
workloads): a structured workload under MTP run with the draft overrides off and on through the fake runner, which
stages the table but never applies an override, so the suite checks the scheduler's learning and staging: plans and
outputs unchanged, staged contexts, classified masks and every live key's history; with a small table (the workload's
`table`: its slots and the steps after which a key ages), also its refusals and ageing, and the table's own
invariants."""

from __future__ import annotations

from collections import Counter

import numpy as np

from llm_mini_infer.runner.fake import unpack_mask
from llm_mini_infer.sched import forced_table as ft
from llm_mini_infer.sched.scheduler import Inflight

from .fuzzing import event
from .harness import Harness
from .workloads import VOCAB as WVOCAB


def staging_checks(h, seen: Counter) -> None:
    """With the draft overrides on, every `fill_masks` of `h`'s scheduler: each staged row's context is its reply's last
    CONTEXT tokens through the pending one (START before the reply; the fake's reply, `Harness.expected`, is known in
    advance); each classified mask allowed one token exactly where the scheduler says so (its bits counted here); a row
    that left or whose grammar terminated teaches nothing. Every key the table makes live was seen only at masks of one
    token, with one token."""
    sc = h.sched
    fill, observe = sc.fill_masks, sc.ftable.observe
    history: dict[int, set[tuple[int, bool]]] = {}

    def checked(inf: Inflight, buf: np.ndarray, ob=None) -> int:
        n = fill(inf, buf, ob)
        k = sc._v(inf) if sc.k else 0
        off = 0
        for mi, r in enumerate(inf.masked.tolist()):
            slot = int(inf.slots[r])
            width = 1 + k if k and inf.device[r] else 1
            req = sc.slot_req[slot]
            alive = req is not None and sc.aid[slot] == inf.aids[r] and req.matcher is not None
            if not alive:
                assert inf.ov_gid[mi] == 0 and inf.ov_read[mi] == 0
            elif ob.ctx[slot, ft.CONTEXT]:
                exp = h.expected(h.specs[req.rid])
                q = int(sc.n_out[slot])
                assert ob.ctx[slot, :ft.CONTEXT].tolist() == ([ft.START] * ft.CONTEXT + exp[:q])[-ft.CONTEXT:]
                seen["staged"] += 1
            for j in range(int(inf.ov_read[mi])):
                one = int(unpack_mask(buf[off + j], h.vocab).sum()) == 1
                assert bool(inf.ov_single[mi, j]) == one, (inf.step_id, mi, j)
                seen["forced" if one else "choice"] += 1
            off += width
        assert off == n
        return n

    def recorded(keys: np.ndarray, tok: np.ndarray, forced: np.ndarray, step: int) -> None:
        for kk, t, f in zip(keys.tolist(), tok.tolist(), forced.tolist()):
            history.setdefault(kk, set()).add((t, f))
        observe(keys, tok, forced, step)

    sc.fill_masks, sc.ftable.observe = checked, recorded
    h.history = history


def run_override_workload(w: dict) -> None:
    w = dict(w)
    table = w.pop("table", None)
    off = Harness(vocab=WVOCAB, **w)
    off.run(check_every_turn=True)
    on = Harness(vocab=WVOCAB, **w, draft_overrides=True)
    if table:
        on.sched.ftable = ft.ForcedTable(capacity=table[0], age=table[1])
    seen: Counter = Counter()
    staging_checks(on, seen)
    on.run(check_every_turn=True)
    on.check(failed_ok=True)
    assert on.plans == off.plans
    assert {r: (x.tokens, x.finish) for r, x in on.results.items()} == \
        {r: (x.tokens, x.finish) for r, x in off.results.items()}
    t = on.sched.ftable
    for key, (tok, _) in t.live.items():
        assert on.history[key] == {(tok, True)}, on.history[key]
    for key, hist in on.history.items():
        if len({x for x, _ in hist}) > 1 or not all(f for _, f in hist):
            assert key not in t.live
    live, refused, dead = t.live.keys(), t.refused.keys(), t.dead.keys()
    assert not (live & refused) and not (live & dead) and not (refused & dead)
    assert sum(1 for k in t.keys if k) == len(live)
    for key, (_, slot) in t.live.items():  # in its slot, within its probe window
        assert t.keys[slot] == key and (slot - ft.base_slot(key, t.capacity)) % t.capacity < ft.PROBES
    for case in ("staged", "forced", "choice"):
        if seen[case]:
            event(f"draft overrides: {case}")
    if t.live:
        event("draft overrides: live keys")
    if t.killed:
        event("draft overrides: a key killed")
    if t.full:
        event("draft overrides: a key refused")
    if t.aged:
        event("draft overrides: a key aged")
