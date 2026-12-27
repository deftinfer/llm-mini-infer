"""The MTP tests' end token, prompts and draft spy, the record and check of the drafts on several slots, and a runner's
steps without masks fused, shared by the Qwen and Gemma runners' tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from llm_mini_infer.runner.cuda import core

EOS = 511


def seq(n: int, salt: int = 0) -> list[int]:
    return [(i * 53 + 7 + salt * 131) % 500 for i in range(n)]


def draft_positions_spy(runner, k: int) -> list[tuple[list[int], list[int]]]:
    """Wrap a CUDA runner's `_sample` (CPU) to record, for each draft call, the positions the sampler keys (`qpos` + 1)
    and the positions those drafts fill: draft j of a step (j = 0 .. k − 1) fills `seq_len + 1 + j` of its slot, where
    `seq_len` (read when it is drafted, after the step's advance) is the bonus's position. Returns the record."""
    seen: list[tuple[list[int], list[int]]] = []
    orig = runner._sample
    calls = {"n": 0}

    def spy(hidden, qpos, slots, out, status, pending, splan, draft=False, mask=None, **kw):
        if draft:
            j = calls["n"] % k
            calls["n"] += 1
            fill = (runner.tables.seq_len.index_select(0, slots) + 1 + j).tolist()
            seen.append(((qpos + 1).tolist(), fill))
        return orig(hidden, qpos, slots, out, status, pending, splan, draft=draft, mask=mask, **kw)

    runner._sample = spy
    return seen


# Five requests on three slots (`Slots`): two wait, then take the slots the first to finish free, beside verify rows
MANY_SLOTS = [(seq(13, 7), 6), (seq(29, 2), 14), (seq(4, 3), 9), (seq(40, 4), 12), (seq(21, 5), 8)]


@dataclass
class SlotState:
    """One slot's state after a step: its request, seq_len, pending token and drafts; whether the slot had a sample
    row in that step (its drafts are that step's), whether the step held explicit rows, and how many drafts the slot's
    verify row accepted in it (−1: no verify row)."""

    rid: int
    slot: int
    at: int
    pending: int
    drafts: list[int]
    step: int
    sampled: bool
    explicit: bool
    accepted: int


class Slots:
    """Every live slot's state after each engine turn (`Run.after_step`), one record per (request, position). A slot
    without a row in a step repeats its state, and its drafts must not change: no other row may write them. With
    `oracle` (a reference run's outputs), the oracle's drafts are written after the record, so the record holds the
    drafter's own. A spy on `Scheduler.process` keeps the drafts the scheduler took for each step's sample rows (its
    copy, `Scheduler.drafts`, which the grammar masks walk). `r`: either family's engine driver (`gemma_mtp.Run`,
    `qwen_mtp.Run`)."""

    def __init__(self, r: Any, oracle: dict[int, list[int]] | None = None, rng: np.random.Generator | None = None):
        self.r, self.oracle, self.rng = r, oracle, rng
        self.states: list[SlotState] = []
        self.host: dict[tuple[int, int], list[int]] = {}  # (step, slot) -> the drafts process took
        self._seen: set[tuple[int, int]] = set()
        self._last: dict[int, tuple[int, int, int]] = {}  # slot -> (rid, at, step) of its last record
        self._held: dict[int, list[int]] = {}  # slot -> its drafts when the last turn ended, the oracle's included
        process = r.sched.process

        def spy(inf, tokens, n_out, gpu_busy_ns, status=None, drafts=None, *a, **kw):
            if drafts is not None:
                for i in np.flatnonzero(inf.sample).tolist():
                    self.host[(inf.step_id, int(inf.slots[i]))] = np.asarray(drafts)[i].tolist()
            return process(inf, tokens, n_out, gpu_busy_ns, status, drafts, *a, **kw)

        r.sched.process = spy
        r.after_step = self.record

    def record(self) -> None:
        r, tb = self.r, self.r.r.tables
        inf = r.sched._last_inf
        for slot in range(1, len(r.sched.slot_req)):
            req = r.sched.slot_req[slot]
            if req is None:
                continue
            at, pending, drafts = int(tb.seq_len[slot]), int(tb.pending[slot]), tb.drafts[slot].tolist()
            rows = np.flatnonzero(inf.slots == slot) if inf is not None else []
            i = int(rows[0]) if len(rows) else -1
            last = self._last.get(slot)
            accepted = at - last[1] - 1 if i >= 0 and inf.device[i] and last is not None and last[0] == req.rid \
                and last[2] != inf.step_id else -1
            if last is not None and last[0] == req.rid and (i < 0 or last[2] == inf.step_id):  # no row since
                assert drafts == self._held[slot], (req.rid, slot, at, drafts, self._held[slot])
            self._last[slot] = (req.rid, at, inf.step_id if inf is not None else -1)
            if at < len(r.prompts[req.rid]) or (req.rid, at) in self._seen:
                continue
            self._seen.add((req.rid, at))
            self.states.append(SlotState(req.rid, slot, at, pending, drafts, inf.step_id,
                                         i >= 0 and bool(inf.sample[i]), not bool(inf.device.all()), accepted))
        if self.oracle is not None:
            r._oracle(self.oracle, self.rng)
        self._held = {slot: tb.drafts[slot].tolist() for slot in self._last}


def check_records(rec: Slots, chain: Callable[[SlotState, list[int]], int], per_request: int = 2,
                  oracle: bool = False) -> dict[str, int]:
    """Check every recorded chain against a reference. `chain(state, full)` asserts it and returns how many drafts it
    compared (`full`: the request's prompt and reply; `full[at]` is the pending token). The scheduler's copy of a step's
    drafts must equal the device table's.

    Then assert what the multi-slot tests cover. A chain counts if its slot had a sample row in the step recorded and
    `chain` compared a draft. The counts must include chains on at least three slots after one step, on a slot after
    another request used it, after a step with explicit rows, and (`oracle`) on two slots after a step in which the slot
    accepted a draft; at least `per_request` chains for each request. Returns the counts. Two of them are for the caller
    to assert: `verify`, the most slots with a chain from a verify row after one step, and `mixed`, the steps after
    which an explicit row's slot and a verify row's slot both have a chain."""
    r, k = rec.r, rec.r.k
    holders: dict[int, list[int]] = {}  # slot -> its requests in order
    for s in rec.states:
        if not holders.setdefault(s.slot, []) or holders[s.slot][-1] != s.rid:
            holders[s.slot].append(s.rid)
    per_step: dict[int, dict[int, bool]] = {}  # step -> its slots with a chain, and whether by a verify row
    reused: set[int] = set()
    accepted: set[int] = set()
    explicit = checked = 0
    per_rid = dict.fromkeys(r.prompts, 0)
    for s in rec.states:
        full = r.prompts[s.rid] + r.out[s.rid]
        assert s.at < len(full) and full[s.at] == s.pending and len(s.drafts) == k, s
        compared = chain(s, full)
        if s.sampled:
            assert rec.host[(s.step, s.slot)] == s.drafts, (s, rec.host[(s.step, s.slot)])
        if not s.sampled or not compared:
            continue
        checked += 1
        per_rid[s.rid] += 1
        per_step.setdefault(s.step, {})[s.slot] = s.accepted >= 0
        if holders[s.slot].index(s.rid) > 0:
            reused.add(s.slot)
        explicit += s.explicit
        if s.accepted > 0:
            accepted.add(s.slot)
    cover = dict(checked=checked, widest=max(map(len, per_step.values()), default=0), reused=len(reused),
                 explicit=explicit, accepted_slots=len(accepted), fewest=min(per_rid.values()),
                 verify=max((sum(v.values()) for v in per_step.values()), default=0),
                 mixed=sum(len(set(v.values())) == 2 for v in per_step.values()))
    assert cover["widest"] >= 3 and cover["reused"] >= 1 and cover["explicit"] >= 1, cover
    assert cover["fewest"] >= per_request, (cover, per_rid)
    if oracle:
        assert cover["accepted_slots"] >= 2, cover
    return cover


def fused_unmasked(runner) -> None:
    """Run a CUDA runner's steps without grammar masks fused, as a runner with them ran those before every step split:
    while it launches a step, `split_step`, where `runner.cuda.core` looks it up, splits on masks alone (a test's rule,
    no setting; eager steps only, as its graphs are split). The split steps' tests compare against it."""
    rule, launch = core.split_step, runner.launch_forward

    def fused(plan, *a, **kw):
        core.split_step = lambda n_masks, n_rows, grammar: n_masks > 0
        try:
            return launch(plan, *a, **kw)
        finally:
            core.split_step = rule

    runner.launch_forward = fused
