"""The draft count of a verify step (`dev.speculative.adaptive`; architecture.md, "Speculative decoding"): which count
of the captured ones (`Capabilities.draft_counts` and k) the scheduler's next plan verifies, chosen per step from the
load and the acceptance it measured.

A count c serves a step of R decode rows with E(c) = R · (1 + s_1 + ... + s_c) tokens, where s_j is the share of
verify rows that accept at least j drafts (the batch's survival to draft j), at a device time C(R, c). Above the
step's memory floor C grows with the step's tokens, so the count that delivers the most tokens per device-ms falls as
the rows grow and as acceptance falls. When the step's token budget cannot hold every row at a count, that count runs
the rows it holds (R_c), and its rate is theirs. `DraftCounts` keeps:
- the survival: per position, the verify rows that held it and those that accepted it, both decayed at every verify
  step, over a prior of `PRIOR_ROWS` rows, and never rising with depth. A step at c says nothing of the drafts past c,
  so their evidence ages while the count runs lower and their estimate drifts back to what the positions it verifies
  imply: s_c continued at its ratio to s_(c-1) (s_1 itself at c = 1; a flat continuation where that ratio is 1),
  until a step verifies them again. A run of rejections cannot leave a position's estimate low for good (at one decode
  row a step's share is 0 or 1, and acceptance comes in runs): it rises with the positions before it. And a count the
  bucket stopped running stays near what it ran as far as the survival falls about geometrically past c, where a
  prior of every draft accepted rated it above what it ran within a few hundred steps: the bucket then left its count
  for the deeper one, measured it, and came back;
- the time: per decode row bucket (`row_bucket`), and per (v, d) a step ran at, an EMA of the device time of the steps
  whose rows were all decode rows (`observe_cost`). A step with prefill rows is not timed: it runs the graphs of the
  token bucket of its total query tokens, so its time is not the decode rows' at their count;
- per bucket (of the rows at the narrowest count) the count it runs (k at first, or the cap's) and its steps.
Each choice is a function of those and of whether the scheduler expects the plan to carry decode rows alone, the only
plans that time a count (`choose`). A count without two measured steps in its rows' bucket is due a probe every
`EXPLORE_EVERY` of the bucket's steps (the nearest, never the bucket's own count, which its other steps time), and the
probe waits for the bucket's next plan expected to be decode-only; a bucket with no decode-only step keeps its count.
Every `REFRESH_EVERY` steps the bucket runs k once, whatever the plan (the positions its count does not verify), and one
neighbour of its count (their times), which waits like a probe. Otherwise, in the buckets below `TIE_BUCKET`, it leaves
its count only for one whose tokens per device-ms beat its own by `HYSTERESIS`. From that bucket on it runs the lowest
count whose rate, raised by the hysteresis, reaches the best's: it leaves its count for a lower one within the
hysteresis of the best, and for a deeper one only when the best beats its own by `RAISE_MARGIN` times the hysteresis.
Both lean towards the lower count because a step's share accepting each draft falls as its count rises (a lower count
makes more of its steps where drafts are easy), by a few percent between neighbouring counts: the survival measured at
one count underrates a lower one, and the positions past the count, last measured on a refresh step at it, overrate a
deeper one. A lower count also adds fewer tokens to a plan with prefill rows, whose token bucket it can only keep or
lower. A count above what the rows hold makes a raise (the scheduler verifies what they hold and drafts k, `raised`), so
the bucket's next plan expected to be decode-only runs that count again, now held, and measures it (a row that sat out
the raise still holds less, and makes the follow a raise too: then the next such plan, `MAX_FOLLOWS`). While a follow
waits, the bucket's plans draft k (`holds`), so that a plan with prefill rows that drafts its count
(`Capabilities.mixed_draft_counts`) does not leave its rows short of the follow's count; a follow waits for at most
`FOLLOW_WAIT` of the bucket's plans. k's refresh, for the positions past the count (any verify step measures them), is
followed on the bucket's next plan, whatever it holds. So a probe above the count runs two steps, the raise and the
count; a probe below it runs two too, the count and the raise back (its rows then hold the probe's count). A plan the
scheduler expects to carry prefill rows may carry none (`Scheduler._expect_decode_only`): once `MAX_MISSED` of the
bucket's decode-only steps came on plans expected otherwise while a probe or a follow waited, it runs on the bucket's
next plan. Times are measured, so the schedule is not reproducible from run to run; no output token depends on it
(architecture.md, "Speculative decoding").

A cap (`cap`: rows and a count; `dev.speculative.adaptive_cap`) keeps the buckets above its rows to the counts up to
its count: such a bucket runs the deepest of them at first and at its refreshes, and probes and switches among them
alone. It covers what the decode-only times miss: a plan with prefill rows runs at the token bucket of its total
tokens, which a deeper count can cross where a shallower one does not, and where most plans carry prefill rows that
decides the count. Where that happens depends on the card and on the load's prompts, so the cap is fitted (config.py).
Raises and the plans a follow holds still draft k (a count's decode graphs are captured at d = v and d = k), as does a
plan with prefill rows on a runner without `Capabilities.mixed_draft_counts`; the survival stays shared, so the
buckets below the cap keep measuring the positions past it.
"""

from __future__ import annotations

import numpy as np

SURVIVAL_ALPHA = 0.02  # the survival counts' decay at each verify step
PRIOR_ROWS = 2.0  # the survival's prior, in rows (what the verified positions imply; `observe_accept`)
COST_ALPHA = 0.1  # the time EMA's weight of one step
HYSTERESIS = 0.03  # a switch must gain this share of tokens per device-ms (from TIE_BUCKET: module docstring)
# The row bucket (`row_bucket`: 16 holds 9 to 16 decode rows) from which a lower count within the hysteresis of the best
# is taken: below it a step's acceptance is a few rows' (at one row it comes in runs), noisier than the few percent the
# tie corrects
TIE_BUCKET = 16
# From TIE_BUCKET a deeper count takes the bucket only when it beats the bucket's count by this many hysteresis: the
# positions past the count, last measured on a refresh step at the bucket's count, overrate a deeper count as the
# survival measured at a deeper count underrates a lower one (module docstring)
RAISE_MARGIN = 2.0
# A bucket's unmeasured count is due a probe in every this many of the bucket's steps; the probe waits for a plan
# expected to be decode-only and verifies the count on two steps, one of them timed (below the bucket's count: the
# probe, then the raise back; above it: the raise, then the probe), so a count needs two probes (MIN_STEPS)
EXPLORE_EVERY = 8
REFRESH_EVERY = 256  # k and a neighbour of the bucket's count run one step each in every this many
MIN_STEPS = 2  # measured steps before a (bucket, count)'s time is trusted
# Plans that run a raised count again (`raised`): a row near its max_tokens sits out the plan after one it ran in, so
# one that sat out the raise holds less at the first follow; by the second every row has drafted k
MAX_FOLLOWS = 2
# A bucket's decode-only steps on plans the scheduler expected to carry prefill rows, while a probe or a follow waited
# for a decode-only plan: past this many the expectation is taken to be wrong there, and it runs on the next plan
MAX_MISSED = 2
# A follow's wait for a plan expected to be decode-only, in the bucket's plans (they draft k meanwhile: `holds`)
FOLLOW_WAIT = 4 * EXPLORE_EVERY


def row_bucket(rows: int) -> int:
    """The decode row bucket a step of `rows` decode rows runs in (the runners' decode graphs: 1, 2, 4, 8, 16, 24, 32,
    then every 16)."""
    for b in (1, 2, 4, 8, 16, 24, 32):
        if rows <= b:
            return b
    return -(-rows // 16) * 16


class DraftCounts:
    """The policy of the module docstring for the counts `counts` (k among them) of a drafter at most k deep, and a
    cap (`cap`: (rows, count): the buckets above `rows` decode rows run no count above `count`; None: none)."""

    def __init__(self, counts: tuple[int, ...] | list[int], k: int, cap: tuple[int, int] | None = None):
        self.k = k
        self.counts = tuple(sorted({int(c) for c in counts if 1 <= int(c) <= k} | {k}))
        if cap is not None and not (cap[0] >= 1 and (int(cap[1]) in self.counts or int(cap[1]) >= k)):
            raise ValueError(f"draft-count cap {cap}: rows of at least 1 and one of the counts {list(self.counts)}")
        self.cap = None if cap is None or int(cap[1]) >= k else (int(cap[0]), int(cap[1]))
        self._allowed: dict[int, tuple[int, ...]] = {}  # bucket -> the counts it runs (`allowed`)
        self.surv = np.ones(k, np.float64)  # s_1 .. s_k (optimistic until measured: k runs first)
        self.held_rows = np.zeros(k, np.float64)  # per position: the verify rows that held it, decayed
        self.accepted_rows = np.zeros(k, np.float64)  # ... and those that accepted it
        self._decayed_at: int | None = None  # the step whose verify rows last decayed them (`observe_accept`)
        self.cost: dict[tuple[int, int, int], list[float]] = {}  # (bucket, v, d) -> [device ms, steps]
        self.steps: dict[int, int] = {}  # bucket -> decode steps chosen
        self.current: dict[int, int] = {}  # bucket -> the count it runs
        # bucket -> (the count its next plan expected to be decode-only runs again, the follows of that raise so far:
        # `raised`, the bucket's plans it has waited, or -1: its next plan, whatever it holds)
        self.follow: dict[int, tuple[int, int, int]] = {}
        self.chosen = dict.fromkeys(self.counts, 0)  # steps planned at each count (`choose`)
        self.due: set[int] = set()  # buckets whose probe waits for a plan expected to be decode-only
        self.neighbours: dict[int, int] = {}  # bucket -> the refresh's neighbour of its count, waiting likewise
        # bucket -> its decode-only steps on plans expected to carry prefill rows while a probe or a follow waited
        self.missed: dict[int, int] = {}
        # the last choice: (bucket, count, the follows it ends, whether its follow runs on the next plan whatever it
        # holds: k's refresh)
        self._last: tuple[int, int, int, bool] | None = None
        # the probe schedule and the trust in a time (the module's constants; tests shorten them)
        self.explore_every, self.refresh_every, self.min_steps = EXPLORE_EVERY, REFRESH_EVERY, MIN_STEPS
        self.follow_wait = FOLLOW_WAIT

    def allowed(self, bucket: int) -> tuple[int, ...]:
        """The counts bucket `bucket` runs: all of them, or those up to the cap's count above its rows."""
        a = self._allowed.get(bucket)
        if a is None:
            capped = self.cap is not None and bucket > self.cap[0]
            a = self._allowed[bucket] = tuple(c for c in self.counts if not capped or c <= self.cap[1])
        return a

    def measured(self, bucket: int, c: int) -> bool:
        e = self.cost.get((bucket, c, c))
        return e is not None and e[1] >= self.min_steps

    def rate(self, rows: int, c: int) -> float:
        """Tokens per device-ms of a step of `rows` decode rows at count c (its time measured in their bucket)."""
        return rows * (1.0 + float(self.surv[:c].sum())) / self.cost[(row_bucket(rows), c, c)][0]

    def choose(self, rows: int, tokens: int | None = None, decode_only: bool = True) -> int:
        """The count for a plan with `rows` decode rows, of which a count c runs as many as `tokens` holds at 1 + c
        tokens a row (None: all of them at any count), and which the scheduler expects to carry decode rows alone
        (`decode_only`: a plan that times its count; module docstring)."""
        at = {x: rows if tokens is None else min(rows, tokens // (1 + x)) for x in self.counts}
        b = row_bucket(max(1, at[self.counts[0]]))
        counts = self.allowed(b)
        n = self.steps.get(b, 0)
        self.steps[b] = n + 1
        cur = self.current.get(b, counts[-1])
        timed = decode_only or self.missed.get(b, 0) >= MAX_MISSED
        # waited: a follow, the refresh's neighbour or a probe, run on a plan that times it; now: its follow won't wait
        c, depth, waited, now = None, 0, False, False
        f = self.follow.get(b)
        if f is not None:
            if (timed or f[2] < 0) and at[f[0]]:
                del self.follow[b]
                c, depth, waited, now = f[0], f[1], f[2] >= 0, f[2] < 0
            elif not at[f[0]] or f[2] >= self.follow_wait:  # its rows cannot hold it, or it waited long enough
                del self.follow[b]
            else:
                self.follow[b] = (f[0], f[1], f[2] + 1)
        if c is None:
            c = self._refresh(b, n, cur, at, counts)
            now = c is not None  # k's refresh: for the survival, so its follow does not wait
        if c is None and b not in self.follow:  # a waiting follow first, then the refresh's neighbour, then a probe
            c = self._neighbour(b, at, timed)
            if c is None:
                c = self._explore(b, n, cur, at, timed, counts)
            waited = c is not None
        if c is None:
            rates = {x: self.rate(at[x], x) for x in counts if at[x] and self.measured(row_bucket(at[x]), x)}
            if rates:
                top = max(rates[x] for x in rates) / (1.0 + HYSTERESIS)
                if b < TIE_BUCKET:  # the best, when it beats the bucket's count by the hysteresis
                    if cur not in rates or rates[cur] < top:
                        cur = max(rates, key=lambda x: (rates[x], x))
                else:  # the lowest count within the hysteresis of the best; a deeper one only past RAISE_MARGIN of it
                    best = max(rates[x] for x in rates)
                    stays = cur in rates and rates[cur] * (1.0 + RAISE_MARGIN * HYSTERESIS) >= best
                    lower = [x for x in rates if rates[x] >= top and (x <= cur or not stays)]
                    cur = min(lower) if lower else cur
            self.current[b] = c = cur
        if waited or not (b in self.due or b in self.follow or b in self.neighbours):
            self.missed.pop(b, None)  # nothing waits for a plan that times it
        self.chosen[c] += 1
        self._last = (b, c, depth, now)
        return c

    def raised(self) -> None:
        """The last plan chosen (`choose`) raised its count: its rows held fewer drafts, so it verified those and
        drafted k. The bucket's next plan expected to be decode-only runs that count again, now held, and so measures
        it (a follow that raises again is followed once more: `MAX_FOLLOWS`)."""
        if self._last is not None and self._last[2] < MAX_FOLLOWS:
            b, c, depth, now = self._last
            self.follow[b] = (c, depth + 1, -1 if now else 0)

    def holds(self) -> bool:
        """Whether the last plan chosen drafts k whatever its count: a follow of its bucket waits (module docstring)."""
        return self._last is not None and self._last[0] in self.follow

    @property
    def last_bucket(self) -> int:
        """The bucket of the last plan chosen (`Inflight.bucket`: a misjudged decode-only step counts there)."""
        return self._last[0] if self._last is not None else 0

    def _refresh(self, b: int, n: int, cur: int, at: dict[int, int], counts: tuple[int, ...]) -> int | None:
        """The bucket's deepest count (`counts`, those it runs: k below the cap) on bucket b's refresh step n,
        whatever the plan, or None; on the step halfway, the bucket's neighbour below or above its count (alternately)
        becomes due, and waits for a plan that times it (`_neighbour`)."""
        refresh = self.refresh_every
        phase = n % refresh
        top = counts[-1]
        if phase == refresh - 1 and cur != top and at[top]:
            return top
        if phase == refresh // 2 - 1:
            i = counts.index(cur)
            side = (n // refresh) % 2  # alternately the count below and the one above
            j = i - 1 if (side == 0 and i > 0) or i == len(counts) - 1 else i + 1
            if 0 <= j < len(counts) and j != i:
                self.neighbours[b] = counts[j]
        return None

    def _neighbour(self, b: int, at: dict[int, int], timed: bool) -> int | None:
        """Bucket b's due neighbour on a plan that times it (`timed`), or None."""
        c = self.neighbours.get(b)
        if c is None or not timed:
            return None
        del self.neighbours[b]
        return c if at[c] else None

    def _explore(self, b: int, n: int, cur: int, at: dict[int, int], timed: bool,
                 counts: tuple[int, ...]) -> int | None:
        """The count of bucket b's probe, due on its step n and waiting since for a plan that times it (`timed`), or
        None (module docstring): the nearest unmeasured count of those it runs (`counts`) but the bucket's own."""
        every = self.explore_every
        if n % every == every - 1:
            self.due.add(b)
        if b not in self.due:
            return None
        todo = [x for x in counts if x != cur and at[x] and not self.measured(row_bucket(at[x]), x)]
        if todo and not timed:
            return None
        self.due.discard(b)
        return min(todo, key=lambda x: (abs(x - cur), x)) if todo else None

    def observe_accept(self, v: int, accepted: np.ndarray, step: int | None = None) -> None:
        """A verify step of v drafts a row: each row's accepted drafts (`accepted`, ints). Every position's counts
        decay, once a step (`step`: the step's id, for the calls that deliver a step's rows in parts; None: every
        call); the first v gain this step's rows, and the positions past v have for prior what the first v imply
        (module docstring)."""
        if v <= 0 or not len(accepted):
            return
        a = np.asarray(accepted, np.int64)
        if step is None or step != self._decayed_at:
            self._decayed_at = step
            self.held_rows *= 1.0 - SURVIVAL_ALPHA
            self.accepted_rows *= 1.0 - SURVIVAL_ALPHA
        self.held_rows[:v] += len(a)
        self.accepted_rows[:v] += (a[:, None] >= np.arange(1, v + 1)[None, :]).sum(axis=0)
        s = np.minimum.accumulate((self.accepted_rows[:v] + PRIOR_ROWS) / (self.held_rows[:v] + PRIOR_ROWS))
        ratio = s[-1] / s[-2] if v >= 2 else s[0]
        prior = s[-1] * ratio ** np.arange(1, self.k - v + 1)
        deep = (self.accepted_rows[v:] + PRIOR_ROWS * prior) / (self.held_rows[v:] + PRIOR_ROWS)
        self.surv = np.minimum.accumulate(np.concatenate([s, deep]))

    def observe_cost(self, rows: int, v: int, d: int, busy_ns: int, expected: bool = True,
                     bucket: int | None = None) -> None:
        """The device time of a step whose `rows` rows were all decode rows, run at (v, d); `expected`: whether the
        scheduler expected its plan to be (`choose`'s `decode_only`); `bucket`: the one its count was chosen in
        (`last_bucket`; None: its rows')."""
        b = row_bucket(rows) if bucket is None else bucket
        if not expected and (b in self.due or b in self.follow or b in self.neighbours):
            self.missed[b] = self.missed.get(b, 0) + 1
        if busy_ns <= 0:
            return
        key = (row_bucket(rows), v, d)
        ms = busy_ns / 1e6
        e = self.cost.get(key)
        if e is None:
            self.cost[key] = [ms, 1]
        else:
            e[0] += COST_ALPHA * (ms - e[0])
            e[1] += 1
