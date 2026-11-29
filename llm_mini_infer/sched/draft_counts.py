"""The draft count of a verify step (`dev.speculative.adaptive`; architecture.md, "Speculative decoding"): which count
of the captured ones (`Capabilities.draft_counts` and k) the scheduler's next plan verifies, chosen per step from the
load and the acceptance it measured.

A count c serves a step of R decode rows with E(c) = R · (1 + s_1 + ... + s_c) tokens, where s_j is the share of
verify rows that accept at least j drafts (the batch's survival to draft j), at a device time C(R, c). Above the
step's memory floor C grows with the step's tokens, so the count that delivers the most tokens per device-ms falls as
the rows grow and as acceptance falls. When the step's token budget cannot hold every row at a count, that count runs
the rows it holds (R_c), and its rate is theirs. `DraftCounts` keeps:
- the survival: per position, the verify rows that held it and those that accepted it, both decayed at every verify
  step, over an optimistic prior (`PRIOR_ROWS` rows accepting every draft) and never rising with depth. A step at c
  says nothing of the drafts past c, so their evidence ages while the count runs lower and their estimate drifts back
  to the prior, until a step verifies them again: a run of rejections cannot leave a position's estimate low for good
  (at one decode row a step's share is 0 or 1, and acceptance comes in runs);
- the time: per decode row bucket (`row_bucket`), and per (v, d) a step ran at, an EMA of the device time of the steps
  whose rows were all decode rows (`observe_cost`);
- the steps with prefill rows (`observe_plan`, `observe_mixed`): per bucket the explicit rows and the decode rows its
  plans carry; the prefill tokens and the encoder's time an explicit row brings; such a step's device time less its
  sampling part and its encoder's, per (bucket, the token bucket of its query tokens: its graphs', any count), and its
  sampling part per (bucket, the drafts it makes);
- per bucket (of the rows at the narrowest count) the count it runs (k at first) and its steps.
A bucket whose plans carry explicit rows rates a count by the steps its load makes at it (`mix_rate`): a step of the
bucket's decode rows at 1 + c tokens each and a Poisson number of explicit rows, their mean scaled by c's tokens a step
against the bucket's own count's (a closed loop: rows finish, and their next requests arrive, in proportion), each row's
prefill tokens adding to the step's token bucket within the prefill room; none is a decode-only step at its time. So a
deeper count that pushes the step into the next token bucket pays for it (a step with prefill rows runs at the token
bucket of its total query tokens, not at the decode rows' cost). A count below the bucket's whose cells are unmeasured
runs on every `MIXED_PROBE_EVERY`-th plan expected to carry explicit rows; one above it is estimated past the measured
cells (climbing to it measures its own). While the bucket's own count cannot be priced so, and without explicit rows,
every count is rated by its decode-only steps, as before.
Each choice is a function of those and of whether the scheduler expects the plan to carry decode rows alone, the only
plans that time a count's decode-only step (`choose`). A count without two measured steps in its rows' bucket is due a
probe every `EXPLORE_EVERY` of the bucket's steps (the nearest, never the bucket's own count, which its other steps
time), and the probe waits for the bucket's next plan expected to be decode-only; a bucket with no decode-only step
keeps its count, unless the steps its load makes price another (above). Every `REFRESH_EVERY` steps the bucket runs k
once, whatever the plan (the positions its count does not verify), and one neighbour of its count (their times), which
waits like a probe. Otherwise it switches to the count with the most tokens per device-ms only when that beats its own
by `HYSTERESIS`. A count above what the rows hold makes a raise (the scheduler verifies what they hold and drafts k,
`raised`), so the bucket's next plan expected to be decode-only runs that count again, now held, and measures it (a row
that sat out the raise still holds less, and makes the follow a raise too: then the next such plan, `MAX_FOLLOWS`).
While a follow waits, the bucket's plans draft k (`holds`), so that a plan with prefill rows that drafts its count
(`Capabilities.mixed_draft_counts`) does not leave its rows short of the follow's count; a follow waits for at most
`FOLLOW_WAIT` of the bucket's plans. k's refresh, for the positions past the count (any verify step measures them), is
followed on the bucket's next plan, whatever it holds. So a probe above the count runs two steps, the raise and the
count; a probe below it runs two too, the count and the raise back (its rows then hold the probe's count). A plan the
scheduler expects to carry prefill rows may carry none (`Scheduler._expect_decode_only`): once `MAX_MISSED` of the
bucket's decode-only steps came on plans expected otherwise while a probe or a follow waited, it runs on the bucket's
next plan. Times are measured, so the schedule is not reproducible from run to run; no output token depends on it
(architecture.md, "Speculative decoding").
"""

from __future__ import annotations

import math

import numpy as np

SURVIVAL_ALPHA = 0.02  # the survival counts' decay at each verify step
PRIOR_ROWS = 2.0  # the survival's prior: as many rows accepting every draft (optimistic, as k runs first)
COST_ALPHA = 0.1  # the time EMA's weight of one step
HYSTERESIS = 0.03  # a switch must gain this share of tokens per device-ms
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
# The arrival model of a bucket's steps (`mix_rate`): one plan's weight in its EMAs (the explicit rows a plan carries,
# their tokens, the decode rows); below `MIN_ARRIVALS` explicit rows a plan the bucket's steps are decode-only steps
ARRIVAL_ALPHA = 0.02
MIN_ARRIVALS = 0.02
MAX_ARRIVALS = 8  # plans of more explicit rows are priced at this many
UNPRICED_WEIGHT = 0.05  # a part of a count's price weighing less than this may be unmeasured
MIXED_PROBE_EVERY = 4  # a count below the bucket's whose cells are unmeasured runs on every this many mixed plans


def row_bucket(rows: int) -> int:
    """The decode row bucket a step of `rows` decode rows runs in (the runners' decode graphs: 1, 2, 4, 8, 16, 24, 32,
    then every 16)."""
    for b in (1, 2, 4, 8, 16, 24, 32):
        if rows <= b:
            return b
    return -(-rows // 16) * 16


class DraftCounts:
    """The policy of the module docstring for the counts `counts` (k among them) of a drafter at most k deep."""

    def __init__(self, counts: tuple[int, ...] | list[int], k: int, *, token_buckets: tuple[int, ...] = (),
                 budget: int = 0, row_tokens: int = 0, grid: int = 64, mixed_draft_counts: bool = False):
        """`token_buckets`: the token counts of the graphs a plan with explicit rows runs (`Capabilities.token_buckets`;
        empty: its own tokens); `budget`, `row_tokens`, `grid`: the scheduler's (the prefill room next to n decode
        rows); `mixed_draft_counts`: a plan with explicit rows drafts its count (else k)."""
        self.k = k
        self.counts = tuple(sorted({int(c) for c in counts if 1 <= int(c) <= k} | {k}))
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
        # The whole step (`mix_rate`): per bucket the explicit rows and the decode rows a plan carries (EMAs); the
        # tokens and the encoder's ms an explicit row brings; a plan with explicit rows' device time less its sampling
        # and its encoder's per (bucket, token bucket) and its sampling's per (bucket, drafts)
        self.token_buckets = tuple(sorted(token_buckets))
        self.budget, self.row_tokens, self.grid = budget, row_tokens, grid
        self.mixed_counts = mixed_draft_counts
        self.arrivals: dict[int, float] = {}
        self.rows: dict[int, float] = {}
        self.row_prefill = 0.0
        self.row_encoder = 0.0
        self.split = False  # the runner reported a sampling part (split graphs): the forward excludes it
        self.forward: dict[tuple[int, int], list[float]] = {}
        self.sampling: dict[tuple[int, int], list[float]] = {}
        self.mixed_plans: dict[int, int] = {}  # bucket -> its plans expected to carry explicit rows
        self._mixed_n = 0  # steps with explicit rows observed
        self.unpriced: dict[int, set[int]] = {}  # bucket -> counts whose cells on mixed plans are unmeasured

    def measured(self, bucket: int, c: int) -> bool:
        e = self.cost.get((bucket, c, c))
        return e is not None and e[1] >= self.min_steps

    def rate(self, rows: int, c: int) -> float:
        """Tokens per device-ms of a step of `rows` decode rows at count c (its time measured in their bucket)."""
        return rows * (1.0 + float(self.surv[:c].sum())) / self.cost[(row_bucket(rows), c, c)][0]

    def mix_rate(self, b: int, c: int) -> float | None:
        """Tokens per device-ms of bucket b's plans at count c over the steps its load makes (module docstring), or
        None while a part weighing `UNPRICED_WEIGHT` or more is unmeasured. The bucket's explicit rows a plan, scaled
        by c's tokens a step against its own count's (a closed loop: rows finish, and their next requests arrive, in
        proportion), Poisson; no explicit row: a decode-only step (`cost`); some: a step of the bucket's decode rows at
        1 + c tokens each and the rows' prefill tokens (within the prefill room), its forward priced by its token
        bucket (`_forward`: estimated past the measured ones for a count above the bucket's, which a probe would only
        raise to, and for several explicit rows; measured or between two otherwise), plus its sampling at the drafts it
        makes and the encoder's time a row."""
        n = max(1, round(self.rows.get(b, b)))
        cur = self.current.get(b, self.k)
        tok = n * (1.0 + float(self.surv[:c].sum()))
        lam = self.arrivals.get(b, 0.0) * tok / (n * (1.0 + float(self.surv[:cur].sum())))
        d = c if self.mixed_counts else self.k
        room = self.budget - n * (1 + c) if self.budget else 1 << 30
        if self.row_tokens:
            room = min(room, max(self.grid, self.row_tokens // n))
        smp = self._sampling(b, d) if self.split else 0.0
        num = den = left = 0.0
        for a in range(MAX_ARRIVALS + 1):
            w = math.exp(-lam) * lam ** a / math.factorial(a) if a < MAX_ARRIVALS else max(0.0, 1.0 - left)
            left += w
            if a == 0:
                t = self.cost[(b, c, c)][0] if self.measured(b, c) else None
            else:
                fw = self._forward(b, self._bucket(n * (1 + c) + max(0, min(round(a * self.row_prefill), room))),
                                   beyond=a > 1 or c > cur)
                t = fw + smp + a * self.row_encoder if fw is not None and smp is not None else None
            if t is None:
                if w >= UNPRICED_WEIGHT:
                    if a:
                        self.unpriced.setdefault(b, set()).add(c)
                    return None
                continue
            num, den = num + w * t, den + w
        self.unpriced.get(b, set()).discard(c)
        return tok * den / num if num > 0 else None

    def _sampling(self, b: int, d: int) -> float | None:
        """A plan with explicit rows' sampling part in bucket b at d drafts: measured, else along the two measured
        drafts nearest d (about linear in the drafter's passes), or one's in proportion; None without any."""
        e = self.sampling.get((b, d))
        if e is not None and e[1] >= self.min_steps:
            return e[0]
        near = sorted(((dd, ms) for (bb, dd), (ms, n) in self.sampling.items() if bb == b and n >= self.min_steps),
                      key=lambda x: abs(x[0] - d))[:2]
        if not near:
            return None
        if len(near) == 1:
            return near[0][1] * d / near[0][0] if near[0][0] > 0 else near[0][1]
        (d0, m0), (d1, m1) = sorted(near)
        return max(0.0, m0 + (m1 - m0) * (d - d0) / (d1 - d0))

    def _bucket(self, tokens: int) -> int:
        """The token bucket a plan of `tokens` query tokens runs in (its own tokens without buckets)."""
        return next((t for t in self.token_buckets if tokens <= t), tokens) if self.token_buckets else tokens

    def _forward(self, b: int, t: int, beyond: bool = False) -> float | None:
        """A plan with explicit rows' forward in bucket b at token bucket t: measured, else between two measured
        token buckets of b; past them only with `beyond`, along the two nearest (an estimate: a token bucket's graph
        can cost a step more than its neighbours, past a wave of the GEMMs' tiles)."""
        e = self.forward.get((b, t))
        if e is not None and e[1] >= self.min_steps:
            return e[0]
        lo = hi = None
        for (bb, tt), (ms, n) in self.forward.items():
            if bb != b or n < self.min_steps:
                continue
            if tt < t and (lo is None or tt > lo[0]):
                lo = (tt, ms)
            if tt > t and (hi is None or tt < hi[0]):
                hi = (tt, ms)
        if lo is not None and hi is not None:
            return lo[1] + (hi[1] - lo[1]) * (t - lo[0]) / (hi[0] - lo[0])
        near = sorted(((tt, ms) for (bb, tt), (ms, n) in self.forward.items() if bb == b and n >= self.min_steps),
                      key=lambda x: abs(x[0] - t))[:2]
        if not beyond or len(near) < 2:
            return None
        (t0, m0), (t1, m1) = sorted(near)
        return max(0.0, m1 + max(0.0, (m1 - m0) / (t1 - t0)) * (t - t1)) if t > t1 else max(0.0, m0 - max(
            0.0, (m1 - m0) / (t1 - t0)) * (t0 - t))

    def choose(self, rows: int, tokens: int | None = None, decode_only: bool = True) -> int:
        """The count for a plan with `rows` decode rows, of which a count c runs as many as `tokens` holds at 1 + c
        tokens a row (None: all of them at any count), and which the scheduler expects to carry decode rows alone
        (`decode_only`: a plan that times its count; module docstring)."""
        at = {x: rows if tokens is None else min(rows, tokens // (1 + x)) for x in self.counts}
        b = row_bucket(max(1, at[self.counts[0]]))
        n = self.steps.get(b, 0)
        self.steps[b] = n + 1
        cur = self.current.get(b, self.k)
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
            c = self._refresh(b, n, cur, at)
            now = c is not None  # k's refresh: for the survival, so its follow does not wait
        if c is None and b not in self.follow:  # a waiting follow first, then the refresh's neighbour, then a probe
            c = self._neighbour(b, at, timed)
            if c is None:
                c = self._explore(b, n, cur, at, timed)
            waited = c is not None
        if c is None and not decode_only and self.arrivals.get(b, 0.0) >= MIN_ARRIVALS and b not in self.follow:
            c = self._mixed_probe(b, cur, at)  # a count unpriced on mixed plans: its cells, on this one
        if c is None:
            rates = {}
            if self.arrivals.get(b, 0.0) >= MIN_ARRIVALS and all(at[x] == rows for x in self.counts):
                rates = {x: r for x in self.counts if (r := self.mix_rate(b, x)) is not None}
                if cur not in rates:  # its own count unpriced by its steps: every count by decode-only steps, as before
                    rates = {}
            if not rates:
                rates = {x: self.rate(at[x], x) for x in self.counts if at[x] and self.measured(row_bucket(at[x]), x)}
            if rates:
                best = max(rates, key=lambda x: (rates[x], x))
                if cur not in rates or rates[best] > rates[cur] * (1.0 + HYSTERESIS):
                    cur = best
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

    def _refresh(self, b: int, n: int, cur: int, at: dict[int, int]) -> int | None:
        """k on bucket b's refresh step n, whatever the plan, or None; on the step halfway, the bucket's neighbour
        below or above its count (alternately) becomes due, and waits for a plan that times it (`_neighbour`)."""
        refresh = self.refresh_every
        phase = n % refresh
        if phase == refresh - 1 and cur != self.k and at[self.k]:
            return self.k
        if phase == refresh // 2 - 1:
            i = self.counts.index(cur)
            side = (n // refresh) % 2  # alternately the count below and the one above
            j = i - 1 if (side == 0 and i > 0) or i == len(self.counts) - 1 else i + 1
            if 0 <= j < len(self.counts) and j != i:
                self.neighbours[b] = self.counts[j]
        return None

    def _neighbour(self, b: int, at: dict[int, int], timed: bool) -> int | None:
        """Bucket b's due neighbour on a plan that times it (`timed`), or None."""
        c = self.neighbours.get(b)
        if c is None or not timed:
            return None
        del self.neighbours[b]
        return c if at[c] else None

    def _mixed_probe(self, b: int, cur: int, at: dict[int, int]) -> int | None:
        """On every `MIXED_PROBE_EVERY`-th of bucket b's plans with explicit rows, the nearest count below its own whose
        cells there are unmeasured (`mix_rate`), or None (one above would be a raise, and is estimated instead)."""
        m = self.mixed_plans.get(b, 0)
        self.mixed_plans[b] = m + 1
        if m % MIXED_PROBE_EVERY != MIXED_PROBE_EVERY - 1:
            return None
        todo = [x for x in self.unpriced.get(b, ()) if x < cur and at[x]]
        return max(todo) if todo else None

    def _explore(self, b: int, n: int, cur: int, at: dict[int, int], timed: bool) -> int | None:
        """The count of bucket b's probe, due on its step n and waiting since for a plan that times it (`timed`), or
        None (module docstring): the nearest unmeasured count but the bucket's own."""
        every = self.explore_every
        if n % every == every - 1:
            self.due.add(b)
        if b not in self.due:
            return None
        todo = [x for x in self.counts if x != cur and at[x] and not self.measured(row_bucket(at[x]), x)]
        if todo and not timed:
            return None
        self.due.discard(b)
        return min(todo, key=lambda x: (abs(x - cur), x)) if todo else None

    def observe_accept(self, v: int, accepted: np.ndarray, step: int | None = None) -> None:
        """A verify step of v drafts a row: each row's accepted drafts (`accepted`, ints). Every position's counts
        decay, once a step (`step`: the step's id, for the calls that deliver a step's rows in parts; None: every
        call); the first v gain this step's rows (module docstring)."""
        if v <= 0 or not len(accepted):
            return
        a = np.asarray(accepted, np.int64)
        if step is None or step != self._decayed_at:
            self._decayed_at = step
            self.held_rows *= 1.0 - SURVIVAL_ALPHA
            self.accepted_rows *= 1.0 - SURVIVAL_ALPHA
        self.held_rows[:v] += len(a)
        self.accepted_rows[:v] += (a[:, None] >= np.arange(1, v + 1)[None, :]).sum(axis=0)
        self.surv = np.minimum.accumulate((self.accepted_rows + PRIOR_ROWS) / (self.held_rows + PRIOR_ROWS))

    def observe_plan(self, bucket: int, rows: int, explicit: int) -> None:
        """A step of bucket's (`last_bucket` at its choice) carried `rows` decode rows and `explicit` explicit rows."""
        a, r = self.arrivals.get(bucket), self.rows.get(bucket)
        self.arrivals[bucket] = explicit if a is None else a + ARRIVAL_ALPHA * (explicit - a)
        self.rows[bucket] = rows if r is None else r + ARRIVAL_ALPHA * (rows - r)

    def observe_mixed(self, rows: int, tokens: int, v: int, d: int, explicit: int, busy_ns: int, sample_ns: int,
                      encoder_ns: int) -> None:
        """The device time of a step of `rows` decode rows at (v, d) and `explicit` explicit rows, `tokens` query tokens
        in all (`busy_ns`, its sampling's `sample_ns`, 0 when not split, and its encoder's `encoder_ns`)."""
        if busy_ns <= 0 or explicit <= 0:
            return
        if sample_ns <= 0 and self.split:
            return  # a step without its sampling part apart (eager) among split ones: its forward would hold it
        b = row_bucket(rows)
        self.split |= sample_ns > 0
        self._ema(self.forward, (b, self._bucket(tokens)), (busy_ns - sample_ns - encoder_ns) / 1e6)
        if sample_ns > 0:
            self._ema(self.sampling, (b, d), sample_ns / 1e6)
        self._mixed_n += 1
        w = max(ARRIVAL_ALPHA, 1.0 / self._mixed_n)
        self.row_prefill += w * (max(0, tokens - rows * (1 + v)) / explicit - self.row_prefill)
        self.row_encoder += w * (encoder_ns / 1e6 / explicit - self.row_encoder)

    @staticmethod
    def _ema(table: dict, key: tuple, ms: float) -> None:
        """An EMA of `COST_ALPHA`, a plain mean over its first samples."""
        e = table.get(key)
        if e is None:
            table[key] = [ms, 1]
        else:
            e[1] += 1
            e[0] += max(COST_ALPHA, 1.0 / e[1]) * (ms - e[0])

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
