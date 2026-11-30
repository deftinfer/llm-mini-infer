"""The draft-count policy (`sched.draft_counts.DraftCounts`) on synthetic acceptance and device times, driven by the
scheduler's rule for a count above what the rows hold (a raise: `Scheduler._schedule`): the count with the most tokens
per device-ms, hysteresis, the deterministic probes, a probe above the count measured at that count (past a row that
sat out its raise too), the climb back when acceptance rises, the rows each count fits in a tight budget, and the
survival estimate updated only where a step verified; plans with prefill rows, which time no count: a probe waits for
a decode-only plan, a bucket without one keeps its count, the scheduler's misjudged plans, the refresh on its steps;
the scheduler's expectation against the plans it builds; and the cap on the counts past a bucket (k = 7's)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from llm_mini_infer.sched.draft_counts import (
    EXPLORE_EVERY,
    FOLLOW_WAIT,
    HYSTERESIS,
    MAX_MISSED,
    MIN_STEPS,
    PRIOR_ROWS,
    RAISE_MARGIN,
    REFRESH_EVERY,
    TIE_BUCKET,
    DraftCounts,
    row_bucket,
)
from tests.support.harness import Harness, Spec

K = 5
CHAT = np.array([0.46, 0.13, 0.11, 0.10, 0.09])  # the share accepting at least j drafts
SCENE = np.array([0.87, 0.72, 0.65, 0.57, 0.50])
K7, K7_COUNTS, CAP = 7, (1, 2, 3, 5), (24, 5)  # k = 7 over 1, 2, 3 and 5, capped at 5 past 24 rows
SCENE7 = np.array([0.85, 0.70, 0.62, 0.53, 0.48, 0.39, 0.36])


def cost_ms(rows: int, v: int, d: int) -> float:
    """A step's device time: a floor, then about linear in its verify tokens past it (the shape `profile_verify`
    measures), plus the drafter's passes."""
    return 22.0 + 0.15 * max(0, rows * (1 + v) - 120) + 0.03 * rows * d


def flat_ms(rows: int, v: int, d: int) -> float:
    """A step's device time that stays near its floor: the deepest count gives the most tokens per device-ms at every
    row count on decode-only steps, by more than the hysteresis (what the cap overrides past its rows)."""
    return 22.0 + 0.01 * rows * (1 + v) + 0.01 * rows * d


def drive(p: DraftCounts, rows: int | Callable[[int], int], surv: np.ndarray | Callable[[int], np.ndarray],
          steps: int, tokens: int | None = None, held: int = K,
          cost: Callable[[int, int, int], float] = cost_ms) -> tuple[list[int], list[tuple[int, int, int]], int]:
    """`steps` plans of `rows` decode rows (a function of the step index: rows that change) under the scheduler's
    rule: one count c for all of them; above what they hold (`held`: the last step's d) it verifies that and drafts k
    (a raise, `DraftCounts.raised`); `tokens` keeps the rows that fit at 1 + v tokens a row. Rows accept at least j
    drafts with probability surv[j - 1] (deterministic shares; a function of the step index: acceptance that
    changes), each step's time from `cost`. Returns the counts chosen, the (rows, v, d) each step ran, and what the
    rows hold after."""
    chosen, ran = [], []
    for i in range(steps):
        s = surv(i) if callable(surv) else surv
        r = rows(i) if callable(rows) else rows
        c = p.choose(r, tokens)
        v, d = (c, c) if c <= held else (held, p.k)
        if c > held:
            p.raised()
        n = r if tokens is None else min(r, tokens // (1 + v))
        acc = np.zeros(n, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(s[j - 1]) * n)] = j
        p.observe_accept(v, acc)
        p.observe_cost(n, v, d, int(cost(n, v, d) * 1e6))
        held = d
        chosen.append(c)
        ran.append((n, v, d))
    return chosen, ran, held


def test_buckets_follow_the_decode_graphs() -> None:
    assert [row_bucket(n) for n in (1, 2, 3, 5, 9, 17, 25, 33, 48, 49, 64)] == [1, 2, 4, 8, 16, 24, 32, 48, 48, 64,
                                                                                64]


def test_low_acceptance_at_high_load_picks_a_low_count_and_high_acceptance_at_low_load_k() -> None:
    busy = drive(DraftCounts((1, 2, 3), K), 64, CHAT, 400)[0]
    assert busy[-1] == 1 and busy[-100:].count(1) > 90
    one = drive(DraftCounts((1, 2, 3), K), 1, SCENE, 400)[0]
    assert one[-1] == K and one[-100:].count(K) > 90


def test_k_runs_until_the_other_counts_are_measured_and_each_is_probed() -> None:
    """At 16 rows k gives the most tokens per device-ms by far (at 32 count 3 came within the hysteresis of k, which
    from `TIE_BUCKET` hands the bucket to 3 once it is measured): k runs, and the other counts only as probes."""
    p = DraftCounts((1, 2, 3), K)
    chosen = drive(p, 16, np.full(K, 0.5), EXPLORE_EVERY * MIN_STEPS * 3)[0]
    assert chosen[0] == K and set(chosen) == {1, 2, 3, K}
    assert all(p.measured(row_bucket(16), c) for c in (1, 2, 3, K))
    probes = [i for i, c in enumerate(chosen) if c != K]
    assert all(i % EXPLORE_EVERY == EXPLORE_EVERY - 1 for i in probes)  # one step in every EXPLORE_EVERY


@pytest.mark.parametrize("rows", [8, 9, 16])
def test_hysteresis_keeps_a_count_whose_rival_gains_too_little(rows) -> None:
    """A rival that beats the bucket's count by less than the hysteresis leaves it there, and one that beats it by
    more takes it; from `TIE_BUCKET` (9 decode rows on: bucket 16) a lower count within the hysteresis of the best
    takes it too, and a deeper one needs `RAISE_MARGIN` times the hysteresis."""
    def policy(cur: int, r3: float) -> DraftCounts:
        """Counts 3 and k at `rows` rows, the bucket at `cur`, 3's tokens per device-ms r3 times k's."""
        p = DraftCounts((3,), K)
        b = row_bucket(rows)
        p.surv[:] = 0.5
        p.cost[(b, K, K)] = [10.0, MIN_STEPS]
        r5 = rows * (1 + 0.5 * K) / 10.0
        p.cost[(b, 3, 3)] = [rows * (1 + 0.5 * 3) / (r5 * r3), MIN_STEPS]
        p.steps[b], p.current[b] = 1, cur  # past the first probe phase
        return p

    tie = row_bucket(rows) >= TIE_BUCKET
    assert policy(K, 1 + HYSTERESIS / 2).choose(rows) == (3 if tie else K)  # the lower count, a hair better
    assert policy(K, 1 - HYSTERESIS / 2).choose(rows) == (3 if tie else K)  # ... or a hair worse
    assert policy(K, 1 - 2 * HYSTERESIS).choose(rows) == K
    assert policy(K, 1 + 2 * HYSTERESIS).choose(rows) == 3
    assert policy(3, 1 / (1 + HYSTERESIS / 2)).choose(rows) == 3  # k a hair better: the bucket stays at 3
    between = 1 / (1 + (1 + RAISE_MARGIN) / 2 * HYSTERESIS)  # k past the hysteresis, short of the margin
    assert policy(3, between).choose(rows) == (3 if tie else K)
    assert policy(3, 1 / (1 + (RAISE_MARGIN + 1) * HYSTERESIS)).choose(rows) == K


def test_the_tie_takes_the_lowest_count_within_the_hysteresis() -> None:
    """From `TIE_BUCKET`: of three counts within the hysteresis of the best, the lowest, from the deepest of them and
    from a count outside the band; a bucket whose own count is unmeasured takes the lowest within it too; and a cap
    keeps the band to its counts (k = 7 over 1, 2, 3 and 5, capped at 5 past 24 rows)."""
    def policy(cur: int, rate: dict[int, float], counts=(1, 2, 3), k: int = K, cap=None) -> DraftCounts:
        p = DraftCounts(counts, k, cap)
        b = row_bucket(64)
        p.surv[:] = 0.5
        for c, r in rate.items():  # a count's time from the tokens per device-ms wanted
            p.cost[(b, c, c)] = [64 * (1 + 0.5 * c) / r, MIN_STEPS]
        p.steps[b], p.current[b] = 1, cur
        return p

    band = {1: 1.0, 2: 1.01, 3: 1.02, K: 1.025}  # all within the hysteresis of k's
    assert policy(K, band).choose(64) == 1 and policy(3, band).choose(64) == 1
    assert policy(K, {2: 1.0, 3: 1.02, K: 1.0 + 2 * HYSTERESIS}).choose(64) == K  # 2 and 3 outside: k
    assert policy(3, {1: 0.9, 2: 1.0, K: 1.01}).choose(64) == 2  # 3 unmeasured: the lowest within the band
    seven = {1: 0.5, 2: 0.8, 3: 1.0, 5: 1.02, 7: 1.2}  # 7 best by far, but past the cap's rows not a candidate
    assert policy(5, seven, K7_COUNTS, K7, CAP).choose(64) == 3
    assert policy(5, seven, K7_COUNTS, K7).choose(64) == K7


def test_the_refresh_runs_k_and_a_neighbour_on_its_schedule() -> None:
    p = DraftCounts((1, 2, 3), K)
    b = row_bucket(64)
    for c in (1, 2, 3, K):
        p.cost[(b, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
    p.surv[:] = CHAT
    chosen = [p.choose(64) for _ in range(2 * REFRESH_EVERY)]
    assert chosen[REFRESH_EVERY - 1] == K and chosen[2 * REFRESH_EVERY - 1] == K
    assert chosen[REFRESH_EVERY // 2 - 1] != 1 or chosen[REFRESH_EVERY + REFRESH_EVERY // 2 - 1] != 1
    assert chosen.count(1) >= 2 * REFRESH_EVERY - 4


def test_a_probe_above_the_count_is_measured_at_that_count() -> None:
    """Settled below k, the k refresh and the probe of the count above are raises (the rows hold the bucket's count):
    the next plan runs the same count again, now held, so its time and the survival past the bucket's count are
    measured (before, the step after a raise went back to the count, and nothing above it was ever measured)."""
    p = DraftCounts((1, 2, 3), K)
    chosen, ran, _ = drive(p, 64, CHAT, 3 * REFRESH_EVERY + 10)
    assert chosen[-1] == 1
    late = range(REFRESH_EVERY, 3 * REFRESH_EVERY)  # two refreshes, each with its neighbour probe
    raises = [i for i in late if chosen[i] > ran[i][1]]
    assert raises and all(ran[i + 1] == (64, chosen[i], chosen[i]) for i in raises)  # each raise, then its count
    assert sum(1 for i in late if ran[i] == (64, K, K)) >= 2  # k verified at every refresh
    before = p.cost[(64, K, K)][1], p.surv.copy()
    drive(p, 64, SCENE, REFRESH_EVERY, held=ran[-1][2])
    assert p.cost[(64, K, K)][1] > before[0] and (p.surv[1:] > before[1][1:]).all()


def test_a_follow_survives_a_row_that_sat_out_the_raise() -> None:
    """Rows near their max_tokens sit out the plan after one they ran in (`Scheduler._schedule`'s gate): one that sat
    out a raise comes back still holding the bucket's count, so the first follow raises again; the second verifies the
    count (`MAX_FOLLOWS`). One row in 64 sits out each plan: k is verified at every refresh, the neighbour above at its
    probes (with one follow, neither ever is)."""
    p = DraftCounts((1, 2, 3), K)
    held = np.full(64, K)
    ran = []
    for i in range(3 * REFRESH_EVERY + 10):
        run = np.arange(64) != i % 64
        n = int(run.sum())
        c = p.choose(n)
        h = int(held[run].min())
        v, d = (c, c) if c <= h else (h, K)
        if c > h:
            p.raised()
        acc = np.zeros(n, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(CHAT[j - 1]) * n)] = j
        p.observe_accept(v, acc)
        p.observe_cost(n, v, d, int(cost_ms(n, v, d) * 1e6))
        held[run] = d
        ran.append(v)
    late = ran[REFRESH_EVERY:]
    assert ran[-1] == 1 and late.count(K) >= 2 and late.count(2) >= 2, (late.count(K), late.count(2))


def test_a_bucket_below_k_climbs_back_when_acceptance_rises() -> None:
    """A bucket settled at a low count under low acceptance moves up when acceptance rises: its refreshes measure the
    positions past its count, and their neighbour probes the counts above (refresh shortened)."""
    low = np.array([0.2, 0.02, 0.01, 0.01, 0.01])
    p = DraftCounts((1, 2, 3), K)
    p.refresh_every = 32
    first, _, held = drive(p, 32, low, 800)
    assert first[-200:].count(3) + first[-200:].count(K) < 30  # below 3 at low acceptance
    then = drive(p, 32, SCENE, 2000, held=held)[0]
    assert then[-200:].count(3) > 160, {c: then[-200:].count(c) for c in set(then[-200:])}


def test_the_counts_compare_the_rows_each_fits_in_a_tight_budget() -> None:
    """When the step's tokens cannot hold every row at a count, that count runs the rows they hold, is measured in
    their bucket and rated by their tokens: 8 rows in 24 tokens fit at 1 and 2, 6 at 3, 4 at k. Before, the count was
    rated in the bucket of all 8 rows, which k's steps of 4 never measured, so the bucket stayed at k."""
    p = DraftCounts((1, 2, 3), K)
    chosen, ran, _ = drive(p, 8, SCENE, 400, tokens=24)
    assert all(n * (1 + v) <= 24 for n, v, _ in ran)
    assert p.measured(row_bucket(4), K) and p.measured(row_bucket(6), 3) and p.measured(row_bucket(8), 2)
    assert chosen[-100:].count(2) > 90  # 8 rows at 2: the most tokens per device-ms of the four (`cost_ms`)


def test_survival_gains_evidence_only_where_a_step_verified() -> None:
    """A step of v drafts adds its rows to the first v positions alone; a position past them keeps no evidence and
    takes its prior: the last verified position's survival continued at its ratio to the one before."""
    p = DraftCounts((1, 2), K)
    p.observe_accept(2, np.array([0, 0, 1, 2]))
    assert (p.held_rows[:2] == 4).all() and (p.held_rows[2:] == 0).all()
    assert p.surv[0] == (2 + PRIOR_ROWS) / (4 + PRIOR_ROWS) and p.surv[1] == (1 + PRIOR_ROWS) / (4 + PRIOR_ROWS)
    ratio = p.surv[1] / p.surv[0]
    assert np.allclose(p.surv[2:], p.surv[1] * ratio ** np.arange(1, K - 1))  # positions 3 to 5: their prior
    before = p.surv.copy()
    p.observe_accept(0, np.array([]))  # nothing verified: nothing moves
    assert (p.surv == before).all()
    p.observe_cost(4, 2, 2, 0)  # no device time: nothing recorded
    assert not p.cost


def test_a_positions_evidence_ages_while_the_count_runs_below_it() -> None:
    """Evidence decays at every verify step: a position measured low at k and then no longer verified drifts back
    towards what the verified positions imply (here s_1 = 1/2, so s_j = 2^-j), while the positions still verified keep
    their measured share; when they rise, it rises with them (a run of rejections cannot leave it low for good)."""
    p = DraftCounts((1, 2, 3), K)
    half = np.r_[np.zeros(32, np.int64), np.ones(32, np.int64)]  # 64 rows: half accept one draft, none two
    for _ in range(100):
        p.observe_accept(K, half)
    low = p.surv.copy()
    assert abs(low[0] - 0.5) < 0.02 and (low[1:] < 0.02).all()
    for _ in range(400):  # count 1 from here on: positions 2 to 5 are not verified
        p.observe_accept(1, half)
    implied = p.surv[0] ** np.arange(2, K + 1)
    assert abs(p.surv[0] - 0.5) < 0.02 and (p.surv[1:] > 0.5 * implied).all() and (p.surv[1:] <= implied).all()
    for _ in range(400):  # count 1, every draft accepted
        p.observe_accept(1, np.ones(64, np.int64))
    assert p.surv[0] > 0.98 and (p.surv[1:] > 0.6).all()


def test_a_count_the_bucket_stopped_running_is_not_rated_above_what_it_ran() -> None:
    """Positions 4 and 5, measured at k at 0.5 and 0.4 of the rows (3 at 0.6), then not verified while the bucket runs
    3 for 1,000 steps: their estimate stays near what positions 1 to 3 imply, so k's tokens a row stay within a few
    percent of what k delivered. With a prior of every draft accepted it drifted to s_3 (0.6) at both, k came to look
    7% better than it ran, and a bucket left 3 for it every few hundred steps (#192's flip at 64 rows)."""
    p = DraftCounts((1, 2, 3), K)
    surv = np.array([0.9, 0.75, 0.6, 0.5, 0.4])

    def rows(v: int) -> np.ndarray:
        acc = np.zeros(100, np.int64)
        for j in range(1, v + 1):
            acc[: round(surv[j - 1] * 100)] = j
        return acc

    for _ in range(200):
        p.observe_accept(K, rows(K))
    ran = 1 + float(p.surv.sum())
    assert abs(ran - (1 + surv.sum())) < 0.01
    for _ in range(1000):
        p.observe_accept(3, rows(3))
    assert abs(1 + float(p.surv.sum()) - ran) < 0.03 * ran, p.surv


def test_a_run_of_rejections_at_one_row_does_not_leave_the_count_low() -> None:
    """One decode row, acceptance in runs: 150 steps that accept the first draft on 4 of 10 steps and nothing after
    it, then 100 that accept every draft. k gives the most tokens per device-ms, and the policy runs it. Before, a run
    of rejections at k drove the estimate past the first draft low, count 1 won, and positions 2 to 5 were then verified
    only at the probes: their estimate stayed low (here 60 to 66% of k's tokens per ms; chat at one request in flight
    ran count 1 on 78% of its steps, 6% under k = 5)."""

    def run(fixed: int = 0) -> tuple[float, list[int]]:
        p = DraftCounts((1, 2, 3), K)
        held, toks, ms, chosen = K, 0.0, 0.0, []
        for i in range(6000):
            c = fixed or p.choose(1)
            v, d = (c, c) if c <= held else (held, K)
            if c > held and not fixed:
                p.raised()
            a = (min(v, 1) if (i * 7) % 10 < 4 else 0) if i % 250 < 150 else v
            t = 25.0 + 0.3 * v + 0.9 * d
            p.observe_accept(v, np.array([a]))
            p.observe_cost(1, v, d, int(t * 1e6))
            held = d
            toks, ms = toks + 1 + a, ms + t
            chosen.append(c)
        return toks / ms, chosen

    rate, chosen = run()
    assert rate > 0.98 * run(K)[0] and chosen[2000:].count(K) > 0.9 * 4000, (rate, run(K)[0])


def test_a_bucket_settles_on_the_count_that_serves_best_when_acceptance_falls_with_the_count() -> None:
    """64 decode rows whose share accepting each draft falls as the step's count rises (a lower count makes more of
    its steps where drafts are easy; the shares a fixed server measured at counts 3 and 5 on a scene load), at the
    decode-only times measured there. Count 3 gives the most tokens per device-ms: at its own acceptance it beats 5 by
    4%, at 5's by less than the hysteresis. The bucket settles on 3, within 1% of a fixed 3. Before, it stayed at 5,
    where it started (1% above a fixed 5; with acceptance that varies, it left 5 for 3 and came back every few
    hundred steps)."""
    by_count = {1: [0.93], 2: [0.915, 0.785], 3: [0.902, 0.767, 0.704], 5: [0.869, 0.729, 0.657, 0.572, 0.509]}
    decode = {1: 48.6, 2: 56.7, 3: 61.75, 5: 82.7}

    def run(fixed: int = 0) -> tuple[float, list[int]]:
        p = DraftCounts((1, 2, 3), K)
        held, toks, ms, ran = K, 0.0, 0.0, []
        for i in range(3000):
            c = fixed or p.choose(64)
            v, d = (c, c) if c <= held else (held, K)
            if c > held and not fixed:
                p.raised()
            acc = np.zeros(64, np.int64)
            for j in range(1, v + 1):
                acc[: round(by_count[v][j - 1] * 64)] = j
            t = decode[v] + 2.5 * (d - v)
            p.observe_accept(v, acc)
            p.observe_cost(64, v, d, int(t * 1e6))
            held = d
            ran.append(v)
            if i >= 1000:
                toks, ms = toks + 64 + float(acc.sum()), ms + t
        return toks / ms, ran

    rate, ran = run()
    three, five = run(3)[0], run(5)[0]
    assert three > 1.03 * five and rate > 0.99 * three, (rate, three, five)
    assert ran[1000:].count(3) > 0.98 * 2000, {c: ran[1000:].count(c) for c in set(ran[1000:])}


def test_the_choice_is_a_function_of_its_inputs() -> None:
    a, b = DraftCounts((1, 2, 3), K), DraftCounts((1, 2, 3), K)
    surv = np.array([0.6, 0.4, 0.3, 0.2, 0.1])
    assert drive(a, 24, surv, 300) == drive(b, 24, surv, 300)


def drive_plans(p: DraftCounts, rows: int, surv: np.ndarray, steps: int, decode_only: Callable[[int], bool],
                expected: Callable[[int], bool] | None = None, held: int = K,
                mixed_k: bool = True) -> tuple[list[int], list[tuple[int, int]]]:
    """`drive` with plans that carry prefill rows: step i's plan carries decode rows alone when `decode_only(i)`,
    and the scheduler expects so when `expected(i)` (default: the same). Such a plan is not timed
    (`Scheduler.process`), and drafts k when `mixed_k` (the runners' fused token-bucket graphs), else its count
    (`Capabilities.mixed_draft_counts`: split graphs, the default with structured output); every plan drafts k while
    a follow waits (`DraftCounts.holds`). Returns the counts chosen and the (v, d) each step ran."""
    chosen, ran = [], []
    for i in range(steps):
        alone = decode_only(i)
        guess = alone if expected is None else expected(i)
        c = p.choose(rows, None, guess)
        v, d = (c, c) if c <= held else (held, p.k)
        if c > held:
            p.raised()
        elif p.holds():
            d = p.k
        if not alone and mixed_k:
            d = p.k
        acc = np.zeros(rows, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(surv[j - 1]) * rows)] = j
        p.observe_accept(v, acc)
        if alone:
            p.observe_cost(rows, v, d, int(cost_ms(rows, v, d) * 1e6), guess)
        held = d
        chosen.append(c)
        ran.append((v, d))
    return chosen, ran


@pytest.mark.parametrize("mixed_k", [True, False], ids=["mixed-plans-draft-k", "mixed-plans-draft-the-count"])
@pytest.mark.parametrize("decode_only", [lambda i: i % EXPLORE_EVERY != EXPLORE_EVERY - 1,
                                         lambda i: i % EXPLORE_EVERY in (2, 5)],
                         ids=["every-step-but-the-probe-steps", "two-in-eight-neither-a-probe-step"])
def test_a_probe_waits_for_a_decode_only_plan_and_every_count_is_measured(decode_only, mixed_k) -> None:
    """Only a decode-only step times a count. Before, a probe ran on its bucket's every `EXPLORE_EVERY`-th step,
    whatever that plan held: where those plans carried prefill rows, the probed count was never timed and ran on a
    quarter of the bucket's steps for good (its probe, then the raise back). Now it waits for a decode-only plan:
    every count is measured within 8 probe periods, and then the bucket runs one count."""
    p = DraftCounts((1, 2, 3), K)
    drive_plans(p, 32, np.full(K, 0.5), 8 * EXPLORE_EVERY, decode_only, mixed_k=mixed_k)
    assert all(p.measured(row_bucket(32), c) for c in (1, 2, 3, K))
    late, _ = drive_plans(p, 32, np.full(K, 0.5), 1000, decode_only, mixed_k=mixed_k)
    top = max(set(late), key=late.count)
    assert late.count(top) > 0.98 * len(late), {c: late.count(c) for c in set(late)}


def test_without_a_decode_only_step_a_bucket_keeps_its_count() -> None:
    """No plan of the bucket is decode-only: nothing is timed, no probe or refresh neighbour runs (they wait for a
    plan that times them), and the bucket runs k on every step (k's refresh is not needed at k)."""
    p = DraftCounts((1, 2, 3), K)
    chosen, _ = drive_plans(p, 64, CHAT, 2 * REFRESH_EVERY, lambda i: False)
    assert not p.cost and p.current[row_bucket(64)] == K and chosen == [K] * len(chosen)


def test_a_probe_on_plans_the_scheduler_misjudged_runs_after_max_missed() -> None:
    """Every plan is decode-only, but the scheduler expects prefill rows in each (admissions that then fail): a due
    probe waits until `MAX_MISSED` of the bucket's decode-only steps came on plans expected otherwise, then runs on
    the next plan, so every count is measured all the same."""
    p = DraftCounts((1, 2, 3), K)
    # 8 probe periods, and for each of the three counts' two probes the MAX_MISSED plans it waits
    chosen, _ = drive_plans(p, 32, np.full(K, 0.5), 8 * EXPLORE_EVERY + 2 * MAX_MISSED * MIN_STEPS * 3,
                            lambda i: True, expected=lambda i: False)
    assert all(p.measured(row_bucket(32), c) for c in (1, 2, 3, K))
    first = next(i for i, c in enumerate(chosen) if c != K)
    assert first == EXPLORE_EVERY - 1 + MAX_MISSED  # due on the probe step, missed on it and the next


def test_a_waiting_probe_leaves_the_refresh_on_its_steps() -> None:
    """A bucket settled at count 1 with counts 2 and 3 unmeasured, its plans decode-only only at its refreshes and
    the steps after them: the refreshes run on their steps (a probe of 2 and 3 waits meanwhile), and the waiting probe
    takes the decode-only plans they leave (the plans with prefill rows drafted k, so neither is a raise)."""
    p = DraftCounts((1, 2, 3), K)
    b = row_bucket(64)
    for c in (1, K):
        p.cost[(b, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
    p.surv[:] = CHAT
    p.current[b] = 1
    half = REFRESH_EVERY // 2 - 1
    alone = {half, half + 1, REFRESH_EVERY - 1, REFRESH_EVERY}
    chosen, _ = drive_plans(p, 64, CHAT, REFRESH_EVERY + 2, lambda i: i in alone, held=1)
    assert (chosen[half], chosen[half + 1]) == (2, 2)  # the neighbour above, then the probe nearest 1
    assert (chosen[REFRESH_EVERY - 1], chosen[REFRESH_EVERY]) == (K, 3)  # k's refresh, then the probe of the other
    assert {c for i, c in enumerate(chosen) if i not in alone} == {1}


def test_a_count_above_the_buckets_is_measured_where_plans_draft_their_count() -> None:
    """Plans with prefill rows draft their count (the default with structured output) and one plan in ten is
    decode-only. A bucket settled at count 1 probes 2 and 3 above it: the probe raises on a decode-only plan, and its
    follow waits for the next one while the bucket's plans keep k drafts (before, they drafted 1 again, the follow
    raised again, and neither count was ever timed)."""
    p = DraftCounts((1, 2, 3), K)
    b = row_bucket(64)
    for c in (1, K):
        p.cost[(b, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
    p.surv[:] = CHAT
    p.current[b] = 1
    drive_plans(p, 64, CHAT, 4 * EXPLORE_EVERY * 10, lambda i: i % 10 == 3, held=1, mixed_k=False)
    assert p.measured(b, 2) and p.measured(b, 3)


def test_a_follow_keeps_k_drafts_for_a_bounded_wait() -> None:
    """Plans with prefill rows drafting their count, a bucket settled at count 1. The refresh's neighbour above (a
    raise from 1) waits for a decode-only plan: with none, the bucket's plans draft k for `FOLLOW_WAIT` plans, then
    the follow is dropped and they draft 1 again. k's refresh (for the positions past the count) is followed on the
    next plan, whatever it holds."""
    def settled() -> DraftCounts:
        p = DraftCounts((1, 2, 3), K)
        for c in (1, 2, 3, K):
            p.cost[(64, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
        p.surv[:] = CHAT
        p.current[64] = 1
        return p

    p = settled()
    p.steps[64] = REFRESH_EVERY // 2 - 1  # the neighbour's refresh next: 2, a raise from 1
    chosen, ran = drive_plans(p, 64, CHAT, FOLLOW_WAIT + 8, lambda i: i == 0, held=1, mixed_k=False)
    assert chosen[0] == 2 and ran[0] == (1, K)
    assert [d for _, d in ran[:FOLLOW_WAIT + 1]] == [K] * (FOLLOW_WAIT + 1)
    assert all(r == (1, 1) for r in ran[FOLLOW_WAIT + 1:])
    p = settled()
    p.steps[64] = REFRESH_EVERY - 1  # k's refresh next
    chosen, ran = drive_plans(p, 64, CHAT, 4, lambda i: i == 0, held=1, mixed_k=False)
    assert ran[:3] == [(1, K), (K, K), (1, 1)]


def test_the_scheduler_expects_a_decode_only_plan_only_when_it_is_one() -> None:
    """`Scheduler._expect_decode_only` on the plans it builds (the harness checks every plan of the policy: a plan
    expected to carry decode rows alone does): requests decoding while others arrive (plans expected to carry their
    chunks, which do), arrivals while every slot is taken (expected decode-only: nothing can be admitted), and arrivals
    the arena cannot hold yet (expected to carry a chunk, decode-only: the misjudged plans `DraftCounts` counts)."""
    def run(n: int, num_pages: int, max_num_seqs: int) -> list[tuple[bool, bool]]:
        specs = [Spec(rid=i, prompt_len=24, max_tokens=40, seed=100 + i, arrive=6 * i) for i in range(n)]
        h = Harness(specs=specs, mtp_k=3, adaptive=True, mixed_draft_counts=False, max_num_seqs=max_num_seqs,
                    num_pages=num_pages, page_size=4, max_tokens=64, hybrid=False, max_model_len=128)
        h.run()
        return h.expectations

    arrivals = run(4, 256, 4)
    assert (True, True) in arrivals and (False, False) in arrivals and (False, True) not in arrivals
    full = run(4, 256, 1)  # one slot: the arrivals wait for it, and every plan with decode rows is expected alone
    assert full and all(e == (True, True) for e in full)
    short = run(2, 22, 4)  # the second request's pages come only when the first finishes
    assert (False, True) in short


def test_a_capped_bucket_runs_no_count_above_its_cap() -> None:
    """k = 7 over 1, 2, 3 and 5, decode-only times that favour 7 at every row count (`flat_ms`). Capped at 5 past 24
    rows, the buckets up to 24 rows run 7 and those past them run 5 from their first step (their deepest count) and
    never verify above it, probes and refreshes included; uncapped, every bucket runs 7."""
    for rows in (16, 24, 32, 48, 64):
        capped = DraftCounts(K7_COUNTS, K7, CAP)
        chosen, ran, _ = drive(capped, rows, SCENE7, 3 * REFRESH_EVERY, held=K7, cost=flat_ms)
        free = drive(DraftCounts(K7_COUNTS, K7), rows, SCENE7, 3 * REFRESH_EVERY, held=K7, cost=flat_ms)[0]
        assert free[-100:].count(K7) > 90, (rows, {c: free.count(c) for c in set(free)})
        if rows <= CAP[0]:
            assert capped.allowed(row_bucket(rows)) == (*K7_COUNTS, K7) and chosen[-100:].count(K7) > 90
        else:
            assert capped.allowed(row_bucket(rows)) == K7_COUNTS
            assert chosen[0] == 5 and max(chosen) == 5 and max(v for _, v, _ in ran) == 5
            assert chosen[-100:].count(5) > 90 and capped.chosen[K7] == 0
            assert all(d in (v, K7) for _, v, d in ran)  # its count, or k on a raise (the first step: held is 7)


def test_a_capped_bucket_drafts_above_its_cap_only_on_a_raise() -> None:
    """Rows that cross the cap's rows every 40 steps (16 and 32): the 32-row steps verify at most 5 and draft their
    count, or k on a raise; the first 16-row step after them verifies the 5 they hold and drafts 7 (a raise), and the
    bucket runs 7 again from the next."""
    p = DraftCounts(K7_COUNTS, K7, CAP)
    rows = lambda i: 16 if (i // 40) % 2 == 0 else 32  # noqa: E731
    chosen, ran, _ = drive(p, rows, SCENE7, 40 * 20, held=K7, cost=flat_ms)
    raises = {i for i, (c, (_, v, _)) in enumerate(zip(chosen, ran)) if c > v}
    for i, (n, v, d) in enumerate(ran):
        if row_bucket(n) > CAP[0]:
            assert v <= 5 and (d == v or (d == K7 and i in raises)), (i, n, v, d)
    late = range(40 * 10, 40 * 20)
    for i in late:
        if i % 80 == 0:  # back at 16 rows: a raise from 5, then 7
            assert ran[i] == (16, 5, K7) and ran[i + 1] == (16, K7, K7), (i, ran[i - 1:i + 2])


@pytest.mark.parametrize("mixed_k", [True, False], ids=["mixed-plans-draft-k", "mixed-plans-draft-the-count"])
def test_a_capped_bucket_verifies_at_most_its_cap_on_plans_with_prefill_rows(mixed_k) -> None:
    """Most plans carry prefill rows and one in five is decode-only, in a capped bucket: every plan verifies at most 5;
    one drafts above 5 only as a raise, while a follow waits (`DraftCounts.holds`) or as a plan with prefill rows on a
    runner whose fused graphs draft k (`mixed_k`)."""
    p = DraftCounts(K7_COUNTS, K7, CAP)
    held, deep = K7, {"raise": 0, "hold": 0, "mixed": 0}
    for i in range(2000):
        alone = i % 5 == 0
        c = p.choose(32, None, alone)
        v, d = (c, c) if c <= held else (held, K7)
        why = "raise" if c > held else None
        if c > held:
            p.raised()
        elif p.holds():
            d, why = K7, "hold"
        if not alone and mixed_k:
            d, why = K7, why or "mixed"
        assert v <= 5 and (d <= 5) == (why is None), (i, v, d, why)
        if why:
            deep[why] += 1
        acc = np.zeros(32, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(SCENE7[j - 1]) * 32)] = j
        p.observe_accept(v, acc)
        if alone:
            p.observe_cost(32, v, d, int(flat_ms(32, v, d) * 1e6))
        held = d
    assert p.chosen[K7] == 0 and deep["raise"] and deep["hold"], deep  # probes above the count: raises, then holds
    assert mixed_k or deep["raise"] + deep["hold"] < 2000 // 4, deep


@pytest.mark.parametrize("cap", [CAP, (1, 5), (64, 3)], ids=["24-5", "1-5", "64-3"])
def test_the_cap_leaves_k_5_as_it_was(cap) -> None:
    """Adaptive k = 5 over 1, 2 and 3 with the cap's count at k or above (5, any rows) runs exactly as without a cap:
    the same counts and steps on every load below; a cap whose rows cover every bucket (64, 3, at 64 rows) too."""
    loads = [(1, SCENE, None), (8, SCENE, None), (24, CHAT, None), (32, np.full(K, 0.5), None), (64, CHAT, None),
             (8, SCENE, 24), (lambda i: 16 if (i // 30) % 2 else 48, SCENE, None)]
    for rows, surv, tokens in loads:
        if cap[1] < K and (callable(rows) or rows > cap[0]):
            continue
        a = drive(DraftCounts((1, 2, 3), K, cap), rows, surv, 2 * REFRESH_EVERY + 40, tokens)
        assert a == drive(DraftCounts((1, 2, 3), K), rows, surv, 2 * REFRESH_EVERY + 40, tokens)
        p, q = DraftCounts((1, 2, 3), K, cap), DraftCounts((1, 2, 3), K)
        alone = lambda i: i % 10 in (3, 7)  # noqa: E731
        if not callable(rows):
            assert drive_plans(p, rows, surv, 600, alone, mixed_k=False) == \
                drive_plans(q, rows, surv, 600, alone, mixed_k=False)


def test_a_capped_bucket_refreshes_its_cap_and_its_neighbours_below() -> None:
    """A capped bucket settled at 3: its refresh runs 5, its deepest count (not k). Settled at 5, its refresh's
    neighbour on the turn that takes the count above is 3 below it, as there is none above (uncapped: 7)."""
    p = DraftCounts(K7_COUNTS, K7, CAP)
    b = row_bucket(64)
    for c in (*K7_COUNTS, K7):
        p.cost[(b, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
    p.surv[:] = SCENE7
    p.current[b] = 3
    chosen = [p.choose(64) for _ in range(2 * REFRESH_EVERY)]
    assert chosen[REFRESH_EVERY - 1] == 5 and chosen[2 * REFRESH_EVERY - 1] == 5 and K7 not in chosen
    for cap, above in ((CAP, 3), (None, K7)):
        p = DraftCounts(K7_COUNTS, K7, cap)
        for c in (*K7_COUNTS, K7):
            p.cost[(b, c, c)] = [cost_ms(64, c, c), MIN_STEPS]
        p.surv[:] = SCENE7
        p.current[b] = 5
        p.steps[b] = REFRESH_EVERY + REFRESH_EVERY // 2 - 1  # the second refresh: its neighbour is the one above
        assert p.choose(64) == above, cap


def test_the_scheduler_keeps_a_capped_bucket_at_its_cap() -> None:
    """The scheduler with the policy and a cap of 2 past 2 rows (k = 5 over 1 to 4): requests arriving while others
    decode, plans with prefill rows drafting their count or k: a plan whose bucket is past 2 rows verifies at most 2
    and drafts above it only as a raise, while a follow waits, or with prefill rows drafting k."""
    for mixed in (True, False):
        specs = [Spec(rid=i, prompt_len=24, max_tokens=60, seed=300 + i, arrive=5 * i) for i in range(8)]
        h = Harness(specs=specs, mtp_k=5, adaptive=True, adaptive_cap=(2, 2), mixed_draft_counts=mixed,
                    max_num_seqs=6, num_pages=512, page_size=4, max_tokens=128, hybrid=False, max_model_len=128)
        h.run()
        capped = [r for r in h.counts_run if r[0] > 2]
        assert capped and any(r[0] <= 2 for r in h.counts_run), h.counts_run
        for bucket, v, d, alone, raise_, hold in capped:
            assert v <= 2 and (d <= 2 or raise_ or hold or (not alone and not mixed)), (bucket, v, d, alone)
        p = h.sched.count_policy
        assert {v for _, v, *_ in capped} == {1, 2} and any(r[4] for r in capped) and any(r[5] for r in capped)
        assert all(v <= 2 for b, v, _ in p.cost if b > 2) and any(b > 2 for b, _, _ in p.cost)  # probed and timed
