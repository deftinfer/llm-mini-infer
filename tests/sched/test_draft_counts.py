"""The draft-count policy (`sched.draft_counts.DraftCounts`) on synthetic acceptance and device times, driven by the
scheduler's rule for a count above what the rows hold (a raise: `Scheduler._schedule`): the count with the most
tokens per device-ms, hysteresis, the deterministic probes, a probe above the count measured at that count (past a
row that sat out its raise too), the climb back when acceptance rises, the rows each count fits in a tight budget,
and the survival estimate updated only where a step verified; plans with prefill rows, which time no count: a probe
waits for a decode-only plan, a bucket without one keeps its count, the scheduler's misjudged plans, the refresh on
its steps; the scheduler's expectation against the plans it builds; and a closed loop whose steps mostly carry
prefill rows, timed by their token bucket, where the count with the most tokens per device-ms is not decode-only
steps' best."""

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
    REFRESH_EVERY,
    DraftCounts,
    row_bucket,
)
from tests.support.harness import Harness, Spec

K = 5
CHAT = np.array([0.46, 0.13, 0.11, 0.10, 0.09])  # the share accepting at least j drafts
SCENE = np.array([0.87, 0.72, 0.65, 0.57, 0.50])


def cost_ms(rows: int, v: int, d: int) -> float:
    """A step's device time: a floor, then about linear in its verify tokens past it (the shape `profile_verify`
    measures), plus the drafter's passes."""
    return 22.0 + 0.15 * max(0, rows * (1 + v) - 120) + 0.03 * rows * d


def drive(p: DraftCounts, rows: int, surv: np.ndarray | Callable[[int], np.ndarray], steps: int,
          tokens: int | None = None, held: int = K) -> tuple[list[int], list[tuple[int, int, int]], int]:
    """`steps` plans of `rows` decode rows under the scheduler's rule: one count c for all of them; above what they
    hold (`held`: the last step's d) it verifies that and drafts k (a raise, `DraftCounts.raised`); `tokens` keeps the
    rows that fit at 1 + v tokens a row. Rows accept at least j drafts with probability surv[j - 1] (deterministic
    shares; a function of the step index: acceptance that changes), each step's time from `cost_ms`. Returns the counts
    chosen, the (rows, v, d) each step ran, and what the rows hold after."""
    chosen, ran = [], []
    for i in range(steps):
        s = surv(i) if callable(surv) else surv
        c = p.choose(rows, tokens)
        v, d = (c, c) if c <= held else (held, p.k)
        if c > held:
            p.raised()
        n = rows if tokens is None else min(rows, tokens // (1 + v))
        acc = np.zeros(n, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(s[j - 1]) * n)] = j
        p.observe_accept(v, acc)
        p.observe_cost(n, v, d, int(cost_ms(n, v, d) * 1e6))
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
    p = DraftCounts((1, 2, 3), K)
    chosen = drive(p, 32, np.full(K, 0.5), EXPLORE_EVERY * MIN_STEPS * 3)[0]
    assert chosen[0] == K and set(chosen) == {1, 2, 3, K}
    assert all(p.measured(row_bucket(32), c) for c in (1, 2, 3, K))
    probes = [i for i, c in enumerate(chosen) if c != K]
    assert all(i % EXPLORE_EVERY == EXPLORE_EVERY - 1 for i in probes)  # one step in every EXPLORE_EVERY


def test_hysteresis_keeps_a_count_whose_rival_gains_too_little() -> None:
    p = DraftCounts((3,), K)
    b = row_bucket(16)
    p.surv[:] = 0.5
    p.cost[(b, K, K)] = [10.0, MIN_STEPS]
    # count 3's rate is a hair above 5's: within the hysteresis, k stays
    r5 = 16 * (1 + 0.5 * K) / 10.0
    p.cost[(b, 3, 3)] = [16 * (1 + 0.5 * 3) / (r5 * (1 + HYSTERESIS / 2)), MIN_STEPS]
    p.steps[b] = 1  # past the first probe phase
    assert p.choose(16) == K
    p.cost[(b, 3, 3)] = [16 * (1 + 0.5 * 3) / (r5 * (1 + 2 * HYSTERESIS)), MIN_STEPS]
    assert p.choose(16) == 3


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
    """A step of v drafts adds its rows to the first v positions alone; a position past them keeps no evidence and is
    capped by the last one verified (a survival never rises with depth)."""
    p = DraftCounts((1, 2), K)
    p.observe_accept(2, np.array([0, 0, 1, 2]))
    assert (p.held_rows[:2] == 4).all() and (p.held_rows[2:] == 0).all()
    assert p.surv[0] == (2 + PRIOR_ROWS) / (4 + PRIOR_ROWS) and p.surv[1] == (1 + PRIOR_ROWS) / (4 + PRIOR_ROWS)
    assert (p.surv[2:] == p.surv[1]).all()  # positions 3 to 5: their prior, capped
    before = p.surv.copy()
    p.observe_accept(0, np.array([]))  # nothing verified: nothing moves
    assert (p.surv == before).all()
    p.observe_cost(4, 2, 2, 0)  # no device time: nothing recorded
    assert not p.cost


def test_a_positions_evidence_ages_while_the_count_runs_below_it() -> None:
    """Evidence decays at every verify step: a position measured low at k and then no longer verified drifts back
    towards the optimistic prior, while the positions still verified keep their measured share."""
    p = DraftCounts((1, 2, 3), K)
    for _ in range(100):  # k: 64 rows, half accept one draft, none two
        p.observe_accept(K, np.r_[np.zeros(32, np.int64), np.ones(32, np.int64)])
    low = p.surv.copy()
    assert abs(low[0] - 0.5) < 0.02 and (low[1:] < 0.02).all()
    for _ in range(400):  # count 1 from here on: positions 2 to 5 are not verified
        p.observe_accept(1, np.r_[np.zeros(32, np.int64), np.ones(32, np.int64)])
    assert abs(p.surv[0] - 0.5) < 0.02 and (p.surv[1:] > 0.4).all()  # back to the prior, capped by s_1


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


# A closed loop at 32 decode rows of scene-like requests: 230 output tokens a request, its successor's 285 prefill
# tokens and one image in the next plan; a decode-only step costs 30.2 + 3.675 v + its drafts' sampling, a step with
# prefill rows its forward by token bucket (the GEMMs' wave past 512 tokens), its sampling at its drafts and the encoder
# (the shapes measured on a 31B FP8 target at 32 rows)
LOOP_SURV = np.array([0.85, 0.696, 0.621, 0.525, 0.476, 0.394, 0.357])
LOOP_FORWARD = {256: 28.4, 384: 51.1, 512: 74.3, 640: 96.5, 768: 108.9, 896: 119.3, 1024: 132.3, 1152: 156.4,
                1280: 166.4, 1408: 179.7, 1536: 190.0, 1664: 200.0, 1792: 210.0, 1920: 220.0, 2048: 230.0}
LOOP_BUCKETS = (16, 32, 64, 128, *sorted(LOOP_FORWARD))


def loop_bucket(tokens: int) -> int:
    return next(t for t in LOOP_BUCKETS if tokens <= t)


def drive_loop(p: DraftCounts | None, steps: int, fixed: int = 0, whole: bool = True) -> tuple[float, list[int]]:
    """`steps` plans of the closed loop under `p` (or the fixed count `fixed` on the same k = 7 server), the policy
    told each plan's explicit rows and its time when `whole` (else only its decode-only steps' times, the old prices).
    Returns tokens per device-ms over the last half and the counts verified."""
    k, rows, held, produced, arrivals = 7, 32, 7, 0.0, 0
    toks = ms = 0.0
    ran = []
    for i in range(steps):
        alone = arrivals == 0
        c = fixed or p.choose(rows, None, alone)
        v, d = (c, c) if c <= held else (held, k)
        if p is not None and c > held:
            p.raised()
        elif p is not None and p.holds():
            d = k
        smp = 1.17 * d + 0.15
        if alone:
            t = 30.2 + 3.675 * v + smp
        else:
            t = LOOP_FORWARD[loop_bucket(rows * (1 + v) + 285 * arrivals)] + smp + 5.0 * arrivals
        acc = np.zeros(rows, np.int64)
        for j in range(1, v + 1):
            acc[: round(float(LOOP_SURV[j - 1]) * rows)] = j
        if p is not None:
            p.observe_accept(v, acc)
            if alone:
                p.observe_cost(rows, v, d, int(t * 1e6), True, p.last_bucket)
            if whole:
                p.observe_plan(p.last_bucket, rows, arrivals)
                if not alone:
                    p.observe_mixed(rows, rows * (1 + v) + 285 * arrivals, v, d, arrivals, int(t * 1e6),
                                    int(smp * 1e6), int(5.0 * arrivals * 1e6))
        out = rows + float(acc.sum())
        if i >= steps // 2:
            toks, ms = toks + out, ms + t
        produced += out
        arrivals = int(produced // 230)
        produced -= 230 * arrivals
        held = d
        ran.append(v)
    return toks / ms, ran


def test_a_count_is_priced_by_the_whole_step_it_makes() -> None:
    """In the closed loop, about half of the steps carry an arrival's prefill. Decode-only steps price count 7 best,
    but a step at 7 with an arrival crosses into the next token bucket (32 x 8 + 285 > 512 tokens), so fixed count 5
    delivers the most tokens per device-ms over all steps. Priced by decode-only steps alone (as before) the policy
    settles on 7; priced by the steps its load makes (the arrivals a plan, scaled by the count's tokens; each
    arrival's prefill tokens in the token bucket of the step) it settles on 5, within 1% of fixed 5's rate."""
    fixed = {c: drive_loop(None, 3000, fixed=c)[0] for c in (3, 5, 7)}
    assert max(fixed, key=fixed.get) == 5 and fixed[5] > 1.05 * fixed[7]
    common = dict(token_buckets=LOOP_BUCKETS, budget=2048, row_tokens=31618, grid=64, mixed_draft_counts=True)
    old_rate, old = drive_loop(DraftCounts((1, 2, 3, 5), 7, **common), 3000, whole=False)
    assert old[-1000:].count(7) > 900, {c: old[-1000:].count(c) for c in set(old[-1000:])}
    rate, ran = drive_loop(DraftCounts((1, 2, 3, 5), 7, **common), 3000)
    assert ran[-1000:].count(5) > 950, {c: ran[-1000:].count(c) for c in set(ran[-1000:])}
    assert rate > 0.99 * fixed[5] > old_rate


def test_without_prefill_rows_the_whole_step_price_is_the_decode_only_one() -> None:
    """A bucket whose plans carry no explicit rows prices its counts by decode-only steps, as before; so does one whose
    plans carried a burst (one plan of 8 explicit rows, timed once): its cells are too few to price the steps its load
    makes, so every count keeps its decode-only rate and the choices are the same as without the plans' observations."""
    def run(whole: bool, burst: bool) -> list[int]:
        p = DraftCounts((1, 2, 3), K, token_buckets=LOOP_BUCKETS, budget=2048, row_tokens=31618)
        chosen = []
        held = K
        for i in range(400):
            alone = not (burst and i == 100)
            c = p.choose(32, None, alone)
            v, d = (c, c) if c <= held else (held, K)
            if c > held:
                p.raised()
            elif p.holds():
                d = K
            acc = np.zeros(32, np.int64)
            for j in range(1, v + 1):
                acc[: round(float(CHAT[j - 1]) * 32)] = j
            p.observe_accept(v, acc)
            if alone:
                p.observe_cost(32, v, d, int(cost_ms(32, v, d) * 1e6), True, p.last_bucket)
            if whole:
                p.observe_plan(p.last_bucket, 32, 0 if alone else 8)
                if not alone:
                    p.observe_mixed(32, 32 * (1 + v) + 8 * 285, v, d, 8, int(80e6), int(5e6), 0)
            held = d
            chosen.append(c)
        return chosen

    assert run(True, False) == run(False, False)
    assert run(True, True) == run(False, True)


def test_a_bucket_climbs_back_when_its_plans_carry_prefill_rows() -> None:
    """Decode-only plans at a twentieth of the loop's acceptance bring the bucket down to count 1; then the closed
    loop's arrivals start, at the loop's acceptance. The counts above 1 have no cells of their own on plans with
    explicit rows (a probe there would be a raise): they are estimated from count 1's, so the bucket climbs, measures
    them, and settles on 5 as a fresh one does."""
    common = dict(token_buckets=LOOP_BUCKETS, budget=2048, row_tokens=31618, grid=64, mixed_draft_counts=True)
    p = DraftCounts((1, 2, 3, 5), 7, **common)
    held = 7
    for _ in range(1500):
        c = p.choose(32, None, True)
        v, d = (c, c) if c <= held else (held, 7)
        if c > held:
            p.raised()
        elif p.holds():
            d = 7
        acc = np.zeros(32, np.int64)
        for j in range(1, v + 1):
            acc[: round(0.05 * float(LOOP_SURV[j - 1]) * 32)] = j
        p.observe_accept(v, acc)
        p.observe_cost(32, v, d, int((30.2 + 3.675 * v + 1.17 * d + 0.15) * 1e6), True, p.last_bucket)
        p.observe_plan(p.last_bucket, 32, 0)
        held = d
    assert p.current[32] == 1
    _, ran = drive_loop(p, 3000)
    assert ran[:500].count(5) > 400, {c: ran[:500].count(c) for c in set(ran[:500])}  # before, 1 for ~1,900 plans
    assert ran[-1000:].count(5) > 900, {c: ran[-1000:].count(c) for c in set(ran[-1000:])}
