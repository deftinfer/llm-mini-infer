#!/usr/bin/env python3
"""Statistics over the load generator's per-request records (bench/load/run.py `--records`): a ratio between two runs
paired by workload index, with a bootstrap interval; the throughput of a closed loop's window by several estimators;
and the time and the tokens of a verify step, pooled over loads.

    python3 bench/load/pair.py ratio --a A1.json --a A2.json --b B1.json --b B2.json --stat tpot-mean
    python3 bench/load/pair.py window REPORT.json [REPORT.json ...]
    python3 bench/load/pair.py steps --a A1.json --a A2.json --b B1.json --b B2.json

**ratio**: the statistic of run A over the statistic of run B on the same workload indexes. Each side's reports are
pooled (their loads with records; their measured requests); an index may appear once a side. The pairs are complete
cases: an index that either side did not serve, served with an error, or answered with fewer than `--min-tokens`
tokens (default 2) leaves both sides, and the report counts each reason (a higher `--min-tokens`, such as 100, keeps
only the indexes where both replies are long). The pairs whose prompt tokens differ are counted (`prompt_mismatch`:
two engines that tokenize a request alike report the same count). The statistics (`--stat`):
- `tpot-mean`: the mean over requests of the time per output token after the first, (e2e - TTFT) / (tokens - 1);
- `tpot-tokens`: the token-weighted time per output token, sum(e2e - TTFT) / sum(tokens - 1);
- `ttft-p50`: the median time to the first token.
The interval: `--resamples` (default 10,000) resamples of the indexes with replacement, each statistic over the same
resampled indexes on both sides, then the ratio; the percentile interval at `--level` (default 0.95), from a fixed
`--seed`. An interval that holds 1 says "within" the larger distance of its bounds from 1. Beside it, each side's
statistic over all the pairs, its mean reply tokens, its share of replies under `--short` tokens (default 50), of
`length` finishes and, for a workload with a schema, of replies that parse (`json_ok`).

**window**: for each load with records whose window is a duration (a closed or open loop, not `--requests`), over the
window [w0, w1) of length d:
- requests a second: `served_rps` (the measured requests that succeeded over d: run.py's own), `end_rps` (the
  requests that succeeded and ended inside the window, over d), `overlap_rps` (each successful request credits the share
  of its [start, end] that lies in the window, over d) and `little_rps` (Little's law: the mean successful requests in
  flight over the window over their mean end-to-end time, that of the measured ones). In a closed loop the first two
  count one stream of starts and ends, so they move together; the last two do not depend on where the window's edges
  fall in a wave of requests;
- output tokens a second: `tokens_overlap_per_s` (each successful request credits its first token where it arrived and
  its other tokens - 1 in proportion to the overlap of [first token, end] with the window, over d; None without the
  times of first tokens, as from an unstreamed run) and `tokens_served_per_s` (the tokens of the measured requests that
  succeeded, over d: run.py's own; on replies of one length it is `served_rps` times that length);
- beside them the mean reply tokens, the share of `length` finishes and the share of replies that parse.

**steps**: for each side, the loads with records and a `spec` block (tokens per verify step, run.py): the
milliseconds of a verify step, sum(e2e - TTFT) over the successful requests / the server's verify steps, and the
tokens of a verify step, sum(tokens - 1) / the verify steps, pooled over the side's loads; the ratios A / B with a
bootstrap over each side's loads (they are the unit the server counts steps in), so their intervals widen with few
loads. Meaningful at one request in flight, where a request's decode time is its own steps.

Output: a short text, or with `--json PATH` also the numbers as JSON. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STATS = ("tpot-mean", "tpot-tokens", "ttft-p50")
SHORT = 50


# -- records -----------------------------------------------------------------------------------------------------------

@dataclass
class Req:
    index: int
    turn: int
    start_s: float
    end_s: float
    ttft_ms: float | None
    e2e_ms: float | None
    tokens: int | None
    finish: str | None
    ok: bool
    measured: bool
    json_ok: bool | None
    prompt_tokens: int | None = None


def load_records(load: dict[str, Any]) -> list[Req]:
    """A load entry's records as rows."""
    r = load["records"]
    n = len(r["index"])
    jo = r.get("json_ok") or [None] * n
    pt = r.get("prompt_tokens") or [None] * n
    return [Req(r["index"][i], r["turn"][i], r["start_s"][i], r["end_s"][i], r["ttft_ms"][i], r["e2e_ms"][i],
                r["tokens"][i], r["finish"][i], r["ok"][i], r["measured"][i], jo[i], pt[i]) for i in range(n)]


def report_loads(path: Path) -> list[dict[str, Any]]:
    """The loads of a report that hold records; exits when it has none."""
    doc = json.loads(Path(path).read_text())
    loads = [ld for ld in doc.get("loads") or [] if ld.get("records")]
    if not loads:
        raise SystemExit(f"{path}: no load with records (run.py --records)")
    return loads


def side(paths: list[Path]) -> dict[int, Req]:
    """The measured first-turn requests of a side's reports by workload index; exits on an index seen twice."""
    out: dict[int, Req] = {}
    for path in paths:
        for ld in report_loads(path):
            for q in load_records(ld):
                if not q.measured or q.turn:
                    continue
                if q.index in out:
                    raise SystemExit(f"{path}: index {q.index} appears twice on one side")
                out[q.index] = q
    return out


def usable(q: Req | None, min_tokens: int) -> bool:
    return (q is not None and q.ok and q.ttft_ms is not None and q.e2e_ms is not None and q.tokens is not None
            and q.tokens >= min_tokens)


def pairs(a: dict[int, Req], b: dict[int, Req], min_tokens: int) -> tuple[list[int], dict]:
    """The complete-case indexes, and the count left out for each reason."""
    left = {"only_a": 0, "only_b": 0, "unusable_a": 0, "unusable_b": 0, "unusable_both": 0}
    keep = []
    for i in sorted(set(a) | set(b)):
        if i not in b:
            left["only_a"] += 1
        elif i not in a:
            left["only_b"] += 1
        elif not usable(a[i], min_tokens) or not usable(b[i], min_tokens):
            ua, ub = usable(a[i], min_tokens), usable(b[i], min_tokens)
            left["unusable_both" if not (ua or ub) else ("unusable_a" if not ua else "unusable_b")] += 1
        else:
            keep.append(i)
    return keep, left


# -- statistics --------------------------------------------------------------------------------------------------------

def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def statistic(name: str, reqs: list[Req]) -> float:
    """The statistic `name` (module docstring) over `reqs`."""
    if name == "tpot-mean":
        return sum((q.e2e_ms - q.ttft_ms) / (q.tokens - 1) for q in reqs) / len(reqs)
    if name == "tpot-tokens":
        return sum(q.e2e_ms - q.ttft_ms for q in reqs) / sum(q.tokens - 1 for q in reqs)
    if name == "ttft-p50":
        return median([q.ttft_ms for q in reqs])
    raise ValueError(name)


def percentile_interval(values: list[float], level: float) -> tuple[float, float]:
    """The percentile interval of `values` at `level` (nearest rank)."""
    s = sorted(values)
    n = len(s)
    k = min(n - 1, max(0, math.floor((1 - level) / 2 * n + 1e-9)))  # one count of values cut off at each end
    return s[k], s[n - 1 - k]


def verdict(lo: float, hi: float) -> str:
    """'below 1', 'above 1', or 'within ±x%' when [lo, hi] holds 1."""
    if hi < 1:
        return "below 1"
    if lo > 1:
        return "above 1"
    return f"within ±{max(1 - lo, hi - 1) * 100:.1f}%"


def paired_ratio(a: list[Req], b: list[Req], stat: str, resamples: int, seed: int, level: float) -> dict[str, Any]:
    """stat(a) / stat(b) over pairs a[i], b[i], with the bootstrap interval over resampled pairs."""
    n = len(a)
    rng = random.Random(seed)
    ratios = []
    for _ in range(resamples):
        pick = [rng.randrange(n) for _ in range(n)]
        ratios.append(statistic(stat, [a[i] for i in pick]) / statistic(stat, [b[i] for i in pick]))
    lo, hi = percentile_interval(ratios, level)
    return {"ratio": statistic(stat, a) / statistic(stat, b), "low": lo, "high": hi, "verdict": verdict(lo, hi)}


def describe(reqs: list[Req], short: int) -> dict[str, Any]:
    """A side's replies: mean tokens, the shares under `short` tokens, of `length` finishes and that parse."""
    n = len(reqs)
    parsed = [q.json_ok for q in reqs if q.json_ok is not None]
    return {"requests": n, "reply_tokens_mean": round(sum(q.tokens for q in reqs) / n, 1) if n else None,
            "short_share": round(sum(q.tokens < short for q in reqs) / n, 4) if n else None,
            "length_share": round(sum(q.finish == "length" for q in reqs) / n, 4) if n else None,
            "json_ok_share": round(sum(parsed) / len(parsed), 4) if parsed else None}


def cmd_ratio(args: argparse.Namespace) -> dict[str, Any]:
    a, b = side(args.a), side(args.b)
    keep, left = pairs(a, b, args.min_tokens)
    if len(keep) < 2:
        raise SystemExit(f"{len(keep)} complete pairs: too few for an interval")
    ra, rb = [a[i] for i in keep], [b[i] for i in keep]
    mismatch = sum(1 for x, y in zip(ra, rb, strict=True)
                   if None not in (x.prompt_tokens, y.prompt_tokens) and x.prompt_tokens != y.prompt_tokens)
    out = {"stat": args.stat, "pairs": len(keep), "left_out": left, "prompt_mismatch": mismatch,
           "resamples": args.resamples, "seed": args.seed, "level": args.level,
           "a": {"value": statistic(args.stat, ra), **describe(ra, args.short)},
           "b": {"value": statistic(args.stat, rb), **describe(rb, args.short)},
           **paired_ratio(ra, rb, args.stat, args.resamples, args.seed, args.level)}
    print(f"{args.stat}: A {out['a']['value']:.4g}, B {out['b']['value']:.4g}; A/B {out['ratio']:.4f} "
          f"[{out['low']:.4f}, {out['high']:.4f}] ({args.level:.0%}, {args.resamples:,} resamples), {out['verdict']}; "
          f"{len(keep)} pairs, {sum(left.values())} left out ({', '.join(f'{k} {v}' for k, v in left.items() if v)}); "
          f"prompt tokens differ on {mismatch}")
    for name in ("a", "b"):
        d = out[name]
        print(f"  {name.upper()}: mean reply {d['reply_tokens_mean']} tokens, under {args.short}: "
              f"{d['short_share']:.1%}, length: {d['length_share']:.1%}"
              + (f", parse: {d['json_ok_share']:.1%}" if d["json_ok_share"] is not None else ""))
    return out


# -- the window --------------------------------------------------------------------------------------------------------

def mean_in_flight(reqs: list[Req], w0: float, w1: float) -> float:
    """The requests in flight over [w0, w1), time-weighted, from each request's start and end."""
    return sum(max(0.0, min(q.end_s, w1) - max(q.start_s, w0)) for q in reqs) / (w1 - w0)


def overlap_requests(q: Req, w0: float, w1: float) -> float:
    """The share of a request's [start, end] inside [w0, w1) (all of it or none when the two are one instant)."""
    if q.end_s <= q.start_s:
        return 1.0 if w0 <= q.start_s < w1 else 0.0
    return max(0.0, min(q.end_s, w1) - max(q.start_s, w0)) / (q.end_s - q.start_s)


def overlap_tokens(q: Req, w0: float, w1: float) -> float:
    """The output tokens a successful request credits to [w0, w1): 1 where its first token arrived, then tokens - 1 in
    proportion to the overlap of [first token, end] with the window (all of them when the two are one instant)."""
    if not q.ok or q.tokens is None or q.tokens < 1 or q.ttft_ms is None:
        return 0.0
    first = q.start_s + q.ttft_ms / 1e3
    credit = 1.0 if w0 <= first < w1 else 0.0
    rest = q.tokens - 1
    if rest <= 0:
        return credit
    if q.end_s <= first:
        return credit + (rest if w0 <= q.end_s < w1 else 0.0)
    return credit + rest * max(0.0, min(q.end_s, w1) - max(first, w0)) / (q.end_s - first)


def window(load: dict[str, Any]) -> dict[str, Any] | None:
    """The estimators of one load's window (module docstring); None for a load bounded by a request count."""
    if load.get("requests") is not None:
        return None
    reqs = load_records(load)
    w0, w1 = load["records"]["window_s"]
    d = w1 - w0
    ok = [q for q in reqs if q.ok]
    served = [q for q in ok if q.measured]
    if d <= 0 or not served:
        return None
    w_ms = sum(q.e2e_ms for q in served) / len(served)
    tokens = [q.tokens for q in served if q.tokens is not None]
    parsed = [q.json_ok for q in served if q.json_ok is not None]
    timed = all(q.ttft_ms is not None for q in ok if q.tokens)
    return {
        "load": load.get("load"), "window_s": round(d, 3), "served": len(served),
        "served_rps": round(len(served) / d, 4),
        "end_rps": round(sum(w0 <= q.end_s < w1 for q in ok) / d, 4),
        "overlap_rps": round(sum(overlap_requests(q, w0, w1) for q in ok) / d, 4),
        "little_rps": round(mean_in_flight(ok, w0, w1) / (w_ms / 1e3), 4),
        "in_flight_mean": round(mean_in_flight(ok, w0, w1), 3), "e2e_mean_ms": round(w_ms, 1),
        "tokens_overlap_per_s": round(sum(overlap_tokens(q, w0, w1) for q in ok) / d, 2) if timed else None,
        "tokens_served_per_s": round(sum(tokens) / d, 2),
        "reply_tokens_mean": round(sum(tokens) / len(tokens), 1) if tokens else None,
        "length_share": round(sum(q.finish == "length" for q in served) / len(served), 4),
        "json_ok_share": round(sum(parsed) / len(parsed), 4) if parsed else None}


def cmd_window(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in args.reports:
        rows = [w for ld in report_loads(path) if (w := window(ld)) is not None]
        out[str(path)] = rows
        for w in rows:
            print(f"{path} {w['load']}: requests/s served {w['served_rps']:g}, by end {w['end_rps']:g}, overlap "
                  f"{w['overlap_rps']:g}, Little {w['little_rps']:g}; tokens/s overlap {w['tokens_overlap_per_s']}, "
                  f"served {w['tokens_served_per_s']:g}; reply {w['reply_tokens_mean']} tokens, length "
                  f"{w['length_share']:.1%}" + (f", parse {w['json_ok_share']:.1%}" if w["json_ok_share"] is not None
                                                else "") + f" ({w['served']} served over {w['window_s']:g} s)")
    return out


# -- verify steps ------------------------------------------------------------------------------------------------------

def step_sums(paths: list[Path]) -> list[tuple[float, int, int]]:
    """Per load with records and a spec block: (sum of e2e - TTFT in ms over its successful requests, its verify
    steps, its summed tokens - 1)."""
    out = []
    for path in paths:
        for ld in report_loads(path):
            spec = ld.get("spec")
            if not spec or not spec.get("verify_steps"):
                continue
            decode = sum(q.e2e_ms - q.ttft_ms for q in load_records(ld)
                         if q.ok and q.ttft_ms is not None and q.e2e_ms is not None)
            out.append((decode, spec["verify_steps"], spec["completion_tokens_minus_one"]))
    if not out:
        raise SystemExit(f"{', '.join(map(str, paths))}: no load with records and a spec block")
    return out


def pooled(loads: list[tuple[float, int, int]]) -> tuple[float, float]:
    """(ms a verify step, tokens a verify step) over the loads."""
    steps = sum(s for _, s, _ in loads)
    return sum(d for d, _, _ in loads) / steps, sum(t for _, _, t in loads) / steps


def cmd_steps(args: argparse.Namespace) -> dict[str, Any]:
    a, b = step_sums(args.a), step_sums(args.b)
    rng = random.Random(args.seed)
    ms, tok = [], []
    for _ in range(args.resamples):
        pa = pooled([a[rng.randrange(len(a))] for _ in a])
        pb = pooled([b[rng.randrange(len(b))] for _ in b])
        ms.append(pa[0] / pb[0])
        tok.append(pa[1] / pb[1])
    (ma, ta), (mb, tb) = pooled(a), pooled(b)
    out = {"loads_a": len(a), "loads_b": len(b), "resamples": args.resamples, "seed": args.seed, "level": args.level,
           "a": {"ms_per_step": ma, "tokens_per_step": ta}, "b": {"ms_per_step": mb, "tokens_per_step": tb}}
    for key, vals, ratio in (("ms_per_step", ms, ma / mb), ("tokens_per_step", tok, ta / tb)):
        lo, hi = percentile_interval(vals, args.level)
        out[key] = {"ratio": ratio, "low": lo, "high": hi, "verdict": verdict(lo, hi)}
        print(f"{key}: A {out['a'][key]:.4g}, B {out['b'][key]:.4g}; A/B {ratio:.4f} [{lo:.4f}, {hi:.4f}] "
              f"({args.level:.0%}, over {len(a)} and {len(b)} loads), {out[key]['verdict']}")
    return out


# -- the command -------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", type=Path, help="also write the numbers to this JSON file")
    both = argparse.ArgumentParser(add_help=False, parents=[common])
    both.add_argument("--a", type=Path, action="append", required=True, help="a report of side A (repeatable)")
    both.add_argument("--b", type=Path, action="append", required=True, help="a report of side B (repeatable)")
    both.add_argument("--resamples", type=int, default=10_000, help="bootstrap resamples (default: %(default)s)")
    both.add_argument("--seed", type=int, default=0, help="the bootstrap's seed (default: %(default)s)")
    both.add_argument("--level", type=float, default=0.95, help="the interval's level (default: %(default)s)")
    r = sub.add_parser("ratio", parents=[both], help="a statistic of A over B, paired by workload index")
    r.add_argument("--stat", choices=STATS, required=True)
    r.add_argument("--min-tokens", type=int, default=2,
                   help="an index where either reply has fewer tokens leaves both sides (default: %(default)s)")
    r.add_argument("--short", type=int, default=SHORT, help="the share of replies under this many tokens")
    w = sub.add_parser("window", parents=[common], help="a duration load's throughput by several estimators")
    w.add_argument("reports", type=Path, nargs="+")
    sub.add_parser("steps", parents=[both], help="ms and tokens a verify step, A over B, pooled over loads")
    args = ap.parse_args(argv)
    if args.cmd in ("ratio", "steps"):
        if args.resamples < 1:
            ap.error(f"--resamples {args.resamples}: at least 1")
        if not 0 < args.level < 1:
            ap.error(f"--level {args.level}: between 0 and 1")
    if args.cmd == "ratio" and args.min_tokens < 2:
        ap.error(f"--min-tokens {args.min_tokens}: at least 2 (a time per token needs a second token)")
    out = {"ratio": cmd_ratio, "window": cmd_window, "steps": cmd_steps}[args.cmd](args)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
