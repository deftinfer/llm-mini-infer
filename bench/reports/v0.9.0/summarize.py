"""Derives summary.md and summary.json from the files in this folder.

Usage: python3 bench/reports/v0.9.0/summarize.py [--check]

It reads runs/, manifests/, control/ and queue/ beside the script and writes summary.json (the numbers) and summary.md
(the tables) next to them. With --check it writes nothing and exits 1 if either file would change. Standard library
and the repository's bench/load/pair.py, which holds the definitions: the ratio of two runs paired by workload index
with its bootstrap interval, the estimators of a closed loop's window, and the time and tokens of a verify step.
Deterministic: every bootstrap takes 10,000 resamples from seed 0 and reads the 95% percentile interval.

Every ratio is taken inside one host. The hosts `h1`, `h2` and `h3` each ran both engines on their cells; `h4` and
`q-vllm` (one machine) hold the validation: vLLM's own image against its venv, the earlier vLLM release, and vLLM at
its recipe's draft count. No table divides one host's number by another's but the vendor-image check (vLLM against
vLLM, `h4` and `q-vllm`), which first applies the two GPU controls' ratio and says so.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import statistics
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIR_PATH = Path(__file__).resolve().parents[3] / "bench" / "load" / "pair.py"

RESAMPLES, SEED, LEVEL = 10_000, 0, 0.95
SHORT, LONG = 50, 100  # a reply under SHORT tokens is short; the long-reply row keeps pairs with both at least LONG
MIN_LONG_PAIRS = 30  # the long-reply row is left out below this many pairs
VENDOR_BOUND = 0.05  # the vendor-image check passes within this distance of 1

# host -> (model folder, the workloads that are cells on it)
CELLS = {"h1": ("gemma", ("scene",)), "h2": ("gemma", ("chat",)), "h3": ("qwen", ("scene", "chat"))}
MODEL_NAMES = {"gemma": "Gemma 4", "qwen": "Qwen3.8"}
OURS, VLLM = "llm-mini-infer", "vLLM v0.34.0"
MIN_LOADS = 5  # the fewest loads a side for an interval over loads
ENGINE_NAMES = {"ours": OURS, "vllm": VLLM}
REQ = ("served_rps", "end_rps", "overlap_rps", "little_rps")
TOK = ("tokens_overlap_per_s", "tokens_served_per_s")
ESTIMATOR_NAMES = {"served_rps": "served", "end_rps": "by end", "overlap_rps": "overlap", "little_rps": "Little",
                   "tokens_overlap_per_s": "overlap", "tokens_served_per_s": "served"}


def load_pair():
    sys.dont_write_bytecode = True  # a summary leaves no cache file beside pair.py
    spec = importlib.util.spec_from_file_location("bench_load_pair", PAIR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_load_pair"] = mod  # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


pair = load_pair()


# -- the folder ------------------------------------------------------------------------------------------------------

@cache
def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def report(host: str, model: str, family: str, unit: str, load: str) -> Path | None:
    p = HERE / "runs" / host / model / family / unit / f"{load}.json"
    return p if p.exists() else None


def manifests(host: str) -> list[tuple[str, str, str, dict]]:
    """(model, family, unit, manifest) of every unit of a host, sorted."""
    out = []
    for p in sorted((HERE / "manifests" / host).glob("*/*/*.json")):
        model, family = p.parts[-3:-1]
        out.append((model, family, p.stem, read(p)))
    return out


def round_units(host: str, model: str, engine: str, extensions: bool = True) -> list[str]:
    """An engine's units of the round on a host, in order: its two servers, then the chat extensions' servers."""
    pattern = re.compile(rf"^(r1|x\d+)-{engine}-\d+$" if extensions else rf"^r1-{engine}-\d+$")
    return sorted(p.name for p in (HERE / "runs" / host / model / "A1").iterdir() if pattern.match(p.name))


def reports(host: str, model: str, units: list[str], load: str) -> list[tuple[str, Path]]:
    return [(u, p) for u in units if (p := report(host, model, "A1", u, load))]


# -- 1 in flight -----------------------------------------------------------------------------------------------------

def paired(a_paths: list[Path], b_paths: list[Path], stat: str, min_tokens: int = 2) -> dict | None:
    """stat(A) / stat(B) over the prompts both sides answered, paired by workload index, with its interval."""
    if not a_paths or not b_paths:
        return None
    a, b = pair.side(a_paths), pair.side(b_paths)
    keep, left = pair.pairs(a, b, min_tokens)
    if len(keep) < 2:
        return None
    ra, rb = [a[i] for i in keep], [b[i] for i in keep]
    out = pair.paired_ratio(ra, rb, stat, RESAMPLES, SEED, LEVEL)
    mismatch = sum(1 for x, y in zip(ra, rb, strict=True)
                   if None not in (x.prompt_tokens, y.prompt_tokens) and x.prompt_tokens != y.prompt_tokens)
    return {"stat": stat, "min_tokens": min_tokens, "pairs": len(keep), "left_out": sum(left.values()), "left": left,
            "prompt_mismatch": mismatch, "a": pair.statistic(stat, ra), "b": pair.statistic(stat, rb),
            "a_replies": pair.describe(ra, SHORT), "b_replies": pair.describe(rb, SHORT), **out,
            "half_width": max(out["ratio"] - out["low"], out["high"] - out["ratio"])}


def long_pairs(a_paths: list[Path], b_paths: list[Path]) -> int:
    return len(pair.pairs(pair.side(a_paths), pair.side(b_paths), LONG)[0])


def verify_steps(a: list[tuple[str, Path]], b: list[tuple[str, Path]]) -> dict:
    """The time and the tokens of a verify step, per load and pooled: A over B, with a bootstrap over each side's
    loads."""
    sa, sb = pair.step_sums([p for _, p in a]), pair.step_sums([p for _, p in b])
    if len(sa) != len(a) or len(sb) != len(b):
        raise SystemExit("a report without exactly one load with a spec block")
    rng = random.Random(SEED)
    ms, tok = [], []
    for _ in range(RESAMPLES):
        pa = pair.pooled([sa[rng.randrange(len(sa))] for _ in sa])
        pb = pair.pooled([sb[rng.randrange(len(sb))] for _ in sb])
        ms.append(pa[0] / pb[0])
        tok.append(pa[1] / pb[1])
    (ma, ta), (mb, tb) = pair.pooled(sa), pair.pooled(sb)
    out = {"a": {"ms": ma, "tokens": ta, "loads": [{"unit": u, "ms": d / s, "tokens": t / s}
                                                  for (u, _), (d, s, t) in zip(a, sa, strict=True)]},
           "b": {"ms": mb, "tokens": tb, "loads": [{"unit": u, "ms": d / s, "tokens": t / s}
                                                  for (u, _), (d, s, t) in zip(b, sb, strict=True)]}}
    for key, values, ratio in (("ms_ratio", ms, ma / mb), ("tokens_ratio", tok, ta / tb)):
        lo, hi = pair.percentile_interval(values, LEVEL)
        out[key] = {"ratio": ratio, "low": lo, "high": hi}
    return out


def one_in_flight(host: str, model: str, kind: str) -> dict:
    ours, vllm = round_units(host, model, "ours"), round_units(host, model, "vllm")
    a, b = reports(host, model, ours, f"{kind}-c1"), reports(host, model, vllm, f"{kind}-c1")
    pa, pb = [p for _, p in a], [p for _, p in b]
    out: dict = {"units": {"ours": [u for u, _ in a], "vllm": [u for u, _ in b]}}
    if kind == "scene":
        out["tpot"] = paired(pa, pb, "tpot-tokens")
        out["long_pairs"] = long_pairs(pa, pb)
        out["tpot_long"] = paired(pa, pb, "tpot-tokens", LONG) if out["long_pairs"] >= MIN_LONG_PAIRS else None
    else:
        out["tpot"] = paired(pa, pb, "tpot-mean")
        first_a = [p for u, p in a if u.startswith("r1-")]
        first_b = [p for u, p in b if u.startswith("r1-")]
        out["tpot_first_look"] = paired(first_a, first_b, "tpot-mean") if len(first_a) < len(pa) else None
    out["ttft"] = paired(pa, pb, "ttft-p50")
    out["steps"] = verify_steps(a, b)
    return out


# -- 64 in flight ----------------------------------------------------------------------------------------------------

def windows(host: str, model: str, family: str, units: list[str], load: str) -> list[dict]:
    rows = []
    for u in units:
        p = report(host, model, family, u, load)
        for ld in read(p)["loads"] if p else []:
            if w := pair.window(ld):
                rows.append({"unit": u, **w})
    return rows


def saturation(rows: dict[str, list[dict]], load: str) -> dict:
    """The saturation rule over two engines' servers: per kind (requests a second, tokens a second) each estimator's
    ratio of the engines' means; the band, the larger of half the largest relative range of an engine's servers on
    any estimator and half the distance between the largest and the smallest estimator ratio (`end_rps`, which
    counts the same stream as `served_rps`, and on chat `tokens_served_per_s`, which is `served_rps` times a fixed
    reply length, are no second estimators); the stated ratio is the overlap estimator's. An engine is ahead in a kind
    when the band around the stated ratio excludes 1; the cell ranks when it is ahead in both kinds on the same
    side."""
    out: dict = {}
    for kind, keys, head in (("requests", REQ, "overlap_rps"), ("tokens", TOK, "tokens_overlap_per_s")):
        ratios, ranges = {}, []
        for k in keys:
            va, vb = [w[k] for w in rows["ours"]], [w[k] for w in rows["vllm"]]
            ratios[k] = statistics.mean(va) / statistics.mean(vb)
            ranges += [(max(v) - min(v)) / statistics.mean(v) for v in (va, vb) if len(v) > 1]
        independent = [ratios[k] for k in ratios
                       if k != "end_rps" and not (k == "tokens_served_per_s" and load.startswith("chat"))]
        spread = (max(independent) - min(independent)) / 2 if len(independent) > 1 else 0.0
        band = max([r / 2 for r in ranges] + [spread])
        stated = ratios[head]
        lo, hi = stated - band, stated + band
        within = f"within ±{max(1 - lo, hi - 1) * 100:.1f}%"
        verdict = f"{OURS} ahead" if lo > 1 else ("vLLM ahead" if hi < 1 else within)
        out[kind] = {"ratios": ratios, "server_ranges": ranges, "estimator_spread": spread, "band": band,
                     "stated": stated, "low": lo, "high": hi, "verdict": verdict,
                     "ours_mean": statistics.mean(w[head] for w in rows["ours"]),
                     "vllm_mean": statistics.mean(w[head] for w in rows["vllm"])}
    sides = {v["verdict"] for v in out.values()}
    ahead = all(v["verdict"].endswith("ahead") for v in out.values())
    out["ranks"] = sides.pop() if len(sides) == 1 and ahead else None
    return out


def sixty_four(host: str, model: str, kind: str) -> dict:
    load = f"{kind}-c64"
    rows = {e: windows(host, model, "A1", round_units(host, model, e, extensions=False), load) for e in ENGINE_NAMES}
    return {"servers": rows, "rule": saturation(rows, load)}


def loads_ok() -> dict:
    """Every load of every run report and every manifest's status, read: a failed or dropped request, an error, a
    record that is not ok or a unit whose status is not ok stops the summary, naming the file."""
    reports_n = loads_n = requests_n = 0
    for p in sorted((HERE / "runs").glob("*/*/*/*/*.json")):
        if not re.fullmatch(r".+-c\d+(-repeat)?", p.stem):  # run.py's reports: <workload>-c<N>, and the repeats
            continue
        reports_n += 1
        for ld in read(p)["loads"]:
            loads_n += 1
            requests_n += ld["ok"]
            ok = (ld.get("records") or {}).get("ok")
            if ld["failed"] or ld["dropped"] or ld["errors"] or (ok is not None and not all(ok)):
                raise SystemExit(f"{p.relative_to(HERE)}: a failed or dropped request, or an error")
    units = 0
    for p in sorted((HERE / "manifests").glob("*/*/*/*.json")):
        units += 1
        if read(p)["status"] != "ok":
            raise SystemExit(f"{p.relative_to(HERE)}: status {read(p)['status']}")
    return {"reports": reports_n, "loads": loads_n, "requests_ok": requests_n, "failed": 0, "dropped": 0,
            "units": units}


# -- repeats, start-up, queue ----------------------------------------------------------------------------------------

def answers(host: str, model: str, unit: str, load: str) -> dict | None:
    p = report(host, model, "A1", unit, load)
    return read(p)["loads"][0]["answers"] if p else None


def repeats() -> list[dict]:
    """Indexes 0 to 49 again on an engine's second server against its first server's answers, by digest. The reference
    of a repeat is the first server's load of the same workload, or its 50 prompts run under the repeat's name where
    the first server ran that workload only so (chat on `h1`)."""
    rows = []
    for host, (model, _) in CELLS.items():
        for engine in ENGINE_NAMES:
            first, second = f"r1-{engine}-1", f"r1-{engine}-2"
            for kind in ("scene", "chat"):
                rep = answers(host, model, second, f"{kind}-c1-repeat")
                if rep is None:
                    continue
                ref_load = f"{kind}-c1"
                ref = answers(host, model, first, ref_load)
                if ref is None:
                    ref_load = f"{kind}-c1-repeat"
                    ref = answers(host, model, first, ref_load)
                common = sorted(set(rep) & set(ref), key=int)
                differ = [{"index": int(i), "tokens_first": ref[i][1], "tokens_second": rep[i][1]}
                          for i in common if rep[i][0] != ref[i][0]]
                rows.append({"host": host, "model": model, "engine": engine, "workload": kind, "reference": ref_load,
                             "common": len(common), "identical": len(common) - len(differ), "differ": differ})
    return rows


def startup() -> list[dict]:
    rows = []
    for host in CELLS:
        for model, family, unit, m in manifests(host):
            if family != "D":
                continue
            s = m["startup"]
            rows.append({"host": host, "model": model, "engine": unit,
                         "cold_ready_s": s["cold"]["ready_s"], "cold_first_answer_s": s["cold"]["first_answer_s"],
                         "warm_ready_s": s["ready_s"], "warm_first_answer_s": s["first_answer_s"],
                         "cache_entries_removed": sum(w["removed"] for w in s["wiped"]),
                         "weights_advised_out_bytes": sum(e["bytes"] for e in s["evicted"]),
                         "deviations": m["deviations"]})
    return rows


def queue() -> list[dict]:
    rows = []
    for host, (_, kinds) in CELLS.items():
        doc = read(HERE / "queue" / f"{host}.json")
        for unit_path, loads in sorted(doc["units"].items()):
            for load, q in loads.items():
                rows.append({"host": host, "unit": unit_path, "load": load, "cell": load.split("-")[0] in kinds, **q})
    return rows


# -- clocks, controls, resolved settings -----------------------------------------------------------------------------

def load_kind(name: str) -> str:
    return "64 in flight" if "c64" in name else "1 in flight"


def clocks() -> dict[str, dict]:
    """Each load's median SM clock and power from the manifests, and its distance from the median clock of its host's
    loads of the same kind (1 or 64 in flight; the smoke units' five requests are left out of that median)."""
    out = {}
    for host in sorted(p.name for p in (HERE / "manifests").iterdir()):
        rows = []
        for model, family, unit, m in manifests(host):
            for ld in m.get("loads") or []:
                if ld.get("sm_mhz_median") is None:
                    continue
                rows.append({"model": model, "family": family, "unit": unit, "load": ld["name"],
                             "kind": load_kind(ld["name"]), "sm_mhz_median": ld["sm_mhz_median"],
                             "power_w_median": ld.get("power_w_median"), "seconds": ld.get("seconds"),
                             "in_median": not unit.startswith("smoke")})
        medians = {}
        for kind in sorted({r["kind"] for r in rows}):
            sel = [r["sm_mhz_median"] for r in rows if r["kind"] == kind and r["in_median"]]
            medians[kind] = {"loads": len(sel), "median_mhz": statistics.median(sel), "low_mhz": min(sel),
                             "high_mhz": max(sel)}
        for r in rows:
            r["off"] = r["sm_mhz_median"] / medians[r["kind"]]["median_mhz"] - 1
        out[host] = {"medians": medians, "loads": rows}
    return out


def controls() -> dict[str, list[dict]]:
    """The GPU control (the GPU alone: bf16 and fp8 matrix products, a copy) at each host's labels, against its
    start."""
    out = {}
    for host in sorted({p.name.rsplit("-", 1)[0] for p in (HERE / "control").glob("*.json")}):
        base, rows = None, []
        for label in ("start", "middle", "end"):
            p = HERE / "control" / f"{host}-{label}.json"
            if not p.exists():
                continue
            ph = read(p)["phases"]
            values = {"bf16_tflops": ph["bf16"]["tflops"], "fp8_tflops": ph["fp8"]["tflops"],
                      "copy_gbs": ph["copy"]["gbs"]}
            base = base or values
            rows.append({"label": label, **values, **{f"{k}_vs_start": v / base[k] - 1 for k, v in values.items()},
                         "sm_mhz_median": [ph[k]["sm_mhz_median"] for k in ("bf16", "fp8", "copy")],
                         "power_w_median": [ph[k]["power_w_median"] for k in ("bf16", "fp8", "copy")]})
        out[host] = rows
    return out


def kernel_label(value: object) -> str:
    """A manifest's fp8_kernel: vLLM's kernel class, or llm-mini-infer's shape rules by backend."""
    if isinstance(value, list):
        backends = sorted({str(rule.get("backend")) for rule in value})
        return f"{', '.join(backends)} ({len(value)} shape rules)"
    return str(value)


def resolved() -> list[dict]:
    """Each arm's resolved settings, one row for the units of a host, model and engine that resolved alike."""
    groups: dict[tuple, dict] = {}
    for host in sorted(p.name for p in (HERE / "manifests").iterdir()):
        for model, family, unit, m in manifests(host):
            r = m["resolved"]
            row = {"host": host, "model": model, "engine": m["engine"], "version": m["versions"].get("vllm"),
                   "attention_backend": r["attention_backend"], "fp8_kernel": kernel_label(r["fp8_kernel"]),
                   "kv_tokens": r["kv_tokens"], "tokens_a_step": r["chunk_tokens"],
                   "batch_invariant_active": r["batch_invariant_active"], "draft_count": m["k"],
                   "context": r["context"], "max_running_requests": r["max_running_requests"],
                   "memory_fraction": r["memory_fraction"]}
            key = tuple(row.values())
            groups.setdefault(key, {**row, "units": []})["units"].append(f"{family}/{unit}")
    return list(groups.values())


# -- the validation --------------------------------------------------------------------------------------------------

def vendor_image() -> dict:
    """vLLM's own image (`q-vllm`) against its venv on the GPU tests' image (`h4`), one machine: the token-weighted
    time per output token over the scene indexes both served, paired by index, after the hosts' GPU control ratio
    (the mean of the bf16 and fp8 throughput ratios of the two start controls, `h4` over `q-vllm`). The check passes
    when venv / (image / ratio) is within 5% of 1."""
    venv = report("h4", "gemma", "A1", "r1-vllm-1", "scene-c1")
    image = report("q-vllm", "gemma", "Q", "vllm", "scene-c1")
    qc, mc = read(HERE / "control" / "q-vllm-start.json")["phases"], read(HERE / "control" / "h4-start.json")["phases"]
    host_ratio = (mc["bf16"]["tflops"] / qc["bf16"]["tflops"] + mc["fp8"]["tflops"] / qc["fp8"]["tflops"]) / 2
    raw = paired([venv], [image], "tpot-tokens")
    deviation = raw["a"] / (raw["b"] / host_ratio) - 1
    a, b = pair.side([venv]), pair.side([image])
    keep = pair.pairs(a, b, 2)[0]
    va, vb = read(venv)["loads"][0]["answers"], read(image)["loads"][0]["answers"]
    same = sum(1 for i in keep if va[str(i)][0] == vb[str(i)][0])
    return {"raw": raw, "host_ratio": host_ratio, "deviation": deviation, "bound": VENDOR_BOUND,
            "verdict": "pass" if abs(deviation) <= VENDOR_BOUND else "fail", "identical_answers": same,
            "kv_tokens": {"venv": read(HERE / "manifests/h4/gemma/A1/r1-vllm-1.json")["resolved"]["kv_tokens"],
                          "image": read(HERE / "manifests/q-vllm/gemma/Q/vllm.json")["resolved"]["kv_tokens"]}}


def anchor() -> list[dict]:
    """vLLM v0.33.0 (the anchor unit) over vLLM v0.34.0's first server on `h4`, at 1 in flight, paired by index."""
    rows = []
    for model in ("gemma", "qwen"):
        for kind, stat in (("scene", "tpot-tokens"), ("chat", "tpot-mean")):
            a, b = (report("h4", model, "A1", u, f"{kind}-c1") for u in ("anchor-v033", "r1-vllm-1"))
            rows.append({"model": model, "workload": kind, **paired([a], [b], stat)})
    return rows


def side_row() -> dict:
    """vLLM v0.34.0 at its recipe's draft count (4) over the same release at the count of the cells (5), on `h4`."""
    k4, k5 = report("h4", "gemma", "B", "vllm-k4", "scene-c1"), report("h4", "gemma", "A1", "r1-vllm-1", "scene-c1")
    return {"tpot": paired([k4], [k5], "tpot-tokens"),
            "c64": {"k4": windows("h4", "gemma", "B", ["vllm-k4"], "scene-c64"),
                    "k5": windows("h4", "gemma", "A1", ["r1-vllm-1"], "scene-c64")}}


def host_digests() -> list[dict]:
    """vLLM v0.34.0's answers on a cell's host against `h4`'s for the same indexes (the first servers)."""
    rows = []
    for host, model, kind in (("h1", "gemma", "scene"), ("h2", "gemma", "chat"),
                              ("h3", "qwen", "scene"), ("h3", "qwen", "chat")):
        here = answers(host, model, "r1-vllm-1", f"{kind}-c1")
        there = answers("h4", model, "r1-vllm-1", f"{kind}-c1")
        common = sorted(set(here) & set(there), key=int)
        rows.append({"host": host, "model": model, "workload": kind, "common": len(common),
                     "identical": sum(1 for i in common if here[i][0] == there[i][0]),
                     "tokens_equal": sum(1 for i in common if here[i][1] == there[i][1]),
                     "finish_equal": sum(1 for i in common if here[i][2] == there[i][2])})
    return rows


# -- everything ------------------------------------------------------------------------------------------------------

def compute() -> dict:
    cells = {}
    for host, (model, kinds) in CELLS.items():
        cells[host] = {"model": model,
                       "one_in_flight": {k: one_in_flight(host, model, k) for k in kinds},
                       "sixty_four_in_flight": {k: sixty_four(host, model, k) for k in kinds}}
    return {"method": {"resamples": RESAMPLES, "seed": SEED, "level": LEVEL, "short_reply_tokens": SHORT,
                       "long_reply_tokens": LONG, "ratio": "llm-mini-infer over vLLM v0.34.0, inside one host"},
            "loads": loads_ok(), "cells": cells, "startup": startup(), "repeats": repeats(), "queue": queue(),
            "clocks": clocks(), "controls": controls(), "resolved": resolved(),
            "validation": {"vendor_image": vendor_image(), "anchor": anchor(), "side_row": side_row(),
                           "host_digests": host_digests()}}


def rounded(o: object) -> object:
    """The numbers as summary.json holds them: floats at six decimals."""
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [rounded(v) for v in o]
    return o


# -- summary.md ------------------------------------------------------------------------------------------------------

def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]


def share(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def signed(x: float) -> str:
    return f"{x:+.1%}"


def interval(r: dict) -> str:
    return f"{r['ratio']:.4f} [{r['low']:.4f}, {r['high']:.4f}]"


C1_HEADER = ["cell", "A", "B", "A / B [95%]", "half-width", "verdict", "pairs", "left out", "prompt tokens differ",
             "reply tokens, A / B", "replies under 50 tokens, A / B", "replies that parse, A / B"]


def c1_row(title: str, r: dict | None) -> list[str]:
    if r is None:
        return [title] + ["-"] * (len(C1_HEADER) - 1)
    da, db = r["a_replies"], r["b_replies"]
    return [title, f"{r['a']:.3f}", f"{r['b']:.3f}", interval(r), f"±{r['half_width'] * 100:.1f}%", r["verdict"],
            str(r["pairs"]), str(r["left_out"]), str(r["prompt_mismatch"]),
            f"{da['reply_tokens_mean']} / {db['reply_tokens_mean']}",
            f"{share(da['short_share'])} / {share(db['short_share'])}",
            f"{share(da['json_ok_share'])} / {share(db['json_ok_share'])}"]


def steps_lines(kind: str, s: dict, a_name: str, b_name: str) -> list[str]:
    rows = []
    for name, side in ((a_name, s["a"]), (b_name, s["b"])):
        rows += [[name, ld["unit"], f"{ld['ms']:.2f}", f"{ld['tokens']:.3f}"] for ld in side["loads"]]
        rows.append([name, f"pooled, {len(side['loads'])} loads", f"{side['ms']:.2f}", f"{side['tokens']:.3f}"])
    lines = table(["engine", "load (its unit)", "ms a verify step", "tokens a verify step"], rows)
    m, t = s["ms_ratio"], s["tokens_ratio"]
    na, nb = len(s["a"]["loads"]), len(s["b"]["loads"])
    few = min(na, nb) < MIN_LOADS  # a bootstrap over two loads a side is no interval: the table has each load
    shown = (lambda r: f"{r['ratio']:.4f}") if few else interval
    note = (f"Each side has {na} and {nb} loads, in the table: no interval is given." if few else
            f"The interval is a bootstrap over each side's loads ({na} and {nb}).")
    if kind == "scene":
        note += (f" On scene the tokens a step are no acceptance comparison: {OURS} also delivers tokens that a "
                 "grammar forces.")
    lines += [f"A verify step on {kind}, pooled, A / B: {s['a']['ms']:.2f} / {s['b']['ms']:.2f} ms = {shown(m)}; "
              f"tokens a step: {s['a']['tokens']:.3f} / {s['b']['tokens']:.3f} = {shown(t)}. {note}", ""]
    return lines


def c1_lines(title: str, host: str, kinds: tuple[str, ...], cell: dict) -> list[str]:
    lines = [f"### {title}: 1 in flight", "",
             f"A is {OURS}, B is {VLLM}, both on `{host}`; prompts paired by workload index over an engine's units.",
             ""]
    rows = []
    for kind in kinds:
        c = cell[kind]
        if kind == "scene":
            rows.append(c1_row("scene TPOT, token-weighted (ms)", c["tpot"]))
            if c["tpot_long"]:
                rows.append(c1_row(f"scene TPOT, token-weighted, both replies at least {LONG} tokens", c["tpot_long"]))
            rows.append(c1_row("scene TTFT p50 (ms)", c["ttft"]))
        else:
            rows.append(c1_row("chat TPOT, mean (ms)", c["tpot"]))
            if c["tpot_first_look"]:
                rows.append(c1_row("chat TPOT, mean (ms), the first look: each engine's first two servers",
                                   c["tpot_first_look"]))
            rows.append(c1_row("chat TTFT p50 (ms)", c["ttft"]))
    lines += table(C1_HEADER, rows)
    for kind in kinds:
        c = cell[kind]
        if kind == "scene" and not c["tpot_long"]:
            lines += [f"{c['long_pairs']} pairs have both replies at least {LONG} tokens: too few for that row.", ""]
        lines += [f"Units on `{host}`, {kind}: {OURS} {', '.join(c['units']['ours'])}; {VLLM} "
                  f"{', '.join(c['units']['vllm'])}. A verify step on `{host}`:", ""]
        lines += steps_lines(kind, c["steps"], OURS, VLLM)
    return lines


def c64_lines(title: str, host: str, kind: str, cell: dict) -> list[str]:
    lines = [f"### {title}: {kind} at 64 in flight", "",
             f"Both engines on `{host}`: each engine's two servers of the round, then the rule over them.", ""]
    header = ["engine", "server", "requests/s: served", "by end", "overlap", "Little", "tokens/s: overlap", "served",
              "reply tokens", "length finishes", "replies that parse"]
    rows = [[ENGINE_NAMES[e], w["unit"], *(f"{w[k]:.3f}" for k in REQ + TOK), str(w["reply_tokens_mean"]),
             share(w["length_share"]), share(w["json_ok_share"])] for e in ENGINE_NAMES for w in cell["servers"][e]]
    lines += table(header, rows)
    rule = cell["rule"]
    rows = []
    for kind_name, keys, digits in (("requests", REQ, 3), ("tokens", TOK, 1)):
        r = rule[kind_name]
        rows.append([f"{kind_name} a second (overlap)", f"{r['ours_mean']:.{digits}f}", f"{r['vllm_mean']:.{digits}f}",
                     f"{r['stated']:.4f} ± {r['band'] * 100:.1f}%", r["verdict"],
                     ", ".join(f"{ESTIMATOR_NAMES[k]} {r['ratios'][k]:.4f}" for k in keys),
                     ", ".join(f"{x:.1%}" for x in r["server_ranges"]), f"{r['estimator_spread'] * 100:.1f}%"])
    lines += table(["kind", OURS, VLLM, "stated ratio and band", "verdict", "ratio by estimator",
                    "server ranges", "estimator spread"], rows)
    ranks = f"**Ranks at 64 in flight: {rule['ranks']}**" if rule["ranks"] else "**Does not rank at 64 in flight**"
    lines += [f"{ranks} (`{host}`, {kind}; means of each engine's {len(cell['servers']['ours'])} and "
              f"{len(cell['servers']['vllm'])} servers).", ""]
    return lines


RULE_NOTE = (
    "At 64 in flight each engine has two fresh servers, and a window's throughput is read by several estimators "
    "(`bench/load/pair.py`): requests a second served, by end, by overlap and by Little's law; tokens a second by "
    "overlap and served. Per kind (requests, tokens) the stated ratio is the overlap estimator's, the ratio of the "
    "two engines' means over their servers. Its band is the larger of half the largest relative range of an engine's "
    "two servers on any estimator and half the distance between the largest and the smallest estimator ratio (by end "
    "counts the same stream as served and is no second estimator; nor is tokens served on chat, where every reply has "
    "one length). An engine is ahead in a kind when the band excludes 1, and a cell ranks only when requests and "
    "tokens both exclude 1 on the same side."
)


def markdown(s: dict) -> str:
    lines = [
        "# Benchmark summary", "",
        "Numbers are derived from the files in this folder by summarize.py. **Every ratio is taken inside one host**, "
        f"and is {OURS} over {VLLM} unless a table says otherwise; each table names its host. The one ratio across two "
        "host labels is the validation's vendor-image check, vLLM against vLLM on one machine. Times are in "
        "milliseconds, TPOT is milliseconds per output token after the first, TTFT the time to the first token. At 1 "
        "in flight the prompts are paired by workload index and the interval is a 95% bootstrap interval over the "
        f"pairs ({RESAMPLES:,} resamples, seed {SEED}); an interval that holds 1 reads `within ±x%`, x the larger "
        "distance of its bounds from 1, and never a lead. A dash is a value the files do not hold.", "",
        RULE_NOTE, "",
        f"No request failed and none was dropped: {s['loads']['loads']} loads in {s['loads']['reports']} run reports, "
        f"{s['loads']['requests_ok']:,} measured requests, {s['loads']['units']} units with the status `ok`.", "",
    ]
    titles = {"h1": "Gemma 4 scene (h1)", "h2": "Gemma 4 chat (h2)", "h3": "Qwen3.8 (h3)"}
    for host, (model, kinds) in CELLS.items():
        cell = s["cells"][host]
        name = MODEL_NAMES[model]
        lines += [f"## {titles[host]}", ""]
        lines += c1_lines(name if len(kinds) > 1 else f"{name} {kinds[0]}", host, kinds, cell["one_in_flight"])
        for kind in kinds:
            lines += c64_lines(name, host, kind, cell["sixty_four_in_flight"][kind])

    lines += ["## Start-up", "",
              "Family D: a cold start (the engine's cache roots emptied, the weights' pages advised out of the page "
              "cache, their residency not measured), then a warm restart; seconds from the process's start to its "
              "readiness path's 200 and to its first answer to one fixed request. Each row's engines ran on one host.",
              ""]
    lines += table(["host", "model", "engine", "cold: ready (s)", "cold: first answer (s)", "warm: ready (s)",
                    "warm: first answer (s)", "cache entries removed", "weights advised out (GB)"],
                   [[r["host"], MODEL_NAMES[r["model"]], ENGINE_NAMES[r["engine"]], f"{r['cold_ready_s']:.2f}",
                     f"{r['cold_first_answer_s']:.2f}", f"{r['warm_ready_s']:.2f}", f"{r['warm_first_answer_s']:.2f}",
                     str(r["cache_entries_removed"]), f"{r['weights_advised_out_bytes'] / 1e9:.1f}"]
                    for r in s["startup"]])

    lines += ["## Repeats", "",
              "Indexes 0 to 49 again on an engine's second fresh server, with no warm-up, against its first server's "
              "answers to the same indexes: identical answers by content digest.", ""]
    rows = []
    for r in s["repeats"]:
        differ = "; ".join(f"index {d['index']}: {d['tokens_first']} and {d['tokens_second']} tokens"
                           for d in r["differ"])
        rows.append([r["host"], MODEL_NAMES[r["model"]], ENGINE_NAMES[r["engine"]], r["workload"],
                     f"{r['identical']}/{r['common']}", f"`{r['reference']}`", differ or "-"])
    lines += table(["host", "model", "engine", "workload", "identical", "the first server's load", "differing"], rows)

    lines += ["## Who ran how many at once", "",
              "The queue sampler read each server's running, waiting and preemption counters every 5 s; `queue/` holds "
              "its summary per load at 64 in flight (the sampler's pages are not published). A load marked no cell is "
              "the short chat load on `h1`'s second servers, which is history before the repeat.", ""]
    lines += table(["host", "unit", "load", "samples", "running, mean", "running, max", "waiting, mean",
                    "samples with any waiting", "preemptions"],
                   [[r["host"], r["unit"], r["load"] + ("" if r["cell"] else " (no cell)"), str(r["samples"]),
                     f"{r['running_mean']:.1f}", str(r["running_max"]), f"{r['waiting_mean']:.1f}",
                     f"{r['waiting_share']:.0%}", str(r["preemptions"])] for r in s["queue"]])

    lines += ["## Clocks and GPU controls", "",
              "Each load's median SM clock and power, from its manifest, and the clock's distance from the median of "
              "its host's loads of the same kind (the smoke units' five requests are left out of the median).", ""]
    rows = []
    for host, c in s["clocks"].items():
        for kind, m in c["medians"].items():
            rows.append([host, kind, str(m["loads"]), f"{m['median_mhz']:.0f}", f"{m['low_mhz']:.0f}",
                         f"{m['high_mhz']:.0f}"])
    lines += table(["host", "kind", "loads", "median clock (MHz)", "lowest", "highest"], rows)
    rows = []
    for host, c in s["clocks"].items():
        rows += [[host, f"{r['model']}/{r['family']}/{r['unit']}", r["load"], r["kind"], f"{r['sm_mhz_median']:.0f}",
                  signed(r["off"]), f"{r['power_w_median']:.0f}", f"{r['seconds']:.0f}"] for r in c["loads"]]
    lines += table(["host", "unit", "load", "kind", "clock (MHz)", "against the median", "power (W)", "seconds"], rows)
    lines += ["The GPU control measures a host's GPU alone (bf16 and fp8 matrix products, a copy), at the start and "
              "the end of a host's run, and at its middle where it ran one; each row against that host's start.", ""]
    rows = []
    for host, ctl in s["controls"].items():
        rows += [[host, r["label"], f"{r['bf16_tflops']:.1f}", signed(r["bf16_tflops_vs_start"]),
                  f"{r['fp8_tflops']:.1f}", signed(r["fp8_tflops_vs_start"]), f"{r['copy_gbs']:.1f}",
                  signed(r["copy_gbs_vs_start"]), " / ".join(f"{x:.0f}" for x in r["sm_mhz_median"]),
                  " / ".join(f"{x:.0f}" for x in r["power_w_median"])] for r in ctl]
    lines += table(["host", "label", "bf16 (TFLOP/s)", "against start", "fp8 (TFLOP/s)", "against start",
                    "copy (GB/s)", "against start", "clocks, bf16 / fp8 / copy (MHz)", "power (W)"], rows)

    lines += ["## Resolved settings", "",
              "What each server resolved, from the manifests (`resolved`, `k`, `versions`); one row for the units of "
              "a host that resolved alike. KV tokens are each engine's own count and are not matched (on Gemma 4, "
              f"{OURS}'s counts a KV arena shared by window and full pages). A dash for the version is {OURS} at the "
              f"measured commit, or on `q-vllm` {VLLM} in its own image, whose manifest records no package versions "
              "(`vendor-image.json`).", ""]
    lines += table(["host", "model", "engine", "vllm version", "attention backend", "FP8 kernel", "KV tokens",
                    "tokens a step", "batch invariance active", "draft count", "context", "units"],
                   [[r["host"], MODEL_NAMES[r["model"]], "vLLM" if r["engine"] == "vllm" else OURS, r["version"] or "-",
                     str(r["attention_backend"]), r["fp8_kernel"], f"{r['kv_tokens']:,}", f"{r['tokens_a_step']:,}",
                     str(r["batch_invariant_active"]).lower(), str(r["draft_count"]), f"{r['context']:,}",
                     ", ".join(r["units"])] for r in s["resolved"]])

    v = s["validation"]
    q = v["vendor_image"]
    lines += ["## The validation (h4, q-vllm)", "",
              "An earlier run on one machine: `h4` is the GPU tests' image with vLLM's venvs, `q-vllm` vLLM's own "
              "image on the same machine and GPU. These rows compare vLLM with vLLM.", "",
              "### vLLM's own image against the venv", "",
              f"{VLLM}, Gemma 4 scene at 1 in flight, the indexes both served: A is the venv (`h4`, its first server), "
              "B the image (`q-vllm`). The host ratio is the mean of the bf16 and fp8 throughput ratios of the two "
              "start controls, `h4` over `q-vllm`; the deviation is A / (B / host ratio) - 1, and the check passes "
              f"within {VENDOR_BOUND:.0%}.", ""]
    raw = q["raw"]
    lines += table(["venv TPOT, token-weighted (ms)", "image", "A / B [95%]", "pairs", "left out", "host ratio",
                    "deviation", "verdict", "identical answers", "KV tokens, venv / image"],
                   [[f"{raw['a']:.4f}", f"{raw['b']:.4f}", interval(raw), str(raw["pairs"]), str(raw["left_out"]),
                     f"{q['host_ratio']:.4f}", signed(q["deviation"]), q["verdict"],
                     f"{q['identical_answers']}/{raw['pairs']}",
                     f"{q['kv_tokens']['venv']:,} / {q['kv_tokens']['image']:,}"]])
    lines += ["### vLLM v0.33.0 against vLLM v0.34.0", "",
              "On `h4`, at 1 in flight, paired by index: A is vLLM v0.33.0 (the anchor unit), B vLLM v0.34.0's first "
              "server.", ""]
    anchor_titles = {"scene": "scene TPOT, token-weighted (ms)", "chat": "chat TPOT, mean (ms)"}
    lines += table(["model", *C1_HEADER],
                   [[MODEL_NAMES[r["model"]], *c1_row(anchor_titles[r["workload"]], r)] for r in v["anchor"]])
    side = v["side_row"]
    lines += ["### vLLM at its recipe's draft count", "",
              f"On `h4`, Gemma 4 scene: A is {VLLM} at draft count 4 (its recipe's), B the same release at 5 (the "
              "count of the cells; its first server). At 64 in flight each side is one server: no band, no ranking.",
              ""]
    lines += table(C1_HEADER, [c1_row("scene TPOT, token-weighted (ms), 1 in flight", side["tpot"])])
    lines += table(["draft count", "server", "requests/s: served", "by end", "overlap", "Little", "tokens/s: overlap",
                    "served", "reply tokens"],
                   [[k[1:], w["unit"], *(f"{w[x]:.3f}" for x in REQ + TOK), str(w["reply_tokens_mean"])]
                    for k in ("k4", "k5") for w in side["c64"][k]])
    lines += [f"### {VLLM}'s answers across hosts", "",
              f"{VLLM}'s answers at 1 in flight on a cell's host against `h4`'s for the same indexes (each host's "
              "first server), by content digest. The record holds no cause for a row that is not whole. "
              f"{OURS} ran each scene cell on one host only and has no such row. No ratio rests on these rows: each "
              "is taken inside one host.", ""]
    lines += table(["host", "model", "workload", "indexes in common", "identical", "the same token count",
                    "the same finish"],
                   [[r["host"], MODEL_NAMES[r["model"]], r["workload"], str(r["common"]),
                     f"{r['identical']}/{r['common']}", f"{r['tokens_equal']}/{r['common']}",
                     f"{r['finish_equal']}/{r['common']}"] for r in v["host_digests"]])
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if summary.md or summary.json would change")
    args = ap.parse_args(argv)
    summary = compute()
    outputs = {"summary.json": json.dumps(rounded(summary), indent=1) + "\n", "summary.md": markdown(summary)}
    stale = [name for name, text in outputs.items()
             if not (HERE / name).exists() or (HERE / name).read_text(encoding="utf-8") != text]
    if args.check:
        for name in stale:
            print(f"{name} would change")
        return 1 if stale else 0
    for name in stale:
        (HERE / name).write_text(outputs[name], encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
