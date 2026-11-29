#!/usr/bin/env python3
"""A model's block-FP8 projection GEMMs (`kernels.fp8`) against the GPU's read bandwidth: what each projection moves,
how fast each CUTLASS configuration runs it, and whether the dispatch table picks the fastest.

    python3 -m tests.scripts.fp8_gemm_bench layout --model <dir or config.json> [--ms 1,6,144] [--out layout.json]
    python3 -m tests.scripts.fp8_gemm_bench ceiling --out ceiling.json
    python3 -m tests.scripts.fp8_gemm_bench shapes --model <dir> --ms 1-32 --ceiling ceiling.json --out shapes.json
    python3 -m tests.scripts.fp8_gemm_bench step --model <dir> --ms 144,192 --arms default,c1,c3 --out step.json
    python3 -m tests.scripts.fp8_gemm_bench step --model <dir> --ms 512,640 --arms default/0,default/3 --per-shape all
        --out split.json
    python3 -m tests.scripts.fp8_gemm_bench bits --model <dir> [--model <dir>] --max-m 1152 [--split 3] --out bits.json
    python3 -m tests.scripts.fp8_gemm_bench launches --model <dir> --ms 6,640 --out launches.json

Run the GPU modes inside the GPU tests' image in `/opt/llm-mini-infer/test`; `layout` runs anywhere.

**The model** (`--model`): a checkpoint directory or a `config.json` (a Gemma 4 or a Qwen3.5-family text model). Its
projections are the engine's own: the model is built on the meta device from the config alone, and every `Fp8Linear`
it holds, in the order the forward calls them, is one GEMM of a step (`projections`; an MTP layer's are marked and left
out of the step). No weight is read: the GPU modes draw their own, one random weight per projection, block-quantized as
a checkpoint's (`fp8.quantize_weight`), so a replay streams every weight from DRAM once, as a step does.

**layout:** each projection shape (N × K as the engine fuses it, the layers that have it) and the bytes per GEMM call
and per step at each M of `--ms`: the weights and their FP32 block scales, the activations (e4m3 and one FP32 scale a
token and 128-group) read, the BF16 output written (`gemm_bytes`); and the model's other weights of 64 MB or more
(the BF16 head and embeddings), which a step reads beside the GEMMs.

**ceiling:** the 100% the rates are measured against, at the run's power limit: streaming reads of a `--buffer-gib`
buffer (far beyond the L2), 1 GiB a kernel, that write nothing (torch's sum of FP32 and amax of BF16), and a
device-to-device copy of half of it (GB/s counting the read and the write). Each pattern runs `--seconds` after a
warm-up; the ceiling is the best read.

**shapes:** per projection shape, one CUDA graph of every layer's GEMM of that shape (distinct weights; an MTP
layer's too), for every configuration (the table forced to it), PDL on or off (`--pdl`), at each M of `--ms`,
`--repeats` times with the configurations rotated: µs per GEMM, GB/s, % of the ceiling's best read (`--ceiling`), and
the launch geometry against the SM count (`geometry`: tiles, the grid of one block a tile, rounds). The default
table's pick per shape and M is recorded. `--swizzle` also times other tile orders of CUTLASS's scheduler
(`swizzle_for`: the engine's 8 for a weight beyond the L2, or a number; the bits do not change).

**step:** the step's projections (every target GEMM in model order) as one CUDA graph per arm and M: `default` (the
module's `DEFAULT_TABLE`), `c0`..`c3` (one configuration forced), or a named table from `--tables` (a JSON file of
{name: [[max M, max N, backend, config], ...]}), each optionally with a swizzle after `@` (`default@1`) and a tail
split after `/` (`fp8.tail_split`: `default/0` none, `default/3` a first launch of up to 3 rounds; without one the
module's `TAIL_SPLIT_WAVES`), set before the arm's capture; each arm under each `--pdl` setting. The shapes each arm
splits, per M, are recorded (`arm_splits`). Per M, `--repeats` repeats, the arms in an order rotated each repeat
(`tb_s`: the weights' bytes over the median replay; `moved_tb_s`: every byte the GEMMs move). `--per-shape` also times
each named shape's graph under every arm (its layers only), which gives the time of the GEMMs a table or a split
changes. `--deadline-min` ends the run before the next M once that many minutes have passed, so a cut removes the
largest sizes whole.

**bits:** per projection shape, one weight and one input of `--max-m` rows (Student-t with 3 degrees of freedom × 0.5,
BF16, seeded per shape); for every configuration and every M from 1 to `--max-m`, the GEMM of the first M rows against
the first M rows of configuration 2 at `--max-m`, byte for byte (and under each `--swizzle` policy where its swizzle
is not the engine's). Equal to one reference at every M, any two configurations give the same rows at any two sizes,
so every switch of any table is covered. `--split` also checks the tail split against the one-launch GEMM at every
M up to `--max-m` where it applies.

**launches:** each shape's kernel under torch.profiler, per configuration and M: the grid, block, registers and shared
memory CUPTI records, beside `geometry`'s grid (one block a tile).

**Conditions** (docs/development.md, "Measurement rules"): every cell records the median SM clock and power of the
nvidia-smi samples taken during it (`bench/engines/gpu_control.py`'s `Sampler` and `summarize`, every 200 ms), the
share of those samples at the software power cap, and the power limit read before it. Timings are CUDA events around
each replay, after `--warm-s` of replays; a cell is their median.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GPU_CONTROL = ROOT / "bench" / "engines" / "gpu_control.py"
GROUP = 128  # kernels.fp8.GROUP: the weight block and the activation group
OTHER_MIN_BYTES = 64 << 20  # `layout` lists the other weights from this size
CHUNK_BYTES = 1 << 30  # `ceiling` reads its buffer in kernels of this size
SW_POWER_CAP = 0x4  # nvidia-smi's clocks_event_reasons bit: the software power cap
# The CUTLASS configurations (kernels/cutlass/fp8_gemm_sm120.cuh): rows of M and columns of N per output tile, and
# whether the kernel swaps A and B (the weight is the MMA's first operand, its N the kernel's M)
CONFIGS: dict[int, tuple[str, int, int, bool]] = {
    0: ("swap-AB 128x32", 32, 128, True), 1: ("ping-pong 64x128", 64, 128, False),
    2: ("cooperative 128x128", 128, 128, False), 3: ("swap-AB 128x64", 64, 128, True)}
BIG = 1 << 30
BITS_REF = 2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} fp8-bench] {msg}", flush=True)


# -- the model's projections and their bytes (no GPU) -------------------------------------------------------------


@dataclass(frozen=True)
class Proj:
    """One block-FP8 projection: its module name, N (outputs) and K (inputs) as the engine fuses it, and its part:
    `target` (a step's GEMM) or `mtp` (the MTP layer's, which drafts)."""

    name: str
    n: int
    k: int
    part: str

    @property
    def kind(self) -> str:
        return self.name.rsplit(".", 1)[-1]


def read_config(path: Path) -> dict[str, Any]:
    """config.json of a checkpoint directory, or the file itself."""
    return json.loads((path / "config.json" if path.is_dir() else path).read_text())


def is_gemma4(hf: dict[str, Any]) -> bool:
    from llm_mini_infer.models.gemma4.model import MODEL_TYPES

    return hf.get("model_type") in MODEL_TYPES or hf.get("text_config", {}).get("model_type") in MODEL_TYPES


def build_meta(hf: dict[str, Any]):
    """The model on the meta device (no memory, no weights), as `build_model` constructs it."""
    import torch

    if is_gemma4(hf):
        from llm_mini_infer.models.gemma4.model import Gemma4Config, Gemma4ForCausalLM

        with torch.device("meta"):
            return Gemma4ForCausalLM(Gemma4Config.from_hf(hf), torch.bfloat16)
    from llm_mini_infer.models.qwen3_5.model import Qwen35Config, Qwen35ForCausalLM

    cfg = Qwen35Config.from_hf(hf)
    with torch.device("meta"):
        return Qwen35ForCausalLM(cfg, torch.bfloat16, mtp=bool(cfg.mtp_layers))


def projections(hf: dict[str, Any]) -> tuple[list[Proj], list[dict[str, Any]]]:
    """The model's block-FP8 projections in the order the forward calls them (registration order: per layer the
    attention's, then the MLP's; an MTP layer last), and its other weights of `OTHER_MIN_BYTES` or more."""
    from llm_mini_infer.models.fp8 import Fp8Linear

    model = build_meta(hf)
    projs = [Proj(name, m.out_features, m.in_features, "mtp" if name.startswith("mtp.") else "target")
             for name, m in model.named_modules() if isinstance(m, Fp8Linear)]
    fp8_params = {f"{p.name}.{s}" for p in projs for s in ("weight", "weight_scale")}
    others = [{"name": name, "shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch."),
               "bytes": t.numel() * t.element_size()}
              for name, t in model.named_parameters() if name not in fp8_params
              and t.numel() * t.element_size() >= OTHER_MIN_BYTES]
    return projs, others


def shape_label(projs: list[Proj], n: int, k: int) -> str:
    kinds = sorted({p.kind for p in projs if (p.n, p.k) == (n, k)})
    return f"{'+'.join(kinds)} {n}x{k}"


def shapes_of(projs: list[Proj]) -> list[dict[str, Any]]:
    """The distinct (N, K) in order of first use, with their label and layer counts."""
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for p in projs:
        s = out.setdefault((p.n, p.k), {"label": shape_label(projs, p.n, p.k), "n": p.n, "k": p.k, "target": 0,
                                        "mtp": 0})
        s[p.part] += 1
    return list(out.values())


def layer_order(projs: list[Proj]) -> dict[tuple[int, int], tuple[int, int]]:
    """Each shape's (position within its layer, index of first use): the attention's shapes, sliding before full
    where the first layer is sliding, then the MLP's. The bits check draws its shapes in this order."""
    pos: dict[str, int] = {}
    out: dict[tuple[int, int], tuple[int, int]] = {}
    for i, p in enumerate(projs):
        layer = p.name.rsplit(".", 2)[0]
        pos[layer] = pos.get(layer, -1) + 1
        out.setdefault((p.n, p.k), (pos[layer], i))
    return out


def weight_bytes(n: int, k: int) -> int:
    """e4m3 weight [N, K] and its FP32 scales [N / 128, K / 128]."""
    return n * k + (n // GROUP) * (k // GROUP) * 4


def act_bytes(m: int, k: int) -> int:
    """e4m3 activations [m, K] and their FP32 scales [K / 128, m]."""
    return m * k + (k // GROUP) * m * 4


def out_bytes(m: int, n: int) -> int:
    return m * n * 2  # BF16


def gemm_bytes(m: int, n: int, k: int) -> int:
    """The bytes one GEMM call moves at least: each operand read once, the output written once."""
    return weight_bytes(n, k) + act_bytes(m, k) + out_bytes(m, n)


def step_bytes(projs: list[Proj], m: int, part: str = "target") -> dict[str, int]:
    ps = [p for p in projs if p.part == part]
    w = sum(weight_bytes(p.n, p.k) for p in ps)
    a = sum(act_bytes(m, p.k) for p in ps)
    o = sum(out_bytes(m, p.n) for p in ps)
    return {"gemms": len(ps), "weights": w, "activations": a, "outputs": o, "total": w + a + o}


def _blocks(m: int, n: int, config: int) -> tuple[int, int]:
    """The kernel's (M, N) tile counts: a swap-AB configuration's M is the weight's N."""
    _, tm, tn, swap = CONFIGS[config]
    tiles_m, tiles_n = -(-m // tm), -(-n // tn)
    return (tiles_n, tiles_m) if swap else (tiles_m, tiles_n)


def swizzle_for(n: int, k: int, l2_bytes: int, policy: str = "auto") -> int:
    """The scheduler's largest swizzle: `auto` is `fp8.gemm_cutlass`'s (8 when the weight exceeds the L2, else 1); a
    number is that swizzle."""
    if policy == "auto":
        return 8 if l2_bytes and n * k > l2_bytes else 1
    return int(policy)


def geometry(m: int, n: int, k: int, config: int, sms: int, l2_bytes: int, policy: str = "auto",
             blocks_per_sm: int = 1) -> dict[str, Any]:
    """The launch of one GEMM as CUTLASS 4's SM120 kernels run it: their default tile scheduler on SM120 is the SM100
    one (cluster launch control), which launches one block per output tile (`tiles`, the grid) and hands each SM's
    resident block the next tile as it finishes; the swizzle only orders the tiles. With `blocks_per_sm` resident
    blocks an SM (the occupancy API gives 1 for every configuration on SM120), the tiles run in `rounds` waves, the
    last holding `last_round` tiles."""
    a, b = _blocks(m, n, config)
    tiles = a * b
    resident = sms * blocks_per_sm
    rounds = -(-tiles // resident)
    return {"tiles": tiles, "grid": tiles, "rounds": rounds, "last_round": tiles - (rounds - 1) * resident,
            "swizzle": swizzle_for(n, k, l2_bytes, policy)}


def parse_ms(text: str) -> list[int]:
    """'1-4,6,144' -> [1, 2, 3, 4, 6, 144] (ascending, distinct)."""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    if not out or min(out) < 1:
        raise ValueError(f"M list {text!r}: positive sizes, '1-32,48'")
    return sorted(out)


def layout(args) -> int:
    report = []
    for path in args.model:
        hf = read_config(path)
        projs, others = projections(hf)
        ms = parse_ms(args.ms)
        entry = {"model": str(path), "family": "gemma4" if is_gemma4(hf) else "qwen3_5", "shapes": shapes_of(projs),
                 "projections": [p.__dict__ for p in projs], "others": others,
                 "tied_head": bool(hf.get("tie_word_embeddings", hf.get("text_config", {}).get("tie_word_embeddings"))),
                 "per_gemm": {s["label"]: {str(m): gemm_bytes(m, s["n"], s["k"]) for m in ms}
                              for s in shapes_of(projs)},
                 "step": {str(m): step_bytes(projs, m) for m in ms},
                 "mtp": {str(m): step_bytes(projs, m, "mtp") for m in ms} if any(p.part == "mtp" for p in projs)
                 else {}}
        report.append(entry)
        print(f"{path}: {entry['family']}, {sum(p.part == 'target' for p in projs)} target GEMMs a step"
              f" ({entry['step'][str(ms[0])]['weights'] / 1e9:.2f} GB of FP8 weights and scales)"
              + (f", {sum(p.part == 'mtp' for p in projs)} in the MTP layer" if entry["mtp"] else ""))
        for s in entry["shapes"]:
            print(f"  {s['label']:<28} x{s['target']}" + (f" (+{s['mtp']} MTP)" if s["mtp"] else "")
                  + f"  {weight_bytes(s['n'], s['k']) / 1e6:9.1f} MB a weight")
        for m in ms:
            b = entry["step"][str(m)]
            print(f"  M {m:>5}: {b['total'] / 1e9:7.3f} GB a step (weights {b['weights'] / 1e9:.3f}, activations "
                  f"{b['activations'] / 1e6:.1f} MB, outputs {b['outputs'] / 1e6:.1f} MB)")
        for o in others:
            print(f"  other: {o['name']} {o['shape']} {o['dtype']} {o['bytes'] / 1e9:.3f} GB")
    if args.out:
        write_json(args.out, report if len(report) > 1 else report[0])
    return 0


# -- the GPU's conditions -----------------------------------------------------------------------------------------


def load_gpu_control():
    """bench/engines/gpu_control.py (read only: its `Sampler` and `summarize`), loaded by path."""
    spec = importlib.util.spec_from_file_location("fp8_bench_gpu_control", GPU_CONTROL)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {GPU_CONTROL}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nvidia_smi(fields: str) -> dict[str, str]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception as exc:  # no driver: the cell carries on without
        return {"error": repr(exc)}
    return dict(zip(fields.split(","), [x.strip() for x in out.split(",")], strict=False))


def gpu_info() -> dict[str, str]:
    return nvidia_smi("name,power.limit,power.default_limit,power.max_limit,clocks.max.sm,driver_version,serial,"
                      "ecc.mode.current,pci.bus_id")


def power_limit() -> str | None:
    return nvidia_smi("power.limit").get("power.limit")


def conditions(gc, samples: list, start: float, end: float) -> dict[str, Any]:
    """The median clock and power of the samples in [start, end] (`summarize`), and the share at the software power
    cap."""
    window = [s for s in samples if start <= s[0] <= end]
    masks = [s[3] for s in window if s[3] is not None]
    capped = round(sum(1 for x in masks if x & SW_POWER_CAP) / len(masks), 3) if masks else None
    return {**gc.summarize(samples, start, end), "capped_share": capped, "samples": len(window)}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def stats(ms: list[float]) -> dict[str, Any]:
    s = sorted(ms)
    return {"median_ms": round(statistics.median(s), 5), "min_ms": round(s[0], 5),
            "mean_ms": round(statistics.fmean(s), 5), "p90_ms": round(s[int(0.9 * (len(s) - 1))], 5), "reps": len(s)}


def time_graph(torch, calls, reps: int, warm_s: float) -> tuple[list[float], float, float]:
    """Milliseconds per replay of one CUDA graph of `calls`; (times, the warm-up's start, the end) on the monotonic
    clock. The calls run once eagerly first (workspaces, kernel lookups outside the capture)."""
    for c in calls:
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    t0 = time.monotonic()
    warm_until = t0 + warm_s
    while time.monotonic() < warm_until:
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    t1 = time.monotonic()
    del g
    return [a.elapsed_time(b) for a, b in ev], t0, t1


class Broken(Exception):
    """The device did not recover from a failed cell: the run stops and keeps what it has."""


class Cut(Exception):
    """`--deadline-min` passed: the run stops before the next M and keeps what it has."""


def recover(torch, result: dict, where: dict) -> None:
    try:
        torch.cuda.synchronize()
    except Exception as exc:  # a sticky error: nothing later can be trusted
        result["errors"].append({**where, "error": f"recovery failed: {type(exc).__name__}: {exc}"[:500]})
        raise Broken from exc


def set_pdl(ops, on: bool) -> bool:
    """PDL for the launches the next capture records (`ops.set_pdl`); the CUTLASS GEMMs follow the library's flag."""
    got = ops.set_pdl(on)
    if got != on:
        raise RuntimeError(f"PDL {'on' if on else 'off'} asked, the kernel library has it {'on' if got else 'off'}")
    return got


@contextmanager
def swizzle_policy(fp8, policy: str) -> Iterator[None]:
    """`fp8.gemm`'s CUTLASS calls with the scheduler's swizzle from `policy` (`swizzle_for`): a copy of
    `fp8.gemm_cutlass` that differs in the swizzle alone (which orders the tiles over the blocks, not the sums: the
    bits are the same). `auto` keeps the module's own function."""
    if policy == "auto":
        yield
        return
    import torch

    from llm_mini_infer.kernels import build, ops

    def gemm_cutlass(a, w, ws, config, out=None):
        m, k = a.q.shape
        n = w.shape[0]
        if a.s.shape[1] != m or not a.s.is_contiguous():
            raise ValueError(f"the CUTLASS GEMM needs packed scales (ld {a.s.stride(0)}, m {m})")
        lib = build.load_cutlass()
        sm, l2 = fp8._device_info(a.q.device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.q.device) if out is None else out
        wsp = fp8.cutlass_workspace(a.q.device)
        rc = lib.lmk_fp8_gemm_sm120(fp8._p(a.q), fp8._p(w), fp8._p(a.s), fp8._p(ws), fp8._p(out), m, n, k, config,
                                    swizzle_for(n, k, l2, policy), sm, a.q.device.index or 0, fp8._p(wsp),
                                    wsp.numel(), int(ops._pdl),
                                    ctypes.c_void_p(torch.cuda.current_stream(a.q.device).cuda_stream))
        if rc != 0:
            raise RuntimeError(f"fp8 GEMM (CUTLASS config {config}, m {m} n {n} k {k}) failed: {rc}")
        return out

    orig = fp8.gemm_cutlass
    fp8.gemm_cutlass = gemm_cutlass
    try:
        yield
    finally:
        fp8.gemm_cutlass = orig


def parse_arm(arm: str) -> tuple[str, str, int | None]:
    """'default@1/0' -> ('default', '1', 0): an arm's table, its swizzle policy (`swizzle_for`; auto if none) and its
    tail split (`fp8.tail_split`: the most whole rounds before the edge, 0 for none; the module's default if none). A
    table's name holds no '/'."""
    head, slash, waves = arm.partition("/")
    name, _, policy = head.partition("@")
    policy = policy or "auto"
    if policy not in ("auto", "1", "2", "4", "8"):
        raise SystemExit(f"arm {arm!r}: the swizzle after @ is auto, 1, 2, 4 or 8")
    if slash and not (waves.isascii() and waves.isdigit()):
        raise SystemExit(f"arm {arm!r}: the tail split after / is a number of rounds (0: none)")
    return name, policy, int(waves) if slash else None


def arm_waves(fp8, waves: int | None) -> int:
    return fp8.TAIL_SPLIT_WAVES if waves is None else waves


def parse_pdl(text: str) -> list[bool]:
    vals = {"on": True, "off": False}
    out = [vals[x.strip()] for x in text.split(",") if x.strip()]
    if not out:
        raise ValueError("--pdl: on, off or on,off")
    return out


# -- the weights and activations ----------------------------------------------------------------------------------


class Bank:
    """One random block-FP8 weight per projection (seeded), the BF16 inputs per K (`max_m` rows) and an output buffer
    per shape; `acts(m)` quantizes the first m rows (packed scales, as the runner's producers write them)."""

    def __init__(self, torch, fp8, projs: list[Proj], max_m: int, seed: int, dev) -> None:
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.projs = projs
        self.w = []
        for p in projs:
            self.w.append(fp8.quantize_weight(torch.randn((p.n, p.k), device=dev, generator=gen) * 0.02))
        ks = sorted({p.k for p in projs})
        self.x = {k: torch.randn((max_m, k), device=dev, dtype=torch.bfloat16, generator=gen) for k in ks}
        self.out = {(p.n, p.k): torch.empty((max_m, p.n), device=dev, dtype=torch.bfloat16)
                    for p in dict.fromkeys(Proj("", p.n, p.k, "") for p in projs)}
        self.fp8 = fp8

    def nbytes(self, idx: list[int]) -> int:
        return sum(w.numel() * w.element_size() + s.numel() * s.element_size() for i in idx for w, s in [self.w[i]])

    def acts(self, m: int) -> dict:
        return {k: self.fp8.quant_ref(x[:m]) for k, x in self.x.items()}

    def calls(self, idx: list[int], acts: dict, m: int) -> list:
        fp8 = self.fp8
        return [lambda w=self.w[i][0], ws=self.w[i][1], a=acts[p.k], o=self.out[p.n, p.k][:m]: fp8.gemm(a, w, ws, out=o)
                for i in idx for p in [self.projs[i]]]


def table_for(fp8, arm: str, tables: dict[str, list]) -> list:
    if arm == "default":
        return list(fp8.DEFAULT_TABLE)
    if arm in tables:
        return [tuple(r) for r in tables[arm]]
    if arm.startswith("c") and arm[1:].isdigit() and int(arm[1:]) in CONFIGS:
        return [(BIG, BIG, "cutlass", int(arm[1:]))]
    raise SystemExit(f"arm {arm!r}: default, c0..c3, or a name in --tables")


def picks(fp8, rows: list, ms: list[int], shapes: list[dict]) -> dict:
    saved = fp8.table()
    fp8.table(rows)
    try:
        return {str(m): {s["label"]: fp8._pick(m, s["n"])[1] for s in shapes} for m in ms}
    finally:
        fp8.table(saved)


def splits(fp8, rows: list, waves: int, ms: list[int], shapes: list[dict], sms: int) -> dict:
    """Per M, the shapes a table and tail split run as two launches, with the first launch's rows (`fp8.split_edge`)."""
    saved = fp8.table()
    fp8.table(rows)
    try:
        return {str(m): {s["label"]: e for s in shapes if (e := fp8.split_edge(m, s["n"], sms, waves))} for m in ms}
    finally:
        fp8.table(saved)


def load_models(args) -> list[tuple[str, list[Proj], list[dict]]]:
    out = []
    for path in args.model:
        projs, _ = projections(read_config(path))
        out.append((str(path), projs, shapes_of(projs)))
    return out


def device_info(torch, dev) -> dict[str, Any]:
    p = torch.cuda.get_device_properties(dev)
    return {"sms": p.multi_processor_count, "l2_bytes": getattr(p, "L2_cache_size", 0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": gpu_info()}


# -- ceiling --------------------------------------------------------------------------------------------------------


def ceiling(args) -> int:
    import torch

    gc = load_gpu_control()
    dev = torch.device("cuda")
    n = args.buffer_gib << 30
    res: dict[str, Any] = {"info": {**device_info(torch, dev), "buffer_bytes": n, "seconds": args.seconds,
                                    "started": time.time()}, "patterns": {}}
    sampler = gc.Sampler(200)
    sampler.start()
    try:
        f32 = torch.ones(n // 4, device=dev, dtype=torch.float32)
        chunks = list(f32.split(CHUNK_BYTES // 4))  # 32-bit indexing within each kernel
        bf = [c.view(torch.bfloat16) for c in chunks]
        half = n // 2 // 4
        src, dst = f32[:half], f32[half:2 * half]

        def read_sum():
            for c in chunks:
                c.sum()

        def read_amax():
            for c in bf:
                c.amax()

        patterns = {"read_sum_fp32": (read_sum, n, n), "read_amax_bf16": (read_amax, n, n),
                    "copy": (lambda: dst.copy_(src), half * 4, 2 * half * 4)}
        for name, (fn, read, moved) in patterns.items():
            limit = power_limit()
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            while time.monotonic() - t0 < args.warm_s:
                fn()
                torch.cuda.synchronize()
            times = []
            s0 = time.monotonic()
            while time.monotonic() - s0 < args.seconds:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                fn()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b))
            s1 = time.monotonic()
            st = stats(times)
            res["patterns"][name] = {**st, "read_bytes": read, "moved_bytes": moved,
                                     "gb_s": round(moved / (st["median_ms"] * 1e-3) / 1e9, 1),
                                     "read_gb_s": round(read / (st["median_ms"] * 1e-3) / 1e9, 1),
                                     "power_limit": limit, **conditions(gc, sampler.samples, s0, s1)}
            log(f"{name}: {res['patterns'][name]['gb_s']} GB/s moved ({st['median_ms']:.3f} ms), "
                f"{res['patterns'][name]['sm_mhz_median']} MHz, limit {limit}")
    finally:
        sampler.stop()
    reads = {k: v["gb_s"] for k, v in res["patterns"].items() if k.startswith("read_")}
    best = max(reads, key=reads.get)
    res["ceiling"] = {"pattern": best, "gb_s": reads[best]}
    res["info"]["finished"] = time.time()
    write_json(args.out, res)
    log(f"wrote {args.out}: ceiling {reads[best]} GB/s ({best})")
    return 0


def read_ceiling(path: Path | None) -> float | None:
    if path is None:
        return None
    return float(json.loads(path.read_text())["ceiling"]["gb_s"])


# -- shapes ---------------------------------------------------------------------------------------------------------


def shapes(args) -> int:
    import torch

    from llm_mini_infer.kernels import fp8, ops

    t_start = time.monotonic()
    gc = load_gpu_control()
    dev = torch.device("cuda")
    info = device_info(torch, dev)
    ms = parse_ms(args.ms)
    pdls = parse_pdl(args.pdl)
    swizzles = [parse_arm(f"x@{z}")[1] for z in args.swizzle.split(",") if z]
    configs = [int(c) for c in args.configs.split(",")]
    ceil = read_ceiling(args.ceiling)
    wanted = {s for s in args.shapes.split(",") if s}
    res: dict[str, Any] = {"info": {**info, "ms": ms, "pdl": pdls, "swizzle": swizzles, "configs": configs,
                                    "repeats": args.repeats,
                                    "reps": args.reps, "warm_s": args.warm_s, "seed": args.seed, "ceiling_gb_s": ceil,
                                    "default_table": [list(r) for r in fp8.DEFAULT_TABLE], "started": time.time(),
                                    "models": []},
                           "cells": [], "errors": [], "cut": None, "broken": False}
    sampler = gc.Sampler(200)
    sampler.start()
    fp8.table(list(fp8.DEFAULT_TABLE))
    try:
        for path, projs, shs in load_models(args):
            shs = [s for s in shs if not wanted or s["label"] in wanted or f"{s['n']}x{s['k']}" in wanted]
            idx_of = {s["label"]: [i for i, p in enumerate(projs) if (p.n, p.k) == (s["n"], s["k"])] for s in shs}
            keep = sorted({i for v in idx_of.values() for i in v})
            sub = [projs[i] for i in keep]
            remap = {i: j for j, i in enumerate(keep)}
            t0 = time.monotonic()
            bank = Bank(torch, fp8, sub, max(ms), args.seed, dev)
            log(f"{path}: {len(sub)} weights, {bank.nbytes(list(range(len(sub)))) / 1e9:.2f} GB, built in "
                f"{time.monotonic() - t0:.0f} s")
            res["info"]["models"].append({"model": path, "shapes": shs,
                                          "default_pick": picks(fp8, list(fp8.DEFAULT_TABLE), ms, shs)})
            for m in ms:
                if (time.monotonic() - t_start) / 60 > args.deadline_min:
                    res["cut"] = {"model": path, "m": m, "minutes": round((time.monotonic() - t_start) / 60, 1)}
                    log(f"deadline: cut before {path} M {m}")
                    raise Cut
                acts = bank.acts(m)
                for rep in range(1, args.repeats + 1):
                    r0 = (rep - 1) % len(configs)
                    for c in configs[r0:] + configs[:r0]:
                        fp8.table([(BIG, BIG, "cutlass", c)])
                        for pdl, pol in [(p, z) for p in pdls for z in swizzles]:
                            set_pdl(ops, pdl)
                            limit = power_limit()
                            for s in shs:
                                idx = [remap[i] for i in idx_of[s["label"]]]
                                where = {"model": path, "shape": s["label"], "m": m, "config": c, "pdl": pdl,
                                         "policy": pol, "repeat": rep}
                                geo = geometry(m, s["n"], s["k"], c, info["sms"], info["l2_bytes"], pol)
                                if pol != "auto" and geo["swizzle"] == swizzle_for(s["n"], s["k"], info["l2_bytes"]):
                                    continue  # the same launch as auto's
                                try:
                                    with swizzle_policy(fp8, pol):
                                        times, a, b = time_graph(torch, bank.calls(idx, acts, m), args.reps,
                                                                 args.warm_s)
                                except Exception as exc:  # a configuration that cannot run this M
                                    res["errors"].append({**where, "error": f"{type(exc).__name__}: {exc}"[:500]})
                                    recover(torch, res, where)
                                    continue
                                st = stats(times)
                                per = st["median_ms"] * 1e3 / len(idx)
                                moved = gemm_bytes(m, s["n"], s["k"])
                                gbs = moved / (per * 1e-6) / 1e9
                                res["cells"].append({**where, "gemms": len(idx), **st, "us_per_gemm": round(per, 3),
                                                     "bytes_per_gemm": moved, "gb_s": round(gbs, 1),
                                                     "pct_ceiling": round(100 * gbs / ceil, 1) if ceil else None,
                                                     **geo, "power_limit": limit,
                                                     **conditions(gc, sampler.samples, a, b)})
                    fp8.table(list(fp8.DEFAULT_TABLE))
                log(f"{path} M {m}: {len(res['cells'])} cells")
                write_json(args.out, res)
            del bank
            torch.cuda.empty_cache()
    except Cut:
        pass
    except Broken:
        res["broken"] = True
        log("the device did not recover from a failed cell: the run stops")
    finally:
        sampler.stop()
        fp8.table(list(fp8.DEFAULT_TABLE))
    res["info"]["finished"] = time.time()
    res["info"]["minutes"] = round((time.monotonic() - t_start) / 60, 1)
    write_json(args.out, res)
    log(f"wrote {args.out}: {len(res['cells'])} cells, {len(res['errors'])} errors, cut {res['cut']}")
    return 0


# -- step -----------------------------------------------------------------------------------------------------------


def step(args) -> int:
    import torch

    from llm_mini_infer.kernels import fp8, ops

    t_start = time.monotonic()
    gc = load_gpu_control()
    dev = torch.device("cuda")
    info = device_info(torch, dev)
    tables = json.loads(args.tables.read_text()) if args.tables else {}
    arms = [a for a in args.arms.split(",") if a]
    for a in arms:
        table_for(fp8, parse_arm(a)[0], tables)  # refuses an unknown arm before the weights are built
    pdls = parse_pdl(args.pdl)
    runs = [(a, p) for a in arms for p in pdls]
    ms = parse_ms(args.ms)
    if len(args.model) != 1:
        raise SystemExit("step: one --model")
    path, projs, shs = load_models(args)[0]
    target = [i for i, p in enumerate(projs) if p.part == "target"]
    t0 = time.monotonic()
    bank = Bank(torch, fp8, [projs[i] for i in target], max(ms), args.seed, dev)
    tprojs = bank.projs
    wbytes = bank.nbytes(list(range(len(tprojs))))
    per_shape = [s for s in shs if s["target"] and (args.per_shape == "all" or s["label"] in args.per_shape.split(",")
                                                    or f"{s['n']}x{s['k']}" in args.per_shape.split(","))]
    res: dict[str, Any] = {
        "info": {**info, "model": path, "gemms": len(tprojs), "weight_bytes": wbytes, "ms": ms, "arms": arms,
                 "pdl": pdls, "repeats": args.repeats, "reps": args.reps, "warm_s": args.warm_s,
                 "shape_reps": args.shape_reps, "shape_warm_s": args.shape_warm_s, "seed": args.seed,
                 "default_table": [list(r) for r in fp8.DEFAULT_TABLE], "started": time.time(),
                 "arm_tables": {a: [list(r) for r in table_for(fp8, parse_arm(a)[0], tables)] for a in arms},
                 "arm_picks": {a: picks(fp8, table_for(fp8, parse_arm(a)[0], tables), ms, shs) for a in arms},
                 "arm_waves": {a: arm_waves(fp8, parse_arm(a)[2]) for a in arms},
                 "arm_splits": {a: splits(fp8, table_for(fp8, parse_arm(a)[0], tables),
                                          arm_waves(fp8, parse_arm(a)[2]), ms, shs, info["sms"]) for a in arms},
                 "per_shape": [s["label"] for s in per_shape],
                 "step_bytes": {str(m): step_bytes(projs, m) for m in ms}},
        "cells": [], "per_shape": [], "errors": [], "cut": None, "broken": False}
    log(f"{path}: {len(tprojs)} GEMMs, {wbytes / 1e9:.2f} GB, built in {time.monotonic() - t0:.0f} s")
    sampler = gc.Sampler(200)
    sampler.start()
    try:
        for m in ms:
            if (time.monotonic() - t_start) / 60 > args.deadline_min:
                res["cut"] = {"m": m, "minutes": round((time.monotonic() - t_start) / 60, 1)}
                log(f"deadline: cut before M {m}")
                break
            acts = bank.acts(m)
            everything = list(range(len(tprojs)))
            for rep in range(1, args.repeats + 1):
                r0 = (rep - 1) % len(runs)
                for arm, pdl in runs[r0:] + runs[:r0]:
                    name, policy, waves = parse_arm(arm)
                    fp8.table(table_for(fp8, name, tables))
                    fp8.tail_split(arm_waves(fp8, waves))
                    set_pdl(ops, pdl)
                    limit = power_limit()
                    where = {"repeat": rep, "m": m, "arm": arm, "pdl": pdl, "shape": None}
                    try:
                        with swizzle_policy(fp8, policy):
                            times, a, b = time_graph(torch, bank.calls(everything, acts, m), args.reps, args.warm_s)
                        st = stats(times)
                        sec = st["median_ms"] * 1e-3
                        cell = {**where, **st, "tb_s": round(wbytes / sec / 1e12, 3),
                                "moved_tb_s": round(step_bytes(projs, m)["total"] / sec / 1e12, 3),
                                "power_limit": limit, **conditions(gc, sampler.samples, a, b)}
                        res["cells"].append(cell)
                        log(f"M {m} rep {rep} {arm} pdl {int(pdl)}: {st['median_ms']:.3f} ms, "
                            f"{cell['sm_mhz_median']} MHz {cell['power_w_median']} W cap {cell['capped_share']}")
                    except Exception as exc:
                        res["errors"].append({**where, "error": f"{type(exc).__name__}: {exc}"[:500]})
                        log(f"M {m} rep {rep} {arm}: failed: {type(exc).__name__}")
                        recover(torch, res, where)
                    for s in per_shape:
                        idx = [i for i, p in enumerate(tprojs) if (p.n, p.k) == (s["n"], s["k"])]
                        where = {"repeat": rep, "m": m, "arm": arm, "pdl": pdl, "shape": s["label"]}
                        try:
                            with swizzle_policy(fp8, policy):
                                pt, p0, p1 = time_graph(torch, bank.calls(idx, acts, m), args.shape_reps,
                                                        args.shape_warm_s)
                            res["per_shape"].append({**where, "gemms": len(idx), **stats(pt),
                                                     "config": fp8._pick(m, s["n"])[1],
                                                     "split_edge": fp8.split_edge(m, s["n"], info["sms"]),
                                                     **conditions(gc, sampler.samples, p0, p1)})
                        except Exception as exc:
                            res["errors"].append({**where, "error": f"{type(exc).__name__}: {exc}"[:500]})
                            recover(torch, res, where)
                fp8.table(list(fp8.DEFAULT_TABLE))
                fp8.tail_split(fp8.TAIL_SPLIT_WAVES)
            write_json(args.out, res)
    except Broken:
        res["broken"] = True
        log("the device did not recover from a failed cell: the run stops")
    finally:
        sampler.stop()
        fp8.table(list(fp8.DEFAULT_TABLE))
        fp8.tail_split(fp8.TAIL_SPLIT_WAVES)
    res["info"]["finished"] = time.time()
    res["info"]["minutes"] = round((time.monotonic() - t_start) / 60, 1)
    write_json(args.out, res)
    log(f"wrote {args.out}: {len(res['cells'])} cells, {len(res['per_shape'])} per-shape, "
        f"{len(res['errors'])} errors, cut {res['cut']}")
    return 0


# -- bits -----------------------------------------------------------------------------------------------------------


def heavy(torch, m: int, k: int, seed: int):
    """Student-t with 3 degrees of freedom × 0.5, BF16: heavy tails, so the scales vary across tokens and groups."""
    torch.manual_seed(seed)
    return (torch.distributions.StudentT(3.0).sample((m, k)) * 0.5).to(device="cuda", dtype=torch.bfloat16)


def bits(args) -> int:
    import torch

    from llm_mini_infer.kernels import fp8

    t_start = time.monotonic()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    configs = [int(c) for c in args.configs.split(",") if c]
    policies = [parse_arm(f"x@{z}")[1] for z in args.swizzle.split(",") if z]
    max_m = args.max_m
    sms = fp8._device_info(dev)[0]
    seen: dict[tuple[int, int], str] = {}
    for _, projs, shs in load_models(args):
        for s in sorted(shs, key=lambda s: layer_order(projs)[s["n"], s["k"]]):
            seen.setdefault((s["n"], s["k"]), s["label"])
    res: dict[str, Any] = {"info": {"gpu": gpu_info(), "max_m": max_m, "ref": {"config": BITS_REF, "m": max_m},
                                    "configs": configs, "split": args.split, "sms": sms, "seed": args.seed + 1,
                                    "models": [str(p) for p in args.model],
                                    "input": "Student-t(3) x 0.5, seed = shape index", "started": time.time()},
                           "shapes": {}}
    for si, ((n, k), label) in enumerate(seen.items()):
        w, ws = fp8.quantize_weight(torch.randn((n, k), device=dev, generator=gen) * 0.02)
        x = heavy(torch, max_m, k, si)
        ref = fp8.gemm_cutlass(fp8.quant_ref(x), w, ws, BITS_REF)
        arms = [(c, pol) for c in configs for pol in policies]
        rows: dict[str, Any] = {f"c{c}" + ("" if pol == "auto" else f"@{pol}"): {"differing": [], "most_rows": 0,
                                                                                "errors": [], "skipped": 0}
                                for c, pol in arms}
        l2 = fp8._device_info(dev)[1]
        for m in range(1, max_m + 1):
            a = fp8.quant_ref(x[:m])
            for c, pol in arms:
                r = rows[f"c{c}" + ("" if pol == "auto" else f"@{pol}")]
                if pol != "auto" and swizzle_for(n, k, l2, pol) == swizzle_for(n, k, l2):
                    r["skipped"] += 1  # the same launch as auto's
                    continue
                try:
                    with swizzle_policy(fp8, pol):
                        out = fp8.gemm_cutlass(a, w, ws, c)
                except Exception as exc:
                    r["errors"].append({"m": m, "error": f"{type(exc).__name__}: {exc}"[:300]})
                    continue
                nb = int((out.view(torch.int16) != ref[:m].view(torch.int16)).any(dim=1).sum())
                if nb:
                    r["differing"].append(m)
                    r["most_rows"] = max(r["most_rows"], nb)
        if args.split:
            rows[f"split/{args.split}"] = split_bits(torch, fp8, x, w, ws, max_m, args.split, sms)
        res["shapes"][label] = {c: {"ms_tested": max_m - len(r["errors"]) - r["skipped"],
                                    "ms_differing": r["differing"], "most_rows_differing": r["most_rows"],
                                    "errors": r["errors"][:20], "error_count": len(r["errors"]),
                                    **({"edges": r["edges"], "split": r["split"]} if "edges" in r else {})}
                                for c, r in rows.items()}
        log(f"bits {label}: " + ", ".join(f"{c} {len(r['ms_differing'])} of {r['ms_tested']} differ"
                                          for c, r in res["shapes"][label].items()))
        del w, ws, x, ref
        torch.cuda.empty_cache()
    res["info"]["finished"] = time.time()
    res["info"]["minutes"] = round((time.monotonic() - t_start) / 60, 1)
    res["all_equal"] = all(not r["ms_differing"] and not r["error_count"] for s in res["shapes"].values()
                           for r in s.values())
    if args.split and not any(r.get("split") for s in res["shapes"].values() for r in s.values()):
        res["all_equal"] = False  # nothing split: no check
        log(f"--split {args.split}: no shape splits at any M up to {max_m}")
    write_json(args.out, res)
    log(f"wrote {args.out}: every configuration equal at every M: {res['all_equal']}")
    return 0 if res["all_equal"] else 1


def split_bits(torch, fp8, x, w, ws, max_m: int, waves: int, sms: int) -> dict[str, Any]:
    """The tail split (`fp8.tail_split(waves)`, the default table) against the one-launch GEMM at each M up to `max_m`
    where it applies (`fp8.split_edge`); the other M are skipped (one launch, as the configurations' check). `split`
    counts the M whose GEMM ran as two launches: an M that splits but ran as one is an error."""
    n = w.shape[0]
    saved, prev, inner = fp8.table(), fp8.tail_split(), fp8._gemm_split
    fp8.table(list(fp8.DEFAULT_TABLE))
    fp8.tail_split(waves)
    ms = [m for m in range(1, max_m + 1) if fp8.split_edge(m, n, sms)]
    r: dict[str, Any] = {"differing": [], "most_rows": 0, "errors": [], "skipped": max_m - len(ms), "edges": {},
                         "split": 0}
    ran = []

    def counted(*a, **kw):
        ran.append(1)
        return inner(*a, **kw)

    fp8._gemm_split = counted
    try:
        for m in ms:
            r["edges"].setdefault(str(fp8.split_edge(m, n, sms)), []).append(m)
            a = fp8.quant_ref(x[:m])
            try:
                one = fp8.gemm_cutlass(a, w, ws, fp8._pick(m, n)[1])
                ran.clear()
                got = fp8.gemm(a, w, ws)
                if len(ran) != 1:
                    raise RuntimeError(f"ran as {'one launch' if not ran else f'{len(ran)} splits'}")
                r["split"] += 1
            except Exception as exc:
                r["errors"].append({"m": m, "error": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            nb = int((got.view(torch.int16) != one.view(torch.int16)).any(dim=1).sum())
            if nb:
                r["differing"].append(m)
                r["most_rows"] = max(r["most_rows"], nb)
    finally:
        fp8._gemm_split = inner
        fp8.table(saved)
        fp8.tail_split(prev)
    r["edges"] = {e: [v[0], v[-1]] for e, v in r["edges"].items()}
    return r


# -- launches -------------------------------------------------------------------------------------------------------


def launches(args) -> int:
    import torch
    from torch.profiler import ProfilerActivity, profile

    from llm_mini_infer.kernels import fp8

    dev = torch.device("cuda")
    info = device_info(torch, dev)
    configs = [int(c) for c in args.configs.split(",")]
    ms = parse_ms(args.ms)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    res: dict[str, Any] = {"info": {**info, "ms": ms, "configs": configs}, "launches": []}
    seen: dict[tuple[int, int], str] = {}
    for _, _, shs in load_models(args):
        for s in shs:
            seen.setdefault((s["n"], s["k"]), s["label"])
    x = {k: torch.randn((max(ms), k), device=dev, dtype=torch.bfloat16, generator=gen) for _, k in seen}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace = args.out.parent / f".launches-{os.getpid()}.trace.json"
    for (n, k), label in seen.items():
        w, ws = fp8.quantize_weight(torch.randn((n, k), device=dev, generator=gen) * 0.02)
        for m in ms:
            a = fp8.quant_ref(x[k][:m])
            for c in configs:
                fp8.gemm_cutlass(a, w, ws, c)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    fp8.gemm_cutlass(a, w, ws, c)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(trace))
                recorded = [ev for ev in json.loads(trace.read_text()).get("traceEvents", [])
                            if ev.get("cat") == "kernel"]
                trace.unlink()
                res["launches"].append({"shape": label, "m": m, "config": c,
                                        **geometry(m, n, k, c, info["sms"], info["l2_bytes"]),
                                        "recorded": [{"name": ev.get("name", "")[:160],
                                                      **{key: ev.get("args", {}).get(key) for key in
                                                         ("grid", "block", "registers per thread", "shared memory",
                                                          "blocks per SM", "warps per SM",
                                                          "est. achieved occupancy %")}} for ev in recorded]})
        del w, ws
        torch.cuda.empty_cache()
    for r in res["launches"]:
        grids = [math.prod(x["grid"]) for x in r["recorded"] if x.get("grid")]
        r["grid_recorded"] = grids[0] if len(grids) == 1 else grids
        r["grid_matches"] = grids == [r["grid"]]
    res["all_match"] = all(r["grid_matches"] for r in res["launches"])
    write_json(args.out, res)
    log(f"wrote {args.out}: {len(res['launches'])} launches, grids as computed: {res['all_match']}")
    return 0


# -- main -----------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    def add(name: str, fn, model: bool = True, **defaults):
        p = sub.add_parser(name, help=fn.__doc__ or name)
        p.set_defaults(fn=fn)
        if model:
            p.add_argument("--model", type=Path, action="append", required=True,
                           help="a checkpoint directory or a config.json; repeatable (step takes one)")
        p.add_argument("--out", type=Path, required=name != "layout")
        p.add_argument("--seed", type=int, default=0)
        return p

    p = add("layout", layout)
    p.add_argument("--ms", default="1,6,48,144,640", help="the M of the byte counts ('1-32,48')")
    p = add("ceiling", ceiling, model=False)
    p.add_argument("--buffer-gib", type=int, default=4, help="the buffer, in whole GiB (read in 1 GiB kernels)")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--warm-s", type=float, default=2.0)
    for name, fn in (("shapes", shapes), ("step", step)):
        p = add(name, fn)
        p.add_argument("--ms", required=True, help="the M values ('1-32,48')")
        p.add_argument("--pdl", default="on", help="on, off or on,off: PDL in the captured graphs")
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--reps", type=int, default=20 if name == "shapes" else 40, help="timed replays a cell")
        p.add_argument("--warm-s", type=float, default=0.25 if name == "shapes" else 1.5)
        p.add_argument("--deadline-min", type=float, default=60.0)
    p = sub.choices["shapes"]
    p.add_argument("--configs", default="0,1,2,3")
    p.add_argument("--swizzle", default="auto", help="scheduler swizzles (auto, 1, 2, 4, 8; comma list): "
                   "a policy that gives auto's swizzle for a cell is skipped")
    p.add_argument("--shapes", default="", help="only these shapes (labels or NxK, comma list)")
    p.add_argument("--ceiling", type=Path, help="a `ceiling` report: each cell's % of its best read")
    p = sub.choices["step"]
    p.add_argument("--arms", default="default,c0,c1,c2,c3")
    p.add_argument("--tables", type=Path, help="JSON {name: [[max M, max N, backend, config], ...]}: named arms")
    p.add_argument("--per-shape", default="none", help="'all', 'none' or shapes (labels or NxK) timed per arm")
    p.add_argument("--shape-reps", type=int, default=20)
    p.add_argument("--shape-warm-s", type=float, default=0.25)
    p = add("bits", bits)
    p.add_argument("--max-m", type=int, default=1152)
    p.add_argument("--configs", default="0,1,2,3", help="configurations to check ('' for none)")
    p.add_argument("--swizzle", default="auto", help="swizzles to check too (auto, 1, 2, 4, 8; comma list)")
    p.add_argument("--split", type=int, default=0, help="also the tail split of up to this many rounds against one "
                   "launch, at every M it applies to (0: not checked)")
    p = add("launches", launches)
    p.add_argument("--ms", default="6,144,513,640")
    p.add_argument("--configs", default="0,1,2,3")
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
