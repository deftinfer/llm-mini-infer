# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# check_free_memory is adapted from vllm/v1/worker/utils.py of vLLM v0.30.0 (https://github.com/vllm-project/vllm), and
# changed for llm-mini-infer.
"""The step helpers both CUDA runners use (`runner.CudaRunner`, Qwen3.5/3.8; `gemma.GemmaRunner`, Gemma 4): the
startup checks, the graph buckets' defaults and the synthetic steps' rows, the static input block (`_Static`) the step
body reads, the pinned staging buffers (`_Staging`; two alternate, because a plan's data must survive until its step
runs on the device), MTP verification, the split step's rule and the step's timing, the mirror check, and the
penalties' warm-up rows and admission checks."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...sched.plan import StepPlan
from ..base import PlanError
from . import sync_check
from .penalties import PenaltyTables, commit_mtp, stage_admit

PROFILE_MARGIN_BYTES = 512 << 20  # left unused on top of the measured peak (fragmentation, lazy allocations)
COPY_PART_BYTES = PROFILE_MARGIN_BYTES // 2  # the most a part of `copy_rows` takes: it fits in the margin
CPU_POOL_BYTES = 1 << 30  # pool memory reported on CPU unless dev.runner.cuda.memory_gb says otherwise
_HOOK_CHUNK = 256  # tokens per logits-hook call (256 × 248k × 4 B = 254 MB of fp32 logits)
_LEAD_CYCLES = 200_000_000  # a device sleep of about 70-100 ms (2-3 GHz) ahead of a timed profile step

# Row kinds (the static block's r_kind)
_NO_SAMPLE, _SAMPLE, _VERIFY = 0, 1, 2


def check_free_memory(free: int, total: int, utilization: float, device: str) -> None:
    """The startup check: this server claims `utilization` of the device's memory, so that much must be free when it
    starts. On a time-sliced GPU another process or container can hold memory on the same device; starting anyway
    would shrink the KV and state pools, or fail minutes later after the weights loaded."""
    want = math.ceil(total * utilization)
    if free < want:
        raise RuntimeError(
            f"Free memory on device {device} ({free / 2**30:.2f}/{total / 2**30:.2f} GiB) on startup is less than "
            f"llm-mini-infer's share (runner.cuda.memory_utilization {utilization:g}: {want / 2**30:.2f} GiB): "
            f"{(total - free) / 2**30:.2f} GiB are in use, by another process (on a time-sliced Kubernetes GPU, "
            "another pod) or a previous server still exiting. Free the GPU, or lower runner.cuda.memory_utilization.")


def require_cuda_device() -> None:
    """A CUDA runner's first check: torch must see a GPU, or startup fails, naming the setting. Nothing falls back
    (runner.kind is never derived from what is visible), so a server whose GPU went missing fails here instead of
    serving the fake runner's random tokens."""
    if torch.cuda.is_available():
        return
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    why = ("torch was built without CUDA" if not torch.backends.cuda.is_built() else
           f"no device or driver (CUDA_VISIBLE_DEVICES {'unset' if cvd is None else repr(cvd)})")
    raise RuntimeError(f"runner.kind cuda (the default) needs a CUDA GPU, and torch {torch.__version__} sees none: "
                       f"{why}. runner.kind fake answers with random tokens (tests); dev.runner.cuda.device cpu runs "
                       "the torch reference")


def default_decode_buckets(max_num_seqs: int) -> list[int]:
    """Batch sizes with a decode graph: 1, 2, 4, 8, then every 8 up to 32, every 16 above and `max_num_seqs` (a padded
    row costs a little attention and GDN work; the weights are read once whatever the batch)."""
    out = [b for b in (1, 2, 4, 8, 16, 24, 32) if b < max_num_seqs]
    out += list(range(48, max_num_seqs, 16))
    return sorted({*out, max_num_seqs})


def step_rows(tokens: int, max_model_len: int, max_rows: int) -> list[int]:
    """The prompt lengths of a synthetic step of `tokens` tokens (the memory profile, graph capture): one row when a
    request can be that long, else the fewest rows of at most max_model_len − 64 tokens (room for the decode steps a
    synthetic row reserves, so that each fits a slot's page table). At most `max_rows` (max_num_seqs): a step no set of
    requests can fill is cut to one that can."""
    if tokens <= max_model_len:
        return [tokens]
    longest = max(1, max_model_len - 64)
    n = -(-tokens // longest)
    if n > max_rows:
        return [longest] * max_rows
    q, r = divmod(tokens, n)
    return [q + (i < r) for i in range(n)]


def default_token_buckets(max_tokens: int) -> list[int]:
    """Token counts with a breakable graph: 16, 32, 64, 128, then every 128 up to the budget (padding wastes at most
    one 128-row GEMM tile above 128 tokens)."""
    out = [t for t in (16, 32, 64, 128) if t < max_tokens] + list(range(256, max_tokens, 128))
    return sorted({*out, max_tokens})


@dataclass
class LogitsChunk:
    """Passed to a CUDA runner's `logits_hook` (tests): full logits of some of a step's tokens."""

    step_id: int
    rows: np.ndarray  # SCHED row (plan order) of each token
    positions: np.ndarray  # position of each token: the step's own (device rows: the device's seq_len, exact under MTP)
    logits: torch.Tensor  # [n, vocab] fp32, on the device


class _CpuEvent:
    """CUDA-event stand-in on CPU, where work runs synchronously."""

    __slots__ = ("t",)

    def __init__(self) -> None:
        self.t = 0

    def record(self, stream: Any = None) -> None:
        self.t = time.perf_counter_ns()

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end: _CpuEvent) -> float:
        return (end.t - self.t) / 1e6


class _Static:
    """The static device inputs and outputs of the step body, at fixed addresses for every CUDA graph.

    One int64 block, filled by one H2D copy per step:
    - per token: `slot`, `tok` (explicit token; −1 − i for device input: window token i, the pending token at 0),
      `pos` (explicit position; −1 − i: the slot's seq_len + i), `dtok` (MTP: the drafter's input token at this
      position, the token after it; −1: the target's sample here);
    - per sample token (MTP decode rows: their 1 + k tokens; SAMPLE rows: the last): `s_idx` (its token), `s_slot`,
      `s_put` (where its sample goes in `y_tok`; tmax: the dump), `s_mask` (its grammar mask's row in the mask buffer,
      −1: none; read by the split steps' sampling only);
    - per row: `r_slot`, `r_nq` (n_query; the seq_len advance of explicit rows), `r_kind` (no sample, SAMPLE,
      verify), `r_start` (first token), `r_s0` (first sample token);
    - per sample row: `c_row` (its row; the drafter chains from it), `c_slot` (its slot; padding: 0).
    Outputs per sample row (`out`): tokens [S, 1 + k], n_out, status, and under MTP the drafts it made [S, k]; then
    per row `out_nf`, 1 where its last token's final hidden state is not finite (Gemma 4's runner, outside decode
    graphs: `runner.cuda.gemma`; the Qwen runner leaves it 0 and reads none of it).
    `hid_out` holds the forward's hidden states: of every token under MTP (mid-chunk checkpoints and the split steps'
    sampling read them), of the sample tokens without. Padding: slot 0 (`_stage_static`)."""

    def __init__(self, tmax: int, s: int, smax: int, width: int, k: int, hidden: int, dtype: torch.dtype,
                 device: torch.device, mm: bool = False, mrope: bool = False):
        self.tmax, self.s, self.smax, self.width = tmax, s, smax, width
        names = [("slot", tmax), ("tok", tmax), ("pos", tmax), ("dtok", tmax), ("s_idx", smax), ("s_slot", smax),
                 ("s_put", smax), ("s_mask", smax), ("r_slot", s), ("r_nq", s), ("r_kind", s), ("r_start", s),
                 ("r_s0", s), ("c_row", s), ("c_slot", s)]
        # Images: per token the encoder row of its input (−1: its token's embedding), of the drafter's input (MTP), and
        # its three M-RoPE deltas (consecutive: `rd` is a [3, tmax] view)
        if mm:
            names.append(("emb", tmax))
            if k:
                names.append(("demb", tmax))
        if mrope:
            names += [("rd0", tmax), ("rd1", tmax), ("rd2", tmax)]
        self.off: dict[str, int] = {}
        o = 0
        for name, n in names:
            self.off[name] = o
            o += n
        self.size = o
        self.block = torch.zeros(o, dtype=torch.int64, device=device)
        for name, n in names:
            setattr(self, name, self.block[self.off[name]:self.off[name] + n])
        if mrope:
            self.rd = self.block[self.off["rd0"]:self.off["rd0"] + 3 * tmax].view(3, tmax)
        self.out = torch.zeros(s * (width + 3 + k), dtype=torch.int64, device=device)
        self.out_tok = self.out[:s * width].view(s, width)
        self.out_n = self.out[s * width:s * (width + 1)]
        self.out_st = self.out[s * (width + 1):s * (width + 2)]
        self.out_dr = self.out[s * (width + 2):s * (width + 2 + k)].view(s, k)
        self.out_nf = self.out[s * (width + 2 + k):]
        self.hid_out = torch.zeros((tmax, hidden), dtype=dtype, device=device)
        self.y = torch.zeros(smax, dtype=torch.int64, device=device)  # the samples of the sample tokens
        self.y_st = torch.zeros(smax, dtype=torch.int64, device=device)
        self.arange64 = torch.arange(max(tmax, smax, s) + 1, dtype=torch.int64, device=device)
        self.arange32 = torch.arange(s + 1, dtype=torch.int32, device=device)
        self.ones32 = torch.ones(s, dtype=torch.int32, device=device)
        if k:
            self.y_tok = torch.zeros(tmax + 1, dtype=torch.int64, device=device)
            self.drafts = torch.zeros((k, s), dtype=torch.int64, device=device)  # the chain's drafts, step-major
            self.d_st = torch.zeros(s, dtype=torch.int64, device=device)  # the drafter's statuses (ignored)
            self.d_len = torch.zeros(s, dtype=torch.int64, device=device)  # the chain's true KV lengths
            self.kv_len = torch.zeros(s, dtype=torch.int64, device=device)  # the target's true KV lengths


class _Staging:
    """Pinned host arrays for one step and their device twin. Two alternate; see the module docstring."""

    def __init__(self, device: torch.device, cap_i: int, cap_f: int, cap_rows: int, static_size: int, out_size: int,
                 px_bytes: int = 0, cap_b: int = 0):
        pin = device.type == "cuda"
        self.px = torch.empty(px_bytes, dtype=torch.uint8, pin_memory=pin) if px_bytes else None  # ENCODE's pixels
        self.npx = self.px.numpy() if self.px is not None else None
        self.hi = torch.empty(cap_i, dtype=torch.int64, pin_memory=pin)
        self.hf = torch.empty(cap_f, dtype=torch.float32, pin_memory=pin)
        self.h32 = torch.empty(16 * cap_rows + 32, dtype=torch.int32, pin_memory=pin)
        self.hs = torch.zeros(static_size, dtype=torch.int64, pin_memory=pin)  # the static input block
        self.tok = torch.empty(out_size, dtype=torch.int64, pin_memory=pin)  # D2H target: the static outputs
        self.ni, self.nf, self.n32 = self.hi.numpy(), self.hf.numpy(), self.h32.numpy()
        self.ns, self.ntok = self.hs.numpy(), self.tok.numpy()
        # The device twins, on CPU too: an array staged after `upload` never reaches its twin, on CPU as on the GPU, so
        # the CPU tests catch it
        self.di = torch.empty(cap_i, dtype=torch.int64, device=device)
        self.df = torch.empty(cap_f, dtype=torch.float32, device=device)
        self.dout = torch.empty(out_size, dtype=torch.int64, device=device)  # the step's outputs, kept
        # int32 words copied to the device (penalties: the prompt bitsets and bias ids of admissions)
        self.hb = torch.empty(cap_b, dtype=torch.int32, pin_memory=pin)
        self.nb = self.hb.numpy()
        self.db = torch.empty(cap_b, dtype=torch.int32, device=device)
        self.ki = self.kf = self.k32 = self.kb = 0
        self.handle: Any = None  # the step that last used this buffer (its runner's `_Handle`)

    def reset(self) -> None:
        self.ki = self.kf = self.k32 = self.kb = 0

    def put(self, a: np.ndarray) -> int:
        off, n = self.ki, len(a)
        if off + n > len(self.ni):
            raise RuntimeError(f"staging buffer too small ({off + n} > {len(self.ni)})")
        self.ni[off:off + n] = a
        self.ki = off + n
        return off

    def putf(self, a: np.ndarray) -> int:
        off, n = self.kf, len(a)
        if off + n > len(self.nf):
            raise RuntimeError(f"float staging too small ({off + n} > {len(self.nf)})")
        self.nf[off:off + n] = a
        self.kf = off + n
        return off

    def putb(self, a: np.ndarray) -> int:
        off, n = self.kb, len(a)
        if off + n > len(self.nb):
            raise RuntimeError(f"int32 word staging too small ({off + n} > {len(self.nb)})")
        self.nb[off:off + n] = a
        self.kb = off + n
        return off

    def put32(self, a: np.ndarray) -> torch.Tensor:
        """A pinned int32 host view (attention planning reads it and copies it to the device in stream order)."""
        off, n = self.k32, len(a)
        if off + n > len(self.n32):
            raise RuntimeError(f"int32 staging too small ({off + n} > {len(self.n32)})")
        self.n32[off:off + n] = a
        self.k32 = off + n
        return self.h32[off:off + n]

    def upload(self, static: _Static | None) -> None:
        if self.ki:
            self.di[:self.ki].copy_(self.hi[:self.ki], non_blocking=True)
        if self.kf:
            self.df[:self.kf].copy_(self.hf[:self.kf], non_blocking=True)
        if self.kb:
            self.db[:self.kb].copy_(self.hb[:self.kb], non_blocking=True)
        if static is not None:
            static.block.copy_(self.hs, non_blocking=True)

    def i(self, off: int, n: int) -> torch.Tensor:
        return self.di[off:off + n]

    def f(self, off: int, n: int) -> torch.Tensor:
        return self.df[off:off + n]

    def b(self, off: int, n: int) -> torch.Tensor:
        return self.db[off:off + n]


def _bucket(buckets: list[int], n: int) -> int | None:
    for b in buckets:
        if b >= n:
            return b
    return None


def copies_overlap(ids: np.ndarray) -> bool:
    """Whether a source of a plan's copies (`ids`: the sources, then as many destinations) is also a destination."""
    src, dst = np.split(ids, 2)
    return bool(np.isin(src, dst).any())


def copy_rows(t: torch.Tensor, dim: int, src: torch.Tensor, dst: torch.Tensor, *, whole: bool = False) -> None:
    """Copy the rows `src` of `t` along `dim` onto its rows `dst`, at most `COPY_PART_BYTES` (and at least one row) at a
    time: each part is gathered, then scattered, in memory that the memory profile's margin holds. `whole`: gather every
    row first, for copies that overlap (`copies_overlap`): a plan's sources are all read before any destination is
    written (`sched.plan`)."""
    n = src.shape[0]
    part = n if whole else max(1, COPY_PART_BYTES // (t.numel() // t.shape[dim] * t.element_size()))
    for i in range(0, n, part):
        t.index_copy_(dim, dst[i:i + part], t.index_select(dim, src[i:i + part]))


def mtp_verify(s: _Static, tb: Any, r_slot: torch.Tensor, rp: int, cr: int, st: int,
               k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MTP verification (architecture.md, "Speculative decoding") in both CUDA runners' step bodies (graph-safe). The
    target's samples of the step's sample tokens are `s.y[:st]` (statuses `s.y_st`). A verify row (kind _VERIFY) is
    the window [pending, v drafts], v = its `r_nq` − 1, at most `k` (the widest window the body was built for: the
    step's count in a decode graph, the runner's k otherwise): its drafts are accepted while each equals the target's
    sample at its position, is no stop token, keeps the bonus below the slot's `max_len` and the sample there has
    status 0 (finite, mask not empty). The bonus (the target's sample after the `a` accepted drafts) becomes pending,
    and seq_len += 1 + a.
    Explicit rows advance by n_query; a SAMPLE row's sample becomes pending. Writes each sample row's outputs (tokens
    [cr, 1 + k], n_out, status) and, with penalties, counts the committed samples (`penalties.commit_mtp`); returns
    per row (a, verify rows, rows that sampled)."""
    kind = s.r_kind[:rp]
    ar = s.arange64[:1 + k]
    win = (s.r_s0[:rp, None] + ar[None, :]).clamp(max=max(st - 1, 0))
    yw, nw = s.y[win], s.y_st[win]
    ver = (kind == _VERIFY) & (r_slot > 0)
    cur = tb.seq_len.index_select(0, r_slot)
    lim = tb.max_len.index_select(0, r_slot)
    ok = (tb.drafts.index_select(0, r_slot)[:, :k] == yw[:, :k]) & \
        ~(tb.stop.index_select(0, r_slot)[:, :, None] == yw[:, None, :k]).any(1) & \
        (cur[:, None] + 2 + ar[None, :k] <= lim[:, None] - 1) & (nw[:, :k] == 0) & \
        (ar[None, :k] < (s.r_nq[:rp] - 1)[:, None])  # a row narrower than k verifies its own drafts only
    a = ok.long().cumprod(1).sum(1) * ver
    bonus = yw.gather(1, a[:, None])[:, 0]
    bst = nw.gather(1, a[:, None])[:, 0]
    sampled = kind > _NO_SAMPLE
    c_row = s.c_row[:cr]
    n_out = torch.where(ver, 1 + a, sampled.long())
    s.out_tok[:cr, :1 + k] = yw[c_row]
    s.out_n[:cr] = n_out[c_row]
    s.out_st[:cr] = bst[c_row]
    adv = torch.where(ver, 1 + a, s.r_nq[:rp]) * (r_slot > 0)
    tb.seq_len.index_add_(0, r_slot, adv)
    tb.pending.index_copy_(0, r_slot, torch.where(sampled, bonus, tb.pending.index_select(0, r_slot)))
    if tb.pen is not None:  # the committed samples count for penalised slots (`runner.cuda.penalties`)
        commit_mtp(tb.pen, r_slot, yw, n_out, nw, ar)
    return a, ver, sampled


def exact_kv_lens(seq_len: torch.Tensor, r_slot: torch.Tensor, nq: int, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Decode rows' true KV lengths under MTP, read on the host: their slots' device `seq_len` plus their `nq` queries,
    which the host otherwise knows only within [lb, ub]. The read waits for everything queued, the step in flight
    included, so the launch it is part of overlaps no step: for a decode graph's attention plan that fits no safe split
    (`kernels.flashinfer.UnfitPlan`), nowhere else on the step path."""
    with sync_check.allowed():
        kv = seq_len.index_select(0, r_slot).cpu().numpy().astype(np.int64) + nq
    if ((kv < lb) | (kv > ub)).any():
        raise RuntimeError(f"device KV lengths {kv.tolist()} outside the host's bounds {lb.tolist()} to {ub.tolist()}")
    return kv


def split_step(n_masks: int, n_rows: int, grammar: bool) -> bool:
    """Whether a step runs as its forward (`launch_forward`) and its sampling (`launch_sample`): it has MASKED rows
    (their masks come in between), or, on a runner with grammar masks (structured output), any rows at all."""
    return n_masks > 0 or (grammar and n_rows > 0)


def forward_running(h: Any) -> bool:
    """`Runner.forward_pending` of a step's handle: its forward-end event (`fwd_end`: a split step's `events[1]`,
    recorded between the forward and the sampling) not reached yet on the device. A fused step records that event only
    after its sampling, and an eager CPU step has no device: no `fwd_end` for either, False."""
    return h.fwd_end is not None and not h.fwd_end.query()


@contextmanager
def plan_bracket(h: Any, timed: bool) -> Iterator[None]:
    """Brackets a step's attention planning (`timed`: a CUDA step, not a capture) for `step_timing`: when the device has
    run out of work before the host finished the plans (a late launch), the handle keeps the bracket (`plan_events`) and
    `wait` counts that wait idle before the step; otherwise the time between the two events is the plans' own copies,
    busy."""
    e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if timed else None
    if e is not None:
        e[0].record()
    yield
    if e is not None:
        late = e[0].query()  # the device reached the plans' start: it waits for the host
        e[1].record()
        h.plan_events = e if late else None


def step_timing(h: Any, cuda: bool) -> dict[str, int]:
    """A waited step's timing fields of `StepResult` from its handle's events (`events`: the device work's start, the
    forward's end, the sampling's start, the end; `prev_end`, `plan_events`, `enc_events`, `fwd_end`): busy = start to
    end less the gap between a split step's forward and its sampling (idle inside), and less a late launch's planning
    (`plan_bracket`), which counts idle before the step with the time since the previous step's end; a split step's
    sampling (0 for the others); the encoder's time. An eager body also idles inside itself whenever the host enqueues
    kernels slower than they run, which counts as busy here. On CPU nothing idles."""
    ev = h.events
    sample = ev[2].elapsed_time(ev[3])
    busy = ev[0].elapsed_time(ev[1]) + sample
    if cuda:
        inside = ev[1].elapsed_time(ev[2])
        before = h.prev_end.elapsed_time(ev[0]) if h.prev_end is not None else 0.0
        if h.plan_events is not None:  # a late launch: the device waited for the attention plans
            gap = max(0.0, h.plan_events[0].elapsed_time(h.plan_events[1]))
            busy -= gap
            before = max(0.0, before) + gap
    else:
        inside = before = 0.0
    enc_ns = int(h.enc_events[0].elapsed_time(h.enc_events[1]) * 1e6) if h.enc_events is not None else 0
    return dict(gpu_busy_ns=int(busy * 1e6), gpu_idle_before_ns=max(0, int(before * 1e6)),
                gpu_idle_inside_ns=max(0, int(inside * 1e6)), encoder_busy_ns=enc_ns,
                gpu_sample_ns=int(sample * 1e6) if h.fwd_end is not None else 0)


def check_mirror(tables: Any, mirror: Any, cuda: bool) -> None:
    """Debug (dev.runner.cuda.check), both runners' check after a step's sampling: the device seq_len lies in the host
    mirror's range for admitted slots, and an admitted slot has a pending token exactly when the mirror says it has
    sampled. Syncs."""
    if cuda:
        torch.cuda.synchronize()
    dev = tables.seq_len.cpu().numpy()
    m = mirror
    bad = np.flatnonzero(m.admitted & ((dev < m.seq_len) | (dev > m.seq_len + m.slack)))
    if bad.size:
        raise AssertionError(f"device seq_len {dev[bad].tolist()} outside the host mirror "
                             f"[{m.seq_len[bad].tolist()}, +{m.slack[bad].tolist()}] for slots {bad.tolist()}")
    pend = tables.pending.cpu().numpy()
    if (m.admitted & m.sampled & (pend < 0)).any() or (m.admitted & ~m.sampled & (pend >= 0)).any():
        raise AssertionError("pending tokens disagree with the host mirror's sampled flags")


def warm_terms(lens: list[int]) -> list[dict | None]:
    """Both runners' warm-up: penalties and a logit bias on its first row (greedy) and third (top-p and min-p), so the
    sampler's terms path and their bookkeeping run before the graphs are captured."""
    t = [dict(rep=1.1, pres=0.5, freq=0.25, prompt_len=n, bias_ids=[1, 3], bias_val=[2.0, -1.5]) for n in lens]
    return [t[i] if i in (0, 2) else None for i in range(len(lens))]


def stage_terms(plan: StepPlan, st: Any, adm: np.ndarray, seq: np.ndarray, mirror: Any,
                pen: PenaltyTables | None, max_model_len: int) -> Any:
    """Both runners' `_stage_effects` for the ADMITs' penalties and logit bias (`runner.cuda.penalties`): checked
    against the plan's contract (`sched.plan`), staged, and the mirror's `terms` and `prompt_len` set; None when the
    runner has no penalties, after checking that the plan brings none."""
    from ...sched.plan import ADMIT_PENALTIES

    pen_on = (plan.admit_flags & ADMIT_PENALTIES) != 0
    nb = plan.admit_bias_n
    if pen is None:
        if pen_on.any() or (len(nb) and nb.any()):
            raise PlanError(f"step {plan.step_id}: ADMIT with penalties or a logit bias, but this runner was built "
                            "without them (server.penalties)")
        return None
    plen = plan.admit_prompt_len
    if (nb < 0).any() or (nb > plan.admit_bias_ids.shape[1]).any() or (plen < 0).any() or \
            (plen > max_model_len).any() or (pen_on & (seq > plen)).any():
        raise PlanError(f"step {plan.step_id}: ADMIT with bias counts {nb.tolist()} or prompt lengths {plen.tolist()} "
                        "out of range (a penalised admission resumes within its prompt)")
    for i in np.flatnonzero(nb).tolist():
        ids = plan.admit_bias_ids[i, :nb[i]]
        if ids[0] < 0 or ids[-1] >= pen.vocab or (len(ids) > 1 and (np.diff(ids) <= 0).any()):
            raise PlanError(f"step {plan.step_id}: ADMIT with logit bias ids that are not distinct, ascending and "
                            "in the vocabulary")
    rp = np.stack([plan.admit_rep, plan.admit_pres, plan.admit_freq])
    if not np.isfinite(rp).all() or (plan.admit_rep <= 0).any():
        raise PlanError(f"step {plan.step_id}: ADMIT with penalties that are not finite, or a repetition penalty "
                        "not above 0")
    return stage_admit(plan, mirror, st, adm, pen.vocab)
