"""`CudaRunnerBase`: what both CUDA runners (`runner.CudaRunner`, Qwen3.5/3.8; `gemma.GemmaRunner`, Gemma 4) share of
the step protocol (`runner.base.Runner`), and the step's handle (`_Handle`)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import msgspec
import numpy as np
import torch

from ...sched.plan import StepPlan
from ..base import NONFINITE, HeadCounters, Runner, StepResult
from . import sync_check as sync_checks
from .graphs import graph_name, parse_graph_name
from .heads import NO_HEADS, Heads
from .plan_checks import check_drafts, check_grammar, check_mask_count, check_no_masks, check_overrides
from .step import _LEAD_CYCLES, _VERIFY, _CpuEvent, _Staging, check_mirror, plan_bracket, split_step, step_timing

log = logging.getLogger(__name__)


class _Handle:
    """A launched step, from `launch_forward` until `wait` returns its result."""

    __slots__ = ("checks", "enc_events", "events", "fwd_end", "internal", "lp", "mtp_rows", "n_sample", "n_sched",
                 "observe", "parity", "plan_events", "prev_end", "result", "s_plan_rows", "split", "stage", "step_id")


class CudaRunnerBase(Runner):
    """The step protocol both CUDA runners share. Each family supplies its staging, layout and body (`_stage_effects`,
    `_layout`, `_stage_static`, `_apply_effects`, `_mode`, `_sizes`, `_row_meta`, `_eager`, `_capture`, `_body`), and
    a hook for each difference between the families' steps: `_refuse` (what a plan may not hold), `_break_ctx` (the
    contexts a breakable graph reads) and `_eager_sample` (a split step's sampling, eagerly); the hooks at the end of
    this class default to one family's behaviour, and the other overrides them. `ov`: the draft overrides
    (`runner.cuda.overrides`; Gemma 4's assistant only, else None)."""

    ov: Any = None

    def _synthetic_tokens(self, slot: int, n: int, start: int = 0) -> np.ndarray:
        return ((np.arange(start, start + n, dtype=np.int64) * 7919 + slot) % self.cfg.vocab_size).astype(np.int32)

    def _run(self, plans: list[Callable[[], StepPlan]], lead: bool = False, heads: list[Heads] = (),
             launch_ms: list[float] | None = None, lead_cycles: int = _LEAD_CYCLES) -> list[StepResult]:
        """Drive internal plans (profile, warm-up) in the engine's call order: launch N+1, wait N, sample N+1. Each plan
        is built just before it is launched: PlanBuilder reuses its buffers two plans later. Returns the steps' results.
        Masks allow every token, and each masked step samples on the next heads of `heads` (then NO_HEADS), with the
        sparse head's ids those of the first tokens: no counter or universe moves. `lead`: a device sleep of
        `lead_cycles` before each step, so its device time excludes the host's (CUDA); `launch_ms` collects each
        `launch_forward`'s host time."""
        prev, hook = None, self.logits_hook
        self.logits_hook = None
        out: list[StepResult] = []
        it = iter(heads)
        try:
            for make in plans:
                plan = make()
                if lead and self.cuda:
                    torch.cuda._sleep(lead_cycles)
                t = time.perf_counter()
                h = self.launch_forward(plan, _internal=True)
                if launch_ms is not None:
                    launch_ms.append((time.perf_counter() - t) * 1e3)
                if prev is not None:
                    out.append(self.wait(prev))
                n = h.split[3].n_masks if h.split is not None else 0
                if n:
                    self.gs.mask_np[h.parity][:n] = -1
                self.launch_sample(h, n, _heads=next(it, NO_HEADS) if n else None)
                prev = h
            if prev is not None:
                out.append(self.wait(prev))
        finally:
            self.logits_hook = hook
        return out

    def reset(self) -> None:
        """Public `_reset_tables` (tests)."""
        self._reset_tables()

    def _capture_one(self, key: tuple, make: Callable[[], StepPlan]) -> None:
        self._reset_tables()
        h = self.launch_forward(make(), _internal=True, _capture=key)
        self.wait(h)

    def mask_buffer(self, h: _Handle) -> np.ndarray:
        check_grammar(self.grammar)
        return self.gs.mask_buffer(h.parity)

    def override_buffer(self, h: _Handle) -> Any:
        if self.ov is None:
            return super().override_buffer(h)
        return self.ov.buffer(h.parity)

    def launch_forward(self, plan: StepPlan, _internal: bool = False, _capture: tuple | None = None) -> _Handle:
        """The step's forward (`Runner.launch_forward`), under the sync check unless internal (warm-up, capture)."""
        if self._sync is None or _internal:
            return self._launch_forward(plan, _internal, _capture)
        with self._sync.launch():
            return self._launch_forward(plan, _internal, _capture)

    @torch.inference_mode()
    def _launch_forward(self, plan: StepPlan, _internal: bool = False, _capture: tuple | None = None) -> _Handle:
        if not (self._ready or _internal):
            raise RuntimeError("configure() first")
        check_drafts(plan, self.k)
        self._refuse(plan)
        st = self._staging[self._flip]
        h = _Handle()
        h.parity, h.step_id, h.stage, h.internal = self._flip, plan.step_id, st, _internal
        h.observe = self.draft_head is not None and self.draft_head.reduced and not _internal
        self._flip ^= 1
        if st.handle is not None and st.handle.result is None:
            # Only if the two-steps-in-flight call order was broken: the buffer's previous step must have run.
            log.warning("staging buffer reused before wait() of step %d", st.handle.step_id)
            sync_checks.blocked(f"launch_forward: the staging buffer of step {st.handle.step_id} reused before its "
                                "wait()")
            self.wait(st.handle)
        st.handle = h
        st.reset()
        h.events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if self.cuda else \
            [_CpuEvent() for _ in range(5)]
        h.prev_end = self._last_end
        h.result = None
        h.fwd_end = h.plan_events = None
        fx = self._stage_effects(plan, st, _internal)
        enc = self.img.stage(plan, st, _internal) if len(plan.enc_key) else None
        lay = self._layout(plan, st)
        self._after_layout(lay, fx, st)
        split = split_step(lay.n_masks, lay.n, self.grammar) and _capture is None
        if _capture is not None:
            kind, size = parse_graph_name(_capture[0])[0], _capture[1]
        else:
            kind, size = self._mode(lay, split)
        if lay.n:
            self._stage_static(lay, st, size, kind)
        # The step's device work starts at its upload, the host's layout and staging before it: when the device waits
        # for them, `wait` counts that time idle before the step, not busy
        h.events[0].record()
        st.upload(self.static if lay.n else None)
        self._apply_effects(fx, st)
        h.enc_events = None
        if enc is not None:  # ENCODE: after the copies, before the body (stream order)
            h.enc_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if self.cuda else \
                [_CpuEvent() for _ in range(2)]
            h.enc_events[0].record()
            self.img.encode(plan, st, enc, self.use_graphs)
            h.enc_events[1].record()
        if h.observe:  # a re-ranked draft head, gathered before this step's body (stream order)
            self.draft_head.apply()
        h.n_sched, h.n_sample, h.s_plan_rows = lay.n, lay.n_sample, lay.s_plan_rows
        h.lp = lay.lp
        h.checks = self._nan_rows(lay)
        h.split = None
        h.mtp_rows = None
        if lay.n_mtp:  # resolved at wait(): the device advance of each verify row
            sr = np.flatnonzero(lay.r_kind[lay.c_row] == _VERIFY)
            slots = lay.r_slot[lay.c_row[sr]]
            h.mtp_rows = (sr, slots, self.mirror.epoch[slots].copy())
        if lay.n:
            self._before_body(lay, st)
            with plan_bracket(h, self.cuda and _capture is None):
                meta = self._row_meta(lay, st, h.parity, kind, size)
            if _capture is not None:
                self._capture(_capture, meta, lay)
            elif split:  # the forward now, its sampling in launch_sample
                ctx = self._part(kind, size, meta, lay, plan.step_id, "fwd")
                h.split = (kind, size, meta, lay, ctx)
                h.events[1].record()  # the forward's end: until the sampling starts, the device idles
                h.fwd_end = h.events[1] if self.cuda else None  # `forward_pending`, `step_timing`
                return h
            elif kind == "eager":
                self._eager(meta, lay, plan.step_id)
            else:
                g = self._graphs[self._key(kind, size, lay)]
                if kind == "break":
                    self._break_ctx(meta)
                g.replay()
            self._logprobs(h, lay, NO_HEADS)
            self._after_body(lay, st)
        self._outputs(h, lay)
        return h

    def _outputs(self, h: _Handle, lay: Any, split: bool = False) -> None:
        """After the body: the step's outputs to its device buffer and on to the host (copy stream); the timing
        events (ev[1] and ev[2] bracket the gap between a split step's forward and its sampling, empty otherwise)."""
        ev, st = h.events, h.stage
        copy = lay.n_sample or h.checks is not None  # sampled tokens, or the NaN flags of rows that do not sample
        if copy:
            st.dout.copy_(self.static.out)  # the next step's body rewrites the static outputs
        if not split:
            ev[1].record()
            ev[2].record()
        ev[3].record()
        if copy:
            if self.cuda:
                self.copy_stream.wait_event(ev[3])
                with torch.cuda.stream(self.copy_stream):
                    st.tok.copy_(st.dout, non_blocking=True)
                    if h.lp is not None:
                        self.lp.copy_out(h.parity, h.lp[2])
                    if self.ov is not None:
                        self.ov.copy_counts(h.parity)
                ev[4].record(self.copy_stream)
            else:
                st.tok.copy_(st.dout)
                if h.lp is not None:
                    self.lp.copy_out(h.parity, h.lp[2])
                if self.ov is not None:
                    self.ov.copy_counts(h.parity)
        self._last_end = ev[3]

    def _part(self, kind: str, size: int, meta: Any, lay: Any, step_id: int, part: str, ctx: Any = None,
              heads: Heads = NO_HEADS) -> Any:
        """One part of a split step (`_body`): its graph, or eagerly (returns the eager context the parts share); the
        sampling on the heads `heads` names (`runner.cuda.heads`)."""
        if kind == "eager":
            if part == "fwd":
                return self._eager(meta, lay, step_id, part="fwd")
            self._eager_sample(ctx, meta, lay, heads)
            return ctx
        if kind == "break":
            self._break_ctx(meta)
        self._graphs[self._key(graph_name(kind, part, heads), size, lay, part)].replay()
        return None

    def launch_sample(self, h: _Handle, n_masks: int = 0, _heads: Heads | None = None) -> None:
        """The step's sampling (`Runner.launch_sample`), under the sync check unless internal."""
        if self._sync is None or h.internal:
            return self._launch_sample(h, n_masks, _heads)
        with self._sync.launch():
            return self._launch_sample(h, n_masks, _heads)

    @torch.inference_mode()
    def _launch_sample(self, h: _Handle, n_masks: int = 0, _heads: Heads | None = None) -> None:
        """A fused step sampled inside its body (`launch_forward`). A split one samples now: its heads chosen from its
        masks on the host (`runner.cuda.heads`; internal steps take `_heads`), its masks and the sparse head's ids
        copied to the device on the copy stream (while the forward may still run; a step without masks copies none and
        samples every row unmasked on the dense head), then its sampling part (graph or eager), `_after_body` and the
        outputs' copy."""
        sp = h.split
        if sp is None:
            check_no_masks(h.step_id, n_masks)
            if self.check:
                check_mirror(self.tables, self.mirror, self.cuda)
            return
        kind, size, meta, lay, ctx = sp
        h.split = None
        check_mask_count(h.step_id, n_masks, lay.n_masks)
        heads = self.gs.choose(h.parity, n_masks, lay.constrained, internal=h.internal, internal_heads=_heads)
        ov = self.ov if n_masks else None  # the draft overrides' input rides with the masks
        if ov is not None:
            if h.internal:
                ov.clear(h.parity)
            else:
                check_overrides(h.step_id, ov.buffer(h.parity), self.cfg.vocab_size, ov.capacity, ov.max_deltas)
        h.events[2].record()  # the sampling's device work starts here: the host's choice above is not device time
        self.gs.upload(h.parity, n_masks, heads, self.copy_stream, late=ov.copies(h.parity) if ov is not None else ())
        if ov is not None:
            ov.install(h.parity)
        self.gs.install_universe(heads, h.internal)
        self._part(kind, size, meta, lay, h.step_id, "smp", ctx, heads=heads)
        self._logprobs(h, lay, heads)
        self._after_body(lay, h.stage)
        self._outputs(h, lay, split=True)
        if self.check:
            check_mirror(self.tables, self.mirror, self.cuda)

    def wait(self, h: _Handle) -> StepResult:
        if h.result is not None:
            return h.result
        if h.split is not None:
            raise RuntimeError(f"wait() of step {h.step_id} before its launch_sample()")
        ev = h.events
        if self.cuda:
            (ev[4] if h.n_sample or h.checks is not None else ev[3]).synchronize()
        L, k = self.L, self.k
        tokens = np.full((h.n_sched, L), -1, np.int32)
        n_out = np.zeros(h.n_sched, np.int32)
        drafts = np.full((h.n_sched, k), -1, np.int32) if k else None
        status = None
        if h.n_sample:
            n, s = h.n_sample, self.static.s
            out = h.stage.ntok
            if self.ov is not None:
                self.ov.counts(h.parity)
            nn = out[s * L:s * (L + 1)][:n] if k else np.ones(n, np.int64)
            toks = np.where(np.arange(L)[None, :] < nn[:, None], out[:s * L].reshape(s, L)[:n], -1)  # −1 padding
            st = out[s * (L + 1):s * (L + 2)][:n]
            tokens[h.s_plan_rows] = toks
            n_out[h.s_plan_rows] = nn
            if k:
                drafts[h.s_plan_rows] = out[s * (L + 2):s * (L + 2 + k)].reshape(s, k)[:n]
            if st.any():
                status = np.zeros(h.n_sched, np.uint32)
                status[h.s_plan_rows] = st.astype(np.uint32)
            if h.observe:  # the draft head's ranking counts the emitted tokens
                self.draft_head.observe(toks[np.arange(L)[None, :] < nn[:, None]])
            if h.mtp_rows is not None:  # the mirror's range closes: the device advanced each verify row by n_out
                sr, slots, epochs = h.mtp_rows
                m = self.mirror
                live = m.admitted[slots] & (m.epoch[slots] == epochs)
                sl = slots[live]
                m.seq_len[sl] += nn[sr[live]] - 1
                m.slack[sl] -= k
        if h.checks is not None:  # the explicit rows that do not sample: their last token's final hidden state
            rows, plan_rows = h.checks
            o = self.static.s * (L + 2 + k)  # `_Static.out_nf`
            bad = h.stage.ntok[o:o + self.static.s][rows] != 0
            if bad.any():
                if status is None:
                    status = np.zeros(h.n_sched, np.uint32)
                status[plan_rows[bad]] |= NONFINITE
        lp = self.lp.result(h.parity, h.lp[0], L) if h.lp is not None else None
        h.result = StepResult(tokens=tokens, n_out=n_out, status=status, drafts=drafts, logprobs=lp,
                              **step_timing(h, self.cuda))
        return h.result

    def _ids(self, t: int) -> torch.Tensor:
        """The tokens' input ids: explicit tokens, or the slot's pending token and (MTP) drafts on device rows."""
        s, tb = self.static, self.tables
        slot, tok = s.slot[:t], s.tok[:t]
        if self.k:
            w = (-1 - tok).clamp(min=0)  # device tokens: −1 − (window index)
            dev = torch.where(w == 0, tb.pending.index_select(0, slot), tb.drafts[slot, (w - 1).clamp(min=0)])
            return torch.where(tok >= 0, tok, dev)
        return torch.where(tok >= 0, tok, tb.pending.index_select(0, slot))

    def _logprobs(self, h: _Handle, lay: Any, heads: Heads) -> None:
        """The step's LOGPROBS samples' values, after its sampling on `heads`, from the logits it read
        (`runner.cuda.logprobs`)."""
        if h.lp is not None:
            s = self.static
            self.lp.step(h.lp, h.parity, h.stage, s.y if self.k else s.out_tok[:, 0],
                         self.gs.sp_src if heads[0] else None, (self.gs.mask_src, s.s_mask) if lay.n_masks else None)

    def head_counters(self) -> HeadCounters:
        c = self.gs.counters()
        if self.ov is not None:
            o = self.ov.totals
            c = msgspec.structs.replace(c, overrides=int(o[0]), overrides_changed=int(o[1]))
        return c

    def shutdown(self) -> None:
        if self._allocated:
            self._release()
        self._ready = False

    # -- the families' hooks ------------------------------------------------------------------------------------

    def _key(self, name: str, size: int, lay: Any, part: str = "all") -> tuple:
        """A step's graph (`_graphs`): by name and bucket (Gemma 4's also by its draft counts)."""
        return name, size

    def _after_body(self, lay: Any, st: _Staging) -> None:
        """After the body's sampling, before the outputs' copy: Qwen's checkpoints of live states (none on Gemma 4)."""

    def _after_layout(self, lay: Any, fx: Any, st: _Staging) -> None:
        """Staging that needs the step's layout and its effects, before the upload: Qwen's zeroed state slots (none on
        Gemma 4)."""

    def _nan_rows(self, lay: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """The rows whose NaN flags `wait` reads, in the layout and in the plan: Gemma 4's (None on Qwen)."""
        return None

    def _before_body(self, lay: Any, st: _Staging) -> None:
        """After the effects, before the body: Qwen's drafter KV of resumed admissions (none on Gemma 4)."""
