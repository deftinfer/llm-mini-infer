"""Draft overrides at the grammar's forced positions (`dev.speculative.draft_overrides`; architecture.md, "Speculative
decoding"): the device side. The host learns the table (`sched.forced_table`, which defines the keys and the hash);
this module holds it on the device and writes its tokens over the assistant's drafts, inside the draft chain.

- **The context reaches the device as a late input beside the masks.** Per slot, the engine stages (`OverrideBuffer`,
  between `launch_forward` and `launch_sample`, in `Scheduler.fill_masks`) its last `CONTEXT` committed reply tokens
  through the pending token, START before the reply's start, and its grammar id (0: no override); and the table's
  changes. `upload` copies them in the copy stream's section of the masks (one wait covers both), `install` writes the
  changes into the table (eager, on the compute stream, before the sampling part). The pinned buffers are one per
  staging parity: a parity's step has completed (its `wait`) before the engine fills that parity again.
- **The override.** After draft j is sampled, a sample row's key is the last `CONTEXT` tokens of [its staged context,
  the step's accepted samples and new pending token (`a` of them past the first: the target's samples `s.y` from
  `r_s0`), drafts 0 .. j − 1], hashed as the host does. `PROBES` slots from its base slot are read (no early exit: the
  cost does not depend on the table's contents), and where one holds the key its token replaces draft j, which the
  next draft step embeds, verification compares and the host's masks follow. A row is gated, its probes sent to slot 0
  (never used; an empty slot is (0, −1)), when its first sample token has no mask this step or its grammar id is 0.
  The last draft of the chain is overridden too.
- **Two forms, one result:** `apply_ref`, torch ops at fixed addresses (graph-safe; the CPU path and the reference),
  and `kernels.ops.draft_override`, one kernel a draft. Both count the drafts they overrode and those whose token
  changed (`count`, cumulative; read with the step's outputs: `counts`).
- **Only steps on grammar heads run it**: the sampling graphs of the sparse or universe heads (q, p, u), never the
  plain one (s): a step without masks, with an unconstrained mask or past the sparse head's rows drafts as without
  the setting. With the setting off nothing here exists."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ...sched import forced_table as ft
from ..base import OverrideBuffer

# The override's form on CUDA: "kernel" (one launch a draft) or "torch" (`apply_ref`'s ops; a measurement's switch,
# set before the runner captures its graphs). On CPU the torch form runs.
FORM = "kernel"


class DraftOverrides:
    """A runner's override state (module docstring): the table, the staged context, the pinned buffers and the
    counters, allocated once per pool (`allocate`) before the warm-up and graph capture, at fixed addresses."""

    def __init__(self, device: torch.device, k: int):
        self.device, self.k = device, k
        self.cuda = device.type == "cuda"
        self.n = ft.CONTEXT
        pw, gm = ft.powers(self.n)
        self.gmul = gm
        self.g_const = int(ft._i64(int(pw.astype(object).sum()) * ft.TOK_OFF))  # Σ TOK_OFF · MUL^(n−i), wrapped
        self.kernel = False
        self.capacity, self.max_deltas = ft.CAPACITY, ft.MAX_DELTAS
        self.totals = np.zeros(2, np.int64)
        self.release()
        self._pw = torch.as_tensor(pw, device=device)

    def release(self) -> None:
        self.table = self.ctx = self.host = self.views = self.delta_dev = self.count = None
        self.count_host = self.win = self.flags = self.poff = self.gterm = self.gmask = self.acc = None

    def allocate(self, slots: int) -> None:
        dev, n, k, pin = self.device, self.n, self.k, self.cuda
        cap = ft.CAPACITY
        self.slots = slots
        self.table = torch.zeros((cap, 2), dtype=torch.int64, device=dev)  # (key, token) per slot
        self.table[:, 1] = ft.EMPTY
        self.ctx = torch.zeros((slots, n + 1), dtype=torch.int64, device=dev)  # per slot: context, grammar id
        size = slots * (n + 1) + 1 + 3 * ft.MAX_DELTAS
        self.host = [torch.zeros(size, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        self.views = []
        for t in self.host:
            a = t.numpy()
            o = slots * (n + 1)
            self.views.append(OverrideBuffer(ctx=a[:o].reshape(slots, n + 1), n_deltas=a[o:o + 1],
                                             deltas=a[o + 1:].reshape(ft.MAX_DELTAS, 3)))
        self.delta_dev = torch.zeros((ft.MAX_DELTAS, 3), dtype=torch.int64, device=dev)
        self.count = torch.zeros(2, dtype=torch.int64, device=dev)  # drafts overridden, of them changed
        self.count_host = [torch.zeros(2, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        self.totals = np.zeros(2, np.int64)
        self.poff = torch.arange(ft.PROBES, dtype=torch.int64, device=dev)
        # What every draft reads of the step lives in buffers allocated before capture, never in a tensor one draft
        # makes for the next: a breakable graph records the drafts as separate graphs around the drafter's eager
        # attention, and a tensor made at draft 0 and read by later drafts was not safe there
        self.acc = torch.zeros(slots, dtype=torch.int64, device=dev)  # the step's accepted drafts per row (`a`)
        if not self.kernel:  # the torch form's window ([n + k, rows]: the context, then the drafts), flags, and each
            # row's grammar term and gate
            self.win = torch.zeros((n + k, slots), dtype=torch.int64, device=dev)
            self.flags = torch.zeros((2, k, slots), dtype=torch.int64, device=dev)
            self.gterm = torch.zeros(slots, dtype=torch.int64, device=dev)
            self.gmask = torch.zeros(slots, dtype=torch.int64, device=dev)

    def buffer(self, parity: int) -> OverrideBuffer:
        """The engine's late input of a staging parity (`Runner.override_buffer`)."""
        return self.views[parity]

    def clear(self, parity: int) -> None:
        """An internal step's late input: no grammar id, no change."""
        v = self.views[parity]
        v.ctx[:, self.n] = 0
        v.n_deltas[0] = 0

    def copies(self, parity: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(device, pinned host) pairs to copy in the masks' copy-stream section: the context, and the changes."""
        v, h = self.views[parity], self.host[parity]
        o = self.slots * (self.n + 1)
        out = [(self.ctx.view(-1), h[:o])]
        m = int(v.n_deltas[0])
        if m:
            out.append((self.delta_dev[:m].view(-1), h[o + 1:o + 1 + 3 * m]))
        return out

    def install(self, parity: int) -> None:
        """The staged changes into the table (compute stream, after the copy's wait): one row per slot, so no index
        repeats (`index_copy_` with repeated indices would be nondeterministic)."""
        m = int(self.views[parity].n_deltas[0])
        if m:
            d = self.delta_dev[:m]
            self.table.index_copy_(0, d[:, 0], d[:, 1:])

    def counts(self, parity: int) -> None:
        """After the step's outputs reached the host (`wait`): the cumulative counters copied with them."""
        self.totals = self.count_host[parity].numpy().copy()

    def copy_counts(self, parity: int) -> None:
        """With the step's outputs, on the copy stream (or at once on CPU)."""
        self.count_host[parity].copy_(self.count, non_blocking=self.cuda)

    # -- the override -----------------------------------------------------------------------------------------

    def apply(self, s: Any, a: torch.Tensor, st: int, cr: int, j: int, d: int) -> None:
        """Draft j's override for the `cr` sample rows (graph-safe), after it was sampled into `s.drafts[j, :cr]`; `a`:
        each row's accepted drafts (`mtp_verify`), `st` the step's sample tokens, `d` the drafts the chain makes."""
        if self.kernel:
            from ...kernels.ops import draft_override

            if j == 0:
                self.acc[:a.shape[0]].copy_(a)
            draft_override(s.drafts, j, self.ctx, s.c_row[:cr], s.c_slot[:cr], s.r_s0, s.s_mask, self.acc, s.y, st,
                           self.table, self._pw, self.gmul, self.g_const, self.count, cr)
            return
        self.apply_ref(s, a, st, cr, j, d)

    def apply_ref(self, s: Any, a: torch.Tensor, st: int, cr: int, j: int, d: int) -> None:
        """The torch form: at j = 0 the rows' windows (`win`'s first n rows), their grammar terms and gates (`gterm`,
        `gmask`); per draft the hash, the probes and the write; after the last draft the counters. What one draft
        leaves for the next lives in the fixed buffers (`allocate`)."""
        n, k = self.n, self.k
        win = self.win
        if j == 0:
            c_row, c_slot = s.c_row[:cr], s.c_slot[:cr]
            r0 = s.r_s0.index_select(0, c_row)
            ctx = self.ctx.index_select(0, c_slot)
            gid = ctx[:, n]
            open_ = (s.s_mask.index_select(0, r0.clamp(max=max(st - 1, 0))) >= 0) & (gid != 0)  # not gated
            y = s.y[(r0[:, None] + s.arange64[None, :k + 1]).clamp(max=max(st - 1, 0))]
            seq = torch.cat([ctx[:, :n], y], 1)
            w0 = seq.gather(1, a.index_select(0, c_row)[:, None] + 1 + s.arange64[None, :n])
            win[:n, :cr] = w0.t()
            torch.add(gid * self.gmul, self.g_const, out=self.gterm[:cr])  # the grammar's term, the tokens' offsets
            torch.mul(open_, ft.CAPACITY - 1, out=self.gmask[:cr])  # a gated row probes slot 0 only
        dj = s.drafts[j, :cr]
        h = (win[j:j + n, :cr] * self._pw[:, None]).sum(0) + self.gterm[:cr]
        idx = ((h >> ft.SHIFT)[None, :] + self.poff[:, None]) & self.gmask[:cr][None, :]
        kv = self.table[idx]  # [P, cr, 2]
        best = torch.where(kv[..., 0] == h[None, :], kv[..., 1], ft.EMPTY).amax(0)
        hit = best >= 0
        torch.logical_and(hit, best != dj, out=self.flags[1, j, :cr])
        self.flags[0, j, :cr] = hit
        torch.where(hit, best, dj, out=dj)
        if j + 1 < d:
            win[n + j, :cr] = dj
        else:
            self.count.add_(self.flags[:, :d, :cr].sum((1, 2)))

    def describe(self) -> str:
        return (f"draft overrides: on, keys of {self.n} tokens, a table of {ft.CAPACITY} slots, {ft.PROBES} probes, "
                f"{'one kernel' if self.kernel else 'torch ops'} a draft")
