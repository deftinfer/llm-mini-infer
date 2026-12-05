"""The plan checks both CUDA runners make (`runner.CudaRunner`, `gemma.GemmaRunner`; the contract is `sched.plan`'s):
each is one condition and one `PlanError` message, whichever runner raises it. A runner calls each where it checks
(`_stage_effects`, `_layout`, the launches), in its order among the checks only that runner makes, so a plan that
breaks two rules reports the rule that comes first there; every check is vectorised over the plan's arrays, once a
step, and builds its message only when it raises. The fake runner keeps its own (`runner.fake_checks`), but for the
draft overrides' input, Gemma 4's runner's alone, which it checks here too (`check_overrides`)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ...sched.plan import LOGPROBS, SAMPLE, STATE_ZERO, StepPlan
from ..base import PlanError, PoolConfig

# -- the launches ------------------------------------------------------------------------------------------------


def check_drafts(plan: StepPlan, k: int) -> None:
    """Drafts to verify need MTP (k > 0)."""
    if not k and plan.sched_n_draft.any():
        raise PlanError(f"step {plan.step_id}: drafts to verify, but MTP is off")


def check_grammar(grammar: bool) -> None:
    """A step's grammar masks need a runner built with them (structured output)."""
    if not grammar:
        raise PlanError("this runner was built without grammar masks")


def check_no_masks(step: int, n_masks: int) -> None:
    """A step without MASKED rows, sampled with its forward, takes no masks."""
    if n_masks:
        raise PlanError(f"step {step}: {n_masks} masks for a step without MASKED rows")


def check_overrides(step: int, buf: Any, vocab: int, capacity: int, max_deltas: int) -> None:
    """A step's draft-override input (`runner.base.OverrideBuffer`): context tokens in the vocabulary or −1 (before a
    reply's start); at most `max_deltas` table changes, each to its own slot of 1 .. capacity − 1, a key's token in the
    vocabulary (it reaches the embedding) and a cleared slot's (key 0) −1."""
    ctx = buf.ctx[:, :-1]
    if int(ctx.min()) < -1 or int(ctx.max()) >= vocab:
        raise PlanError(f"step {step}: a draft-override context token out of vocabulary")
    m = int(buf.n_deltas[0])
    if not 0 <= m <= max_deltas:
        raise PlanError(f"step {step}: {m} draft-override table changes (at most {max_deltas})")
    if m:
        s, key, tok = buf.deltas[:m].T
        if int(s.min()) < 1 or int(s.max()) >= capacity or len(np.unique(s)) != m:
            raise PlanError(f"step {step}: draft-override table changes to slots out of range or repeated")
        live = key != 0
        if (live & ((tok < 0) | (tok >= vocab))).any() or (~live & (tok != -1)).any():
            raise PlanError(f"step {step}: a draft-override table token out of vocabulary")


def check_mask_count(step: int, n_masks: int, drawn: int) -> None:
    """A split step takes a mask for each sample token of its MASKED rows (`drawn`)."""
    if n_masks != drawn:
        raise PlanError(f"step {step}: {n_masks} masks for MASKED rows that draw {drawn}")


# -- the effects: FREE, ADMIT and KV_COPY, before the mirror takes them -----------------------------------------


def check_once(step: int, what: str, slots: np.ndarray) -> None:
    """A slot at most once in the FREE or the ADMIT list (`what`; a FREE and an ADMIT of one slot is its reuse): the
    mirror's `epoch[adm] += 1` counts a repeated index once, and `index_copy_` keeps one of its entries, in no set
    order."""
    if len(slots) > 1 and len(set(slots.tolist())) != len(slots):
        raise PlanError(f"step {step}: a slot appears twice in {what}: {slots.tolist()}")


def check_free(step: int, free: np.ndarray, admitted: np.ndarray, max_num_seqs: int) -> None:
    """FREE of admitted slots in 1..max_num_seqs."""
    if (free < 1).any() or (free > max_num_seqs).any() or not admitted[free].all():
        raise PlanError(f"step {step}: FREE of a slot that is not admitted: {free.tolist()}")


def check_admit(step: int, adm: np.ndarray, admitted: np.ndarray, max_num_seqs: int) -> None:
    """ADMIT into free slots in 1..max_num_seqs."""
    if (adm < 1).any() or (adm > max_num_seqs).any() or admitted[adm].any():
        raise PlanError(f"step {step}: ADMIT into a slot in use: {adm.tolist()}")


def check_admit_seq_len(step: int, seq: np.ndarray, max_model_len: int) -> None:
    """ADMIT at a seq_len in [0, max_model_len)."""
    if (seq < 0).any() or (seq >= max_model_len).any():
        raise PlanError(f"step {step}: ADMIT with seq_len {seq.tolist()}")


def check_admit_logprobs(step: int, logprobs: bool, lp: np.ndarray, adm: np.ndarray) -> None:
    """ADMIT_LOGPROBS (`lp`: the mirror's flags, set for the admitted slots `adm`) needs a runner built with
    `logprobs`."""
    if not logprobs and lp[adm].any():
        raise PlanError(f"step {step}: ADMIT_LOGPROBS, but this runner was built without logprobs")


def check_pages_once(step: int, slots: np.ndarray, indices: np.ndarray, pool: str | None = None) -> None:
    """One PAGES entry for each (slot, page index) pair in the pool (`pool`, or the runner's only pool)."""
    pairs = np.column_stack((slots, indices))
    if len(pairs) > 1 and len(np.unique(pairs, axis=0)) != len(pairs):
        what = f"{pool} PAGES" if pool else "PAGES"
        raise PlanError(f"step {step}: a (slot, page index) pair appears twice in {what}: {pairs.tolist()}")


def check_kv_copy(step: int, pages: np.ndarray, num_pages: int) -> None:
    """KV_COPY between pages of the pool (`pages`: the sources and destinations), never the null page 0."""
    if (pages < 1).any() or (pages >= num_pages).any():
        raise PlanError(f"step {step}: KV_COPY page out of range")


# -- the layout: SCHED rows ----------------------------------------------------------------------------------------


class SchedRows(NamedTuple):
    """A plan's SCHED rows as both runners' `_layout` reads them, in plan order (`sched_rows`)."""

    nq: np.ndarray  # query tokens (int64)
    tok_off: np.ndarray  # each explicit row's first token in `plan.tokens`; −1: device input (int64)
    dev: np.ndarray  # device-input rows
    flags: np.ndarray
    sample: np.ndarray  # SAMPLE rows
    zero: np.ndarray  # STATE_ZERO rows
    t_total: int  # the step's query tokens
    seq: np.ndarray  # the mirror's seq_len of each row's slot
    slack: np.ndarray  # and its slack (MTP: decode steps of the slot in flight)


def sched_rows(plan: StepPlan, slots: np.ndarray, mirror: Any, pc: PoolConfig) -> SchedRows:
    """The SCHED rows (`slots`: theirs, int64; `mirror`: the runner's host mirror), after the checks every row takes:
    at most max_num_seqs rows, of admitted slots in 1..max_num_seqs, each slot once; a query token or more a row and
    the token budget in all."""
    nq = plan.sched_n_query.astype(np.int64)
    tok_off = plan.sched_tok_off.astype(np.int64)
    dev = tok_off < 0
    flags = plan.sched_flags
    sample = (flags & SAMPLE) != 0
    zero = (flags & STATE_ZERO) != 0
    n, step = len(slots), plan.step_id
    if n > pc.max_num_seqs or (slots < 1).any() or (slots > pc.max_num_seqs).any() or \
            not mirror.admitted[slots].all():
        raise PlanError(f"step {step}: SCHED rows for slots that are not admitted: {slots.tolist()}")
    if n > 1 and len(set(slots.tolist())) != n:
        raise PlanError(f"step {step}: a slot appears twice in SCHED")
    t_total = int(nq.sum())
    if (nq < 1).any() or t_total > pc.max_num_batched_tokens:
        raise PlanError(f"step {step}: {t_total} query tokens (budget {pc.max_num_batched_tokens})")
    return SchedRows(nq, tok_off, dev, flags, sample, zero, t_total, mirror.seq_len[slots], mirror.slack[slots])


def check_device_input(step: int, slots: np.ndarray, dev: np.ndarray, sampled: np.ndarray) -> None:
    """Device-input rows (`dev`) only after a SAMPLE step of their admission (`sampled`: the mirror's flags), which
    left the pending token they read."""
    if not sampled[slots[dev]].all():
        raise PlanError(f"step {step}: device input before a SAMPLE step of the admission")


def check_explicit_rows(plan: StepPlan, rows: SchedRows) -> None:
    """Explicit rows: pos0 at their slot's seq_len with no decode step of the slot in flight, STATE_ZERO exactly on a
    chunk at position 0, their tokens within the plan's, and no drafts."""
    ex = ~rows.dev
    if not ex.any():
        return
    step, seq = plan.step_id, rows.seq
    if (plan.sched_pos0[ex] != seq[ex]).any() or (rows.slack[ex] != 0).any():
        raise PlanError(f"step {step}: pos0 {plan.sched_pos0[ex].tolist()} != seq_len {seq[ex].tolist()} "
                        "(or explicit tokens while a decode step of the slot is in flight)")
    if (rows.zero[ex] != (seq[ex] == 0)).any():
        raise PlanError(f"step {step}: STATE_ZERO must be set exactly on the chunk at position 0")
    if (rows.tok_off[ex] + rows.nq[ex] > len(plan.tokens)).any():
        raise PlanError(f"step {step}: explicit tokens out of range")
    if (plan.sched_n_draft[ex] != 0).any():
        raise PlanError(f"step {step}: drafts on an explicit row")


def check_positions(step: int, rows: SchedRows, max_model_len: int) -> None:
    """No position past max_model_len: an explicit row's last, a device row's first (its seq_len + 1)."""
    if int(np.where(rows.dev, rows.seq + 1, rows.seq + rows.nq).max()) > max_model_len:
        raise PlanError(f"step {step}: positions beyond max_model_len {max_model_len}")


def check_precise(step: int, precise: np.ndarray, dev: np.ndarray, computes: bool) -> None:
    """PRECISE rows (`precise`, one or more) need a runner that `computes` them, and are explicit."""
    if not computes:
        raise PlanError(f"step {step}: PRECISE rows, but this runner computes none (no block-FP8 "
                        "projections, or runner.cuda.fp8_cold_prefill fp8)")
    if (precise & dev).any():
        raise PlanError(f"step {step}: PRECISE on a device-input row")


def check_vocab(step: int, tokens: np.ndarray, vocab: int) -> None:
    """The explicit tokens (one or more) are in the vocabulary."""
    if int(tokens.min()) < 0 or int(tokens.max()) >= vocab:
        raise PlanError(f"step {step}: token out of vocabulary")


def check_masked(step: int, masked: np.ndarray, sample: np.ndarray, grammar: bool) -> None:
    """MASKED rows (`masked`, one or more) need a runner built with grammar masks, and SAMPLE."""
    if not grammar:
        raise PlanError(f"step {step}: MASKED rows, but this runner was built without grammar masks")
    if (masked & ~sample).any():
        raise PlanError(f"step {step}: MASKED on a row without SAMPLE")


def check_no_logprobs(step: int, flags: np.ndarray) -> None:
    """A runner built without logprobs takes no LOGPROBS rows."""
    if (flags & LOGPROBS).any():
        raise PlanError(f"step {step}: LOGPROBS rows, but this runner was built without logprobs")
