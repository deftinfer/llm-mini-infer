"""The engine core from the derived configuration and the runner's capabilities: the pools (`size`), the scheduler's
settings (`scheduler_args`) and the core itself (`build_core`). `engine_main` builds the server's this way, and the
measurement scripts build theirs with it (tests/scripts/multi_turn.py, numerics_forced.py, profile_verify.py), so a
script measures the engine the server runs. The log lines are engine_main's start-up log, in its order."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import msgspec

from ..cache.pools import size_arena, size_pools
from ..config import Config, capped_invariance_note
from ..runner.base import PoolConfig, Runner
from ..sched.plan import reserve_positions
from ..sched.scheduler import (
    Scheduler,
    derive_mixed_step_row_tokens,
    derive_precise_cost,
    derive_refine_chunk_tokens,
)
from .core import EngineCore, derive_plan_at_boundary

log = logging.getLogger("llm_mini_infer.engine")


class Sizing(msgspec.Struct, frozen=True, kw_only=True):
    """The pools `size` derives: what the runner is configured with, and what the scheduler and the settings take."""

    pool: PoolConfig
    grid: int  # the checkpoint grid (a sliding-window model's: its window page)
    window_page_size: int  # 0 without sliding-window layers
    num_live: int  # live state slots: one per running request
    checkpoint_slots: int
    prefix_caching: bool  # off for a recurrent model whose runner takes no checkpoints
    reasons: dict[str, str]  # the settings' reasons (`Config.reasons` keys), in the order they are found


def size(caps: Any, *, page_size: int, max_num_seqs: int, max_model_len: int, max_num_batched_tokens: int,
         num_pages: int | None, num_state_slots: int | None, checkpoint_slots: int | None, prefix_caching: bool,
         cap_max_model_len: bool, eos_token_ids: Sequence[int]) -> Sizing:
    """The pools from the runner's capabilities and the settings (architecture.md, "Pools"; `size_arena` for a
    sliding-window model's one KV arena, else `size_pools`): max_model_len capped by the runner's positions and by
    what the KV pool holds when `cap_max_model_len` (it was derived), prefix caching off for a recurrent model whose
    runner takes no checkpoints. Reads and writes no configuration; logs as the pool rules do."""
    reasons: dict[str, str] = {}
    n = min(max_model_len, caps.max_positions or max_model_len)
    if n < max_model_len:
        reasons["model.max_model_len"] = f"capped by the runner's max_positions {caps.max_positions}"
    max_model_len = n
    if page_size % caps.page_size_multiple:
        raise ValueError(f"page_size {page_size} must be a multiple of {caps.page_size_multiple}")
    if prefix_caching and caps.state_slot_bytes and caps.checkpoints == "none":
        log.warning("the %s runner takes no checkpoints: prefix caching is off", caps.backend)
        prefix_caching = False
        reasons["cache.enable_prefix_caching"] = f"the {caps.backend} runner takes no checkpoints"
    reserve = reserve_positions(caps.max_steps_in_flight, caps.mtp_depth)
    sizes: Any
    if caps.window:  # one arena for full and window pages; window checkpoints sit on any window page
        grid = window_page_size = page_size
        sizes = size_arena(memory_bytes=caps.memory_free_bytes, kv_bytes_per_token=caps.kv_bytes_per_token,
                           window_kv_bytes_per_token=caps.window_kv_bytes_per_token, window=caps.window,
                           window_page_size=window_page_size, max_num_seqs=max_num_seqs, max_model_len=max_model_len,
                           max_num_batched_tokens=max_num_batched_tokens, reserve_tokens=reserve, num_pages=num_pages,
                           prefix_caching=prefix_caching, cap_max_model_len=cap_max_model_len)
        page_size, num_state_slots, checkpoint_slots, num_live = sizes.page_size, max_num_seqs + 1, 0, max_num_seqs
        found = dict(sizes.reasons)
        log.info("KV arena: dev.cache.page_size %d is the window page; full pages hold %d positions (%s)",
                 window_page_size, page_size, found.pop("page_size"))
        reasons["dev.cache.page_size"] = (f"the window page; full pages of {page_size} positions fill as many bytes "
                                          "(one KV arena)")
        reasons["dev.cache.checkpoint_slots"] = "0: a sliding-window model's checkpoints are windows (KV arena)"
    else:
        grid, window_page_size = caps.checkpoint_grid, 0
        if prefix_caching and grid % page_size:
            raise ValueError(f"page_size {page_size} must divide the checkpoint grid {grid}")
        sizes = size_pools(memory_bytes=caps.memory_free_bytes, kv_bytes_per_token=caps.kv_bytes_per_token,
                           state_slot_bytes=caps.state_slot_bytes, page_size=page_size, max_num_seqs=max_num_seqs,
                           max_model_len=max_model_len, num_pages=num_pages, num_state_slots=num_state_slots,
                           checkpoint_slots=checkpoint_slots, prefix_caching=prefix_caching, reserve_tokens=reserve,
                           cap_max_model_len=cap_max_model_len)
        num_state_slots, checkpoint_slots, num_live = (sizes.num_state_slots, sizes.num_checkpoint_slots,
                                                       sizes.num_live_slots)
        found = dict(sizes.reasons)
    if "max_model_len" in found:
        reasons["model.max_model_len"] = found.pop("max_model_len")
        max_model_len = sizes.max_model_len
    reasons.update({f"dev.cache.{k}": v for k, v in found.items()})
    pool = PoolConfig(page_size=page_size, num_pages=sizes.num_pages, num_state_slots=num_state_slots,
                      max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
                      max_model_len=max_model_len, eos_token_ids=tuple(eos_token_ids), mtp_k=caps.mtp_depth,
                      window_page_size=window_page_size)
    return Sizing(pool=pool, grid=grid, window_page_size=window_page_size, num_live=num_live,
                  checkpoint_slots=checkpoint_slots, prefix_caching=prefix_caching, reasons=reasons)


def size_from(cfg: Config, caps: Any) -> Sizing:
    """`size` at the configuration's settings, which it then takes (max_model_len, the pools, prefix caching and their
    reasons); warns when batch invariance's default was decided on a max_model_len the pools then capped."""
    sc, cc = cfg.scheduler, cfg.dev.cache
    derived = "model.max_model_len" in cfg.reasons  # not set by the user: the pool check may cap it
    s = size(caps, page_size=cc.page_size, max_num_seqs=sc.max_num_seqs, max_model_len=cfg.model.max_model_len,
             max_num_batched_tokens=sc.max_num_batched_tokens, num_pages=cc.num_pages,
             num_state_slots=cc.num_state_slots, checkpoint_slots=cc.checkpoint_slots,
             prefix_caching=cfg.cache.enable_prefix_caching, cap_max_model_len=derived,
             eos_token_ids=cfg.eos_token_ids)
    cfg.model.max_model_len = s.pool.max_model_len
    cfg.cache.enable_prefix_caching = s.prefix_caching
    cc.num_pages, cc.num_state_slots, cc.checkpoint_slots = s.pool.num_pages, s.pool.num_state_slots, s.checkpoint_slots
    cfg.reasons.update(s.reasons)
    if note := capped_invariance_note(cfg, derived):
        log.warning(note)
    return s


def scheduler_args(cfg: Config, caps: Any, s: Sizing, *, grammars: Callable[[], Any],
                   images: Callable[[int], Any] | None = None) -> dict[str, Any]:
    """The scheduler's keywords over the configured pools (`s`), deriving what the settings leave to the runner's
    measured step costs: the mixed-step bound, the precise prefix's cost and a refine's piece; and
    `engine.plan_at_boundary`, which the engine loop takes, not the scheduler. `images(grid)`, called when images are
    on: the family's positions (`engine_main` loads the family there); `grammars()`: the engine's grammars or None.
    Refuses draft counts the runner did not capture."""
    sc, cc, dsc = cfg.scheduler, cfg.dev.cache, cfg.dev.scheduler
    if dsc.mixed_step_row_tokens is None:
        dsc.mixed_step_row_tokens, cfg.reasons["dev.scheduler.mixed_step_row_tokens"] = derive_mixed_step_row_tokens(
            decode_ms=caps.decode_step_ms, decode_rows=caps.decode_step_rows, prefill_ms=caps.prefill_step_ms,
            prefill_tokens=caps.prefill_step_tokens, max_num_batched_tokens=sc.max_num_batched_tokens,
            max_num_seqs=sc.max_num_seqs)
    log.info("dev.scheduler.mixed_step_row_tokens = %d (%s)", dsc.mixed_step_row_tokens,
             cfg.reasons.get("dev.scheduler.mixed_step_row_tokens", "set"))
    ec = cfg.engine
    if ec.plan_at_boundary is None:
        ec.plan_at_boundary = False
        cfg.reasons["engine.plan_at_boundary"] = (
            "off by default: it brings an arrival's first token a step earlier, but leaves the host only the step's "
            "sampling part to launch the next step instead of its forward, so a host stall idles the device; set it "
            "for streaming clients")
    elif ec.plan_at_boundary and not caps.forward_end:
        raise ValueError(f"engine.plan_at_boundary: the {caps.backend} runner reports no forward's end (Gemma 4 on "
                         "CUDA with structured output does, and the fake runner with dev.runner.fake.sample_ms)")
    elif ec.plan_at_boundary:  # set: warn when the runner's lone decode step leaves the next launch too little
        on, why = derive_plan_at_boundary(forward_end=True, sample_ms=caps.sample_step_ms,
                                          launch_ms=caps.launch_step_ms)
        if not on:
            log.warning("engine.plan_at_boundary is set, but %s", why.removeprefix("off: "))
    log.info("engine.plan_at_boundary = %s (%s)", ec.plan_at_boundary,
             cfg.reasons.get("engine.plan_at_boundary", "set"))
    positions = None
    if cfg.images.enabled:
        if images is None:
            raise ValueError("images.enabled: the image family's positions are not given (scheduler_args' images)")
        positions = images(s.grid)
    g = grammars()
    # The precise prefix (architecture.md, "The precise prefix"): the policy for a runner that computes PRECISE rows (a
    # block-FP8 model), and their cost in the mixed-step bound (the runner's measured ratio of a PRECISE prefill step to
    # an FP8 one)
    precise = cfg.runner.cuda.fp8_cold_prefill if caps.precise_rows else "fp8"
    precise_cost = derive_precise_cost(caps.precise_step_ms, caps.prefill_step_ms)
    # A refine's piece, derived unless set (`derive_refine_chunk_tokens`, at `config.mtp_k_max`)
    piece = cc.refine_chunk_tokens or 0
    k_max = max(cfg.mtp_k_max, caps.mtp_depth)
    if precise == "reuse" and not piece:
        piece, cfg.reasons["dev.cache.refine_chunk_tokens"] = derive_refine_chunk_tokens(
            max_num_batched_tokens=sc.max_num_batched_tokens, max_num_seqs=sc.max_num_seqs, mtp_k_max=k_max,
            grid=s.grid, drafter="the assistant" if cfg.speculative.model else None)
        cc.refine_chunk_tokens = piece
    if caps.precise_rows:
        log.info("the precise prefix: %s (a PRECISE token costs %.2f FP8 prefill tokens in the mixed-step bound)",
                 {"reuse": f"a cached prefix is recomputed with BF16 activations once {cc.refine_after + 1} requests "
                           f"reused it, if at least {cc.refine_min} tokens (dev.cache.refine_after, refine_min); its "
                           f"PRECISE rows cut every {piece} tokens from position 0, each piece whole in a step "
                           "(dev.cache.refine_chunk_tokens)",
                  "bf16": "every prefill row of a prompt without a cache hit has BF16 activations",
                  "fp8": "off"}[precise], precise_cost)
    missing = sorted(set(cfg.draft_counts) - set(caps.draft_counts))
    if missing:  # the runner captured fewer counts than the config asks for (`config._derive_draft_counts`)
        have = sorted({caps.mtp_depth, *caps.draft_counts})
        raise ValueError(f"draft counts {missing}: this runner verifies {have}")
    dsp, dso, pool = cfg.dev.speculative, cfg.dev.structured_output, s.pool
    return dict(max_num_seqs=sc.max_num_seqs, max_num_batched_tokens=sc.max_num_batched_tokens,
                max_model_len=pool.max_model_len, page_size=pool.page_size, num_pages=pool.num_pages,
                num_state_slots=pool.num_state_slots, eos_token_ids=cfg.eos_token_ids, policy=sc.policy,
                long_prefill_token_threshold=dsc.long_prefill_token_threshold,
                steps_in_flight=caps.max_steps_in_flight, mtp_k=caps.mtp_depth,
                seed=sc.seed, num_live_slots=s.num_live,
                hybrid=caps.state_slot_bytes > 0, prefix_caching=cfg.cache.enable_prefix_caching,
                checkpoint_grid=s.grid, decode_checkpoint_interval=cc.decode_checkpoint_interval,
                demote_superseded=cc.demote_superseded, mixed_step_row_tokens=dsc.mixed_step_row_tokens,
                encoder_rows=caps.encoder_rows if cfg.images.enabled else 0, encoder_budget=caps.encoder_budget,
                positions=positions, grammars=g, window=caps.window, window_page_size=s.window_page_size,
                bidirectional_images=bool(caps.bidirectional_images and cfg.images.enabled), draft_kv=caps.draft_kv,
                precise=precise, precise_cost=precise_cost, refine_after=cc.refine_after, refine_min=cc.refine_min,
                refine_chunk_tokens=piece, mtp_k_max=k_max, forced_prefix=bool(dso.forced_prefix),
                eos_free_finish=bool(dso.eos_free_finish), batch_invariant=caps.batch_invariant,
                logprobs=caps.logprobs, penalties_vocab=caps.vocab_size if caps.penalties else 0,
                compile_timeout_s=dso.compile_timeout_s,
                draft_counts=tuple(dsp.adaptive_counts or ()) if dsp.adaptive else (),
                draft_cap=tuple(dsp.adaptive_cap) if dsp.adaptive and dsp.adaptive_cap else None,
                count_schedule=tuple(dsp.count_schedule or ()), mixed_draft_counts=caps.mixed_draft_counts,
                draft_overrides=caps.draft_overrides)


def build_core(cfg: Config, runner: Runner, caps: Any, *, grammars: Callable[[], Any],
               images: Callable[[int], Any] | None = None, **overrides: Any) -> EngineCore:
    """The pools sized and the runner configured with them (its warm-up and graph capture), then the scheduler: the
    server's start-up from (cfg, caps), which fills cfg's derived settings and their reasons. `grammars` and `images`
    as `scheduler_args` takes them, called where the server builds them (after graph capture; a caller may have started
    either earlier and join it there); `overrides`: scheduler keywords a measurement sets apart from the server's."""
    s = size_from(cfg, caps)
    runner.configure(s.pool)
    sched = Scheduler(**{**scheduler_args(cfg, caps, s, grammars=grammars, images=images), **overrides})
    if sched.grammars is not None:  # the scheduler refuses the EOS-free finish where it cannot keep its outputs
        so = cfg.dev.structured_output
        log.info("structured output: the forced prefix %s, the EOS-free finish %s (dev.structured_output."
                 "forced_prefix, eos_free_finish)",
                 "on" if sched.forced_prefix else "off",
                 "on" if sched.eos_free_finish and sched.grammar_eos >= 0 else
                 "off" + (" (the grammar ends on several EOS ids)" if so.eos_free_finish else ""))
    return EngineCore(sched, runner)
