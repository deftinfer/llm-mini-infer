"""The engine's start-up assembly (`engine.startup`): the pools from capabilities for a sliding-window layout (Gemma 4's
one KV arena) and a hybrid one (Qwen3.8's state slots), and what the scheduler is refused."""

from __future__ import annotations

import msgspec
import pytest

from llm_mini_infer import config
from llm_mini_infer.engine.startup import scheduler_args, size, size_from
from llm_mini_infer.runner.base import Capabilities

from ..support.config_cases import _model

GIB = 1 << 30
# Gemma 4 31B's geometry: full layers store V alone (40 KiB a position), a window page of 16 positions is 12.5 MiB
WINDOW = Capabilities(backend="cuda", device="cuda:0", vocab_size=262_144, max_positions=262_144,
                      memory_total_bytes=96 * GIB, memory_free_bytes=40 * GIB, kv_bytes_per_token=40_960,
                      state_slot_bytes=0, window=1024, window_kv_bytes_per_token=819_200, page_size_multiple=16,
                      checkpoint_grid=16, mtp_depth=5, draft_kv=False, checkpoints="window")
# Qwen3.8 27B's: GDN state slots of 146.8 MiB, 1 MiB KV pages of 16 positions, checkpoints on the 64-token grid
HYBRID = Capabilities(backend="cuda", device="cuda:0", vocab_size=248_320, max_positions=262_144,
                      memory_total_bytes=96 * GIB, memory_free_bytes=45 * GIB, kv_bytes_per_token=65_536,
                      state_slot_bytes=153_954_304, page_size_multiple=16, checkpoint_grid=64, mtp_depth=3,
                      checkpoints="every_n")
SETTINGS = dict(page_size=16, max_num_seqs=64, max_model_len=262_144, max_num_batched_tokens=2048, num_pages=None,
                num_state_slots=None, checkpoint_slots=None, prefix_caching=True, cap_max_model_len=True,
                eos_token_ids=(1, 106))


def test_a_sliding_window_model_sizes_one_arena() -> None:
    """Gemma 4: window pages of dev.cache.page_size, full pages of the positions that fill as many bytes (320), all the
    free memory in pages (40 GiB / 12.5 MiB), one state slot a sequence and the null one, no checkpoint slots; a derived
    max_model_len the arena cannot hold is capped (refused when set), and one past the runner's positions is capped."""
    s = size(WINDOW, **SETTINGS)
    assert msgspec.to_builtins(s.pool) == dict(page_size=320, num_pages=3276, num_state_slots=65, max_num_seqs=64,
                                               max_num_batched_tokens=2048, max_model_len=262_144,
                                               eos_token_ids=(1, 106), mtp_k=5, window_page_size=16)
    assert (s.grid, s.window_page_size, s.num_live, s.checkpoint_slots, s.prefix_caching) == (16, 16, 64, 0, True)
    assert list(s.reasons) == ["dev.cache.page_size", "dev.cache.checkpoint_slots", "dev.cache.num_pages"]
    small = msgspec.structs.replace(WINDOW, memory_free_bytes=4 * GIB)
    s = size(small, **SETTINGS)
    assert (s.pool.num_pages, s.pool.max_model_len) == (327, 41_905)
    assert s.reasons["model.max_model_len"] == "capped to 41,905, the longest request the KV arena holds"
    with pytest.raises(ValueError, match="the largest max_model_len that fits is 41,905"):
        size(small, **{**SETTINGS, "cap_max_model_len": False})
    s = size(msgspec.structs.replace(WINDOW, max_positions=8192), **SETTINGS)
    assert s.pool.max_model_len == 8192 and s.reasons["model.max_model_len"] == ("capped by the runner's "
                                                                                 "max_positions 8192")
    with pytest.raises(ValueError, match="page_size 8 must be a multiple of 16"):
        size(WINDOW, **{**SETTINGS, "page_size": 8})


def test_a_hybrid_model_sizes_state_slots_then_pages() -> None:
    """Qwen3.8: the live and null state slots, checkpoint slots in 25% of the memory left (62), the KV pool the rest;
    without checkpoints from the runner prefix caching is off and so are the checkpoint slots; a page that does not
    divide the 64-token grid is refused."""
    s = size(HYBRID, **SETTINGS)
    assert (s.pool.page_size, s.pool.num_pages, s.pool.num_state_slots, s.pool.window_page_size) == (16, 27_433, 127, 0)
    assert (s.grid, s.num_live, s.checkpoint_slots, s.prefix_caching, s.pool.mtp_k) == (64, 64, 62, True, 3)
    assert list(s.reasons) == ["dev.cache.num_state_slots", "dev.cache.num_pages"]
    s = size(msgspec.structs.replace(HYBRID, memory_free_bytes=12 * GIB), **SETTINGS)
    assert (s.pool.num_state_slots, s.checkpoint_slots, s.pool.max_model_len) == (69, 4, 34_471)
    s = size(msgspec.structs.replace(HYBRID, checkpoints="none"), **SETTINGS)
    assert (s.prefix_caching, s.checkpoint_slots, s.pool.num_state_slots) == (False, 0, 65)
    assert s.reasons["cache.enable_prefix_caching"] == "the cuda runner takes no checkpoints"
    s = size(HYBRID, **{**SETTINGS, "checkpoint_slots": 5, "num_pages": 4000})
    assert (s.pool.num_pages, s.pool.num_state_slots, s.checkpoint_slots) == (4000, 70, 5)
    with pytest.raises(ValueError, match="page_size 48 must divide the checkpoint grid 64"):
        size(HYBRID, **{**SETTINGS, "page_size": 48})


def test_the_settings_take_the_pools_and_their_reasons(tmp_path) -> None:
    """`size_from` writes what it sized into the settings, as /server_info shows them: max_model_len capped by the
    runner's positions, the pools' numbers, and their reasons after the derived ones; a set engine.plan_at_boundary is
    refused by a runner that reports no forward's end."""
    (tmp_path / "m").mkdir()
    cfg = config.derive(config.load(None, {"model.path": str(_model(tmp_path / "m", 4096, 1)), "runner.kind": "fake",
                                           "engine.plan_at_boundary": True}))
    derived = list(cfg.reasons)
    caps = msgspec.structs.replace(HYBRID, memory_free_bytes=12 * GIB, max_positions=2048)
    s = size_from(cfg, caps)
    cc = cfg.dev.cache
    assert (cfg.model.max_model_len, cc.num_pages, cc.num_state_slots, cc.checkpoint_slots) == (
        2048, s.pool.num_pages, 69, 4) and cfg.cache.enable_prefix_caching
    assert cfg.reasons["model.max_model_len"] == "capped by the runner's max_positions 2048"
    assert list(cfg.reasons)[:len(derived)] == derived  # model.max_model_len was derived: its place is kept
    assert list(cfg.reasons)[len(derived):] == ["dev.cache.num_state_slots", "dev.cache.num_pages"]
    with pytest.raises(ValueError, match="the cuda runner reports no forward's end"):
        scheduler_args(cfg, caps, s, grammars=lambda: None)


def test_draft_counts_the_runner_did_not_capture_are_refused(tmp_path) -> None:
    """Counts the configuration asks for (`dev.speculative.adaptive_counts`) that the runner's capabilities lack stop
    the start once the grammars are built, naming what the runner verifies."""
    (tmp_path / "m").mkdir()
    cfg = config.derive(config.load(None, {
        "model.path": str(_model(tmp_path / "m", 4096, 1)), "runner.kind": "fake",
        "speculative.num_speculative_tokens": 7, "dev.speculative.adaptive": True,
        "dev.speculative.adaptive_counts": [1, 2, 3, 5], "dev.speculative.adaptive_cap": [24, 5]}))
    caps = msgspec.structs.replace(HYBRID, mtp_depth=7, draft_counts=(1, 2, 3))
    s = size(caps, **SETTINGS)
    built = []
    with pytest.raises(ValueError, match=r"^draft counts \[5\]: this runner verifies \[1, 2, 3, 7\]$"):
        scheduler_args(cfg, caps, s, grammars=lambda: built.append(1))
    assert built == [1]
    kw = scheduler_args(cfg, msgspec.structs.replace(caps, draft_counts=(1, 2, 3, 5)), s, grammars=lambda: None)
    assert (kw["mtp_k"], kw["draft_counts"], kw["draft_cap"]) == (7, (1, 2, 3, 5), (24, 5))
    # dev.scheduler.admission_need, its default by the pool: every position of a reply costs pages on a hybrid one
    assert kw["admission_need"] == cfg.dev.scheduler.admission_need == "sequence"
    assert cfg.reasons["dev.scheduler.admission_need"].startswith("sequence: every position of a reply costs pages")
    cfg.dev.scheduler.admission_need = "off"
    kw = scheduler_args(cfg, msgspec.structs.replace(caps, draft_counts=(1, 2, 3, 5)), s, grammars=lambda: None)
    assert kw["admission_need"] == "off"


def test_admission_counts_replies_by_default_on_a_sliding_window_pool(tmp_path) -> None:
    """`dev.scheduler.admission_need` unset: "traffic" where the runner reports a window (a reply costs one full page
    in many positions there), with its reason; a set value is kept and gets no reason."""
    (tmp_path / "m").mkdir()
    over = {"model.path": str(_model(tmp_path / "m", 4096, 1)), "runner.kind": "fake"}
    cfg = config.derive(config.load(None, over))
    assert cfg.dev.scheduler.admission_need is None
    kw = scheduler_args(cfg, WINDOW, size(WINDOW, **SETTINGS), grammars=lambda: None)
    assert kw["admission_need"] == cfg.dev.scheduler.admission_need == "traffic"
    assert cfg.reasons["dev.scheduler.admission_need"].startswith("traffic: a sliding-window pool")
    cfg = config.derive(config.load(None, {**over, "dev.scheduler.admission_need": "sequence"}))
    kw = scheduler_args(cfg, WINDOW, size(WINDOW, **SETTINGS), grammars=lambda: None)
    assert kw["admission_need"] == "sequence" and "dev.scheduler.admission_need" not in cfg.reasons
