"""`Scheduler.kv_usage`: the vLLM gauge counts pages held by running requests only.

The prefix cache's pages — including the window pool's cache-only pages in window
mode — are free in `vllm:kv_cache_usage_perc`.
"""

from __future__ import annotations

from ..support.harness import Harness, Spec
from ..support.window_workloads import harness


def _run_recording_usage(h: Harness) -> list[float]:
    """Run `h` to idle, recording the gauge after each step."""
    usage: list[float] = []
    step = h.core.step

    def recorded(*args, **kwargs):
        report = step(*args, **kwargs)
        usage.append(h.sched.kv_usage)
        return report

    h.core.step = recorded
    h.run()
    return usage


def test_kv_usage_counts_pages_a_running_request_holds() -> None:
    """After a request finishes its pages stay in the prefix cache, but the gauge is 0."""
    h = Harness(specs=[Spec(rid=1, prompt_len=16, max_tokens=4, seed=123456)], checkpoint_slots=4)
    usage = _run_recording_usage(h)
    assert max(usage) > 0
    assert h.sched.kv_usage == 0.0
    assert h.sched.cache is not None
    assert int(h.sched.cache.tree_refs[1:].sum()) > 0
    h.check()


def test_kv_usage_counts_pages_a_running_request_holds_in_window_mode() -> None:
    """The window pool's cache-only pages count as free too."""
    h = harness([Spec(rid=1, prompt_len=64, max_tokens=16, seed=42, ignore_eos=True)], window=8, page_size=4)
    usage = _run_recording_usage(h)
    assert max(usage) > 0
    assert h.sched.kv_usage == 0.0
    assert int(h.sched.windows.refs[1:].sum()) > 0
    assert int(h.sched.cache.tree_refs[1:].sum()) > 0
    h.check()
