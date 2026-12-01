"""The MTP tests' end token, prompts and draft spy, and a runner's steps without masks fused, shared by the Qwen and
Gemma runners' tests."""

from __future__ import annotations

import sys

EOS = 511


def seq(n: int, salt: int = 0) -> list[int]:
    return [(i * 53 + 7 + salt * 131) % 500 for i in range(n)]


def draft_positions_spy(runner, k: int) -> list[tuple[list[int], list[int]]]:
    """Wrap a CUDA runner's `_sample` (CPU) to record, for each draft call, the positions the sampler keys (`qpos` + 1)
    and the positions those drafts fill: draft j of a step (j = 0 .. k − 1) fills `seq_len + 1 + j` of its slot, where
    `seq_len` (read when it is drafted, after the step's advance) is the bonus's position. Returns the record."""
    seen: list[tuple[list[int], list[int]]] = []
    orig = runner._sample
    calls = {"n": 0}

    def spy(hidden, qpos, slots, out, status, pending, splan, draft=False, mask=None, **kw):
        if draft:
            j = calls["n"] % k
            calls["n"] += 1
            fill = (runner.tables.seq_len.index_select(0, slots) + 1 + j).tolist()
            seen.append(((qpos + 1).tolist(), fill))
        return orig(hidden, qpos, slots, out, status, pending, splan, draft=draft, mask=mask, **kw)

    runner._sample = spy
    return seen


def fused_unmasked(runner) -> None:
    """Run a CUDA runner's steps without grammar masks fused, as a runner with them ran those before every step split:
    while it launches a step, `split_step`, where its module looks it up, splits on masks alone (a test's rule, no
    setting; eager steps only, as its graphs are split). The split steps' tests compare against it."""
    module = sys.modules[type(runner).__module__]
    rule, launch = module.split_step, runner.launch_forward

    def fused(plan, *a, **kw):
        module.split_step = lambda n_masks, n_rows, grammar: n_masks > 0
        try:
            return launch(plan, *a, **kw)
        finally:
            module.split_step = rule

    runner.launch_forward = fused
