"""Forced runs for the tests of attention plans that fit no safe KV split (`kernels.flashinfer.UnfitPlan`;
tests/runner/test_qwen_unfit_plans_gpu.py, tests/runner/test_gemma_unfit_plans_gpu.py): every answer forced by its
grammar (`forced.ForcedRun`), so two runs feed the same tokens and each sample token's final hidden state can be
compared between them; the drafts from an oracle that gets a random number of them right, so verify rows accept some
drafts (their true lengths then lie anywhere in the host's bounds, and the accepted positions' states are valid ones to
compare)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


class Outcome:
    """A run's captures: `hidden` ((request, position) -> a sample token's final hidden state's bits), `kinds` (each
    launched step's body: decode<bucket>, break or eager), the runner (shut down; its attention objects keep their
    counters) and its sync check."""

    hidden: dict[tuple[int, int], np.ndarray]
    kinds: list[str]
    runner: Any
    sync: Any


def forced_run(cls: type, model: Any, prompts: dict[int, list], answers: dict[int, list[int]], *, graphs: bool,
               check: bool = True, seed: int = 0, **kw: Any) -> Outcome:
    """Every request added at once and run to the end on a runner without batch invariance (`cls`: `ForcedRun` or
    `QwenForcedRun`; `kw`: its arguments). `check` off arms the sync check (`dev.runner.cuda.check` syncs every step,
    so a runner with it is never armed): the runner is rebuilt without it before `configure`."""
    from llm_mini_infer.runner.cuda import sync_check

    class Unchecked(cls):
        def _runner(self, model_dir: Path, pc: Any, **rk: Any) -> Any:
            r = super()._runner(model_dir, pc, **rk)
            r.check, r._sync = False, sync_check.make(None, cuda=True, check=False, reference=None)
            return r

    f = (cls if check else Unchecked)(model, prompts, answers, device="cuda", graphs=graphs, batch_invariant=False,
                                      **kw)
    r = f.run.r
    out = Outcome()
    out.kinds, mode = [], r._mode

    def spy(lay: Any, split: bool = False) -> tuple[str, int]:
        m = mode(lay, split)
        out.kinds.append(f"decode{m[1]}" if m[0] == "decode" else m[0])
        return m

    r._mode = spy
    for rid in prompts:
        f.add(rid)
    f.run.run(oracle=answers, rng=np.random.default_rng(seed))
    assert f.run.sched.grammars.errors == 0
    assert all(f.run.out[q][:len(a)] == a for q, a in answers.items())  # every answer the forced one
    out.hidden = {}
    f.cap.drain(out.hidden)
    out.runner, out.sync = r, r._sync
    r.shutdown()
    return out


def worst(a: Outcome, b: Outcome) -> tuple[float, int]:
    """(the largest difference between the two runs' hidden states, relative to the state's largest entry, a NaN
    counted as infinite; how many states both hold)."""
    def f32(bits: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).float()

    both = sorted(set(a.hidden) & set(b.hidden))
    rel = [float((f32(a.hidden[key]) - f32(b.hidden[key])).abs().max() / f32(b.hidden[key]).abs().max())
           for key in both]
    return max(float("inf") if x != x else x for x in rel), len(both)
