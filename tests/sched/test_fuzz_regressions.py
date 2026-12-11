"""Failing examples saved by fuzz campaigns (`tests/support/fuzzing.py`), kept in `tests/data/fuzz_regressions/` and
replayed."""

from __future__ import annotations

import pytest

from ..support.fuzzing import PRECISE_KEYS, REGRESSIONS, load_example, run_example


@pytest.mark.parametrize("path", sorted(REGRESSIONS.glob("*.json")), ids=lambda p: p.stem)
def test_saved_fuzz_failure(path) -> None:
    suite, example = load_example(path)
    run_example(suite, example)


def test_a_saved_workload_naming_the_precise_prefix(tmp_path) -> None:
    """The precise prefix is removed (`PRECISE_KEYS`): a saved workload that ran on the FP8 path loads without its
    settings, as none of them acted there, and is the workload saved without them; one that ran the precise prefix, or
    one of its suites, is refused, as its plans would not replay."""
    import json

    path0 = REGRESSIONS / "nan-split-off-node-of-a-final-chunk.json"
    base = json.loads(path0.read_text())
    old = {"precise": "fp8", "refine_after": 0, "refine_min": 0, "precise_cost": 2.5, "precise_cap": 4,
           "refine_chunk_tokens": 16, "refine_chunking": "bound", "refine_steps": "exclusive"}
    cases = [("nan", old, None), ("nan", {**old, "precise": "bf16"}, "precise 'bf16': the precise prefix is removed"),
             ("nan", {"precise": "reuse"}, "precise 'reuse': the precise prefix is removed"),
             ("precise", {}, "the precise suite went with the precise prefix"),
             ("window_precise", {"precise": "fp8"}, "the window_precise suite went with the precise prefix")]
    for i, (suite, keys, want) in enumerate(cases):
        data = json.loads(json.dumps(base))
        data["suite"] = suite
        data["example"].update(keys)
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(data))
        if want is not None:
            with pytest.raises(ValueError, match=want):
                load_example(path)
            continue
        got, example = load_example(path)
        assert got == "nan" and not set(PRECISE_KEYS) & set(example)
        assert example == load_example(path0)[1]
