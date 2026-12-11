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


def _precise_keys(x) -> set[str]:
    """The precise prefix's settings left anywhere in an example."""
    if isinstance(x, dict):
        return (set(PRECISE_KEYS) & set(x)).union(*map(_precise_keys, x.values()))
    if isinstance(x, list):
        return set().union(*map(_precise_keys, x))
    return set()


@pytest.mark.parametrize("suite", ["logprobs", "logprobs_counts"])
def test_a_wrapped_workload_naming_the_precise_prefix(tmp_path, suite) -> None:
    """A logprobs example wraps another suite's workload under `workload` (`logprobs_workloads`; of its kinds, only the
    structured_hybrid workloads named the precise prefix's settings). Those settings are stripped, or refuse the
    example, at any depth: wrapped, the saved structured_hybrid regression loads without them, equal to the same
    example saved without them, and replays; with `precise` "reuse" or "bf16" in the wrapped workload, or deeper, the
    example is refused."""
    import json

    inner = json.loads((REGRESSIONS / "structured_hybrid-page-wait-holds-the-encoder-rows.json").read_text())["example"]
    old = {"precise": "fp8", "precise_cost": 1.0, "refine_after": 1, "refine_min": 256, "precise_cap": 0,
           "refine_chunk_tokens": 0, "refine_chunking": "fixed", "refine_steps": "mixed"}

    def wrapped(keys: dict, deeper: dict | None = None) -> dict:
        w = {**json.loads(json.dumps(inner)), **keys}
        if deeper is not None:
            w["extra"] = [{"note": deeper}]
        return {"kind": "structured_hybrid", "workload": w, "tops": [-1] * len(inner["specs"])}

    def load(i: int, example: dict):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps({"suite": suite, "example": example}))
        return load_example(path)

    got, example = load(0, wrapped(old, {"precise": "fp8", "refine_after": 0}))
    assert got == suite and not _precise_keys(example)
    example["workload"].pop("extra")
    assert example == load(1, wrapped({}))[1]
    run_example(suite, example)
    cases = [(wrapped({**old, "precise": "reuse"}), "reuse"), (wrapped({"precise": "bf16"}), "bf16"),
             (wrapped(old, {"precise": "bf16"}), "bf16"), ({**wrapped({}), "precise": "reuse"}, "reuse")]
    for i, (example, value) in enumerate(cases, 2):
        with pytest.raises(ValueError, match=f"precise '{value}': the precise prefix is removed"):
            load(i, example)
