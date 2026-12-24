"""llguidance's own behaviour where the server sets it or documents it (1.11.0).

- **Its limits**, as `spec.matcher` sets them: schemas past llguidance's own compile and give their masks, and a schema
  just past the server's is refused.
- **Its reading** of zeros, decimal bounds and addresses with an IPv4 tail.
- **What it does not compile** and 1.9 did (vllm-compatibility.md, "Deviations from the reference").
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from llm_mini_infer.grammar import spec
from llm_mini_infer.grammar.spec import json_schema_grammar

from ..support.grammar_cases import MODES, build, compiled_on_threads, obj
from ..support.paths import MODELS_DIR


def grid(node, n: int) -> dict:
    """`node(i)` for each i below `n`, in objects of 400 optional properties."""
    return obj({f"g{j}": obj({f"p{i}": node(i) for i in range(j, min(j + 400, n))}, False, additionalProperties=False)
                for j in range(0, n, 400)}, False, additionalProperties=False)


@pytest.mark.parametrize("node", [lambda i: {"type": "number", "maximum": 1e-49},
                                  lambda i: {"minimum": 0, "maximum": (10 ** 15 + 7919 ** 3 * i) / 10 ** 16}],
                         ids=["one small bound", "distinct bounds"])
def test_a_large_schema_compiles(node) -> None:
    """Each takes more than llguidance's own limit on a compile's expressions, which 1.9 stayed under."""
    import llguidance

    text = json_schema_grammar(grid(node, 4800))
    assert spec.check(text) == ""
    own = llguidance.LLMatcher(spec._check_tokenizer(), text, log_level=0).get_error()
    assert "too big" in own or "fuel exhausted" in own


def test_a_schema_past_the_limit_is_refused() -> None:
    """It takes under 3,000,000 of the limit's units, so it holds the limit from above."""
    text = json_schema_grammar(grid(lambda i: {"minimum": -(10 ** 16 + 7919 ** 4 * i) / 10 ** 12,
                                               "maximum": (10 ** 16 + 7907 ** 4 * i) / 10 ** 12}, 3600))
    assert "too big" in spec.check(text)


def masks_along(schema: dict, values: list[str]) -> None:
    """Each string of `values` token by token on Gemma 4's tokenizer, a mask filled before each token."""
    from llm_mini_infer.grammar.engine import LLGuidance, words

    if not (path := MODELS_DIR / "gemma-4-31b-it" / "tokenizer.json").exists():
        pytest.skip(f"{path} is absent: uv run tests/scripts/fetch_fixtures.py")
    backend, one = LLGuidance(path, 262144, "<eos>"), np.zeros((1, words(262144)), np.int32)
    text = json_schema_grammar(schema)
    for value in values:
        m = backend.instance(backend.compile(text))
        for t in backend.tokenizer.tokenize_bytes(json.dumps(value).encode()):
            backend.fill([(m, 0)], [], one)
            assert not m.is_error() and m.consume_tokens([t]), (value, m.get_error())
        backend.fill([(m, 0)], [], one)
        assert m.is_accepting() and not m.is_error()


@pytest.mark.parametrize("node", [lambda i: {"format": "ipv6", "maxLength": 45 + i},
                                  lambda i: {"format": "ipv6", "minLength": 2 + i % 19, "maxLength": 45 + i}])
def test_many_formats_in_one_choice_give_their_masks(node) -> None:
    """230 alternatives, about as many as 1.9 lexed within its limit on one mask's expressions. 1.11 builds half as many
    expressions again."""
    masks_along({"anyOf": [{"type": "string", **node(i)} for i in range(230)]},
                ["2001:db8::1", "2001:db8:0:0:0:0:2:1", "2001:db8:3:4:5:6:7:8"])


@pytest.mark.parametrize("facet", [{"pattern": "^[a-z ]+$"}, {"format": "hostname"}], ids=json.dumps)
def test_many_values_beside_a_facet_give_their_masks(facet) -> None:
    """1.9 failed at the second token, at its limit on one mask's expressions."""
    r = random.Random(3)
    values = ["".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=20)) for _ in range(400)]
    masks_along({"type": "string", "enum": values, **facet}, values[:3])


def takes(schema: dict, text: str) -> bool:
    """Whether the grammar of `schema` takes the JSON `text`, whole."""
    tok = spec._check_tokenizer()
    m = spec.matcher(tok, json_schema_grammar(schema, "guidance", True))
    assert not m.is_error(), m.get_error()
    ids = tok.tokenize_bytes(text.encode())
    return m.try_consume_tokens(ids) == len(ids) and m.is_accepting()


@pytest.mark.parametrize("schema, taken, refused", [
    ({"type": "number", "maximum": 0.25}, ["0.2", "0.25", "0", "-0", "-7.5"], ["0.26", "0.3", "1"]),
    ({"enum": [0, 1]}, ["0", "-0", "1"], ["-1", "0.0"]),
    ({"const": {"n": [0]}}, ['{"n":[0]}', '{"n":[-0]}'], ['{"n":[]}', '{"n":[1]}']),
    ({"type": "number", "exclusiveMinimum": 0, "maximum": 0.5}, ["0.1", "0.5"], ["0", "0.0", "-0", "0.6"]),
    ({"type": "string", "format": "ipv6"}, ['"::1"', '"2001:db8::192.0.2.1"'],
     ['"2001:db8::192.0.2.256"', '"192.0.2.1"']),
    ({"type": "string", "format": "uri"}, ['"http://[2001:db8::192.0.2.1]/"'], ['"http://[2001:db8::192.0.2.256]/"'])],
    ids=json.dumps)
def test_what_it_reads_otherwise(schema, taken, refused) -> None:
    """1.9 refused `0.2`, every `-0` and the addresses with an IPv4 tail here, and took the 0 that its exclusive minimum
    rules out."""
    assert [t for t in taken if not takes(schema, t)] == [] == [t for t in refused if takes(schema, t)]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("node, error", [
    ({"type": "string", "format": "ipv6", "minLength": 24}, "Unable to determine if regex is empty"),
    ({"type": "string", "format": "ipv6", "minLength": 15, "pattern": "."}, "Unable to determine if regex is empty"),
    ({"type": "string", "format": "uri", "pattern": "\\[::1\\]"}, "Unable to determine if regex is empty"),
    ({"type": "number", "minimum": 0, "maximum": 1e-100},
     "regex parse error: exceed the maximum number of nested parentheses/brackets (250)")], ids=json.dumps)
def test_what_it_does_not_compile(node, error, mode) -> None:
    """A 400 with llguidance's text. 1.9 compiled each. When this fails on a newer llguidance, the documented deviation
    is gone. Gemma 4's call grammar does not enforce the keywords."""
    got = compiled_on_threads(build(mode, obj({"a": {"type": "array", "items": node}})))
    assert got == "" if mode == "gemma4" else error in got, got
