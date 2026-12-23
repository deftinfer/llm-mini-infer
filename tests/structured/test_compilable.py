"""The schemas llguidance 1.9 compiled and 1.11 does not, and what the engine gives it instead (`grammar.compilable`).

- **They compile** in every mode that enforces them, alone, beside other keywords and wherever a schema may stand.
- **Their language** is the schema's, less an address with an IPv4 tail and the numbers above 0.
- **Their cost:** one trial compile a distinct string, and no room of the bound on a call grammar.
- **Any other schema** keeps its text, but for `contentSchema`, which fixes nothing.
- **Large schemas** that 1.9 compiled within its limits compile, and give their masks, within the server's.
- **What 1.11 reads otherwise** in the schemas that both compile.
"""

from __future__ import annotations

import bisect
import functools
import ipaddress
import json
import random

import numpy as np
import pytest

from llm_mini_infer.grammar import GrammarError, spec
from llm_mini_infer.grammar import compilable as shapes
from llm_mini_infer.grammar.spec import json_schema_grammar
from llm_mini_infer.grammar.tools import ToolSchemaError, call_grammar

from ..support.grammar_cases import IDS, MODES, build, compiled_on_threads, grammar, obj, tool
from ..support.paths import MODELS_DIR

IPV6 = [{"minLength": 21}, {"minLength": 31}, {"minLength": 30, "maxLength": 40}, {"minLength": 24, "pattern": "^20"},
        {"minLength": 15, "maxLength": 39, "pattern": "."}, {"pattern": "^.{21,}$"},
        {"maxLength": 39, "pattern": "[0-9]{4}:[0-9]{4}:[0-9]{4}:[0-9]{4}"},
        {"minLength": 28, "pattern": "^(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}$"}]
URI = [{"pattern": "\\[::1\\]"}, {"pattern": "\\[::"}, {"pattern": "\\[2001:", "minLength": 3},
       {"pattern": "::1\\]", "minLength": 26}, {"pattern": "^http://\\[", "minLength": 64},
       {"pattern": "^http://\\[[0-9a-fA-F:]+\\]$", "minLength": 40, "maxLength": 255}]
NUMBERS = [{"maximum": 1e-100}, {"exclusiveMaximum": 1e-300}, {"minimum": 0, "maximum": 5e-324}, {"maximum": 9e-56},
           {"minimum": -1, "maximum": 1, "exclusiveMaximum": 1e-100}, {"maximum": 1e-100, "multipleOf": 0.5}]
NODES = [*({"type": "string", "format": "ipv6", **x} for x in IPV6),
         *({"type": "string", "format": "uri", **x} for x in URI), *({"type": "number", **x} for x in NUMBERS),
         {"type": ["string", "null"], "format": "ipv6", "minLength": 24}, {"format": "ipv6", "minLength": 24},
         {"type": ["number", "string"], "maximum": 1e-100, "format": "ipv6", "minLength": 24}]
IP = {"type": "string", "format": "ipv6", "minLength": 24}
URL = {"type": "string", "format": "uri", "pattern": "\\[::1\\]"}
SMALL = {"type": "number", "maximum": 1e-100}


@functools.cache
def text_of(node: str, mode: str = "guidance") -> str:
    return json_schema_grammar(json.loads(node), mode, mode == "guidance")


def takes(node: dict, text: str, mode: str = "guidance") -> bool:
    """Whether the grammar of schema `node` takes the JSON `text`, whole."""
    tok = spec._check_tokenizer()
    m = spec.matcher(tok, text_of(json.dumps(node), mode))
    assert not m.is_error(), m.get_error()
    ids = tok.tokenize_bytes(text.encode())
    return m.try_consume_tokens(ids) == len(ids) and m.is_accepting()


@pytest.mark.parametrize("node", NODES, ids=json.dumps)
def test_llguidance_refuses_them_as_sent(node) -> None:
    """Once this fails, llguidance compiles the shape: `grammar.compilable` can lose it."""
    import llguidance

    m = llguidance.LLMatcher
    assert m.validate_grammar(m.grammar_from_json_schema(json.dumps(node)))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("node", NODES, ids=json.dumps)
def test_they_compile(node, mode) -> None:
    """In a list, too: a tool's string parameter is raw text, its schema not enforced."""
    schema = obj({"a": node, "b": {"type": "array", "items": node}})
    assert compiled_on_threads(build(mode, schema)) == ""


@pytest.mark.parametrize("mode", MODES)
def test_they_compile_wherever_a_schema_stands(mode) -> None:
    props = {"list": {"type": "array", "items": {"anyOf": [IP, SMALL, URL]}}, "one": {"allOf": [SMALL]},
             "either": {"type": "array", "items": {"oneOf": [obj({"x": IP}), SMALL]}},
             "named": {"type": "array", "items": {"$ref": "#/$defs/Host"}},
             "old": {"type": "array", "items": {"$ref": "#/definitions/Old"}},
             "map": {"type": "object", "additionalProperties": IP}}
    defs = {"$defs": {"Host": obj({"ip": IP, "n": SMALL})}, "definitions": {"Old": obj({"ip": IP})}}
    if mode in ("auto", "guidance"):
        props["tuple"] = {"type": "array", "prefixItems": [IP, SMALL], "items": False}  # not in the tools' subset
        props["pair"] = {"type": "array", "items": [URL, IP]}
        specs = spec.GrammarSpecs(backend=mode)  # beside a thought or tools, the schema is an item of their grammar
        assert compiled_on_threads(f"{specs.header()}start: {specs.json_item(obj(props, **defs))[0]}\n") == ""
    assert compiled_on_threads(build(mode, obj(props, **defs))) == ""


HEADS = pytest.mark.parametrize("head", [
    {}, {"$schema": "http://json-schema.org/draft-04/schema#", "id": "http://x/r.json"},
    {"$schema": "http://json-schema.org/draft-07/schema#", "$id": "http://x/r.json"}],
    ids=["no draft", "draft-04", "draft-07"])
LONG, OTHER = "2001:0db8:1:2:3:4:5:6666", "2001:0db8:1:2:3:4:5:7777"
BESIDE = {"type": "string", "format": "ipv6", "anyOf": [{"minLength": 24}]}  # the subset refuses it where it reads it


@HEADS
@pytest.mark.parametrize("key", ["$defs", "definitions"])
def test_a_document_keeps_its_definitions(key, head) -> None:
    """A rewritten string refers to its format in the document's root: under any draft, beside an `$id` of the root's,
    and whatever its `$defs` holds. llguidance passes over one that is neither an object nor a list."""
    schema = {**head, **obj({"a": IP, "b": {"$ref": f"#/{key}/B"}, "c": {"$ref": f"#/{key}/C"}}),
              key: {"B": {"type": "boolean"}, "C": IP}}
    assert takes(schema, f'{{"a":"{LONG}","b":true,"c":"{LONG}"}}')
    assert not takes(schema, f'{{"a":"{LONG}","b":true,"c":true}}') and not takes(schema, '{"a":true')
    assert shapes.document(schema)[key]["B"] == {"type": "boolean"}
    mine = {**head, **obj({"a": IP}), f"{shapes.KEY}ipv6": True}  # a client's key of that name
    assert takes(mine, f'{{"a":"{LONG}"}}') and not takes(mine, f'{{"a":"{"x" * 24}"}}')
    for none in (5, "x", True, None):
        assert takes({**head, **obj({"a": IP}), key: none}, f'{{"a":"{LONG}"}}')


@HEADS
@pytest.mark.parametrize("key", ["$defs", "definitions"])
@pytest.mark.parametrize("member, taken, refused", [
    (IP, [LONG], [True, "::1"]), (URL, ["http://[::1]/"], [True, "http://h/"]), (SMALL, [0, -1], [1, "::1"]),
    ({"type": "boolean"}, [True], [LONG]), (True, [True, LONG, 1], []),
    ({**IP, "allOf": [{"pattern": "6$"}]}, [LONG], [OTHER, "::6"]), ({**IP, "enum": [LONG, "::1"]}, [LONG], ["::1"]),
    (BESIDE, [LONG], ["::1", True]), ({"type": "array", "items": BESIDE}, [[LONG], []], [["::1"], [True]]),
    ({"anyOf": [BESIDE, {"type": "boolean"}]}, [LONG, True], ["::1"]),
    ({"type": "object", "patternProperties": {"^h": BESIDE}, "additionalProperties": False}, [{"h": LONG}, {}],
     [{"h": "::1"}, {"g": LONG}]),
    ({"type": "array", "items": [IP], "additionalItems": IP}, [[LONG, LONG], []], [[LONG, "::1"]]),
    ({"$id": "http://y/", "type": "string", "format": "ipv6"}, ["::1"], [True]),
    ({"id": "http://y/", "type": "string", "format": "ipv6"}, ["::1"], [True])], ids=json.dumps)
def test_definitions_in_a_list(member, taken, refused, key, head) -> None:
    """No draft allows them, yet llguidance finds each by its index. The subset does not check them, so a string there
    keeps what stands beside its format, and what nothing refers to is not read."""
    unread = {"$ref": "http://x/y"}
    schema = {**head, **obj({"a": IP, "b": {"$ref": f"#/{key}/1"}}), key: [unread, member]}
    for value in taken:
        assert takes(schema, json.dumps({"a": LONG, "b": value}, separators=(",", ":"))), value
    for value in refused:
        assert not takes(schema, json.dumps({"a": LONG, "b": value}, separators=(",", ":"))), value
    assert shapes.document(schema)[key][0] == unread


def test_a_tool_keeps_its_definitions() -> None:
    """Each item of its grammar has the formats that it refers to in its root."""
    schema = obj({"a": obj({"x": IP, "y": {"$ref": "#/$defs/T"}}), "b": obj({"z": {"type": "boolean"}})},
                 **{"$defs": {"T": {"type": "boolean"}}})
    items = [json.loads(line.split("%json ")[1]) for line in grammar("qwen3_coder", schema).splitlines()
             if "%json " in line]
    assert [sorted(k for k in x if k in ("$defs", *(shapes.KEY + f for f in shapes.FORMATS))) for x in items] == [
        ["$defs", shapes.KEY + "ipv6"], []]
    assert items[0]["$defs"] == {"T": {"type": "boolean"}}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ref", [f"#/{shapes.KEY}ipv6", f"#/{shapes.KEY.replace('-', '%2D')}ipv6"])
def test_a_reference_of_the_schema_s_own_does_not_reach_a_format(ref, mode) -> None:
    schema = obj({"a": obj({"x": IP, "u": URL, "b": {"$ref": ref}})})
    with pytest.raises((GrammarError, ToolSchemaError), match="\\$ref"):
        build(mode, schema)


def test_an_address_as_the_schema_wants_it() -> None:
    """What Python's `ipaddress` takes, with the length and the pattern the schema asks for and no IPv4 tail."""
    r = random.Random(7)
    texts = ["::", "2001:db8::192.0.2.1", "2001:0db8:85a3:0000:0000:8a2e:192.0.2.1"]
    for _ in range(600):
        groups = [f"{r.randrange(1 << 16):0{r.choice((1, 4))}x}" for _ in range(r.randint(3, 9))]
        at = r.randrange(len(groups) + 1)
        texts.append(":".join(groups) if r.random() < 0.4 else ":".join(groups[:at]) + "::" + ":".join(groups[at:]))
    node, starts = {"type": "string", "format": "ipv6", "minLength": 24}, {"pattern": "^2"}
    taken = 0
    for text in texts:
        try:
            valid = bool(ipaddress.IPv6Address(text)) and "." not in text and len(text) >= 24
        except ValueError:
            valid = False
        assert takes(node, json.dumps(text)) is valid, text
        assert takes({**node, **starts}, json.dumps(text)) is (valid and text[0] == "2"), text
        taken += valid
    assert 100 < taken < 500


def test_a_uri_as_the_schema_wants_it() -> None:
    node = {"type": "string", "format": "uri", "pattern": "\\[::"}
    for text in ("http://[::1]/", "http://[::]", "a+b.c://u:p%41@[::1:2:3:4:5:6:7]:80/x//y?q=1#f"):
        assert takes(node, json.dumps(text)), text
    for text in ("http://h/?[::1]", "x://h/#[::", "http://[::1", "http://[::12345]/", "http://[1::2]/",
                 "http://[::1]x/", "http://[::1]/a b", "1http://[::1]/", "//[::1]/", "http://[2001:db8::192.0.2.1]/"):
        assert not takes(node, json.dumps(text)), text
    v = {"type": "string", "format": "uri", "pattern": "^http://\\[", "minLength": 64}
    for host, n, ok in (("[::1]", 51, True), ("[::1]", 50, False), ("h", 60, False), ("[v1.a:b]", 60, True)):
        assert takes(v, json.dumps(f"http://{host}/" + "a" * n)) is ok, (host, n)


def test_a_number_as_the_schema_wants_it() -> None:
    for x in NUMBERS:
        low = x.get("minimum", -10)
        for text, ok in (("0", True), ("0.0", True), ("-0.5", low < 0), ("-1", low < 0), ("-7", low == -10),
                         ("0.5", False), ("1", False), ("0." + "0" * 120 + "1", False)):
            assert takes({"type": "number", **x}, text) is ok, (x, text)


def test_only_a_string_with_a_format_is_tried_on_llguidance_and_once(monkeypatch) -> None:
    """A schema can hold thousands of bounds, and a grammar copies a definition into each parameter that reaches it."""
    import llguidance

    real, tried = llguidance.LLMatcher, []

    class Counted:
        grammar_from_json_schema = staticmethod(real.grammar_from_json_schema)

        @staticmethod
        def validate_grammar(text: str) -> str:
            tried.append(text)
            return real.validate_grammar(text)

    monkeypatch.setattr(llguidance, "LLMatcher", Counted)
    shapes._undecided.cache_clear()
    assert shapes.document({"minimum": -2, "exclusiveMaximum": 1e-60}) == {"minimum": -2, "maximum": 0}
    listed = shapes.document({"$defs": [{**IP, "maxLength": 45 + i} for i in range(1000)]})  # the caps count none
    assert not tried and all("format" not in x for x in listed["$defs"])
    hosts = obj({f"h{i}": {**IP, "minLength": 21 + i % 10} for i in range(40)})
    grammar("qwen3_coder", obj({f"p{i}": {"$ref": "#/$defs/Hosts", "description": f"site {i}"} for i in range(9)},
                               **{"$defs": {"Hosts": hosts}}))
    assert len(tried) == 10


def test_a_call_grammar_s_bound_is_on_the_schemas_as_they_came(monkeypatch) -> None:
    """The server bounds a call grammar's text. What the rewriting adds is not counted, to Qwen's tools or to a
    `response_format`: the least bound that takes them is the one that takes them without it, the size of that text (and
    a little more where two tools make the same rule: it must fit each time)."""
    def call(params: dict, tools: int, answer: dict | None, bound: int | None = None) -> str | None:
        item = spec.GrammarSpecs().json_item(answer) if answer else None
        try:
            return call_grammar("qwen3_coder", [tool(params, f"f{i}") for i in range(tools)],
                                "auto" if answer else "required", response_format=item, ids=IDS["qwen3_coder"],
                                max_bytes=bound)[0]
        except ToolSchemaError as exc:
            assert f"{bound}" in str(exc)
            return None

    many = obj({"hosts": obj({f"h{i}": IP for i in range(400)})})
    shared = obj({f"p{i}": {"$ref": "#/$defs/Hosts", "description": "\u00e9" * 200 + f"{i}"} for i in range(35)},
                 **{"$defs": {"Hosts": obj({f"h{i}": IP for i in range(20)})}})
    lists = obj({f"p{i}": {"type": "array", "items": (IP, URL)[i % 2], "maxItems": i + 1} for i in range(400)})
    small = obj({f"p{i}": obj({"n": {**SMALL, "maximum": (i + 1) * 1e-60}, "d": {"$ref": "#/$defs/Hosts"}})
                 for i in range(120)}, **{"$defs": shared["$defs"]})  # one text, once rewritten, of many
    nested = obj({"p": {**obj({"ip": IP}), "$defs": {"unused": {"const": "\u00e9" * 900}}}})
    one = obj({"a": {"type": "integer"}})
    for params, tools, answer in ((many, 1, None), (shared, 1, None), (shared, 3, None), (lists, 1, None),
                                  (small, 2, None), (nested, 1, None), (lists, 1, many),
                                  (one, 1, {**many, "title": "\u00e9"}), (one, 1, obj({"n": SMALL}))):
        with monkeypatch.context() as as_they_came:
            as_they_came.setattr(shapes, "_unsure", lambda x: False)
            as_they_came.setattr(shapes, "_near_zero", lambda x: False)
            size = len(call(params, tools, answer).encode())
            least = bisect.bisect_left(range(2 * size), True, key=lambda n: call(params, tools, answer, n) is not None)
        assert least == size or (params is small and size < least < size + 1000)
        assert call(params, tools, answer, least - 1) is None
        text = call(params, tools, answer, least)
        assert text and len(text.encode()) != size and compiled_on_threads(text) == ""


@pytest.mark.parametrize("mode", ["auto", "guidance"])
def test_a_content_schema_fixes_nothing(mode) -> None:
    """It describes the string's content. llguidance resolves its `$id`s and `$ref`s with the schema's all the same:
    left in, the first schema would take `7`, and the second would not compile."""
    content = {"$id": "http://x/", "items": {"$id": "json-schema:///", "type": "integer"}}
    schema = obj({"a": {"type": "string", "contentSchema": content}})
    assert takes(schema, '{"a":"s"}', mode) and not takes(schema, "7", mode) and not takes(schema, '{"a":7}', mode)
    away = {"$id": "urn:a:b", **obj({"a": {"type": "string", "contentSchema": {"$ref": "http://x/y"}}})}
    assert takes(away, '{"a":"s"}', mode) and not takes(away, '{"a":7}', mode)
    named = obj({"contentSchema": {"type": "boolean"}})
    assert takes(named, '{"contentSchema":true}', mode) and not takes(named, '{"contentSchema":"s"}', mode)


def grid(node, n: int) -> dict:
    """`node(i)` for each i below `n`, in objects of 400 optional properties."""
    return obj({f"g{j}": obj({f"p{i}": node(i) for i in range(j, min(j + 400, n))}, False, additionalProperties=False)
                for j in range(0, n, 400)}, False, additionalProperties=False)


@pytest.mark.parametrize("schema", [
    grid(lambda i: {"type": "number", "maximum": 1e-49}, 4800),
    grid(lambda i: {"minimum": 0, "maximum": (10 ** 15 + 7919 ** 3 * i) / 10 ** 16}, 4800),
    grid(lambda i: {"type": "string", "format": "ipv6", "pattern": f"^.*:.*:.*:{i:x}$"}, 400)],
    ids=["one small bound", "distinct bounds", "addresses with a pattern"])
def test_a_large_schema_compiles(schema) -> None:
    """Each takes more than llguidance's own limit on a compile's expressions, which 1.9 stayed under."""
    import llguidance

    text = json_schema_grammar(schema)
    assert spec.check(text) == ""
    assert "too big" in (own := llguidance.LLMatcher(spec._check_tokenizer(), text, log_level=0).get_error()) or \
        "fuel exhausted" in own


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


@pytest.mark.parametrize("node, taken, refused", [
    ({"type": "number", "maximum": 0.25}, ["0.2", "0.25", "0", "-0", "-7.5"], ["0.26", "0.3", "1"]),
    ({"enum": [0, 1]}, ["0", "-0", "1"], ["-1", "0.0"]),
    ({"const": {"n": [0]}}, ['{"n":[0]}', '{"n":[-0]}'], ['{"n":[]}', '{"n":[1]}']),
    ({"type": "number", "exclusiveMinimum": 0, "maximum": 0.5}, ["0.1", "0.5"], ["0", "0.0", "-0", "0.6"]),
    ({"type": "string", "format": "ipv6"}, ['"::1"', '"2001:db8::192.0.2.1"'],
     ['"2001:db8::192.0.2.256"', '"192.0.2.1"']),
    ({"type": "string", "format": "uri"}, ['"http://[2001:db8::192.0.2.1]/"'], ['"http://[2001:db8::192.0.2.256]/"'])],
    ids=json.dumps)
def test_what_llguidance_reads_otherwise(node, taken, refused) -> None:
    """1.9 refused `0.2`, every `-0` and the addresses with an IPv4 tail here, and took the 0 that its exclusive minimum
    rules out."""
    for text in taken:
        assert takes(node, text), text
    for text in refused:
        assert not takes(node, text), text


@pytest.mark.parametrize("schema", [
    {"type": "string", "format": "ipv6"}, {"type": "string", "format": "ipv6", "minLength": 20},
    {"type": "string", "format": "ipv6", "maxLength": 45}, {"type": "string", "format": "ipv6", "pattern": "^::ffff:"},
    {"type": "string", "format": "uri", "minLength": 24}, {"type": "string", "minLength": 24},
    {"type": "string", "format": "uri", "pattern": "^https://", "minLength": 1, "maxLength": 2083},
    {"type": "string", "format": "ipv6", "minLength": 24, "enum": ["2001:db8:85a3::8a2e:192.0.2.1"]},
    {"type": "number", "maximum": 1e-20}, {"type": "number", "exclusiveMinimum": 0, "maximum": 1e-100},
    {"type": "number", "maximum": 0}, {"enum": [0, 5e-324], "maximum": 5e-324}, {"type": "number", "minimum": 1e-100},
    {"const": {"type": "string", "format": "ipv6", "minLength": 24}}, {"enum": [{"type": "number", "maximum": 1e-100}]},
    obj({"format": {"const": "ipv6"}, "minLength": {"type": "integer"}, "maximum": {"type": "number"}}),
    {"type": "string", "default": {"format": "ipv6", "minLength": 24}}, {"items": False}, {},
    {"type": "integer", "format": ["ipv6"], "minLength": 24}, {"type": "integer", "format": {"a": 1}, "pattern": "a"},
    {"minimum": 0, "exclusiveMinimum": True, "maximum": 1e-100}, {"$defs": 5, "type": "string"},
    {"$defs": [{"type": "boolean"}, True, {"$id": "http://y/", **IP}, {**IP, "allOf": 5}], "$ref": "#/$defs/0"}],
    ids=json.dumps)
def test_any_other_schema_keeps_its_text(schema) -> None:
    assert json.dumps(shapes.document(schema)) == json.dumps(schema)
    assert spec.GrammarSpecs().json_item(schema)[1] == 0
