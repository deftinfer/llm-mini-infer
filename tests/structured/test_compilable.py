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
from llm_mini_infer.grammar.bounds import BoundError, json_depth
from llm_mini_infer.grammar.spec import json_schema_grammar
from llm_mini_infer.grammar.tools import ToolSchemaError, call_grammar

from ..support.grammar_cases import IDS, MODES, build, compiled_on_threads, grammar, obj, tool
from ..support.paths import MODELS_DIR

IPV6 = [{"minLength": 21}, {"minLength": 31}, {"minLength": 30, "maxLength": 40}, {"minLength": 24, "pattern": "^20"},
        {"minLength": 15, "maxLength": 39, "pattern": "."}, {"pattern": "^.{21,}$"},
        {"maxLength": 39, "pattern": "[0-9]{4}:[0-9]{4}:[0-9]{4}:[0-9]{4}"},
        {"minLength": 28, "pattern": "^(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}$"},
        {"minLength": 29, "pattern": "^\\w[^:]+.*(::)?"}]  # (close to the search's end: on 1.9's spelling alone)
URI = [{"pattern": "\\[::1\\]"}, {"pattern": "\\[::"}, {"pattern": "\\[2001:", "minLength": 3},
       {"pattern": "::1\\]", "minLength": 26}, {"pattern": "^http://\\[", "minLength": 64},
       {"pattern": "^http://\\[[0-9a-fA-F:]+\\]$", "minLength": 40, "maxLength": 255}]
NUMBERS = [{"maximum": 1e-100}, {"exclusiveMaximum": 1e-300}, {"minimum": 0, "maximum": 5e-324}, {"maximum": 9e-56},
           {"minimum": -1, "maximum": 1, "exclusiveMaximum": 1e-100}, {"maximum": 1e-100, "multipleOf": 0.5}]
NODES = [*({"type": "string", "format": "ipv6", **x} for x in IPV6),
         *({"type": "string", "format": "uri", **x} for x in URI), *({"type": "number", **x} for x in NUMBERS),
         {"type": ["string", "null"], "format": "ipv6", "minLength": 24}, {"format": "ipv6", "minLength": 24},
         {"format": "uri", "pattern": "\\[::1\\]"},
         {"format": "ipv6", "minLength": 24, "pattern": "^20", "maximum": 1e-100},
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
LONG, OTHER, TAIL = "2001:0db8:1:2:3:4:5:6666", "2001:0db8:1:2:3:4:5:7777", "2001:0db8:85a3::8a2e:192.0.2.1"
BESIDE = {"type": "string", "format": "ipv6", "anyOf": [{"minLength": 24}]}
HOST = {"format": "ipv6", "minLength": 24, "pattern": "6$"}


@HEADS
@pytest.mark.parametrize("key", ["$defs", "definitions"])
def test_a_document_keeps_the_rest_of_itself(key, head) -> None:
    """Whatever its `$defs` holds: llguidance passes over one that is neither an object nor a list."""
    schema = {**head, **obj({"a": IP, "b": {"$ref": f"#/{key}/B"}, "c": {"$ref": f"#/{key}/C"}}),
              key: {"B": {"type": "boolean"}, "C": IP}, "$comment": "a note"}
    assert takes(schema, f'{{"a":"{LONG}","b":true,"c":"{LONG}"}}')
    assert not takes(schema, f'{{"a":"{LONG}","b":true,"c":true}}') and not takes(schema, '{"a":true')
    assert {**shapes.document(schema), "properties": 0, key: 0} == {**schema, "properties": 0, key: 0}
    for none in (5, "x", True, None):
        assert takes({**head, **obj({"a": IP}), key: none}, f'{{"a":"{LONG}"}}')


def test_a_document_known_by_a_fragment() -> None:
    """Under such an `$id` llguidance resolves no `$ref`: a rewritten string holds none."""
    schema = {"$id": "#x", "$anchor": "x", **obj({"a": IP})}
    assert takes(schema, f'{{"a":"{LONG}"}}') and not takes(schema, '{"a":"::1"}')
    itself = {"$id": "#x", "$anchor": "x", "format": "ipv6", "minLength": 24, "pattern": "6$"}
    assert takes(itself, f'"{LONG}"') and takes(itself, "5") and not takes(itself, f'"{OTHER}"')


@HEADS
@pytest.mark.parametrize("key", ["$defs", "definitions"])
@pytest.mark.parametrize("kind", [{}, {"type": ["string", "number", "array"]}], ids=json.dumps)
def test_a_document_that_is_a_string(kind, key, head) -> None:
    """What it says of itself stays at its root: its draft, its address, its definitions, its options. (Draft-04 has no
    `const`.)"""
    for items in ({"items": {"$ref": f"#/{key}/B"}}, {}):
        schema = {**head, **kind, **HOST, "minimum": 3, **items, key: {"B": {"const": True}},
                  "x-guidance": {"item_separator": ";"}}
        for text, ok in ((f'"{LONG}"', True), (f'"{OTHER}"', False), ("3", True), ("2", False), ("[true;true]", True),
                         ("[true,true]", False), ("[3]", not items or "draft-04" in head.get("$schema", "")),
                         ("null", not kind)):
            assert takes(schema, text) is ok, (items, text)


def test_a_draft_that_llguidance_does_not_know() -> None:
    assert "http://x/y" in spec.check(json_schema_grammar({"$schema": "http://x/y", "type": "string", **HOST}))


@HEADS
@pytest.mark.parametrize("key", ["$defs", "definitions"])
@pytest.mark.parametrize("member, taken, refused", [
    (IP, [LONG], [True, "::1"]), (URL, ["http://[::1]/"], [True, "http://h/"]), (SMALL, [0, -1], [1, "::1"]),
    ({"type": "boolean"}, [True], [LONG]), (True, [True, LONG, 1], []),
    ({**IP, "allOf": [{"pattern": "6$"}]}, [LONG], [OTHER, "::6"]),
    ({**IP, "pattern": "^2", "allOf": [{"pattern": "6$"}]}, [LONG], [OTHER, "::6"]),
    ({**IP, "enum": [LONG, TAIL, "::1"]}, [LONG], [TAIL, "::1"]),
    ({"allOf": [{"format": "ipv6", "pattern": "^.{40}"}, {"format": "ipv6", "minLength": 24, "enum": [LONG, 5]}]},
     [5], [LONG]),
    ({"const": {"format": "ipv6"}}, [{"format": "ipv6"}], []),  # (draft-04 has no `const`)
    ({"enum": [{"format": "uri"}]}, [{"format": "uri"}], [LONG]),
    (BESIDE, [LONG], ["::1", True]), ({"type": "array", "items": BESIDE}, [[LONG], []], [["::1"], [True]]),
    ({"anyOf": [BESIDE, {"type": "boolean"}]}, [LONG, True], ["::1"]),
    ({"type": "object", "patternProperties": {"^h": BESIDE}, "additionalProperties": False}, [{"h": LONG}, {}],
     [{"h": "::1"}, {"g": LONG}]),
    *(({"type": "object", "patternProperties": {k: IP}, "additionalProperties": False}, [{k: LONG}, {}],
       [{k: "::1"}, {"x": LONG}, {k: True}]) for k in ("contentSchema", "const", "enum", "properties")),
    ({"format": "ipv6", "pattern": "6$", "oneOf": [{"minLength": 24}]}, [LONG, 5, None], [OTHER, "::6"]),
    ({"format": "ipv6", "pattern": "6$", "anyOf": [{"minLength": 24}]}, [LONG, 5, None], [OTHER, "::6"]),
    ({"format": "ipv6", "pattern": "6$", "allOf": [{"minLength": 24}]}, [LONG, 5, None], [OTHER, "::6"]),
    ({"format": "uri", "pattern": ":", "maxLength": 39, "allOf": [{"format": "uri"}]}, ["a:b", 5],
     ["a", "a:" + "b" * 38]),
    ({"allOf": [{"format": "uri", "pattern": "."}], "format": "uri", "minLength": 24, "pattern": "db8"},
     ["http://example.com/db8/12", 5], ["http://h/db8", "http://example.com/123456"]),
    ({"type": "array", "items": [IP], "additionalItems": IP}, [[LONG, LONG], []], [[LONG, "::1"]]),
    *(({"pattern": "db8", k: [{"pattern": ".", "minLength": 21}], "format": "uri"}, ["http://example.com/db8", 5],
       ["http://h/db8", "http://example.com/123456"]) for k in ("allOf", "anyOf", "oneOf")),
    ({"exclusiveMinimum": True, **HOST, "minimum": 3}, [LONG, 4], [OTHER, 3]),
    ({"items": [{"type": "null"}], **HOST, "additionalItems": False}, [LONG, [None]], [OTHER, [1], [None, None]]),
    ({"patternProperties": {"^a": {"type": "null"}}, **HOST, "additionalProperties": False}, [LONG, {"a": None}],
     [OTHER, {"a": 1}, {"b": None}]),
    ({**HOST, "type": ["number", "string"], "maximum": 3}, [LONG, 3], [OTHER, 4, None]),
    ({**HOST, "type": "integer"}, [1], [LONG]),
    ({"minItems": -1, "anyOf": [{}], "type": ["string", "number"], **HOST}, [LONG, 5], [OTHER, None]),
    ({"type": "string", **HOST, "oneOf": [{}], "items": {"$ref": "#/none"}}, [LONG], [OTHER, []]),
    ({"minLength": 21, "pattern": ".", "allOf": [{"format": "uri", "pattern": "db8", "minLength": 3}],
      "format": "uri"}, ["http://example.com/db8", 5], ["http://h/db8", "http://example.com/123"]),
    ({**HOST, "anyOf": [{"pattern": "^2"}], "oneOf": [{"pattern": ":4:"}]}, [LONG, 5],
     [OTHER, "::6", "3" + LONG[1:], LONG.replace("4", "8")]),
    ({"format": "uri", "pattern": ".", "anyOf": [{"minLength": 3}],
      "allOf": [{"format": "uri", "pattern": "^.{21,}$"}]}, ["http://example.com/123", 5], ["http://h/"]),
    *(({**x, "anyOf": [{"minLength": 3}], "oneOf": [{"maxLength": 39}], **y}, [LONG, 5], [OTHER, "::6", "3" + LONG[1:]])
      for x, y in ((HOST, {"allOf": [{"pattern": "^2"}]}), ({"allOf": [{"pattern": "^2"}]}, HOST))),
    *(({"anyOf": [{}], "oneOf": [{}], **x, **HOST, "allOf": [{}], **y}, [LONG, some], [OTHER, none])
      for x, y, some, none in (
        ({"minimum": 3}, {"exclusiveMinimum": True}, 3, 2),
        ({"additionalProperties": False}, {"patternProperties": {"^a": {}}}, {}, {"a": 1}))),
    ({"required": ["a"], **HOST, "anyOf": [{}], "oneOf": [{}], "allOf": [{"required": ["b"]}]},
     [LONG, {"a": 1, "b": 1}], [OTHER, {"b": 1, "a": 1}]),
    ({"$id": "http://y/", **IP}, [LONG], ["::1", True]), ({"id": "http://y/", **IP}, [LONG], ["::1", True]),
    ({"$ref": "#/properties/a", "pattern": "6$"}, [LONG], [OTHER, "::6"])], ids=json.dumps)
def test_definitions_in_a_list(member, taken, refused, key, head) -> None:
    """No draft allows them, yet llguidance finds each by its index. A string there keeps what stands beside its format,
    and what nothing refers to is not read."""
    unread = {"$ref": "http://x/y"}
    schema = {**head, **obj({"a": IP, "b": {"$ref": f"#/{key}/1"}}), key: [unread, member]}
    for value in taken:
        assert takes(schema, json.dumps({"a": LONG, "b": value}, separators=(",", ":"))), value
    for value in refused:
        assert not takes(schema, json.dumps({"a": LONG, "b": value}, separators=(",", ":"))), value
    assert shapes.document(schema)[key][0] == unread


@pytest.mark.parametrize("kind", ["string", ["string", "null"]], ids=json.dumps)
def test_a_listed_string_s_type_applies_where_its_format_stood(kind) -> None:
    """Two alternatives that name one recursive object would be intersected without end."""
    itself = {"type": "object", "properties": {"a": {"$ref": "#/$defs/1"}}}
    some = [{"$ref": "#/$defs/1"}, {"type": kind}]
    beside = {"anyOf": some, "oneOf": some, "allOf": [{}]}
    for member in ({"type": kind, **HOST, **beside}, {**HOST, **beside, "type": kind},
                   {"minimum": 3, **HOST, "type": kind, **beside}, {**HOST, **beside, "type": kind, "items": {}}):
        schema = {"$ref": "#/$defs/0", "$defs": [member, itself]}
        assert takes(schema, f'"{LONG}"') and not takes(schema, f'"{OTHER}"') and not takes(schema, "{}"), member
        assert takes(schema, "null") is (kind != "string"), member


def test_a_keyword_that_llguidance_refuses() -> None:
    """Beside a string to rewrite, too."""
    for beside, why in (({"type": {"a": IP}}, "type must be"),
                        ({"type": "string", "uniqueItems": True}, "uniqueItems")):
        schema = {**obj({"a": {"$ref": "#/$defs/0"}}), "$defs": [{**HOST, **beside}]}
        assert why in spec.check(json_schema_grammar(schema))


@pytest.mark.parametrize("own", [None, "http://x/r.json", "r.json", "urn:a:b"])
@pytest.mark.parametrize("draft, key", [
    ("https://json-schema.org/draft/2020-12/schema", "$id"), ("http://json-schema.org/draft-07/schema#", "$id"),
    ("http://json-schema.org/draft-04/schema#", "id")])
def test_a_listed_definition_with_an_id(draft, key, own) -> None:
    """A `#` below it is not the document."""
    head = {"$schema": draft, **({} if own is None else {key: own})}
    for its in ({"$id": "http://y/z"}, {"id": "http://y/z"}):
        listed = {"$defs": [{**its, **obj({"ip": IP})}]}
        below = {**head, **obj({"a": {"$ref": "#/$defs/0"}}), **listed}
        assert takes(below, f'{{"a":{{"ip":"{LONG}"}}}}') and not takes(below, '{"a":{"ip":"::1"}}'), its
        beside = {**head, "$ref": "#/$defs/0", **listed}
        assert takes(beside, f'{{"ip":"{LONG}"}}') and not takes(beside, '{"ip":"::1"}'), its


@pytest.mark.parametrize("ref", ["#/$defs/1", "#/definitions/H", "#/properties/b"])
def test_a_listed_definition_with_an_id_refers_to_the_document(ref) -> None:
    """llguidance reads what it names below that `$id`."""
    schema = {**obj({"a": {"$ref": "#/$defs/0"}, "b": IP}), "definitions": {"H": IP},
              "$defs": [{"$id": "http://y/z", "$ref": f"json-schema:///{ref}"}, IP]}
    assert takes(schema, f'{{"a":"{LONG}","b":"{LONG}"}}') and not takes(schema, '{"a":"::1"')


def test_a_listed_definition_refers_to_a_comment() -> None:
    for note, ref in (({"T": {"type": "boolean"}}, "#/$comment/T"), ({"type": "boolean"}, "#/$comment"),
                      ([{"type": "boolean"}], "#/$comment/0")):
        schema = {**obj({"a": IP, "b": {"$ref": "#/$defs/0"}}), "$defs": [{"$ref": ref}], "$comment": note}
        assert takes(schema, f'{{"a":"{LONG}","b":true}}') and not takes(schema, f'{{"a":"{LONG}","b":5}}')


def test_a_listed_definition_refers_beside_a_content_schema() -> None:
    """What the `$ref` names has to be known here: nothing at all, or no boolean."""
    beside = {"contentSchema": {"$ref": "http://x/y"}}
    tree = {"type": "object", "properties": {"t": {"$ref": "#/$defs/1"}}}
    schema = {**obj({"none": {"$ref": "#/$defs/0"}, "tree": tree}),
              "$defs": [{"type": "array", "items": {"$ref": "#/definitions/None", **beside}},
                        {"oneOf": [{"type": "boolean"}, {"$ref": "#/properties/tree", **beside}]}],
              "definitions": {"None": False}}
    assert takes(schema, '{"none":[],"tree":{"t":{"t":true}}}')
    assert not takes(schema, '{"none":[1],"tree":{}}') and not takes(schema, '{"none":[],"tree":{"t":1}}')


def test_a_list_in_a_listed_definition_with_an_id() -> None:
    member = {"$id": "http://y/z", "anyOf": [{"$ref": "json-schema:///#/$defs/0/$defs/0"}], "$defs": [IP]}
    schema = {**obj({"a": {"$ref": "#/$defs/0"}}), "$defs": [member]}
    assert takes(schema, f'{{"a":"{LONG}"}}') and not takes(schema, '{"a":"::1"}')


@pytest.mark.parametrize("beside", [{"minLength": 24}, {"pattern": "^.{24,}$"}], ids=json.dumps)
@pytest.mark.parametrize("ref", ["#/properties/c", "#/definitions/H", "#/$defs/1", "#/$defs/2/0", "#/x-types/H",
                                 "#/examples/0", "#/properties/c/default"])
def test_a_listed_definition_refers_to_a_string(ref, beside) -> None:
    """The string alone needs no rewriting: what stands beside the `$ref` leaves llguidance unsure."""
    plain = {"type": "string", "format": "ipv6"}
    for member in ({"$ref": ref, **beside}, {"allOf": [{"$ref": ref}, beside]}):
        schema = {**obj({"a": {"$ref": "#/$defs/0"}, "c": {**plain, "id": "c", "default": plain}}), "examples": [plain],
                  "$defs": [member, plain, [plain]], "definitions": {"H": plain}, "x-types": {"H": plain}}
        assert takes(schema, f'{{"a":"{LONG}","c":"::1"}}') and not takes(schema, '{"a":"::1","c":"::1"}')


def test_a_listed_string_s_format_beside_a_reference() -> None:
    """In the schema's order: on another one llguidance's search gives up."""
    ref, long = {"$ref": "#/$defs/1"}, {"pattern": ".", "minLength": 21}
    for member, other, taken, refused in (
            ({"pattern": "db8", **ref, "format": "uri"}, long, "http://example.com/db8", "http://h/db8"),
            ({**ref, "format": "uri"}, long, "http://example.com/123", "http://h/db8"),
            ({"format": "ipv6", **ref, "allOf": [{"format": "ipv6"}], "minLength": 24, "pattern": "^2"},
             {"format": "ipv6", "pattern": ":6666$"}, LONG, OTHER)):
        schema = {**obj({"a": {"$ref": "#/$defs/0"}}), "$defs": [member, other]}
        for value, ok in ((5, True), (taken, True), (refused, False)):
            assert takes(schema, json.dumps({"a": value}, separators=(",", ":"))) is ok, (member, value)


BOOL = {"type": "boolean"}


@pytest.mark.parametrize("beside, at, some, none", [
    ({"items": BOOL}, "items", "[true]", "[1]"), ({"prefixItems": [BOOL]}, "prefixItems/0", "[true]", "[1]"),
    ({"properties": {"a": BOOL}}, "properties/a", '{"a":true}', '{"a":1}'),
    ({"additionalProperties": BOOL}, "additionalProperties", '{"a":true}', '{"a":1}'),
    ({"$defs": [BOOL], "minimum": 3}, "$defs/0", "3", "2"),
    ({"definitions": {"A": BOOL}, "minimum": 3}, "definitions/A", "3", "2")], ids=json.dumps)
def test_a_reference_to_what_stands_beside_a_listed_string(beside, at, some, none) -> None:
    schema = {**obj({"a": {"$ref": "#/$defs/0"}, "b": {"$ref": "#/$defs/1"}}),
              "$defs": [{"format": "ipv6", "pattern": "6$", **beside}, {"$ref": f"#/$defs/0/{at}"}]}
    assert takes(schema, f'{{"a":"{LONG}","b":true}}') and takes(schema, f'{{"a":{some},"b":false}}')
    for a, b in ((f'"{OTHER}"', "true"), (none, "true"), (some, "1")):
        assert not takes(schema, f'{{"a":{a},"b":{b}}}'), (a, b)


@pytest.mark.parametrize("head, its", [
    ({}, {"$anchor": "h"}), ({"$schema": "http://json-schema.org/draft-04/schema#"}, {"id": "#h"})], ids=json.dumps)
def test_a_reference_to_a_string_by_its_name(head, its) -> None:
    schema = {**head, **obj({"a": {"$ref": "#/$defs/0"}}), "$defs": [{"$ref": "#h"}],
              "definitions": {"H": {**its, **HOST, "minimum": 3}}}
    assert takes(schema, f'{{"a":"{LONG}"}}') and takes(schema, '{"a":3}')
    assert not takes(schema, f'{{"a":"{OTHER}"}}') and not takes(schema, '{"a":2}')


@pytest.mark.parametrize("kind", [{}, {"type": "string"}, {"type": ["string", "array", "object"]}], ids=json.dumps)
def test_strings_inside_one_another(kind) -> None:
    """The parser that llguidance reads a schema with takes 127 JSON levels."""
    node = {**kind, **HOST}
    for i in range(30):
        node = {**kind, **HOST, **({"prefixItems": [node]} if i % 2 else {"properties": {"a": node}})}
    assert takes(node, f'"{LONG}"') and not takes(node, f'"{OTHER}"')
    if kind.get("type") != "string":
        assert takes(node, f'[{{"a":"{LONG}"}}]') and not takes(node, f'[{{"a":"{OTHER}"}}]')


@pytest.mark.parametrize("nest", ["allOf", "$defs"])
def test_a_string_at_the_bottom_of_the_deepest_tool(nest) -> None:
    node: dict = {"type": "array", "items": HOST}
    for _ in range(60):
        node = {"allOf": [node]} if nest == "allOf" else {"$defs": {"a": node}, "type": "boolean"}
    item = {"type": "array", "items": {"$ref": "#/$defs/M"}}
    params = {"type": "object", "properties": {"p": item}, "$defs": {"M": node}}
    json_depth(params, "")
    with pytest.raises(BoundError):
        json_depth([params], "")
    assert compiled_on_threads(grammar("qwen3_coder", params)) == ""


def test_a_long_list_of_definitions() -> None:
    """About as many strings of each kind as 1.9 compiled at most."""
    for node, n in ((URL, 1900), (IP, 3600), ({"format": "uri", "pattern": "\\[::1\\]"}, 1700),
                    ({"minimum": 3, **HOST, "maxItems": 3}, 2900),
                    ({"title": "t", **HOST, "type": ["string", "null"]}, 3400), ({**HOST, "items": False}, 700),
                    ({"minimum": 3, **HOST, "anyOf": [{}], "oneOf": [{}], "allOf": [{}]}, 1700),
                    ({"format": "ipv6", "minLength": 24}, 3050)):
        schema = {**grid(lambda i: {"$ref": f"#/$defs/{i}"}, n), "$defs": [node] * n}
        assert spec.check(json_schema_grammar(schema)) == "", node


@pytest.mark.parametrize("root", [{"$ref": "#/$defs/A"}, {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "boolean"}]},
                                  {"allOf": [{"$ref": "#/$defs/A"}]}], ids=json.dumps)
def test_a_definition_that_is_an_alternative_of_itself(root) -> None:
    """It says nothing new, and it compiles as long as every key beside the root's `$ref` is one llguidance knows."""
    again = {"$ref": "#/$defs/A"}
    for defs in ({"A": {"anyOf": [IP, again]}},
                 {"A": {"anyOf": [IP, {"$ref": "#/$defs/B"}]}, "B": {"anyOf": [{"type": "null"}, again]}}):
        schema = {"$defs": defs, **root}
        assert takes(schema, f'"{LONG}"') and not takes(schema, '"::1"')
        assert takes(schema, "null") is ("B" in defs)


def test_a_tool_keeps_its_definitions() -> None:
    """Each item of its grammar has the formats that it refers to in its root."""
    schema = obj({"a": obj({"x": IP, "y": {"$ref": "#/$defs/T"}}, **{"$comment": "a note"}),
                  "b": obj({"z": {"type": "boolean"}})}, **{"$defs": {"T": {"type": "boolean"}}})
    text = grammar("qwen3_coder", schema)
    assert compiled_on_threads(text) == ""
    items = [json.loads(line.split("%json ")[1]) for line in text.splitlines() if "%json " in line]
    assert [sorted(x.keys() & {"$defs", "$comment"}) for x in items] == [["$comment", "$defs"], []]
    assert items[0]["$defs"] == {"T": {"type": "boolean"}} and list(items[0]["$comment"]) == ["llm-mini-infer-ipv6"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ref", ["#/$comment/llm-mini-infer-ipv6", "#/%24comment/llm%2Dmini-infer-ipv6"])
def test_a_reference_of_the_schema_s_own_does_not_reach_a_format(ref, mode) -> None:
    schema = obj({"a": obj({"x": IP, "u": URL, "b": {"$ref": ref}})})
    with pytest.raises((GrammarError, ToolSchemaError), match="\\$ref"):
        build(mode, schema)


def test_an_address_as_the_schema_wants_it() -> None:
    """What Python's `ipaddress` takes, with the schema's length and pattern and no IPv4 tail, alone and in a `uri`."""
    r = random.Random(7)
    texts = ["::", "2001:db8::192.0.2.1", "2001:0db8:85a3:0000:0000:8a2e:192.0.2.1"]
    for _ in range(600):
        groups = [f"{r.randrange(1 << 16):0{r.choice((1, 4))}x}" for _ in range(r.randint(3, 9))]
        at = r.randrange(len(groups) + 1)
        texts.append(":".join(groups) if r.random() < 0.4 else ":".join(groups[:at]) + "::" + ":".join(groups[at:]))
    node, starts = {"type": "string", "format": "ipv6", "minLength": 24}, {"pattern": "^2"}
    url = {"type": "string", "format": "uri", "pattern": "^http://\\[[0-9a-fA-F:.]+\\]$", "minLength": 28}
    taken = 0
    for text in texts:
        try:
            valid = bool(ipaddress.IPv6Address(text)) and "." not in text
        except ValueError:
            valid = False
        assert takes(node, json.dumps(text)) is (valid and len(text) >= 24), text
        assert takes({**node, **starts}, json.dumps(text)) is (valid and len(text) >= 24 and text[0] == "2"), text
        assert takes(url, json.dumps(f"http://[{text}]")) is (valid and len(text) >= 19), text
        taken += valid and len(text) >= 24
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


@pytest.mark.parametrize("mode", ["guidance", "qwen3_coder"])
@pytest.mark.parametrize("own", [{}, {"pattern": "6$"}], ids=json.dumps)
@pytest.mark.parametrize("kind", [{}, {"type": ["array", "string", "number"]}, {"type": "string"}], ids=json.dumps)
def test_what_stands_beside_a_string_s_format(kind, own, mode) -> None:
    """It says of the other types what it said. (`exclusiveMinimum` is draft-04's: it says how to read `minimum`.)"""
    node = {"title": "t", "exclusiveMinimum": True, "maxItems": 1, "format": "ipv6", "minLength": 24, **own, **kind,
            "minimum": 2, "required": ["a"]}
    schema = obj({"x": node})
    text, tok = text_of(json.dumps(schema)), spec._check_tokenizer()
    if mode == "qwen3_coder":  # the one `%json` item of its call grammar
        text = spec.HEADER + grammar(mode, obj({"p": schema})).split("%json ")[1].splitlines()[0]
    types = kind.get("type", ["string", "number", "array", "object", "boolean", "null"])
    for name, value, ok in (("string", LONG, True), ("string", OTHER, not own), ("string", "::6", False),
                            ("number", 3, True), ("number", 2, False), ("array", [1], True), ("array", [1, 2], False),
                            ("object", {"a": 1}, True), ("object", {"b": 1}, False), ("boolean", True, True),
                            ("null", None, True)):
        m, ids = spec.matcher(tok, text), tok.tokenize_bytes(json.dumps({"x": value}, separators=(",", ":")).encode())
        assert not m.is_error(), m.get_error()
        assert (m.try_consume_tokens(ids) == len(ids) and m.is_accepting()) is (ok and name in types), value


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
    shapes.document(obj({"a": {"type": "string", "format": "ipv6"}}))
    listed = {"$defs": [{**IP, "maxLength": 45 + i} for i in range(5100)]}
    assert ["format" in x for x in shapes.document(listed)["$defs"]] == [False] * 5000 + [True] * 100
    assert shapes.document({"items": listed}) == {"items": listed}  # (nothing can refer to these)
    assert not tried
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
            as_they_came.setattr(shapes, "_unsure", lambda x, left: False)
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
    assert shapes.document(schema)["properties"]["a"] == {"type": "string", "llm-mini-infer-contentSchema": True}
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("node", [
    {"format": "ipv6", "minLength": 24}, URL, {**URL, "type": ["string", "null", "object"]},
    {"minimum": 3, "nullable": True, "format": "uri", "pattern": "\\[::1\\]", "maxItems": 3, "required": [],
     "deprecated": True, "title": "t"}], ids=json.dumps)
def test_a_rewritten_string_takes_few_steps(node, mode) -> None:
    """Of the 50,000 that llguidance takes at most for a document. The 4,500 other schemas here take 43,200 of them, 8
    or 11 each, which leaves 16 for each string: up to 8 as it came, and up to 8 more."""
    other = [{"minimum": 0, "items": {"type": "boolean"}}] * 2400 + [{"minimum": 0}] * 2100
    schema = grid(([node] * 400 + other).__getitem__, 4900)
    assert compiled_on_threads(build(mode, schema if mode in ("auto", "guidance") else obj({"a": schema}))) == ""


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
    {"type": "string", "format": "ipv6", "minLength": 24, "const": "2001:db8:85a3::8a2e:192.0.2.1"},
    {"type": "number", "maximum": 1e-20}, {"type": "number", "exclusiveMinimum": 0, "maximum": 1e-100},
    {"type": "number", "maximum": 0}, {"type": "number", "exclusiveMaximum": 0}, {"type": "number", "minimum": 1e-100},
    {"enum": [0, 5e-324], "maximum": 5e-324}, {"type": "integer", "format": "ipv6", "minLength": 24},
    {"const": {"type": "string", "format": "ipv6", "minLength": 24}}, {"enum": [{"type": "number", "maximum": 1e-100}]},
    obj({"format": {"const": "ipv6"}, "minLength": {"type": "integer"}, "maximum": {"type": "number"}}),
    {"type": "string", "default": {"format": "ipv6", "minLength": 24}}, {"items": False}, {},
    {"type": "integer", "format": ["ipv6"], "minLength": 24}, {"type": "integer", "format": {"a": 1}, "pattern": "a"},
    {"minimum": 0, "exclusiveMinimum": True, "maximum": 1e-100}, {"$defs": 5, "type": "string"},
    {"$defs": [{"type": "boolean"}, True, {**IP, "allOf": 5}], "$ref": "#/$defs/0"},
    {"$comment": "a note", "type": "string", "format": "ipv6"},
    {"$id": "http://x/r.json", **obj({"a": {"type": "string", "format": "ipv6"}})}],
    ids=json.dumps)
def test_any_other_schema_keeps_its_text(schema) -> None:
    assert json.dumps(shapes.document(schema)) == json.dumps(schema)
    assert spec.GrammarSpecs().json_item(schema)[1] == 0
