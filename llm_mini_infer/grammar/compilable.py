"""What llguidance 1.11 refuses of the schemas 1.9 compiled, in a form it can compile (`document`, `compilable`).

- **An `ipv6` or `uri` string** whose lengths or pattern leave llguidance unsure that any string remains (an `ipv6` with
  a `minLength` of 21, a `uri` with the pattern `\\[::1\\]`). Its search stops after 10,000 steps, which the addresses
  with an IPv4 tail (`2001:db8::192.0.2.1`) use up. Such a string takes the addresses without that tail, as it did under
  1.9: its format gives way to a pattern (`FORMATS`). llguidance says which strings these are (`_unsure`).
- **A number whose upper bound lies between 0 and `TINY`**, with 0 in its range: the expression nests a group for each
  zero of the bound, and the regex parser takes 250. Its upper bound becomes 0.
- **`contentSchema`** is an annotation, yet its `$id`s and `$ref`s are resolved with the schema's. What it holds is
  left out."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from typing import Any

from .bounds import ANNOTATIONS, DEFS, FACETS

_H = "[0-9a-fA-F]{1,4}"
_BYTE = "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_NAME = r"a-zA-Z0-9\-._~!$&'()*+,;="  # RFC 3986's unreserved characters and sub-delims


def _chars(more: str) -> str:
    return f"(?:[{_NAME}{more}]|%[0-9a-fA-F]{{2}})"


# The formats' strings, without an IPv4 tail in an address. Each spells the addresses as llguidance 1.9 did, one way in
# `ipv6` and another in `uri`: the search takes the same steps on them, and gives up on some patterns with the other way
_IPV6 = "|".join((
    f"(?:{_H}:){{7}}{_H}", f"::(?:{_H}:){{0,5}}{_H}:{_H}",
    *(f"(?:(?:{_H}:){{0,{n}}}{_H})?::(?:{_H}:){{{m}}}{_H}:{_H}" for n, m in enumerate(("0,4", "0,3", "0,2", 1, 0))),
    f"(?:(?:{_H}:){{0,5}}{_H})?::{_H}", f"(?:(?:{_H}:){{0,6}}{_H})?::"))
_HOST = "|".join((
    f"(?:{_H}:){{7}}{_H}", f"(?:{_H}:){{1,7}}:", f"(?:{_H}:){{1,6}}:{_H}",
    *(f"(?:{_H}:){{1,{7 - n}}}(?::{_H}){{1,{n}}}" for n in range(2, 7)), f":(?::{_H}){{1,7}}", "::"))
_PATH = f"(?:/{_chars(':@')}*)*"
FORMATS = {
    "ipv6": f"^(?:{_IPV6})$",
    "uri": r"^[a-zA-Z][a-zA-Z0-9+\-.]*:(?:"
           rf"//(?:{_chars(':')}*@)?"
           rf"(?:\[(?:{_HOST}|v[0-9a-fA-F]+\.[{_NAME}:]+)\]|(?:{_BYTE}\.){{3}}{_BYTE}|{_chars('')}*)"
           rf"(?::[0-9]*)?{_PATH}|/(?:{_chars(':@')}+{_PATH})?|{_chars(':@')}+{_PATH}|)"
           rf"(?:\?{_chars(':@/?')}*)?(?:#{_chars(':@/?')}*)?$"}
TINY = 1e-50  # llguidance refuses some upper bounds from 5e-54 down, and all from 1e-81 down
MAX_LISTED = 5_000  # strings spelled out in a document with a list of definitions, used or not: 1.9 compiled 3,700
_FACETS = ("pattern", "minLength", "maxLength")
_TYPES = ["string", "null", "boolean", "number", "array", "object"]
_APPLIED = ("const", "enum", "allOf", "anyOf", "oneOf", "$ref")  # llguidance applies what stands between two together
_NOTES = {*ANNOTATIONS, *DEFS} - {"deprecated", "discriminator"}  # llguidance passes over these
_PLAIN = {*FACETS, "nullable", "required", "deprecated"}  # these hold no schema
_MAPS = ("properties", "patternProperties", *DEFS)
_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems", "items")
# What stands for a format: its pattern in a `response_format`, or in Qwen's `%json` items, whose grammar copies a
# definition into every parameter that names it, a `$ref` to the pattern in the item's root (`spelled`). It is in the
# root's `$comment`, which llguidance passes over, so that the item's definitions stay as they are
PATTERNS = {fmt: {"type": "string", "pattern": p} for fmt, p in FORMATS.items()}
REFS = {fmt: {"$ref": f"#/$comment/llm-mini-infer-{fmt}"} for fmt in FORMATS}


def spelled(text: str) -> dict[str, dict]:
    """What the root of a rewritten item with this text has to hold: the patterns that it refers to, each once."""
    got = {ref["$ref"].rpartition("/")[2]: PATTERNS[fmt] for fmt, ref in REFS.items() if f'{ref["$ref"]}"' in text}
    return {"$comment": got} if got else {}


def document(s: dict) -> dict:
    """A copy of a `response_format`'s schema with the module's shapes rewritten. No draft allows a list of definitions,
    yet llguidance finds each member by its index, and a member may put a length beside a `$ref` to any string of the
    document. So there each string's format is spelled out untried, up to `MAX_LISTED` of them, wherever the string
    stands but in a `const` or an `enum`."""
    listed = any(isinstance(s.get(k), list) for k in DEFS)
    return compilable(s, PATTERNS, iter(range(MAX_LISTED)) if listed else None)


def compilable(s: Any, forms: dict[str, dict] = REFS, left: Iterator[int] | None = None) -> Any:
    """A copy of schema `s` with the module's shapes rewritten, in schema positions only. `forms`: what stands for a
    format. `left`, in a document with a list of definitions (`document`): an item for each string whose format may
    still be spelled out, and every value but those of `const` and `enum` is such a position."""
    if isinstance(s, list) and left is not None:
        return [compilable(x, forms, left) for x in s]
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "contentSchema":  # 1.9 did not know this key: beside such a key a `$ref` is resolved in place
            k, v = "llm-mini-infer-contentSchema", True
        anywhere = left is not None and k not in ("enum", "const")
        if k in _MAPS and isinstance(v, dict):
            v = {n: compilable(x, forms, left) for n, x in v.items()}
        elif isinstance(v, list) and k in _LISTS:
            v = [compilable(x, forms, left) for x in v]
        elif anywhere or k in ("items", "additionalProperties"):
            v = compilable(v, forms, left)
        out[k] = v
    if _near_zero(out):
        out.pop("exclusiveMaximum", None)
        out["maximum"] = 0
    fmt = out.get("format")
    if isinstance(fmt, str) and fmt in FORMATS and _unsure(out, left):
        out = _with(out, forms[fmt])
    return out


def _with(x: dict, form: dict) -> dict:
    """Schema `x` with what stands for its format: a pattern, or, beside a pattern of `x`'s own and for a `$ref`, an
    `anyOf` of the string, with both, and of its other types. It stands where the format stood. llguidance applies the
    keywords between two of `_APPLIED` together, and these groups in their order: on another order its search can give
    up. (Beside all of `anyOf`, `oneOf` and `allOf`, the two are the last member of that `allOf`. The `type` and a
    `required`, whose order is the keys', then stay where the format stood.)

    llguidance takes 50,000 steps at most for a schema, and intersects type by type. Most strings take 3 to 8 more, as
    the bounds in the format's group move into the alternative of the other types. A keyword there that holds a schema,
    or that llguidance does not know, stays beside the two, though that takes more (about 60 without a `type`, and more
    after an `anyOf` or a `oneOf`): a `$ref` can point into it, and llguidance reads 127 JSON levels at most."""
    keys = list(x)
    at = keys.index("format")
    start = max((i + 1 for i in range(at) if keys[i] in _APPLIED), default=0)
    end = min((i for i in range(at, len(keys)) if keys[i] in _APPLIED), default=len(keys))
    before, group, after = ({k: x[k] for k in part if k != "format"}
                            for part in (keys[:start], keys[start:end], keys[end:]))
    if "pattern" in form and "pattern" not in x:
        return {**before, **group, "pattern": form["pattern"], **after}
    own = {k: group.pop(k) for k in _FACETS if k in group}
    types = x.get("type", _TYPES)
    others = [t for t in types if t != "string"] if isinstance(types, list) else []
    some = [{"type": others}] if others else []
    some.append({"type": "string", **own, **(form if "$ref" in form else {"allOf": [form]})})
    key = next((k for k in ("anyOf", "oneOf") if k not in x), "allOf")
    plain = _PLAIN - {"required"} if key in x else _PLAIN
    some[0] = {**{k: group.pop(k) for k in list(group) if k in plain}, **some[0]}
    if key == "allOf":
        some = [*x.get(key, []), {"anyOf": some}]
    if key in x:  # in its place: it may stand between two groups
        return {**before, **group, **({"type": types} if "type" in x else {}), **after, key: some}
    if {*before, *group, *after} <= {"type", *_APPLIED, *_NOTES}:  # no keyword that is left needs the type
        group.pop("type", None)
    return {**before, key: some, **group, **after}


def _unsure(x: dict, left: Iterator[int] | None) -> bool:
    """Whether llguidance cannot tell that schema `x`, a string with one of FORMATS, has a value; with `left`, whether
    it may be unable to. (Beside an `enum` or a `const` it only tries the values.)"""
    types = x.get("type", "string")
    if "string" not in (types if isinstance(types, list) else [types]) or not isinstance(x.get("allOf", []), list):
        return False
    if left is not None:
        return next(left, None) is not None
    if x.keys() & {"enum", "const"} or not x.keys() & {*_FACETS}:
        return False
    return _undecided(json.dumps({k: x[k] for k in ("format", *_FACETS) if k in x}))


@functools.lru_cache(maxsize=1024)
def _undecided(schema: str) -> bool:
    """llguidance's answer to `_unsure` for a schema's text, about a millisecond. Kept, as a tool's grammar copies a
    definition into every parameter that names it; a document has at most 400 such strings, their patterns 16 KB."""
    import llguidance

    m = llguidance.LLMatcher
    return "Unable to determine if regex is empty" in m.validate_grammar(m.grammar_from_json_schema(schema))


def _near_zero(x: dict) -> bool:
    """Whether schema `x` has an upper bound between 0 and `TINY`, and 0 in its range. (Beside an `enum` or a `const`
    llguidance only compares.)"""
    lo, xlo, hi, xhi = (v if isinstance(v := x.get(k), int | float) and not isinstance(v, bool) else None
                        for k in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"))
    if x.get("exclusiveMinimum") is True:  # draft-04's: `minimum` is exclusive
        xlo = lo
    upper = min((v for v in (hi, xhi) if v is not None), default=None)
    return upper is not None and 0 < upper < TINY and (lo is None or lo <= 0) and (xlo is None or xlo < 0) and \
        not x.keys() & {"enum", "const"}
