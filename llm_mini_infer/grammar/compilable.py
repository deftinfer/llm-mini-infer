"""What llguidance 1.11 refuses of the schemas 1.9 compiled, in a form it can compile (`document`, `compilable`).

- **An `ipv6` or `uri` string** whose lengths or pattern leave llguidance unsure that any string remains (an `ipv6` with
  a `minLength` of 21, a `uri` with the pattern `\\[::1\\]`). Its search stops after 10,000 steps, which the addresses
  with an IPv4 tail (`2001:db8::192.0.2.1`) use up. Such a string takes the addresses without that tail, as it did under
  1.9: it refers to a definition that spells them out (`Formats`). llguidance says which strings these are (`_unsure`).
- **A number whose upper bound lies between 0 and `TINY`**, with 0 in its range: the expression nests a group for each
  zero of the bound, and the regex parser takes 250. Its upper bound becomes 0.
- **`contentSchema`** is an annotation, yet its `$id`s and `$ref`s are resolved with the schema's. It is left out."""

from __future__ import annotations

import functools
import itertools
import json
import re
from typing import Any
from urllib.parse import unquote

_H = "[0-9a-fA-F]{1,4}"
_BYTE = "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_NAME = r"a-zA-Z0-9\-._~!$&'()*+,;="  # RFC 3986's unreserved characters and sub-delims


def _chars(more: str) -> str:
    return f"(?:[{_NAME}{more}]|%[0-9a-fA-F]{{2}})"


# The formats' strings, without an IPv4 tail in an address. Each spells the addresses as llguidance 1.9 did, one way in
# `ipv6` and another in `uri`: the search takes the same steps on them, and gives up on some patterns with the other way
_IPV6 = "|".join((
    f"(?:{_H}:){{7}}{_H}", f"::(?:{_H}:){{0,5}}{_H}:{_H}",
    *(f"(?:(?:{_H}:){{0,{n}}}{_H})?::(?:{_H}:){{0,{4 - n}}}{_H}:{_H}" for n in range(5)),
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
_MAPS = ("properties", "$defs", "definitions")
_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems", "items")


def _unused(stem: str, text: str) -> str:
    """`stem` and the first number that make a name which stands nowhere in `text`: one pass over the text, and a short
    name whatever it holds."""
    runs = re.findall(f"{stem}([0-9]{{1,9}})", text)
    taken = {run[:n] for run in runs for n in range(1, len(run) + 1)}
    return stem + next(n for n in map(str, itertools.count(1)) if n not in taken)


class Formats:
    """The strings of `document` with a format spelled out: each refers to its format's definition, so that it stays
    short wherever a grammar copies it, and the document gains the definitions it refers to (`definitions`). Their names
    stand nowhere in the document: they replace no definition, and no `$ref` that names none finds them."""

    def __init__(self, document: Any) -> None:
        self.document = document
        self.names: dict[str, str] = {}  # each format spelled so far, and its definition

    def spell(self, x: dict) -> None:
        """Schema `x`'s format becomes a reference (the subset takes no `allOf` beside a `format`)."""
        fmt = x.pop("format")
        if fmt not in self.names:  # (a `$ref` of the document's may be percent-encoded)
            self.names[fmt] = _unused(f"{fmt}-format-", unquote(json.dumps(self.document)))
        x["allOf"] = [{"$ref": f"#/$defs/{self.names[fmt]}"}]

    def definitions(self, text: str) -> dict[str, dict]:
        """The definitions that a schema's text refers to, by name."""
        return {name: {"pattern": FORMATS[fmt]} for fmt, name in self.names.items() if f'"#/$defs/{name}"' in text}


def document(s: dict) -> dict:
    """A copy of a `response_format`'s schema with the module's shapes rewritten (`compilable`), and with the formats'
    definitions that it refers to."""
    formats = Formats(s)
    out = compilable(s, formats)
    if formats.names:
        own = out.get("$defs")
        out["$defs"] = {**(own if isinstance(own, dict) else {}), **formats.definitions(json.dumps(out))}
    return out


def compilable(s: Any, formats: Formats) -> Any:
    """A copy of schema `s`, which the subset takes, with the module's shapes rewritten (in schema positions only, not
    in `const` or `enum` values). `formats`: the document's."""
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "contentSchema":
            continue
        if k in _MAPS and isinstance(v, dict):
            v = {n: compilable(x, formats) for n, x in v.items()}
        elif k in _LISTS and isinstance(v, list):
            v = [compilable(x, formats) for x in v]
        elif k in ("items", "additionalProperties"):
            v = compilable(v, formats)
        out[k] = v
    if _unsure(out):
        formats.spell(out)
    if _near_zero(out):
        out.pop("exclusiveMaximum", None)
        out["maximum"] = 0
    return out


def _unsure(x: dict) -> bool:
    """Whether schema `x` is a string with one of FORMATS, of which llguidance cannot tell that it has a value. (Beside
    an `enum` or a `const` it only tries the values.)"""
    fmt = x.get("format")
    if not isinstance(fmt, str) or fmt not in FORMATS or not x.keys() & {"pattern", "minLength", "maxLength"} or \
            x.keys() & {"enum", "const"}:
        return False
    return _undecided(json.dumps({k: x[k] for k in ("type", "format", "pattern", "minLength", "maxLength") if k in x}))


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
