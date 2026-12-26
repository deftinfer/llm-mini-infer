"""What the `multipleOf`s of a grammar's schemas count, and the caps on it (architecture.md, "Structured output";
vllm-compatibility.md, "Structured output", has the numbers).

llguidance reads a number with a `multipleOf` (its **step**) digit by digit and keeps the remainder of what it has read,
so its compile follows the digits of the step, and for a value that takes one of several numbers the least common
multiple of their steps. A bound that closes the range, or a second number beside the first, makes the masks longer
too. So the steps are counted, after the other checks (`grammar.bounds`, `grammar.forced`), whose caps keep this walk
short, and a grammar past a cap is a 400.

**A step** is its digits and its decimals: 0.25 is 25 with two, 0.01 is 1 with two, 86,400 has none (`_digits`).

**A value** is a schema that is no member of a union: the root, a property, an item, a schema under
`additionalProperties`, and a definition that a `$ref` reaches. Its **numbers** are what can stand there: its own
`integer` or `number`, and for a union, a `$ref` or an `allOf` those of what it names, at any depth, each (type, step,
bounds) once (`_Document`). They count as if all stood in one union: llguidance joins the ones behind `$ref`s when a key
that it does not take as an annotation stands beside them, and so does Qwen's grammar at a parameter's top level.

**The count** of a value with a step: the least common multiple of its steps' digits, times its numbers; values with the
same numbers count once in a grammar, over all its tools. Three kinds of entry (`_Count`):
- **a step alone:** one number, no upper bound, no lower bound under 0. It counts its digits, once for each type
  whatever its minimum, towards `MAX_STEPS` alone;
- **any other value:** at most `MAX_VALUE_STEPS`, and towards `MAX_STEPS`;
- **a step beside an `enum` or a `const`:** llguidance tries each number of the list, digit by digit, so the digits of
  those count instead of the step's, towards `MAX_STEPS` alone. So do the numbers inside a list's arrays and objects,
  beside keywords for their items and members, once for each step of the document's value with the most.

A step of more than `MAX_DECIMALS` decimals is refused, unless its digits are 1: llguidance's products of a digit and a
power of ten pass 32 bits there. A step that llguidance refuses itself (0, or digits past 32 bits) counts nothing here
and keeps llguidance's own 400.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Any, NamedTuple

from .bounds import DEFS, BoundError, annotation, components, definition

MAX_STEPS = 100_000  # what a grammar's steps count, in all
MAX_VALUE_STEPS = 12_000  # what one value counts that is not a step alone: past it a mask can need more than its fuel
MAX_DECIMALS = 8  # of a step, unless its digits are 1

_NUMBERS = ("integer", "number")
_INSIDE = ("items", "prefixItems", "properties", "additionalProperties")  # what the values inside a value meet
_WAY_OUT = "Use a larger unit, or check the rule in the client"

Step = tuple[int, int]  # its digits, its decimals; (0, 0): zero
Bounds = tuple[float | None, float | None, float | None, float | None]
Number = tuple[str, Step | None, Bounds]  # a type, its step (None: none that llguidance reads), its bounds


class _Count(NamedTuple):
    """What one entry counts (`n`; past `MAX_VALUE_STEPS` only known to be past it), whether that is towards the
    grammar's cap alone, its largest step (or the one with too many decimals: `fine`; None: the numbers inside an `enum`
    or a `const`) and where it stands."""

    n: int
    alone: bool
    step: Step | None
    fine: bool
    at: tuple
    prefix: str


class Steps:
    """The steps of one grammar's schemas: `add` each document (a `response_format`, or a tool's parameters), then
    `check`. `what` and `has` name them in a message, as `bounds.Caps`' do."""

    def __init__(self, what: str = "the JSON schema", has: str = "has") -> None:
        self.what, self.has = what, has
        self.counts: dict[Any, _Count] = {}

    def add(self, root: Any, resolve: Callable[[Any], Any], prefix: str = "") -> None:
        """`root`'s entries. `resolve`: what a `$ref` names in it; `prefix` leads the messages about it."""
        schemas, named = _walk(root, resolve)
        if not any("multipleOf" in x for x, _, _ in schemas):
            return
        doc, seen = _Document(named), set()
        lists, most = [], 0  # what holds arrays or objects of values beside `_INSIDE`; the most steps of a value
        for x, value, at in schemas:
            if "enum" in x or "const" in x:
                if any(k in x for k in _INSIDE):
                    lists.append((x, at))
                step = _digits(x.get("multipleOf"))
                if step and step[0]:
                    numbers = frozenset(filter(_number, _values(x)))
                    n = sum(len(str(int(abs(v)))) for v in numbers)
                    self.counts.setdefault((numbers, step), _Count(n, True, step, _fine(step), at, prefix))
            if not value:
                continue
            numbers = doc.numbers(x)
            if numbers in seen:
                continue
            seen.add(numbers)
            steps = {s for _, s, _ in numbers if s and s[0]}
            most = max(most, len(steps))
            if not steps:
                continue
            fine = [s for s in steps if _fine(s)]
            step = max(fine or steps)
            key: Any = numbers
            alone = len(numbers) == 1 and not fine
            if alone:
                (kind, _, (low, above, high, below)), = numbers
                alone = high is None and below is None and not (low or 0) < 0 and not (above or 0) < 0
                key = (kind, step) if alone else numbers
            n = step[0] if alone else _multiple(s[0] for s in steps) * len(numbers)
            self.counts.setdefault(key, _Count(n, alone, step, bool(fine), at, prefix))
        for x, at in lists if most else ():
            if n := most * _inside(x):
                self.counts[id(x)] = _Count(n, True, None, False, at, prefix)

    def check(self) -> None:
        """A `BoundError` past a cap: a step's decimals first, then a value's count, then the grammar's."""
        for c in self.counts.values():
            if c.fine:
                raise BoundError(f"{c.prefix}the 'multipleOf' {_text(c.step)} at {_pointer(c.at)} has {c.step[1]} "
                                 f"decimals, more than {MAX_DECIMALS}: use a smaller unit, or check the rule in the "
                                 "client")
        for c in self.counts.values():
            if not c.alone and c.n > MAX_VALUE_STEPS:
                raise BoundError(f"{c.prefix}the 'multipleOf' {_text(c.step)} at {_pointer(c.at)} is too large beside "
                                 "a bound or another number: the least common multiple of a value's steps (their "
                                 "digits, without the decimal point), times its numbers, may be at most "
                                 f"{MAX_VALUE_STEPS:,}. {_WAY_OUT}")
        for c in self.counts.values():
            if c.step and c.n == c.step[0] > MAX_STEPS:  # past the grammar's cap by itself
                raise BoundError(f"{c.prefix}the 'multipleOf' {_text(c.step)} at {_pointer(c.at)} is too large: a "
                                 f"step's digits, without the decimal point, may be at most {MAX_STEPS:,}. {_WAY_OUT}")
        total = sum(c.n for c in self.counts.values())
        if total > MAX_STEPS:
            c = max(self.counts.values(), key=lambda c: c.n)
            what = f"the 'multipleOf' {_text(c.step)}" if c.step else "the numbers inside the enum or const"
            raise BoundError(f"{self.what} {self.has} 'multipleOf' steps that count {total:,} in all, more than "
                             f"{MAX_STEPS:,} ({c.prefix}{what} at {_pointer(c.at)} count{'s' if c.step else ''} "
                             f"{c.n:,} of it). {_WAY_OUT}")


def check_json_schema(root: Any) -> None:
    """A `BoundError` when the steps of `root`, a `response_format` schema in the subset, pass a cap."""
    if isinstance(root, dict):
        steps = Steps()
        steps.add(root, lambda ref: definition(root, ref, "#"))
        steps.check()


def _walk(root: Any, resolve: Callable[[Any], Any]) -> tuple[list[tuple[dict, bool, tuple]], dict[str, dict]]:
    """Every schema of a document that llguidance meets, whether it is a value (a union's members are not; what stands
    inside them is), and where (`_pointer`); and the definitions its `$ref`s name. A definition stands there once, and
    only when a `$ref` reaches it: llguidance reads no other one, and in a tool no cap bounds it."""
    out: list[tuple[dict, bool, tuple]] = []
    named: dict[str, dict] = {}
    asked: set[str] = set()
    met = {id(root)}

    def put(x: Any, value: bool, at: tuple) -> None:
        if isinstance(x, dict):
            out.append((x, value, at))

    put(root, True, (None, "#", None))
    for x, _, at in out:  # (`put` adds to it)
        ref = x.get("$ref")
        if isinstance(ref, str) and ref not in asked:
            asked.add(ref)
            t = resolve(ref)
            if isinstance(t, dict):
                named[ref] = t
                if id(t) not in met:
                    met.add(id(t))
                    put(t, True, (None, ref, None))
        if isinstance(x.get("properties"), dict):
            for k, v in x["properties"].items():
                put(v, True, (at, "properties", k))
        for k in ("items", "additionalProperties"):
            put(x.get(k), True, (at, k, None))
        for k in ("prefixItems", "items", "anyOf", "oneOf", "allOf"):
            if isinstance(x.get(k), list):
                for i, v in enumerate(x[k]):
                    put(v, k in ("prefixItems", "items"), (at, k, i))
    return out, named


class _Document:
    """The numbers of a document's values. Each definition is read once, and definitions that reach each other share one
    set (the graph's strongly connected components, successors first); so do values that name the same ones."""

    def __init__(self, named: dict[str, dict]) -> None:
        self.named = named
        self.sets: dict[int, frozenset[Number]] = {}  # by a definition's id, what its `$ref`s name included
        self.joined: dict[frozenset[int], frozenset[Number]] = {}
        own = {id(t): self._own(t) for t in named.values()}
        for members in components(None, lambda d: own if d is None else own[d][1]):
            if members == [None]:
                continue
            inside = set(members)
            parts = [own[d][0] for d in members]
            parts += [self.sets[r] for d in members for r in own[d][1] if r not in inside]
            shared = parts[0] if len(parts) == 1 else frozenset().union(*parts)
            self.sets.update(dict.fromkeys(members, shared))

    def numbers(self, x: dict) -> frozenset[Number]:
        own, refs = self._own(x)
        if not refs:
            return own
        got = self.joined.get(refs)
        if got is None:
            got = self.joined[refs] = frozenset().union(*(self.sets[r] for r in refs))
        return own | got if own else got

    def _own(self, x: dict) -> tuple[frozenset[Number], frozenset[int]]:
        """The numbers that stand in schema `x` itself, through unions and an `allOf` of one, and the definitions its
        `$ref`s name (by id). An `enum` or a `const` is no number here; a schema without a `type` is one if it holds
        any key that is no annotation, as llguidance takes it."""
        out: set[Number] = set()
        refs: set[int] = set()
        todo: list[Any] = [x]
        while todo:
            x = todo.pop()
            if not isinstance(x, dict):
                continue
            if "$ref" in x:
                t = self.named.get(x["$ref"]) if isinstance(x["$ref"], str) else None
                if t is not None:
                    refs.add(id(t))
                continue
            union = next((x[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(x.get(k), list)), None)
            if union is not None:
                todo += union
                continue
            if "enum" in x or "const" in x:
                continue
            t = x.get("type")
            if not isinstance(t, str | list) and any(not annotation(k) and k not in DEFS for k in x):
                t = "number"
            for kind in _NUMBERS:
                if kind == t or (isinstance(t, list) and kind in t):
                    out.add((kind, _digits(x["multipleOf"]) if "multipleOf" in x else None, _bounds(x)))
        return frozenset(out), frozenset(refs)


def _multiple(steps: Iterable[int]) -> int:
    """The least common multiple of `steps`, or the first one past `MAX_VALUE_STEPS` (that of 500 steps can have
    thousands of digits)."""
    n = 1
    for s in steps:
        n = math.lcm(n, s)
        if n > MAX_VALUE_STEPS:
            break
    return n


def _values(x: dict) -> tuple:
    """`x`'s `enum` and `const` values."""
    return *(x["enum"] if isinstance(x.get("enum"), list) else ()), x.get("const")


def _number(v: Any) -> bool:
    """Whether a value is a number, not past a double's range."""
    return isinstance(v, int | float) and not isinstance(v, bool) and abs(v) < 2 ** 1024


def _inside(x: dict) -> int:
    """The digits of the numbers inside the arrays and objects of `x`'s `enum` and `const`."""
    n, todo = 0, [v for v in _values(x) if isinstance(v, list | dict)]
    while todo:
        v = todo.pop()
        if isinstance(v, list | dict):
            todo += v.values() if isinstance(v, dict) else v
        elif _number(v):
            n += len(str(int(abs(v))))
    return n


def _bounds(x: dict) -> Bounds:
    """`minimum`, `exclusiveMinimum`, `maximum` and `exclusiveMaximum` as llguidance reads them: doubles, and draft-04's
    `true` the plain bound (`false`: none)."""
    out = []
    for k, plain in (("minimum", ""), ("exclusiveMinimum", "minimum"), ("maximum", ""),
                     ("exclusiveMaximum", "maximum")):
        v = x.get(k)
        if v is True and plain:
            v = x.get(plain)
        if isinstance(v, bool) or not isinstance(v, int | float):
            out.append(None)
            continue
        try:
            out.append(float(v))
        except OverflowError:
            out.append(math.inf if v > 0 else -math.inf)
    return tuple(out)


def _digits(v: Any) -> Step | None:
    """A step as llguidance reads it: its double (`_read`), without its sign, times ten until it is whole. None for what
    it refuses: no number, or digits past 32 bits (0.07's double is not 7/100, and never ends sooner)."""
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    try:
        f = abs(_read(v))
    except OverflowError:  # an integer past a double's range
        return None
    if not math.isfinite(f):
        return None
    n = 0
    while f % 1:
        f *= 10.0
        n += 1
    if f >= 2 ** 32:
        return None
    c = int(f)
    while n and c and c % 10 == 0:
        c, n = c // 10, n - 1
    return (c, n) if c else (0, 0)


def _read(v: float) -> float:
    """A number as llguidance's JSON parser reads it (serde_json, without exact float parsing): its shortest digits as
    one double, then one product or quotient by a power of ten, so that a long literal can be the double next to
    Python's (129902764.99999999 is 129902765)."""
    if isinstance(v, int) or not math.isfinite(v):
        return float(v)
    mantissa, _, exp = repr(abs(v)).partition("e")
    whole, _, rest = mantissa.partition(".")
    e = int(exp or 0) - len(rest)
    f = float(int(whole + rest))
    if e < -308:
        f, e = f / 1e308, e + 308
    return f * float(f"1e{e}") if e >= 0 else f / float(f"1e{-e}")


def _fine(step: Step) -> bool:
    return step[0] > 1 and step[1] > MAX_DECIMALS


def _text(step: Step) -> str:
    return f"{Decimal(step[0]).scaleb(-step[1]):f}"


def _pointer(at: tuple) -> str:
    """A JSON pointer from its links: (the schema above, a keyword, a name or an index in it); the first link holds `#`
    or the `$ref` that names the definition."""
    parts: list[str] = []
    while at is not None:
        at, k, name = at
        if name is not None:
            parts.append(str(name).replace("~", "~0").replace("/", "~1"))
        parts.append(k)
    return "/".join(reversed(parts))
