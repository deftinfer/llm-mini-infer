"""A deterministic grammar for tests on small vocabularies (the fake runner's), behind the same backend interface as
llguidance (`grammar.engine`).

The grammar text is `fake:<seed>:<lo>:<hi>`. A matcher's state is the number of tokens it consumed (n) and their rolling
hash; the tokens it allows next are a deterministic two thirds of the vocabulary (a hash of the state, the seed and the
token), never an EOS id, plus every EOS id once n >= lo (accepting), and only the EOS ids once n >= hi (stopped), after
an EOS it consumed, or in its error state, as llguidance's masks are. A rejected token puts it in the error state, and
so does any token given to a stopped matcher, an EOS included: llguidance takes an EOS before the
grammar stops, or in the very call whose tokens stopped it, never in a later call. (llguidance records that last EOS, so
a rollback counts it; the fake does not, which nothing relies on: the scheduler gives a grammar's EOS in a call of its
own, `advance_matcher`.) So a JSON document's EOS, allowed only once the document is complete, can be consumed together
with its last token but not after it. `fill` follows llguidance's draft rule: a mask at the row's index, then one after
each draft the grammar accepts (an EOS included), stopping at the first one it rejects or once the grammar has stopped,
and the matcher rolled back.

**llguidance's mask cache, as a check.** llguidance (through 1.9.1) keeps the last full mask a matcher computed in a
cache that `rollback` leaves and `deep_copy` copies, so a matcher that computed masks along drafts and rolled them back
can serve a later state of another branch the abandoned one's mask (tests/structured/test_masks_after_drafts.py). The
fake has no cache; instead each matcher remembers the state it computed a mask at for every token count, across
rollbacks and into its copies, and `words` raises `StaleMask` when it computes a mask at a token count where it earlier
computed one in another state: where llguidance's cache could serve the wrong mask (the fake's check is stricter, as if
every such count collided). So every engine run on the fake grammar checks that no mask is computed on a matcher at a
token count where it computed one on a branch the request did not take.

**Sparse masks** (for runner tests of the grammar-sparse head and the draft universe on tiny vocabularies):
`fake:<seed>:<lo>:<hi>:<one_in>:<universe>` (`spec(..., one_in, universe)`; both 0 is the grammar above). With
`one_in` > 0 a non-EOS token is allowed iff the same hash is 0 modulo `one_in` (about one token in `one_in`: a JSON
schema's grammar allows a handful of a large vocabulary's tokens at a position, on average), else by the two-thirds
rule; with `universe` > 0 only ids below it are (with the EOS ids, the grammar's universe: no mask allows a token
outside it). So that such a mask is never empty before `lo` (and a state that has not stopped always allows a non-EOS
token, as llguidance's do), a state whose rule allows no non-EOS token allows one fallback token instead: its rolling
hash modulo `universe` (or the vocabulary size), stepped up (modulo the same) past the EOS ids. The two-thirds grammar
keeps its rule bit for bit, without the fallback (a state there allows none of the n non-EOS tokens of a vocabulary
with probability 3^-n).

**Forced runs** (for tests of the forced prefix at admission and the EOS-free finish on tiny vocabularies):
`fake:<seed>:<lo>:<hi>:<one_in>:<universe>:<lead>:<tail>` (`spec(..., lead=, tail=)`). The first `lead` positions
(n < lead) and the `tail` before the end (hi − tail ≤ n < hi) are forced, as compact JSON's opening `{"` and first key
and its closing brace are: the mask allows one token, never an EOS (an accepting state's EOS included), a
deterministic id from the state's hash (stepped past the EOS ids, within `universe`). `compute_ff_tokens` returns the
run of forced positions from the matcher's state, as llguidance's fast-forward tokens (as on a compact JSON grammar,
where masks of popcount 1 and fast-forward tokens coincide before the closing brace), so a singleton that the sparse
rule's fallback makes is no fast-forward token: that one the scheduler may not force (`FakeGrammar.only`: the mask
allows one token).

**A lexer that fails** (for tests of a grammar the library cannot lex within its limits):
`fake:<seed>:<lo>:<hi>:<one_in>:<universe>:<lead>:<tail>:<fail>` (`spec(..., fail=)`). llguidance's lexer is shared by
every matcher of one compiled grammar (its Python `deep_copy` is a shallow clone) and its error is sticky (its state or
fuel limit). So each compile here has one `FakeLexer`, which fails at `|fail|` tokens or more: at a mask or a consume
there when `fail` > 0, as one mask's fuel runs out; at any use there when `fail` < 0 (`try_consume_tokens`,
`validate_tokens` and `compute_ff_tokens` too), as the state limit can be reached. The matcher whose call fails it
enters its error state (its mask then the EOS alone, `is_stopped` true), but for `compute_ff_tokens`, which walks a
copy. After that, as llguidance's error flag is a matcher's own, another matcher enters it only at its own call that
needs the failed lexer, and one that has stopped never does; what a call needs depends on the position, as llguidance's:
- at a forced position after the start (n > 0), the mask is the forced token, unflagged (llguidance's forced bytes
  return before its error check), `validate_tokens` and `compute_ff_tokens` take the forced tokens as they would, and
  `try_consume_tokens` and `consume_tokens` enter the error state;
- anywhere else, the start included, a mask or `consume_tokens` enters it, and `try_consume_tokens`,
  `validate_tokens` and `compute_ff_tokens` stop there without it.
The compiled grammar reads no error, and a rollback in the error state does nothing. A fresh compile of the text has a
lexer of its own. The error's first line is the library's ("lexer error: ..."); the lines after it name the matcher's
tokens, as llguidance's quote them. (llguidance also keeps serving a clone whose next masks need no new lexer state; the
fake fails them all.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from llm_mini_infer.grammar import GrammarError
from llm_mini_infer.runner.fake import HASH_BASE, MASK64, splitmix64_np

_U64 = np.uint64
_K = _U64(0x9E3779B97F4A7C15)


def spec(seed: int, lo: int, hi: int, one_in: int = 0, universe: int = 0, lead: int = 0, tail: int = 0,
         fail: int = 0) -> str:
    """The grammar text (module docstring): EOS allowed from `lo` tokens on and forced at `hi`; `one_in` and
    `universe` make sparse masks, `lead` and `tail` forced runs, `fail` a lexer that fails there."""
    if fail:
        return f"fake:{seed}:{lo}:{hi}:{one_in}:{universe}:{lead}:{tail}:{fail}"
    if lead or tail:
        return f"fake:{seed}:{lo}:{hi}:{one_in}:{universe}:{lead}:{tail}"
    if one_in or universe:
        return f"fake:{seed}:{lo}:{hi}:{one_in}:{universe}"
    return f"fake:{seed}:{lo}:{hi}"


class FakeLexer:
    """A compile's lexer, which its matchers share (module docstring, a lexer that fails): its error once failed."""

    __slots__ = ("error",)

    def __init__(self) -> None:
        self.error = ""


@dataclass(frozen=True)
class FakeCompiled:
    seed: int
    lo: int
    hi: int
    # Sparse masks (module docstring): a non-EOS token is allowed iff its hash % one_in == 0 (0: the two-thirds rule),
    # and only below `universe` (0: anywhere); either one set adds the fallback token
    one_in: int = 0
    universe: int = 0
    # Forced runs (module docstring): the first `lead` positions and the `tail` before `hi` allow one token
    lead: int = 0
    tail: int = 0
    # A lexer that fails (module docstring) at |fail| tokens (0: never; < 0: at any use); one per compile
    fail: int = 0
    lexer: FakeLexer | None = field(default=None, compare=False, repr=False)

    @property
    def sparse(self) -> bool:
        return bool(self.one_in or self.universe)

    def forced_at(self, n: int) -> bool:
        """Whether the state after n tokens (not stopped) is a forced position."""
        return n < self.lead or self.hi - self.tail <= n < self.hi


class StaleMask(AssertionError):
    """A matcher computed a mask at a token count where it had computed one on another branch (`FakeMatcher.words`)."""


class FakeMatcher:
    __slots__ = ("_g", "c", "err", "h", "hist", "masked", "n", "term")

    def __init__(self, g: FakeGrammar, c: FakeCompiled):
        self._g, self.c = g, c
        self.n, self.h, self.term, self.err = 0, 0, False, ""
        self.hist: list[tuple[int, int, bool]] = []
        self.masked: dict[int, tuple[int, bool]] = {}  # the states it computed masks at, by token count (`words`)

    def deep_copy(self) -> FakeMatcher:
        m = FakeMatcher(self._g, self.c)
        m.n, m.h, m.term, m.err, m.hist = self.n, self.h, self.term, self.err, list(self.hist)
        m.masked = dict(self.masked)
        return m

    def is_error(self) -> bool:
        return bool(self.err)

    def get_error(self) -> str:
        return self.err

    def is_stopped(self) -> bool:
        return bool(self.err) or self.term or self.n >= self.c.hi

    def _lexes(self, use: str) -> bool:
        """Whether the compile's lexer serves this state for `use` (module docstring, a lexer that fails): "mask",
        "consume", "try" (`try_consume_tokens`) or "read" (`validate_tokens`, `compute_ff_tokens`). A mask or a consume
        (any use when `fail` < 0) fails a healthy lexer at |fail| tokens or more, and the call that fails it fails its
        matcher; on a failed lexer, the position and the use decide. A stopped matcher needs no lexer."""
        lx, fail = self.c.lexer, self.c.fail
        if lx is None or self.is_stopped():
            return True
        if not lx.error:
            if self.n < abs(fail) or not (use in ("mask", "consume") or fail < 0):
                return True
            lx.error = "lexer error: too many expressions constructed" if fail > 0 else \
                f"lexer error: too many states: {-fail} >= {-fail}"
        elif self.n and self.c.forced_at(self.n):  # the forced bytes: served, but a consume needs the lexer
            if use in ("mask", "read"):
                return True
        elif use not in ("mask", "consume"):
            return False  # refused, without the error state
        self.err = f"{lx.error}\n<state>\nTokens: [{self.n} tokens, {self.h:016x}]"
        return False

    def allowed(self) -> np.ndarray:
        """bool [vocab]: the tokens this state allows: its mask (on a failed lexer, the EOS alone and the error)."""
        self._lexes("mask")
        return self._allowed()

    def _allowed(self) -> np.ndarray:
        g, c = self._g, self.c
        if not self.is_stopped() and c.forced_at(self.n):
            a = np.zeros(g.vocab_size, bool)
            a[self.forced_token()] = True
            return a
        if self.is_stopped():
            a = np.zeros(g.vocab_size, bool)
        else:
            with np.errstate(over="ignore"):
                x = splitmix64_np(_U64((self.h ^ c.seed) & MASK64) + g.ids * _K)
            a = x % _U64(c.one_in) == 0 if c.one_in else x % _U64(3) != 0
            if c.sparse:
                self._sparse(a)
        a[g.eos_arr] = self.is_stopped() or self.n >= c.lo
        return a

    def _sparse(self, a: np.ndarray) -> None:
        """Sparse masks (module docstring), in place: only ids below the universe, and the fallback token when the rule
        allows no non-EOS token."""
        g, c = self._g, self.c
        if c.universe:
            a[c.universe:] = False
        a[g.eos_arr] = False
        if not a.any():
            span = c.universe or g.vocab_size
            f = self.h % span
            while f in g.eos:  # compile() made sure the span holds a token that is not an EOS
                f = (f + 1) % span
            a[f] = True

    def forced_token(self) -> int:
        """The token a forced position allows (module docstring, forced runs): from the state's hash, within the
        universe, stepped past the EOS ids."""
        g, c = self._g, self.c
        span = c.universe or g.vocab_size
        f = int(splitmix64_np(np.asarray([(self.h ^ (c.seed * 3 + 1)) & MASK64], _U64))[0] % _U64(span))
        while f in g.eos:  # compile() made sure the span holds a token that is not an EOS
            f = (f + 1) % span
        return f

    def compute_ff_tokens(self) -> list[int]:
        """llguidance's fast-forward tokens: the run of forced positions from this state (module docstring)."""
        out: list[int] = []
        m = self.deep_copy()
        while not m.is_stopped() and m.c.forced_at(m.n) and m._lexes("read"):
            t = m.forced_token()
            m._step(t)
            out.append(t)
        return out

    def words(self) -> np.ndarray:
        """The mask as int32 words (bit t % 32 of word t // 32). As a check, it raises `StaleMask` where llguidance
        could serve a mask from an abandoned branch (module docstring): where this matcher, or the one it was copied
        from, computed a mask at the same token count in another state."""
        was = self.masked.setdefault(self.n, (self.h, self.term))
        if was != (self.h, self.term):
            raise StaleMask(f"a mask at {self.n} tokens on a branch other than the one its matcher computed a mask at "
                            f"before: llguidance (through 1.9.1) could serve that branch's mask here")
        g = self._g
        bits = np.zeros(g.words * 32, bool)
        bits[:g.vocab_size] = self.allowed()
        return np.packbits(bits, bitorder="little").view(np.int32)

    def consume_tokens(self, tokens: list[int]) -> bool:
        if tokens and self.is_stopped() and not self.err:  # llguidance's: nothing after the end, an EOS included
            self.err = f"token {tokens[0]} after the end ({self.n} tokens)"
        for t in tokens:
            if self.err or not self._lexes("consume"):
                return False
            if not (0 <= t < self._g.vocab_size) or not self._allowed()[t]:
                self.err = f"token {t} rejected after {self.n} tokens"
                return False
            if self.is_stopped():  # an EOS (all a stopped state allows) in the call that stopped it: not recorded
                continue
            self._step(t)
        return True

    def _step(self, t: int) -> None:
        self.hist.append((self.n, self.h, self.term))
        self.term = self.term or t in self._g.eos
        self.n += 1
        self.h = (self.h * HASH_BASE + t + 1) & MASK64

    def try_consume_tokens(self, tokens: list[int]) -> int:
        """llguidance's: consume the tokens up to the first one the grammar rejects, or until it has stopped (no error
        state); their count."""
        n = 0
        for t in tokens:
            if self.is_stopped() or not self._lexes("try") or not (0 <= t < self._g.vocab_size) or \
                    not self._allowed()[t]:
                break
            self._step(t)
            n += 1
        return n

    def validate_tokens(self, tokens: list[int]) -> int:
        """llguidance's: how many of the tokens the grammar would take in a row, up to and with an EOS (none once it
        has stopped), without advancing."""
        if self.is_stopped():
            return 0
        n = taken = 0
        for t in tokens:
            if not self._lexes("read") or not (0 <= t < self._g.vocab_size) or not self._allowed()[t]:
                break
            taken += 1
            if t in self._g.eos:
                break
            self._step(t)
            n += 1
        if n:  # back where it was, also when the call failed the lexer (then a rollback does nothing)
            self.n, self.h, self.term = self.hist[-n]
            del self.hist[-n:]
        return taken

    def rollback(self, k: int) -> bool:
        if self.err:  # llguidance's: nothing in the error state
            return False
        for _ in range(k):
            self.n, self.h, self.term = self.hist.pop()
        return True


class FakeGrammar:
    """The backend (`grammar.engine.Backend`)."""

    name = "fake"

    def __init__(self, vocab_size: int, eos: Sequence[int]):
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        self.eos = tuple(eos)
        self.eos_arr = np.asarray(self.eos, np.int64)
        self.ids = np.arange(vocab_size, dtype=_U64)

    def compile(self, text: str) -> FakeCompiled:
        parts = text.split(":")
        try:
            if parts[0] != "fake" or len(parts) not in (4, 6, 8, 9):
                raise ValueError
            seed, lo, hi = (int(x) for x in parts[1:4])
            one_in, universe = (int(x) for x in parts[4:6]) if len(parts) >= 6 else (0, 0)
            lead, tail = (int(x) for x in parts[6:8]) if len(parts) >= 8 else (0, 0)
            fail = int(parts[8]) if len(parts) == 9 else 0
        except ValueError:
            raise GrammarError(f"not a fake grammar: {text[:40]!r}") from None
        if not 0 <= lo <= hi:
            raise GrammarError(f"fake grammar: need 0 <= lo <= hi, got {lo}, {hi}")
        if one_in < 0 or not 0 <= universe <= self.vocab_size:
            raise GrammarError(f"fake grammar: need one_in >= 0 and 0 <= universe <= {self.vocab_size}, got {one_in}, "
                               f"{universe}")
        if lead < 0 or not 0 <= tail <= hi:
            raise GrammarError(f"fake grammar: need lead >= 0 and 0 <= tail <= hi, got {lead}, {tail}")
        span = universe or self.vocab_size
        if (one_in or universe or lead or tail) and len({t for t in self.eos if t < span}) >= span:
            raise GrammarError(f"fake grammar: no token below {span} but EOS ids for a fallback or forced token")
        return FakeCompiled(seed, lo, hi, one_in, universe, lead, tail, fail, FakeLexer() if fail else None)

    def instance(self, compiled: FakeCompiled) -> FakeMatcher:
        return FakeMatcher(self, compiled)

    def only(self, m: FakeMatcher, token: int, own: bool = False) -> bool:  # `own`: no state shared either way
        a = m.allowed()
        return 0 <= token < self.vocab_size and bool(a[token]) and int(a.sum()) == 1

    def fill(self, singles: list[tuple[FakeMatcher, int]], drafts: list[tuple[FakeMatcher, int, list[int]]],
             buf: np.ndarray) -> None:
        for m, i in singles:
            buf[i] = m.words()
        for m, i, ds in drafts:
            if not ds:
                raise ValueError("Draft tokens must not be empty")  # as llguidance's
            buf[i] = m.words()
            k = 0
            for t in ds:
                if m.is_stopped() or not (0 <= t < self.vocab_size) or not m._allowed()[t] or \
                        not m.consume_tokens([t]):  # a failed lexer: the rows after it untouched, as llguidance's
                    break
                k += 1
                buf[i + k] = m.words()
            m.rollback(k)
