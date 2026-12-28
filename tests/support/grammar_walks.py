"""Random documents of a grammar on llguidance (`grammar.engine.LLGuidance`), for the tests that compare what a grammar
forces with what the model's tokenizer writes."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from llm_mini_infer.grammar.engine import LLGuidance, words

FREE, DEAD = 24, 400  # a walk's random tokens at most, and the tokens after which it gives up


def rank(b: bytes) -> int:
    """How soon a document ends with a token of these bytes: what a walk past its random part takes first."""
    if not b.strip(b"}]"):
        return 6
    if not b.strip(b'"}]'):
        return 5
    if b[:1] in (b",", b":", b"@", b"."):  # past a number, or a part of an address
        return 4
    if b[:1].isdigit() or b[:1] in (b"t", b"f", b"n"):
        return 3
    if b[:1] == b'"':
        return 2
    return 0 if b[:1] in (b"{", b"[", b"\\") else 1


class Walks:
    """Random walks through a grammar's masks. `tok` is the model's tokenizer itself (the `tokenizers` library's). A set
    of tokens is a mask's words, so that a step costs little beside its mask."""

    def __init__(self, be: LLGuidance, tokenizer_json: Path):
        from tokenizers import Tokenizer

        self.be, self.tok = be, Tokenizer.from_file(str(tokenizer_json))
        self.bytes = [be.tokenizer.decode_bytes([i]) for i in range(be.vocab_size)]
        first, ranks = np.asarray([b[0] if b else 0 for b in self.bytes]), np.asarray([rank(b) for b in self.bytes])
        self.first = [self.packed(first == b) for b in range(256)]
        self.ranks = [self.packed(ranks == k) for k in range(ranks.max(), -1, -1)]
        self.eos = self.packed(np.isin(np.arange(be.vocab_size), be.eos))
        self.closers = [self.packed(np.asarray([x == b for x in self.bytes])) for b in (b"}", b"]")]
        self.buf = np.zeros((1, words(be.vocab_size)), np.int32)

    def packed(self, tokens: np.ndarray) -> np.ndarray:
        """A set of tokens, a bool for each, as a mask's words."""
        out = np.zeros(words(self.be.vocab_size) * 32, bool)
        out[:len(tokens)] = tokens
        return np.packbits(out, bitorder="little").view(np.uint32)

    def written(self, text: bytes) -> list[int]:
        """The model's own tokens of a text."""
        return self.tok.encode(text.decode(), add_special_tokens=False).ids

    def allowed(self, m: Any) -> np.ndarray:
        """The mask at a matcher's state."""
        self.be.fill([(m, 0)], [], self.buf)
        assert not m.is_error(), m.get_error()
        return self.buf[0].view(np.uint32).copy()

    def after(self, compiled: Any, tokens: Sequence[int]) -> np.ndarray:
        """The ids allowed after `tokens`."""
        m = self.be.instance(compiled)
        assert m.consume_tokens(list(tokens)), tokens
        return np.flatnonzero(np.unpackbits(self.allowed(m).view(np.uint8), bitorder="little"))

    def pick(self, mask: np.ndarray, r: random.Random) -> int:
        """A random token of a mask."""
        upto = np.cumsum(np.bitwise_count(mask))
        k = r.randrange(int(upto[-1]))
        i = int(np.searchsorted(upto, k, "right"))
        return 32 * i + [b for b in range(32) if int(mask[i]) >> b & 1][k - int(upto[i - 1] if i else 0)]

    def document(self, compiled: Any, r: random.Random, start: Sequence[int] = ()) -> bytes | None:
        """The text of a whole document that starts with the tokens `start`: up to `FREE` random tokens, half of them
        drawn by their first byte (else a string's thousands hide the rest), then those that end it soonest; tokens the
        grammar forces are taken as they come. None if it did not end, or if a forced token is refused (llguidance
        forces the composed form of a character that a schema writes as two)."""
        close = self.written(b'"')
        m, out = self.be.instance(compiled), list(start)
        assert m.consume_tokens(out), out
        free = r.randint(0, FREE)
        for n in range(DEAD):
            if m.is_stopped():
                return self.be.tokenizer.decode_bytes(out)
            if forced := m.compute_ff_tokens():
                if m.try_consume_tokens(forced) < len(forced):
                    return None
                out += forced
                continue
            mask = self.allowed(m)
            rest = mask & ~self.eos
            if (mask & self.eos).any() and (n >= free or r.random() < 0.3 or not rest.any()):
                return self.be.tokenizer.decode_bytes(out)
            if n >= free and all((rest & c).any() for c in self.closers):  # both only inside a string: its end
                if taken := m.try_consume_tokens(close):
                    out += close[:taken]
                    continue
            elif n >= free and r.random() < 0.8:  # not always: a date's fraction takes digits without an end
                rest = next(x for k in self.ranks if (x := rest & k).any())
            elif n >= free or r.random() < 0.5:
                rest = next(x for b in r.sample(range(256), 256) if (x := rest & self.first[b]).any())
            out.append(self.pick(rest, r))
            assert m.consume_tokens(out[-1:]), out
        return None
