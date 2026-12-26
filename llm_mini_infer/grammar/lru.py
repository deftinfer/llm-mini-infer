"""The entries of a grammar cache, bounded by their number and by the bytes they hold (`GrammarSpecs`, `Grammars`)."""

from __future__ import annotations

import contextlib
import sys
from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from typing import Any

import msgspec

_enc = msgspec.json.Encoder()


class Lru(MutableMapping):
    """Entries, least recently used first: at most `entries`, which hold at most `limit` bytes. The newest stays
    whatever it holds. `put` adds one with its size, `renew` makes one the newest, and a lookup changes nothing.
    Whichever way an entry leaves, `size` falls by what `put` was given for it."""

    def __init__(self, entries: int, limit: int):
        self.entries, self.limit = entries, limit
        self.size = 0
        self._data: OrderedDict[Any, tuple[Any, int]] = OrderedDict()

    def put(self, key: Any, value: Any, size: int) -> list[Any]:
        """`value` as the newest entry, in place of one under the same key. Returns the keys that had to leave."""
        self.pop(key, None)
        self._data[key] = value, size
        self.size += size
        left = []
        while len(self) > 1 and (len(self) > self.entries or self.size > self.limit):
            left.append(next(iter(self)))
            del self[left[-1]]
        return left

    def renew(self, key: Any) -> None:
        self._data.move_to_end(key)

    def __getitem__(self, key: Any) -> Any:
        return self._data[key][0]

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError("an entry needs its size: `put`")

    def __delitem__(self, key: Any) -> None:
        self.size -= self._data.pop(key)[1]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def held(text: str) -> int:
    """The bytes a text holds as long as it is kept: each character as wide as its widest one, and for a text that is
    not ASCII its UTF-8 form too, which Python keeps with it once msgspec or llguidance has read it. msgspec reads it
    here, so that the size does not grow later."""
    if not text.isascii():
        with contextlib.suppress(UnicodeEncodeError):  # a lone surrogate has no UTF-8 form
            _enc.encode(text)
    return sys.getsizeof(text)
