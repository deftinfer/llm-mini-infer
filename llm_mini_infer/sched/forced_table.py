"""Draft overrides at the grammar's forced positions (`dev.speculative.draft_overrides`; architecture.md, "Speculative
decoding"): the host's table.

Under structured output a position where the grammar's mask allows exactly one token is forced: the target's sample
there can only be that token, so a draft of anything else is rejected. The host already fills every mask a verify step
reads (`Scheduler.fill_masks`), so it learns, per grammar, "after these `CONTEXT` reply tokens the mask allowed exactly
one token, this one, every time". The device then writes that token over a draft whose context hits a live key, inside
the draft chain (`runner.cuda.overrides`). Verification is unchanged: a wrong override costs acceptance, never a token.

- **Keys.** A key is the grammar (`grammar_id`, a hash of its text, since grammars compile again into new objects
  after an eviction, and of the request's `cache_salt`, so that two salts never share a key) and the `CONTEXT` reply
  tokens before the position, padded with `START` before the reply's first token (the prompt is not part of it).
  `hashes` folds them into one int64 with the same arithmetic as the device (int64 wraparound, an arithmetic shift for
  the slot), so the host and the device agree bit for bit.
- **Live and dead.** A key is live once it was seen at a forced position, while every sighting was forced with the same
  token; a sighting at a mask with a choice (more than one token, or the EOS alone: a grammar's end) or with another
  token kills it, and a dead key never revives while it is remembered. Key 0 (an empty slot's) is never learned. Only
  the masks verification read teach: those before each committed token (`observe`).
- **The device table** holds the live keys in `CAPACITY` slots of (key, token), open addressing over `PROBES`
  consecutive slots from the key's base slot; slot 0 is never used (a gated row probes it, `runner.cuda.overrides`),
  and an empty slot is (0, −1). A live key whose probe slots are all taken is not learned (`full` counts each such
  refusal; logged once, at INFO: it costs some acceptance, no reply) but remembered with its token (`refused`, as many
  as dead keys), so a later sighting with another token kills it; it is tried again at its next sighting. Dead keys are
  remembered up to `MAX_DEAD`, the oldest forgotten first (`forgotten`; refused keys past the same bound are dropped
  uncounted): a forgotten key can be learned again, which costs acceptance at worst.
- **Ageing.** Each slot keeps the step its key was last seen (learned, or sighted forced with its token; the clock is
  the scheduler's step id). A key that finds its probe slots all taken takes the slot of the stalest of their keys if
  that key has gone unseen for at least `AGE` steps and is not sighted in the same step, while fewer than a step's
  install of changes wait (`aged`); the aged key moves to `refused` with its token, under its rules: not buried, so a
  later forced sighting with its token learns it again and a contradiction buries it. Nothing ages while a key finds a
  free slot, so a server whose live keys fit is unchanged; one that sees many grammars (or many salts) keeps
  learning.
- **Changes** reach the device as (slot, key, token) rows (`deltas`): one row per changed slot, its last state (a key
  learned and killed in one step leaves only the clear), clears first, at most a cap per step; the rest wait for the
  next install."""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict

import numpy as np

log = logging.getLogger(__name__)

CONTEXT = 4  # reply tokens of a key
START = -1  # pads a context before the reply's first token
CAPACITY = 8192  # the device table's slots (a power of two; slot 0 unused)
PROBES = 4  # consecutive slots a key may occupy, from its base slot
SHIFT = 40  # the base slot is the hash's bits from SHIFT up
MAX_DELTAS = 256  # table changes one step installs (the rest wait)
MAX_DEAD = 1 << 16  # dead keys remembered
AGE = 1024  # steps a live key may go unseen before a key with no free probe slot may take its slot (0: never)
EMPTY = -1  # an empty slot's token


def _i64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >> 63 else x


MUL = _i64(0x9E3779B97F4A7C15)  # an odd 64-bit multiplier
TOK_OFF = 2  # a token's term is t + 2 (START: 1)


def powers(n: int = CONTEXT) -> tuple[np.ndarray, int]:
    """A key's hash is gid · MUL^(n+1) + Σ (t_i + TOK_OFF) · MUL^(n−i) mod 2^64 (Horner's sum over the n tokens, then
    one more multiply, so that the last token reaches the high bits the slot is taken from): the tokens' multipliers
    (int64 [n]) and the grammar's."""
    return (np.array([_i64(pow(MUL, n - i, 1 << 64)) for i in range(n)], np.int64),
            _i64(pow(MUL, n + 1, 1 << 64)))


def grammar_id(text: str, salt: str | None = None) -> int:
    """The grammar's id in the keys, never 0 (0: no override): 64 bits of BLAKE2b over its text alone for a request
    without a `cache_salt`, else over the salt's length, the salt and the text under a personalization of its own, so
    that two salts never share an id, nor a salt the unsalted id, and `""` is a salt of its own (as in the prefix
    cache's namespaces)."""
    if salt is None:
        d = hashlib.blake2b(text.encode(), digest_size=8).digest()
    else:
        b = salt.encode()
        d = hashlib.blake2b(len(b).to_bytes(8, "little") + b + text.encode(), digest_size=8,
                            person=b"cache_salt").digest()
    return int.from_bytes(d, "little", signed=True) or 1


def hashes(ctx: np.ndarray, gid: np.ndarray | int) -> np.ndarray:
    """int64 [m]: the keys of contexts `ctx` (int64 [m, n], START before a reply's start; n = CONTEXT in the engine)
    under grammars `gid` (int64 [m] or one), with int64 wraparound (array arithmetic: numpy wraps silently, as the
    device does)."""
    ctx = np.asarray(ctx, np.int64)
    pw, gm = powers(ctx.shape[1])
    return np.asarray(gid, np.int64) * np.int64(gm) + ((ctx + TOK_OFF) * pw).sum(axis=1, dtype=np.int64)


def base_slot(h: np.ndarray | int, capacity: int = CAPACITY) -> np.ndarray | int:
    """A key's first probe slot (the device's: an arithmetic shift, then the low bits)."""
    return (np.asarray(h, np.int64) if isinstance(h, np.ndarray) else h) >> SHIFT & (capacity - 1)


class ForcedTable:
    """The host's table (module docstring): `observe` learns from committed tokens at the masks before them, `deltas`
    hands the device its changes. Counters are cumulative: `learned` keys made live, `killed` live keys killed, `full`
    refusals of a live key for lack of a probe slot (events: a key refused at each of its sightings counts each),
    `aged` live keys whose slot went to a new key after `age` steps unseen (0: never), `forgotten` dead keys
    forgotten."""

    def __init__(self, capacity: int = CAPACITY, max_dead: int = MAX_DEAD, age: int = AGE):
        if capacity & (capacity - 1) or capacity < 2 * PROBES:
            raise ValueError(f"capacity {capacity}: a power of two of at least {2 * PROBES}")
        self.capacity, self.max_dead, self.age = capacity, max_dead, age
        self.live: dict[int, tuple[int, int]] = {}  # key -> (token, slot)
        # the dead keys, and the live ones refused a probe slot or aged out (key -> its token), each up to max_dead in
        # insertion order, the oldest forgotten first: an OrderedDict pops its first entry in constant time, where a
        # dict finds it by scanning past the entries deleted since it last resized
        self.dead: OrderedDict[int, None] = OrderedDict()
        self.refused: OrderedDict[int, int] = OrderedDict()
        # per slot, as the device will hold them: its key (0: empty), and the step that key was last seen (learned,
        # or sighted forced with its token); lists, since the probes read them one element at a time
        self.keys = [0] * capacity
        self.seen = [0] * capacity
        self.pending: dict[int, tuple[int, int]] = {}  # slot -> (key, token): changes not yet installed
        self.learned = self.killed = self.full = self.forgotten = self.aged = 0
        self._step, self._call, self._in_call = 0, (), None  # the observe in progress: its step and keys

    def observe(self, h: np.ndarray, tok: np.ndarray, forced: np.ndarray, step: int) -> None:
        """Positions in order: key `h`, the committed token `tok`, and whether its mask allowed that token alone; all
        at step `step` (the scheduler's step id: the ageing's clock, never decreasing), one call a step (`Scheduler`
        learns a step's rows together), so that the ageing spares every key the step sights."""
        live, dead, refused, seen = self.live, self.dead, self.refused, self.seen
        hl = h.tolist()
        self._step, self._call, self._in_call = step, hl, None
        for k, t, f in zip(hl, tok.tolist(), forced.tolist()):
            if k in dead or not k:  # key 0 is an empty slot's: never learned (the device never hits it either)
                continue
            cur = live.get(k)
            if f:
                if cur is None:
                    if refused.get(k, t) != t:
                        del refused[k]
                        self._bury(k)
                    else:
                        self._learn(k, t)
                elif cur[0] != t:
                    self._kill(k)
                else:
                    seen[cur[1]] = step
            elif cur is not None:
                self._kill(k)
            else:
                refused.pop(k, None)
                self._bury(k)
        self._call, self._in_call = (), None

    def _learn(self, k: int, t: int) -> None:
        m, keys = self.capacity - 1, self.keys
        base = k >> SHIFT & m  # `base_slot` (Python's shift is arithmetic too)
        for p in range(PROBES):
            s = (base + p) & m
            if s and not keys[s]:
                return self._take(s, k, t)
        v = self._stalest(base)
        if v:  # every probe slot taken: the stalest key's, unseen for `age` steps, takes the new key (`aged`)
            old = keys[v]
            tok = self.live.pop(old)[0]
            self.aged += 1
            self._take(v, k, t)
            self.refused[old] = tok  # under refused's rules: not buried, not counted as killed
            self._bound_refused()
            return
        if not self.full:
            log.info("draft overrides: the forced-token table refused a live key: its probe slots are taken and none "
                     "could age (keys age after %d steps unseen, 0: never; not while a step's changes wait) (%d slots, "
                     "%d live keys; logged once)", self.age, m + 1, len(self.live))
        self.full += 1
        self.refused[k] = t
        self._bound_refused()

    def _stalest(self, base: int) -> int:
        """The probe slot (from `base`) whose key the new one may take: the one seen longest ago, at least `age` steps
        before this step and not among this step's keys (the first probe on a tie); none (0) with ageing off or while
        a step's install of changes waits (`MAX_DELTAS`: ageing never builds a backlog)."""
        if not self.age or len(self.pending) >= MAX_DELTAS:
            return 0
        m, seen, keys, v, lim = self.capacity - 1, self.seen, self.keys, 0, self._step - self.age
        for p in range(PROBES):
            s = (base + p) & m
            if s and seen[s] <= lim and (not v or seen[s] < seen[v]):
                if self._in_call is None:
                    self._in_call = set(self._call)
                if keys[s] not in self._in_call:
                    v = s
        return v

    def _take(self, s: int, k: int, t: int) -> None:
        self.keys[s], self.seen[s] = k, self._step
        self.pending[s] = (k, t)
        self.live[k] = (t, s)
        self.refused.pop(k, None)
        self.learned += 1

    def _bound_refused(self) -> None:
        if len(self.refused) > self.max_dead:
            self.refused.popitem(last=False)

    def _kill(self, k: int) -> None:
        _, s = self.live.pop(k)
        self.keys[s] = 0
        self.pending[s] = (0, EMPTY)
        self.killed += 1
        self._bury(k)

    def _bury(self, k: int) -> None:
        self.dead[k] = None
        if len(self.dead) > self.max_dead:
            self.dead.popitem(last=False)
            self.forgotten += 1

    def deltas(self, cap: int = MAX_DELTAS) -> np.ndarray:
        """int64 [m, 3] (slot, key, token), m <= cap: the oldest pending changes, clears first; taken off the pending
        set."""
        if not self.pending:
            return np.zeros((0, 3), np.int64)
        order = sorted(self.pending, key=lambda s: self.pending[s][0] != 0)[:cap]
        return np.array([(s, *self.pending.pop(s)) for s in order], np.int64)

    def lookup(self, h: np.ndarray) -> np.ndarray:
        """int64 [m]: the live token of each key, −1 where none (the device's answer once every change is installed;
        tests)."""
        return np.array([self.live.get(k, (EMPTY,))[0] for k in np.asarray(h, np.int64).tolist()], np.int64)
