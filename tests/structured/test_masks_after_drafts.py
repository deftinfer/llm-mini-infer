"""Every mask verification reads after a rejected draft is the mask a fresh matcher computes at the same tokens.

llguidance (read from its source: `parser/src/earley/parser.rs`) keeps the last full mask a matcher computed in a
one-entry cache, keyed by the lexer's state, the Earley row's index and one flag; `deep_copy` copies the entry, and
before 1.10 `rollback` left it. Under MTP the backend writes a row's masks along its drafts and rolls them back
(`LLGuidance.fill`), and the target may then reject a draft the grammar took: another branch can reach the same row
index and lexer state with other rows behind it, where the abandoned branch's mask is wrong. A wrongly allowed token
fails its request when sampled (`_advance_grammars`), and a wrongly refused one changes its reply silently.
`fill_masks` walks the drafts on a matcher it sets aside; the pinned llguidance clears the entry on a rollback too
(`test_llguidance_keeps_no_mask_across_rollback`).

The oracle is always a matcher of the same grammar fed the same tokens from the start, never a copy of the matcher
under test (which would carry its cache). Both checks drive the scheduler as a step does: `fill_masks` over a plan of
verify rows, then `_advance_grammars` over the tokens each row delivered (the drafts verification accepted and the
target's own), with the next step's drafts in place for its `end_drafts`:
- two cases by hand on Gemma 4's tokenizer, each a mask that differed from the fresh one before the fix
  (`test_two_cases_by_hand`);
- random walks (`test_random_walks`): requests on JSON schemas, compact and with any whitespace, and on two Lark
  grammars, over Gemma 4's and Qwen3.8's tokenizers; each step's draft count from 1 to 7; the target's tokens a random
  walk along fresh masks, its drafts following it for a while and then wandering, sometimes onto tokens the grammar
  refuses or an EOS. At these seeds, before the fix, 8 masks of 84,500 differed from the fresh ones, in each
  tokenizer and either whitespace.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import pytest

from llm_mini_infer import synthetic
from llm_mini_infer.engine.messages import AddRequest
from llm_mini_infer.grammar.engine import Grammars, words
from llm_mini_infer.grammar.spec import json_schema_grammar
from llm_mini_infer.runner.fake import unpack_mask
from llm_mini_infer.sched.scheduler import Inflight, Req, Scheduler

from ..support.catalog_schema import PATH as CATALOG_SCHEMA
from ..support.fixtures import QWEN
from ..support.paths import MODELS_DIR

GEMMA = MODELS_DIR / "gemma-4-31b-it"
KMAX = 7

# JSON schemas whose masks differ by the key or the branch a value took: optional keys of different value types, a
# nested object and list, a list of anyOf items, the catalog and the scene workload's (lists of enum strings or null)
SCHEMAS: dict[str, dict] = {
    "optional-keys": {"type": "object", "additionalProperties": False, "properties": {
        "a": {"type": "integer"}, "b": {"type": "string", "maxLength": 6}, "c": {"type": "boolean"},
        "d": {"enum": ["red", "green", "blue"]}, "e": {"type": "integer"},
        "f": {"type": "string", "pattern": "^[a-c]{1,3}$"}}},
    "nested": {"type": "object", "additionalProperties": False, "required": ["kind"], "properties": {
        "kind": {"enum": ["x", "y"]}, "p": {"type": "object", "additionalProperties": False, "properties": {
            "q": {"type": "integer"}, "r": {"type": "array", "items": {"type": "integer"}, "maxItems": 3}}},
        "s": {"type": "array", "items": {"type": "object", "additionalProperties": False, "properties": {
            "t": {"type": "string", "maxLength": 4}, "u": {"type": "integer"}}}, "maxItems": 2}}},
    "anyof": {"type": "array", "maxItems": 3, "items": {"anyOf": [
        {"type": "object", "additionalProperties": False, "required": ["n"], "properties": {"n": {"type": "integer"}}},
        {"type": "object", "additionalProperties": False, "required": ["m"],
         "properties": {"m": {"type": "string", "maxLength": 5}}},
        {"type": "integer"}, {"enum": ["aa", "ab", "b"]}]}},
    "catalog": json.loads(CATALOG_SCHEMA.read_text()),
    "scene": synthetic.scene_schema(),
}
LARK = {  # a grammar that accepts while it may go on (an EOS among the drafts the grammar takes), and two branches
    "lark-words": '%llguidance {}\nstart: (pair ";")* pair\npair: "cat" num "!" | "dog" num "?" | "cow" word "."\n'
                  'num: /[0-9]{1,4}/\nword: /[a-z]{1,5}/',
    "lark-branch": '%llguidance {}\nstart: branch\nbranch: "a" middle "b" | "x" middle "c"\nmiddle: /[0-9]+/',
}


class Backend:
    """A tokenizer's llguidance backend, with what the walks need: its grammars, one mask at a time, and each token's
    length in bytes."""

    def __init__(self, g: Grammars):
        self.g, self.eos = g, g.eos
        self.vocab = g.backend.vocab_size
        self.words = words(self.vocab)
        tok = g.backend.tokenizer
        self.tokens = tok.vocab_size
        self.nbytes = np.zeros(self.vocab, np.int64)
        self.nbytes[:self.tokens] = [len(tok.decode_bytes([i])) for i in range(self.tokens)]
        self._one = np.zeros((1, self.words), np.int32)

    def mask(self, m: Any) -> np.ndarray:
        self.g.backend.fill([(m, 0)], [], self._one)
        return self._one[0].copy()

    def fresh(self, compiled: Any, hist: list[int]) -> Any:
        """A new matcher of the grammar, fed `hist` from the start: the oracle's."""
        m = self.g.matcher(compiled)
        assert not hist or m.consume_tokens(hist), "a fresh matcher refused tokens it allowed"
        return m

    def ids(self, s: str) -> int:
        ids = self.g.backend.tokenizer.tokenize_bytes(s.encode())
        assert len(ids) == 1, (s, ids)
        return ids[0]

    def text(self, ids: list[int]) -> str:
        return self.g.backend.tokenizer.decode_bytes(ids).decode("utf-8", "replace")


def fresh_masks(be: Backend, compiled: Any, hist: list[int], d: list[int]) -> list[np.ndarray]:
    """The masks verification reads along drafts `d` after `hist`, from a fresh matcher: the mask there, then one
    after each draft while every draft so far is one the grammar takes, not an EOS, before the grammar stops."""
    f = be.fresh(compiled, hist)
    out = [be.mask(f)]
    for t in d:
        if t in be.eos or f.is_stopped() or not unpack_mask(out[-1], be.vocab)[t]:
            break
        assert f.consume_tokens([t])
        out.append(be.mask(f))
    return out


class Plan:
    """`fill_masks` and `_advance_grammars` over hand-set rows, one step after another (`test_fill_masks.Rig`'s
    set-up): each slot holds a request whose matcher the scheduler advances. A row verifies drafts (MTP), or has none
    (a prefill's final chunk: one mask)."""

    def __init__(self, be: Backend, slots: int):
        self.be = be
        self.sched = Scheduler(max_num_seqs=slots, max_num_batched_tokens=1024, max_model_len=1024, page_size=16,
                               num_pages=64, num_state_slots=slots + 1, eos_token_ids=tuple(sorted(be.eos)),
                               mtp_k=KMAX, grammars=be.g)

    def admit(self, slot: int, matcher: Any) -> None:
        msg = AddRequest(rid=slot, prompt=np.zeros(4, np.int32), max_tokens=64, temperature=0.0, top_p=1.0, top_k=0,
                         min_p=0.0, seed=slot, stop_token_ids=[], ignore_eos=False)
        req = Req(msg, slot, slot, 1024)
        req.matcher = matcher
        self.sched.slot_req[slot], self.sched.aid[slot] = req, 1000 + slot

    def fill(self, rows: dict[int, list[int] | None], k: int) -> dict[int, np.ndarray]:
        """One plan's masks: `rows`, each slot's drafts (k of them) or None (one mask); returns each slot's masks."""
        slots = np.asarray(list(rows), np.int64)
        device = np.asarray([d is not None for d in rows.values()])
        for s, d in rows.items():
            if d is not None:
                assert len(d) == k
                self.sched.drafts[s, :k] = d
        inf = Inflight(step_id=1, slots=slots, aids=1000 + slots, sample=np.ones(len(slots), bool), device=device,
                       n_tokens=0, masked=np.arange(len(slots)), v=k)
        width = [1 + k if dv else 1 for dv in device]
        buf = np.zeros((sum(width), self.be.words), np.int32)
        assert self.sched.fill_masks(inf, buf) == len(buf)
        off = np.cumsum([0, *width])
        return {s: buf[off[i]:off[i + 1]] for i, s in enumerate(rows)}

    def deliver(self, toks: dict[int, list[int]], drafts: dict[int, list[int]]) -> Counter:
        """A step's tokens, each slot's, through `_advance_grammars` as `process` passes them, with the drafts the step
        made (the next step's: its `end_drafts` reads them) in place. Where `fill_masks` set the matcher that walked a
        row's drafts aside, the request gets it back exactly when it took every draft that matcher walked, and keeps the
        copy otherwise; returns how many of each."""
        aside = {s: getattr(self.sched.slot_req[s], "aside", None) for s in toks}  # (none before the fix)
        for s, d in drafts.items():
            self.sched.drafts[s] = -1
            self.sched.drafts[s, :len(d)] = d
        s = np.asarray(list(toks), np.int64)
        n_new = np.asarray([len(t) for t in toks.values()], np.int64)
        tok = np.asarray([x for t in toks.values() for x in t], np.int32)
        finish = np.zeros(len(s), np.uint8)
        self.sched._advance_grammars(s, np.arange(len(s)), tok, n_new, finish)
        assert not finish.any(), "a grammar refused a token a fresh matcher took"
        out: Counter = Counter()
        for slot, a in aside.items():
            if a is not None:
                copy, walked, d = a
                took = toks[slot][:len(d)] == d
                assert self.matcher(slot) is (walked if took else copy), (took, d, toks[slot])
                out["walked back" if took else "copy kept"] += 1
        return out

    def matcher(self, slot: int) -> Any:
        return self.sched.slot_req[slot].matcher


@pytest.fixture(scope="module")
def gemma() -> Backend:
    if not (GEMMA / "tokenizer.json").exists():
        pytest.skip("tests/.fixtures/models/gemma-4-31b-it is absent: uv run tests/scripts/fetch_fixtures.py")
    from llm_mini_infer.grammar.engine import LLGuidance

    return Backend(Grammars(LLGuidance(GEMMA / "tokenizer.json", 262144, "<eos>")))


@pytest.fixture(scope="module")
def qwen() -> Backend:
    if not (QWEN / "tokenizer.json").exists():
        pytest.skip("tests/.fixtures/models/qwen3.8-27b is absent: uv run tests/scripts/fetch_fixtures.py")
    from llm_mini_infer.grammar.engine import LLGuidance

    return Backend(Grammars(LLGuidance(QWEN / "tokenizer.json", 248320, "<|im_end|>")))


# -- two cases by hand -------------------------------------------------------------------------------------------------


CASES = {  # (schema, compact, the tokens before, the first drafts, the target's tokens, the next drafts, the row)
    # after `{"` the drafts `d"` (an enum's key), the target's `e` (an integer's): the mask at `{"e"` allowed `:"` and
    # refused `:-`
    "optional keys, any whitespace": (
        {"type": "object", "additionalProperties": False,
         "properties": {"d": {"enum": ["red"]}, "e": {"type": "integer"}}},
        False, ['{"'], ["d", '"'], ["e"], ['"'], 1),
    # a list of enum strings or null, compact: after the drafts `["found"`, the target's `n`: the mask at
    # `{"entries":[{"l":null}` allowed `,"` and `]},` and refused `,{`
    "a list or null, compact": (
        {"type": "object", "additionalProperties": False, "required": ["entries"], "properties": {
            "entries": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["l"], "properties": {
                    "l": {"anyOf": [{"type": "array", "items": {"enum": ["found"]}}, {"type": "null"}]}}}}}},
        True, ['{"', "entries", '":[', '{"', "l", '":'], ['["', "found", '"'], ["n"], ["ull", "}"], 2),
}


@pytest.mark.parametrize("case", list(CASES))
def test_two_cases_by_hand(gemma, case) -> None:
    schema, compact, before, drafts1, took, drafts2, row = CASES[case]
    be = gemma
    compiled = be.g.compile(json_schema_grammar(schema, "guidance", compact))
    plan = Plan(be, 2)
    m = be.g.matcher(compiled)
    hist = [be.ids(s) for s in before]
    assert m.consume_tokens(hist)
    plan.admit(1, m)
    d1 = [be.ids(s) for s in drafts1]
    assert m.validate_tokens(d1) == len(d1)  # the grammar takes every draft: a mask after each, then a rollback
    plan.fill({1: d1}, len(d1))
    t = [be.ids(s) for s in took]
    d2 = [be.ids(s) for s in drafts2]
    plan.deliver({1: t}, {1: d2})  # the target rejected the first draft and gave its own
    hist += t
    got = plan.fill({1: d2}, len(d2))[1]
    want = fresh_masks(be, compiled, hist, d2)
    assert len(want) > row
    for i in range(row + 1):
        assert np.array_equal(got[i], want[i]), \
            f"the mask at {be.text(hist + d2[:i])!r} is not a fresh matcher's: " \
            f"{sorted(be.text([x]) for x in np.flatnonzero(unpack_mask(got[i] ^ want[i], be.vocab)))}"


# -- random walks ------------------------------------------------------------------------------------------------------


class Walk:
    """One request: its grammar, the tokens its matcher took, how often its drafts follow the target, and its next
    step's target tokens and drafts."""

    def __init__(self, name: str, compiled: Any, follow: float):
        self.name, self.compiled, self.follow = name, compiled, follow
        self.hist: list[int] = []
        self.steps = 0
        self.next: tuple[list[int], list[int]] = ([], [])


def pick(be: Backend, rng: np.random.Generator, mask: np.ndarray, eos_p: float) -> int | None:
    """A token the mask allows: the EOS (when allowed) with probability eos_p, else half the time a short one (one or
    two bytes: JSON's punctuation and whitespace), else any; None if it allows nothing but the EOS and eos_p is 0."""
    a = np.flatnonzero(unpack_mask(mask, be.vocab))
    eos = [t for t in a.tolist() if t in be.eos]
    a = a[~np.isin(a, list(be.eos))]
    if eos and (not len(a) or rng.random() < eos_p):
        return int(eos[0]) if eos_p else None
    if not len(a):
        return None
    if rng.random() < 0.5:
        short = a[(be.nbytes[a] >= 1) & (be.nbytes[a] <= 2)]
        if len(short):
            return int(rng.choice(short))
    return int(rng.choice(a))


def walk_step(be: Backend, rng: np.random.Generator, w: Walk, k: int) -> tuple[list[int], list[int]]:
    """The target's next tokens (up to k + 1, along fresh masks, an EOS sometimes where allowed) and k drafts:
    the target's while they follow it, then a walk of their own along fresh masks, sometimes onto a token the grammar
    refuses."""
    tgt: list[int] = []
    f = be.fresh(w.compiled, w.hist)
    while len(tgt) < k + 1:
        t = pick(be, rng, be.mask(f), 0.3)
        if t is None:
            break
        tgt.append(t)
        if t in be.eos:
            break
        assert f.consume_tokens([t])
    d: list[int] = []
    while len(d) < min(k, len(tgt)) and rng.random() < w.follow:
        d.append(tgt[len(d)])
    ok = not (set(d) & be.eos)
    f = be.fresh(w.compiled, w.hist + d) if ok else None
    while len(d) < k:
        t = None
        if ok and not f.is_stopped() and rng.random() < 0.9:
            t = pick(be, rng, be.mask(f), 0.2)
        if t is None:
            t = int(rng.integers(0, be.tokens))
        d.append(t)
        ok = ok and t not in be.eos and f.consume_tokens([t])
    return tgt, d


def run_walks(be: Backend, names: list[str], texts: dict[str, str], seed: int, masks: int,
              slots: int = 4) -> tuple[Counter, Counter, list[str]]:
    """Requests on the grammars `names`, `slots` at a time, until `masks` masks were compared; returns the counts
    (masks, steps, and rows where the target rejected a draft the grammar took), the stale masks by grammar and the
    first few described."""
    rng = np.random.default_rng(seed)
    plan = Plan(be, slots + 1)
    walks: dict[int, Walk] = {}
    n, stats, bad, shown = 0, Counter(), Counter(), []

    def admit(slot: int) -> None:  # a new request: its first mask is its prefill's (one mask, no drafts)
        nonlocal n
        name = names[n % len(names)]
        n += 1
        c = be.g.compile(texts[name])
        walks[slot] = w = Walk(name, c, float(rng.choice([0.3, 0.6, 0.85])))
        plan.admit(slot, be.g.matcher(c))
        w.next = walk_step(be, rng, w, 0)

    for s in range(1, slots + 1):
        admit(s)
    k = 0
    while stats["masks"] < masks:
        got = plan.fill({s: w.next[1] if w.steps else None for s, w in walks.items()}, k)
        toks = {}
        for s, w in walks.items():
            tgt, d = w.next
            want = fresh_masks(be, w.compiled, w.hist, d)
            for i, row in enumerate(want):
                stats["masks"] += 1
                if not np.array_equal(got[s][i], row):
                    bad[w.name] += 1
                    if len(shown) < 6:
                        diff = np.flatnonzero(unpack_mask(got[s][i] ^ row, be.vocab))
                        shown.append(f"{w.name} at {be.text(w.hist + d[:i])!r} (row {i} of {1 + len(d)}): "
                                     f"{[be.text([x]) for x in diff[:8].tolist()]} differ")
            a = 0  # verification: the drafts equal to the target's tokens, then the target's next
            while a < len(d) and a < len(tgt) - 1 and d[a] == tgt[a]:
                a += 1
            toks[s] = d[:a] + tgt[a:a + 1]
            stats["rejected"] += len(want) - 1 > a  # the target rejected a draft the grammar took
        k = int(rng.integers(1, KMAX + 1))  # the next step's draft count, and its drafts, made with these tokens
        done = []
        for s, w in walks.items():
            w.hist += [t for t in toks[s] if t not in be.eos]
            w.steps += 1
            stats["steps"] += 1
            if not toks[s] or set(toks[s]) & be.eos or w.steps >= 60:
                done.append(s)
            else:
                w.next = walk_step(be, rng, w, k)
        live = [s for s in walks if s not in done]
        stats.update(plan.deliver({s: toks[s] for s in live}, {s: walks[s].next[1] for s in live}))
        for s in done:
            admit(s)
    return stats, bad, shown


WALKS = {  # (tokenizer, compact): seed, masks. Before the fix: 1, 4, 2 and 1 of them stale
    ("gemma", True): (12, 13000),
    ("gemma", False): (13, 29000),
    ("qwen", True): (14, 28000),
    ("qwen", False): (9, 14500),
}


@pytest.mark.parametrize("tokenizer,compact", list(WALKS))
def test_random_walks(request, tokenizer, compact) -> None:
    be = request.getfixturevalue(tokenizer)
    seed, masks = WALKS[tokenizer, compact]
    texts = {name: json_schema_grammar(s, "guidance", compact) for name, s in SCHEMAS.items()} | LARK
    stats, bad, shown = run_walks(be, list(texts), texts, seed, masks)
    print(f"{tokenizer} {'compact' if compact else 'any whitespace'}: {dict(stats)}; stale: {dict(bad)}")
    assert stats["rejected"] > masks // 20, stats  # the walks reach the case: masks after drafts the target rejected
    assert not bad, f"{sum(bad.values())} stale masks of {stats['masks']}: {dict(bad)}\n" + "\n".join(shown)
    assert stats["walked back"] > masks // 50 and stats["copy kept"] > masks // 50, stats  # both outcomes, often


@pytest.mark.parametrize("case", list(CASES))
def test_llguidance_keeps_no_mask_across_rollback(gemma, case) -> None:
    """The cases by hand on the backend alone: after a walk along drafts and its rollback, the same matcher computes a
    fresh matcher's mask at a later state of another branch. llguidance before 1.10 served the abandoned branch's
    (guidance-ai/llguidance#390), so its masks needed the copy in `fill_masks`. While this passes they do not."""
    be = gemma
    schema, compact, before, drafts1, took, drafts2, row = CASES[case]
    compiled = be.g.compile(json_schema_grammar(schema, "guidance", compact))
    m = be.g.matcher(compiled)
    hist = [be.ids(x) for x in before]
    assert m.consume_tokens(hist)
    d1 = [be.ids(x) for x in drafts1]
    be.g.fill([], [(m, 0, d1)], np.zeros((1 + len(d1), be.words), np.int32), 1 + len(d1))  # masks, then a rollback
    t = [be.ids(x) for x in took]
    assert m.consume_tokens(t + [be.ids(x) for x in drafts2[:row]])
    fresh = be.fresh(compiled, hist + t + [be.ids(x) for x in drafts2[:row]])
    assert np.array_equal(be.mask(m), be.mask(fresh)), \
        f"llguidance {be.g.backend.version} serves a rolled-back branch's mask"
