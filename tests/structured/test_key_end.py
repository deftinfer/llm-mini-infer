"""The end of a key in the forced prefix (`LLGuidance.key_end`, `Prefix.strict`; architecture.md, "Grammar-aware
heads"), on llguidance over Gemma 4's and Qwen3.8's tokenizers.

The token has to be what the model's tokenizer writes there, whatever value follows. So random valid documents
(tests/support/grammar_walks.py) are tokenized with the tokenizer itself, and each must start with the forced prefix:
over the schema corpus and over cases made to break the rule. For a grammar that takes the end of a key, documents also
start with a sample of the tokens its mask allows in that place and after it. Then: which values and keys it takes,
that a tool call's grammar and a grammar without canonical forcing take none, and which requests do. That the models
write this token too is a measurement, which no test here repeats.

The tokens before `Prefix.strict` are llguidance's own. In a few grammars, none of these, they are not the tokenizer's
(an enum of "eoab " and "eoait": llguidance forces `e`, the tokenizer writes `eo`, `ait`). The masks force them too: a
new case that fails there says nothing about this rule."""

from __future__ import annotations

import json
import random
import unicodedata
from typing import Any

import numpy as np
import pytest

from llm_mini_infer.engine.messages import AddRequest
from llm_mini_infer.grammar.engine import FORCED_MAX, KEY_END, Grammars, LLGuidance, Prefix, words
from llm_mini_infer.grammar.spec import GrammarSpecs, json_schema_grammar
from llm_mini_infer.grammar.tools import call_grammar
from llm_mini_infer.output.tool_calls import GEMMA4, QWEN3, Family
from llm_mini_infer.sched.scheduler import Scheduler

from ..support.compile_jobs import manual
from ..support.fixtures import model_dir
from ..support.grammar_walks import Walks
from ..support.schema_corpus import CORPUS, B, I, N, S, obj
from ..support.tool_grammar_cases import tool

MODELS = {"gemma": ("gemma-4-31b-it", "<eos>", GEMMA4), "qwen": ("qwen3.8-27b", "<|im_end|>", QWEN3)}


class Model:
    def __init__(self, name: str):
        d, eos, self.family = MODELS[name]
        self.name, path = name, model_dir(d) / "tokenizer.json"
        if not path.exists():
            pytest.skip(f"{path.parent} is absent: uv run tests/scripts/fetch_fixtures.py")
        cfg = json.loads((path.parent / "config.json").read_text())
        self.g = Grammars(LLGuidance(path, cfg.get("text_config", cfg)["vocab_size"], eos))
        self.walks = Walks(self.g.backend, path)
        self.end, = self.walks.written(KEY_END)
        self.added = [t.content for t in self.walks.tok.get_added_tokens_decoder().values()]

    def text(self, tokens: Any) -> list[str]:
        return [self.walks.bytes[t].decode(errors="replace") for t in tokens]

    def prefix(self, schema: dict) -> Prefix:
        return self.g.forced_prefix(json_schema_grammar(schema, "guidance", True))

    def of(self, value: dict) -> list[str]:
        """The prefix of an object with the one key `a`, as text."""
        return self.text(self.prefix(obj({"a": value})))


@pytest.fixture(scope="module", params=list(MODELS))
def model(request) -> Model:
    return Model(request.param)


@pytest.fixture(scope="module")
def gemma() -> Model:
    return Model("gemma")


@pytest.fixture(scope="module")
def qwen() -> Model:
    return Model("qwen")


# -- the property ------------------------------------------------------------------------------------------------------

VALUES: list[dict[str, Any]] = [
    I, N, B, S, {"type": "null"}, {"type": ["integer", "null"]}, {"type": ["string", "null"]},
    {"type": ["boolean", "null"]}, {"enum": [1, 25, True]}, {"const": 0},
    {"const": -1}, {"const": "0"}, {"const": "-0"}, {"const": ""}, {"enum": [0, 1, -1]}, {"enum": [-0.5, 0.5, 10]},
    {"enum": ["", ",", ":", "\"", "}"]}, {"enum": ["-", "--", ":-"]}, {"enum": ["{", "[", "[]", "\\"]},
    {"enum": ["yes", "no"]}, {"enum": ["\u00e9a", "\u00e8a"]}, {"enum": ["e\u0301a", "ea"]},
    {"enum": ["\u65e5", "\u6708"]},
    {"enum": ["\U0001f600", "\U0001f601", "\U0001f468\u200d\U0001f469"]}, {"enum": ["a  b", "a  c", "a  "]},
    {"enum": ["<tool_call>", "<tools>"]}, {"enum": ["<eos>", "<eot>"]}, {"enum": ["<think>", "<thin"]},
    {"enum": [None, True, 0, "", [], {}]}, {"type": "integer", "minimum": 0}, {"type": "integer", "minimum": 1},
    {"type": "integer", "minimum": -5, "maximum": 5}, {"type": "number", "minimum": 0, "maximum": 1},
    {"type": "number", "exclusiveMaximum": 0}, {"type": "string", "minLength": 1}, {"type": "string", "maxLength": 1},
    {"type": "string", "pattern": "^-?[0-9]+$"}, {"type": "string", "pattern": "^[:\"-]{1,2}$"},
    {"type": "string", "format": "date"}, {"type": "array", "items": I}, {"type": "array", "items": I, "minItems": 1},
    {"type": "array", "items": S, "maxItems": 2}, {"type": "array", "items": {"type": "array", "items": B}},
    {"type": "array", "items": obj({"n": N})}, {"anyOf": [I, S]}, {"anyOf": [obj({"b": I}), {"type": "null"}]},
    obj({"b": I}), obj({"b": I}, required=[]), obj({}), obj({"b": I, "-c": S}, required=[], extra=True)]
KEYS = ["score", "$ref", "_id", "-", "--", ":", "a b", "a  ", " ", "\u00e9", "e", "e\u0301", "\u65e5\u672c",
        "\U0001f600", "it's", "\"q\"", "a\"b", "\\", "<", "<tool", "1", "", "\n", "caf"]
CASES: list[dict[str, Any]] = [
    *(obj({"a": v}) for v in VALUES), *(obj({k: v}) for k in KEYS for v in (I, B)),
    *(obj({k: S, "z": I}, required=["z"]) for k in KEYS),
    obj({"a": I, "ab": I, "b": I}, required=[]), obj({"a": I, "a-": I, "a\"": I}, required=[]),
    {"type": "object", "additionalProperties": I}, *VALUES]


def check(model: Model, text: str, r: random.Random, docs: int, each: int) -> tuple[int, int]:
    """Whether a grammar's prefix takes the end of a key past its strict tokens (0 or 1), and how many documents of it
    were compared. Each must start with the prefix as the model's tokenizer writes it: `docs` from the start, and for a
    longer prefix up to `each` from the tokens the mask allows in the place of the end, and up to `each` from those
    that may follow it. Left out are the documents the grammar does not let the model write as the tokenizer does:
    those that spell an added token, or that it composes."""
    p, c = model.g.forced_prefix(text), model.g.compile(text)
    assert p[p.strict:] in ((), (model.end,)) and p[:p.strict] == model.g._prefix(c)
    starts: list[tuple[int, ...]] = [()] * docs
    for head in (p[:p.strict], p) if len(p) > p.strict else ():
        ids = [t for t in model.walks.after(c, head).tolist() if t not in model.g.eos]
        starts += [(*head, t) for t in r.sample(ids, min(each, len(ids)))]
    checked = 0
    for start in starts:
        doc = next((d for _ in range(3) if (d := model.walks.document(c, r, start)) is not None), None)
        if doc is None:
            continue
        ids = model.walks.written(doc)
        if model.g.matcher(c).try_consume_tokens(ids) == len(ids):
            checked += 1
            assert ids[:len(p)] == list(p), (model.text(p), p.strict, doc[:200])
        else:
            t = doc.decode()
            assert any(a in t for a in model.added) or not unicodedata.is_normalized("NFC", t), t
    return len(p) > p.strict, checked


@pytest.mark.parametrize("group", ["corpus", "cases"])
def test_every_document_starts_with_the_prefix_as_its_tokenizer_writes_it(model, group) -> None:
    schemas = [s for _, s, _ in CORPUS] if group == "corpus" else CASES
    r = random.Random(11)
    got = [check(model, json_schema_grammar(s, "guidance", True), r, 3, 8) for s in schemas]
    longer, compared = map(sum, zip(*got))
    least = 20 if group == "cases" else 3 if model.name == "gemma" else 0  # Qwen: no boolean first in the corpus
    assert longer >= least and compared >= 2.5 * len(got), (longer, compared, len(got))


def test_only_the_joined_starts_of_a_value_change_the_end_of_the_key(model) -> None:
    """Every token of the vocabulary that a value can start with, after `":`: the tokenizer keeps the `":` a token of
    its own, unless the value starts as one of `_joined`."""
    be = model.g.backend
    joined = tuple(be.tokenizer.decode_bytes(s) for s in be._joined)
    assert joined == ((b'"', b"[", b'{"') if model.name == "gemma" else (b'"', b"[", b'{"', b"-"))
    n = 0
    for b in model.walks.bytes:
        if b[:1] and b[:1] in b'"[{-0123456789tfn':
            n += 1
            kept = be.tokenizer.tokenize_bytes(KEY_END + b)[0] == model.end
            assert kept or b.startswith(joined), b
    assert n > 1000 and not any(":" in a[:-1] for a in model.added)  # which the tokenizer looks for first


# -- where the prefix takes it -----------------------------------------------------------------------------------------


def test_gemma_takes_the_end_of_the_key_before_a_number(gemma) -> None:
    """Its tokenizer writes no token over the colon and what a number starts with. The mask allows such tokens, so the
    end of the key is past `strict`."""
    for v in (I, N, {"const": 0}, {"enum": [0, 1]}, {"type": "integer", "minimum": 0}, {"type": ["integer", "null"]}):
        assert gemma.of(v) == ['{"', "a", '":'], v
    for s in (obj({'a"b': I}), obj({"a": {"const": 1}, "b": I}), obj({"a": obj({"b": I})})):  # or of a later key
        p = gemma.prefix(s)
        assert len(p) == p.strict + 1 and "".join(gemma.text(p)).endswith('b":'), (s, gemma.text(p))
    p = gemma.prefix(obj({"a": I}))
    m = gemma.g.matcher(gemma.g.compile(json_schema_grammar(obj({"a": I}), "guidance", True)))
    assert (len(p), p.strict) == (3, 2) and m.consume_tokens(list(p[:2])) and not gemma.g.only(m, p[2])
    assert gemma.walks.written(b'{"a":-5}')[:3] == list(p)


def test_qwen_takes_it_before_a_boolean_and_not_a_number(qwen) -> None:
    """`":-` is a token its tokenizer writes, so not where a number can be negative, 0 included (`-0`)."""
    for v in (I, N, {"const": 0}, {"type": "integer", "minimum": 0}, {"type": ["integer", "null"]}):
        assert qwen.of(v) == ['{"', "a"], v
    assert qwen.text(qwen.walks.written(b'{"a":-5}'))[2] == '":-'
    for v in (B, {"type": ["boolean", "null"]}):
        assert qwen.of(v) == ['{"', "a", '":'] and qwen.prefix(obj({"a": v})).strict == 2, v


def test_where_the_prefix_stays_the_strict_tokens(model) -> None:
    """Before a value that its tokenizer joins to the `":`, or that the masks force; where the fixed text goes on; where
    the first key is not fixed; in a string that holds the text of the end, which is not the end of a key; and at
    `FORCED_MAX`."""
    colons, quoted = {"enum": [":1", ":2"]}, {"enum": ["\":(a", "\":b"]}
    nested = {"type": "array", "minItems": 1, "items": colons}
    for s in (obj({"a": S}), obj({"a": {"enum": ["x", "y"]}}), obj({"a": {"type": ["integer", "string"]}}),
              obj({"a": {"anyOf": [obj({"b": I}), {"type": "null"}]}}), obj({"a": {"type": ["array", "null"]}}),
              obj({"a": {"type": "integer", "minimum": 1}}), obj({"a": {"const": "xyz"}}),
              obj({"a": {"type": "array", "items": I}}), obj({"a": I, "b": I}, required=[]), colons, nested,
              {"type": "array", "minItems": 1, "items": nested}, quoted, obj({"a": quoted}),
              *(obj({"a": {"enum": [c + "\":(x", c + "\":y"]}}) for c in "'.:)}")):
        p = model.prefix(s)
        assert p.strict == len(p), (s, model.text(p))
    lengths = [len(model.prefix(obj({"a b" * n: v}))) for n in range(1, 20) for v in (I, B)]
    assert max(lengths) == FORCED_MAX and len(set(lengths)) > 5


def test_a_call_of_a_named_tool_takes_the_strict_tokens(model, monkeypatch) -> None:
    """Never asked: only the replies to a JSON schema were measured."""
    monkeypatch.setattr(LLGuidance, "key_end", lambda *a: pytest.fail("asked"))
    ids = Family(model.family, model.walks.tok).grammar_ids
    for v in (I, B, obj({"b": I}), obj({"b": B})):
        text, _ = call_grammar(model.family, [tool("f", obj({"count": v}))], "named", "f", forcing=True, ids=ids)
        p = model.g.forced_prefix(text)
        assert p.strict == len(p) > 2


def test_the_rule_is_for_grammars_with_canonical_forcing(gemma, monkeypatch) -> None:
    """A grammar of the auto backend also reports fixed bytes, but leaves their split to the model: never asked."""
    monkeypatch.setattr(LLGuidance, "key_end", lambda *a, **kw: pytest.fail("asked"))
    s = obj({"a": I})
    ids = Family(gemma.family, gemma.walks.tok).grammar_ids
    for text in (GrammarSpecs().json_schema(s), GrammarSpecs().thinking(s, '"t"', b"k", ()),
                 call_grammar(gemma.family, [tool("f", s)], "named", "f", forcing=False, ids=ids)[0]):
        m = gemma.g.matcher(gemma.g.compile(text))
        gemma.g._forced.pop(text, None)
        assert m.compute_ff_bytes() and gemma.g.forced_prefix(text) == () == gemma.g._build(text, None, True).forced


# -- the requests that take it -----------------------------------------------------------------------------------------


def request(rid: int, text: str, **kw: Any) -> AddRequest:
    return AddRequest(**{**dict(rid=rid, prompt=np.zeros(4, np.int32), max_tokens=64, temperature=0.0, top_p=1.0,
                                top_k=0, min_p=0.0, seed=rid, stop_token_ids=[], grammar=text), **kw})


@pytest.mark.parametrize("threaded", [False, True])
def test_sampled_requests_logprobs_penalties_and_a_bias_take_the_strict_tokens(gemma, threaded) -> None:
    """The mask allows other tokens in its place, so its logprob is not 0, and a temperature, a penalty or a bias can
    change the pick. Neutral values change nothing."""
    g = Grammars(gemma.g.backend)
    jobs = manual(g) if threaded else None
    s = Scheduler(max_num_seqs=16, max_num_batched_tokens=1024, max_model_len=1024, page_size=16, num_pages=256,
                  num_state_slots=17, eos_token_ids=(1,), grammars=g, forced_prefix=True, logprobs=True,
                  penalties_vocab=g.backend.vocab_size)
    text = json_schema_grammar(obj({"a": I}), "guidance", True)
    whole = [{}, dict(ignore_eos=True), dict(repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0)]
    strict = [dict(temperature=1.0), dict(temperature=0.01, top_k=1), dict(logprobs=0), dict(logprobs=5),
              dict(repetition_penalty=1.1), dict(presence_penalty=0.5), dict(frequency_penalty=-0.5),
              dict(bias_ids=[7], bias_values=[1.0])]
    for i, kw in enumerate(whole + strict):
        s.add(request(i, text, **kw))
    if jobs is not None:
        assert len(jobs) == 1  # one build for all
        jobs.complete_all()
        s.collect()
    p = gemma.prefix(obj({"a": I}))
    got = [s.reqs[i].forced for i in range(len(whole + strict))]
    assert got == [tuple(p)] * len(whole) + [tuple(p[:2])] * len(strict)


def masked(model: Model, compiled: Any, document: bytes) -> bool:
    """Whether a compile still computes the mask after the tokens of a document's start."""
    m = model.g.matcher(compiled)
    assert m.consume_tokens(model.walks.written(document))
    buf = np.zeros((1, words(model.g.backend.vocab_size)), np.int32)
    model.g.backend.fill([(m, 0)], [], buf)
    return not m.is_error() and bool(np.count_nonzero(buf))


def test_the_rule_leaves_the_lexer_healthy(model) -> None:
    """The clones of a compile share a lexer, whose error stays. The mask after the end of this key is out of its fuel,
    and the rule asks for no mask there: a request that ends before it is served as without the rule."""
    costly = {"type": "string", "pattern": r"^(\S+\s+){0,99}\S+$", "maxLength": 5000}
    for v in (costly, {"anyOf": [B, costly]}):
        text = json_schema_grammar(obj({"a": v}), "guidance", True)
        b = Grammars(model.g.backend)._build(text, None, True)
        assert model.text(b.forced) == ['{"', "a"] and masked(model, b.got, b'{"a')
        assert not masked(model, model.g.backend.compile(text), b'{"a":')  # as said: a mask there would have failed
