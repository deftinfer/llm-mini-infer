"""The two grammar caches' bounds by bytes (`grammar.lru`): a frontend's texts and error messages (`GrammarSpecs`), the
engine's estimate of its compiled grammars (`Grammars`)."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import msgspec
import pytest

from llm_mini_infer.grammar import GrammarError
from llm_mini_infer.grammar import engine as engine_module
from llm_mini_infer.grammar.engine import BYTES_PER_TEXT_BYTE, Grammars
from llm_mini_infer.grammar.lru import Lru, held
from llm_mini_infer.grammar.spec import GrammarSpecs, Pending
from llm_mini_infer.grammar.threads import CompileThreads

from ..support.compile_jobs import manual
from ..support.fake_grammar import FakeGrammar, spec
from ..support.harness import EOS
from ..support.sched_cases import VOCAB


def schema(i: int, n: int = 1000, more: str = "") -> dict:
    return {"type": "object", "properties": {f"k{i}": {"type": "integer"}}, "description": "d" * n + more}


def counted(cache: Lru) -> int:
    """What the entries of a cache were counted with, added up."""
    return sum(size for _, size in cache._data.values())


@pytest.fixture
def threads() -> Iterator[CompileThreads]:
    pool = CompileThreads(1, "test")
    yield pool
    pool.close()


def built(gs: GrammarSpecs, look: Callable[[], Any]) -> Any:
    """`look()` as the server does it (`App.grammar_built`): each miss built on the compile threads, then `look` again
    with what the builds gave."""
    async def main() -> Any:
        done: dict = {}
        for _ in range(5):
            try:
                with gs.using(done):
                    return look()
            except Pending as p:
                done[p.key] = await gs.resolve(p)
        raise AssertionError("the lookup never ends")

    return asyncio.run(main())


def test_an_lru_keeps_its_newest_entries_within_both_bounds() -> None:
    c = Lru(3, 100)
    assert [c.put(k, k, 30) for k in "abc"] == [[], [], []] and c.size == 90
    assert c.put("d", "d", 30) == ["a"] and list(c) == ["b", "c", "d"]  # by number
    assert c.put("e", "e", 60) == ["b", "c"] and list(c) == ["d", "e"] and c.size == 90  # by bytes
    c.renew("d")
    assert c.put("f", "f", 20) == ["e"] and list(c) == ["d", "f"] and c.size == 50
    assert c.put("g", "g", 1000) == ["d", "f"] and c.get("g") == "g" and c.size == 1000  # the newest stays
    assert c.put("h", "h", 1) == ["g"] and c.size == 1


def test_a_renewed_entry_keeps_its_own_key() -> None:
    """The caller's key, an equal text of another request, is not kept beside it."""
    c, first, second = Lru(3, 100), "k" * 99, "".join(["k"] * 99)
    c.put(first, 1, 1)
    c.renew(second)
    assert first is not second and next(iter(c)) is first


def test_every_way_out_takes_an_entry_s_size_along() -> None:
    c = Lru(9, 1000)
    for k in "abcde":
        c.put(k, k, 10)
    c.put("a", "again", 25)
    assert list(c) == ["b", "c", "d", "e", "a"] and c["a"] == "again" and c.size == counted(c) == 65
    c.pop("b")
    del c["c"]
    c.popitem()
    assert c.pop("none", None) is None and c.size == counted(c) == 10 * len(c) + 15 * ("a" in c)
    c.clear()
    assert c.size == counted(c) == 0
    with pytest.raises(TypeError, match="put"):
        c["x"] = 1


@pytest.mark.parametrize("char, width", [("", 1), ("\u00e9", 1), ("\u4e2d", 2), ("\U0001f600", 4)])
def test_a_text_counts_what_it_holds(char, width) -> None:
    """One wide character widens every other one, and the UTF-8 form that Python keeps with a text that is not ASCII
    counts before anything has asked for it."""
    text = "x" * 10_000 + char
    n = held(text)
    assert n >= width * 10_000 + (10_000 if char else 0)
    msgspec.json.encode(text)
    text.encode()
    assert sys.getsizeof(text) == n


def test_the_server_s_bounds() -> None:
    g, gs = Grammars(FakeGrammar(VOCAB, (EOS,))), GrammarSpecs()
    assert (g._cache.entries, g._cache.limit) == (128, 512 << 20)
    assert (gs._cache.entries, gs._cache.limit) == (256, 64 << 20)


@pytest.mark.parametrize("backend, threaded", [("auto", False), ("auto", True), ("guidance", False)])
def test_a_frontend_s_texts_stay_within_their_bound(backend, threaded, threads) -> None:
    gs = GrammarSpecs(backend=backend, cache_bytes=10_000, threads=threads if threaded else None)
    texts = [built(gs, lambda i=i: gs.json_schema(schema(i))) for i in range(20)]
    kept = list(gs._cache.values())
    assert 5 <= len(kept) <= 9 and kept == texts[-len(kept):]
    assert gs._cache.size == counted(gs._cache) == sum(map(sys.getsizeof, kept)) <= 10_000
    big = built(gs, lambda: gs.json_schema(schema(20, 50_000)))
    assert list(gs._cache.values()) == [big] and gs.json_schema(schema(20, 50_000)) is big and gs.hits == 1
    built(gs, lambda: gs.json_schema(schema(21)))
    assert len(gs._cache) == 1 and gs._cache.size < 10_000


def test_a_request_s_own_grammars_outlive_their_entries(threads) -> None:
    """Two grammars of one request in a cache that holds one: each is built once, and what the builds gave is not kept
    after the lookup."""
    gs = GrammarSpecs(cache_bytes=1000, threads=threads)
    texts = built(gs, lambda: (gs.json_schema(schema(0)), gs.json_schema(schema(1))))
    assert list(gs._cache.values()) == [texts[1]] and gs.misses == 2 and not gs._done


def test_a_frontend_counts_wide_texts_and_long_errors() -> None:
    gs = GrammarSpecs()
    text = gs.json_schema(schema(0, 1000, "\U0001f600"))
    assert gs._cache.size == sys.getsizeof(text) > 5 * 1000
    before = gs._cache.size
    with pytest.raises(GrammarError) as exc:
        gs.json_schema({"$ref": "#/$defs/" + "a" * 5000})
    assert len(str(exc.value)) > 5000 and gs._cache.size - before == sys.getsizeof(str(exc.value))


def test_a_long_description_is_in_no_key() -> None:
    """Two requests whose tools differ in a description alone share no entry, and neither's key keeps it."""
    gs, built = GrammarSpecs(), []

    def build() -> str:
        built.append(1)
        return 'start: "a"\n'

    for last in "ab":
        key = json.dumps({"tools": "d" * 100_000 + last}).encode()
        assert gs.tool_calls(key, build) == gs.tool_calls(key, build) == 'start: "a"\n'
    assert len(built) == 2 and (gs.hits, gs.misses) == (2, 2)
    assert len(gs._cache) == 2 and sum(map(sys.getsizeof, gs._cache)) < 200 and gs._cache.size < 200


def test_the_forms_of_one_schema_have_keys_of_their_own() -> None:
    gs, text = GrammarSpecs(), b'{"type": "object"}'
    got = [gs.json_schema(text), gs.json_object(), gs.thinking(text, '"t"', b"case", ()),
           gs.thinking(None, '"t"', b"case", ()), gs.thinking(text, '"t"', b"other", ()),
           gs.tool_calls(text, lambda: 'start: "a"\n')]
    assert len(gs._cache) == len(got) == gs.misses and gs.hits == 0


@pytest.mark.parametrize("prefix", [False, True])
def test_a_use_makes_an_entry_the_newest(prefix) -> None:
    """In each cache, on each way that finds an entry: a frontend's hit, the engine's compile, and a request's grammar
    beside the step loop, with a prefix to compute or none."""
    gs = GrammarSpecs(2)
    for i in (0, 1, 0, 2, 0):
        gs.json_schema(schema(i))
    assert (gs.hits, gs.misses) == (2, 3)
    a, b, c = TEXTS[:3]
    g = Grammars(FakeGrammar(VOCAB, (EOS,)), cache_size=2)
    for t in (a, b, a, c):
        g.compile(t)
    assert list(g._cache) == [a, c]
    g = Grammars(FakeGrammar(VOCAB, (EOS,)), cache_size=2)
    jobs = manual(g)
    for t in (a, b, a, c):
        g.submit(t, prefix and list(g._cache) == [a, b])
        jobs.complete_all()
        g.settle()
    assert list(g._cache) == [a, c] and list(g._forced) == [a] * prefix


def test_a_compile_counts_the_time_of_its_own_thread(threads) -> None:
    class Slow(FakeGrammar):
        def compile(self, text: str) -> Any:
            end = time.thread_time_ns() + 30_000_000
            while time.thread_time_ns() < end:
                pass
            return super().compile(text)

    g = Grammars(Slow(VOCAB, (EOS,)), threads=threads)
    g.compile(TEXTS[0])
    assert g._cache.size > 4_500_000  # 30 ms
    g.submit(TEXTS[1], False)
    deadline = time.monotonic() + 10
    while not g.settle() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert g._cache.size > 9_000_000


def test_an_idle_compile_thread_keeps_no_grammar(threads) -> None:
    class Grammar:
        pass

    ref = weakref.ref(threads.run(Grammar))
    deadline = time.monotonic() + 2
    while ref() is not None and time.monotonic() < deadline:
        time.sleep(0.001)
    assert ref() is None


class Clock:
    """`time` for the engine's caches: each reading of the CPU time is `step` later than the one before."""

    perf_counter_ns = staticmethod(time.perf_counter_ns)

    def __init__(self) -> None:
        self.step = self.now = 0

    def thread_time_ns(self) -> int:
        self.now += self.step
        return self.now


@pytest.fixture
def clock(monkeypatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(engine_module, "time", c)
    return c


TEXTS = [spec(s, 4, 12, lead=1) for s in range(8)]


def grammars(limit: int) -> Grammars:
    return Grammars(FakeGrammar(VOCAB, (EOS,)), cache_bytes=limit)


def test_the_engine_counts_a_compile_s_text_and_time(clock) -> None:
    """The forced prefix leaves with its compile; the newest compile stays whatever it counts."""
    g = grammars(1_000_000)
    clock.step = 2_000_000  # 2 ms: 300 kB
    for t in TEXTS[:3]:
        g.forced_prefix(t)
    size = sum(BYTES_PER_TEXT_BYTE * sys.getsizeof(t) + 300_000 for t in TEXTS[:3])
    assert g._cache.size == counted(g._cache) == size
    g.forced_prefix(TEXTS[0])  # a hit on the prefix renews the compile
    g.forced_prefix(TEXTS[3])
    assert list(g._cache) == [TEXTS[2], TEXTS[0], TEXTS[3]] and set(g._forced) == set(g._cache)
    clock.step = 10 ** 9
    g.forced_prefix(TEXTS[4])
    assert list(g._cache) == list(g._forced) == [TEXTS[4]] and g.compiles == 5
    g.forced_prefix(TEXTS[4])
    assert g.compiles == 5


def test_the_engine_s_builds_stay_within_the_bound(clock) -> None:
    g = grammars(1_000_000)
    jobs = manual(g)
    clock.step = 2_000_000
    for t in TEXTS[:5]:
        g.submit(t, True)
    jobs.complete_all()
    assert g.settle() == 5 and list(g._cache) == list(g._forced) == TEXTS[2:5]
    assert g._cache.size == counted(g._cache) <= 1_000_000


def test_a_dropped_compile_and_a_second_one_keep_the_sum_right(clock) -> None:
    g = grammars(10_000_000)
    clock.step = 1_000_000
    for t in TEXTS[:3]:
        g.forced_prefix(t)
    each = g._cache.size // 3
    g.drop(TEXTS[1], g.cached(TEXTS[1]))
    assert g._cache.size == counted(g._cache) and abs(g._cache.size - 2 * each) < 100 and TEXTS[1] not in g._forced
    clock.step = 3_000_000
    got, cpu_ns = g._compile(TEXTS[0])
    g._store(TEXTS[0], got, 1, cpu_ns)  # a second build of a text that is cached
    assert list(g._cache) == [TEXTS[2], TEXTS[0]] and abs(g._cache.size - 2 * each - 300_000) < 100
    assert g._cache.size == counted(g._cache)


def test_a_failed_compile_counts_its_texts_alone(clock) -> None:
    g = grammars(10_000_000)
    clock.step = 10 ** 9
    with pytest.raises(GrammarError) as exc:
        g.compile("fake:not-a-grammar")
    assert g._cache.size == held("fake:not-a-grammar") + held(str(exc.value))
