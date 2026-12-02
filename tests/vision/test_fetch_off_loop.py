"""A large data URI's base64 decode off the event loop (`vision.fetch.Fetcher.fetch`, `OFF_LOOP_CHARS`): on the
fetcher's thread with pybase64, which lets the loop run meanwhile; inline below the threshold and with the standard
library's decode, which holds the GIL; the same bytes and the same errors either way; a URI outside ASCII refused
before any work on it; nothing left running after a cancelled fetch and the fetcher's close."""

from __future__ import annotations

import asyncio
import base64
import threading

import pytest

from llm_mini_infer.vision import fetch
from llm_mini_infer.vision.fetch import OFF_LOOP_CHARS, Fetcher, FetchError, from_data_uri


def uri(n: int) -> str:
    """A data URI of at least `n` characters with a valid base64 body."""
    body = base64.b64encode(bytes(range(256)) * (n // 340 + 1)).decode()
    return "data:image/png;base64," + body


def where(monkeypatch) -> list[str]:
    """The names of the threads that decode (`from_data_uri` wrapped)."""
    names: list[str] = []

    def recording(url: str, max_bytes: int) -> bytes:
        names.append(threading.current_thread().name)
        return from_data_uri(url, max_bytes)

    monkeypatch.setattr(fetch, "from_data_uri", recording)
    return names


async def fetch_one(fetcher: Fetcher, url: str) -> bytes:
    try:
        return await fetcher.fetch(url)
    finally:
        await fetcher.close()


@pytest.mark.skipif(fetch._b64.__name__ != "pybase64", reason="pybase64 is absent (the images extra)")
def test_a_large_data_uri_is_decoded_on_the_fetchers_thread_with_the_same_bytes_and_errors(monkeypatch) -> None:
    """Below `OFF_LOOP_CHARS` the decode runs on the loop's thread, from it on the fetcher's own; the bytes and every
    error's text are what the inline decode gives."""
    names = where(monkeypatch)
    small, large = uri(OFF_LOOP_CHARS - 2000), uri(OFF_LOOP_CHARS + 2000)
    assert len(small) < OFF_LOOP_CHARS <= len(large)
    for url in (small, large):
        assert asyncio.run(fetch_one(Fetcher(20 << 20, 10.0), url)) == from_data_uri(url, 20 << 20)
    assert names[0] == threading.current_thread().name and names[1].startswith("image-offload")
    bad = large[:-8] + "!!!!!!!!"  # not base64
    with pytest.raises(FetchError) as inline:
        from_data_uri(bad, 20 << 20)
    with pytest.raises(FetchError) as off:
        asyncio.run(fetch_one(Fetcher(20 << 20, 10.0), bad))
    assert str(off.value) == str(inline.value)
    with pytest.raises(FetchError, match="image larger than 1000 bytes"):
        asyncio.run(fetch_one(Fetcher(1000, 10.0), large))


class Counted(str):
    """A URL that counts the work done on it: its slices and index reads, and its string methods that scan or copy."""

    def __new__(cls, s: str):
        out = super().__new__(cls, s)
        out.work = []
        return out

    def __getitem__(self, k):
        self.work.append("index" if isinstance(k, int) else "slice")
        return str.__getitem__(self, k)

    def _counted(name):
        def method(self, *a, **kw):
            self.work.append(name)
            return getattr(str, name)(self, *a, **kw)

        return method

    find, strip, lstrip, rstrip, split, partition, rpartition, lower, encode, replace = map(_counted, (
        "find", "strip", "lstrip", "rstrip", "split", "partition", "rpartition", "lower", "encode", "replace"))


def test_a_data_uri_outside_ascii_is_refused_before_anything_slices_or_strips_it(monkeypatch) -> None:
    """A character outside ASCII anywhere, its header included, is refused first: no slice, index read, search, strip
    or decode of the URL. Counted in work, not time: a 20 MiB whitespace body behind a non-ASCII header costs nothing,
    and behind an ASCII one costs `MAX_DATA_URI_SPACE` index reads at each end, never a strip."""
    calls: list[int] = []
    monkeypatch.setattr(fetch, "_b64decode", lambda s: calls.append(len(s)) or base64.b64decode(s, validate=True))
    space = " " * (20 << 20)
    text = "malformed data URI: a character outside ASCII"
    for url in ("data:image/png;name=\u00e9;base64," + space, "data:image/p\U0001f600ng;base64," + space,
                "data:image/png;base64," + space + "\u3000", "data:image/png;base64,AAAA\u00e9AAAA"):
        counted = Counted(url)
        with pytest.raises(FetchError) as exc:
            from_data_uri(counted, 20 << 20)
        assert str(exc.value) == text and counted.work == []
    assert calls == []
    counted = Counted("data:image/png;base64," + space)
    with pytest.raises(FetchError, match="invalid base64 in data URI"):  # past the strip's bound: not base64
        from_data_uri(counted, 20 << 20)
    assert "strip" not in counted.work and counted.work.count("index") <= 2 * fetch.MAX_DATA_URI_SPACE + 2
    assert calls == [len(space) - 2 * fetch.MAX_DATA_URI_SPACE]


def test_a_data_uri_s_whitespace_is_stripped_up_to_the_bound_at_each_end() -> None:
    """Up to `MAX_DATA_URI_SPACE` ASCII whitespace characters (what `str.strip` takes) at each end of the base64 are
    stripped, as before; one more is invalid base64."""
    large = uri(4000)
    comma = large.index(",")
    head, body = large[:comma + 1], large[comma + 1:]
    want = from_data_uri(large, 1 << 20)
    n = fetch.MAX_DATA_URI_SPACE
    for ws in (" ", "\n", "\r\n", "\t\x0b\x0c\x1c\x1d\x1e\x1f"):
        pad = (ws * n)[:n]
        assert from_data_uri(head + pad + body + pad, 1 << 20) == want
    with pytest.raises(FetchError, match="invalid base64 in data URI"):
        from_data_uri(head + " " * (n + 1) + body, 1 << 20)
    with pytest.raises(FetchError, match="invalid base64 in data URI"):
        from_data_uri(head + body + "\n" * (n + 1), 1 << 20)


def test_the_standard_librarys_decode_stays_on_the_loops_thread(monkeypatch) -> None:
    """Without pybase64 the decode holds the GIL, so a thread would hold the loop as long: it runs inline."""
    names = where(monkeypatch)
    monkeypatch.setattr(fetch, "_b64", base64)
    url = uri(OFF_LOOP_CHARS + 2000)
    assert asyncio.run(fetch_one(Fetcher(20 << 20, 10.0), url)) == from_data_uri(url, 20 << 20)
    assert names == [threading.current_thread().name]


@pytest.mark.skipif(fetch._b64.__name__ != "pybase64", reason="pybase64 is absent (the images extra)")
def test_a_cancelled_fetch_and_the_fetchers_close_leave_no_decode_running() -> None:
    """A request cancelled while its image is decoded ends with its cancellation; the fetcher's close shuts its thread
    down, and no decode thread is left once a decode in flight ends."""
    url = uri(16 << 20)

    async def run() -> None:
        fetcher = Fetcher(20 << 20, 10.0)
        task = asyncio.ensure_future(fetcher.fetch(url))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await fetcher.close()
        assert fetcher._decoder is None

    asyncio.run(run())
    deadline = threading.Event()
    for _ in range(200):  # the decode in flight ends on its own: milliseconds
        if not any(t.name.startswith("image-offload") for t in threading.enumerate()):
            break
        deadline.wait(0.05)
    assert not any(t.name.startswith("image-offload") for t in threading.enumerate())


@pytest.mark.skipif(fetch._b64.__name__ != "pybase64" or not hasattr(__import__("os"), "sched_setaffinity"),
                    reason="pybase64 is absent, or no thread affinity on this platform")
def test_the_decode_thread_runs_on_the_spare_cores(monkeypatch) -> None:
    """The frontend gives the fetcher the cores the engine and the frontend leave (`api.server`): its decode thread runs
    there, not on the event loop's core."""
    import os

    seen: list[set[int]] = []

    def recording(url: str, max_bytes: int) -> bytes:
        seen.append(os.sched_getaffinity(0))
        return from_data_uri(url, max_bytes)

    monkeypatch.setattr(fetch, "from_data_uri", recording)
    one = frozenset({min(os.sched_getaffinity(0))})
    url = uri(OFF_LOOP_CHARS + 2000)
    assert asyncio.run(fetch_one(Fetcher(20 << 20, 10.0, spare=one), url)) == from_data_uri(url, 20 << 20)
    assert seen == [set(one)]
