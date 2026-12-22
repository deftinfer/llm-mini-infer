"""A process's queued log (`logutil.setup_logging(queued=True)`, `logutil.Queued`): a stderr that stops reading holds
the log's writer thread, never the caller (a frontend's event loop); the queue is bounded, a line past it is dropped
and counted and the count logged in its place; the lines stay whole and in order. A process that exits (`logutil.Exit`)
writes every line it queued, or gives up on a stderr that takes none, with the same exit code."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from llm_mini_infer import logutil
from llm_mini_infer.logutil import LOG_QUEUE_LINES, Queued, setup_logging

from ..support.api_util import full_pipe
from ..support.paths import ROOT


@pytest.fixture(autouse=True)
def buffered_stderr(monkeypatch) -> None:
    """The children buffer stderr, as Python does by default. CI and the image set PYTHONUNBUFFERED; without the buffer
    a stderr that is full or closed has fewer ways to harm a process."""
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)


LINE = re.compile(r"INFO \d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \[([\w-]+)\] line (\d+) x+\n")


class Gate(io.TextIOBase):
    """A stderr that takes nothing until it is opened."""

    def __init__(self) -> None:
        self.opened = threading.Event()
        self.lines: list[str] = []

    def write(self, s: str) -> int:
        self.opened.wait()
        self.lines.append(s)
        return len(s)

    def flush(self) -> None:
        pass


def test_a_blocked_stderr_holds_the_writer_and_the_lines_past_the_bound_are_dropped_and_counted(monkeypatch) -> None:
    """With stderr blocked, logging returns at once, at most `LOG_QUEUE_LINES` lines wait (a count of lines), and
    the rest are dropped and counted; once stderr takes lines again, the next line is preceded by one WARNING with the
    count; the order holds, and the writer's stop (the process's exit) writes every line queued."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    gate = Gate()
    monkeypatch.setattr(sys, "stderr", gate)
    log = logging.getLogger("test.log_queue")
    pad = "x" * 40
    writer = None
    try:
        writer = setup_logging("info", "frontend-0", queued=True)
        front = root.handlers[0]
        assert isinstance(front, Queued) and writer is not None
        log.info("line %d %s", 0, pad)
        deadline = time.monotonic() + 5
        while front.queue.qsize() and time.monotonic() < deadline:  # the writer took it and waits on stderr
            time.sleep(0.001)
        extra = 500
        for k in range(1, LOG_QUEUE_LINES + extra + 1):
            log.info("line %d %s", k, pad)
        assert not gate.opened.is_set() and not gate.lines  # every call returned with stderr shut: none waited on it
        assert front.queue.qsize() == LOG_QUEUE_LINES and front.dropped == extra
        gate.opened.set()
        deadline = time.monotonic() + 10
        while front.queue.qsize() and time.monotonic() < deadline:
            time.sleep(0.001)
        log.info("line %d %s", LOG_QUEUE_LINES + extra + 1, pad)
    finally:
        gate.opened.set()  # a failure never leaves the writer blocked at the test process's exit
        if writer is not None:
            writer.stop()
        root.handlers[:], root.level = saved
    got = [LINE.fullmatch(x) for x in gate.lines]
    note = [i for i, m in enumerate(got) if m is None]
    assert len(note) == 1 and note[0] == LOG_QUEUE_LINES + 1  # after the lines that waited, before the next one
    assert re.fullmatch(rf"WARNING .* \[frontend-0\] {extra} log lines were dropped: stderr took none while "
                        rf"{LOG_QUEUE_LINES} lines were queued\n", gate.lines[note[0]])
    seq = [int(m[2]) for m in got if m is not None]
    assert seq == [*range(LOG_QUEUE_LINES + 1), LOG_QUEUE_LINES + extra + 1]


CHILD = r"""
import asyncio, json, logging, sys, time
import uvloop
from llm_mini_infer.logutil import setup_logging

name, n = sys.argv[1], int(sys.argv[2])
setup_logging("info", name, queued=True)
log = logging.getLogger("child")

async def main():
    loop = asyncio.get_running_loop()
    worst, due = 0, time.monotonic_ns() + 1_000_000
    done = loop.create_future()
    state = {"k": 0}

    def tick():
        nonlocal worst, due
        now = time.monotonic_ns()
        worst, due = max(worst, now - due), now + 1_000_000
        for _ in range(5):  # five lines a millisecond, from the loop
            if state["k"] < n:
                log.info("line %d %s", state["k"], "x" * 400)
                state["k"] += 1
        if state["k"] < n:
            loop.call_later(0.001, tick)
        else:
            done.set_result(None)

    loop.call_later(0.001, tick)
    await done
    print(json.dumps({"worst_lag_ms": worst / 1e6}), flush=True)

uvloop.run(main())
"""


def test_a_frontends_loop_runs_on_while_stderr_takes_nothing_and_every_line_arrives_whole(tmp_path) -> None:
    """Two processes log from their event loops through one pipe that nobody reads for two seconds (a stderr that
    stopped reading, as a frontend's may): neither loop waits on it (a direct handler would block it once the pipe's
    64 KiB were full, for the whole two seconds), and once the pipe is read, every line of each arrives whole and in its
    order, all of them before the process exits (fewer than `LOG_QUEUE_LINES`: none dropped). A line is one write, as
    a direct handler's is, so lines from several processes stay whole up to the pipe's atomic write (`PIPE_BUF`: 512
    bytes at least, 4,096 on Linux)."""
    n = 3000
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    import os

    r, w = os.pipe()
    procs = [subprocess.Popen([sys.executable, str(script), f"p{k}", str(n)], stdout=subprocess.PIPE, stderr=w,
                              text=True) for k in range(2)]
    os.close(w)
    try:
        time.sleep(2.0)  # the pipe fills; the children's loops log on
        data = bytearray()
        with os.fdopen(r, "rb") as f:
            while chunk := f.read(1 << 16):
                data += chunk
        reports = [json.loads(p.communicate(timeout=60)[0]) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    assert all(p.returncode == 0 for p in procs)
    assert all(rep["worst_lag_ms"] < 500 for rep in reports), reports  # blocked on the pipe: the whole two seconds
    lines = data.decode().splitlines(keepends=True)
    for k in range(2):
        mine = [LINE.fullmatch(x) for x in lines if f"[p{k}]" in x]
        assert all(m is not None and m[0].endswith(" " + "x" * 400 + "\n") for m in mine)  # whole: none cut or mixed
        assert [int(m[2]) for m in mine] == list(range(n))  # in order, none lost


def test_who_queues_the_log() -> None:
    """The frontend, the launcher and the engine queue: whatever stderr does, the streams, the supervision and the step
    loop run on, and each ends through `Exit`. The launcher logs directly until its drain handlers replace
    `exit_on_stop`'s, which leave by `os._exit`; the engine until it is built, for a start that crashes or is killed.
    The pool's workers write directly: the launcher kills them at a stop, so a queue would lose their last lines."""
    import inspect

    from llm_mini_infer import launcher
    from llm_mini_infer.api import server
    from llm_mini_infer.engine import process
    from llm_mini_infer.vision import pool

    for entry in (server.frontend_main, launcher.serve, process.engine_main):
        src = inspect.getsource(entry)
        assert src.count("queued=True") == 1 and "with Exit(" in src, entry
    src = inspect.getsource(launcher.serve)
    assert src.index("prepare(cfg") < src.index("queued=True") < src.index("signal.signal(signal.SIGTERM, on_signal)")
    src = inspect.getsource(process.engine_main)
    assert src.index("EngineLoop(cfg") < src.index("queued=True") < src.index("_pin(")
    assert "queued=True" not in inspect.getsource(pool)


def test_lines_dropped_with_nothing_logged_afterwards_are_counted_at_the_writers_stop(monkeypatch) -> None:
    """The count of dropped lines is written even when nothing is logged after them: the stop queues a note for the
    lines dropped since the last one, after the lines that waited and before it ends."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    gate = Gate()
    monkeypatch.setattr(sys, "stderr", gate)
    log = logging.getLogger("test.log_queue")
    pad = "x" * 40
    extra = 300
    writer = None
    try:
        writer = setup_logging("info", "frontend-0", queued=True)
        front = root.handlers[0]
        assert isinstance(front, Queued) and writer is not None
        log.info("line %d %s", 0, pad)
        deadline = time.monotonic() + 5
        while front.queue.qsize() and time.monotonic() < deadline:
            time.sleep(0.001)
        for k in range(1, LOG_QUEUE_LINES + extra + 1):
            log.info("line %d %s", k, pad)
        assert front.dropped == extra
        gate.opened.set()
        assert writer.stop() is True
        assert front.dropped == 0 and writer._thread is None
        assert writer.stop() is True  # idempotent
    finally:
        gate.opened.set()
        if writer is not None:
            writer.stop()
        root.handlers[:], root.level = saved
    assert re.fullmatch(rf"WARNING .* \[frontend-0\] {extra} log lines were dropped: stderr took none while "
                        rf"{LOG_QUEUE_LINES} lines were queued\n", gate.lines[-1])
    got = [LINE.fullmatch(x) for x in gate.lines[:-1]]
    assert all(m is not None for m in got)
    assert [int(m[2]) for m in got] == list(range(LOG_QUEUE_LINES + 1))  # the lines before it, in order


def test_a_stderr_that_takes_nothing_does_not_hold_the_writers_stop_for_good(monkeypatch) -> None:
    """With stderr blocked for good, the stop gives up after `LOG_STOP_S` (here 0.3 s) and says so (False), without the
    lines. An exit after it would still wait for the line the writer is writing, in logging's own shutdown and in the
    interpreter's last flush: `Exit` ends such a process."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    gate = Gate()
    monkeypatch.setattr(sys, "stderr", gate)
    monkeypatch.setattr(logutil, "LOG_STOP_S", 0.3)
    log = logging.getLogger("test.log_queue")
    writer = None
    try:
        writer = setup_logging("info", "frontend-0", queued=True)
        assert writer is not None
        for k in range(5):
            log.info("line %d", k)
        t = time.monotonic()
        assert writer.stop() is False
        assert time.monotonic() - t < 1.0
        assert gate.lines == []
    finally:
        gate.opened.set()
        if writer is not None and writer._thread is not None:
            writer._thread.join(5)
        root.handlers[:], root.level = saved


LEAVER = r"""
import logging, sys, warnings
from llm_mini_infer.logutil import Exit, setup_logging

how, n = sys.argv[1], int(sys.argv[2])
writer = setup_logging("critical" if how == "fails-at-critical" else "info", how, queued=True)
log = logging.getLogger("child")
with Exit(writer, lambda exc: f"failed: {type(exc).__name__}\n  at a frame\n") as leaving:
    for k in range(n):
        log.info("line %d", k)
    if how.startswith("fails"):
        raise ValueError("a message")
    if how == "exits-3":
        sys.exit(3)
    if how == "exits":
        sys.exit()
    if how == "returns-1":
        leaving.code = 1
    if how == "warns":
        warnings.warn("two\nlines", stacklevel=1)
log.info("after")
sys.exit(leaving.code)
"""
# how: its exit code
LEAVES = {"returns": 0, "returns-1": 1, "exits": 0, "exits-3": 3, "fails": 1, "fails-at-critical": 1, "warns": 0}


def leave(how: str, lines: int, stderr) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", LEAVER, how, str(lines)], stderr=stderr)


def test_a_process_whose_stderr_takes_nothing_exits_with_its_own_code() -> None:
    """On a pipe that is full and that nobody reads, with a few lines queued and with the queue full, every way out of
    `Exit` ends the process within `LOG_STALL_S` and a moment, with the exit code it has when stderr is read. Python's
    own exit would wait for ever, and the writer's bound alone is `LOG_STOP_S`."""
    r, w = full_pipe()
    procs = {}
    try:
        t0 = time.monotonic()
        for how in LEAVES:
            for lines in (3, LOG_QUEUE_LINES + 100):
                procs[how, lines] = leave(how, lines, w)
        codes = {key: p.wait(30) for key, p in procs.items()}
        took = time.monotonic() - t0
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()
        os.close(r)
        os.close(w)
    assert codes == {(how, lines): LEAVES[how] for how, lines in procs}
    assert took < logutil.LOG_STOP_S - 1, took


def test_a_process_whose_stderr_is_read_writes_every_line_before_it_exits() -> None:
    """The same ways out on a stderr that is read: every line, in order, the last ones included (a failure's report, at
    the log level `critical` too; a warning on one line; a line logged after the block), and the same exit codes."""
    n = 5000
    procs = {how: leave(how, n, subprocess.PIPE) for how in LEAVES}
    warned = LEAVER[:LEAVER.index("warnings.warn(")].count("\n") + 1
    tails = {"returns": ["INFO after"], "returns-1": ["INFO after"], "exits": [], "exits-3": [],
             "fails": ["CRITICAL failed: ValueError", "  at a frame"],
             "fails-at-critical": ["CRITICAL failed: ValueError", "  at a frame"],
             "warns": [f"WARNING <string>:{warned}: UserWarning: two lines", "INFO after"]}
    with ThreadPoolExecutor(len(procs)) as pool:  # all read at once: a pipe that waits its turn reads as stuck
        errs = dict(zip(procs, pool.map(lambda p: p.communicate(timeout=60)[1].decode(), procs.values()), strict=True))
    for how, p in procs.items():
        err = errs[how]
        got = [re.sub(r"^(\w+) \d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \[[\w-]+\] ", r"\1 ", x) for x in err.splitlines()]
        lines = [] if how == "fails-at-critical" else [f"INFO line {k}" for k in range(n)]
        assert got == lines + tails[how], (how, got[-5:])
        assert p.returncode == LEAVES[how], how


def test_a_process_whose_stderr_is_closed_exits_with_its_own_code() -> None:
    """With stderr's reader gone (the log's collector ended), a line fails instead of waiting. The exit code stays the
    process's own; Python's exit, on its last flush of stderr, would make it 120."""
    r, w = os.pipe()
    os.close(r)
    try:
        procs = {how: leave(how, 3, w) for how in LEAVES}
    finally:
        os.close(w)
    assert {how: p.wait(30) for how, p in procs.items()} == LEAVES


# A process whose stderr waits at the first of five lines until `Exit` stops the writer. Then lines are logged behind
# the stop's sentinel, in the writer thread itself (as a finalizer may) and in the thread that waits for it
LATE = r"""
import io, logging, math, os, signal, sys, threading, time
from llm_mini_infer import logutil

how = sys.argv[1]
log, err, stopping, first = logging.getLogger("child"), sys.stderr, threading.Event(), [1]


class Stderr(io.TextIOBase):
    def write(self, s):
        if first:
            first.clear()
            stopping.wait()
            while writer.queue.qsize() < 5:  # the other four lines, and the stop's sentinel
                time.sleep(0.01)
            for _ in range(20 if how == "dropped" else 1):
                log.info("in the writer thread")
            if how in ("taken", "stuck"):
                os.kill(os.getpid(), signal.SIGUSR1)
                while writer.queue.qsize() < 7:  # and these two, all behind the line being written
                    time.sleep(0.01)
        if how.startswith("stuck") and ("signal handler" in s or "after" in s):
            time.sleep(60)
        return err.write(s)


signal.signal(signal.SIGUSR1, lambda *a: log.info("in a signal handler"))
if how == "dropped":
    logutil.LOG_QUEUE_LINES = 5
sys.stderr = Stderr()
writer = logutil.setup_logging("info", "p", queued=True)
sys.stderr = err
if how in ("stuck", "stuck-after", "busy-after"):  # as `select` sees it: a full pipe
    from tests.support.api_util import full_pipe

    full = full_pipe()
    Stderr.fileno = lambda self: full[1]
with logutil.Exit(writer, repr, by=lambda: stopping.set() or math.inf) as leaving:
    for k in range(5):
        log.info("line %d", k)
    leaving.code = 7
if how == "busy-after":
    threading.Timer(0.5, os.close, [full[0]]).start()  # the pipe takes writes again
if how.endswith("after"):
    log.info("after")
    log.info("after")
sys.exit(leaving.code)
"""


@pytest.mark.parametrize("how", ["taken", "dropped", "stuck", "stuck-after", "busy-after"])
def test_lines_logged_while_the_writer_stops(how) -> None:
    """A line logged during the stop is written, or counted where the queue is full. One that stderr does not take,
    logged then or after the stop, holds up nobody for longer than `LOG_STALL_S`: the process ends with its own exit
    code."""
    t0 = time.monotonic()
    out = subprocess.run([sys.executable, "-c", LATE, how], capture_output=True, text=True, timeout=30, cwd=ROOT)
    late = {"taken": ["in the writer thread", "in a signal handler"], "stuck": ["in the writer thread"],
            "stuck-after": ["in the writer thread"], "busy-after": ["in the writer thread", "after", "after"],
            "dropped": ["20 log lines were dropped: stderr took none while 5 lines were queued"]}
    got = [line.split("] ", 1)[1] for line in out.stderr.splitlines()]
    assert got == [f"line {k}" for k in range(5)] + late[how], out.stderr
    assert out.returncode == 7 and time.monotonic() - t0 < logutil.LOG_STOP_S - 1


def test_a_process_whose_stderr_takes_nothing_still_starts_others() -> None:
    """The launcher respawns image workers while its writer waits in a write: multiprocessing flushes `sys.stderr`
    before each start, so the writer has a buffer of its own (`logutil._own_stderr`)."""
    code = ("import logging, multiprocessing as mp, os, time\n"
            "from llm_mini_infer.logutil import setup_logging\n"
            "setup_logging('info', 'launcher', queued=True)\n"
            "queue = logging.getLogger().handlers[0].queue\n"
            "logging.getLogger('child').info('a line')\n"
            "while queue.qsize():\n    time.sleep(0.01)\n"
            "time.sleep(0.1)\n"  # the writer took the line and waits
            "p = mp.get_context('fork').Process(target=os._exit, args=(7,))\n"
            "p.start()\np.join()\nos._exit(p.exitcode)\n")
    r, w = full_pipe()
    p = subprocess.Popen([sys.executable, "-c", code], stderr=w)
    try:
        assert p.wait(10) == 7
    finally:
        p.kill()
        p.wait()
        os.close(r)
        os.close(w)


def test_settle_waits_for_the_lines_queued_and_not_for_a_stuck_stderr(monkeypatch) -> None:
    """`logutil.settle`, before another process is told to write its stacks to the same stderr: it returns once stderr
    took the lines queued before it, or after its bound."""
    class Slow(Gate):
        def write(self, s: str) -> int:
            time.sleep(0.02)
            return super().write(s)

    root = logging.getLogger()
    saved = root.handlers[:], root.level
    gate = Slow()
    monkeypatch.setattr(sys, "stderr", gate)
    log = logging.getLogger("test.log_queue")
    logutil.settle()  # a process that logs directly: nothing to wait for
    writer = None
    try:
        writer = setup_logging("info", "launcher", queued=True)
        log.info("line %d", 0)
        t = time.monotonic()
        logutil.settle(0.1)
        assert 0.1 <= time.monotonic() - t < 1.0 and gate.lines == []
        gate.opened.set()
        for k in range(1, 5):
            log.info("line %d", k)
        logutil.settle(10)
        assert len(gate.lines) == 5
    finally:
        gate.opened.set()
        if writer is not None:
            writer.stop()
        root.handlers[:], root.level = saved


class Flaky(io.TextIOBase):
    """A stderr whose first `n` writes raise `exc`, then takes lines."""

    def __init__(self, n: int, exc: BaseException) -> None:
        self.n, self.exc = n, exc
        self.lines: list[str] = []

    def write(self, s: str) -> int:
        if self.n:
            self.n -= 1
            raise self.exc
        self.lines.append(s)
        return len(s)

    def flush(self) -> None:
        pass


@pytest.mark.parametrize("exc", [ValueError("I/O operation on closed file."), OSError(5, "Input/output error")],
                         ids=["ValueError", "OSError"])
def test_the_writer_lives_on_past_a_write_that_raises(monkeypatch, exc) -> None:
    """A write that raises loses that line, and the writer thread writes the lines after it. Logging's own report of
    the failure goes to the same stderr and raises there too; `Handler.handleError` takes an OSError itself (that case
    pins what holds already), so a ValueError is the one the writer's own guard keeps from ending the thread."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    flaky = Flaky(2, exc)  # the line's write, then the report's first write
    monkeypatch.setattr(sys, "stderr", flaky)
    monkeypatch.setattr(logutil, "LOG_STOP_S", 2.0)
    log = logging.getLogger("test.log_queue")
    writer = None
    try:
        writer = setup_logging("info", "frontend-0", queued=True)
        for k in range(3):
            log.info("line %d x", k)
        deadline = time.monotonic() + 5
        while len(flaky.lines) < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert writer._thread.is_alive()
    finally:
        if writer is not None:
            writer.stop()
        root.handlers[:], root.level = saved
    assert [int(LINE.fullmatch(x)[2]) for x in flaky.lines] == [1, 2]


def test_a_pinned_frontends_writer_goes_on_the_spare_cores_else_on_its_own_core() -> None:
    """`api.server.place_writer`: the cores the engine and the frontend leave; with none, or when that fails, the
    frontend's own core, never the process's whole mask (where the engine runs)."""
    from llm_mini_infer.api import server

    class Writer:
        def __init__(self, refuse: tuple = ()) -> None:
            self.placed: list[set[int]] = []
            self.refuse = refuse

        def place(self, cpus: set[int]) -> None:
            if set(cpus) in self.refuse:
                raise OSError(22, "Invalid argument")
            self.placed.append(set(cpus))

    for rest, refuse, want in (({8, 9}, (), [{8, 9}]), (set(), (), [{3}]), ({8, 9}, ({8, 9},), [{3}]),
                               (set(), ({3},), [])):
        w = Writer(refuse)
        server.place_writer(w, 3, rest)
        assert w.placed == want, (rest, refuse)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="no thread affinity on this platform")
def test_the_writer_thread_runs_on_the_cores_it_is_placed_on(monkeypatch) -> None:
    """The frontend places its log's writer on the cores the engine and the frontend leave (`api.server`): the writer
    thread's own affinity, not the process's."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    writer = None
    try:
        writer = setup_logging("info", "frontend-0", queued=True)
        mine = os.sched_getaffinity(0)
        one = {min(mine)}
        writer.place(one)
        assert os.sched_getaffinity(writer._thread.native_id) == one and os.sched_getaffinity(0) == mine
    finally:
        if writer is not None:
            writer.stop()
        root.handlers[:], root.level = saved
