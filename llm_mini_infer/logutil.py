from __future__ import annotations

import atexit
import contextlib
import logging
import math
import os
import select
import sys
import textwrap
import time
import traceback
import warnings
from collections.abc import Callable
from typing import Any

_CAUSE = "\nThe above exception was the direct cause of the following exception:\n\n"  # traceback's own words
_CONTEXT = "\nDuring handling of the above exception, another exception occurred:\n\n"
LOG_QUEUE_LINES = 10_000  # the lines (a count, not bytes) a queued process's writer may fall behind by (`Queued`)
LOG_STOP_S = 10.0  # at a queued process's exit, how long its writer may take to write what is queued
LOG_STALL_S = 2.0  # and how long stderr may take no line, meanwhile or afterwards, before it is given up (`Exit`)
LOG_SETTLE_S = 0.25  # how long `settle` waits for the lines queued to be written


class WithoutMessages(logging.Filter):
    """A logged exception (`log.exception`, uvicorn's "Exception in ASGI application") by its types and frames alone
    (`traceback_without_messages`): in the processes that handle requests, an exception's message can quote one."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = traceback_without_messages(record.exc_info[1]).rstrip()
            record.exc_info = None
        return True


_TYPES: dict[str, type] = {}


def _types() -> dict[str, type]:
    """`Queued` and `_Writer`, defined on first use: only a process that queues its log loads `logging.handlers` and
    `queue` for them; the pool workers' imports stay as they were."""
    if not _TYPES:
        import logging.handlers
        import queue

        class Queued(logging.handlers.QueueHandler):
            """A process's log lines handed to a writer thread (`setup_logging(queued=True)`), so a stderr that stops
            reading blocks that thread and never the caller: a frontend's event loop, the engine's step loop, the
            launcher's supervision. At most `LOG_QUEUE_LINES` lines wait (a count of lines: a line's length is the
            caller's); past that a line is dropped and counted, and one WARNING with the count is queued after the
            lines already waiting, where those dropped would have been: before the next line that finds room, or at the
            writer's stop. The lines keep their order, and each is written whole by one write, as a direct handler
            writes it. A process killed (SIGKILL) loses the lines still queued.

            The queue is a `SimpleQueue`: its put never waits, and may interrupt another put of the same thread (a
            finalizer that logs)."""

            def __init__(self, q: queue.SimpleQueue):
                super().__init__(q)
                self.dropped = 0
                self.queued = self.written = 0  # the lines put into the queue, and those stderr took
                self.direct: logging.Handler | None = None  # writes the lines after a stop that wrote all before them
                self.stuck = False  # and stderr then took none for `LOG_STALL_S`

            def note(self) -> logging.LogRecord:
                """The WARNING that counts the lines dropped since the last one (under the handler's lock)."""
                dropped, self.dropped = self.dropped, 0  # first: a finalizer that logs below finds nothing to count
                msg = "%d log lines were dropped: stderr took none while %d lines were queued"
                return self.prepare(logging.LogRecord(__name__, logging.WARNING, __file__, 0, msg,
                                                      (dropped, LOG_QUEUE_LINES), None))

            def enqueue(self, record: logging.LogRecord) -> None:  # under the handler's lock (`Handler.handle`)
                if self.direct is not None:  # the caller writes it; if it would wait, this line and the next are lost
                    self.stuck = self.stuck or not takes_a_line(self.direct.stream, LOG_STALL_S)
                    if not self.stuck:
                        self.direct.handle(record)
                    return
                if self.dropped and self.queue.qsize() < LOG_QUEUE_LINES:
                    self.put_note()
                if self.queue.qsize() < LOG_QUEUE_LINES:
                    self.queue.put(record)
                    self.queued += 1
                else:
                    self.dropped += 1

            def put_note(self) -> None:
                self.queue.put(self.note())
                self.queued += 1

            def settle(self, most_s: float) -> None:
                due, end = self.queued, time.monotonic() + most_s
                while self.written < due and time.monotonic() < end:
                    time.sleep(0.002)

        class _Writer(logging.handlers.QueueListener):
            """`Queued`'s writer thread. Its `stop`, at the process's exit, has it write every line queued, those logged
            meanwhile and the count of any dropped, and gives up on a stderr that does not take them. The thread then
            still waits in its write, and so would the interpreter's own exit: `Exit` ends such a process."""

            def __init__(self, q: queue.SimpleQueue, handler: logging.Handler, front: Queued):
                super().__init__(q, handler)
                self.front = front
                self.whole = False  # the stop's answer

            def dequeue(self, block: bool) -> Any:
                """The next line; the stop's sentinel, which ends the thread, only once no line is behind it. Lines
                logged during the stop (another thread, a signal handler, a finalizer in this thread) are so written
                here, under the stop's deadline, and never by a caller that a stuck stderr would hold."""
                front = self.front
                while (record := self.queue.get()) is self._sentinel:
                    with front.lock:
                        if front.dropped:
                            front.put_note()
                        front.direct = self.handlers[0]  # first: from here on, no line can be queued
                        if not self.queue.qsize():
                            break
                        front.direct = None
                        self.queue.put(record)
                return record

            def handle(self, record: logging.LogRecord) -> None:
                # a write that raised past logging's own report (`Handler.handleError` takes only OSError): that line
                # is lost, and the thread lives on to write the next
                with contextlib.suppress(Exception):
                    super().handle(record)
                self.front.written += 1

            def place(self, cpus: set[int]) -> None:
                """Run the writer thread on `cpus` (Linux: a thread's own affinity)."""
                os.sched_setaffinity(self._thread.native_id, cpus)

            def stop(self, by: float = math.inf, stall_s: float = math.inf) -> bool:
                """End the thread once it wrote every line: True, and a line logged later is written directly. False
                when it gave up: after `LOG_STOP_S`, at `by` (`time.monotonic`; it has a moment even past it), or after
                `stall_s` in which stderr took no line. Once: a later stop (the process's exit) returns the same."""
                if self._thread is None:
                    return self.whole
                front, start = self.front, time.monotonic()
                by = max(start + 0.25, min(by, start + LOG_STOP_S))
                self.queue.put(self._sentinel)
                written, since = front.written, start
                while self._thread.is_alive():
                    now = time.monotonic()
                    if front.written != written:
                        written, since = front.written, now
                    left = min(by, since + stall_s) - now
                    if left <= 0:
                        break
                    self._thread.join(min(left, 0.05))
                self.whole = not self._thread.is_alive()
                self._thread = None
                return self.whole

        _TYPES.update(Queued=Queued, _Writer=_Writer)
    return _TYPES


def __getattr__(name: str) -> type:  # `logutil.Queued` and `logutil._Writer`, as `_types` defines them
    if name in ("Queued", "_Writer"):
        return _types()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def setup_logging(level: str, process: str, without_messages: bool = False, queued: bool = False) -> Any:
    """One format for every process: `INFO 10-03 14:00:00.123 [engine] message`. `without_messages`: logged
    exceptions without their messages (`WithoutMessages`), for the processes that handle requests' contents. `queued`:
    the lines go through `Queued` to a writer thread (returned), and Python's warnings with them (`_log_warning`); the
    process leaves through `Exit`, or its exit stops the writer, which has `LOG_STOP_S` to write every line.

    Who queues: the frontend; the launcher from the moment it takes stop signals (`launcher.serve`; before that a signal
    ends it by `os._exit`, which would lose what is queued); the engine once it serves (a start that crashes or is
    killed would lose its last lines). The pool's workers write directly: the launcher kills them at a stop."""
    handler = logging.StreamHandler(_own_stderr() if queued else sys.stderr)
    handler.setFormatter(logging.Formatter(f"%(levelname)s %(asctime)s.%(msecs)03d [{process}] %(message)s",
                                           datefmt="%m-%d %H:%M:%S"))
    front: logging.Handler = handler
    writer = None
    if queued:
        import queue

        types = _types()
        q: queue.SimpleQueue = queue.SimpleQueue()
        front = types["Queued"](q)
        writer = types["_Writer"](q, handler, front)
        writer.start()
        atexit.register(writer.stop)
        warnings.showwarning = _log_warning
    if without_messages:
        front.addFilter(WithoutMessages())
    root = logging.getLogger()
    root.handlers[:] = [front]
    root.setLevel(level.upper())
    # huggingface_hub's HTTP client (httpx2) logs every request of a download at INFO (llm_mini_infer.hub logs the
    # download)
    for noisy in ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx2", "httpcore2"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))
    return writer


def takes_a_line(stderr: Any, within_s: float = 0.0) -> bool:
    """Whether `stderr` (a file or a descriptor) takes a line without a wait, now or `within_s` from now: a pipe that
    nobody reads fills up. A line longer than the room `select` stands for (a page, on Linux) could still wait. True
    for what is no file (a test's)."""
    try:
        return bool(select.select((), (stderr,), (), within_s)[1])
    except (OSError, TypeError, ValueError):
        return True


def _own_stderr() -> Any:
    """stderr through a buffer of its own, for a writer thread. A write that waits holds its buffer's lock, and
    multiprocessing flushes `sys.stderr` each time it starts a process (the launcher respawns the image workers): with
    one buffer for both, that would wait for stderr's reader too. `sys.stderr` itself where it is no file (a test's)."""
    try:
        return open(sys.stderr.fileno(), "w", buffering=1, encoding=sys.stderr.encoding,
                    errors=sys.stderr.errors, closefd=False)
    except (AttributeError, OSError, ValueError):
        return sys.stderr


def _log_warning(message: Any, category: type[Warning], filename: str, lineno: int, file: Any = None,
                 line: str | None = None) -> None:
    """`warnings.showwarning` in a process whose log is queued, where Python's own would write to stderr and wait for
    its reader: a warning is a log line, on one line."""
    if file is not None:
        file.write(warnings.formatwarning(message, category, filename, lineno, line))
        return
    logging.getLogger("py.warnings").warning("%s:%d: %s: %s", filename, lineno, category.__name__,
                                             " ".join(str(message).split()))


def settle(most_s: float = LOG_SETTLE_S) -> None:
    """Wait until the lines this process has queued are on stderr, `most_s` at the most: before another process is told
    to write there (its stacks), which could otherwise come before them or in the middle of one, and before a step that
    may crash this process, which would lose them. A process that logs directly has nothing to wait for."""
    for handler in logging.getLogger().handlers:
        if hasattr(handler, "settle"):
            handler.settle(most_s)


class Exit:
    """The rest of the life of a process whose log is queued, as a `with` block: it ends within a bound whatever stderr
    does, and with the exit code it has when stderr is read.

    Every way out goes through the block's end: its last line (`code`, 0 unless set), a SystemExit (its own code) and
    any other exception (1), which is logged as `failed(exc)` says: Python's report of it would go to stderr past the
    queue. The writer then stops: at `by()` (`time.monotonic`) at the latest, or after `LOG_STALL_S` in which stderr
    took no line. If it wrote every line, the process exits as any does. If it gave up, the process ends here, by
    `os._exit`: Python's own exit would wait for the stuck write twice, in logging's shutdown and in the last flush of
    stderr.

    `writer` None: the process logs directly so far, and leaves as Python does, or by `engine_main`'s own `os._exit`
    when a failed start leaves a thread at work."""

    def __init__(self, writer: Any, failed: Callable[[BaseException], str], by: Callable[[], float] = lambda: math.inf):
        self.writer, self.failed, self.by = writer, failed, by
        self.code = 0

    def __enter__(self) -> Exit:
        return self

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        if self.writer is None:
            return
        code = self.code
        if isinstance(exc, SystemExit) and isinstance(exc.code, int | None):
            code = exc.code or 0
        elif exc is not None:
            # critical: at every log level, as Python's own report
            logging.getLogger(__name__).critical("%s", self.failed(exc).rstrip())
            code = 1
        if not self.writer.stop(self.by(), LOG_STALL_S):
            os._exit(code)
        try:
            sys.stderr.flush()  # holds something only if stderr's reader is gone: logging's reports of the lines lost
        except (AttributeError, OSError, ValueError):
            sys.stderr = None  # or Python's exit fails on the same flush, and its code is 120
        if exc is not None:
            raise SystemExit(code) from None  # logged: nothing prints it again


def start_logging(process: str) -> None:
    """Before the configuration, and its log level, is read: INFO and up in `setup_logging`'s format, unless the
    process has a handler already (`logging.basicConfig`'s rule: the container's entrypoint set one, or a test captures
    the log). `setup_logging` replaces it once the configuration is read."""
    if not logging.getLogger().handlers:
        setup_logging("info", process)


def traceback_without_messages(exc: BaseException) -> str:
    """`exc`'s traceback as Python prints it (after those of the exceptions it was raised from or while handling; an
    exception group's members, numbered, after the group's own), but each exception named by its type alone: no message
    and no notes, which can quote what a request carried (a prompt, a schema, an output)."""
    chain: list[BaseException] = []
    e: BaseException | None = exc
    while e is not None and not any(e is seen for seen in chain):
        chain.append(e)
        e = e.__cause__ if e.__cause__ is not None else None if e.__suppress_context__ else e.__context__
    out = []
    for i, e in enumerate(reversed(chain)):
        if i:
            out.append(_CAUSE if e.__cause__ is not None else _CONTEXT)
        if e.__traceback__ is not None:
            out.append("Traceback (most recent call last):\n")
            out.extend(traceback.format_tb(e.__traceback__))
        t = type(e)
        out.append((t.__qualname__ if t.__module__ in ("builtins", "__main__") else f"{t.__module__}.{t.__qualname__}")
                   + "\n")
        if isinstance(e, BaseExceptionGroup):
            for j, member in enumerate(e.exceptions, 1):
                out.append(f"+---------------- {j} ----------------\n")
                out.append(textwrap.indent(traceback_without_messages(member), "| "))
            out.append("+------------------------------------\n")
    return "".join(out)


def traceback_with_messages(exc: BaseException) -> str:
    """`exc`'s traceback as Python prints it, for a start that fails: its message names what to fix."""
    return "".join(traceback.format_exception(exc))
