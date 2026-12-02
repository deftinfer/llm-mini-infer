from __future__ import annotations

import atexit
import contextlib
import logging
import os
import sys
import textwrap
import time
import traceback
from typing import Any

_CAUSE = "\nThe above exception was the direct cause of the following exception:\n\n"  # traceback's own words
_CONTEXT = "\nDuring handling of the above exception, another exception occurred:\n\n"
LOG_QUEUE_LINES = 10_000  # the lines (a count, not bytes) a queued process's writer may fall behind by (`Queued`)
LOG_STOP_S = 10.0  # at a queued process's exit, how long its writer may take to write what is queued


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
    """`Queued` and `_Writer`, defined on first use: only a process that queues its log (a frontend) loads
    `logging.handlers` and `queue` for them; the others' imports stay as they were."""
    if not _TYPES:
        import logging.handlers
        import queue

        class Queued(logging.handlers.QueueHandler):
            """A process's log lines handed to a writer thread (`setup_logging(queued=True)`), so a stderr that stops
            reading blocks that thread and never the caller: a frontend's event loop. At most `LOG_QUEUE_LINES` lines
            wait (a count of lines: a line's length is the caller's); past that a line is dropped and counted, and one
            WARNING with the count is queued after the lines already waiting, where those dropped would have been:
            before the next line that finds room, or at the writer's stop. The lines keep their order, and each is
            written whole by one write, as a direct handler writes it. A process killed (SIGKILL) loses the lines
            still queued."""

            def __init__(self, q: queue.Queue):
                super().__init__(q)
                self.dropped = 0

            def note(self) -> logging.LogRecord:
                """The WARNING that counts the lines dropped since the last one (under the handler's lock)."""
                msg = "%d log lines were dropped: stderr took none while %d lines were queued"
                return self.prepare(logging.LogRecord(__name__, logging.WARNING, __file__, 0, msg,
                                                      (self.dropped, LOG_QUEUE_LINES), None))

            def enqueue(self, record: logging.LogRecord) -> None:  # under the handler's lock (`Handler.handle`)
                if self.dropped:
                    try:
                        self.queue.put_nowait(self.note())
                    except queue.Full:
                        self.dropped += 1
                        return
                    self.dropped = 0
                try:
                    self.queue.put_nowait(record)
                except queue.Full:
                    self.dropped += 1

        class _Writer(logging.handlers.QueueListener):
            """`Queued`'s writer thread. Its stop (at the process's exit) writes every line queued and the count of any
            dropped since the last note, within `LOG_STOP_S`, then gives up on the rest. A stderr that never takes
            them still holds the exit after that (logging's own shutdown waits for the line the thread is writing), as
            a direct handler holds it, until the launcher kills the process at the end of its stop."""

            def __init__(self, q: queue.Queue, handler: logging.Handler, front: Queued):
                super().__init__(q, handler)
                self.front = front

            def handle(self, record: logging.LogRecord) -> None:
                # a write that raised past logging's own report (`Handler.handleError` takes only OSError): that line
                # is lost, and the thread lives on to write the next
                with contextlib.suppress(Exception):
                    super().handle(record)

            def place(self, cpus: set[int]) -> None:
                """Run the writer thread on `cpus` (Linux: a thread's own affinity)."""
                os.sched_setaffinity(self._thread.native_id, cpus)

            def stop(self) -> None:
                if self._thread is None:  # once: the process's exit stops it again
                    return
                deadline = time.monotonic() + LOG_STOP_S
                front = self.front
                front.acquire()
                try:
                    if front.dropped:
                        self.queue.put(front.note(), timeout=max(0.0, deadline - time.monotonic()))
                        front.dropped = 0
                    self.queue.put(self._sentinel, timeout=max(0.0, deadline - time.monotonic()))
                except queue.Full:
                    pass
                finally:
                    front.release()
                self._thread.join(max(0.0, deadline - time.monotonic()))
                self._thread = None

        _TYPES.update(Queued=Queued, _Writer=_Writer)
    return _TYPES


def __getattr__(name: str) -> type:  # `logutil.Queued` and `logutil._Writer`, as `_types` defines them
    if name in ("Queued", "_Writer"):
        return _types()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def setup_logging(level: str, process: str, without_messages: bool = False, queued: bool = False) -> Any:
    """One format for every process: `INFO 10-03 14:00:00.123 [engine] message`. `without_messages`: logged
    exceptions without their messages (`WithoutMessages`), for the processes that handle requests' contents. `queued`
    (the frontends): the lines go through `Queued` to a writer thread, stopped at the process's exit once it has written
    every line or `LOG_STOP_S` has passed (the writer, returned); the other processes write directly (the launcher exits
    by `os._exit` on a signal and the pool's workers are killed at a stop: a queue would lose their last lines)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(f"%(levelname)s %(asctime)s.%(msecs)03d [{process}] %(message)s",
                                           datefmt="%m-%d %H:%M:%S"))
    front: logging.Handler = handler
    writer = None
    if queued:
        import queue

        types = _types()
        q: queue.Queue = queue.Queue(LOG_QUEUE_LINES)
        front = types["Queued"](q)
        writer = types["_Writer"](q, handler, front)
        writer.start()
        atexit.register(writer.stop)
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
