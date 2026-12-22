"""Frontend process entry point: the ASGI app inside uvicorn, running on this process's own event loop.

uvicorn runs in-process (no worker processes of its own), so the frontend process is one HTTP server with one engine
link: `uvicorn.Server` with httptools on our uvloop, serving a socket we bind with SO_REUSEPORT. The server's own signal
handling is disabled; the launcher's signals are ours (`launcher`): SIGTERM drains with `server.drain_grace_s`
(`App.begin_drain`), SIGINT drains without it, SIGUSR1 fails the in-flight requests and stops at once
(`App.stop_now`). A frontend whose launcher is gone stops the same way.

Its log goes through a queue, so neither the event loop nor the process's exit waits for a reader of stderr
(`logutil.Queued`, `logutil.Exit`; the exit's deadline: `lifecycle.StopBudget`).
"""

from __future__ import annotations

import asyncio
import contextlib
import faulthandler
import logging
import os
import signal
import socket
from multiprocessing.connection import Connection
from typing import Any

import uvloop

from ..config import Config
from ..lifecycle import StopBudget
from ..logutil import Exit, setup_logging, traceback_with_messages, traceback_without_messages
from .app import App

log = logging.getLogger("llm_mini_infer.frontend")


def make_socket(host: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind((host, port))
    sock.listen(2048)
    sock.setblocking(False)
    return sock


class UvicornServer:
    def __init__(self, app: App, host: str, port: int, log_level: str, keep_alive_s: float = 5.0):
        import uvicorn

        class _Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):  # SIGTERM and SIGINT are ours (`_main`)
                yield

        self.sock = make_socket(host, port)
        self.server = _Server(uvicorn.Config(app, http="httptools", loop="none", lifespan="on", access_log=False,
                                             log_level=max(log_level, "warning", key=_level), log_config=None,
                                             timeout_keep_alive=keep_alive_s))

    async def serve(self) -> None:
        await self.server.serve(sockets=[self.sock])

    def stop(self) -> None:
        self.server.should_exit = True


def _level(name: str) -> int:
    return logging.getLevelName(name.upper()) if isinstance(name, str) else int(name)


async def _main(cfg: Config, ipc_path: str, ready: Connection | None, stop: StopBudget, pool_state: Any = None,
                spare: frozenset[int] = frozenset()) -> None:
    app = App(cfg, ipc_path, pool_state, spare)
    server = UvicornServer(app, cfg.server.host, cfg.server.port, cfg.observability.log_level, cfg.server.keep_alive_s)

    def on_ready() -> None:
        log.info("frontend serving on %s:%d", cfg.server.host, cfg.server.port)
        if ready is not None:
            ready.send("ready")
            ready.close()

    def drain(grace: float) -> None:
        stop.drain(grace + cfg.server.drain_timeout_s)
        app.begin_drain(grace)

    def stop_now() -> None:
        stop.drain(0.0)
        app.stop_now()

    app.on_ready = on_ready
    app.on_drained = server.stop
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, drain, cfg.server.drain_grace_s)
    loop.add_signal_handler(signal.SIGINT, drain, 0.0)
    loop.add_signal_handler(signal.SIGUSR1, stop_now)
    parent = os.getppid()

    def watch_parent() -> None:  # an orphaned frontend (the launcher killed) stops instead of serving on its own
        if os.getppid() != parent:
            log.error("the launcher is gone: stopping")
            stop_now()
        else:
            loop.call_later(1.0, watch_parent)

    loop.call_later(1.0, watch_parent)
    await server.serve()


def place_writer(writer: Any, own: int, rest: set[int]) -> None:
    """The pinned frontend's log writer thread (started before the pin, on the process's whole mask): on the cores the
    engine and the frontend leave, where it never takes turns with the event loop; with none left, or if that fails,
    on the frontend's own core, never where the engine runs."""
    for cpus in ([rest] if rest else []) + [{own}]:
        try:
            writer.place(cpus)
            return
        except (AttributeError, OSError) as exc:
            log.warning("could not place the frontend's log writer on CPUs %s: %s", sorted(cpus), exc)


def frontend_main(cfg: Config, ipc_path: str, ready: Connection | None, pool_state: Any = None) -> None:
    """Process entry point (spawned by the launcher; `pool_state`: the image pool's `vision.pool.PoolState`)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # until `_main` sets its handler: the launcher handles a Ctrl-C
    faulthandler.enable()  # a native crash prints every thread's stack
    faulthandler.register(signal.SIGUSR2, all_threads=True)  # and so does the launcher, for a start that hangs
    # queued: a stderr that stops reading blocks the log's writer thread, not the event loop every stream waits on
    writer = setup_logging(cfg.observability.log_level, "frontend-0", without_messages=True, queued=True)
    stop = StopBudget()

    def failed(exc: BaseException) -> str:
        if ready is None or ready.closed:  # it served (`on_ready`): the message can quote a request
            return f"the frontend failed (exception messages left out)\n{traceback_without_messages(exc)}"
        return f"the frontend failed to start\n{traceback_with_messages(exc)}"

    with Exit(writer, failed, by=lambda: stop.frontend_log):
        cpu = cfg.dev.server.cpu
        rest: set[int] | None = None  # pinned: the cores the engine and the frontend leave, for its helper threads
        if cpu is not None:
            try:
                allowed = os.sched_getaffinity(0)
                os.sched_setaffinity(0, {cpu})  # this thread (Linux): the event loop's
                log.info("frontend pinned to CPU %d", cpu)
                rest = allowed - {cpu, cfg.dev.engine.cpu}
            except (AttributeError, OSError) as exc:
                log.warning("could not pin the frontend to CPU %d: %s", cpu, exc)
            if rest is not None:
                place_writer(writer, cpu, rest)
        import gc

        gc.collect()
        gc.freeze()
        uvloop.run(_main(cfg, ipc_path, ready, stop, pool_state, frozenset(rest or ())))
