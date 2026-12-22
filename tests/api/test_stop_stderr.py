"""A stop and the server's stderr, through the real server (the fake runner): a stderr that nobody reads holds up
neither the drain, nor the exit code, nor the processes' end, and with one that is read every process logs to its last
line."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from ..support.api_util import PipedServer, full_pipe, running_group
from ..support.fixtures import require_qwen
from ..support.paths import ROOT

LOG = {"observability": {"log_level": "info", "log_requests": True}}


@pytest.fixture(autouse=True)
def buffered_stderr(monkeypatch) -> None:
    """The children buffer stderr, as Python does by default. CI and the image set PYTHONUNBUFFERED; without the buffer
    a stderr that is full or closed has fewer ways to harm a process."""
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)


def chat(tokens: int, **kw) -> dict:
    return {"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": tokens, **kw}


class Streamed(threading.Thread):
    """One streamed request: its events, and when its response ended."""

    def __init__(self, srv: PipedServer, tokens: int) -> None:
        super().__init__(daemon=True)
        self.srv, self.body = srv, chat(tokens, stream=True)
        self.events: list[str] = []
        self.started, self.ended = threading.Event(), 0.0

    def run(self) -> None:
        c = self.srv.conn()
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(self.body), {"content-type": "application/json"})
            for line in c.getresponse():
                if line.startswith(b"data: "):
                    self.events.append(line[6:].decode().strip())
                    self.started.set()
        finally:
            self.ended = time.monotonic()
            c.close()


def group_gone(pgid: int, timeout: float) -> bool:
    """Whether every process of the group ends within `timeout`."""
    deadline = time.monotonic() + timeout
    while running_group(pgid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


@pytest.mark.serial
@pytest.mark.parametrize("how", ["sigterm", "sigterm-to-the-group", "sigterm-twice", "the-engine-dies"])
def test_a_stop_does_not_wait_for_a_stderr_that_nobody_reads(tmp_path, how) -> None:
    """stderr is a full pipe, so any process that writes a line itself waits for ever. SIGTERM, to the launcher or to
    the whole process group (a supervisor's way), still drains: `/health` turns 503 at once, the stream in flight
    completes and the launcher exits 0. After a second signal, or with the engine dead, the stream fails and the
    launcher exits 1. The processes end within 10 s of the stream, all of them."""
    srv = PipedServer(require_qwen(), tmp_path, step_ms=5, extra=LOG)
    with srv.start():
        engine = int(re.search(r"engine ready in .*pid (\d+)\)", srv.log_path.read_text())[1])
        srv.stop_reading()
        stream = Streamed(srv, 400)  # two seconds
        stream.start()
        assert stream.started.wait(10)
        t0 = time.monotonic()
        if how == "the-engine-dies":
            os.kill(engine, signal.SIGKILL)
        else:
            (os.killpg if how == "sigterm-to-the-group" else os.kill)(srv.proc.pid, signal.SIGTERM)
            while srv.get("/health")[0] != 503:
                assert time.monotonic() - t0 < 1
                time.sleep(0.02)
        if how == "sigterm-twice":
            os.kill(srv.proc.pid, signal.SIGTERM)
        code = srv.proc.wait(40)
        ended = time.monotonic()
        stream.join(5)
        assert group_gone(srv.pgid, 2)
    whole = how in ("sigterm", "sigterm-to-the-group")
    assert code == (0 if whole else 1)
    assert stream.events[-1] == "[DONE]" and any('"error"' in e for e in stream.events) is not whole
    assert any('"finish_reason":"length"' in e.replace(" ", "") for e in stream.events) is whole
    assert ended - stream.ended < 10, (ended - stream.ended, stream.ended - t0)


@pytest.mark.serial
def test_a_clean_stop_logs_to_the_last_line_and_the_engine_logs_nothing_while_it_serves(tmp_path) -> None:
    """With stderr read, each process's queued log reaches it whole: a line for every request, the frontend's drain,
    the engine's end, the launcher's exit code as the last line. Between its start and the stop the engine logs nothing,
    over some hundred requests at the default level, so its log's writer thread never wakes beside the step loop."""
    srv = PipedServer(require_qwen(), tmp_path, extra=LOG)
    with srv.start():
        with ThreadPoolExecutor(16) as pool:
            done = list(pool.map(lambda i: srv.post("/v1/chat/completions", chat(8, seed=i))[0], range(300)))
        assert done == [200] * 300 and srv.stop() == 0
    lines = srv.log_path.read_text().splitlines()
    assert sum("[frontend-0] request id=" in x for x in lines) == 300
    engine = [x.split("[engine] ", 1)[1] for x in lines if "[engine] " in x]
    assert engine[-2].startswith("shutdown requested") and engine[-1].startswith("engine loop stopped after")
    ready = next(i for i, x in enumerate(lines) if "[launcher] ready in " in x)
    assert sum("[engine] " in x for x in lines[ready:]) == 2, lines[ready:]
    # two processes' lines come in order only where one waited for the other's end
    for order in (["SIGTERM: draining", "frontends drained", "stopped (exit code 0)"],
                  ["[frontend-0] drained", "frontends drained", "stopped (exit code 0)"],
                  ["engine loop stopped after", "stopped (exit code 0)"]):
        at = [next(i for i, x in enumerate(lines) if text in x) for text in order]
        assert at == sorted(at) and at[-1] == len(lines) - 1, lines[ready:]


def test_a_port_in_use_fails_the_start_with_its_message(tmp_path) -> None:
    """The frontend's start fails: its error names the port's trouble (the frontend's later errors come without their
    messages), and the launcher exits 1."""
    srv = PipedServer(require_qwen(), tmp_path, extra=LOG)
    with socket.socket() as held:
        held.bind(("127.0.0.1", srv.port))
        held.listen()
        srv.launch()
        try:
            assert srv.proc.wait(60) == 1
        finally:
            srv.stop()
    log = srv.log_path.read_text()
    assert "ERROR" in log and "[frontend-0] the frontend failed to start\nTraceback (most recent call last):\n" in log
    assert re.search(r"^OSError: .*[Aa]ddress already in use", log, re.M), log[-3000:]
    assert log.splitlines()[-1].endswith("[launcher] stopped (exit code 1)")


def test_a_stop_before_the_drain_does_not_wait_for_a_stderr_that_nobody_reads() -> None:
    """`launcher.exit_on_stop` (a model download runs) says why it exits only if stderr takes the line at once."""
    code = ("import time\nfrom llm_mini_infer.launcher import exit_on_stop\nexit_on_stop()\n"
            "print('ready', flush=True)\ntime.sleep(60)\n")
    r, w = full_pipe()
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=w, text=True, cwd=ROOT)
    try:
        assert p.stdout.readline().strip() == "ready"
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(10) == 143 and time.monotonic() - t0 < 2
    finally:
        with contextlib.suppress(ProcessLookupError):
            p.kill()
        p.wait()
        p.stdout.close()
        os.close(r)
        os.close(w)
