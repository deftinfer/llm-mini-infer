"""A stop and the server's stderr, through the real server (the fake runner): a stderr that nobody reads holds up
neither the drain, nor the exit code, nor the processes' end, and with one that is read every process logs to its last
line."""

from __future__ import annotations

import contextlib
import itertools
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


# A library whose code still prints when the engine's interpreter ends, after every exit function that the process
# registered itself, and leaves out the last newline, as triton 3.9's report does. Python's own fatal error can then end
# the process, or a second SIGTERM (Python drops the process's handlers as it ends), or it hangs until the launcher's
# kill. The engine's start fails where the test says so. sitecustomize loads as Python starts
LIBRARY = """
import atexit, ctypes, multiprocessing, os, signal, threading, time


@atexit.register
def end():
    if multiprocessing.current_process().name == "llm-mini-infer-engine":
        os.write(2, b"library: leaked 4 instances!\\nSee its documentation")
        if os.environ["LIBRARY"] == "crashes":
            ctypes.pythonapi.Py_FatalError(b"a library's defect")
        if os.environ["LIBRARY"] == "is stopped":
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
        if os.environ["LIBRARY"] == "hangs":
            time.sleep(60)


if os.environ["ENGINE"].startswith("fails"):
    from llm_mini_infer.engine import process

    def build_runner(*_):
        if os.environ["ENGINE"] == "fails beside a thread":
            threading.Thread(target=time.sleep, args=(60,)).start()
        raise RuntimeError("no runner")

    process.build_runner = build_runner
"""


@pytest.mark.parametrize("library, engine", [
    *itertools.product(["reports", "is stopped", "crashes"], ["stops", "fails"]), ("hangs", "stops")])
def test_the_log_takes_what_a_library_prints_as_the_engine_ends_if_it_crashes_or_hangs(tmp_path, monkeypatch, library,
                                                                                       engine) -> None:
    """After a stop and after a failed start. The launcher logs it, with the signal's name; its last line is a line of
    its own."""
    (tmp_path / "sitecustomize.py").write_text(LIBRARY)
    monkeypatch.setenv("LIBRARY", library)
    monkeypatch.setenv("ENGINE", engine)
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{ROOT}")
    srv = PipedServer(require_qwen(), tmp_path, extra=LOG)
    ends, fails = {"crashes": "SIGABRT", "hangs": "SIGKILL"}.get(library), engine == "fails"
    with pytest.raises(RuntimeError, match="server exited") if fails else contextlib.nullcontext():
        srv.start()
    code = srv.stop()
    log = srv.log_path.read_text()
    assert code == fails and ("engine startup failed: RuntimeError: no runner" in log) is fails, log[-3000:]
    said = (rf"WARNING \S+ \S+ \[launcher\] llm-mini-infer-engine: {ends} as its interpreter ended; it printed\n"
            r"library: leaked 4 instances!\nSee its documentation"
            + (r"[^\n]*Fatal Python error: .*a library's defect" if library == "crashes" else "$"))
    assert bool(re.search(f"^{said}", log, re.M)) is ("leaked" in log) is bool(ends), log[-3000:]
    assert log.count("as its interpreter ended") == bool(ends), log[-3000:]
    assert re.fullmatch(rf"INFO \S+ \S+ \[launcher\] stopped \(exit code {code}\)", log.splitlines()[-1]), log[-3000:]


def test_a_failed_start_does_not_wait_for_a_thread_still_at_work(tmp_path, monkeypatch) -> None:
    """As a CUDA runner's compile beside the weights' load: the engine leaves at once with its exit code, before the
    launcher's kill."""
    (tmp_path / "sitecustomize.py").write_text(LIBRARY)
    monkeypatch.setenv("LIBRARY", "reports")
    monkeypatch.setenv("ENGINE", "fails beside a thread")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{ROOT}")
    srv = PipedServer(require_qwen(), tmp_path, extra=LOG)
    with pytest.raises(RuntimeError, match="server exited"):
        srv.start()
    code, log = srv.stop(), srv.log_path.read_text()
    assert code == 1 and "engine startup failed: RuntimeError: no runner" in log, log[-3000:]
    assert "engine did not stop" not in log and "as its interpreter ended" not in log, log[-3000:]


def test_a_stop_signal_ends_an_engine_whose_interpreter_ends(tmp_path) -> None:
    """Python drops the process's own handlers there. So an engine that hangs, its launcher gone, stops on SIGTERM."""
    code = ("import atexit, os, signal, sys, types\nfrom llm_mini_infer.engine import process\n\n\n"
            "class Late:\n    def __del__(self, kill=os.kill, pid=os.getpid(), term=signal.SIGTERM):\n"
            "        kill(pid, term)\n\n\nsignal.signal(signal.SIGTERM, lambda *_: None)\n"
            "atexit.register(process._stderr_aside, sys.argv[1])\n"
            "sys.modules['late'] = types.SimpleNamespace(late=Late())\n")
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == -signal.SIGTERM and p.stderr == "", (p.returncode, p.stderr[-3000:])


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
