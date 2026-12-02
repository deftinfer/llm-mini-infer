"""Backpressure from a stalled frontend (architecture.md, "Frontend and engine messages"): the engine numbers its
StepOutputs, the frontend acknowledges them, and while it is too far behind nothing new is admitted until it catches
up."""

from __future__ import annotations

import shutil
import signal
import time
from collections.abc import Callable

import numpy as np
import zmq

from llm_mini_infer.api.engine_client import ACK_EVERY
from llm_mini_infer.config import Config
from llm_mini_infer.engine import ipc
from llm_mini_infer.engine.core import EngineCore
from llm_mini_infer.engine.messages import Ack, AddRequest, StepOutputs
from llm_mini_infer.engine.process import LAG_PAUSE, LAG_RESUME, EngineLoop

from ..support.harness import Harness, Spec, prompt_of


def test_a_paused_frontend_waits_and_resumes() -> None:
    specs = [Spec(rid=i, prompt_len=12, max_tokens=4, seed=10 + i) for i in range(3)]
    h = Harness(specs=[])
    h.specs = {s.rid: s for s in specs}
    h.sched.paused = True
    for spec in specs:
        h.add(spec)
    for _ in range(5):
        assert h.core.step() is None
    assert h.sched.num_running == 0 and h.sched.num_waiting == 3  # nothing admitted while paused
    h.sched.paused = False
    while h.core.busy:
        rep = h.core.step()
        if rep is not None:
            h.collect(rep)
    h.check()


def _outputs() -> StepOutputs:
    e64, e32 = np.zeros(0, np.int64), np.zeros(0, np.int32)
    return StepOutputs(step=1, rids=e64, n_new=e32, tokens=e32, finish=np.zeros(0, np.uint8), first_rids=e64,
                       first_cached=e32, first_t_admit_ns=e64, first_t_launch_ns=e64, first_runner_ns=e64,
                       t_sent_ns=0)


def test_the_engine_pauses_a_frontend_that_lags_and_resumes_it_on_acks() -> None:
    h = Harness(specs=[])
    path = ipc.ipc_dir()
    loop = EngineLoop(Config(), EngineCore(h.sched, h.runner), path)
    try:
        ctx = zmq.Context()
        pull = ctx.socket(zmq.PULL)
        pull.setsockopt(zmq.RCVTIMEO, 5000)
        pull.connect(ipc.frontend_output_addr(path))
        time.sleep(0.3)  # the connection attaches asynchronously (a send before would find no peer)
        for _ in range(LAG_PAUSE):
            loop._send(_outputs())
        assert not h.sched.paused  # LAG_PAUSE behind: not past it
        loop._send(_outputs())
        assert h.sched.paused and loop.pauses == 1
        loop._send(_outputs())
        assert loop.pauses == 1  # one pause, however far behind
        loop.on_ack(loop.sent_seq - LAG_RESUME - 1)
        assert h.sched.paused  # not yet within LAG_RESUME
        loop.on_ack(loop.sent_seq - LAG_RESUME)
        assert not h.sched.paused and loop._stats(None).backpressure_pauses == 1
        loop.on_ack(1)  # an older ack moves nothing back
        assert loop.acked_seq == loop.sent_seq - LAG_RESUME
        dec = ipc.Decoder()
        seqs = [dec.decode(pull.recv_multipart()).seq for _ in range(LAG_PAUSE + 2)]
        assert seqs == list(range(1, LAG_PAUSE + 3))  # numbered from 1
        pull.close(0)
        ctx.term()
    finally:
        loop.close()
        shutil.rmtree(path, ignore_errors=True)
    assert ACK_EVERY < LAG_RESUME  # a frontend that keeps up never pauses, whatever it has not acknowledged yet
    assert Ack(seq=5).seq == 5


def _add(h: Harness, spec: Spec) -> None:
    h.core.handle(AddRequest(rid=spec.rid, prompt=prompt_of(spec, h.vocab), max_tokens=spec.max_tokens,
                             temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=spec.seed, stop_token_ids=[]))


def _run(h: Harness, poll: Callable[[EngineLoop, bool], None]) -> EngineLoop:
    """`EngineLoop.run` over the harness's scheduler, no idle spin and no socket in the way: each poll calls
    `poll(loop, block)` instead; the loop ends at its first blocking poll once nothing is left."""
    cfg = Config()
    cfg.dev.engine.idle_spin_ms = 0.0
    path = ipc.ipc_dir()
    loop = EngineLoop(cfg, EngineCore(h.sched, h.runner), path)
    loop._send = lambda msg: None  # type: ignore[method-assign]

    def fake(block: bool) -> None:
        poll(loop, block)
        if block and not h.core.busy:
            loop.stopping = True

    loop._poll = fake  # type: ignore[method-assign]
    term = signal.getsignal(signal.SIGTERM)
    try:
        loop.run()
    finally:
        signal.signal(signal.SIGTERM, term)
        loop.close()
        shutil.rmtree(path, ignore_errors=True)
    return loop


def test_a_paused_frontend_blocks_the_idle_loop_until_its_ack() -> None:
    """Admissions are paused and nothing runs: the loop blocks on its poll (counted), and the Ack it brings resumes
    the requests, which then run to their end."""
    h = Harness(specs=[])
    for i in range(3):
        _add(h, Spec(rid=i, prompt_len=12, max_tokens=4, seed=10 + i))
    h.sched.paused = True
    polls: list[bool] = []  # whether each poll while the frontend was paused blocked

    def poll(loop: EngineLoop, block: bool) -> None:
        if h.sched.paused:
            polls.append(block)
            if sum(polls) == 3 or len(polls) == 100:  # the frontend catches up (a spinning loop ends too)
                loop.on_ack(loop.sent_seq)

    loop = _run(h, poll)
    assert polls == [True, True, True] and loop.waits == 3
    assert not h.sched.reqs and h.sched.step_id > 0  # all three ran to their end
    assert loop._stats(None).backpressure_waits == 3


def test_only_paused_frontends_waiting_requests_let_the_loop_block() -> None:
    """`Scheduler.paused_only`: true while admissions are paused and nothing runs or is unsent; false with a request
    running, an output unsent, a held sample, or no pause."""
    h = Harness(specs=[])
    _add(h, Spec(rid=0, prompt_len=12, max_tokens=4, seed=10))
    s = h.sched
    assert not s.paused_only()  # not paused
    s.paused = True
    assert s.paused_only()
    s._extra.append((9, 0))  # a finish row not sent yet
    assert not s.paused_only()
    s._extra.clear()
    req = s.reqs[0]
    req.held = True
    assert not s.paused_only()
    req.held = False
    assert s.paused_only()
    s.paused = False
    h.core.step()  # request 0 runs
    s.paused = True
    _add(h, Spec(rid=1, prompt_len=12, max_tokens=4, seed=11))
    h.core.step()  # request 1 waits, paused, while request 0 runs
    assert s.num_running == 1 and s.num_waiting == 1
    assert not s.paused_only()
