"""A long-lived object's phase, moved only along its machine's edges: the frontend's mode (`api.app.Mode`), an image
pool worker's (`launcher.Phase`) and a CUDA runner's image encoder's (`runner.cuda.images.Phase`). An edge outside
them is a bug: `Lifecycle.to` refuses it, with a RuntimeError. And the deadlines of a server's stop (`StopBudget`)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Mapping
from enum import IntEnum


class Lifecycle:
    """`phase`, an IntEnum, and `edges`, each phase's legal successors; `name` names the machine in the error."""

    __slots__ = ("edges", "name", "phase")

    def __init__(self, name: str, phase: IntEnum, edges: Mapping[IntEnum, Collection[IntEnum]]) -> None:
        self.name, self.phase, self.edges = name, phase, edges

    def to(self, new: IntEnum) -> None:
        if new not in self.edges.get(self.phase, ()):
            raise RuntimeError(f"{self.name}: no edge from {self.phase.name} to {new.name}")
        self.phase = new


class StopBudget:
    """One time budget for a server's whole stop, in absolute deadlines (`time.monotonic`), so that a stage that takes
    long leaves less to the next ones and no longer stop: whatever hangs, and whatever stderr does, the server is gone
    within the drain and about 20 s, as docs/operations.md promises a supervisor.

    D is the drain's end: `server.drain_grace_s + drain_timeout_s` after the first stop signal (SIGINT has no grace), or
    the moment the requests are told to fail, if that comes first. The launcher and the frontend each hold a budget and
    count from the signal they got.

    | by     | what has ended                                                                                       |
    |--------|------------------------------------------------------------------------------------------------------|
    | D + 5  | the frontend's app: the requests left at D fail, with up to 5 s to do it (`api.app.App`)             |
    | D + 6  | the frontend's log (`frontend_log`)                                                                  |
    | D + 7  | the frontend: the launcher kills one that is still there, and exits 1 (`frontend`)                   |
    | D + 15 | the engine: the launcher kills one that is still there (`engine`; at most 10 s after it was told)    |
    | D + 18 | the launcher's log, and the launcher (`launcher`)                                                    |"""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.drained = math.inf  # D; no stop yet

    def drain(self, seconds: float) -> None:
        """The requests in flight have `seconds` from now (0: they fail now). A later call can only bring D forward."""
        self.drained = min(self.drained, self.clock() + seconds)

    @property
    def frontend_log(self) -> float:
        return self.drained + 6

    @property
    def frontend(self) -> float:
        return self.drained + 7

    @property
    def engine(self) -> float:
        return self.drained + 15

    @property
    def launcher(self) -> float:
        return self.drained + 18

    def left(self, by: float, most: float) -> float:
        """The seconds until the deadline `by`, at least 0 and at most `most`: a wait's timeout."""
        return min(most, max(0.0, by - self.clock()))
