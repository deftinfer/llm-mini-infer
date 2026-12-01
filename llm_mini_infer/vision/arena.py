"""The pixel arena: one piece of shared memory for every image's uint8 pixels, which never travel over ZMQ
(architecture.md, "Frontend and engine messages").

- **What it is:** anonymous memory with no name anywhere: on Linux an unlinked memfd (`os.memfd_create`), elsewhere,
  or where a sandbox refuses that call, a temporary file unlinked at once. Every page is allocated at the start
  (`create`), and the memory returns when its last holder exits, however the server ended: nothing is left to remove.
  It counts against the container's memory limit, which the launcher checks first (`check_memory`).
- **Who maps it:** the launcher creates it and hands its descriptor (`Handle`) to the image pool's workers, which
  write the pixels of their jobs into it, and to the engine, which reads them when it encodes an image
  (`map_readonly`). The frontends never get it: each one owns a fixed partition and allocates byte ranges there
  (`Allocator`), passing the offsets around.
- **Lifetime of a range:** the frontend allocates it before it submits the pool job and frees it once the engine says
  the request no longer needs its pixels (`StepOutputs.released`: after the request left the engine and every step
  launched until then completed; an encoder-cache eviction or a preemption may need the pixels again before that), or
  at once when the request fails before reaching the engine. A range whose pool job is still running is freed only
  once the job resolves: its worker answered, or is gone (the launcher moves a worker's epoch only after its process
  exited, a hung one killed at the job deadline first: `vision.pool`). A job re-sent to another worker keeps its range.
"""

from __future__ import annotations

import bisect
import logging
import mmap
import os
import pickle
import tempfile
from multiprocessing import context, reduction

log = logging.getLogger("llm_mini_infer.arena")

ALIGN = 4096  # ranges start on page boundaries: a worker's write never shares a page with another range
NAME = "llm-mini-infer-pixel-arena"  # the memfd's label (/proc/<pid>/fd shows it as memfd:<NAME>); it names no file
# What `check_memory` leaves beside the arena: the pool's workers, the frontends and the engine start after it, and
# the smallest server (the fake runner's, one frontend, one worker) takes about this much
HEADROOM = 1 << 30


class Handle:
    """The arena's open descriptor and its size. The launcher's stays open while the server runs: every worker it
    spawns or respawns, and the engine, get their own from it. It travels only as an argument of a spawned process
    (`multiprocessing.reduction.DupFd`, as the standard library passes its shared heap: the child inherits the
    descriptor under the same number). Anywhere else (a pipe, a queue) pickling it is refused: there `DupFd` would hand
    over a reference to a listener thread of the sender, not a descriptor."""

    __slots__ = ("fd", "size")

    def __init__(self, fd: int, size: int):
        self.fd, self.size = fd, size

    def __reduce__(self):
        if context.get_spawning_popen() is None:
            raise pickle.PicklingError("the pixel arena's handle travels only as an argument of a spawned process")
        return _rebuild, (reduction.DupFd(self.fd), self.size)

    def close(self) -> None:
        """Close the descriptor (the maps made from it stay); a second call does nothing."""
        fd, self.fd = self.fd, -1
        if fd >= 0:
            os.close(fd)

    __del__ = close  # a handle dropped unclosed takes its descriptor along


def _rebuild(dup, size: int) -> Handle:
    return Handle(dup.detach(), size)


def create(size: int) -> Handle:
    """A new arena of `size` bytes with all its pages allocated (`posix_fallocate` where it exists: a sparse file
    without it, macOS), so the engine's pre-populated map never takes a page fault on a pixel read. On a memfd the
    allocation is charged to the container at once, and past its memory limit the kernel kills a process instead of
    returning an error: `check_memory` first."""
    fd = _anonymous()
    try:
        os.ftruncate(fd, size)
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(fd, 0, size)
            except OSError as exc:  # a temporary file's filesystem is full: fail now, not on the 100th image
                raise OSError(f"cannot allocate the {size >> 20} MiB pixel arena: {exc}") from exc
    except BaseException:
        os.close(fd)
        raise
    return Handle(fd, size)


def _anonymous() -> int:
    """A descriptor of new anonymous shared memory, closed on exec: a memfd, or an unlinked temporary file where the
    system has no `memfd_create` (macOS) or refuses it (a seccomp profile, a sandbox)."""
    if hasattr(os, "memfd_create"):
        try:
            return os.memfd_create(NAME)
        except OSError as exc:
            log.warning("memfd_create is refused here (%s): the pixel arena is an unlinked temporary file in %s "
                        "instead, which needs its size free there", exc, tempfile.gettempdir())
    fd, path = tempfile.mkstemp(prefix=NAME + "-")
    os.unlink(path)
    return fd


def check_memory(size: int) -> None:
    """Refuse an arena of `size` bytes that the host's or the container's memory does not hold with HEADROOM beside
    it (`kernels.build.available_memory`: the least of MemAvailable and the cgroup's limit less what it cannot
    reclaim; its file pages, a loaded checkpoint's among them, count as available): a ValueError that names the
    setting. Where neither is readable (macOS) nothing is checked."""
    from ..kernels.build import available_memory

    avail, why = available_memory(active_file=True)
    if avail is not None and size + HEADROOM > avail:
        raise ValueError(f"dev.images.arena_mb: the pixel arena takes {size >> 20} MiB of memory, and the rest of the "
                         f"server needs {HEADROOM >> 20} MiB or more beside it, but {avail >> 20} MiB are available "
                         f"({why}): raise the container's memory limit, or lower dev.images.arena_mb (derived from "
                         "images.max_pixels)")


class Arena:
    """A map of the arena: writable (the workers), or read-only and pre-populated (the engine). The engine's
    descriptor is the launcher's, open for writing: what makes its view read-only is the map's protection."""

    def __init__(self, handle: Handle, writable: bool):
        self.size = handle.size
        flags = mmap.MAP_SHARED | (getattr(mmap, "MAP_POPULATE", 0) if not writable else 0)
        prot = mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0)
        self.mm = mmap.mmap(handle.fd, self.size, flags=flags, prot=prot)
        self.buf = memoryview(self.mm)

    def close(self) -> None:
        self.buf.release()
        self.mm.close()


def map_readonly(handle: Handle) -> Arena:
    return Arena(handle, writable=False)


def map_writable(handle: Handle) -> Arena:
    return Arena(handle, writable=True)


class Allocator:
    """First-fit ranges in one frontend's partition [base, base + size), page-aligned, with coalescing frees."""

    def __init__(self, base: int, size: int):
        self.base, self.size = base, size
        self._starts = [base]  # free ranges, sorted by start
        self._lens = {base: size}
        self.used = 0

    def alloc(self, n: int) -> int | None:
        n = -(-max(1, n) // ALIGN) * ALIGN
        for s in self._starts:
            ln = self._lens[s]
            if ln >= n:
                self._starts.remove(s)
                del self._lens[s]
                if ln > n:
                    rest = s + n
                    bisect.insort(self._starts, rest)
                    self._lens[rest] = ln - n
                self.used += n
                return s
        return None

    def free(self, off: int, n: int) -> None:
        n = -(-max(1, n) // ALIGN) * ALIGN
        self.used -= n
        i = bisect.bisect_left(self._starts, off)
        start, length = off, n
        if i < len(self._starts) and self._starts[i] == off + n:  # merge with the next free range
            length += self._lens.pop(self._starts.pop(i))
        if i > 0:
            prev = self._starts[i - 1]
            if prev + self._lens[prev] == off:  # merge with the previous one
                self._lens[prev] += length
                return
        self._starts.insert(i, start)
        self._lens[start] = length

    @property
    def free_bytes(self) -> int:
        return self.size - self.used
