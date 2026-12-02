"""The pixel arena as anonymous memory (llm_mini_infer/vision/arena.py): its creation, its handle through a spawn, the
engine's read-only map, and the launcher's memory check before it allocates. CPU only; the parts that read /proc are
Linux's."""

from __future__ import annotations

import errno
import logging
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np
import pytest

from llm_mini_infer import launcher
from llm_mini_infer.config import Config
from llm_mini_infer.kernels import build
from llm_mini_infer.vision import arena

SPAWN = mp.get_context("spawn")
GiB = 1 << 30
linux = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")


def child(handle: arena.Handle, conn, text: bytes | None) -> None:
    """A spawned process's entry: map the arena it was handed, as a worker (`text`: written at offset 0) or as the
    engine (None), and report what it reads there."""
    view = arena.map_writable(handle) if text is not None else arena.map_readonly(handle)
    if text is not None:
        view.buf[:len(text)] = text
    conn.send((bytes(view.buf[:8]), view.buf.readonly, handle.size))
    view.close()


def spawned(handle: arena.Handle, text: bytes | None) -> tuple:
    recv, send = SPAWN.Pipe(duplex=False)
    proc = SPAWN.Process(target=child, args=(handle, send, text))
    proc.start()
    send.close()
    try:
        assert recv.poll(60), "the child reported nothing"
        return recv.recv()
    finally:
        proc.join(30)
        recv.close()
        assert proc.exitcode == 0


@pytest.fixture
def handle():
    h = arena.create(1 << 20)
    yield h
    h.close()


def test_a_spawned_process_and_its_respawn_get_the_arena(handle) -> None:
    """The handle as a process argument, as the launcher passes it: a worker writes, a second worker spawned from the
    same handle after the first exited (a respawn) writes again, and a reader (the engine) sees the pixels through a
    read-only map; so does this process."""
    assert spawned(handle, b"worker 0") == (b"worker 0", False, 1 << 20)
    assert spawned(handle, b"respawn ") == (b"respawn ", False, 1 << 20)
    assert spawned(handle, None) == (b"respawn ", True, 1 << 20)
    view = arena.map_readonly(handle)
    try:
        assert bytes(view.buf[:8]) == b"respawn " and view.size == 1 << 20
    finally:
        view.close()


def test_the_handle_pickles_only_inside_a_spawn(handle) -> None:
    """Outside a spawn's own pickling, `multiprocessing.reduction.DupFd` would stand for a listener thread of the
    sender, not for a descriptor: the handle refuses to be pickled there, whatever would carry it."""
    with pytest.raises(pickle.PicklingError, match="only as an argument of a spawned process"):
        pickle.dumps(handle)
    recv, send = SPAWN.Pipe(duplex=False)
    try:
        with pytest.raises(pickle.PicklingError):
            send.send(("ready", handle))
        assert not recv.poll(0.05)
    finally:
        recv.close()
        send.close()


def test_the_readers_map_is_read_only(handle) -> None:
    """The engine's map refuses a write, while a worker's map of the same handle takes it; the handle's descriptor is
    closed on exec, and closing the handle twice is harmless and leaves the maps."""
    reader, writer = arena.map_readonly(handle), arena.map_writable(handle)
    try:
        assert reader.buf.readonly and not writer.buf.readonly and not os.get_inheritable(handle.fd)
        with pytest.raises(TypeError):
            reader.buf[0] = 1
        writer.buf[0] = 7
        handle.close()
        handle.close()
        assert handle.fd == -1 and reader.buf[0] == 7
    finally:
        reader.close()
        writer.close()


@linux
def test_the_arena_is_a_memfd_with_every_page_allocated_and_the_readers_map_populated(handle) -> None:
    """Linux: an unlinked memfd by its name, its whole size allocated at the creation, and the reader's map resident
    from the start (MAP_POPULATE), so a pixel read takes no page fault."""
    link = os.readlink(f"/proc/self/fd/{handle.fd}")
    st = os.fstat(handle.fd)
    assert link.startswith(f"/memfd:{arena.NAME}") and st.st_nlink == 0 and st.st_blocks * 512 >= handle.size
    view = arena.map_readonly(handle)
    try:
        address = np.frombuffer(view.buf, np.uint8).__array_interface__["data"][0]
        with open("/proc/self/smaps") as f:  # this map's entry, by its address: other arenas may be mapped here
            header, _, rest = f.read().partition(f"\n{address:x}-")[2].partition("\n")
        fields = rest.split()
        assert f"/memfd:{arena.NAME}" in header and header.split()[1] == "r--s"
        assert int(fields[fields.index("Rss:") + 1]) * 1024 == handle.size
    finally:
        view.close()


@pytest.mark.parametrize("how", ["refused", "absent"])
def test_without_memfd_create_the_arena_is_an_unlinked_temporary_file(how, monkeypatch, caplog) -> None:
    """Where the system has no memfd_create (macOS), or refuses it (a sandbox: a warning), the arena is a temporary
    file with no name left, which a spawned process maps alike."""
    if how == "refused":
        def refuse(*_a):
            raise OSError(errno.EPERM, "Operation not permitted")

        monkeypatch.setattr(os, "memfd_create", refuse, raising=False)
    else:
        monkeypatch.delattr(os, "memfd_create", raising=False)
    caplog.set_level(logging.WARNING, logger="llm_mini_infer.arena")
    handle = arena.create(1 << 16)
    try:
        st = os.fstat(handle.fd)
        assert st.st_nlink == 0 and st.st_size == 1 << 16 and not os.get_inheritable(handle.fd)
        assert [r.getMessage().startswith("memfd_create is refused here") for r in caplog.records] == \
            [True] * (how == "refused")
        assert spawned(handle, b"fallback") == (b"fallback", False, 1 << 16)
    finally:
        handle.close()


def test_a_failed_allocation_names_the_arena_and_leaves_no_descriptor(monkeypatch) -> None:
    made = []
    anonymous = arena._anonymous

    def record() -> int:
        made.append(anonymous())
        return made[-1]

    def full(*_a):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(arena, "_anonymous", record)
    monkeypatch.setattr(os, "posix_fallocate", full, raising=False)
    with pytest.raises(OSError, match=r"cannot allocate the 2 MiB pixel arena: .*No space left"):
        arena.create(2 << 20)
    with pytest.raises(OSError):
        os.fstat(made[0])


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fake host for `kernels.build.available_memory`: no /proc/meminfo and an empty cgroup mount until a test
    writes them."""
    (tmp_path / "cgroup" / "memory").mkdir(parents=True)
    monkeypatch.setattr(build, "CGROUP", tmp_path / "cgroup")
    monkeypatch.setattr(build, "MEMINFO", tmp_path / "meminfo")
    return tmp_path


def meminfo(host, avail: int) -> None:
    (host / "meminfo").write_text(f"MemTotal:       65000000 kB\nMemAvailable:   {avail // 1024} kB\n")


def cgroup_v2(host, limit: int, current: int, inactive: int, active: int) -> None:
    cg = host / "cgroup"
    (cg / "memory.max").write_text(f"{limit}\n")
    (cg / "memory.current").write_text(f"{current}\n")
    (cg / "memory.stat").write_text(f"anon 1\ninactive_file {inactive}\nactive_file {active}\n")


def cgroup_v1(host, limit: int, usage: int, inactive: int, active: int) -> None:
    cg = host / "cgroup" / "memory"
    (cg / "memory.limit_in_bytes").write_text(f"{limit}\n")
    (cg / "memory.usage_in_bytes").write_text(f"{usage}\n")
    (cg / "memory.stat").write_text(f"cache 1\ntotal_inactive_file {inactive}\ntotal_active_file {active}\n")


def in_cgroup(write, name: str):
    """A case's fake files: a host with 64 GiB and a cgroup limit of 8 GiB with `avail` of it available, 3 GiB of
    that as file pages, 2 GiB of them active."""
    return (lambda host, avail: (meminfo(host, 64 * GiB), write(host, 8 * GiB, 11 * GiB - avail, GiB, 2 * GiB)),
            f"cgroup {name} 8.0 GiB")


CASES = {  # how the host's memory is found -> the fake files, and the reason the message gives
    "MemAvailable": (lambda host, avail: meminfo(host, avail), "MemAvailable"),
    "cgroup v2": in_cgroup(cgroup_v2, "v2 memory.max"),
    "cgroup v1": in_cgroup(cgroup_v1, "v1 memory.limit_in_bytes"),
}


@pytest.mark.parametrize("case", CASES)
def test_the_memory_check_refuses_by_name_what_the_host_does_not_hold(host, case) -> None:
    """The arena with HEADROOM beside it against the memory available, read from /proc/meminfo or from the cgroup's
    limit less what it cannot reclaim (v2 and v1; its file pages count as available, the active ones too, which the
    kernel library's build counts as used): at the edge it passes, one MiB past it the refusal names the setting,
    both sizes and where the figure came from."""
    write, why = CASES[case]
    write(host, 4 * GiB)
    assert build.available_memory(active_file=True)[0] == 4 * GiB
    assert build.available_memory()[0] == (4 * GiB if case == "MemAvailable" else 2 * GiB)
    arena.check_memory(4 * GiB - arena.HEADROOM)
    with pytest.raises(ValueError) as exc:
        arena.check_memory(4 * GiB - arena.HEADROOM + (1 << 20))
    text = str(exc.value)
    assert text.startswith("dev.images.arena_mb: the pixel arena takes 3073 MiB of memory, and the rest of the server "
                           f"needs 1024 MiB or more beside it, but 4096 MiB are available ({why}): "), text
    assert text.endswith("raise the container's memory limit, or lower dev.images.arena_mb (derived from "
                         "images.max_pixels)")


def test_the_memory_check_passes_where_the_memory_is_unknown(host) -> None:
    """No /proc/meminfo and no cgroup limit (macOS): nothing to check against, whatever the size."""
    assert build.available_memory()[0] is None
    arena.check_memory(1 << 50)


def test_the_launcher_refuses_a_short_host_before_it_allocates(host, monkeypatch, caplog) -> None:
    """`launcher.serve` with images on: the check runs right after the derivation and ends the start with exit 2 and
    one error line, the code of a refused setting, before the arena or the socket directory is made."""
    meminfo(host, 2 * GiB)
    cfg = Config()
    cfg.images.enabled, cfg.dev.images.arena_mb = True, 4096
    (host / "model").mkdir()
    (host / "model" / "config.json").write_text("{}")  # the checkpoint `launcher.prepare` looks for
    cfg.model.path = str(host / "model")
    reached = []
    monkeypatch.setattr(launcher, "setup_logging", lambda *a: None)
    monkeypatch.setattr(launcher.hub, "resolve", lambda c: None)
    monkeypatch.setattr(launcher, "derive", lambda c: c)
    monkeypatch.setattr(launcher, "exit_on_stop", lambda: None)  # the test process keeps its own handlers
    monkeypatch.setattr(arena, "create", lambda size: reached.append("create"))
    monkeypatch.setattr(launcher.ipc, "ipc_dir", lambda: reached.append("ipc_dir"))
    caplog.set_level(logging.ERROR, logger="llm_mini_infer.launcher")
    assert launcher.serve(cfg) == 2 and reached == []
    (line,) = [r.getMessage() for r in caplog.records]
    assert line.startswith("configuration: dev.images.arena_mb: the pixel arena takes 4096 MiB of memory"), line
    assert "but 2048 MiB are available (MemAvailable)" in line
