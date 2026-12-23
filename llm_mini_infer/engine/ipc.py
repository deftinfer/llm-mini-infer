# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm/v1/serial_utils.py of vLLM v0.30.0 (https://github.com/vllm-project/vllm), and changed for
# llm-mini-infer.
"""Wire format and ZMQ `ipc://` sockets of the engine's messages: the frontend's and the launcher's to it, its outputs
to the frontend (architecture.md, "Frontend and engine messages").

A msgpack-encoded msgspec Struct, with numpy arrays of `inline_threshold` bytes or more sent as separate frames that are
read back with `np.frombuffer` (no copy on receipt); smaller arrays are inlined as raw msgpack extension bytes. Frames:
`[type byte, msgpack header, *array buffers]`.

Arrays handed to `encode` must not be modified afterwards: ZMQ may still be sending them from its I/O thread.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from typing import Any

import msgspec
import numpy as np
import zmq

from .messages import MESSAGE_TYPES

_EXT_RAW = 1
PREFIX = "llm-mini-infer-"  # a socket directory's name starts with it
# A test hook, not a setting: the socket directories go to this root instead of /tmp, so that a test run keeps its
# servers' directories in a folder of its own (tests/conftest.py)
TEST_ROOT_ENV = "LLM_MINI_INFER_TEST_TMP"
_TYPES_BY_BYTE = {v: k for k, v in MESSAGE_TYPES.items()}


class Encoder:
    """Not thread-safe (it stashes the message's array buffers while encoding)."""

    def __init__(self, inline_threshold: int = 256):
        self.inline_threshold = inline_threshold
        self._enc = msgspec.msgpack.Encoder(enc_hook=self._enc_hook)
        self._bufs: list[Any] | None = None

    def encode(self, msg: msgspec.Struct) -> list[Any]:
        self._bufs = bufs = [MESSAGE_TYPES[type(msg)], b""]
        try:
            bufs[1] = self._enc.encode(msg)
        finally:
            self._bufs = None
        return bufs

    def _enc_hook(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray) and obj.dtype.kind not in "OV":
            data = obj.data if obj.flags.c_contiguous else obj.tobytes()
            if obj.nbytes < self.inline_threshold or self._bufs is None:
                return obj.dtype.str, obj.shape, msgspec.msgpack.Ext(_EXT_RAW, data)
            self._bufs.append(data)
            return obj.dtype.str, obj.shape, len(self._bufs) - 1
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        raise TypeError(f"cannot encode {type(obj).__name__}")


class Decoder:
    """Arrays in decoded messages are views of the received frames (no copy). Not thread-safe."""

    def __init__(self) -> None:
        self._aux: Sequence[Any] = ()
        self._decs = {b: msgspec.msgpack.Decoder(t, dec_hook=self._dec_hook, ext_hook=self._ext_hook)
                      for b, t in _TYPES_BY_BYTE.items()}

    def decode(self, frames: Sequence[Any]) -> msgspec.Struct:
        bufs = [f.buffer if isinstance(f, zmq.Frame) else f for f in frames]
        kind = bytes(bufs[0])
        self._aux = bufs
        try:
            return self._decs[kind].decode(bufs[1])
        finally:
            self._aux = ()

    def _dec_hook(self, typ: type, obj: Any) -> Any:
        if typ is np.ndarray:
            dtype, shape, data = obj
            buf = self._aux[data] if isinstance(data, int) else data
            return np.frombuffer(buf, dtype=dtype).reshape(shape)
        raise TypeError(f"cannot decode {typ}")

    @staticmethod
    def _ext_hook(code: int, data: memoryview) -> Any:
        if code == _EXT_RAW:
            return data
        raise TypeError(f"unknown msgpack extension {code}")


def tmp_root() -> str:
    """Where socket directories go: /tmp (or, without one, the system's temporary directory), or the tests' root. /tmp,
    not $TMPDIR: macOS's and pytest's are too long for a socket's path (about 104 bytes)."""
    return os.environ.get(TEST_ROOT_ENV) or ("/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir())


def ipc_dir(base: str | None = None) -> str:
    """A short private directory (mode 0700) for the `ipc://` socket files and `engine_end`, in `tmp_root()` unless
    `base` names another. The launcher removes its own on every exit it lives through; a killed launcher's stays, a few
    socket files and no data, until /tmp is cleaned or its container is replaced."""
    return tempfile.mkdtemp(prefix=PREFIX, dir=base or tmp_root())


def engine_end(path: str) -> str:
    """The file that takes the engine's stderr as its interpreter ends (`engine.process._stderr_aside`)."""
    return f"{path}/engine-end.txt"


def engine_input_addr(path: str) -> str:
    return f"ipc://{path}/engine.sock"


def frontend_output_addr(path: str) -> str:
    return f"ipc://{path}/frontend.sock"


def configure_socket(sock: zmq.Socket) -> None:
    # No high-water marks: a slow consumer queues instead of losing step outputs; LINGER 0 so shutdown never
    # blocks on undeliverable messages.
    sock.setsockopt(zmq.SNDHWM, 0)
    sock.setsockopt(zmq.RCVHWM, 0)
    sock.setsockopt(zmq.LINGER, 0)
