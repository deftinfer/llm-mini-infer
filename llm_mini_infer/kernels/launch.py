"""Calling the kernel library's launchers (`kernels.build`): whether CUDA tensors go to the kernels (`enabled`,
`use_kernels`), the arguments ctypes passes (`p`, `stream`), a launcher's return code (`check`), and programmatic
dependent launch (`set_pdl`, `pdl`). The library holds the PDL flag for its own kernels; the launchers outside it, the
CUTLASS GEMMs (`kernels.fp8`), read `pdl()` on every call."""

from __future__ import annotations

import ctypes

import torch

from . import build

_enabled = True
_pdl = False  # the kernel library's PDL flag, mirrored for the launchers outside it (`set_pdl`: the CUTLASS GEMMs)


def enabled(flag: bool | None = None) -> bool:
    """Read or set whether CUDA tensors go to the kernels (off: the torch references, as on the CPU; `kernels.ops`)."""
    global _enabled
    if flag is not None:
        _enabled = flag
    return _enabled


def use_kernels(t: torch.Tensor) -> bool:
    return t.is_cuda and _enabled and build.load() is not None


def p(t: torch.Tensor | None) -> ctypes.c_void_p:
    """A tensor's device pointer for a launcher (None: a null pointer)."""
    return ctypes.c_void_p(t.data_ptr() if t is not None else None)


def stream(t: torch.Tensor) -> ctypes.c_void_p:
    """The current stream of `t`'s device: every launcher's last argument."""
    return ctypes.c_void_p(torch.cuda.current_stream(t.device).cuda_stream)


def check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed: {'unsupported shape' if rc == -1 else f'CUDA error {rc}'}")


def set_pdl(on: bool) -> bool:
    """Programmatic dependent launch for the kernels that support it (csrc/common.cuh; docs/architecture.md, "CUDA
    graphs"): one flag for the library, always off without the library. CUDA graphs keep the launches they captured,
    so a runner sets it before capturing. Returns whether it is now on."""
    global _pdl
    lib = build.load()
    if lib is None:
        _pdl = False
        return False
    lib.lmk_set_pdl(1 if on else 0)
    _pdl = bool(lib.lmk_get_pdl())
    return _pdl


def pdl() -> bool:
    return _pdl
