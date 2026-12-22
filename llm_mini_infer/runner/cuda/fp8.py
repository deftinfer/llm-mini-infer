"""Block-FP8 checkpoints in the CUDA runners (docs/architecture.md, "FP8"): one implementation for the Qwen runner and
Gemma 4's. Before the model loads (`Fp8Runtime.__init__`), `dev.runner.cuda.fp8_gemm` picks the GEMMs' backend
(`kernels.fp8.use_backend`; auto: the measured table), and startup fails with the reason when that backend cannot run:
the CUTLASS library must load for a table that uses it, and torch must run a small GEMM (`kernels.fp8.require_torch`).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

from ...kernels import build as kbuild
from ...kernels import fp8
from ...models.fp8 import Fp8Linear

log = logging.getLogger(__name__)


class Fp8Runtime:
    """A runner's block-FP8 setup. Construct it before loading the model (`quantized`: the checkpoint has a
    quantization config), then `attach` the loaded model. Without FP8 projections it does nothing."""

    def __init__(self, quantized: bool, *, cuda: bool, kernels: bool, dtype: torch.dtype, fp8_gemm: str = "auto",
                 stats: dict[str, Any] | None = None):
        self.quantized, self.cuda = quantized, cuda
        self.stats = stats if stats is not None else {}
        self.n = 0
        if not quantized:
            return
        if dtype != torch.bfloat16 and cuda:
            raise ValueError("block-FP8 checkpoints run with BF16 activations (dev.runner.cuda.dtype)")
        if fp8_gemm == "torch" and cuda and kernels:  # before the process's table changes
            fp8.require_torch("dev.runner.cuda.fp8_gemm")
        fp8.use_backend(fp8_gemm)
        if kernels and fp8_gemm in ("auto", "cutlass", "sglang"):
            kbuild.require_cutlass("dev.runner.cuda.fp8_gemm")
            self.stats["cutlass_load_s"] = kbuild.stats_cutlass["load_s"]

    def attach(self, model: nn.Module) -> int:
        """After loading: count the FP8 projections. Returns the count."""
        lins = [m for m in model.modules() if isinstance(m, Fp8Linear)]
        self.n = len(lins)
        if lins:
            self.stats.update(fp8_projections=self.n, fp8_gemm=fp8.describe()["table"],
                              fp8_tail_split=fp8.tail_split())
        return self.n

    def log_setup(self) -> None:
        if self.n:
            log.info("FP8 GEMMs by M: %s", ", ".join(
                f"{f'M <= {m}' if m < fp8.BIG else 'larger M'}{f' N <= {n}' if n < fp8.BIG else ''}: "
                f"{b}{f' {c}' if b == 'cutlass' else ''}" for m, n, b, c in fp8.table()))
            if fp8.tail_split():
                log.info("FP8 GEMMs past a wave edge: two launches (the tail split, up to %d rounds before the edge)",
                         fp8.tail_split())
