"""Qwen's MTP drafts on several slots on CUDA: BF16, our kernels, FlashInfer's attention and CUDA graphs, through the
scheduler and the engine loop, on `qwen_gpu`'s tiny Qwen. A decode graph holds the verification, the MTP layer and its
chain, and can hold padding rows. The chain's attention finds each slot's pages in the device page table, inside the
graph. The CPU's twin is in test_cuda_mtp.py. CUDA only."""

from __future__ import annotations

import numpy as np
import pytest

from ..support.mtp_common import MANY_SLOTS, Slots
from ..support.qwen_gpu import NEAR, gpu_run
from ..support.qwen_gpu import tiny as tiny  # the fixture: the tiny Qwen with its MTP layer, kernel-sized, in BF16
from ..support.qwen_mtp import Run, check_slots

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")

# Against the reference in fp32, the BF16 runs' largest draft logit error is 0.062, and their drafts are at most 0.071
# below its top logit. This is more than twice each.
DRAFT_NEAR = 0.15


@pytest.mark.parametrize("oracle", [False, True], ids=["drafter", "oracle"])
def test_drafts_on_several_slots_are_those_of_one_slot(tiny, oracle) -> None:
    """`test_cuda_mtp`'s CPU test of the same name in CUDA graphs: five requests on three slots, slots reused, steps
    with explicit rows. The runner has one decode graph, of three rows, so a decode step of one or two rows holds
    padding rows. The reference is one slot on CPU in fp32, on the same weights. BF16 needs a wider near tie, which can
    hide a wrong draft. So the replies are five times as long as on CPU, which gives more chains to check."""
    ref = None
    if oracle:
        base = gpu_run(tiny, 0, max_num_seqs=3)
        for i, (p, n) in enumerate(MANY_SLOTS):
            base.add(i, p, max_tokens=5 * n)
        ref = base.run().out
        base.r.shutdown()
    r = gpu_run(tiny, 3, max_num_seqs=3, decode_buckets=[3])
    for i, (p, n) in enumerate(MANY_SLOTS):
        r.add(i, p, max_tokens=5 * n)
    rec = Slots(r, ref, np.random.default_rng(4))
    r.run()
    r.r.shutdown()
    assert r.modes.count("decode") > 5 and {b for m, b in r.sizes if m == "decode"} == {3} and "break" in r.modes
    check_slots(rec, Run(tiny, 3, max_num_seqs=1), near=DRAFT_NEAR, near_target=NEAR, oracle=oracle)
