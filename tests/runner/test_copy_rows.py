"""A plan's copies on the device (`runner.cuda.step.copy_rows`): in parts of a bounded size, with the result of one
gather and one scatter."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from llm_mini_infer.runner.cuda import step
from llm_mini_infer.runner.cuda.step import PROFILE_MARGIN_BYTES, copies_overlap, copy_rows

ROWS = 12
SHAPES = {0: (ROWS, 3, 5), 1: (3, ROWS, 5)}  # the dimension the rows lie along: state slots 0, KV pages 1


def filled(dim: int) -> torch.Tensor:
    shape = SHAPES[dim]
    return torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape)


def gathered(t: torch.Tensor, dim: int, src: list[int], dst: list[int]) -> torch.Tensor:
    """The copies' definition: every source read, then every destination written."""
    out = t.clone()
    out.index_copy_(dim, torch.tensor(dst), t.index_select(dim, torch.tensor(src)))
    return out


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize(("part_rows", "sizes"), [(1, [1] * 5), (2, [2, 2, 1]), (5, [5]), (0.5, [1] * 5)])
def test_parts_are_bounded_and_copy_what_one_gather_does(monkeypatch, dim, part_rows, sizes) -> None:
    """Five rows in parts of `part_rows`: no gather is larger than a part, one row at least."""
    t = filled(dim)
    src, dst = [1, 3, 3, 6, 2], [7, 9, 0, 11, 8]
    want = gathered(t, dim, src, dst)
    monkeypatch.setattr(step, "COPY_PART_BYTES", int(part_rows * t.numel() // ROWS * t.element_size()))
    seen, select = [], torch.Tensor.index_select
    monkeypatch.setattr(torch.Tensor, "index_select",
                        lambda self, d, idx: (seen.append(len(idx)), select(self, d, idx))[1])
    copy_rows(t, dim, torch.tensor(src), torch.tensor(dst))
    assert seen == sizes
    assert torch.equal(t, want)


def test_overlapping_copies_read_every_source_first(monkeypatch) -> None:
    """Row 4 is written by the first copy and read by the second: in parts the second would read the new row."""
    src, dst = [1, 4], [4, 9]
    assert copies_overlap(np.array(src + dst)) and not copies_overlap(np.array([1, 4, 5, 9]))
    monkeypatch.setattr(step, "COPY_PART_BYTES", 1)
    t = filled(0)
    want = gathered(t, 0, src, dst)
    parts = t.clone()
    copy_rows(parts, 0, torch.tensor(src), torch.tensor(dst))
    assert not torch.equal(parts, want)
    copy_rows(t, 0, torch.tensor(src), torch.tensor(dst), whole=True)
    assert torch.equal(t, want)


def test_a_part_fits_in_the_profile_margin() -> None:
    assert 0 < step.COPY_PART_BYTES <= PROFILE_MARGIN_BYTES // 2


@pytest.mark.gpu(reason="needs a CUDA GPU")
def test_the_device_memory_of_many_copies_is_that_of_a_part() -> None:
    """64 rows of 16 MiB: the allocator's peak grows by one part, not by 1 GiB."""
    t = torch.zeros((130, 4 << 20), device="cuda")
    ids = torch.arange(1, 129, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    copy_rows(t, 0, ids[:64], ids[64:])
    assert 0 < torch.cuda.max_memory_allocated() - base <= step.COPY_PART_BYTES
