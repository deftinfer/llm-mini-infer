"""A shared prefix's history on the fake runner (architecture.md, "The precise prefix"): a text prompt's 710-token
shared instruction, scaled down, three requests on it one at a time, then a burst of five together. Under
`runner.cuda.fp8_cold_prefill` fp8 (the default) no request refines it: the second and every later request resume from
the FP8 copy the first left, the burst too. Under `reuse` the third refines the copy and the burst resumes from the
precise copy, every one of its requests."""

from __future__ import annotations

import pytest

from ..support.harness import Harness, Spec, check_precise
from ..support.sched_cases import VOCAB, check_plans, shared

BURST = 5


def run(precise: str) -> Harness:
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(710, 20, i), max_tokens=4, seed=7300 + i, arrive=10 * i)
             for i in range(3)]
    specs += [Spec(rid=3 + j, prompt_len=0, prompt=shared(710, 20, 3 + j), max_tokens=4, seed=7310 + j, arrive=40)
              for j in range(BURST)]
    h = Harness(specs=specs, vocab=VOCAB, max_num_seqs=8, max_tokens=2048, page_size=16, num_pages=600,
                checkpoint_slots=10, grid=64, max_model_len=1024, precise=precise)
    orig = h.core.step

    def step(*a, **kw):
        r = orig(*a, **kw)
        check_precise(h)
        return r

    h.core.step = step
    h.run(check_every_turn=True)
    check_plans(h)
    h.check()
    return h


@pytest.mark.parametrize("precise", ["fp8", "reuse"])
def test_three_requests_then_a_burst_on_one_prefix(precise: str) -> None:
    """The first request's end-of-prefill checkpoint (704) lies on the shared part. Under fp8 the second request and
    every later one resume there, the burst's five beside each other, with no refine and no precise hit. Under reuse
    the third request (the copy's second reuse) recomputes [0, 704) in PRECISE rows instead, and each of the burst's
    five resumes from that precise copy: `precise_hits` equals the burst's size."""
    h = run(precise)
    s = h.sched
    cached = [h.results[i].cached for i in range(3 + BURST)]
    if precise == "fp8":
        assert cached == [0, 704, 704, *[704] * BURST] and s.refines == s.precise_hits == s.precise_tokens == 0
    else:
        assert cached == [0, 704, 0, *[704] * BURST] and s.refines == 1 and s.precise_hits == BURST
