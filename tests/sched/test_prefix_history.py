"""A shared prefix's history on the fake runner: a text prompt's 710-token shared instruction, scaled down, three
requests on it one at a time, then a burst of five together. Every prompt is computed and reused on the FP8 path: the
second and every later request resume from the copy the first left, the burst too."""

from __future__ import annotations

from ..support.harness import Harness, Spec
from ..support.sched_cases import VOCAB, check_plans, shared

BURST = 5


def run() -> Harness:
    specs = [Spec(rid=i, prompt_len=0, prompt=shared(710, 20, i), max_tokens=4, seed=7300 + i, arrive=10 * i)
             for i in range(3)]
    specs += [Spec(rid=3 + j, prompt_len=0, prompt=shared(710, 20, 3 + j), max_tokens=4, seed=7310 + j, arrive=40)
              for j in range(BURST)]
    h = Harness(specs=specs, vocab=VOCAB, max_num_seqs=8, max_tokens=2048, page_size=16, num_pages=600,
                checkpoint_slots=10, grid=64, max_model_len=1024)
    h.run(check_every_turn=True)
    check_plans(h)
    h.check()
    return h


def test_three_requests_then_a_burst_on_one_prefix() -> None:
    """The first request's end-of-prefill checkpoint (704) lies on the shared part: the second request and every later
    one resume there, the burst's five beside each other."""
    h = run()
    cached = [h.results[i].cached for i in range(3 + BURST)]
    assert cached == [0, 704, 704, *[704] * BURST]
