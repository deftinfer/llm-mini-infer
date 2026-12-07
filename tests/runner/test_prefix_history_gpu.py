"""A request's bits however its prefix was reached (architecture.md, "Batch invariance" and "The precise prefix"), on
the tiny FP8 models with CUDA graphs, batch invariance on and the prefix cache on: nine requests share a 300-token
prompt above `refine_min` (lowered to 64 here), each with a tail of its own; five run one after another, then four
arrive together. Under `runner.cuda.fp8_cold_prefill` fp8 (the default) every request's final hidden states, logits
and image rows have the bits of its cold run (the same request alone, the cache off): computed cold, resumed from the
cached FP8 copy, or resumed beside the others of the burst. Under `reuse`, the control (it shows the test can fail,
and that it fails for the refine), one request refines the copy, and it and every request after it get other bits;
the refine counter moves by one. Gemma 4 with a text tail and with an image after the prompt (a scene's shape);
Qwen3.8 with a text tail. Which requests run cold, resume from the FP8 copy or refine comes from the scheduler's record
of each admission (tests/scripts/numerics_forced.py's `admission`): it depends on where the first requests' prefills
leave checkpoints (Gemma 4: at a prompt's end, so the second request runs cold too and leaves one where they branch;
Qwen3.8: on the grid inside the prompt).

CUDA, the kernel library, the CUTLASS library and FlashInfer only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ..scripts.numerics_forced import admission
from ..support.forced import Bits, ForcedRun, QwenForcedRun
from ..support.gemma_gpu import W, to_bf16
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture: an FP8 target and its BF16 assistant
from ..support.gemma_images import png
from ..support.invariance import logits_compared
from ..support.tiny_gemma import make_tiny_assistant, make_tiny_gemma_mm_fp8
from ..support.tiny_qwen import QWEN38_ATTN, make_tiny_fp8_model

pytestmark = [pytest.mark.gpu,
              pytest.mark.cutlass(reason="needs a CUDA GPU, the kernel library and the CUTLASS library")]

GEMMA = dict(sparse_head=True, draft_universe=True, pdl=True, attn512_split_keys=32, window_split_keys=16,
             head_fixed_m=True, encode_per_image=True, batch_invariant=True, window=W, wps=16)
QWEN = dict(sparse_head=True, draft_universe=True, pdl=True, batch_invariant=True, attn_split_keys=64, page_size=16,
            ckpt_slots=8)
N, ALONE = 9, 5  # requests; the first ALONE one after another, then the rest together
REFINE_MIN = 64


def tokens(n: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(3, 490, n).tolist()  # below both models' image tokens


SHARED = tokens(300, 90)
TAILS = {i: tokens(20 + 3 * i, 100 + i) for i in range(N)}
ANSWERS = {i: tokens(24, 200 + i) for i in range(N)}


def prompts(case: str) -> dict[int, list]:
    if case == "image":  # the scene's shape: the shared prompt, then an image of the request's own
        return {i: [SHARED, png(40, 40, 10 + i), TAILS[i][:6]] for i in range(N)}
    return {i: [SHARED + TAILS[i]] for i in range(N)}


@pytest.fixture(scope="module")
def mm_pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("prefixmm")
    target = make_tiny_gemma_mm_fp8(d / "target", window=W, seed=6, gpu=True)
    assistant = make_tiny_assistant(d / "assistant", target, hidden=256, intermediate=512, seed=7)
    to_bf16(assistant, ("q_norm.weight",))
    return target, assistant


@pytest.fixture(scope="module")
def qwen_model(tmp_path_factory):
    return make_tiny_fp8_model(tmp_path_factory.mktemp("prefixq"), seed=5, mtp=True, gpu=True, attn=QWEN38_ATTN)[0]


def shared_run(model: Any, case: str, precise: str, caching: bool) -> tuple[dict[int, Bits], list[dict[str, Any]],
                                                                             Any]:
    """The nine requests' bits, each request's admissions in order and the scheduler: with `caching`, the first
    ALONE one at a time and the rest together; without, every request alone on an empty cache (its cold run)."""
    common = dict(device="cuda", arena=case == "image", max_num_seqs=8, budget=256, num_pages=2048,
                  max_model_len=512, caching=caching, precise=precise, refine_min=REFINE_MIN)
    if case == "qwen":
        f = QwenForcedRun(model, prompts("text"), ANSWERS, **common, **QWEN)
    else:
        f = ForcedRun(model, prompts(case), ANSWERS, **common, **GEMMA)
    s = f.run.sched
    admits: list[dict[str, Any]] = []
    admit = s._admit_one

    def recorded(req: Any) -> Any:
        h0 = s.prefix_hits + s.readmit_hits
        got = admit(req)
        if got == 0:  # Admit.ADMITTED
            admits.append({"rid": int(req.rid), **admission(req, s.step_id + 1, s.prefix_hits + s.readmit_hits - h0)})
        return got

    s._admit_one = recorded
    for i in range(ALONE if caching else N):
        f.add(i)
        f.finish(i)
    for i in range(ALONE, N if caching else 0):
        f.add(i)
    return f.all_bits(list(range(N))), admits, s


@pytest.fixture(scope="module")
def runs(fp8_pair, mm_pair, qwen_model):
    """`get(case, precise, caching)`: that run, once for the module's tests."""
    done: dict[tuple, Any] = {}
    models = {"text": fp8_pair, "image": mm_pair, "qwen": qwen_model}

    def get(case: str, precise: str = "fp8", caching: bool = True) -> Any:
        key = (case, precise, caching)
        if key not in done:
            done[key] = shared_run(models[case], case, precise, caching)
        return done[key]

    return get


def differ(a: Bits, b: Bits) -> list[int]:
    """The positions both runs kept whose hidden states' bits differ, after checking they kept every answer position
    of the shorter run."""
    common = sorted(set(a.hidden) & set(b.hidden))
    assert len(common) >= len(ANSWERS[0]) - 1, (len(common), sorted(a.hidden), sorted(b.hidden))
    return [p for p in common if not np.array_equal(a.hidden[p], b.hidden[p])]


def assert_same(a: Bits, b: Bits, rid: int) -> None:
    bad = differ(a, b)
    assert not bad, f"request {rid}: {len(bad)} positions' states differ, the first at {min(bad)}"
    common = sorted(set(a.hidden) & set(b.hidden))
    n, _, ldiff = logits_compared(a, b, common)
    assert n >= len(common) and not ldiff, f"request {rid}: {len(ldiff)} of {n} logits differ, {ldiff[:1]}"
    assert set(a.images) == set(b.images)
    rows = [p for p in a.images if not np.array_equal(a.images[p], b.images[p])]
    assert not rows, f"request {rid}: the encoder rows of the image at {rows} differ"


@pytest.mark.parametrize("case", ["text", "image", "qwen"])
def test_a_requests_bits_do_not_depend_on_how_its_prefix_was_reached(runs, case) -> None:
    """Under fp8: the cache-on run's requests (cold, resumed from the FP8 copy one at a time, resumed in a burst of
    four) have their cold runs' bits; the record shows the resumes (every request of the burst resumed) and no refine
    or precise hit."""
    cold, _, _ = runs(case, caching=False)
    warm, admits, s = runs(case)
    src = [a["from"] for a in admits]
    assert len(admits) == N and set(src) <= {None, "fp8"} and s.refines == s.precise_hits == 0, admits
    assert src.count("fp8") >= N - ALONE + 2 and all(a["cached"] > 0 for a in admits[ALONE:]), admits
    for rid in range(N):
        assert_same(cold[rid], warm[rid], rid)


@pytest.mark.parametrize("case", ["text", "image", "qwen"])
def test_the_refine_moves_the_bits_of_the_requests_after_it(runs, case) -> None:
    """The control, under reuse: one request refines the shared FP8 copy (its record's "refine", the counter by one);
    the requests before it have their cold runs' bits, it and every request after it (resumed from the precise copy)
    have other bits."""
    cold, _, _ = runs(case, caching=False)
    warm, admits, s = runs(case, "reuse")
    src = [a["from"] for a in admits]
    assert src.count("refine") == 1 and s.refines == 1, admits
    r = src.index("refine")
    assert set(src[:r]) <= {None, "fp8"} and set(src[r + 1:]) == {"precise"} and s.precise_hits == N - r - 1, admits
    assert admits[r]["refine"] > 300 - 64 and r <= 3, admits  # into the shared prompt's last grid (Qwen3.8's: 64)
    for rid in range(r):
        assert_same(cold[rid], warm[rid], rid)
    for rid in range(r, N):
        assert differ(cold[rid], warm[rid]), f"request {rid} kept its cold bits after the refine"
