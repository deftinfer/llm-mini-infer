"""Answer reproducibility on CUDA (architecture.md, "Batch invariance"): with the batch-invariant parts on (the full
layers' fixed split, the sliding layers on our kernel, both heads on the invariant GEMM, the tower one image a call)
and the FP8 projections on CUTLASS at every M, a request's final hidden state and logits at every position, and its
images' encoder rows, have the same bits alone and beside other requests that arrive while it runs. Its answer is
forced by its grammar (`Forced` of tests/support/forced.py), so both runs' inputs agree; an FP8 target's assistant
drafts freely at k = 3 (its verify windows sit elsewhere in each run); CUDA graphs; every step split into its forward
and sampling graphs. The logits are the sampling graph's own (`forced.Logits`), compared per token id: the two runs'
steps have different mask unions, so a token's column in the sparse head moves between them.

- **Text:** a tiny FP8 target and its assistant.
- **An image:** a tiny multimodal FP8 model (its tower BF16, as a real FP8 checkpoint's) whose compared request
  carries an image, encoded alone in one run and in one step with another request's image in the other (a tower call
  each, the tower's attention on FlashInfer's ragged kernel); its encoder rows are compared as the ENCODE wrote them,
  and its span, which takes the sliding kernel's bidirectional pass, through the positions after it.
- **Long contexts:** the full layers' split sizes double with the position (16 keys to 512, then 32, then 64) and a
  prefill row's queries past 64 keys split by 16 (`attn512_prefill`): a request whose prompt passes 64 and whose answer
  passes 512 and 1024 positions, alone and beside requests that arrive while it runs.
- **The chunking:** the same request alone under chunk caps (64, 100: off the window page grid; 128 with a 1-token
  final chunk), with and without the prefix cache.
- **A prefix hit:** a request that resumes on a window page where an earlier request branched (one prefix of text,
  one holding an image span), against the same request computed from position 0.
- **The forced prefix** (an answer's first tokens forced): taken whole by the final chunk, alone and beside.
- **An FP8 KV cache** (`cache.kv_cache_dtype fp8`, the full layers' KV in E4M3): the text case alone and beside,
  other bits than over BF16 KV.
- **Draft overrides** (`dev.speculative.draft_overrides`): the table taught by a first pass of request 0's own
  grammar, so that every draft of its measured run it taught is its answer's; the target's bits are the run's without
  them, alone and beside, and its alone run's hidden states have the text case's golden digest.
- **The heads** (`ops.invariant_logits`): the sparse head off, every step on the dense head, alone and beside; and a
  token's column through either head, the sparse head's rows narrower than the vocabulary (16 and 300 of 512).
- **The golden:** each alone run's digest, recorded per GPU (its architecture and SM count) and tiny weights in
  tests/data/golden/batch_invariance.json (`tests/support/golden.py`): a new torch, CUDA, cuBLAS, FlashInfer or kernel
  build shows whether it moved the bits. `--refresh-golden` records this GPU's entries.

CUDA, the kernel library and the CUTLASS library only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ..support import golden
from ..support.forced import Bits, ForcedRun
from ..support.gemma_gpu import W, to_bf16
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture: an FP8 target and its assistant
from ..support.gemma_images import png
from ..support.invariance import logits_compared
from ..support.tiny_gemma import make_tiny_assistant, make_tiny_gemma_mm_fp8

pytestmark = [pytest.mark.gpu,
              pytest.mark.cutlass(reason="needs a CUDA GPU, the kernel library and the CUTLASS library")]

VOCAB = 512  # the tiny models' (tests/support/tiny_gemma.py)
INVARIANT = dict(sparse_head=True, draft_universe=True, pdl=True, attn512_split_keys=32, window_split_keys=16,
                 invariant_head=True, encode_per_image=True, batch_invariant=True)
LONG = dict(max_model_len=1280, attn512_split_keys=16, attn512_prefill=(64, 16))  # sizes 16, 32, 64; prefill splits
GOLDEN = golden.GOLDEN_DIR / "batch_invariance.json"


def tokens(n: int, seed: int, top: int = VOCAB - 3) -> list[int]:
    return np.random.default_rng(seed).integers(3, top, n).tolist()


def text(n: int, seed: int) -> list[int]:
    return tokens(n, seed, 490)  # below the multimodal model's image tokens (500-503)


SHARED = tokens(140, 99)  # the hit cases' shared prefix (below the image tokens)
CASES = {  # each request's prompt (its parts) and forced answer
    "text": ({0: [tokens(70, 1)], 1: [tokens(120, 2)], 2: [tokens(35, 3)], 3: [tokens(90, 4)]},
             {r: tokens(30 + 7 * r, 10 + r) for r in range(4)}),
    "long": ({0: [tokens(600, 41)], 1: [tokens(120, 42)], 2: [tokens(200, 43)], 3: [tokens(90, 44)]},
             {0: tokens(520, 45), 1: tokens(30, 46), 2: tokens(40, 47), 3: tokens(50, 48)}),
    "image": ({0: [text(20, 21), png(48, 36, 1), text(12, 22)], 1: [text(9, 23), png(40, 40, 2), text(5, 24)],
               2: [text(60, 25)], 3: [text(14, 26), png(30, 60, 3), text(8, 27)]},
              {r: text(30 + 7 * r, 30 + r) for r in range(4)}),
    # a prompt alone under chunk caps: 220 tokens, and 129 (its last chunk one token under a cap of 128)
    "cap": ({0: [text(220, 71)], 1: [text(30, 72)], 2: [text(40, 73)], 3: [text(50, 74)]},
            {r: text(25, 80 + r) for r in range(4)}),
    "tail": ({0: [text(129, 75)], 1: [text(30, 76)], 2: [text(40, 77)], 3: [text(50, 78)]},
             {r: text(20 + 3 * r, 90 + r) for r in range(4)}),
    # requests 0, 1 and 3 share a prefix: 0 runs, then 1, which leaves a checkpoint where they branch, on a window
    # page; then 3 resumes there. The image one's prefix holds an image span, which the resume lies past
    "hit": ({0: [SHARED + text(30, 51)], 1: [SHARED + text(20, 52)], 2: [text(50, 53)], 3: [SHARED + text(25, 54)]},
            {r: text(25, 60 + r) for r in range(4)}),
    "hit-image": ({r: [text(30, 61), png(48, 36, 4), text(70, 62) + text(20 + 5 * r, 63 + r)] for r in (0, 1, 3)} |
                  {2: [text(50, 64)]}, {r: text(25, 70 + r) for r in range(4)}),
}


@pytest.fixture(scope="module")
def mm_pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("binvmm")
    target = make_tiny_gemma_mm_fp8(d / "target", window=W, seed=6, gpu=True)
    assistant = make_tiny_assistant(d / "assistant", target, hidden=256, intermediate=512, seed=7)
    to_bf16(assistant, ("q_norm.weight",))
    return target, assistant


def run(pair, case: str, beside: bool, forced: int = 0, teach: bool = False, cap: int = 0, **switches) -> Bits:
    """Request 0's forced answer, alone or beside requests 1-3; its captures where its inputs are the reference's.
    `forced`: the forced prefix's tokens. `teach`: draft overrides on, the table taught first by a pass of request 0's
    prompt under its grammar (request 100), the prefix cache off so that the pass leaves the run no hit. `cap`: the
    scheduler's chunk cap (long_prefill_token_threshold). The hit cases return request 3's: after requests 0 and 1
    (`beside`: resumed from their checkpoint), or alone (cold)."""
    prompts, answers = CASES[case]
    if teach:
        prompts, answers = {**prompts, 100: prompts[0]}, {**answers, 100: answers[0]}
        switches = dict(switches, draft_overrides=True, caching=False)
    f = ForcedRun(pair, prompts, answers, device="cuda", arena="image" in case, window=W, wps=16,
                  max_num_seqs=8, budget=256, num_pages=2048, forced=forced, forced_prefix=forced > 0,
                  **{**INVARIANT, **switches})
    if teach:
        ids, refs = f.prompts[100]
        f.run.add(100, ids, max_tokens=len(answers[0]) + 8, grammar="forced:0", ignore_eos=False, images=refs)
        f.run.run()
        assert f.run.sched.ftable.learned >= len(answers[0]) - forced - 1
    if "attn512_prefill" in switches:  # the settings reached the full layers' kernel (a run without them is invariant)
        a = f.run.r.attn_f
        assert (a.split_keys, (a.prefill_from, a.prefill_keys)) == (switches["attn512_split_keys"],
                                                                     switches["attn512_prefill"])
    f.run.sched.chunk_cap = cap
    if case.startswith("hit"):
        if beside:
            for rid in (0, 1):
                f.add(rid)
                f.finish(rid)
        f.add(3)
        bits = f.bits(3)
        a, b = f.prompts[0][0], f.prompts[1][0]
        branch = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) // 16 * 16  # the window page 1 left
        assert f.run.cached[3] == (branch if beside else 0) and branch > 16, (f.run.cached, branch)
        return bits
    if not beside:
        f.add(0)
    elif case == "text":  # 1 and 2 decode while 0's prompt prefills; 3's prompt prefills beside 0's answer
        f.add(1)
        f.add(2)
        f.steps(3)
        f.add(0)
        f.steps(4)
        f.add(3)
    elif case == "long":  # 1 decodes while 0's prompt prefills in chunks; 3's prompt prefills beside 0's answer, and
        # 2's (200 tokens) beside it again once it is well into its answer
        f.add(1)
        f.steps(3)
        f.add(0)
        f.steps(4)
        f.add(3)
        f.steps(40)
        f.add(2)
    else:  # 0's image and 1's in one ENCODE (a tower call each) and one prefill beside 2's decode; then 3's image
        f.add(2)
        f.steps(3)
        f.add(0)
        f.add(1)
        f.steps(4)
        f.add(3)
    return f.bits(0)


@pytest.fixture(scope="module")
def runs(fp8_pair, mm_pair):
    """`get(case, beside, **switches)`: that run's captures, run once for the module's tests."""
    done: dict[tuple, Bits] = {}

    def get(case: str, beside: bool, **switches) -> Bits:
        k = (case, beside, tuple(sorted(switches.items())))
        if k not in done:
            done[k] = run(mm_pair if "image" in case else fp8_pair, case, beside, **switches)
        return done[k]

    return get


def same_states(alone: Bits, beside: Bits, case: str, forced: int = 0) -> list[int]:
    """The positions both runs kept, asserted to hold the same hidden states' bits."""
    common = sorted(set(alone.hidden) & set(beside.hidden))
    # the prompt's last position and every answer position but the EOS's (and the forced prefix's, never sampled)
    assert len(common) >= len(CASES[case][1][0]) - forced
    differ = [p for p in common if not np.array_equal(alone.hidden[p], beside.hidden[p])]
    assert not differ, f"{len(differ)} of {len(common)} positions' states differ, the first at {min(differ)}"
    return common


@pytest.mark.parametrize("case", ["text", "image"])
def test_a_requests_bits_do_not_depend_on_the_requests_beside_it(runs, case) -> None:
    alone, beside = runs(case, False), runs(case, True)
    if case == "image":  # 0's image alone, then in one ENCODE with 1's (each its own tower call): its rows first
        assert alone.encodes == [1] and 2 in beside.encodes and set(beside.calls) == {1}, beside.encodes
        assert len(alone.images) == 1 and set(alone.images) == set(beside.images)
        differ = [p for p in alone.images if not np.array_equal(alone.images[p], beside.images[p])]
        assert not differ, f"the encoder rows of the image at {differ} differ"
    common = same_states(alone, beside, case)
    n, moved, differ = logits_compared(alone, beside, common)
    assert n >= len(common)  # at least each position's forced token
    assert not differ, f"{len(differ)} of {n} logits differ, the first at (position, token) {differ[0]}"
    assert alone.heads.sparse > 0 and beside.heads.sparse > 0 and moved > 0  # columns that moved kept their bits


def test_a_requests_bits_do_not_depend_on_the_requests_beside_it_over_an_fp8_kv_cache(runs) -> None:
    alone, beside = runs("text", False, kv_cache_dtype="fp8"), runs("text", True, kv_cache_dtype="fp8")
    common = same_states(alone, beside, "text")
    n, _, differ = logits_compared(alone, beside, common)
    assert n >= len(common) and not differ, f"{len(differ)} of {n} logits differ"
    bf16 = runs("text", False)
    assert any(not np.array_equal(alone.hidden[p], bf16.hidden[p]) for p in common)  # FP8 KV: other bits


def test_a_requests_bits_do_not_depend_on_the_draft_counts(runs) -> None:
    """A draft count per step (`dev.speculative.adaptive`; forced schedules, `count_schedule`): request 0 alone at a
    fixed k, alone under a schedule, and beside requests 1-3 under others (verify rows 2, 3 and 4 wide; lowering, and
    raising through a step that verifies what its rows hold and drafts k, then 4 wide again after it) has the same
    hidden states' and logits' bits every time: a row's bits depend neither on the rows beside it nor on its window's
    width."""
    alone = runs("text", False)
    for beside, schedule in ((False, (1, 3, 2)), (True, (1, 3, 2)), (True, (2, 1, 1, 3)), (True, (3, 3, 1, 3, 2))):
        other = runs("text", beside, draft_counts=(1, 2), count_schedule=schedule)
        common = same_states(alone, other, "text")
        n, _, differ = logits_compared(alone, other, common)
        assert n >= len(common) and not differ, \
            f"{schedule}: {len(differ)} of {n} logits differ, the first at {differ[:1]}"
        assert other.heads.sparse > 0


def test_a_requests_bits_do_not_depend_on_the_draft_counts_past_the_split_sizes(runs) -> None:
    """The draft counts' test at the long case's sizes (`LONG`: splits of 16 keys, 32 past 512, 64 past 1024; a
    prefill query past 64 keys split by 16): request 0's answer under schedules of counts, alone and beside requests
    1-3, has the bits of its run at a fixed k at every position both kept, past both size boundaries."""
    alone = runs("long", False, **LONG)
    for beside, schedule in ((False, (2, 1, 3)), (True, (1, 3, 2)), (True, (3, 1, 1, 2))):
        other = runs("long", beside, draft_counts=(1, 2), count_schedule=schedule, **LONG)
        common = same_states(alone, other, "long")
        assert max(common) > 1024, schedule  # the answer passes both size boundaries
        n, _, differ = logits_compared(alone, other, common)
        assert n >= len(common) and not differ, \
            f"{schedule}: {len(differ)} of {n} logits differ, the first at {differ[:1]}"
        assert other.heads.sparse > 0


def test_a_requests_bits_do_not_depend_on_the_requests_beside_it_past_the_split_sizes(runs) -> None:
    """The full layers' split sizes double with a query's position (16 keys, 32 past 512, 64 past 1024) and a prefill
    row splits the queries past 64 keys by 16: request 0's 600-token prompt (chunked by the budget, its queries past 64
    split) and 520-token answer (its decode queries past 512 and 1024) have the same bits alone and beside requests
    that arrive while it runs, a prefill row of 200 tokens among them."""
    alone, beside = runs("long", False, **LONG), runs("long", True, **LONG)
    assert max(alone.hidden) > 1024 and min(alone.hidden) < 600  # the answer passes both size boundaries
    common = same_states(alone, beside, "long")
    assert max(common) > 1024
    n, moved, differ = logits_compared(alone, beside, common)
    assert n >= len(common)
    assert not differ, f"{len(differ)} of {n} logits differ, the first at (position, token) {differ[0]}"
    assert alone.heads.sparse > 0 and beside.heads.sparse > 0 and moved > 0


@pytest.mark.parametrize(("case", "cap", "caching"), [("cap", 64, True), ("cap", 100, False), ("tail", 128, True),
                                                      ("tail", 64, True), ("cap", 0, False)])
def test_a_requests_bits_do_not_depend_on_its_chunking(runs, case, cap, caching) -> None:
    """The same request alone, its prompt cut by the step's budget (256) or by a chunk cap, on the window page grid or
    off it (100), with the prefix cache or without it; the 129-token prompt's last chunk under a cap of 128 is one
    token."""
    alone, capped = runs(case, False), runs(case, False, cap=cap, caching=caching)
    common = same_states(alone, capped, case)
    n, _, differ = logits_compared(alone, capped, common)
    assert n >= len(common) and not differ, f"{len(differ)} of {n} logits differ, the first at {differ[:1]}"


@pytest.mark.parametrize("case", ["hit", "hit-image"])
def test_a_hit_on_a_checkpoint_gives_the_cold_bits(runs, case) -> None:
    """Request 3 shares a prefix with requests 0 and 1, which ran before it one at a time: it resumes on the window
    page where 1 branched from 0 (in the image case past an image span the prefix holds), and its states, logits and
    image rows have the bits it gets computing its prompt from position 0 alone."""
    cold, hit = runs(case, False), runs(case, True)
    common = sorted(set(cold.hidden) & set(hit.hidden))
    assert len(common) >= len(CASES[case][1][3])
    bad = [p for p in common if not np.array_equal(cold.hidden[p], hit.hidden[p])]
    assert not bad, f"{len(bad)} of {len(common)} positions' states differ, the first at {min(bad)}"
    n, _, differ = logits_compared(cold, hit, common)
    assert n >= len(common) and not differ, f"{len(differ)} of {n} logits differ, the first at {differ[:1]}"
    assert set(cold.images) == set(hit.images) and len(cold.images) == (case == "hit-image")
    assert all(np.array_equal(cold.images[p], hit.images[p]) for p in cold.images)


def test_the_forced_prefix_is_taken_whole(runs) -> None:
    """With the forced prefix (an answer's first 4 tokens forced), the final chunk takes them whole, alone and beside:
    their positions and the first sample after them run in the prefill row either way."""
    alone, beside = runs("text", False, forced=4), runs("text", True, forced=4)
    assert min(alone.hidden) == len(CASES["text"][0][0][0]) + 4 - 1  # the prompt's; the forced positions not sampled
    common = same_states(alone, beside, "text", forced=4)
    n, _, differ = logits_compared(alone, beside, common)
    assert n >= len(common) and not differ, f"{len(differ)} of {n} logits differ, the first at {differ[:1]}"


def test_draft_overrides_leave_a_requests_bits(runs, fp8_pair) -> None:
    """Draft overrides on, the table taught by a first pass of request 0's grammar: request 0 alone and beside requests
    1-3 has the hidden states' and logits' bits of its alone run without them, every step on the sparse head, the
    overrides applied (most of its drafts); its alone run's hidden states have the text case's golden digest, never
    refreshed here. (Its logits' digest holds each position's columns, the union of its step's masks, which the
    overrides widen: longer runs of valid drafts fill more masks. Every token both runs scored keeps its bits.)"""
    base = runs("text", False)
    for beside in (False, True):
        other = runs("text", beside, teach=True)
        h = other.heads
        assert h.overrides > 0 and h.dense_over_cap == h.dense_unconstrained == h.dense_off == 0, h
        common = same_states(base, other, "text")
        n, _, differ = logits_compared(base, other, common)
        assert n >= len(common) and not differ, f"beside {beside}: {len(differ)} of {n} logits differ, {differ[:1]}"
    alone = runs("text", False, teach=True)
    rec = json.loads(GOLDEN.read_text())[golden.key("text", golden.gpu(), golden.weights_digest(fp8_pair))]
    assert golden.bits_digest(alone.hidden, alone.logits, alone.images)["hidden"] == rec["hidden"]


def test_the_dense_heads_logits_beside_other_requests(runs) -> None:
    """The sparse head off, every step on the dense head, whose GEMM runs at each step's sample rows: the states and
    every token's logits keep their bits beside other requests (the invariant GEMM's columns do not depend on M)."""
    alone, beside = runs("text", False, sparse_head=False), runs("text", True, sparse_head=False)
    assert alone.heads.sparse == beside.heads.sparse == 0
    common = same_states(alone, beside, "text")
    n, _, differ = logits_compared(alone, beside, common)
    assert n == VOCAB * len(common)  # every token's
    assert not differ, f"{len(differ)} of {n} logits differ, the first at (position, token) {differ[0]}"


@pytest.mark.parametrize("rows", [16, 300])
def test_the_sparse_and_the_dense_head_give_a_column_the_same_bits(runs, rows) -> None:
    """The head a step takes changes no bit: request 0 alone and beside requests 1-3 with the sparse head on, its
    rows `rows` (its N, narrower than the vocabulary; a union past them takes the dense head), against its alone run on
    the dense head alone (N the vocabulary): the same states, and every token the sparse run scored has the dense
    run's bits, at every step's M."""
    dense = runs("text", False, sparse_head=False)
    for beside in (False, True):
        sparse = runs("text", beside, sparse_head_rows=rows)
        assert sparse.heads.sparse > 0, sparse.heads
        common = same_states(dense, sparse, "text")
        n, _, differ = logits_compared(dense, sparse, common)
        assert n >= len(common) and not differ, f"beside {beside}: {len(differ)} of {n} logits differ, {differ[:1]}"


@pytest.mark.parametrize("case", ["text", "image", "long", "text-kvfp8"])
def test_the_alone_runs_bits_are_the_golden(runs, case, fp8_pair, mm_pair, refresh_golden) -> None:
    """Request 0's alone run per case (the long one at `LONG`'s sizes, which its entry's name does not record: a change
    to them changes its digest; `-kvfp8`: over an FP8 KV cache) against this GPU's entry for the case's weights."""
    base = case.removesuffix("-kvfp8")
    alone = runs(base, False, **(LONG if base == "long" else {}),
                 **({"kv_cache_dtype": "fp8"} if case.endswith("-kvfp8") else {}))
    entry = golden.key(case, golden.gpu(), golden.weights_digest(mm_pair if case == "image" else fp8_pair))
    golden.check(GOLDEN, entry, golden.bits_digest(alone.hidden, alone.logits, alone.images), refresh=refresh_golden,
                 stack=golden.versions(), test="tests/runner/test_batch_invariance_gpu.py")
