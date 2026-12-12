"""Gemma 4's assistant in block FP8 beside a block-FP8 target on the GPU (`GemmaRunner.draft_fp8`; the CPU's tests:
tests/models/test_gemma4_assistant_fp8.py). CUDA, the kernel library and CUTLASS.

- **The GEMMs at the 31B assistant's shapes** (random weights): q (1,024 → 8,192 and 16,384), gate_up (1,024 →
  16,384), post (1,024 → 5,376) and the head (1,024 → 262,144), at 1 to 512 rows: the quantizer's bytes are the
  reference's, the GEMM is the dequantized product within a BF16 rounding, a row alone has the bits it has among the
  others, a CUDA graph replays it with new inputs; the CUTLASS workspace holds every configuration's need at any row
  count a server can run.
- **Forced runs** (`numerics_forced`, the tiny FP8 pair, MTP k = 3): with graphs the target's states are the
  unconverted drafter's bit for bit, and graphs give the eager run's states and acceptance; under the KV fake-quant
  (`--kv-dtype fp8`) a graph run is its eager twin bit for bit (while the fake-quant is installed the last layer runs
  the whole forward, so its V is rounded too).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from llm_mini_infer.kernels import build as kbuild
from llm_mini_infer.kernels import fp8, ops
from llm_mini_infer.runner.cuda.draft_head import DraftHead
from llm_mini_infer.runner.cuda.gemma import GemmaRunner
from llm_mini_infer.runner.cuda.graphs import no_gc

from ..scripts import numerics_forced as nfo
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture: an FP8 target and an assistant that converts
from ..support.kernel_cases import BF, DEV

pytestmark = [pytest.mark.gpu, pytest.mark.cutlass(reason="needs a CUDA GPU, the kernel library and CUTLASS")]

K = 1024  # the 31B assistant's hidden size: every converted GEMM's K
SHAPES = {"q-sliding": 8192, "q-full": 16384, "gate_up": 16384, "post": 5376, "head": 262144}  # N
ROWS = (1, 2, 8, 64, 128, 256, 512)


@pytest.fixture(scope="module")
def weights():
    """Each shape's random weight, block-quantized as the runner does (`quantize_weight_rows`)."""
    g = torch.Generator(device=DEV).manual_seed(5)
    return {name: fp8.quantize_weight_rows((torch.randn(n, K, device=DEV, generator=g) * 0.05).to(BF))
            for name, n in SHAPES.items()}


def within_a_rounding(out: torch.Tensor, want: torch.Tensor) -> bool:
    return bool(((out.float() - want).abs() <= want.abs() * 2 ** -7 + 1e-3).all())


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("name", SHAPES)
def test_the_draft_gemms_at_the_assistants_shapes(weights, name, m) -> None:
    """At each converted shape and row count: `ops.quant_fp8` writes `quant_ref`'s bytes and scales; `fp8.gemm` (the
    dispatch table's pick, as the runner calls it) is `gemm_ref` within a BF16 rounding; the first and last rows alone
    give their bits among the m rows."""
    w, ws = weights[name]
    g = torch.Generator(device=DEV).manual_seed(m)
    x = (torch.randn(m, K, device=DEV, generator=g) * 2).to(BF)
    a = ops.quant_fp8(x)
    ref = fp8.quant_ref(x)
    assert torch.equal(a.q.view(torch.uint8), ref.q.view(torch.uint8)) and torch.equal(a.s[:, :m], ref.s[:, :m])
    out = fp8.gemm(a, w, ws)
    assert out.shape == (m, w.shape[0]) and out.dtype == BF
    assert within_a_rounding(out, fp8.gemm_ref(a, w, ws, torch.float32)), (name, m)
    for i in {0, m - 1}:
        assert torch.equal(fp8.gemm(ops.quant_fp8(x[i:i + 1]), w, ws)[0], out[i]), (name, m, i)


def test_the_head_scores_on_its_copy_in_a_graph() -> None:
    """`DraftHead.logits` with the FP8 copy (the 31B's head shape) in a CUDA graph at 1, 8 and 64 rows: a replay with
    new inputs gives the eager call's bits, and those are the block-FP8 GEMM of the quantized hidden, widened."""
    head = (torch.randn(SHAPES["head"], K, device=DEV) * 0.05).to(BF)
    dh = DraftHead(head, fp8_copy=True)
    q, s = dh.q8
    assert torch.equal(q.view(torch.uint8), fp8.quantize_weight(head)[0].view(torch.uint8))
    for m in (1, 8, 64):
        x = (torch.randn(m, K, device=DEV) * 2).to(BF)
        dh.logits(x)  # the first call outside the graph (the CUTLASS workspace, as the runner's eager steps)
        graph = torch.cuda.CUDAGraph()
        with no_gc(), torch.cuda.graph(graph):
            y = dh.logits(x)
        x.copy_((torch.randn(m, K, device=DEV) * 2).to(BF))
        graph.replay()
        eager = dh.logits(x)
        assert torch.equal(y, eager) and eager.dtype == torch.float32
        assert torch.equal(eager, fp8.gemm(ops.quant_fp8(x), q, s).float())


def test_the_workspace_holds_every_draft_gemm() -> None:
    """The CUTLASS workspace (`fp8.CUTLASS_WORKSPACE_BYTES`, allocated once before any capture) holds what each
    converted shape needs at the configuration the dispatch table picks for it, and at every configuration, from 1 to
    16,384 rows (a server's draft rows are at most max_num_seqs: a GEMM that needs more would fail in a step)."""
    lib = kbuild.load_cutlass()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0)
    worst = 0
    for n in sorted(set(SHAPES.values())):
        swizzle = 8 if l2 and n * K > l2 else 1
        for m in sorted({*range(1, 1025), *(2 ** i for i in range(11, 15)), 1536, 3072, 12288}):
            for config in range(4):
                need = lib.lmk_fp8_gemm_sm120_workspace(m, n, K, config, swizzle, sm, 0)
                assert 0 <= need <= fp8.CUTLASS_WORKSPACE_BYTES, (m, n, config, need)
                worst = max(worst, need)
    print(f"largest workspace need: {worst} bytes")


# -- forced runs ---------------------------------------------------------------------------------------------------

SETS = {"model.max_model_len": 1024, "scheduler.max_num_batched_tokens": 256, "scheduler.max_num_seqs": 4,
        "dev.runner.cuda.memory_gb": 2.0, "speculative.num_speculative_tokens": 3}
EAGER = {"dev.runner.cuda.graphs": False}


@pytest.fixture(scope="module")
def forced(fp8_pair, tmp_path_factory):
    """`get(name)`: a forced run of the tiny FP8 pair's references, run once for the module: `fp8` (graphs), `eager`,
    `bf16` (graphs, `GemmaRunner.draft_fp8` off), `kv8` (graphs, `--kv-dtype fp8`) and `kv8-eager`. Returns
    (its folder, run.json)."""
    target, assistant = fp8_pair
    d = tmp_path_factory.mktemp("draft-fp8")
    text = [[(i * 53 + 7 + s * 131) % 480 + 3 for i in range(n)] for s, n in ((0, 60), (1, 150), (2, 40))]
    reqs = [dict(rid=i, workload="tiny", index=i, parts=[t], grammar="", forced=0) for i, t in enumerate(text)]
    refs = nfo.make_refs(target, reqs, assistant=assistant, sets=SETS, max_tokens=24)
    (d / "refs.json").write_text(json.dumps(refs, default=str))
    done: dict[str, tuple[Path, dict]] = {}
    arms = {"fp8": ({}, None, True), "eager": (EAGER, None, True), "bf16": ({}, None, False),
            "kv8": ({}, "fp8", True), "kv8-eager": (EAGER, "fp8", True)}

    def get(name: str) -> tuple[Path, dict]:
        if name not in done:
            sets, kv, on = arms[name]
            prev = GemmaRunner.draft_fp8
            GemmaRunner.draft_fp8 = on
            try:
                res = nfo.run_arm(d / "refs.json", switch="on", sets={**SETS, **sets}, out=d / name, kv_dtype=kv)
            finally:
                GemmaRunner.draft_fp8 = prev
            assert not res["wrong"], (name, res["wrong"])
            done[name] = (d / name / res["arm"], res)
        return done[name]

    return get


def test_graphs_keep_the_targets_states_and_the_eager_drafts(forced) -> None:
    """With graphs, the FP8 drafter's run has the BF16 drafter's target states bit for bit (`same`, the hidden states
    only), and the eager run's tokens, states and acceptance at every verify step (`same --common`: a graph run keeps
    the answer's states, an eager run the prompt's too), so its drafts' graphs give their eager steps' drafts. The FP8
    path ran: the stats count the converted projections and the head's copy."""
    (fp8_dir, fp8_run), (bf16_dir, bf16_run), (eager_dir, _) = forced("fp8"), forced("bf16"), forced("eager")
    st, sb = fp8_run["settings"]["runner"], bf16_run["settings"]["runner"]
    assert st["graphs"] and st["assistant_fp8_projections"] == 9 and st["draft_head"].endswith("block FP8")
    assert sb["assistant_fp8_projections"] == 0 and sb["draft_head_bytes"] == 0
    res = nfo.same(fp8_dir, bf16_dir, accept=False)
    assert res and all(r["ok"] for r in res), res
    res = nfo.same(fp8_dir, eager_dir, common=True)
    assert res and all(r["ok"] for r in res), res


def test_the_kv_fake_quant_in_graphs_is_its_eager_twin(forced) -> None:
    """`--kv-dtype fp8` with graphs gives its eager run's tokens and hidden states bit for bit (`same --common`): the
    last layer's kept rows, which store their V past the wrapped context method, are off while the fake-quant is
    installed. Without that, the graph run leaves the last full layer's prompt V in BF16."""
    (g, gr), (e, er) = forced("kv8"), forced("kv8-eager")
    assert gr["settings"]["runner"]["graphs"] and not er["settings"]["runner"]["graphs"]
    off = "every row (switched off)"  # `GemmaRunner.kept_rows` off while the fake-quant is installed
    assert gr["settings"]["runner"]["last_layer"] == er["settings"]["runner"]["last_layer"] == off
    assert forced("fp8")[1]["settings"]["runner"]["last_layer"] == "kept rows"  # without the fake-quant: the kept path
    res = nfo.same(g, e, common=True)
    assert res and all(r["ok"] for r in res), res
    assert GemmaRunner.kept_rows is True and GemmaRunner.draft_fp8 is True
