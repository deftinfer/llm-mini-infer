"""The FP8 GEMM bench (tests/scripts/fp8_gemm_bench.py) on the CPU: its projections are the model's own (the tiny FP8
models, built from their config alone and from their checkpoints), its byte accounting, the launch geometry of
CUTLASS's tile scheduler on SM120, the arms and tables it runs, and its read of bench/engines/gpu_control.py."""

from __future__ import annotations

import argparse
import json

import pytest
import torch
from safetensors import safe_open

from llm_mini_infer.kernels import fp8
from llm_mini_infer.models.fp8 import Fp8Linear

from ..scripts import fp8_gemm_bench as fb
from ..support.tiny_gemma import make_tiny_gemma_fp8
from ..support.tiny_qwen import make_tiny_fp8_model

L2 = 128 << 20  # an RTX PRO 6000's L2
SMS = 188


@pytest.fixture(scope="module", params=["qwen", "gemma"])
def tiny(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(f"bench_{request.param}")
    if request.param == "qwen":
        return request.param, make_tiny_fp8_model(path, seed=1, mtp=True)[0]
    return request.param, make_tiny_gemma_fp8(path, seed=1)[0]


def built(family: str, model_dir):
    if family == "qwen":
        from llm_mini_infer.models.qwen3_5.model import build_model

        return build_model(model_dir, torch.device("cpu"), torch.float32, mtp=True)
    from llm_mini_infer.models.gemma4.model import build_model

    return build_model(model_dir, torch.device("cpu"), torch.float32)


def test_the_projections_are_the_loaded_models(tiny) -> None:
    """From config.json alone, the bench lists the loaded model's block-FP8 projections in its module order, with
    their fused shapes; the step's weight bytes are the loaded weights' and FP32 scales'; the MTP layer is apart."""
    family, model_dir = tiny
    projs, _ = fb.projections(fb.read_config(model_dir))
    model = built(family, model_dir)
    mods = [(name, m) for name, m in model.named_modules() if isinstance(m, Fp8Linear)]
    assert [(p.name, p.n, p.k) for p in projs] == [(n, m.out_features, m.in_features) for n, m in mods]
    assert {p.part for p in projs} == ({"target", "mtp"} if family == "qwen" else {"target"})
    assert all((p.part == "mtp") == p.name.startswith("mtp.") for p in projs)
    loaded = sum(m.weight.numel() * m.weight.element_size() + m.weight_scale.numel() * 4
                 for name, m in mods if not name.startswith("mtp."))
    assert fb.step_bytes(projs, 1)["weights"] == loaded
    assert fb.step_bytes(projs, 1)["gemms"] == sum(not n.startswith("mtp.") for n, _ in mods)


def test_the_fused_shapes_hold_the_checkpoints_fp8_tensors(tiny) -> None:
    """The checkpoint's own e4m3 tensors (unfused: q, k, v, gate, up...) hold as many weight bytes as the bench's
    fused projections, MTP layer included."""
    _, model_dir = tiny
    projs, _ = fb.projections(fb.read_config(model_dir))
    stored = 0
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(f, "pt") as st:
            for name in st.keys():  # noqa: SIM118 (safe_open is no dict)
                t = st.get_slice(name)
                if t.get_dtype() == "F8_E4M3":
                    rows, cols = t.get_shape()
                    stored += rows * cols
    assert stored == sum(p.n * p.k for p in projs)


def test_the_byte_accounting_by_hand() -> None:
    m, n, k = 6, 5376, 21504
    assert fb.weight_bytes(n, k) == n * k + 42 * 168 * 4
    assert fb.act_bytes(m, k) == m * k + 168 * m * 4
    assert fb.out_bytes(m, n) == m * n * 2
    assert fb.gemm_bytes(m, n, k) == fb.weight_bytes(n, k) + fb.act_bytes(m, k) + fb.out_bytes(m, n)
    projs = [fb.Proj("a.qkv_proj", 256, 128, "target"), fb.Proj("a.o_proj", 128, 256, "target"),
             fb.Proj("mtp.a.o_proj", 128, 256, "mtp")]
    b = fb.step_bytes(projs, 3)
    assert b == {"gemms": 2, "weights": 256 * 128 + 2 * 4 + 128 * 256 + 2 * 4,
                 "activations": 3 * 128 + 3 * 4 + 3 * 256 + 6 * 4, "outputs": 3 * 256 * 2 + 3 * 128 * 2,
                 "total": b["weights"] + b["activations"] + b["outputs"]}
    assert fb.step_bytes(projs, 3, "mtp")["gemms"] == 1


def test_layout_writes_the_shapes_and_the_steps(tiny, tmp_path, capsys) -> None:
    family, model_dir = tiny
    out = tmp_path / "layout.json"
    assert fb.main(["layout", "--model", str(model_dir), "--ms", "1,6", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    projs, _ = fb.projections(fb.read_config(model_dir))
    assert rep["family"] == ("qwen3_5" if family == "qwen" else "gemma4")
    assert sum(s["target"] + s["mtp"] for s in rep["shapes"]) == len(projs)
    assert rep["step"]["6"] == fb.step_bytes(projs, 6)
    assert bool(rep["mtp"]) == (family == "qwen")
    assert "target GEMMs a step" in capsys.readouterr().out


def test_the_geometry_of_the_n5376_waves() -> None:
    """Gemma 4's 5,376-wide outputs (42 tiles of 128 columns) on 188 SMs, one block a tile and one resident an SM: the
    cooperative 128 x 128 tiles pass a wave at M = 513 and 1,025 (a last round of 22, then 2 tiles), the ping-pong
    64 x 128 ones at M = 513 too; the swap-AB decode tiles leave 146 SMs without a block."""
    n, k = 5376, 21504  # down: 116 MB, within the L2: swizzle 1
    g = fb.geometry(512, n, k, 2, SMS, L2)
    assert (g["tiles"], g["grid"], g["rounds"], g["swizzle"]) == (168, 168, 1, 1)
    g = fb.geometry(513, n, k, 2, SMS, L2)
    assert (g["tiles"], g["grid"], g["rounds"], g["last_round"]) == (210, 210, 2, 22)
    g = fb.geometry(1025, n, k, 2, SMS, L2)
    assert (g["tiles"], g["rounds"], g["last_round"]) == (378, 3, 2)
    g = fb.geometry(513, n, k, 1, SMS, L2)
    assert (g["tiles"], g["rounds"], g["last_round"]) == (378, 3, 2)
    g = fb.geometry(6, n, k, 0, SMS, L2)
    assert (g["tiles"], g["grid"], g["rounds"]) == (42, 42, 1)
    assert fb.geometry(513, n, k, 2, SMS, L2, blocks_per_sm=2)["rounds"] == 1


def test_the_swizzle() -> None:
    """gate_up (43,008 x 5,376, 231 MB) exceeds the L2, so `gemm_cutlass` passes swizzle 8; every other projection of
    Gemma 4 31B fits it (down is 116 MB) and gets 1; a number forces one."""
    assert fb.swizzle_for(43008, 5376, L2) == 8 and fb.swizzle_for(5376, 21504, L2) == 1
    assert fb.swizzle_for(43008, 5376, L2, "1") == 1 and fb.swizzle_for(43008, 5376, 0) == 1
    assert fb.geometry(640, 43008, 5376, 2, SMS, L2, "4")["swizzle"] == 4


def test_the_arms() -> None:
    assert fb.parse_ms("1-4,6,144,3") == [1, 2, 3, 4, 6, 144]
    with pytest.raises(ValueError):
        fb.parse_ms("0-3")
    assert fb.parse_arm("default") == ("default", "auto", None) and fb.parse_arm("r1@1") == ("r1", "1", None)
    assert fb.parse_arm("default/0") == ("default", "auto", 0) and fb.parse_arm("c2@8/3") == ("c2", "8", 3)
    for bad in ("default@3", "default/", "default/x", "default/-1", "default/²"):
        with pytest.raises(SystemExit):
            fb.parse_arm(bad)
    assert fb.arm_waves(fp8, None) == fp8.TAIL_SPLIT_WAVES and fb.arm_waves(fp8, 0) == 0
    tables = {"r1": [[192, fb.BIG, "cutlass", 1]] + [list(r) for r in fp8.DEFAULT_TABLE]}
    assert fb.table_for(fp8, "default", tables) == list(fp8.DEFAULT_TABLE)
    assert fb.table_for(fp8, "c3", tables) == [(fb.BIG, fb.BIG, "cutlass", 3)]
    assert fb.table_for(fp8, "r1", tables)[0] == (192, fb.BIG, "cutlass", 1)
    with pytest.raises(SystemExit):
        fb.table_for(fp8, "c4", tables)
    shapes = [{"label": "gate_up_proj 43008x5376", "n": 43008}, {"label": "down_proj 5376x21504", "n": 5376}]
    before = fp8.table()
    got = fb.picks(fp8, fb.table_for(fp8, "r1", tables), [144, 256], shapes)
    assert got == {"144": {"gate_up_proj 43008x5376": 1, "down_proj 5376x21504": 1},
                   "256": {"gate_up_proj 43008x5376": 2, "down_proj 5376x21504": 1}}
    assert fp8.table() == before
    assert fb.parse_pdl("on,off") == [True, False]
    shapes.append({"label": "o_proj 5376x8192", "n": 5376})
    got = fb.splits(fp8, list(fp8.DEFAULT_TABLE), 3, [512, 640, 1152], shapes, SMS)
    assert got == {"512": {}, "640": {"down_proj 5376x21504": 512, "o_proj 5376x8192": 512},
                   "1152": {"down_proj 5376x21504": 1024, "o_proj 5376x8192": 1024}}
    assert fb.splits(fp8, list(fp8.DEFAULT_TABLE), 1, [1152], shapes, SMS) == {"1152": {}}
    assert fb.splits(fp8, [(fb.BIG, fb.BIG, "cutlass", 2)], 3, [640], shapes, SMS) == {"640": {}}  # no narrower tail
    assert fp8.table() == before


def test_the_swizzle_policy_replaces_and_restores_the_gemm() -> None:
    orig = fp8.gemm_cutlass
    with fb.swizzle_policy(fp8, "auto"):
        assert fp8.gemm_cutlass is orig
    with fb.swizzle_policy(fp8, "1"):
        assert fp8.gemm_cutlass is not orig
    assert fp8.gemm_cutlass is orig


def test_the_gpu_controls_sampler_and_summary_load() -> None:
    """The bench reads bench/engines/gpu_control.py by path: `Sampler` (its samples as (monotonic s, SM MHz, W,
    event-reason mask)) and `summarize`, which `conditions` extends with the share of samples at the software power
    cap."""
    gc = fb.load_gpu_control()
    assert callable(gc.Sampler) and {"start", "stop"} <= set(dir(gc.Sampler)) and gc.Sampler(200).samples == []
    samples = [(1.0, 2000.0, 590.0, 0x4), (2.0, 2100.0, 600.0, 0x0), (3.0, 1900.0, 600.0, 0x4), (9.0, 1.0, 1.0, 0x4)]
    c = fb.conditions(gc, samples, 0.5, 3.5)
    assert c["sm_mhz_median"] == 2000.0 and c["power_w_median"] == 600.0 and c["throttle"] == [4]
    assert c["capped_share"] == round(2 / 3, 3) and c["samples"] == 3
    assert fb.conditions(gc, samples, 20.0, 21.0)["capped_share"] is None


def test_the_bits_check_draws_the_shapes_attention_first() -> None:
    """The bits check seeds each shape by its place (`layer_order`): the attention's shapes (sliding, then full), then
    the MLP's, so Gemma 4 31B's six come in the order its earlier checks drew them."""
    projs, _ = fb.projections(fb.read_config(fb.ROOT / "tests/data/gemma-4-31b-it-fp8-block.config.json"))
    order = fb.layer_order(projs)
    got = sorted(order, key=order.get)
    assert got == [(16384, 5376), (18432, 5376), (5376, 8192), (5376, 16384), (43008, 5376), (5376, 21504)]


def test_every_modes_help_prints(capsys) -> None:
    """`--help` of the bench and of each of its modes: argparse formats the help strings only then, and a bare `%` in
    one raises there."""
    ap = fb.parser()
    (modes,) = (a.choices for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    assert {"layout", "ceiling", "shapes", "step", "bits"} <= set(modes)
    for args in ([], *([mode] for mode in modes)):
        with pytest.raises(SystemExit) as done:
            fb.main([*args, "--help"])
        out = capsys.readouterr().out
        assert done.value.code == 0 and out.startswith("usage: ") and " ".join(args) in out
