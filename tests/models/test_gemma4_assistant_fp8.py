"""Gemma 4's assistant in block FP8 beside a block-FP8 target (`models.gemma4.assistant`'s `to_fp8`, the draft head's
FP8 copy in `runner.cuda.draft_head`, `GemmaRunner.draft_fp8`) on tiny random models (CPU, fp32, the reference ops):
without a conversion the assistant is the checkpoint's, bit for bit; the converted call sites are the block-FP8
definition and the others BF16; the whole-vocabulary head scores on its FP8 copy, a reduced head and the universe head
on the BF16 table; in the engine the drafter runs on them and the target's states do not change."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_mini_infer.kernels import fp8, ops
from llm_mini_infer.kernels import gemma_ops as gops
from llm_mini_infer.models.fp8 import Fp8Linear
from llm_mini_infer.models.gemma4 import assistant as amod
from llm_mini_infer.models.gemma4 import model as gmodel
from llm_mini_infer.models.gemma4.backend import Gemma4Context
from llm_mini_infer.models.gemma4.model import linear
from llm_mini_infer.runner.cuda.draft_head import DraftHead, SubsetHead
from llm_mini_infer.runner.cuda.gemma import GemmaRunner

from ..scripts import numerics_forced as nfo
from ..support.tiny_gemma import FP8_CPU_DIMS, Direct, make_tiny_assistant, make_tiny_gemma, make_tiny_gemma_fp8
from .test_gemma4_assistant import drafter_meta

W = 8
SEQ = [(i * 37 + 11) % 500 for i in range(40)]
POSITIONS = [2, 7, 8, 15, 23, 38]
WIDE = {"q": 4, "gate_up": 4, "post": 1}  # the converted kinds' projections (4 layers)
NARROW = {"pre": 1, "o": 4, "down": 4}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A tiny BF16-format target and an assistant whose every projection dim is a multiple of 128."""
    d = tmp_path_factory.mktemp("d8")
    target = make_tiny_gemma(d / "target", window=W, seed=3, dims=FP8_CPU_DIMS)
    return target, make_tiny_assistant(d / "assistant", target, seed=4, hidden=128, intermediate=128)


def stock_forward(a: amod.Gemma4Assistant, emb: torch.Tensor, hidden: torch.Tensor, ctx: Gemma4Context,
                  lin=linear) -> tuple[torch.Tensor, torch.Tensor]:
    """`Gemma4Assistant.forward` as it was before its call sites went through `project` (every projection
    `linear(x, weight)`), on the stock assistant's weights `a`; `lin(x, w)`: the projection to use instead."""
    residual = lin(torch.cat([emb, hidden], dim=-1), a.pre_projection.weight)
    layers = a.layers
    x = layers[0].input_layernorm(residual)
    last = len(layers) - 1
    for i, layer in enumerate(layers):
        at = layer.self_attn
        q = ctx.q_rope(at, lin(x, at.q_proj.weight))
        o = lin(ctx.attention(at, q), at.o_proj.weight)
        residual, h = gops.sandwich(o, residual, layer.post_attention_layernorm.weight,
                                    layer.pre_feedforward_layernorm.weight, layer.eps)
        m = lin(gops.gelu_tanh_mul(lin(h, layer.mlp.gate_up_proj.weight)), layer.mlp.down_proj.weight)
        nxt = a.norm.weight if i == last else layers[i + 1].input_layernorm.weight
        residual, x = gops.sandwich(m, residual, layer.post_feedforward_layernorm.weight, nxt, layer.eps,
                                    scalar=layer.layer_scalar)
    return x, lin(x, a.post_projection.weight)


def fp8_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The block-FP8 projection by its definition: the activation quantized per token and group of 128, the weight
    per 128 x 128 block (absmax / 448), multiplied dequantized in fp32."""
    return fp8.gemm_ref(fp8.quant_ref(x), *fp8.quantize_weight(w), out_dtype=x.dtype)


def modules(a: amod.Gemma4Assistant, kinds=amod.PROJECTION_KINDS) -> dict[str, list[nn.Module]]:
    out: dict[str, list[nn.Module]] = {}
    for kind, owner, attr in a.projections(kinds):
        out.setdefault(kind, []).append(getattr(owner, attr))
    return out


def build(pair, convert: bool):
    """(the target on the reference backends, its hidden states over SEQ, the assistant: converted with `convert`)."""
    target_dir, asst_dir = pair
    direct = Direct(target_dir)
    hidden, _ = direct.forward([SEQ])
    a = amod.build_assistant(asst_dir, direct.cfg, direct.dev, torch.float32)
    assert all(type(m) is nn.Linear for ms in modules(a).values() for m in ms)  # the build is the checkpoint's
    if convert:
        a.to_fp8()
    a.share(direct.model.layers, direct.cfg)
    return direct, hidden, a


def two_steps(direct: Direct, hidden: torch.Tensor, step, positions: list[int] = POSITIONS):
    """A draft step and a chained one at `positions` through `step(emb, hidden, ctx)`: (draft hidden, backbone) of
    each."""
    nxt = torch.as_tensor([SEQ[p + 1] for p in positions])
    ctx = Gemma4Context(drafter_meta(direct, positions), direct.sliding, direct.full, direct.rotary, direct.pools)
    with torch.no_grad():
        d1, b1 = step(direct.model.embed(nxt), hidden[positions], ctx)
        d2, b2 = step(direct.model.embed(torch.arange(len(positions)) + 7), b1, ctx)
    return d1, b1, d2, b2


def test_the_unconverted_assistant_is_the_stock_one_bit_for_bit(pair, tmp_path) -> None:
    """Without `to_fp8` every projection is the checkpoint's `nn.Linear` and a draft step and a chained one give the
    forward's bits from before `project` (draft hidden, backbone hidden), at 1, 2 and 6 rows. An assistant whose dims
    are not multiples of 128 (the default tiny one) converts nothing."""
    direct, hidden, a = build(pair, convert=False)
    for positions in ([15], [7, 23], POSITIONS):
        got = two_steps(direct, hidden, a, positions)
        want = two_steps(direct, hidden, lambda e, h, c: stock_forward(a, e, h, c), positions)
        assert all(torch.equal(g, w) for g, w in zip(got, want)), positions
    small = make_tiny_assistant(tmp_path / "small", pair[0], seed=4)
    s = amod.build_assistant(small, direct.cfg, direct.dev, torch.float32)
    before = {n: p.clone() for n, p in s.named_parameters()}
    assert s.to_fp8() == [] and not any(isinstance(m, Fp8Linear) for m in s.modules())
    assert all(torch.equal(p, before[n]) for n, p in s.named_parameters())


def test_to_fp8_runs_the_wide_kinds_on_the_block_fp8_definition(pair, monkeypatch) -> None:
    """`to_fp8`: q, gate_up and post are `Fp8Linear`s holding `quantize_weight` of the BF16 weights (the 9 paths
    returned); pre, o, down, the norms and the head are the checkpoint's. A draft step calls each converted projection
    once (quantizing its own input) and the others through the BF16 `linear`; its outputs are the stock forward's with
    the block-FP8 definition at the converted call sites, bit for bit, and not the BF16 ones."""
    direct, hidden, stock = build(pair, convert=False)
    _, _, a = build(pair, convert=True)
    names = [n for n, m in a.named_modules() if isinstance(m, Fp8Linear)]
    assert len(names) == 9
    ms, ss = modules(a), modules(stock)
    for kind in amod.PROJECTION_KINDS:
        for m, s in zip(ms[kind], ss[kind]):
            if kind in amod.FP8_KINDS:
                q, scale = fp8.quantize_weight(s.weight)
                assert type(m) is Fp8Linear and m.weight.dtype == fp8.FP8 and torch.equal(m.weight.float(), q.float())
                assert torch.equal(m.weight_scale, scale) and m.out_dtype == torch.float32
                assert (m.in_features, m.out_features) == (s.in_features, s.out_features)
            else:
                assert type(m) is nn.Linear and torch.equal(m.weight, s.weight)
    assert torch.equal(a.head_weight, stock.head_weight)
    ours, theirs = dict(a.named_parameters()), dict(stock.named_parameters())
    assert all(torch.equal(ours[n], p) for n, p in theirs.items() if n in ours and ours[n].dtype == p.dtype)
    assert len(ours) == len(theirs) + 9  # each converted projection: its weight and its scales
    fcalls: list[int] = []
    bcalls: list[int] = []
    forward, quant, lin = Fp8Linear.forward, ops.quant_fp8, gmodel.linear
    monkeypatch.setattr(Fp8Linear, "forward", lambda self, x: (fcalls.append(id(self)), forward(self, x))[1])
    quants: list[int] = []
    monkeypatch.setattr(ops, "quant_fp8", lambda x: (quants.append(x.shape[1]), quant(x))[1])
    monkeypatch.setattr(gmodel, "linear", lambda x, w: (bcalls.append(id(w)), lin(x, w))[1])
    got = two_steps(direct, hidden, a)
    monkeypatch.undo()
    fp8s = [id(m) for kind in amod.FP8_KINDS for m in ms[kind]]
    bf16s = [id(m.weight) for kind in NARROW for m in ms[kind]]
    assert sorted(fcalls) == sorted(fp8s * 2) and len(quants) == 2 * 9
    assert sorted(bcalls) == sorted(bf16s * 2)
    chosen = {id(m.weight) for kind in amod.FP8_KINDS for m in ss[kind]}
    want = two_steps(direct, hidden, lambda e, h, c: stock_forward(
        stock, e, h, c, lin=lambda x, w: fp8_ref(x, w) if id(w) in chosen else linear(x, w)))
    assert all(torch.equal(g, w) for g, w in zip(got, want))
    bf16 = two_steps(direct, hidden, stock)
    assert not any(torch.equal(g, b) for g, b in zip(got, bf16))  # (a random tiny model amplifies the rounding)


def test_the_bf16_activations_mode_runs_the_dequantized_weights(pair) -> None:
    """With every activation in BF16 (`kernels.fp8.bf16_activations`) a converted projection multiplies its input by
    its dequantized FP8 weight (`linear_bf16`), not the checkpoint's weight (the module docstring says so)."""
    direct, hidden, stock = build(pair, convert=False)
    _, _, a = build(pair, convert=True)
    deq = {id(s.weight): fp8.dequant_weight(*fp8.quantize_weight(s.weight))
           for kind in amod.FP8_KINDS for s in modules(stock)[kind]}
    with fp8.bf16_activations():
        got = two_steps(direct, hidden, a)
    want = two_steps(direct, hidden, lambda e, h, c: stock_forward(
        stock, e, h, c, lin=lambda x, w: (x.float() @ deq[id(w)].T).to(x.dtype) if id(w) in deq else linear(x, w)))
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def test_the_chunked_quantizer_is_the_whole_one() -> None:
    """`quantize_weight_rows` gives `quantize_weight`'s bytes and scales for chunks that divide N and one that does not,
    and refuses chunks or dims that are not whole blocks."""
    g = torch.Generator().manual_seed(1)
    w = torch.randn((640, 256), generator=g).to(torch.bfloat16) * 3
    q, scale = fp8.quantize_weight(w)
    for rows in (128, 256, 384, 640, 16384):
        q2, s2 = fp8.quantize_weight_rows(w, rows=rows)
        assert torch.equal(q2.view(torch.uint8), q.view(torch.uint8)) and torch.equal(s2, scale), rows
    for bad, rows in ((w, 100), (w[:, :200], 128), (w[:600], 128)):
        with pytest.raises(ValueError, match="multiples of 128"):
            fp8.quantize_weight_rows(bad, rows=rows)


def test_the_draft_heads_fp8_copy(pair) -> None:
    """`DraftHead(fp8_copy=True)`: the whole vocabulary's logits are the block-FP8 GEMM of the quantized draft hidden on
    `quantize_weight(head)`, bit for bit; the BF16 table stays the head's; its bytes count the copy and its description
    says so. With every activation in BF16 it scores on the BF16 table. A reduced head and a head whose width or
    vocabulary is not a multiple of 128 have no copy and score on the BF16 table."""
    direct, hidden, a = build(pair, convert=True)
    d1 = two_steps(direct, hidden, a)[0]
    head = a.head_weight
    dense, bf16 = DraftHead(head, fp8_copy=True), DraftHead(head)
    assert dense.q8 is not None and dense.full is head and bf16.q8 is None
    q, scale = fp8.quantize_weight(head)
    assert torch.equal(dense.q8[0].view(torch.uint8), q.view(torch.uint8)) and torch.equal(dense.q8[1], scale)
    lg = dense.logits(d1)
    assert lg.dtype == torch.float32 and lg.shape == (len(POSITIONS), head.shape[0])
    assert torch.equal(lg, fp8.gemm_ref(fp8.quant_ref(d1), q, scale, out_dtype=d1.dtype).float())
    ref = bf16.logits(d1)
    assert torch.equal(ref, F.linear(d1, head).float())
    assert not torch.equal(lg, ref) and float((lg - ref).norm() / ref.norm()) < 0.1
    assert dense.describe() == "the whole vocabulary, block FP8" and bf16.describe() == "the whole vocabulary, float32"
    assert dense.bytes == q.numel() + scale.numel() * 4 and bf16.bytes == 0
    with fp8.bf16_activations():
        assert torch.equal(dense.logits(d1), ref)
    reduced = DraftHead(head, size=256, fp8_copy=True)
    assert reduced.q8 is None and reduced.reduced and reduced.bytes == 256 * head.shape[1] * 4 + 256 * 4
    assert torch.equal(reduced.logits(d1), F.linear(d1, reduced.w).float())
    for odd in (torch.randn(512, 96), torch.randn(500, 128)):  # the width, the vocabulary
        narrow = DraftHead(odd, fp8_copy=True)
        assert narrow.q8 is None and narrow.bytes == 0 and narrow.describe().endswith("float32")


CPU = {"dev.runner.cuda.device": "cpu", "model.max_model_len": 1024, "scheduler.max_num_batched_tokens": 128,
       "scheduler.max_num_seqs": 4, "dev.runner.cuda.memory_gb": 0.05, "dev.runner.cuda.graphs": False}


def projection_bytes(a: amod.Gemma4Assistant, kinds) -> tuple[int, int]:
    """(the projections of `kinds` in the model's dtype, the same in block FP8 with their fp32 scales), in bytes."""
    lins = [getattr(o, n) for _, o, n in a.projections(kinds)]
    return (sum(m.weight.numel() * m.weight.element_size() for m in lins),
            sum(m.weight.numel() + m.weight.numel() // (128 * 128) * 4 for m in lins))


def test_the_engine_drafts_in_fp8_and_keeps_the_targets_states(tmp_path, monkeypatch) -> None:
    """Forced runs of a tiny block-FP8 Gemma 4 with a 128-dim assistant (CPU, eager): with the runner's switch on (the
    default) a draft step calls q 4, gate_up 4 and post once on the assistant's `Fp8Linear`s, pre once and o and down
    4 times each on the BF16 `linear`, and the head on its FP8 copy; off, the assistant and its head stay BF16. The
    stats give the bytes by arithmetic and the conversion's time; every request's target hidden states are the
    unconverted run's bit for bit. Beside a BF16 target the switch converts nothing."""
    target, _ = make_tiny_gemma_fp8(tmp_path / "target", seed=5)
    asst = make_tiny_assistant(tmp_path / "assistant", target, seed=6, hidden=128, intermediate=128)
    stock = amod.build_assistant(asst, amod.Gemma4Config.from_dir(target), torch.device("cpu"), torch.float32)
    kinds: dict[int, str] = {}  # the assistant modules or weights of the run being built: id -> kind
    calls: dict[str, int] = {}
    to_fp8, forward, logits, lin = amod.Gemma4Assistant.to_fp8, Fp8Linear.forward, DraftHead.logits, gmodel.linear

    def spy_to_fp8(self):
        out = to_fp8(self)
        kinds.update({id(getattr(o, n)): k for k, o, n in self.projections(amod.FP8_KINDS)})
        kinds.update({id(getattr(o, n).weight): k for k, o, n in self.projections(tuple(NARROW))})
        return out

    def count(key: str) -> None:
        calls[key] = calls.get(key, 0) + 1

    monkeypatch.setattr(amod.Gemma4Assistant, "to_fp8", spy_to_fp8)
    monkeypatch.setattr(Fp8Linear, "forward", lambda self, x: (count(kinds[id(self)]) if id(self) in kinds else None,
                                                                forward(self, x))[1])
    monkeypatch.setattr(gmodel, "linear", lambda x, w: (count(kinds[id(w)]) if id(w) in kinds else None, lin(x, w))[1])
    monkeypatch.setattr(DraftHead, "logits", lambda self, h: (count("head_fp8" if self.q8 is not None else "head_bf16"),
                                                             logits(self, h))[1])
    text = [[(i * 53 + 7 + s * 131) % 480 + 3 for i in range(n)] for s, n in ((0, 40), (1, 90), (2, 30))]
    reqs = [dict(rid=i, workload="tiny", index=i, parts=[t], grammar="", forced=0) for i, t in enumerate(text)]
    sets = {**CPU, "speculative.num_speculative_tokens": 3}
    refs = nfo.make_refs(target, reqs, assistant=asst, sets=sets, max_tokens=16)
    (tmp_path / "refs.json").write_text(json.dumps(refs, default=str))
    runs, ran = {}, {}
    for name, on in (("fp8", True), ("bf16", False)):
        monkeypatch.setattr(GemmaRunner, "draft_fp8", on)
        kinds.clear()
        calls.clear()
        runs[name] = nfo.run_arm(tmp_path / "refs.json", switch="on", sets=sets, out=tmp_path / name)
        ran[name] = dict(calls)
        assert not runs[name]["wrong"] and runs[name]["arm"] == "on-eager"
    d = ran["fp8"]["pre"]  # draft steps: one pre_projection each
    assert d > 0 and ran["fp8"] == {**{k: n * d for k, n in {**WIDE, **NARROW}.items()}, "head_fp8": d}, ran["fp8"]
    assert ran["bf16"] == {"head_bf16": ran["bf16"]["head_bf16"]} and ran["bf16"]["head_bf16"] > 0, ran["bf16"]
    st = {name: r["settings"]["runner"] for name, r in runs.items()}
    total = sum(p.numel() * p.element_size() for p in stock.parameters())
    wide, wide8 = projection_bytes(stock, amod.FP8_KINDS)
    v, h = stock.head_weight.shape
    assert st["bf16"]["assistant_weight_bytes"] == total and st["bf16"]["draft_head_bytes"] == 0
    assert st["fp8"]["assistant_weight_bytes"] == total - wide + wide8
    assert st["fp8"]["draft_head_bytes"] == v * h + (v // 128) * (h // 128) * 4
    assert st["fp8"]["assistant_fp8_projections"] == 9 and st["bf16"]["assistant_fp8_projections"] == 0
    assert st["fp8"]["draft_fp8_s"] >= 0 and "draft_fp8_s" not in st["bf16"]
    assert st["fp8"]["draft_head"] == "the whole vocabulary, block FP8"
    res = nfo.same(tmp_path / "fp8" / "on-eager", tmp_path / "bf16" / "on-eager", accept=False)
    assert len(res) == len(reqs) and all(r["ok"] for r in res), res
    # Beside a BF16 target: nothing converts, whatever the switch
    monkeypatch.setattr(GemmaRunner, "draft_fp8", True)
    bt = make_tiny_gemma(tmp_path / "bf16-target", window=W, seed=5, dims=FP8_CPU_DIMS)
    ba = make_tiny_assistant(tmp_path / "bf16-assistant", bt, seed=6, hidden=128, intermediate=128)
    from ..support.tiny_gemma import gemma_cpu_runner, gemma_pools

    r = gemma_cpu_runner(bt, gemma_pools(mtp_k=3), mtp_k=3, assistant=ba)
    assert not any(isinstance(m, Fp8Linear) for m in r.assistant.modules()) and r.draft_head.q8 is None
    assert r.stats["assistant_fp8_projections"] == 0 and "draft_fp8_s" not in r.stats


def test_universe_steps_score_on_the_bf16_table(tmp_path, monkeypatch) -> None:
    """The grammar-aware heads beside a block-FP8 target with an assistant that converts: draft steps over the
    grammar's universe score on `SubsetHead`, gathered from the assistant's BF16 table; the dense draft steps (an
    unconstrained request's) on the FP8 copy; the outputs are those with the switch off."""
    from llm_mini_infer.grammar.engine import Grammars

    from ..support.fake_grammar import FakeGrammar, spec
    from ..support.gemma_mtp import Run
    from ..support.mtp_common import EOS, seq

    target, _ = make_tiny_gemma_fp8(tmp_path / "target", seed=5)
    pair = (target, make_tiny_assistant(tmp_path / "assistant", target, seed=6, hidden=128, intermediate=128))
    calls: dict[str, int] = {}
    dlogits, slogits = DraftHead.logits, SubsetHead.logits

    def count(key: str) -> None:
        calls[key] = calls.get(key, 0) + 1

    monkeypatch.setattr(DraftHead, "logits", lambda self, h: (count("fp8" if self.q8 is not None else "bf16"),
                                                             dlogits(self, h))[1])
    monkeypatch.setattr(SubsetHead, "logits", lambda self, h: (count("universe"), slogits(self, h))[1])

    def go(on: bool) -> Run:
        monkeypatch.setattr(GemmaRunner, "draft_fp8", on)
        grammar = FakeGrammar(512, (EOS,))
        r = Run(pair, 3, grammars=Grammars(grammar), caching=False, sparse_head=True, draft_universe=True)
        tight = [spec(30 + i, 20, 24, one_in=1, universe=6) for i in range(6)]  # tokens 0-5, the EOS from 20 on
        for batch in ([(100 + i, seq(6 + i, 50 + i), tight[i]) for i in range(3)],  # the universe grows
                      [(i, seq(8 + 3 * i, 70 + i), tight[3 + i]) for i in range(3)],  # steps over the universe
                      [(9, seq(20, 9), "")]):  # unconstrained: the whole head
            for rid, prompt, g in batch:
                r.add(rid, prompt, max_tokens=24, grammar=g, ignore_eos=False)
            r.run()
        return r

    calls.clear()
    on = go(True)
    seen = dict(calls)
    calls.clear()
    off = go(False)
    assert (on.out, on.finish) == (off.out, off.finish)
    c = on.r.head_counters()
    assert c.universe_steps > 0 and seen.get("universe", 0) > 0 and seen.get("fp8", 0) > 0, (c, seen)
    assert "bf16" not in seen and "fp8" not in calls, (seen, calls)
    uni = on.r.gs.uni_head
    assert uni.full is on.r.assistant.head_weight and uni.w.dtype == torch.float32 and on.r.draft_head.q8 is not None


def test_the_load_line_says_what_converted(tmp_path, caplog) -> None:
    """The runner's load line keeps the prefix the host check reads (`MTP k = N with the assistant`) and then says
    what it converted: with the whole head, the 9 projections and the head's copy; with a reduced head
    (`draft_vocab`), the 9 projections and no copy (the head scores its BF16 rows)."""
    import logging
    import re

    from ..support.tiny_gemma import gemma_cpu_runner, gemma_pools

    target, _ = make_tiny_gemma_fp8(tmp_path / "target", seed=5)
    asst = make_tiny_assistant(tmp_path / "assistant", target, seed=6, hidden=128, intermediate=128)
    lines = {}
    for vocab in (0, 256):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="llm_mini_infer.runner.cuda.gemma"):
            r = gemma_cpu_runner(target, gemma_pools(mtp_k=3), mtp_k=3, assistant=asst, draft_vocab=vocab)
        lines[vocab] = next(m for m in caplog.messages if "MTP k = " in m)
        assert re.search(r"MTP k = (\d+) with the assistant", lines[vocab])  # `hostcheck.drafter_status`
        assert r.stats["assistant_fp8_projections"] == 9 and (r.draft_head.q8 is not None) == (vocab == 0)
    assert "; 9 of its projections in block FP8 (q_proj, gate_up_proj, post_projection), quantized with its head's " \
           "copy in " in lines[0] and "draft head: the whole vocabulary, block FP8" in lines[0]
    assert "; 9 of its projections in block FP8 (q_proj, gate_up_proj, post_projection), quantized in " in lines[256]
    assert "draft head: 256 of 512 tokens, float32" in lines[256]
