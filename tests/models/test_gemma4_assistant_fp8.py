"""Gemma 4's draft head on a block-FP8 copy beside a block-FP8 target (`runner.cuda.draft_head.DraftHead`'s `fp8_copy`,
`GemmaRunner.draft_fp8`) on tiny random models (CPU, fp32, the reference ops): the whole-vocabulary logits are the
block-FP8 definition, a reduced head and the universe head score on the BF16 table, the assistant's projections stay
the checkpoint's; in the engine the drafter scores on the copy and the target's states do not change."""

from __future__ import annotations

import json
import logging
import re

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_mini_infer.kernels import fp8
from llm_mini_infer.models.fp8 import Fp8Linear
from llm_mini_infer.models.gemma4 import assistant as amod
from llm_mini_infer.runner.cuda.draft_head import DraftHead, SubsetHead
from llm_mini_infer.runner.cuda.gemma import GemmaRunner

from ..scripts import numerics_forced as nfo
from ..support.tiny_gemma import (
    FP8_CPU_DIMS,
    gemma_cpu_runner,
    gemma_pools,
    make_tiny_assistant,
    make_tiny_gemma,
    make_tiny_gemma_fp8,
)

W = 8
CPU = {"dev.runner.cuda.device": "cpu", "model.max_model_len": 1024, "scheduler.max_num_batched_tokens": 128,
       "scheduler.max_num_seqs": 4, "dev.runner.cuda.memory_gb": 0.05, "dev.runner.cuda.graphs": False}


@pytest.fixture(scope="module")
def fp8_pair(tmp_path_factory):
    """A tiny block-FP8 target and an assistant whose head (512 x 128) is 128-aligned."""
    d = tmp_path_factory.mktemp("d8")
    target, _ = make_tiny_gemma_fp8(d / "target", seed=5)
    return target, make_tiny_assistant(d / "assistant", target, seed=6, hidden=128, intermediate=128)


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


def test_the_draft_heads_fp8_copy() -> None:
    """`DraftHead(fp8_copy=True)`: the whole vocabulary's logits are the block-FP8 GEMM of the quantized draft hidden on
    `quantize_weight(head)`, bit for bit; the BF16 table stays the head's; its bytes count the copy and its description
    says so. With every activation in BF16 it scores on the BF16 table. A reduced head and a head whose width or
    vocabulary is not a multiple of 128 have no copy and score on the BF16 table."""
    g = torch.Generator().manual_seed(2)
    head = torch.randn((512, 128), generator=g) * 0.05
    hidden = torch.randn((6, 128), generator=g) * 2
    dense, bf16 = DraftHead(head, fp8_copy=True), DraftHead(head)
    assert dense.q8 is not None and dense.full is head and bf16.q8 is None
    q, scale = fp8.quantize_weight(head)
    assert torch.equal(dense.q8[0].view(torch.uint8), q.view(torch.uint8)) and torch.equal(dense.q8[1], scale)
    lg = dense.logits(hidden)
    assert lg.dtype == torch.float32 and lg.shape == (6, 512)
    assert torch.equal(lg, fp8.gemm_ref(fp8.quant_ref(hidden), q, scale, out_dtype=hidden.dtype).float())
    ref = bf16.logits(hidden)
    assert torch.equal(ref, F.linear(hidden, head).float())
    assert not torch.equal(lg, ref) and float((lg - ref).norm() / ref.norm()) < 0.1
    assert dense.describe() == "the whole vocabulary, block FP8" and bf16.describe() == "the whole vocabulary, float32"
    assert dense.bytes == q.numel() + scale.numel() * 4 and bf16.bytes == 0
    with fp8.bf16_activations():
        assert torch.equal(dense.logits(hidden), ref)
    reduced = DraftHead(head, size=256, fp8_copy=True)
    assert reduced.q8 is None and reduced.reduced and reduced.bytes == 256 * head.shape[1] * 4 + 256 * 4
    assert torch.equal(reduced.logits(hidden), F.linear(hidden, reduced.w).float())
    for odd in (torch.randn(512, 96), torch.randn(500, 128)):  # the width, the vocabulary
        narrow = DraftHead(odd, fp8_copy=True)
        assert narrow.q8 is None and narrow.bytes == 0 and narrow.describe().endswith("float32")


def test_the_engine_drafts_on_the_copy_and_keeps_the_targets_states(fp8_pair, tmp_path, monkeypatch) -> None:
    """Forced runs of a tiny block-FP8 Gemma 4 with a 128-dim assistant (CPU, eager): with the runner's switch on (the
    default) every draft step scores on the head's FP8 copy, off on the BF16 head. The stats give the copy's bytes by
    arithmetic and its time, and the assistant's weights unchanged; every request's target hidden states are the BF16
    head's run's bit for bit. Beside a BF16 target the switch makes no copy."""
    target, asst = fp8_pair
    calls: dict[str, int] = {}
    seen: list[bool] = []
    logits, build = DraftHead.logits, nfo.Engine._build

    def spy(self, h):
        key = "fp8" if self.q8 is not None else "bf16"
        calls[key] = calls.get(key, 0) + 1
        return logits(self, h)

    monkeypatch.setattr(DraftHead, "logits", spy)
    monkeypatch.setattr(nfo.Engine, "_build", lambda self, *a: (seen.append(GemmaRunner.draft_fp8), build(self, *a))[1])
    text = [[(i * 53 + 7 + s * 131) % 480 + 3 for i in range(n)] for s, n in ((0, 40), (1, 90), (2, 30))]
    reqs = [dict(rid=i, workload="tiny", index=i, parts=[t], grammar="", forced=0) for i, t in enumerate(text)]
    sets = {**CPU, "speculative.num_speculative_tokens": 3}
    refs = nfo.make_refs(target, reqs, assistant=asst, sets=sets, max_tokens=16)
    (tmp_path / "refs.json").write_text(json.dumps(refs, default=str))
    runs, ran = {}, {}
    for name, on in (("fp8", True), ("bf16", False)):
        monkeypatch.setattr(GemmaRunner, "draft_fp8", on)
        calls.clear()
        runs[name] = nfo.run_arm(tmp_path / "refs.json", switch="on", sets=sets, out=tmp_path / name)
        ran[name] = dict(calls)
        assert not runs[name]["wrong"] and runs[name]["arm"] == "on-eager"
    assert seen[-2:] == [True, False]
    assert set(ran["fp8"]) == {"fp8"} and ran["fp8"]["fp8"] > 0, ran["fp8"]
    assert set(ran["bf16"]) == {"bf16"} and ran["bf16"]["bf16"] > 0, ran["bf16"]
    st = {name: r["settings"]["runner"] for name, r in runs.items()}
    stock = amod.build_assistant(asst, amod.Gemma4Config.from_dir(target), torch.device("cpu"), torch.float32)
    total = sum(p.numel() * p.element_size() for p in stock.parameters())
    v, h = stock.head_weight.shape
    assert st["fp8"]["assistant_weight_bytes"] == st["bf16"]["assistant_weight_bytes"] == total
    assert st["fp8"]["draft_head_bytes"] == v * h + (v // 128) * (h // 128) * 4 and st["bf16"]["draft_head_bytes"] == 0
    assert st["fp8"]["draft_fp8_s"] >= 0 and "draft_fp8_s" not in st["bf16"]
    assert st["fp8"]["draft_head"] == "the whole vocabulary, block FP8"
    res = nfo.same(tmp_path / "fp8" / "on-eager", tmp_path / "bf16" / "on-eager", accept=False)
    assert len(res) == len(reqs) and all(r["ok"] for r in res), res
    # Beside a BF16 target: no copy, whatever the switch
    monkeypatch.setattr(GemmaRunner, "draft_fp8", True)
    bt = make_tiny_gemma(tmp_path / "bf16-target", window=W, seed=5, dims=FP8_CPU_DIMS)
    ba = make_tiny_assistant(tmp_path / "bf16-assistant", bt, seed=6, hidden=128, intermediate=128)
    r = gemma_cpu_runner(bt, gemma_pools(mtp_k=3), mtp_k=3, assistant=ba)
    assert r.draft_head.q8 is None and "draft_fp8_s" not in r.stats


def test_universe_steps_score_on_the_bf16_table(fp8_pair, monkeypatch) -> None:
    """The grammar-aware heads beside a block-FP8 target: draft steps over the grammar's universe score on
    `SubsetHead`, gathered from the assistant's BF16 table; the dense draft steps (an unconstrained request's) on the
    FP8 copy; the outputs are those with the switch off."""
    from llm_mini_infer.grammar.engine import Grammars

    from ..support.fake_grammar import FakeGrammar, spec
    from ..support.gemma_mtp import Run
    from ..support.mtp_common import EOS, seq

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
        r = Run(fp8_pair, 3, grammars=Grammars(grammar), caching=False, sparse_head=True, draft_universe=True)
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


def test_the_load_line_names_the_copy(fp8_pair, caplog) -> None:
    """With the switch at its default: the runner's load line keeps the prefix the host check reads (`MTP k = N with
    the assistant`) and says the head's copy and its time after the head's description; a reduced head
    (`draft_vocab`) has no copy and no note; the assistant's projections are the checkpoint's `nn.Linear`s."""
    target, asst = fp8_pair
    lines, runners = {}, {}
    for vocab in (0, 256):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="llm_mini_infer.runner.cuda.gemma"):
            runners[vocab] = gemma_cpu_runner(target, gemma_pools(mtp_k=3), mtp_k=3, assistant=asst, draft_vocab=vocab)
        lines[vocab] = next(m for m in caplog.messages if "MTP k = " in m)
        assert re.search(r"MTP k = (\d+) with the assistant", lines[vocab])  # `hostcheck.drafter_status`
    assert runners[0].draft_head.q8 is not None and runners[256].draft_head.q8 is None
    assert not any(isinstance(m, Fp8Linear) for r in runners.values() for m in r.assistant.modules())
    assert all(type(r.assistant.layers[0].mlp.gate_up_proj) is nn.Linear for r in runners.values())
    assert re.search(r"draft head: the whole vocabulary, block FP8, quantized at load in [\d.]+ s", lines[0])
    assert "draft head: 256 of 512 tokens, float32" in lines[256] and "quantized" not in lines[256]
    assert "draft_fp8_s" in runners[0].stats and "draft_fp8_s" not in runners[256].stats
