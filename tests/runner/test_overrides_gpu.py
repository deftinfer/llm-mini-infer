"""Draft overrides at the grammar's forced positions on CUDA (`runner.cuda.overrides`): the kernel
(`csrc/overrides.cu`) against the torch form, which defines it, on random tables and steps; and the tiny Gemma pair's
runner on CUDA graphs and eagerly, each form, under the suite's sync check at error (a runner without
`dev.runner.cuda.check`, which would disarm it), its table taught by a first pass of a forced grammar: its second pass
drafts the reference's tokens at every position, the chain's last included, as on the CPU
(tests/models/test_gemma4_overrides.py), with the same outputs. (The target's bits with the setting on:
tests/runner/test_batch_invariance_gpu.py.)"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from llm_mini_infer.sched import forced_table as ft

from ..support.forced import Forced
from ..support.gemma_gpu import W
from ..support.gemma_gpu import pair as pair  # the fixture: the tiny Gemma pair in BF16
from ..support.gemma_mtp import Run
from ..support.mtp_common import EOS, seq

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")


def step_case(rng: np.random.Generator, k: int, cr: int, slots: int, vocab: int = 262144) -> dict:
    """A random step: `cr` sample rows (the last two padding: slot 0, row 0), their staged contexts and grammar ids
    (some 0), masks (some rows unmasked), accepted counts, the target's samples and a table that holds the keys of
    about half the rows' drafts (a few with other grammars' ids, so they miss)."""
    st = cr * (1 + k)
    r_s0 = np.arange(cr, dtype=np.int64) * (1 + k)
    c_slot = rng.permutation(np.arange(1, slots))[:cr].astype(np.int64)
    c_slot[-2:] = 0
    c_row = np.arange(cr, dtype=np.int64)
    c_row[-2:] = 0
    ctx = np.zeros((slots, ft.CONTEXT + 1), np.int64)
    ctx[:, :ft.CONTEXT] = rng.integers(-1, vocab, (slots, ft.CONTEXT))
    gids = np.array([ft.grammar_id(f"g{i}") for i in range(3)], np.int64)
    ctx[1:, ft.CONTEXT] = rng.choice(np.concatenate([gids, [0]]), slots - 1)
    s_mask = np.repeat(np.where(rng.random(cr) < 0.85, np.arange(cr), -1), 1 + k).astype(np.int64)
    a = rng.integers(0, k + 1, cr).astype(np.int64)
    y = rng.integers(0, vocab, st).astype(np.int64)
    drafts = rng.integers(0, vocab, (k, slots)).astype(np.int64)
    host = ft.ForcedTable()
    for c in range(cr):  # a key for each of the row's drafts, as the device will see them if each is overridden
        slot, g = int(c_slot[c]), int(ctx[c_slot[c], ft.CONTEXT])
        seqv = list(ctx[slot, :ft.CONTEXT]) + list(y[r_s0[c_row[c]]:r_s0[c_row[c]] + a[c_row[c]] + 1])
        nxt = rng.integers(0, vocab, k).tolist()
        for j in range(k):
            win = (seqv + nxt[:j])[-ft.CONTEXT:]
            if rng.random() < 0.6:  # taught, now and then under another grammar's id (a miss)
                gg = g if not g or rng.random() < 0.85 else int(gids[(gids.tolist().index(g) + 1) % 3])
                host.observe(ft.hashes(np.array([win], np.int64), gg), np.array([nxt[j]]), np.array([True]), 1)
    return dict(st=st, r_s0=r_s0, c_slot=c_slot, c_row=c_row, ctx=ctx, s_mask=s_mask, a=a, y=y, drafts=drafts,
                deltas=host.deltas(1 << 20))


def apply_case(case: dict, kernel: bool, k: int, d: int, slots: int) -> tuple[np.ndarray, list[int]]:
    from llm_mini_infer.runner.cuda.overrides import DraftOverrides

    dev = torch.device("cuda")
    ov = DraftOverrides(dev, k)
    ov.kernel = kernel
    ov.allocate(slots)
    dl = torch.as_tensor(case["deltas"], device=dev)
    ov.table.index_copy_(0, dl[:, 0], dl[:, 1:])
    ov.ctx.copy_(torch.as_tensor(case["ctx"]))
    t = {n: torch.as_tensor(case[n], device=dev) for n in ("r_s0", "c_slot", "c_row", "s_mask", "y")}
    s = SimpleNamespace(**t, arange64=torch.arange(64, device=dev),
                        drafts=torch.as_tensor(case["drafts"], device=dev).clone())
    a = torch.as_tensor(case["a"], device=dev)
    cr = len(case["c_row"])
    for j in range(d):
        ov.apply(s, a, case["st"], cr, j, d)
    torch.cuda.synchronize()
    return s.drafts.cpu().numpy(), ov.count.tolist()


@pytest.mark.parametrize("k, d", [(3, 3), (7, 7), (7, 5), (5, 1)])
def test_the_kernel_is_the_torch_form(k, d) -> None:
    """Bit for bit: every draft each form writes (the drafts past `d`, and the columns past the rows, untouched) and
    the counters, over random steps with gated, padding and missing rows."""
    rng = np.random.default_rng(k * 10 + d)
    slots = 70
    hits = 0
    for _ in range(20):
        case = step_case(rng, k, 64, slots)
        got, cg = apply_case(case, True, k, d, slots)
        want, cw = apply_case(case, False, k, d, slots)
        assert np.array_equal(got, want) and cg == cw, (cg, cw)
        assert np.array_equal(got[d:], case["drafts"][d:]) and np.array_equal(got[:, 64:], case["drafts"][:, 64:])
        hits += cw[0]
    assert hits > 100  # the cases reach the table


def gpu_override_run(pair, graphs: bool, refs: dict[int, list[int]], k: int = 3) -> Run:
    from llm_mini_infer.runner.cuda.gemma import GemmaRunner

    def make(t, pc, **kw):
        r = GemmaRunner(t, device="cuda", max_num_seqs=pc.max_num_seqs,
                        max_num_batched_tokens=pc.max_num_batched_tokens, max_model_len=pc.max_model_len,
                        memory_gb=2.0, check=False, graphs=graphs, sync_check="error", **kw)
        r.configure(pc)
        return r

    from llm_mini_infer.grammar.engine import Grammars

    r = Run(pair, k, make=make, window=W, wps=16, grammars=Grammars(Forced(512, EOS, refs, forced=2)),
            sparse_head=True, draft_universe=True, draft_overrides=True, forced_prefix=True)
    r.drafted = []
    process = r.sched.process

    def spy(inf, tokens, n_out, gpu_busy_ns, status=None, drafts=None, *a, **kw):
        if drafts is not None:
            for i in np.flatnonzero(inf.sample & (r.sched.aid[inf.slots] == inf.aids)).tolist():
                r.drafted.append((r.sched.slot_req[int(inf.slots[i])].rid, np.asarray(drafts[i]).tolist()))
        return process(inf, tokens, n_out, gpu_busy_ns, status, drafts, *a, **kw)

    r.sched.process = spy
    return r


@pytest.mark.parametrize("k", [3, 7])
@pytest.mark.parametrize("form", ["kernel", "torch"])
@pytest.mark.parametrize("graphs", [True, False])
def test_overrides_on_cuda_graphs_and_eagerly(pair, monkeypatch, form, graphs, k) -> None:
    """Each form, on graphs and eagerly, under the sync check at error, at k = 3 and 7 (the torch form keeps what one
    draft leaves the next in fixed buffers: a breakable graph's drafter attention runs eagerly between the drafts): a
    first pass teaches (the table's changes installed step by step), a second pass of the same requests, two at once,
    drafts their references' tokens at every position (every draft of a row taught by the first pass, the last of the
    chain included) and accepts them; the outputs are the references; the overrides counted."""
    from llm_mini_infer.runner.cuda import overrides

    monkeypatch.setattr(overrides, "FORM", form)
    refs = {i: [int(x) for x in np.random.default_rng(50 + i).permutation(np.arange(3, 500))[:36]] for i in range(2)}
    r = gpu_override_run(pair, graphs, refs, k)
    assert r.r.ov.kernel == (form == "kernel")
    for p in range(2):
        for i in range(2):
            r.add(10 * p + i, seq(9 + i, i), max_tokens=60, grammar=f"forced:{i}", ignore_eos=False)
        r.run()
    for p in range(2):
        for i in range(2):
            assert r.out[10 * p + i] == refs[i] + [EOS]
    checked = 0
    for i in range(2):
        full, at = refs[i] + [EOS], 3
        for d in (d for rid, d in r.drafted if rid == 10 + i):
            want = full[at:at + k]
            if len(want) == k and EOS not in want:
                assert d == want, (i, at, d, want)
                checked += 1
            at += k + 1
    assert checked >= 24 // k
    c = r.r.head_counters()
    assert c.overrides >= k * checked and c.sparse > 0, c
