"""The grammar-aware heads on CUDA (`runner.cuda.heads`): GemmaRunner in BF16 with our kernels and CUDA graphs,
each split step's sampling graph in the variant its heads name (dense and whole `_s`, sparse and whole `_q`,
sparse and universe `_p`), through the scheduler in window mode on `gemma_gpu`'s tiny pair (the real head
dims). Under batch invariance, on the FP8 pair, the sparse head changes no token. Plus the numerics the sparse head
rests on, at Gemma 4 31B's head width: under batch invariance (`ops.invariant_gemm`) the gathered head's logits are the
dense head's columns bit for bit at every row count.

Two BF16 runs agree token for token up to a near tie of transformers' fp32 logits (`gemma_gpu.agree`).
CUDA only."""

from __future__ import annotations

import pytest
import torch

from llm_mini_infer.grammar.engine import Grammars

from ..support.fake_grammar import FakeGrammar
from ..support.gemma_gpu import NEAR, gpu_run, reference
from ..support.gemma_gpu import fp8_pair as fp8_pair  # the fixture: an FP8 target and its assistant
from ..support.gemma_gpu import pair as pair  # the fixture: test_gemma4_mtp_gpu's tiny pair in BF16
from ..support.gemma_heads_gpu import MANY, VOCAB, json_like
from ..support.mtp_common import EOS

pytestmark = pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")


def agree(got: dict[int, list[int]], want: dict[int, list[int]], ref: dict[int, torch.Tensor],
          prompts: list[list[int]]) -> int:
    """`gemma_gpu.agree` under the grammars: where `got` parts from `want`, the reference's two best tokens
    among those the request's grammar allowed there are a near tie; how many tokens agree before the partings."""
    fake = FakeGrammar(VOCAB, (EOS,))
    same = 0
    for rid, w in want.items():
        g, start = got[rid], len(prompts[rid])
        i = next((j for j, (x, y) in enumerate(zip(g, w)) if x != y), None)
        if i is None:
            assert len(g) == len(w), rid
            same += len(w)
            continue
        m = fake.instance(fake.compile(json_like(rid)))
        assert m.consume_tokens(w[:i]), rid
        logits = ref[rid][start + i - 1].clone()
        logits[~torch.as_tensor(m.allowed())] = float("-inf")
        top = logits.topk(2).values
        assert (top[0] - top[1]).item() < NEAR, (rid, i, g[i], w[i], (top[0] - top[1]).item())
        same += i
    return same


def run_many(pair, k: int, graphs: bool, *, sparse: bool, universe: bool, n: int = 24, **runner_kw):
    r = gpu_run(pair, k, graphs=graphs, max_num_seqs=32, budget=256, num_pages=2048,
                grammars=Grammars(FakeGrammar(VOCAB, (EOS,))), sparse_head=sparse, draft_universe=universe, **runner_kw)
    r.add(0, MANY[0], max_tokens=40, grammar=json_like(0), ignore_eos=False)  # the first computes the prefix
    r.run()
    for i, p in enumerate(MANY[1:n], 1):
        r.add(i, p, max_tokens=40, grammar=json_like(i), ignore_eos=False)
    r.run()
    assert r.sched.grammars.errors == 0
    r.graph_keys = set(r.r._graphs)  # `shutdown` releases the graphs
    r.r.shutdown()
    return r


@pytest.mark.parametrize("k", [3, 5])
def test_the_heads_in_graphs_give_the_dense_heads_tokens(pair, k) -> None:
    """24 constrained requests on one cached prefix: decode steps of 24 rows down to one and mixed steps, in graphs.
    The heads' graphs (`decode_p`, `break_p`) carry the split steps, and give the dense run's tokens up to a near tie;
    the variants exist for every bucket that has a split pair."""
    dense = run_many(pair, k, True, sparse=False, universe=False)
    heads = run_many(pair, k, True, sparse=True, universe=True)
    g = heads.r.stats["graphs"]
    assert g["sampling_variants"] == ["s", "q", "p"]
    split = [(kind, b) for kind in ("decode", "break") for b in g[kind] if (f"{kind}_f", b, k, k) in heads.graph_keys]
    assert split  # a graph's key: (name, bucket, v, d), the summary's at v = d = k (`GemmaRunner._key`)
    for kind, b in split:
        assert all((f"{kind}_{v}", b, k, k) in heads.graph_keys for v in "sqp"), (kind, b)
    c = heads.r.head_counters()
    assert c.sparse > 0 and c.dense_unconstrained == 0 and c.dense_over_cap == 0 and c.universe_steps > 0, c
    assert "decode" in heads.modes and "break" in heads.modes
    prompts = MANY[:24]
    ref = reference(pair[0], dense.out, prompts)
    n = sum(len(o) for o in dense.out.values())
    assert agree(heads.out, dense.out, ref, prompts) > 0.8 * n


# Batch invariance's runner switches (test_logprobs_gpu's for Gemma 4, without images)
INVARIANT = dict(batch_invariant=True, invariant_head=True, window_split_keys=16, attn512_split_keys=0)


def test_the_heads_graphs_give_their_eager_tokens(pair) -> None:
    """With the heads on, the graphs give the eager run's tokens (the same heads, both ways) up to a near tie. With
    batch invariance: the target's sliding layers then run our window kernel both ways, so where the runs part does not
    hang on the last bits of FlashInfer's attention, whose eager plans and graph plans split the keys otherwise."""
    eager = run_many(pair, 3, False, sparse=True, universe=True, n=12, **INVARIANT)
    graphs = run_many(pair, 3, True, sparse=True, universe=True, n=12, **INVARIANT)
    assert "decode" not in eager.modes and graphs.modes.count("decode") > 5
    assert eager.r.head_counters().sparse > 0 and graphs.r.head_counters().sparse > 0
    prompts = MANY[:12]
    ref = reference(pair[0], eager.out, prompts)
    n = sum(len(o) for o in eager.out.values())
    assert agree(graphs.out, eager.out, ref, prompts) > 0.8 * n


# Batch invariance's switches as tests/runner/test_batch_invariance_gpu.py sets them, over an FP8 target (its
# projections on CUTLASS at every M), so that a request's states depend neither on the batch nor on the drafts
FULL_INVARIANCE = dict(batch_invariant=True, invariant_head=True, pdl=True, attn512_split_keys=32, window_split_keys=16)


def test_the_sparse_head_changes_no_token(fp8_pair) -> None:
    """Through the engine under batch invariance: 24 constrained requests on the sparse head and the draft universe
    give the dense run's tokens, every one, not up to a near tie: each column has the dense head's bits
    (`ops.invariant_gemm`), and the sampler draws the same token from the same logits."""
    dense = run_many(fp8_pair, 3, True, sparse=False, universe=False, **FULL_INVARIANCE)
    heads = run_many(fp8_pair, 3, True, sparse=True, universe=True, **FULL_INVARIANCE)
    c = heads.r.head_counters()
    assert c.sparse > 0 and c.universe_steps > 0 and dense.r.head_counters().sparse == 0, c
    assert heads.out == dense.out


def _key(x: torch.Tensor) -> torch.Tensor:
    """A monotone integer key of BF16 values: neighbours differ by one (an ulp), across zero too."""
    b = x.contiguous().view(torch.int16).int()
    return torch.where(b < 0, -32768 - b, b)


@pytest.mark.parametrize("m", [1, 2, 6, 24, 48, 96, 384])
def test_the_gathered_head_has_the_dense_heads_bits(m) -> None:
    """At Gemma 4 31B's head width (5,376; 65,536 rows here, 300 of them a union padded to 1,024), the heads under
    batch invariance (`ops.invariant_gemm`, as the runner binds it with `invariant_head`): the sparse head's logits
    (`GrammarSampling.sparse_logits`: the rows gathered, the GEMM at the step's m rows, the BF16 softcap of 30) are the
    dense head's columns bit for bit at every m, and at least as close to the fp32-accumulated result as today's head
    (`linear`: our small-M kernel up to SMALL_M rows, cuBLAS above): 99.9% or more exact."""
    from llm_mini_infer.kernels import ops
    from llm_mini_infer.models.gemma4.model import linear, softcap
    from llm_mini_infer.runner.cuda.heads import GrammarSampling

    g = torch.Generator(device="cuda").manual_seed(m)
    w = (torch.randn((65_536, 5_376), generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    h = torch.randn((m, 5_376), generator=g, device="cuda").to(torch.bfloat16)
    ids = torch.randperm(65_536, generator=g, device="cuda")[:300].sort().values
    gs = GrammarSampling(grammar=True, sparse=True, universe=False, rows=1_024, vocab=65_536, head=w,
                         gemm=ops.invariant_gemm, finish=lambda y: softcap(y, 30.0))
    gs.allocate(m)
    gs.sp_src.fill_(-1)
    gs.sp_src[:300] = ids.to(torch.int32)  # padding gathers row 0
    sub = gs.sparse_logits(h)[:, :300]
    full = softcap(ops.invariant_gemm(h, w), 30.0).float()[:, ids]
    assert torch.equal(sub, full)
    today = softcap(linear(h, w), 30.0)[:, ids]
    exact = softcap((h.float() @ w.index_select(0, ids).float().t()).to(torch.bfloat16), 30.0)
    dn, dt = (_key(full.to(torch.bfloat16)) - _key(exact)).abs(), (_key(today) - _key(exact)).abs()
    n_same, t_same = float((dn == 0).float().mean()), float((dt == 0).float().mean())
    assert n_same >= max(0.999, t_same - 1e-4) and int(dn.max()) <= max(16, int(dt.max())), (n_same, t_same)
