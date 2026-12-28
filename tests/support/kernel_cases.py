"""The kernels' tests' references, guarded pools and cases (tests/kernels/test_kernels.py,
tests/kernels/test_gemma_kernels.py, tests/kernels/test_qwen_kernels_gpu.py, tests/kernels/test_invariant_gemm_gpu.py,
the heads' GPU tests, tests/scripts/numerics_kernels.py)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from llm_mini_infer.kernels import ops

DEV = "cuda"
BF = torch.bfloat16


def ref(fn, *args, **kw):
    """Run an op with the torch reference."""
    ops.enabled(False)
    try:
        return fn(*args, **kw)
    finally:
        ops.enabled(True)


def ulp_close(a: torch.Tensor, b: torch.Tensor, max_ulps: int = 1, min_equal: float = 0.99) -> None:
    """BF16 tensors equal up to `max_ulps` units in the last place, and mostly identical."""
    ia = a.contiguous().view(torch.int16).to(torch.int32)
    ib = b.contiguous().view(torch.int16).to(torch.int32)
    d = (ia - ib).abs()
    assert int(d.max()) <= max_ulps, f"max {int(d.max())} ulps"
    assert float((d == 0).float().mean()) >= min_equal, float((d == 0).float().mean())


def bf16_key(x: torch.Tensor) -> torch.Tensor:
    """A monotone integer key of BF16 values: neighbours differ by one (an ulp), across zero too."""
    b = x.contiguous().view(torch.int16).int()
    return torch.where(b < 0, -32768 - b, b)


def gemm_exactness(got: torch.Tensor, old: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> dict:
    """Two BF16 results of x @ wᵀ (`got`, and `old`: today's GEMM on the same inputs) against the fp64 product: each
    one's share of outputs equal to it rounded once to BF16 and its largest distance from it in ulps (`bf16_key`); the
    share of outputs where `got` is more than 16 ulps off and further off than `old` (`worse`: where a sum nearly
    cancels both GEMMs' distances in ulps are large and which is larger is chance, so the largest distances are not
    comparable, but such outputs are a few in a million); and how many outputs of `got` lie outside the bound any fp32
    summation order rounded once to BF16 keeps, a BF16 ulp of the exact value plus 2 K 2^-24 sum_k |x_k w_k|."""
    exact = x.double() @ w.double().t()
    s = x.abs().double() @ w.abs().double().t()  # BF16's abs is exact
    e = exact.to(torch.bfloat16)
    dg, do = (bf16_key(got) - bf16_key(e)).abs(), (bf16_key(old) - bf16_key(e)).abs()
    _, ex = torch.frexp(exact)
    bound = torch.ldexp(torch.ones_like(exact), (ex - 8).to(torch.int32)) * (exact != 0) + 2 * x.shape[1] * 2.0**-24 * s
    return {"got_exact": float((dg == 0).double().mean()), "old_exact": float((do == 0).double().mean()),
            "got_max_ulps": int(dg.max()), "old_max_ulps": int(do.max()),
            "worse": float(((dg > 16) & (dg > do)).double().mean()),
            "outside": int(((got.double() - exact).abs() > bound).sum())}


GUARD = 0xA5  # the byte a guarded pool's backing is filled with


class GuardedPool:
    """A KV layer's view of `shape` ([pages, ...], BF16) inside a backing filled with 0xA5 bytes: at a nonzero storage
    offset, each page followed by `pad` guard elements (so its stride is not its size) and the last by `pad` more; the
    pages hold random values. A kernel writing into `view(copy of backing)` must leave every element but its slots'
    as it was (`check`), so a write to a wrong slot, page or plane, or past the view, shows."""

    def __init__(self, shape: tuple[int, ...], seed: int, lead: int = 64, pad: int = 64) -> None:
        page = math.prod(shape[1:])
        self.shape, self.lead = shape, lead
        self.stride = (page + pad, *torch.empty(shape[1:], device="meta").stride())
        n = lead + shape[0] * (page + pad) + pad
        self.backing = torch.full((2 * n,), GUARD, dtype=torch.uint8, device=DEV).view(BF)
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.view(self.backing).copy_(torch.randn(shape, device=DEV, generator=g))

    def view(self, backing: torch.Tensor) -> torch.Tensor:
        return backing.as_strided(self.shape, self.stride, self.lead)

    def check(self, got: torch.Tensor, want: torch.Tensor, page: torch.Tensor, off: torch.Tensor) -> None:
        """`got` (the kernel's backing) and `want` (the reference's) after writing the slots (page, off) per token, K
        and V planes ([pages, 2, page_size, ...]) or the one ([pages, page_size, ...]): everything else unchanged bit
        for bit, the guards, the pages never written and the rest of the written ones; the slots within a BF16 ulp."""
        mask = torch.zeros(self.backing.shape, dtype=torch.bool, device=DEV)
        if len(self.shape) == 5:
            self.view(mask)[page, :, off] = True
        else:
            self.view(mask)[page, off] = True
        before = self.backing.view(torch.int16)[~mask]
        assert torch.equal(got.view(torch.int16)[~mask], before), "the kernel wrote outside its slots"
        assert torch.equal(want.view(torch.int16)[~mask], before), "the reference wrote outside its slots"
        ulp_close(got[mask], want[mask], min_equal=0.98)


def kv_slots(ps: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The KV slots (page, offset) of a step's tokens in a 10-page pool of `ps`-slot pages whose page 0 is the null
    page: three rows, each through its own page table over shuffled pages (with ps = 16, 35 tokens: a chunk at
    positions 5 .. 27, across two pages; one at 0 .. 8, on one; a decode token at 40, on the third page of its table;
    the positions scale with ps), so the slots are neither contiguous nor in page order and five pages are never
    written; then two padding tokens, which the CUDA graphs' padding rows write to the start of the null page (slot 0's
    page table is zero), from one input."""
    g = torch.Generator().manual_seed(seed)
    order = (torch.randperm(9, generator=g) + 1).tolist()
    rows = ((order[:2], range(ps // 3, 2 * ps - ps // 4)), (order[2:3], range(ps // 2 + 1)),
            (order[3:6], [2 * ps + ps // 2]))
    page, off = [], []
    for table, positions in rows:
        page += [table[p // ps] for p in positions]
        off += [p % ps for p in positions]
    return torch.tensor([*page, 0, 0], device=DEV), torch.tensor([*off, 0, 0], device=DEV)


def _rope_tables(d: int, rot_pairs: int, n: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (1e6 ** (torch.arange(0, 2 * rot_pairs, 2, device=DEV).float() / d))
    inv = torch.cat([inv, torch.zeros(d // 2 - rot_pairs, device=DEV)])
    freqs = torch.outer(torch.arange(float(n), device=DEV), inv)
    return freqs.cos().to(BF), freqs.sin().to(BF)


class _Pools:
    def __init__(self, fkv, ps):
        self.fkv, self.page_size = fkv, ps


class _Layer:
    def __init__(self, kw):
        self.index = 0
        self.k_norm = type("N", (), {"weight": kw})()


class _Rot:
    def __init__(self, cos, sin):
        self.cos, self.sin = {"full_attention": cos}, {"full_attention": sin}


def _full_case(rows: list[tuple[int, int]], h: int, hkv: int, ps: int, seed: int):
    """rows: (n_query, kv_len). V planes on shuffled pages, queries, the k_norm weight and the RoPE tables."""
    torch.manual_seed(seed)
    d = 512
    npg = [-(-kv // ps) for _, kv in rows]
    pages = torch.randperm(sum(npg), device=DEV) + 1
    fkv = (torch.randn(sum(npg) + 1, ps, hkv, d, device=DEV) * 0.5).to(BF)
    table = torch.zeros(len(rows) + 1, max(npg) + 2, dtype=torch.int32, device=DEV)
    o = 0
    for r, n in enumerate(npg):
        table[r + 1, :n] = pages[o:o + n].int()
        o += n
    t = sum(nq for nq, _ in rows)
    q = (torch.randn(t, h, d, device=DEV) * 0.06).to(BF)
    kw = (torch.randn(d, device=DEV) * 0.3 + 1).to(BF)
    cos, sin = _rope_tables(d, 64, 8192)
    return fkv, table, q, kw, cos, sin


def _window_setup(lens: list[int], hkv: int, d: int, ps: int, seed: int):
    """Window pages for slots 1.. (each `lens[i]` positions, shuffled pages, the table by absolute page) and the
    layer's pool [pages, 2, ps, Hkv, D]."""
    torch.manual_seed(seed)
    npg = [-(-n // ps) for n in lens]
    pool = (torch.randn(sum(npg) + 1, 2, ps, hkv, d, device=DEV) * 0.5).to(BF)
    table = torch.zeros(len(lens) + 1, max(npg) + 2, dtype=torch.int32, device=DEV)
    perm = torch.randperm(sum(npg), device=DEV) + 1
    o = 0
    for i, n in enumerate(npg):
        table[i + 1, :n] = perm[o:o + n].int()
        o += n
    return pool, table


def _window_ref(pool, table, slot: int, q: torch.Tensor, p0: int, window: int, ps: int,
                span: tuple[int, int] | None = None) -> torch.Tensor:
    """fp32 sliding-window attention of `q` [n, H, D] at positions p0.. of `slot`: keys [p − window + 1, p], or up to
    the span's end for a query in the image span [a, e)."""
    n, h, d = q.shape
    kv_len = p0 + n
    pages = table[slot, :-(-kv_len // ps)].long()
    k = pool[pages, 0].reshape(-1, pool.shape[3], d)[:kv_len].float()
    v = pool[pages, 1].reshape(-1, pool.shape[3], d)[:kv_len].float()
    g = h // k.shape[1]
    out = torch.empty(n, h, d, device=DEV)
    for i in range(n):
        p = p0 + i
        lo = max(0, p - window + 1)
        hi = span[1] if span and span[0] <= p < span[1] else p + 1
        kk, vv = k[lo:hi].repeat_interleave(g, dim=1), v[lo:hi].repeat_interleave(g, dim=1)
        s = torch.einsum("hd,khd->hk", q[i].float(), kk)
        out[i] = torch.einsum("hk,khd->hd", torch.softmax(s, dim=-1), vv)
    return out


def _window_run(a, pool, table, rows, q, *, bucket: int = 0, decode: int | None = None, true=None, span_end=None):
    """Our kernel over `rows` [(slot, first token, n_query, planned KV length)] (decode rows first: `decode` of them, by
    default all), with the true KV lengths `true` written on the device (default: the planned ones); `span_end`: each
    token's image-span end (0: none)."""
    from types import SimpleNamespace

    stage = lambda a_: torch.from_numpy(np.ascontiguousarray(a_, np.int32)).pin_memory()  # noqa: E731
    rr = np.asarray(rows, np.int32)
    kv = torch.as_tensor(rr[:, 3] if true is None else np.asarray(true), dtype=torch.int64, device=DEV)
    meta = SimpleNamespace(wpage_table=table, fix_len=True, n_rows=len(rr), kv_len_dev=kv, bidi_plan=None)
    if bucket:
        a.plan_graph(meta, bucket=bucket, rows=rr, stage=stage)
    else:
        a.plan(meta, parity=0, rows=rr, stage=stage, fixed_rows=len(rr) if decode is None else decode,
               span_end=None if span_end is None else np.asarray(span_end, np.int32))
    out = torch.full_like(q, float("nan"))
    a.run(meta, type("L", (), {"index": 0})(), q, out)
    torch.cuda.synchronize()
    return out


def _stage(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, np.int32)).pin_memory()


def _run(a, table, rows, q, *, decode: int, bucket: int = 0, true=None) -> torch.Tensor:
    """Our kernel over `rows` [(slot, first token, n_query, planned KV length)] (the first `decode` of them decode
    rows), their true KV lengths `true` written on the device (default: the planned ones)."""
    rr = np.asarray(rows, np.int32)
    kv = torch.as_tensor(rr[:, 3] if true is None else np.asarray(true), dtype=torch.int64, device=DEV)
    meta = SimpleNamespace(page_table=table, fix_len=True, n_rows=len(rr), kv_len_dev=kv)
    if bucket:
        a.plan_graph(meta, bucket=bucket, rows=rr, stage=_stage, real=decode)
    else:
        a.plan(meta, parity=0, rows=rr, stage=_stage, fixed_rows=decode)
    out = torch.full_like(q, float("nan"))
    a.run(meta, 0, q, out)
    torch.cuda.synchronize()
    return out


def _gdn_seq(n: int, seed: int) -> dict:
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(n, 16, 128, generator=g, device=DEV)
    k = torch.randn(n, 16, 128, generator=g, device=DEV)
    return dict(q=(q / q.norm(dim=-1, keepdim=True)).to(BF), k=(k / k.norm(dim=-1, keepdim=True)).to(BF),
                v=torch.randn(n, 48, 128, generator=g, device=DEV).to(BF),
                a=torch.exp(-torch.rand(n, 48, generator=g, device=DEV) * 0.3),
                b=torch.sigmoid(torch.randn(n, 48, generator=g, device=DEV)),
                s=torch.randn(48, 128, 128, generator=g, device=DEV) * 0.1)


def _on_device(a) -> torch.Tensor:
    return torch.as_tensor(np.array(a, np.int64), device=DEV)


def _ckpt_meta(cu: np.ndarray, want: list[tuple[int, int, int]], put=_on_device):
    """The runner's `CkptMeta` for prefill rows of tokens [cu[r], cu[r + 1]) with checkpoints `want` (row, offset, state
    slot); `put` stages a host array."""
    from llm_mini_infer.models.qwen3_5.backend import CkptMeta, ckpt_positions

    every, starts, into = ckpt_positions(cu, *np.asarray(want, np.int64).reshape(-1, 3).T)
    return CkptMeta(every=every, starts=put(starts), into=put(into))


def _gdn_step(rows: list[dict], ckpts: dict[int, list[int]] | None = None, dst: list[int] | None = None):
    """A step of `rows` packed for the GDN prefill, `ckpts` {row: offsets} its mid-chunk checkpoints, in order into the
    state slots `dst` (None: the slots after one a row): (the packed inputs, its meta, whose `want` lists the
    checkpoints: (row, offset, slot))."""
    cu = np.concatenate([[0], np.cumsum([r["q"].shape[0] for r in rows])]).astype(np.int64)
    cat = {x: torch.cat([r[x] for r in rows]).contiguous() for x in ("q", "k", "v", "a", "b")}
    at = sorted((r, o) for r, offs in (ckpts or {}).items() for o in offs)
    want = [(r, o, int(d)) for (r, o), d in zip(at, dst or range(len(rows), len(rows) + len(at)), strict=True)]
    return cat, SimpleNamespace(pf_cu=_on_device(cu), pf_cu_host=cu, ckpt=_ckpt_meta(cu, want), want=want)


def _gdn_call(rows: list[dict], ckpts: dict[int, list[int]] | None = None, prefill=None):
    """The GDN prefill (None: `flashinfer_gdn_prefill`) over `rows` packed in one step, from a state pool of their own
    (row i in slot i), `ckpts` {row: offsets} its mid-chunk checkpoints; returns per row (output, final state, its
    checkpoints' states by offset)."""
    from llm_mini_infer.kernels.flashinfer import flashinfer_gdn_prefill

    cat, meta = _gdn_step(rows, ckpts)
    free = torch.full((len(meta.want), 48, 128, 128), float("nan"), device=DEV)
    pool = torch.cat([torch.stack([r["s"] for r in rows]), free])
    o = (prefill or flashinfer_gdn_prefill)(cat["q"], cat["k"], cat["v"], cat["a"], cat["b"], pool,
                                            _on_device(range(len(rows))), meta)
    torch.cuda.synchronize()
    cu = meta.pf_cu_host
    return [(o[cu[i]:cu[i + 1]].clone(), pool[i].clone(), {off: pool[d].clone() for r, off, d in meta.want if r == i})
            for i in range(len(rows))]


def _gdn_segments(cu: np.ndarray, want: list[tuple[int, int, int]], put=_on_device) -> list[tuple]:
    """The calls that take a step's checkpoints `want` (row, offset, state slot) by cutting its rows (tokens
    [cu[r], cu[r + 1])) there, at multiples of 64 from a row's start, where a call replays the same chunks: segment j of
    every row in call j. Per call, staged by `put`: its segments' token indices, cu_seqlens and rows, and which of its
    sequences end at a checkpoint with that checkpoint's slot (None, None: no one)."""
    cuts: list[dict[int, int]] = [{} for _ in range(len(cu) - 1)]
    for r, o, d in want:
        cuts[r][o] = d
    bounds = [[0, *sorted(c), int(cu[r + 1] - cu[r])] for r, c in enumerate(cuts)]
    calls = []
    for j in range(max(len(b) for b in bounds) - 1):
        live = [r for r in range(len(bounds)) if len(bounds[r]) - 1 > j]
        span = [(int(cu[r]) + bounds[r][j], int(cu[r]) + bounds[r][j + 1]) for r in live]
        ends = [(i, cuts[r][bounds[r][j + 1]]) for i, r in enumerate(live) if j + 2 < len(bounds[r])]
        calls.append((put(np.concatenate([np.arange(a, b) for a, b in span])),
                      put(np.concatenate([[0], np.cumsum([b - a for a, b in span])])), put(np.asarray(live)),
                      *((put(np.asarray(x)) for x in zip(*ends)) if ends else (None, None))))
    return calls


def _packed_reference(q, k, v, a, b, pool: torch.Tensor, slots: torch.Tensor, meta) -> torch.Tensor:
    """The step on FlashInfer's plain per-sequence call, the reference for `flashinfer_gdn_prefill`'s bits: the rows'
    states gathered into a packed tensor and the final states scattered back to their slots; a step with checkpoints
    (`meta.want`) cut into consecutive calls there (`_gdn_segments`), each checkpoint its segment's final state."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    kw = dict(scale=None, output_final_state=True, use_qk_l2norm_in_kernel=False, use_cp=False, backend="flashinfer")
    state = pool[slots]
    if not meta.want:
        o, state = chunk_gated_delta_rule(q=q, k=k, v=v, g=a, beta=b, initial_state=state, cu_seqlens=meta.pf_cu, **kw)
    else:
        o = torch.empty_like(v)
        for tok, cu, live, ends, dst in _gdn_segments(meta.pf_cu_host, meta.want):
            part = (x.index_select(0, tok) for x in (q, k, v, a, b))
            oj, fj = chunk_gated_delta_rule(**dict(zip(("q", "k", "v", "g", "beta"), part)), cu_seqlens=cu,
                                            initial_state=state.index_select(0, live), **kw)
            o.index_copy_(0, tok, oj)
            state.index_copy_(0, live, fj)
            if ends is not None:
                pool.index_copy_(0, dst, fj.index_select(0, ends))
    pool[slots] = state
    return o


GDN_LAYERS = 48  # Qwen3.8 27B's GDN layers: a layer's view of the runner's state pool steps over all of them


def _gdn_arm(arm: str, x: dict, cu: np.ndarray, cu_dev: torch.Tensor, slots: torch.Tensor,
             want: list[tuple[int, int, int]], put, ws: torch.Tensor | None = None):
    """A way to run a packed GDN prefill step and take its mid-chunk checkpoints, on a layer's view of a state pool.
    `x`: the packed inputs of the rows of `cu`; row r's state is in slot slots[r]; `want`: (row, offset, destination
    slot) of each checkpoint. Builds the arm's indices, each host int64 array staged by `put`, which returns its device
    view, and returns fn(pool) -> the outputs: it leaves the final states in the rows' slots and each checkpoint in its
    destination. The arms:
    - `ours`: `flashinfer_gdn_prefill`, one call that writes the wanted states into their slots;
    - `none`: `ours` with nothing wanted (`want` is not read);
    - `plain`: one per-sequence call without the checkpoint arguments (`want` is not read);
    - `direct`: `ours` with a position every 64 tokens, not as far apart as the wanted ones allow;
    - `every64`: one call that writes the state every 64 tokens of every row into `ws`, then a copy of the wanted ones;
    - `cut`: the rows cut into calls at the checkpoints (`_gdn_segments`), each checkpoint copied out of its row's slot
      into `ws` before the next call and from there to its destination: how the engine took them up to 0.10.0;
    - `slices`: the same cuts, a call whose segments lie in one run of tokens reading and writing in place, and each
      checkpoint copied straight from its row's slot."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    from llm_mini_infer.kernels.flashinfer import flashinfer_gdn_prefill

    kw = dict(scale=None, output_final_state=True, use_qk_l2norm_in_kernel=False, use_cp=False, backend="flashinfer")
    whole = dict(q=x["q"], k=x["k"], v=x["v"], g=x["a"], beta=x["b"], cu_seqlens=cu_dev, state_indices=slots, **kw)
    if arm in ("ours", "none"):
        meta = SimpleNamespace(pf_cu=cu_dev, ckpt=_ckpt_meta(cu, want if arm == "ours" else [], put))
        return lambda pool: flashinfer_gdn_prefill(*(x[key] for key in ("q", "k", "v", "a", "b")), pool, slots, meta)
    if arm == "plain":
        return lambda pool: chunk_gated_delta_rule(initial_state=pool, output_state=pool, **whole)[0]
    rows, offs, dst = np.asarray(want, np.int64).reshape(-1, 3).T
    starts = np.concatenate([[0], np.cumsum(np.diff(cu) // 64)]).astype(np.int64)
    src = starts[rows] + offs // 64 - 1  # each checkpoint's entry among the step's 64-token positions
    if arm == "direct":
        into = np.full(int(starts[-1]), -1, np.int64)
        into[src] = dst
        at, into = put(starts), put(into)
        return lambda pool: chunk_gated_delta_rule(initial_state=pool, output_state=pool, state_checkpoints=pool,
                                                   checkpoint_cu_starts=at, checkpoint_state_indices=into,
                                                   checkpoint_every_n_tokens=64, **whole)[0]
    if arm == "every64":
        at, s, d = put(starts), put(src), put(dst)

        def every64(pool: torch.Tensor) -> torch.Tensor:
            o, _ = chunk_gated_delta_rule(initial_state=pool, output_state=pool, state_checkpoints=ws,
                                          checkpoint_cu_starts=at, checkpoint_every_n_tokens=64, **whole)
            pool[d] = ws[s]
            return o

        return every64
    if arm == "cut":
        s, d = put(src), put(dst)
        calls = _gdn_segments(cu, list(zip(rows.tolist(), offs.tolist(), src.tolist())), put)  # into `ws` first

        def cut(pool: torch.Tensor) -> torch.Tensor:
            o = torch.empty_like(x["v"])
            for tok, cu_j, live, ends, at_ws in calls:
                ids = slots.index_select(0, live)
                oj, _ = chunk_gated_delta_rule(*(x[key].index_select(0, tok) for key in ("q", "k", "v", "a", "b")),
                                               initial_state=pool, output_state=pool, state_indices=ids,
                                               cu_seqlens=cu_j, **kw)
                o.index_copy_(0, tok, oj)
                if ends is not None:
                    ws.index_copy_(0, at_ws, pool.index_select(0, ids.index_select(0, ends)))
            pool[d] = ws[s]
            return o

        return cut
    if arm != "slices":
        raise ValueError(f"unknown arm {arm!r}")
    at_row: list[dict[int, int]] = [{} for _ in range(len(cu) - 1)]
    for r, o, d in want:
        at_row[r][o] = d
    bounds = [[0, *sorted(c), int(cu[r + 1] - cu[r])] for r, c in enumerate(at_row)]
    calls = []
    for j in range(max(len(b) for b in bounds) - 1):
        live = [r for r in range(len(bounds)) if len(bounds[r]) - 1 > j]
        lo = np.asarray([cu[r] + bounds[r][j] for r in live], np.int64)
        hi = np.asarray([cu[r] + bounds[r][j + 1] for r in live], np.int64)
        tok = slice(int(lo[0]), int(hi[-1])) if (lo[1:] == hi[:-1]).all() else \
            put(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]))
        ends = [(r, at_row[r][bounds[r][j + 1]]) for r in live if j + 2 < len(bounds[r])]
        calls.append((tok, put(np.concatenate([[0], np.cumsum(hi - lo)])),
                      None if len(live) == len(bounds) else put(np.asarray(live, np.int64)),
                      put(np.asarray([r for r, _ in ends], np.int64)) if ends else None,
                      put(np.asarray([d for _, d in ends], np.int64)) if ends else None))

    def slices(pool: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x["v"])
        for tok, cu_j, live, ends, d in calls:
            run = isinstance(tok, slice)
            part = [x[key][tok] if run else x[key].index_select(0, tok) for key in ("q", "k", "v", "a", "b")]
            o, _ = chunk_gated_delta_rule(*part, initial_state=pool, output_state=pool, cu_seqlens=cu_j,
                                          state_indices=slots if live is None else slots.index_select(0, live),
                                          output=out[tok] if run else None, **kw)
            if not run:
                out.index_copy_(0, tok, o)
            if ends is not None:
                pool.index_copy_(0, d, pool.index_select(0, slots.index_select(0, ends)))
        return out

    return slices


class _GdnPool:
    """A GDN prefill step of `rows` (`_gdn_seq`'s) on a state pool laid out as the runner's ([slots, 48 GDN layers, 48,
    128, 128] fp32), `ckpts` {row: offsets} its mid-chunk checkpoints. The rows' states and the checkpoints' slots lie
    in shuffled slots of one layer; every other state of the pool, and the checkpoints' slots before a call, hold a NaN
    of a fixed bit pattern, so a state read from there shows in the outputs and a write there in `stray`."""

    PATTERN = 0x7FC0BEEF

    def __init__(self, rows: list[dict], ckpts: dict[int, list[int]] | None = None, *, spare: int = 8, layer: int = 7,
                 seed: int = 0):
        self.lens = np.asarray([r["q"].shape[0] for r in rows], np.int64)
        self.cu = np.concatenate([[0], np.cumsum(self.lens)]).astype(np.int64)
        self.x = {key: torch.cat([r[key] for r in rows]).contiguous() for key in ("q", "k", "v", "a", "b")}
        n, at = len(rows), sorted((r, o) for r, offs in (ckpts or {}).items() for o in offs)
        free = np.random.default_rng(seed).permutation(n + len(at) + spare)
        self.slots, self.layer = free[:n].astype(np.int64), layer
        self.want = [(r, o, int(d)) for (r, o), d in zip(at, free[n:])]
        self.saved = torch.empty((len(free), GDN_LAYERS, 48, 128, 128), dtype=torch.float32, device=DEV)
        self.saved.view(torch.int32).fill_(self.PATTERN)
        for r, s in zip(rows, self.slots.tolist()):
            self.saved[s, layer] = r["s"]
        self.pool = self.saved.clone()
        self.cu_dev, self.ids = _on_device(self.cu), _on_device(self.slots)
        self.ws = torch.empty((max(1, int((self.lens // 64).sum())), 48, 128, 128), device=DEV)
        self.fns: dict = {}
        self.stray: list[tuple[int, int]] = []  # (slot, layer) of the states the last call wrote and should not have

    def arm(self, arm: str, put=None):
        """`_gdn_arm`'s call for this step."""
        return _gdn_arm(arm, self.x, self.cu, self.cu_dev, self.ids, self.want, put or _on_device, self.ws)

    def run(self, arm: str) -> torch.Tensor:
        """The arm from the saved states: its outputs; the pool is then what it left."""
        if arm not in self.fns:
            self.fns[arm] = self.arm(arm)
        self.pool.copy_(self.saved)
        self.ws.view(torch.int32).fill_(self.PATTERN)
        o = self.fns[arm](self.pool[:, self.layer])
        torch.cuda.synchronize()
        return o

    def call(self, arm: str) -> list[tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]]:
        """`run`, per row as `_gdn_call`: (output, final state, its checkpoints' states by offset); sets `stray`."""
        o = self.run(arm)
        wrote = (self.pool.view(torch.int32) != self.saved.view(torch.int32)).flatten(2).any(2)
        mine = {(s, self.layer) for s in [*self.slots.tolist(), *(d for _, _, d in self.want)]}
        self.stray = sorted(set(map(tuple, wrote.nonzero().tolist())) - mine)
        view = self.pool[:, self.layer]
        return [(o[self.cu[r]:self.cu[r + 1]].clone(), view[int(self.slots[r])].clone(),
                 {off: view[d].clone() for q, off, d in self.want if q == r}) for r in range(len(self.lens))]
