"""The tiny Qwen with its MTP layer, its engine driver, the check of its drafts on several slots
(tests/runner/test_cuda_mtp.py, tests/runner/test_qwen_mtp_gpu.py), and the split graphs' runs' requests
(tests/runner/test_cuda_mtp.py, tests/structured/test_qwen_split_steps_gpu.py)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from llm_mini_infer.engine.core import EngineCore
from llm_mini_infer.engine.messages import AddRequest
from llm_mini_infer.sched.scheduler import Scheduler

from .fake_grammar import spec
from .harness import need_kw
from .mtp_common import EOS, Slots, SlotState, check_records, seq
from .tiny_qwen import cpu_runner, make_tiny_model, pools


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("mtp"), seed=1, mtp=True)


class Run:
    """The scheduler and engine loop over a CudaRunner (`make`: CPU by default), with an optional oracle drafter;
    `grammars`: the scheduler's (structured output), with its grammar switches (`forced_prefix`, `eos_free_finish`). A
    runner with images (its `vision` option) gets the scheduler's encoder cache and M-RoPE positions, and one with batch
    invariance its scheduler's (`Capabilities`)."""

    def __init__(self, model, k: int, *, caching: bool = False, max_num_seqs: int = 4, budget: int = 128,
                 num_pages: int = 512, ckpt_slots: int = 0, interval: int = 256, page_size: int = 4, grammars=None,
                 forced_prefix: bool = False, eos_free_finish: bool = False, make=cpu_runner, max_model_len: int = 1024,
                 admission_need: str | None = None, **runner_kw):
        pc = pools(max_num_seqs=max_num_seqs, budget=budget, mtp_k=k, num_pages=num_pages, page_size=page_size,
                   state_slots=max_num_seqs + 1 + ckpt_slots, max_model_len=max_model_len)
        self.r = make(model, pc, **runner_kw)
        self.k = k
        caps = self.r.capabilities()
        mm = {}
        if caps.images:
            from llm_mini_infer.vision import family as vf

            mm = dict(encoder_rows=caps.encoder_rows, encoder_budget=caps.encoder_budget,
                      positions=vf.load(model).positions)
        self.sched = Scheduler(max_num_seqs=max_num_seqs, max_num_batched_tokens=budget,
                               max_model_len=pc.max_model_len, page_size=pc.page_size, num_pages=pc.num_pages,
                               num_state_slots=pc.num_state_slots, eos_token_ids=(EOS,), mtp_k=k,
                               prefix_caching=caching, decode_checkpoint_interval=interval, grammars=grammars,
                               forced_prefix=forced_prefix, eos_free_finish=eos_free_finish,
                               batch_invariant=caps.batch_invariant, **need_kw(admission_need), **mm)
        self.core = EngineCore(self.sched, self.r)
        self.out: dict[int, list[int]] = {}
        self.finish: dict[int, int] = {}
        self.cached: dict[int, int] = {}
        self.prompts: dict[int, list[int]] = {}
        self.after_step = None  # called after every engine turn (tests read the tables)

    def add(self, rid: int, prompt: list[int], max_tokens: int = 12, temperature: float = 0.0, seed: int = 0,
            stop: list[int] = (), ignore_eos: bool = True, top_p: float = 1.0, top_k: int = 0,
            grammar: str = "", images: list = (), hints: list[int] = ()) -> None:
        self.prompts[rid] = list(prompt)
        self.out[rid] = []
        self.core.handle(AddRequest(rid=rid, prompt=np.asarray(prompt, np.int32), max_tokens=max_tokens,
                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=0.0,
                                    seed=seed or 100 + rid, stop_token_ids=list(stop), ignore_eos=ignore_eos,
                                    grammar=grammar, images=list(images), cache_hints=list(hints)))

    def run(self, oracle: dict[int, list[int]] | None = None, rng: np.random.Generator | None = None) -> Run:
        """Until idle. `oracle`: rid -> the true continuation; after each step every running slot's drafts become the
        next k reference tokens (with `rng`, only a random number of them; the rest wrong)."""
        n = 0
        while self.core.busy and n < 2000:
            rep = self.core.step()
            n += 1
            if oracle is not None:
                self._oracle(oracle, rng)
            if self.after_step is not None:
                self.after_step()
            if rep is None:
                continue
            if (out := rep.outputs) is not None:
                for rid, cached in zip(out.first_rids.tolist(), out.first_cached.tolist()):
                    self.cached[rid] = cached
                off = 0
                for rid, nn, fin in zip(out.rids.tolist(), out.n_new.tolist(), out.finish.tolist()):
                    self.out[rid].extend(out.tokens[off:off + nn].tolist())
                    off += nn
                    if fin:
                        self.finish[rid] = fin
        assert not self.core.busy
        self.sched.check_accounting()
        return self

    @torch.inference_mode()
    def _oracle(self, ref: dict[int, list[int]], rng: np.random.Generator | None) -> None:
        tb = self.r.tables
        for slot in range(1, len(self.sched.slot_req)):
            req = self.sched.slot_req[slot]
            if req is None or req.rid not in ref:
                continue
            full = self.prompts[req.rid] + ref[req.rid]
            at = int(tb.seq_len[slot])
            good = self.k if rng is None else int(rng.integers(0, self.k + 1))
            for j in range(self.k):
                p = at + 1 + j
                tb.drafts[slot, j] = full[p] if j < good and p < len(full) else (full[p] + 1) % 500 \
                    if p < len(full) else 7


def lone_logits(lone: Run) -> Callable[[list[int], list[int]], torch.Tensor]:
    """The reference logits of a request's drafts, from one slot alone. transformers ignores Qwen's MTP weights, so the
    reference is our own runner, `lone`: one slot, the eager body, the drafter's whole head. Returns a function of a
    committed sequence and the 1 + k tokens under test after it (the pending token and the drafts). It prefills the
    sequence cold, as one request's whole prompt, and writes each token under test over the runner's own sample, so
    each draft follows the tokens under test before it. It returns the logits [1 + k, V] at those tokens' positions."""
    r = lone.r
    sample = r._sample
    after: list[int] = []
    logits: list[torch.Tensor] = []

    def spy(hidden, qpos, slots, out, *a, draft=False, **kw):
        sample(hidden, qpos, slots, out, *a, draft=draft, **kw)
        assert len(out) == 1 and draft == bool(logits)  # the target's sample first, then the drafts
        out[0] = after[len(logits)]
        logits.append((r.draft_head if draft else r.model).logits(hidden)[0].clone())

    r._sample = spy

    def run(committed: list[int], tokens: list[int]) -> torch.Tensor:
        after[:] = tokens
        logits.clear()
        lone.add(0, committed, max_tokens=1)
        lone.run()
        assert len(logits) == len(tokens) == 1 + lone.k and lone.out[0] == tokens[:1]  # one step: the prefill
        return torch.stack(logits).cpu()

    return run


def check_slots(rec: Slots, lone: Run, near: float, near_target: float | None = None,
                oracle: bool = False) -> dict[str, int]:
    """`check_records` against `lone_logits`. The pending token and each draft are the reference's top tokens at their
    positions, or near ties, because the run and the reference round differently: within `near` of its top logit
    (`near_target` for the pending token, which the target samples). One step must leave a chain on three slots' verify
    rows, and one step a chain on an explicit row and on a verify row."""
    reference = lone_logits(lone)
    bounds = [near if near_target is None else near_target] + [near] * lone.k

    def chain(s: SlotState, full: list[int]) -> int:
        tokens = [s.pending, *s.drafts]
        logits = reference(full[:s.at], tokens)
        gaps = (logits.max(-1).values - logits.gather(1, torch.tensor(tokens)[:, None])[:, 0]).tolist()
        assert all(g < b for g, b in zip(gaps, bounds, strict=True)), (s, logits.argmax(-1).tolist(), gaps)
        return len(s.drafts)

    cover = check_records(rec, chain, oracle=oracle)
    assert cover["verify"] >= 3 and cover["mixed"] >= 1, cover
    return cover


BUDGET = 64  # the first prompt (150 tokens) in three chunks: the first two steps without sample rows


def requests(constrained: bool, n: int = 6) -> list[dict]:
    """`n` requests, the first's prompt longer than the step budget; with `constrained`, every other one under a
    JSON-like grammar with forced runs (its first two tokens, the forced prefix, and its last before the EOS), the
    others free and shorter: steps of both, then steps of the constrained ones alone (the sparse heads)."""
    out = []
    for i in range(n):
        q = {"rid": i, "prompt": seq(150 if i == 0 else 9 + 13 * i, i + 1), "max_tokens": 24}
        if constrained and i % 2 == 0:
            q.update(grammar=spec(i, 12, 20, one_in=16, universe=128, lead=2, tail=1))
        elif constrained:
            q.update(max_tokens=8)
        out.append(q)
    return out
