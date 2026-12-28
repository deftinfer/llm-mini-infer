"""The tiny Gemma 4 pair's engine driver and prompts on the CPU (tests/models/test_gemma4_mtp.py,
tests/models/test_gemma4_mtp_depth.py)."""

from __future__ import annotations

import numpy as np
import torch

from llm_mini_infer.engine.core import EngineCore
from llm_mini_infer.engine.messages import AddRequest, ImageRef
from llm_mini_infer.sched.scheduler import Scheduler
from llm_mini_infer.vision import family as vf

from .harness import need_kw
from .mtp_common import EOS, Slots, SlotState, check_records, seq
from .tiny_gemma import TINY_FULL_RATIO, gemma_cpu_runner, gemma_pools

W = 8


class Run:
    """The scheduler (window mode) and the engine loop over a GemmaRunner (`make`: CPU by default), with an optional
    oracle drafter. A runner with images (its `vision` option) gets the scheduler's encoder cache and image spans;
    `forced_prefix`: the scheduler's (with `grammars`), and its batch invariance the runner's. `draft_counts`: the
    runner's counts below k; `count_schedule` cycles counts over the plans with decode rows, `adaptive` lets the
    scheduler's policy choose among them (`sched.draft_counts`)."""

    def __init__(self, pair, k: int, *, caching: bool = True, max_num_seqs: int = 4, budget: int = 64,
                 num_pages: int = 512, interval: int = 8, grammars=None, make=gemma_cpu_runner, window: int = W,
                 wps: int = 4, forced_prefix: bool = False, max_model_len: int = 256,
                 draft_counts: tuple[int, ...] = (), count_schedule: tuple[int, ...] = (), adaptive: bool = False,
                 admission_need: str | None = None, **runner_kw):
        target, assistant = pair
        if draft_counts:
            runner_kw["draft_counts"] = draft_counts
        fp8 = runner_kw.get("kv_cache_dtype") == "fp8"  # the full layers' KV in FP8: twice the positions a full page
        pc = gemma_pools(max_num_seqs=max_num_seqs, budget=budget, page_size=wps, num_pages=num_pages,
                         max_model_len=max_model_len, mtp_k=k, full=2 * TINY_FULL_RATIO * wps if fp8 else 0)
        self.r = make(target, pc, mtp_k=k, assistant=assistant if k else None, **runner_kw)
        self.k = k
        caps = self.r.capabilities()
        mm = dict(encoder_rows=caps.encoder_rows, encoder_budget=caps.encoder_budget,
                  bidirectional_images=caps.bidirectional_images, positions=vf.load(target).positions) \
            if caps.images else {}
        self.sched = Scheduler(max_num_seqs=max_num_seqs, max_num_batched_tokens=budget, max_model_len=max_model_len,
                               page_size=pc.page_size, num_pages=pc.num_pages, num_state_slots=max_num_seqs + 1,
                               eos_token_ids=(EOS,), mtp_k=k, prefix_caching=caching, checkpoint_grid=wps,
                               decode_checkpoint_interval=interval, window=window, window_page_size=wps,
                               draft_kv=caps.draft_kv, grammars=grammars, forced_prefix=forced_prefix,
                               batch_invariant=caps.batch_invariant, count_schedule=count_schedule,
                               draft_counts=caps.draft_counts if adaptive else (),
                               mixed_draft_counts=caps.mixed_draft_counts, draft_overrides=caps.draft_overrides,
                               **need_kw(admission_need), **mm)
        self.core = EngineCore(self.sched, self.r)
        self.out: dict[int, list[int]] = {}
        self.finish: dict[int, int] = {}
        self.cached: dict[int, int] = {}
        self.prompts: dict[int, list[int]] = {}
        self.after_step = None  # called after every engine turn (tests read the tables)

    def add(self, rid: int, prompt: list[int], max_tokens: int = 12, temperature: float = 0.0, seed: int = 0,
            stop: list[int] = (), ignore_eos: bool = True, top_p: float = 1.0, top_k: int = 0,
            grammar: str = "", images: list[ImageRef] = (), hints: list[int] = (),
            cache_salt: str | None = None) -> None:
        self.prompts[rid] = list(prompt)
        self.out[rid] = []
        self.core.handle(AddRequest(rid=rid, prompt=np.asarray(prompt, np.int32), max_tokens=max_tokens,
                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=0.0,
                                    seed=seed or 100 + rid, stop_token_ids=list(stop), ignore_eos=ignore_eos,
                                    grammar=grammar, images=list(images), cache_hints=list(hints),
                                    cache_salt=cache_salt))

    def check_drafts(self) -> Run:
        """Check every step's drafts against its plan's count (`StepPlan.draft_n`): each SAMPLE row's d drafts (k on a
        raise, and on a plan with explicit rows unless `Capabilities.mixed_draft_counts`), −1 past them;
        `drafts_checked` counts the rows checked at each d, `mixed_drafts` the plans with explicit rows at each d."""
        process, k = self.sched.process, self.k
        self.drafts_checked: dict[int, int] = {}
        self.mixed_drafts: dict[int, int] = {}

        def checked(inf, tokens, n_out, gpu_busy_ns, status=None, drafts=None, *a, **kw):
            if k and drafts is not None:
                rows = (self.sched.aid[inf.slots] == inf.aids) & inf.sample
                if status is not None:
                    rows &= np.asarray(status) == 0
                dr, d = np.asarray(drafts)[rows], self.sched._d(inf)
                assert (dr[:, :d] >= 0).all() and (dr[:, d:] == -1).all(), (inf.step_id, d, dr.tolist())
                self.drafts_checked[d] = self.drafts_checked.get(d, 0) + int(rows.sum())
                if not inf.device.all():
                    self.mixed_drafts[d] = self.mixed_drafts.get(d, 0) + 1
            return process(inf, tokens, n_out, gpu_busy_ns, status, drafts, *a, **kw)

        self.sched.process = checked
        return self

    def run(self, oracle: dict[int, list[int]] | None = None, rng: np.random.Generator | None = None) -> Run:
        n = 0
        while self.core.busy and n < 3000:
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
        """Every running slot's drafts become its next k reference tokens (with `rng`, a random number of them; the
        rest wrong): the verify window after the pending token at seq_len."""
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


PROMPTS = [seq(11, 1), seq(29, 2), seq(4, 3), seq(40, 4)]  # two past the window, one short


def counters(s: Scheduler, k: int, masked: bool = False) -> np.ndarray:
    """A run's acceptance counters add up: every verify row counts its k drafts (with a grammar, only those it takes:
    `Scheduler.spec_draft_tokens`), the accepted ones are a prefix of them (the count per position does not grow with
    the position, the first at most the rows) and sum to the accepted total. Returns the counts per position."""
    per, offered = s.spec_accepted_per_pos, s.spec_verified_per_pos
    assert len(per) == k and s.spec_drafts > 0
    assert 0 <= s.spec_accepted <= s.spec_draft_tokens <= s.spec_drafts * k
    if not masked:
        assert s.spec_draft_tokens == int(offered.sum())  # k each, or the count the plan verified
    assert int(per.sum()) == s.spec_accepted
    assert (np.diff(per) <= 0).all() and per[0] <= s.spec_drafts, per
    assert (per <= offered).all() and (np.diff(offered) <= 0).all() and offered[0] == s.spec_drafts, offered
    return per


# The CPU drafter's logits differ from transformers' by up to 0.0073 on `MANY_SLOTS` (fp32) in a chain's first three
# drafts. The tiny random assistant amplifies such differences about tenfold per later draft, alone or on several
# slots, so chains are compared that deep at most
CPU_NEAR, CPU_DEPTH = 0.02, 3


def assistant_chain(ht, ha, full: list[int], at: int, pending: int, k: int, window: int, near: float | None = None,
                    ours: list[int] | None = None, nxt: bool = False) -> list[int]:
    """transformers' assistant's greedy chain of k drafts from the committed sequence `full[:at]` (the target's hidden
    at the last committed position p = at − 1 and the pending token after it, every step at p, or p + 1 with `nxt`, over
    the target's KV of [0, p]; sliding layers: the last `window` positions). With `near` alone it stops before the first
    step whose top two logits lie within `near` (a near tie: a BF16 run may pick either). With `ours` (the drafts under
    test) too, it stops at the first draft of `ours` that differs from its own, which must lie within `near` of its top
    logit there."""
    p = at - 1
    with torch.no_grad():
        out = ht.model(torch.tensor([full[:at]]), return_shared_kv_states=True)
        kv = out.shared_kv_states
        lo = max(0, p - window + 1)
        shared = {"full_attention": (kv["full_attention"][0][:, :, :p + 1], kv["full_attention"][1][:, :, :p + 1]),
                  "sliding_attention": (kv["sliding_attention"][0][:, :, lo:p + 1],
                                        kv["sliding_attention"][1][:, :, lo:p + 1])}
        h, tok, want = out.last_hidden_state[:, p:p + 1], torch.tensor([[pending]]), []
        for j in range(k):
            res = ha(inputs_embeds=torch.cat([ht.model.embed_tokens(tok), h], -1),
                     position_ids=torch.tensor([[p + nxt]]), shared_kv_states=shared)
            logits = res.logits[0, -1]
            top = logits.topk(2)
            if near is not None and ours is not None and ours[j] != int(top.indices[0]):
                gap = (top.values[0] - logits[ours[j]]).item()
                assert gap < near, (at, j, ours, want, int(top.indices[0]), gap)
                break
            if near is not None and ours is None and (top.values[0] - top.values[1]).item() < near:
                break
            tok, h = top.indices[:1].view(1, 1), res.last_hidden_state
            want.append(int(tok))
    return want


def check_slots(rec: Slots, ht, ha, window: int, near: float | None = None, per_request: int = 2,
                oracle: bool = False) -> dict[str, int]:
    """`check_records` with transformers' chain (`assistant_chain`: up to a near tie with `near`; without, its first
    `CPU_DEPTH` drafts, up to a differing draft within `CPU_NEAR` of transformers' top logit)."""
    k = rec.r.k

    def chain(s: SlotState, full: list[int]) -> int:
        # On CPU `assistant_chain` checks the chain itself (it stops at a differing draft, which must be a near tie);
        # on the GPU it stops before a near tie, and the chain must equal it up to there
        want = assistant_chain(ht, ha, full, s.at, s.pending, k if near else min(k, CPU_DEPTH), window,
                               near or CPU_NEAR, None if near else s.drafts)
        assert s.drafts[:len(want)] == want, (s, want)
        return len(want)

    return check_records(rec, chain, per_request, oracle)
