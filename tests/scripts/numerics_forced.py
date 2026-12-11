#!/usr/bin/env python3
"""Teacher-forced runs of the real models through the real engine, for the numerics analysis
(tests/scripts/numerics_fp32.py): the same reference answers forced under each arm of batch invariance, with the
target's final hidden state at every position, the drafter's acceptance at every verify step and, eagerly, every layer's
residual stream, mixer and MLP outputs and a few kernels' own inputs and outputs. Qwen3.8 with its MTP layer
(`CudaRunner`) and Gemma 4 with its assistant (`GemmaRunner`); each arm runs in a process of its own (the switch changes
the model and process-wide flags).

    python3 -m tests.scripts.numerics_forced refs --model Qwen/Qwen3.8-27B-FP8 --workload scene,chat --indices 0-7
    python3 -m tests.scripts.numerics_forced run --refs <dir>/refs.json --arm off [--concurrency 8] [--rids 0,3] \\
        [--set cache.enable_prefix_caching=true]
    python3 -m tests.scripts.numerics_forced run --refs <dir>/refs.json --arm on --taps --core-layers 3,31 \\
        --set dev.runner.cuda.graphs=false
    python3 -m tests.scripts.numerics_forced run --refs <dir>/refs.json --arm on --kv-dtype fp8 [--concurrency 8]
    python3 -m tests.scripts.numerics_forced run --refs <dir>/refs.json --arm on --set cache.kv_cache_dtype=fp8
    python3 -m tests.scripts.numerics_forced same <dir>/on-kvfp8 <dir>/on-kv8
    python3 -m tests.scripts.numerics_forced refs --model ... --workload classify --indices 0-47 --per-prefix 12
    python3 -m tests.scripts.numerics_forced same --common --hidden-only <off>/on <cache-c8>/on-cache
    (Gemma 4: --model RedHatAI/gemma-4-31B-it-FP8-block --assistant google/gemma-4-31B-it-assistant)

**The engine** (`Engine`) is the server's, in-process: the configuration derived as the server derives it
(`engine_config`: `config.derive`), its runner (`engine.process.build_runner`), the pools and the scheduler built as the
server builds them (`engine.startup.build_core`), and the engine loop. `--set GROUP.KEY=VALUE` (repeatable) sets any
setting, as `llm-mini-infer serve --set` does. The defaults are the server's for these checkpoints but these
(`DEFAULTS`, which `--set` overrides): k = 3 drafts on both models (the server drafts 5 with an assistant),
`model.max_model_len` at the engine benchmark's context (8,184), the prefix cache off, and structured output on (the
forced answers are grammars; the tiny models have no tokenizer.json); and every run keeps the forced prefix and the
EOS-free finish on (the server turns the finish off where a grammar ends on several EOS ids). So, as the server's: steps
of 2,048 tokens, 64 sequences, pages of 16 positions (Gemma 4: window pages of 16, full pages of as many bytes), the
sparse head, split graphs, PDL, `runner.cuda.fp8_cold_prefill` fp8 (every prompt on the FP8 path; with `reuse` the
precise prefix acts on cache hits only), the mixed-step bound derived from the profile's step costs (off with
`dev.runner.cuda.memory_gb` set), images on where the checkpoint has a tower. An arm sets
`dev.runner.cuda.batch_invariant` (`--arm on`, `off`; Gemma 4's five runner switches together, as `make_cuda_runner`
sets them). Its name, and its folder under `--out`: `<switch>[-kv8|-kv8all|-kvfp8][-cache][-eager]` (`arm_name`): `-kv8`
with `--kv-dtype`, the KV an FP8 pool would hold (below), `-kvfp8` with `cache.kv_cache_dtype` fp8, the real FP8 pool
(Gemma 4's full layers), `-cache` with `cache.enable_prefix_caching` on (Qwen's checkpoint slots as the server sizes
them), `-eager` with `dev.runner.cuda.graphs` off (every step eager); e.g. `on`, `off-cache`, `on-kv8-eager`,
`on-kvfp8`.

**References** (`refs`; `build_requests`, `make_refs`): each request's prompt as the server builds it (the chat template
with thinking off, `Renderer.encode`, the frontend's image expansion), answered greedily by the engine under the
request's real grammar (llguidance over the checkpoint's tokenizer, the guidance backend's EOS), arm `on` with graphs
by default, one request at a time, the prefix cache off:
- `scene`: the host check's synthetic workload as bench/load/run.py builds it (`hostcheck.synthetic_inputs` at its
  defaults: a system prompt of `synthetic.PROMPT_TOKENS`, one generated image per request index, a share
  `synthetic.TALL_SHARE` of them portrait; the short user text; the strict schema as compact guidance JSON,
  `json_schema_grammar(schema, "guidance", disable_any_whitespace=True)`);
- `chat`: bench/load/run.py's `chat_workload` prompts (`--input-tokens`, 2,048 by default), text only, no grammar;
- `recall`: chat's prompts asking for the words in order from the first, so the answer reads the prompt's start (at a
  long context, past Gemma 4's sliding window); text only, no grammar;
- `classify`: a routing task, text only: system prompts of `--prefix-tokens` (`classify_prompt`: an instruction, six
  teams in an order of the prompt's own and labelled examples), each shared by `--per-prefix` requests, each a short
  generated customer message (`classify_message`) that mostly raises two teams' issues, so that many decisions are
  close; the strict schema `classify_schema` (one label) as compact guidance JSON. On Gemma 4 the grammar forces
  `{"label":"`, so the first free position is the label's decision; on Qwen3.8 the forced prefix ends at `{"label`
  and the first free position chooses how `":"` is tokenized, the label's decision the one after it.
With `--per-prefix N` index i shares system prompt i // N (its `prefix`; `item` i % N): classify's prompts, or scene's
(`scene_prompt`: prompt 0 the host check's, prompt j a variant led by a sentence of its own). A run holds the requests
in rid order, which is index order: each prompt's requests one after another.
A long context: `--input-tokens 32768 --set model.max_model_len=65536` (a forced run takes the references'
max_model_len); a prompt whose answer could pass max_model_len is refused.
`<out>/refs.json` keeps, per request, what rebuilds its prompt (workload, index, its token parts with each image by its
index, the grammar's name and its forced prefix's length), the expanded prompt to check the rebuild against, the answer
(EOS stripped) and the finish.

**Forced runs** (`run`; `run_arm`) force every answer (`ForcedEach`: tests/support/forced.py's grammar, the reference's
next token alone at every position, then its EOS, each request's forced prefix its own grammar's), greedy, each
request's `max_tokens` its answer's length + 2. The drafts stay free: no draft universe (it would hold the reference's
own tokens), no draft overrides (every position is forced, so the table would draft the reference itself) and the
drafter's whole head (`dev.speculative.draft_vocab` 0 unless set), so the in-engine acceptance is the drafter's on the
reference. `--concurrency 1` runs each request alone; N keeps N in flight (a closed loop). Each
request's capture goes
to `<out>/<arm>/r<rid>.pt` (`torch.save`; tensors on the CPU), and `<out>/<arm>/run.json` holds the settings, the whole
run's counters, each request's acceptance, its admissions (`admission`: the prompt tokens it resumed from the cache,
from which copy of a prefix, FP8 or precise, and the PRECISE rows of a refine it ran) and the timings; a markdown table
is printed. An arm's folder name does not record `runner.cuda.fp8_cold_prefill`, the budget or the concurrency: give
each such arm its own `--out`. A request whose output is not
its reference (a grammar error) fails the run after run.json is written.

**The KV fake-quant** (`run --kv-dtype`; `KvFakeQuant`): each layer's KV write is followed, before that layer's
attention reads it, by the written slots rounded through float8_e4m3fn and back (`e4m3_round`: clamp to ±448 at the
scale, round to nearest even); `fp8` on the full-attention layers (Gemma 4's one stored plane, Qwen's K and V and its
MTP layer's), `fp8-all` on Gemma 4's sliding layers too. Every E4M3 value is a BF16 value, so a kernel that reads an FP8
pool by converting each tile to BF16 before today's arithmetic (FlashInfer's FP8 prefill does) reads exactly this BF16
pool: the arm's tokens, hidden states and acceptance are that design's, the drafter's and the precise prefix's included.
The scale is 1.0 unless `--kv-scales` sets per-layer powers of two (exact too); Gemma 4's full layers store k / rms(k)
per head, at most sqrt(512) = 22.6, never saturated. run.json's `kv_fake_quant`: the settings and, per layer and plane,
the values written, those saturated and the largest magnitude (and the power-of-two scales that would keep them in
range). The real pool (`cache.kv_cache_dtype` fp8, arm `-kvfp8`) stores the same rounding of the same BF16 values
(`gemma_ops.kv_fp8`) and its kernel reads them as this arm's attention does, so on the same references `on-kvfp8`
should equal `on-kv8` bit for bit (`same`: hidden states and acceptance per request), except where the full page of
twice the positions changes what a prefix-cache hit reuses (`-cache` arms). The fake-quant refuses an FP8 pool.

**Bit for bit** (`same A B`): per request, whether it is in both arm folders and its tokens, the positions with a hidden
state, the hidden states there and the acceptance at every verify step are the same; exit 1 when any request is not.
`--common` compares the hidden states where both computed one (a prefix-cache arm against one without, or against
another cache history: what a resumed request lacks is its cached prefix, and its later positions attend to it), every
answer position in both; `--hidden-only` leaves the acceptance out (the drafter depends on the batch, so it moves with
the concurrency); `--head` counts, where states differ, the positions whose fp32 head's greedy token differs.

**The capture** (one dict per request; the shape the fp32 analysis reads):
- `model` ("qwen" | "gemma"), `model_dir`, `assistant_dir`, `arm`, `settings` (the engine's: the `--set`s, the pools,
  the scheduler's `forced_prefix` and `eos_free_finish`, Gemma 4's `draft_query_next`, the runner's stats);
- `tokens` int64 [N]: the prompt and the reference answer; `prompt_len`; `forced`: the tokens the request's grammar
  forces at its start, which its final prefill chunk takes with `forced_prefix` (whole with batch invariance on, best
  effort off); `images`: (offset, tokens) of each image span;
  `rope` int64 [3, N]: Qwen's M-RoPE positions with images (`ImageFamily.positions`), else None (positions 0..N-1);
- `hidden` [N, D] in the runner's dtype (BF16 on CUDA, fp32 on the CPU): the target's final hidden state after its final
  norm, `hvalid` bool [N] where it was computed from reference inputs only (Capture.drain's rule: a row's tokens count
  up to its first input that is not the reference's). With graphs, from `static.hid_out` behind each step's forward:
  every token's on Qwen (its drafter reads them), the sample tokens' on Gemma 4 (every answer position under forcing,
  not the prompt's); eagerly, from the forward's output: every token's on both;
- `accept` int64 [R]: the drafts accepted at each verify step whose window starts on the reference, short of its last
  token (a window there verifies nothing of it), in order, and `accept_pos` int64 [R]: the position of that window's
  first token (the pending token; its drafts sit at accept_pos + 1, ...; the drafter read the hidden state at
  accept_pos − 1);
- `counters`: the whole run's (the scheduler's spec_drafts, spec_accepted and per position, the forced prefix, cache
  and precise-prefix counters; the runner's attention plan counters (replans, kept, unsplit) and head counters; steps
  and the bodies they ran: decode or breakable graphs, eager). With `--taps` a capture is written as its request
  finishes (host memory), its counters as of then (`counters["final"]` False); run.json has the final ones;
- `taps` (eager arms with `--taps` only): `kinds` per layer ("gdn" | "full" | "sliding"), `stream` [L + 1, N, D] (the
  residual stream entering layer l; [L]: the stream the final norm reads), `mixer` [L, N, D] (the attention or GDN
  module's output), `mlp` [L, N, D] (the MLP module's output), `tvalid` bool [N], all in the runner's dtype, and `core`
  ({layer: dict}, `--core-layers`, which needs `--taps`): a kernel's inputs and output in situ, on Qwen's GDN layers its
  prefill rows `{q, k, v, alpha, beta, o, init, rows}` (q and k L2-normalised, v, alpha = exp(g) and beta as the
  prefill kernel takes them, its output before the gated norm, each row's initial state fp32 [R, HV, V, K], zero at
  pos0 0; `rows` (pos0, n), concatenated in that order), on full-attention layers `{q, k, v, o, valid}` by position (q
  after its norm and RoPE, k and v as written to the KV pool, o the attention's output before Qwen's gate; Gemma 4's
  full layers store V alone, `attention_k_eq_v`: `v` is that plane and `k` is absent, K = RoPE(v ⊙ k_norm.weight)).
  Gemma 4's sliding layers have no core capture (FlashInfer rewrites an image span's rows in a second pass).
  `--embeds` (eager arms too) instead keeps `stream` [1, N, D] alone (`mixer` and `mlp` empty): the embeddings with the
  image rows, which tests/scripts/numerics_fp32.py's chain starts from, at N × D values a request, each capture
  written as its request finishes as with `--taps`.

**Taps** replace module methods on the instances (eager only: a graph replay runs no Python), so every value is the
engine's own. Qwen (`models/qwen3_5/model.py` DecoderLayer): the stream entering layer l is the residual that
`input_layernorm.apply` returns (`x + residual` rounded once; layer 0's: the input embeddings, image rows included); the
mixer is `self_attn`'s or `linear_attn`'s return, the MLP `mlp`'s; the next stream is the fused add-norm's rounded sum
of the MLP output and the post-attention residual, itself the rounded sum of the stream and the mixer, so `stream[l + 1]
== dtype(dtype(stream[l] + mixer[l]) + mlp[l])` bit for bit wherever the add-norms sum in fp32 and round once (the torch
references do; each norm reads its sum before the rounding: tests/scripts/numerics_fp32.py); [L] is the final norm's own
sum (`norm.forward_add`). Gemma 4 (`models/gemma4/model.py`): the stream is each layer call's `residual` argument (layer
0's: the scaled embeddings, image rows unscaled); the mixer is the attention module's output (o_proj's), the MLP the MLP
module's; the layer's sandwich gives `r_mid = rnd(r + rms(mixer) * w_post_attention)` and the model loop's
`r_next = rnd((r_mid + rms(mlp) * w_post_feedforward) * layer_scalar)` (`gemma_ops.sandwich`, one rounding each); [L] is
the last sandwich's residual (computed again by the same op: the model discards it after the final norm). A tap keeps
only the step's tokens computed from reference inputs, copied to the host after each layer: a request's taps take (3L +
1) × N × D values of host memory (about 7 GB at N = 3,400 on either model), each request in flight its own.

**On the CPU** the same code runs the tiny models (tests/support/tiny_qwen.py, tests/support/tiny_gemma.py;
`dev.runner.cuda.device` cpu: fp32, the torch reference kernels, the runner's 1 GiB of pools unless
`dev.runner.cuda.memory_gb` or `dev.cache.num_pages` say otherwise); their requests come as token parts (`make_refs`),
images as {"image": i}
(`synthetic.image_jpeg(i)`).

**Shared** with tests/scripts/numerics_kernels.py and tests/scripts/numerics_fp32.py (this module imports no torch at
its top): `results_dir`, `parse_ids`, `resolve`, `md`, `HelpFormatter`.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..support.forced import Forced, ForcedMatcher
from ..support.paths import RESULTS, ROOT

MAX_LEN = 8184  # model.max_model_len: the engine benchmark's context (bench/engines/arms.py CONTEXT)
SOFT_TOKENS = 280  # Gemma 4's images.max_soft_tokens: the checkpoint's own budget
CHAT_TOKENS = 2048  # the chat workload's prompt tokens
MAX_TOKENS = 384  # a reference answer's tokens at most
DRAIN = 32  # captured steps kept on the device between drains (one host sync a drain)
ARMS = ("on", "off")
WORKLOADS = ("scene", "chat", "recall", "classify")
# classify: each prefix's system prompt length in the model's tokens (cycled over the prefixes) and its requests
PREFIX_TOKENS = (1000, 2056, 2500, 3000)
PER_PREFIX = 12
# recall: chat's prompt with its instruction turned around (bench/load/run.py's chat_workload words it so)
REVERSE, FORWARD = "Repeat these words in reverse order:", "Repeat these words in order, from the first:"
KV_DTYPES = ("fp8", "fp8-all")  # `--kv-dtype`: the full-attention layers' KV, or every layer's (Gemma 4's sliding too)
E4M3_MAX = 448.0  # float8_e4m3fn's largest finite value

log = logging.getLogger("numerics_forced")


# -- shared by the numerics tools --------------------------------------------------------------------------------------


def results_dir(tool: str) -> Path:
    """A numerics tool's default results folder, results/numerics/<tool>/<UTC time> (git-ignored), stamped as
    the repo's other tools stamp theirs."""
    return RESULTS / "numerics" / tool / time.strftime("%Y%m%d-%H%M%S", time.gmtime())


def parse_ids(text: str) -> list[int]:
    """`0-3,7,14` -> [0, 1, 2, 3, 7, 14]."""
    out: list[int] = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        a, sep, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if sep else [int(a)]
    return out


@functools.cache
def resolve(path: str | Path) -> Path:
    """A local checkpoint folder, or a repo id fetched into (or found in) the Hugging Face cache (`llm_mini_infer.hub`),
    once a process."""
    from llm_mini_infer import hub

    return Path(hub.download(str(path), None) if hub.is_repo_id(str(path)) else path)


def md(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A markdown table: a cell None is "-", a float has three decimals, a list its items' cells (empty: "-")."""
    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, list):
            return " ".join(cell(x) for x in v) or "-"
        return "-" if v is None else str(v)

    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(out + ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows])


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """The tools' help: descriptions as written, each option's default after its help unless the help names it or it
    is None, False or empty (the help says what that means)."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        h, d = action.help or "", action.default
        if not action.option_strings or "%(default)" in h or d is None or d is False or d == "" or \
                d is argparse.SUPPRESS:
            return action.help
        return f"{h} (default: %(default)s)"


def arm_name(switch: str, cache: bool, graphs: bool, kv_dtype: str | None = None, kv_scaled: bool = False,
             kv_cache_dtype: str = "auto") -> str:
    """`<switch>[-kv8|-kv8all|-kvfp8][-cache][-eager]`: `-kv8` the fake-quant (`s` after it when per-layer scales other
    than 1 are set), `-kvfp8` the real FP8 pool."""
    kv = "" if kv_dtype is None else "-kv8" + ("all" if kv_dtype == "fp8-all" else "") + ("s" if kv_scaled else "")
    if kv_cache_dtype == "fp8":
        kv += "-kvfp8"
    return switch + kv + ("-cache" if cache else "") + ("" if graphs else "-eager")


# -- the checkpoint ----------------------------------------------------------------------------------------------------


def model_kind(model_dir: Path) -> str:
    from llm_mini_infer.models.gemma4.model import is_gemma4

    return "gemma" if is_gemma4(model_dir) else "qwen"


def vocab_size(model_dir: Path) -> int:
    """The logits' width, as `config.derive` reads it (the runners' `cfg.vocab_size`)."""
    hf = json.loads((model_dir / "config.json").read_text())
    return int(hf.get("text_config", hf).get("vocab_size", hf.get("vocab_size", 0)) or 0)


def stop_ids(model_dir: Path) -> tuple[int, ...]:
    """The model's stop ids, as the server derives them (generation_config.json's, else config.json's)."""
    from .profile_verify import eos_ids

    return eos_ids(model_dir)


def grammar_eos(model_dir: Path) -> tuple[str | None, int]:
    """The EOS a finished grammar allows under the guidance backend: the tokenizer's eos_token by name
    (`config.tokenizer_eos_token`: `<|im_end|>` on Qwen3.8, `<eos>` on Gemma 4) and its id; a folder without a tokenizer
    (the tiny models) takes its first stop id."""
    from types import SimpleNamespace

    from llm_mini_infer.config import tokenizer_eos_token

    name = tokenizer_eos_token(SimpleNamespace(model=SimpleNamespace(tokenizer=None, path=str(model_dir))))
    path = model_dir / "tokenizer.json"
    if name and path.exists():
        from tokenizers import Tokenizer

        i = Tokenizer.from_file(str(path)).token_to_id(name)
        if i is not None:
            return name, int(i)
    return None, stop_ids(model_dir)[0]


def image_family(model_dir: Path, soft_tokens: int | None, min_pixels: int | None = None,
                 max_pixels: int | None = None) -> Any:
    """The checkpoint's image family (None without a tower), Gemma 4's at `soft_tokens`, a family sized by pixels
    (Qwen) at `min_pixels` to `max_pixels` (None: the checkpoint's), as the server loads it."""
    from llm_mini_infer.vision import family as vf

    if model_kind(model_dir) == "gemma":
        return vf.load(model_dir, max_soft_tokens=soft_tokens)
    return vf.load(model_dir, min_pixels=min_pixels, max_pixels=max_pixels)


# The script's settings where they differ from the server's (module docstring, The engine; `--set` overrides them)
DEFAULTS: dict[str, Any] = {"speculative.num_speculative_tokens": 3, "model.max_model_len": MAX_LEN,
                            "cache.enable_prefix_caching": False, "structured_output.enabled": True}


def engine_config(model_dir: Path, assistant: Path | None, switch: str, sets: dict[str, Any] | None = None, *,
                  defaults: dict[str, Any] | None = None, fixed: dict[str, Any] | None = None) -> Any:
    """The engine's configuration, derived as the server derives it (`config.derive`): `DEFAULTS`, then a command's
    `defaults` (a forced run's: the references' context), the `sets` (`--set`), then what the command fixes, which a
    `--set` may not name: the checkpoints, the arm (`switch`: `dev.runner.cuda.batch_invariant` on or off) and `fixed`
    (a forced run's free drafts)."""
    from llm_mini_infer import config

    if switch not in ARMS:
        raise ValueError(f"arm {switch!r}: one of {', '.join(ARMS)}")
    if (model_kind(model_dir) == "gemma") != (assistant is not None):
        raise ValueError("Gemma 4 drafts with its assistant (--assistant google/gemma-4-31B-it-assistant), Qwen3.8 "
                         "with its MTP layer: an assistant for Gemma 4 only")
    own = {"model.path": str(model_dir), "dev.runner.cuda.batch_invariant": switch == "on", **(fixed or {})}
    if assistant is not None:
        own["speculative.model"] = str(assistant)
    clash = sorted(set(own) & set(sets or {}))
    if clash:
        raise ValueError(f"--set {', '.join(clash)}: set by the command (--model, --assistant, --arm, a forced run's "
                         "free drafts or its references' image budget)")
    return config.derive(config.load(None, {**DEFAULTS, **(defaults or {}), **(sets or {}), **own}))


def pixels(cfg: Any) -> dict[str, Any]:
    """A family sized by pixels (Qwen): its bounds, which references record and a forced run takes; else none."""
    im = cfg.images
    return {"min_pixels": im.min_pixels, "max_pixels": im.max_pixels} if im.enabled and im.max_soft_tokens is None \
        else {}


# -- prompts -----------------------------------------------------------------------------------------------------------


@functools.cache
def image(i: int) -> bytes:
    """Image `i` of the scene workload (`synthetic.image_jpeg`)."""
    from llm_mini_infer.synthetic import image_jpeg

    return image_jpeg(i)


def _bench_load() -> Any:
    """bench/load/run.py, loaded from its file (bench/ is no package; tests/repo/test_bench_kit.py loads it so)."""
    name = "bench_load_run"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / "load" / "run.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def build_requests(model_dir: Path, workloads: Sequence[str], indices: Sequence[int], *,
                   soft_tokens: int | None = SOFT_TOKENS, input_tokens: int = CHAT_TOKENS, seed: int = 0,
                   min_pixels: int | None = None, max_pixels: int | None = None,
                   per_prefix: int | None = None, prefix_tokens: Sequence[int] = PREFIX_TOKENS
                   ) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Each workload's requests at `indices` as the server builds their prompts (module docstring), rids from 0 in that
    order: (requests: rid, workload, index, prefix and item (index // `per_prefix` and index % `per_prefix`: the
    system prompt it shares, its place among that prompt's requests), parts (token lists and {"image": index}: the
    template's one placeholder token taken out, the frontend's expansion puts the span there), grammar (its name, or
    ""), forced (its forced prefix's tokens); the grammar texts by name). The image family's budget as `image_family`
    takes it. `per_prefix`: classify's requests a system prompt (default `PER_PREFIX`), each prompt `prefix_tokens`
    long in turn (`classify_prompt`); scene's (default: one prompt for every index), prompt j > 0 a variant of the
    host check's (`scene_prompt`); chat and recall share none."""
    from tokenizers import Tokenizer

    from llm_mini_infer import synthetic
    from llm_mini_infer.hostcheck import KW, synthetic_inputs
    from llm_mini_infer.render.messages import to_template_messages
    from llm_mini_infer.render.renderer import Renderer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))  # bench/load/run.py's `load_tokenizer`
    count = lambda s: len(tok.encode(s).ids)  # noqa: E731 (specials included, as the bench counts)
    r = Renderer(model_dir)
    fam = image_family(model_dir, soft_tokens, min_pixels, max_pixels)
    kw = r.filter_template_kwargs(dict(KW))  # thinking off, as the bench's requests ask
    reqs: list[dict[str, Any]] = []
    grammars: dict[str, str] = {}
    if per_prefix is not None and per_prefix < 1:
        raise ValueError(f"per_prefix {per_prefix}: at least 1")
    for wl in workloads:
        per = per_prefix or (PER_PREFIX if wl == "classify" else 0)
        if wl == "scene":
            if fam is None:
                raise ValueError(f"{model_dir} has no vision tower: the scene workload needs one")
            inp = synthetic_inputs(count, synthetic.PROMPT_TOKENS,  # the images as `image` gives them
                                   synthetic.TALL_SHARE)
            grammars[wl] = _schema_grammar(model_dir, inp.schema)
            forced = len(_grammars(model_dir).forced_prefix(grammars[wl]))
        elif wl in ("chat", "recall"):
            chat = _bench_load().chat_workload(tok, input_tokens, MAX_TOKENS, seed)
            forced = 0
        elif wl == "classify":
            if not prefix_tokens:
                raise ValueError("classify: no prefix lengths")
            grammars[wl] = _schema_grammar(model_dir, classify_schema())
            forced = len(_grammars(model_dir).forced_prefix(grammars[wl]))
            prompts: dict[int, str] = {}
        else:
            raise ValueError(f"workload {wl!r}: one of {', '.join(WORKLOADS)}")
        for i in indices:
            j, item = divmod(i, per) if per else (0, i)
            if wl == "scene":
                msgs = [{"role": "system", "content": [{"type": "text", "text": scene_prompt(inp.prompt, j)}]},
                        {"role": "user", "content": [{"type": "text", "text": inp.user_text},
                                                     {"type": "image_url", "image_url": {"url": f"image:{i}"}}]}]
            elif wl == "classify":
                if j not in prompts:
                    prompts[j] = classify_prompt(count, prefix_tokens[j % len(prefix_tokens)], seed + j)
                msgs = [{"role": "system", "content": [{"type": "text", "text": prompts[j]}]},
                        {"role": "user", "content": [{"type": "text",
                                                      "text": f"Message {classify_message(seed + j, item)}"}]}]
            else:
                msgs = chat.body(i)["messages"]
                if wl == "recall":
                    if REVERSE not in msgs[0]["content"]:
                        raise ValueError(f"recall: chat's prompt no longer asks {REVERSE!r}")
                    msgs = [{**msgs[0], "content": msgs[0]["content"].replace(REVERSE, FORWARD, 1)}]
            conv = to_template_messages(msgs, r.content_format, r.supports_developer_role,
                                        fam.placeholder if fam is not None else "")
            ids = r.encode(r.render(conv, add_generation_prompt=True, **kw)).tolist()
            parts: list[Any] = [ids]
            if wl == "scene":
                if ids.count(fam.pad_id) != 1:
                    raise ValueError(f"scene {i}: {ids.count(fam.pad_id)} image placeholders in the rendered prompt")
                k = ids.index(fam.pad_id)
                parts = [ids[:k], {"image": i}, ids[k + 1:]]
            reqs.append(dict(rid=len(reqs), workload=wl, index=i, prefix=j, item=item,
                             parts=parts, grammar=wl if wl in grammars else "", forced=forced))
    return reqs, grammars


def scene_prompt(prompt: str, j: int) -> str:
    """Scene's system prompt `j`: the host check's (0), or the same led by a sentence naming the photo set, so that
    each is a shared prefix of its own from its first tokens."""
    return prompt if j == 0 else f"These photos come from set {j}. {prompt}"


# -- classify: a routing task whose messages raise two issues, so that many decisions are close ---------------------

LABELS = ("billing", "delivery", "account", "technical", "returns", "other")  # first letters differ
TEAMS = {
    "billing": "charges, invoices, refunds of money, prices, discounts and subscriptions",
    "delivery": "parcels on their way: couriers, tracking, delivery dates, damage in transit and missing boxes",
    "account": "signing in, passwords, profiles, personal data and loyalty points",
    "technical": "the website, the mobile app and devices that do not work as they should",
    "returns": "sending items back, exchanges, return labels and the return window",
    "other": "anything none of the teams above handles",
}
ISSUES = {
    "billing": ("I was charged twice for the same order this month", "the invoice shows a fee I never agreed to",
                "my card was billed after I cancelled the plan", "the refund on my statement is short by ten pounds",
                "I need a copy of last quarter's invoice for my accountant",
                "the price at checkout was higher than the one on the product page",
                "a discount code did not apply and I paid full price",
                "my subscription renewed at a new rate without notice"),
    "delivery": ("the parcel has said out for delivery for four days", "the courier left the box at the wrong address",
                 "tracking stopped updating after it left the warehouse", "the package arrived with a crushed corner",
                 "I need to move the delivery date because I am away next week",
                 "only half of the items arrived in the first box",
                 "the driver marked it as delivered but nobody rang the bell",
                 "the delivery estimate keeps moving back by a week"),
    "account": ("I cannot sign in since I changed my email address", "the password reset link has expired twice",
                "someone else's name appears on my profile", "I want to merge my two accounts into one",
                "the two-factor codes are not arriving on my phone",
                "please delete my account and the data you keep about me",
                "my loyalty points disappeared from the account page", "the mobile app signs me out every few minutes"),
    "technical": ("the mobile app crashes when I open the order history",
                  "the checkout button does nothing on my tablet",
                  "the website shows an error page after I add a coupon",
                  "the product photos do not load on the mobile site",
                  "the smart lamp I bought will not pair with your app",
                  "the firmware update stopped halfway and the speaker is stuck",
                  "search finds nothing, even products I can see on the home page",
                  "order notifications arrive hours late"),
    "returns": ("I want to send back the jacket because it is too small",
                "the return label in your email does not scan at the post office",
                "the item I returned two weeks ago still shows as not received",
                "I would like to exchange the blue mug for the green one",
                "the shoes came with a split sole and I would like to return them",
                "the return window closed while I was waiting for your reply",
                "I received the wrong colour and want to swap it", "the shop refused my return without a receipt"),
    "other": ("do you have a shop in the city centre", "I would like to suggest a product you should stock",
              "is the cafe in your store open on Sundays",
              "I want to thank the staff member who helped me last week", "do you sponsor local sports clubs",
              "can I apply for a job in your warehouse", "what is your policy on packaging waste",
              "are you taking on students for the summer"),
}
JOINS = ("{a}, and also {b}.", "{b}. More importantly, {a}.", "Two things: {a}; {b}.", "{a}. By the way, {b}.",
         "Hello, {b}, but mostly {a}.", "{a}. Also {b}. Please help.")
COMPANIES = ("Northwind Home", "Larkspur Outdoor", "Brightwell Electronics", "Copperfield Books", "Meadowgate Grocers",
             "Harbourline Fashion", "Pinecrest Pets", "Silverbirch Kitchen")


def classify_schema() -> dict[str, Any]:
    """classify's strict schema: one label of `LABELS`."""
    return {"type": "object", "properties": {"label": {"type": "string", "enum": list(LABELS)}},
            "required": ["label"], "additionalProperties": False}


MARKS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # a classify message's mark: where every request of a prompt leaves the others
OPENERS = ("", "Hello, ", "Hi, ", "Good morning, ", "Quick question: ", "Please help: ")


def classify_message(seed: int, item: int) -> str:
    """Message `item` of prompt `seed`, led by its mark (`MARKS`: one letter a request, so that every request of a
    prompt leaves the others at the same token, and its cached prefix is the prompt's whole shared part): two issues of
    different teams (one in eight a single issue) from the messages' half of `ISSUES` (odd places), the first team's
    the main one; deterministic in (seed, item). Some joining words say which issue matters most, some do not."""
    if item >= len(MARKS):
        raise ValueError(f"classify: at most {len(MARKS)} requests a prompt, not item {item}")
    return f"{MARKS[item]}: {_classify_item(seed, item)[0]}"


def _classify_item(seed: int, item: int) -> tuple[str, str]:
    import random

    rng = random.Random(f"classify:{seed}:{item}")
    a = rng.choice(LABELS)
    text = rng.choice(ISSUES[a][1::2])
    if rng.random() >= 0.125:
        b = rng.choice([x for x in LABELS if x != a])
        text = rng.choice(JOINS).format(a=text, b=rng.choice(ISSUES[b][1::2]))
    else:
        text = text + "."
    return text[0].upper() + text[1:], a


def _classify_example(seed: int, i: int) -> tuple[str, str]:
    """A system prompt's example `i`: one issue from the examples' half of `ISSUES` (even places), never one a message
    raises, with an opener; its label is the issue's team."""
    import random

    rng = random.Random(f"classify-example:{seed}:{i}")
    a = rng.choice(LABELS)
    text = rng.choice(OPENERS) + rng.choice(ISSUES[a][0::2]) + "."
    return text[0].upper() + text[1:], a


def classify_prompt(count_tokens: Callable[[str], int], target: int, seed: int) -> str:
    """classify's system prompt `seed`: a routing instruction for `classify_schema`, the teams in an order of its own,
    then labelled examples, each a single issue the messages never raise (`_classify_example`), until
    `count_tokens(text)` reaches `target`. No example raises two issues, so none teaches which matters most."""
    import random

    rng = random.Random(f"classify-prompt:{seed}")
    teams = list(LABELS[:-1])
    rng.shuffle(teams)
    company = COMPANIES[seed % len(COMPANIES)]
    lines = [f"You route messages for the customer service of {company}. Read one customer message and choose the "
             "single team that should handle it first. Answer with one JSON object and nothing else: "
             '{"label": "<team>"}.', "", "Teams:"]
    lines += [f"- {t}: {TEAMS[t]}." for t in [*teams, "other"]]
    lines += ["", "When a message raises several issues, choose the team for the issue that matters most to the "
              "customer; when no team fits, choose other.", "", "Examples:"]
    i = 0
    while count_tokens("\n".join(lines)) < target:
        text, label = _classify_example(seed, i)
        lines += [f"Message: {text}", f'Answer: {{"label": "{label}"}}']
        i += 1
    return "\n".join(lines)


def _schema_grammar(model_dir: Path, schema: dict[str, Any]) -> str:
    from llm_mini_infer.grammar.spec import json_schema_grammar

    return json_schema_grammar(schema, "guidance", disable_any_whitespace=True)  # compact guidance JSON


def _grammars(model_dir: Path) -> Any:
    """The engine's grammars as the server makes them with the guidance backend: llguidance over the checkpoint's
    tokenizer, the logits' width, the tokenizer's eos_token (`engine.process._grammars`)."""
    from llm_mini_infer.grammar.engine import Grammars, LLGuidance

    name, _ = grammar_eos(model_dir)
    return Grammars(LLGuidance(model_dir / "tokenizer.json", vocab_size(model_dir), name or stop_ids(model_dir)))


class Pixels:
    """The requests' images in a pixel arena (`vision.arena`, sized for all of them) as the image pool writes them (the
    family's exact CPU path), and their spans as the frontend expands them (`api.images`): an image part becomes the
    family's span prefix, `size.tokens` placeholders and its suffix, its `ImageRef` keyed by the frontend's digest."""

    def __init__(self, fam: Any, requests: Iterable[dict[str, Any]]):
        from llm_mini_infer.vision import arena as px

        self.fam = fam
        need = sum(self._bytes(p["image"]) for q in requests for p in q["parts"] if isinstance(p, dict))
        self.handle = px.create(max(need, px.ALIGN))
        self.arena = px.map_writable(self.handle)
        self.next = 0

    def _bytes(self, i: int) -> int:
        from llm_mini_infer.vision.arena import ALIGN
        from llm_mini_infer.vision.probe import probe

        size = self.fam.size(probe(image(i)))
        return -(-3 * size.height * size.width // ALIGN) * ALIGN

    def expand(self, parts: Sequence[Any]) -> tuple[list[int], list[Any]]:
        """Token parts and image parts -> (the prompt's ids, its images' refs, their pixels in the arena)."""
        import struct

        import blake3

        from llm_mini_infer.engine.messages import ImageRef
        from llm_mini_infer.vision.arena import ALIGN
        from llm_mini_infer.vision.family import span_key, transposed
        from llm_mini_infer.vision.probe import probe

        ids: list[int] = []
        refs: list[Any] = []
        for part in parts:
            if not isinstance(part, dict):
                ids += [int(t) for t in part]
                continue
            data = image(part["image"])
            header = probe(data)
            size = self.fam.size(header)
            px = self.fam.pixels(data, header, size)
            if tuple(px.shape[1:]) != (size.height, size.width):  # Pillow turned the image: the decode decides
                size = transposed(size)
            px = px.numpy().reshape(-1)
            off = self.next
            self.arena.buf[off:off + len(px)] = px.tobytes()
            self.next += -(-len(px) // ALIGN) * ALIGN
            h = blake3.blake3(data)
            h.update(struct.pack("<II", size.height, size.width))
            digest = h.digest()
            ids += list(self.fam.span_prefix)
            refs.append(ImageRef(key=span_key(digest), offset=len(ids), tokens=size.tokens, grid_t=size.grid[0],
                                 grid_h=size.grid[1], grid_w=size.grid[2], height=size.height, width=size.width,
                                 pixels=off, digest=digest))
            ids += [self.fam.pad_id] * size.tokens + list(self.fam.span_suffix)
        return ids, refs

    def close(self) -> None:
        self.arena.close()
        self.handle.close()


# -- the engine --------------------------------------------------------------------------------------------------------


class Engine:
    """The runner, the scheduler and the engine loop, built as the server builds them (module docstring) from the
    configuration `cfg` (`engine_config`; `sets`: its `--set`s, recorded), with `grammars` (the server's, or the forced
    ones) and `requests`' images in a pixel arena. `add`, then `drive` the loop until every request has finished;
    `out`, `finish` and `cached` (prompt tokens served from the cache) by rid; `modes` counts each launched step's body
    (`_mode`: decode or breakable graphs, eager)."""

    def __init__(self, cfg: Any, *, grammars: Any, requests: Sequence[dict[str, Any]], sets: dict[str, Any]):
        if cfg.speculative.num_speculative_tokens < 1:
            raise ValueError("speculative.num_speculative_tokens: at least 1 (these runs measure the drafter)")
        t0 = time.perf_counter()
        self.cfg = cfg
        self.model_dir = Path(cfg.model.path)
        self.assistant = Path(cfg.speculative.model) if cfg.speculative.model else None
        self.kind = model_kind(self.model_dir)
        self.eos = tuple(cfg.eos_token_ids)
        im = cfg.images
        self.fam = (image_family(self.model_dir, im.max_soft_tokens, im.min_pixels, im.max_pixels) if im.enabled
                    else None)
        self.pixels = Pixels(self.fam, requests) if self.fam is not None else None
        try:
            self._build(grammars, sets)
        except BaseException:
            if self.pixels is not None:  # the arena's descriptor stays open otherwise
                self.pixels.close()
            raise
        self.load_s = time.perf_counter() - t0

    def _build(self, grammars: Any, sets: dict[str, Any]) -> None:
        """The runner (`build_runner`), its pools and the scheduler (`build_core`), the forced prefix and the EOS-free
        finish on."""
        from llm_mini_infer.engine.process import build_runner
        from llm_mini_infer.engine.startup import build_core

        cfg, fam = self.cfg, self.fam
        self.runner: Any = build_runner(cfg, self.pixels.handle if self.pixels is not None else None)
        r = self.runner
        caps = r.capabilities()
        self.core = build_core(cfg, r, caps, grammars=lambda: grammars, images=lambda grid: fam.positions,
                               forced_prefix=True, eos_free_finish=True)
        self.sched = s = self.core.sched
        self.modes: Counter[str] = Counter()
        mode = r._mode

        def counted(lay: Any, split: bool = False) -> tuple[str, int]:
            m = mode(lay, split)
            self.modes[m[0]] += 1
            return m

        r._mode = counted
        self.admits: dict[int, list[dict[str, Any]]] = {}  # rid -> its admissions (`admissions`)
        admit = s._admit_one

        def recorded(req: Any) -> Any:
            h0 = s.prefix_hits + s.readmit_hits
            got = admit(req)
            if got == 0:  # Admit.ADMITTED
                hit = s.prefix_hits + s.readmit_hits - h0
                self.admits.setdefault(int(req.rid), []).append(admission(req, s.step_id + 1, hit))
            return got

        s._admit_one = recorded
        self.out: dict[int, list[int]] = {}
        self.finish: dict[int, int] = {}
        self.cached: dict[int, int] = {}
        o, cc, images = cfg.dev.runner.cuda, cfg.dev.cache, fam is not None
        self.settings = {
            "sets": sets, "switch": "on" if o.batch_invariant else "off", "k": cfg.speculative.num_speculative_tokens,
            "device": o.device, "batch_invariant": bool(o.batch_invariant), "caching": cfg.cache.enable_prefix_caching,
            "graphs": bool(r.use_graphs), "max_model_len": cfg.model.max_model_len,
            "max_num_seqs": cfg.scheduler.max_num_seqs, "budget": cfg.scheduler.max_num_batched_tokens,
            "assistant": str(self.assistant) if self.assistant else None,
            "draft_vocab": cfg.dev.speculative.draft_vocab, "draft_universe": cfg.dev.speculative.draft_universe,
            "draft_overrides": cfg.dev.speculative.draft_overrides,
            "kv_cache_dtype": cfg.cache.kv_cache_dtype, "page_size": s.ps,
            "window_page_size": cc.page_size if s.window else 0, "num_pages": cc.num_pages,
            "num_state_slots": cc.num_state_slots, "num_live_slots": s.states.n_live,
            "row_tokens": cfg.dev.scheduler.mixed_step_row_tokens,
            "precise": cfg.runner.cuda.fp8_cold_prefill if caps.precise_rows else "fp8",
            "precise_cost": s.precise_cost, "refine_chunk_tokens": cc.refine_chunk_tokens or 0,
            "eos_token_ids": list(self.eos), "memory_free_bytes": caps.memory_free_bytes, "images": images,
            "max_soft_tokens": fam.max_soft_tokens if images else None,
            "forced_prefix": s.forced_prefix, "eos_free_finish": s.eos_free_finish,
            "draft_query_next": bool(getattr(r, "draft_next", False)),
            "runner": json.loads(json.dumps(r.stats, default=str))}

    def expand(self, parts: Sequence[Any]) -> tuple[list[int], list[Any]]:
        if self.pixels is None:
            if any(isinstance(p, dict) for p in parts):
                raise ValueError(f"{self.model_dir} has no vision tower for the requests' images")
            return [int(t) for p in parts for t in p], []
        return self.pixels.expand(parts)

    def add(self, rid: int, ids: list[int], images: list[Any], *, max_tokens: int, grammar: str = "") -> None:
        """A greedy request (the server's sampling at temperature 0), stopping on the model's stop ids."""
        from llm_mini_infer.engine.messages import AddRequest

        self.out[rid] = []
        self.core.handle(AddRequest(rid=rid, prompt=np.asarray(ids, np.int32), max_tokens=max_tokens,
                                    temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=1 + rid, stop_token_ids=[],
                                    ignore_eos=False, grammar=grammar, images=list(images)))

    def drive(self, order: Sequence[int], add: Callable[[int], None], concurrency: int,
              finished: Callable[[int], None] | None = None, limit: int = 1_000_000) -> None:
        """Requests in `order`, `concurrency` in flight (each finished one replaced before the next turn), until all
        have finished; `finished(rid)` after each."""
        queue = list(order)[::-1]
        live: set[int] = set()
        n = 0
        while queue or self.core.busy:
            while queue and len(live) < concurrency:
                rid = queue.pop()
                add(rid)
                live.add(rid)
            rep = self.core.step()
            n += 1
            if n > limit:
                raise RuntimeError(f"not done after {limit} engine turns")
            if rep is not None and (out := rep.outputs) is not None:
                self.cached.update(zip(out.first_rids.tolist(), out.first_cached.tolist()))
                off = 0
                for rid, nn, fin in zip(out.rids.tolist(), out.n_new.tolist(), out.finish.tolist()):
                    self.out[rid].extend(out.tokens[off:off + nn].tolist())
                    off += nn
                    if fin:
                        self.finish[rid] = fin
                        live.discard(rid)
                        if finished is not None:
                            finished(rid)
        self.sched.check_accounting()

    def counters(self) -> dict[str, Any]:
        """The run's counters: the scheduler's (MTP, the forced prefix and the EOS-free finish, the cache, the precise
        prefix), the runner's attention plans and heads, and the steps by body."""
        import msgspec

        s, r = self.sched, self.runner
        d = s.spec_drafts
        return {
            "steps": self.core.steps, "spec_drafts": d, "spec_draft_tokens": s.spec_draft_tokens,
            "spec_accepted": s.spec_accepted, "spec_accepted_per_pos": s.spec_accepted_per_pos.tolist(),
            "tokens_per_verify": 1 + s.spec_accepted / d if d else None,
            "accept_per_pos": (s.spec_accepted_per_pos / d).tolist() if d else [],
            "attention": msgspec.to_builtins(r.attention_counters()), "heads": msgspec.to_builtins(r.head_counters()),
            "graphs": bool(r.use_graphs), "modes": dict(self.modes), "forced_requests": s.forced_requests,
            "forced_tokens": s.forced_tokens, "forced_declined": s.forced_declined, "eos_free": s.eos_free.tolist(),
            "end_waits": s.end_waits, "preemptions": s.num_preemptions, "prefix_queries": s.prefix_queries,
            "prefix_hits": s.prefix_hits, "ckpts_taken": dict(s.ckpts_taken), "refines": s.refines,
            "precise_tokens": s.precise_tokens, "precise_hits": s.precise_hits, "precise_steps": s.precise_steps,
            "image_cuts": s.image_cuts,
            "grammar_errors": s.grammars.errors if s.grammars is not None else 0, "final": not self.core.busy}

    def close(self) -> None:
        self.runner.shutdown()
        if self.pixels is not None:
            self.pixels.close()


def admission(req: Any, step: int, hit: int) -> dict[str, Any]:
    """A request's admission (`Engine.admits`), read off the scheduler's `Req` once it is admitted: the step its first
    chunk runs in, the tokens it resumed from the cache (`cached`: the scheduler's hit counters' step), which copy of
    the prefix it resumed from (`from`: None, cold; "fp8", an FP8 checkpoint; "precise", the precise prefix's copy;
    "refine", it refines: its rows [cached, refine) PRECISE, after the precise copy below them when cached > 0) and
    the end of its PRECISE rows (`refine`, 0: none; under `fp8_cold_prefill` bf16 a cold prompt's whole length), whether
    what it computes stands on a precise copy (`base_precise`: a refine, a precise hit, or an FP8 checkpoint whose state
    was computed on one, `on_precise`)."""
    refine = int(req.refine)
    src = "refine" if refine else None if not hit else "precise" if req.plock is not None else "fp8"
    return {"step": step, "cached": int(hit), "from": src, "refine": refine,
            "base_precise": bool(getattr(req, "base_precise", False)),
            "on_precise": bool(getattr(req.lock, "on_precise", False)) if src == "fp8" else False}


# -- the forced grammar ------------------------------------------------------------------------------------------------


class ForcedEach(Forced):
    """`tests.support.forced.Forced` with each request's own forced prefix (`forced`: rid -> the tokens its grammar
    forces at its start: the schema grammar's on scene, none on chat), so a forced run's final chunks take the tokens
    the request's real grammar forces there. A grammar's text names its request (`forced:<rid>`)."""

    def __init__(self, vocab_size: int, eos: int, refs: dict[int, list[int]], forced: dict[int, int]):
        super().__init__(vocab_size, eos, refs, 0)
        self.prefix = forced

    def compile(self, text: str) -> int:  # type: ignore[override]
        return int(text.partition(":")[2])

    def instance(self, compiled: int) -> ForcedMatcher:  # type: ignore[override]
        return ForcedMatcher(self.refs[compiled], self.eos[0], self.prefix[compiled])


# -- the captures ------------------------------------------------------------------------------------------------------


def valid_rows(slot: np.ndarray, pos: np.ndarray, tok: np.ndarray, by_slot: dict[int, int],
               true: dict[int, np.ndarray]) -> list[tuple[int, int, int]]:
    """A step's tokens computed from reference inputs only, as (token, rid, position): `Capture.drain`'s rule, a row's
    tokens (in order) up to its first input that is not its request's reference (`true`: prompt and answer)."""
    out, ok_row = [], {}
    for j in range(len(slot)):
        s = int(slot[j])
        seq = true.get(by_slot.get(s, -1))
        if seq is None:
            continue
        p = int(pos[j])
        ok = ok_row.get(s, True) and p < len(seq) and int(tok[j]) == int(seq[p])
        ok_row[s] = ok
        if ok:
            out.append((j, by_slot[s], p))
    return out


@dataclass
class Request:
    """One request's captures as the run goes (`Recorder`): `true` its prompt and reference answer."""

    true: np.ndarray
    hidden: Any = None  # [N, D], allocated at the first state
    hvalid: np.ndarray | None = None
    accept: list[tuple[int, int]] = field(default_factory=list)  # (window's first position, accepted)
    taps: dict[str, Any] | None = None
    tvalid: np.ndarray | None = None
    gdn: dict[int, list[tuple[int, int, dict[str, Any], Any]]] = field(default_factory=dict)  # layer -> rows
    attn: dict[int, dict[str, Any]] = field(default_factory=dict)  # layer -> tensors by position
    last_step: int = -1  # the last step launched with one of its rows
    saved: bool = False

    def put_hidden(self, ps: Any, rows: Any) -> None:
        import torch

        if self.hidden is None:
            self.hidden = torch.zeros((len(self.true), rows.shape[1]), dtype=rows.dtype)
            self.hvalid = np.zeros(len(self.true), bool)
        self.hidden.index_copy_(0, ps, rows)
        self.hvalid[ps.numpy()] = True

    def put_tap(self, name: str, layer: int, ps: Any, rows: Any, layers: int) -> None:
        import torch

        if self.taps is None:
            n, d = len(self.true), rows.shape[1]
            self.taps = {"stream": torch.zeros((layers + 1, n, d), dtype=rows.dtype),
                         "mixer": torch.zeros((layers, n, d), dtype=rows.dtype),
                         "mlp": torch.zeros((layers, n, d), dtype=rows.dtype)}
            self.tvalid = np.zeros(n, bool)
        self.taps[name][layer].index_copy_(0, ps, rows)
        if name == "stream" and layer == 0:
            self.tvalid[ps.numpy()] = True

    def put_attn(self, layer: int, ps: Any, parts: dict[str, Any]) -> None:
        import torch

        d = self.attn.get(layer)
        if d is None:
            n = len(self.true)
            d = self.attn[layer] = {k: torch.zeros((n, *v.shape[1:]), dtype=v.dtype) for k, v in parts.items()}
            d["valid"] = torch.zeros(n, dtype=torch.bool)
        for k, v in parts.items():
            d[k].index_copy_(0, ps, v)
        d["valid"][ps] = True


class Recorder:
    """The captures of a forced run (module docstring), from wrappers on the runner's instance: `launch_forward` (each
    plan's slot -> rid and its verify rows), `wait` (their accepted counts), `launch_sample` (each split step's tokens:
    slot, position, input, whether it opens a verify window; with `hid_out`, the final hidden states the runner keeps
    there), and eagerly the model's `forward` (the step's tokens from reference inputs; without `hid_out`, their final
    states), with `taps` each layer's stream, mixer and MLP outputs, and `core_layers` their kernels' inputs and
    outputs. `hid_out` None: with graphs only (the eager forward's output holds every token's state, Gemma 4's prompt
    included). The captured steps are drained on the host once their results are back; a finished request's captures go
    to `on_ready(rid, request)` once no step of it is in flight (None: they stay in `reqs`)."""

    def __init__(self, engine: Engine, true: dict[int, list[int]], *, taps: bool = False, embeds: bool = False,
                 core_layers: Sequence[int] = (), on_ready: Callable[[int, Request], None] | None = None,
                 hid_out: bool | None = None):
        r = engine.runner
        self.engine, self.r, self.sched = engine, r, engine.sched
        self.eager = not r.use_graphs
        if taps and embeds:
            raise ValueError("taps or embeds: the embeddings are the taps' stream[0]")
        if (taps or embeds or core_layers) and not self.eager:
            raise ValueError("taps, embeds and core layers need eager steps (graphs off): a graph replay runs no "
                             "Python")
        self.hid_out = not self.eager if hid_out is None else hid_out
        if not (self.hid_out or self.eager):
            raise ValueError("the forward's states need eager steps (graphs off)")
        self.reqs = {rid: Request(np.asarray(seq, np.int64)) for rid, seq in true.items()}
        self.true = {rid: q.true for rid, q in self.reqs.items()}
        self.every = engine.kind == "qwen"  # `hid_out` holds every token's state (Qwen under MTP), else the samples'
        self.layers = len(r.model.layers)
        self.tap_layers = 0 if embeds else self.layers  # the layers whose mixer and MLP the taps hold (stream: + 1)
        self.on_ready = on_ready
        self.rids: dict[int, dict[int, int]] = {}  # step -> slot -> rid
        self.rows: dict[int, list[tuple[int, int]]] = {}  # step -> (slot, drafts) until its wait
        self.verify: dict[tuple[int, int], int] = {}  # (step, slot) -> a verify row's tokens out (1 + accepted)
        self.records: list[tuple[Any, ...]] = []  # (step, slot, pos, tok, opens a window, states, their tokens)
        self.waiting: set[int] = set()  # finished requests not yet handed to `on_ready`
        self.waited = -1
        self.cur: dict[int, int] = {}  # the launching step's slot -> rid
        self.sel: tuple[Any, list[tuple[int, Any, Any]]] | None = None  # this forward's reference tokens
        self.vmap: dict[int, tuple[int, int]] = {}  # this forward's token -> (rid, position), reference tokens only
        self.kinds = self._kinds()
        self._wrap_steps()
        if self.eager and not (self.hid_out and not taps and not embeds and not core_layers):  # a host sync a step
            if getattr(r, "attn_k", None) is not None:  # Gemma 4: every token through the model's own forward, not
                r.attn_k = None  # its last layer on the kept rows (`runner.cuda.gemma`), whose layers the taps miss
            self._wrap_forward()
        if taps or embeds:
            self._wrap_layers(embeds)
        if core_layers:
            self._wrap_core(core_layers)

    def _kinds(self) -> list[str]:
        if self.engine.kind == "qwen":
            return ["full" if layer.is_attn else "gdn" for layer in self.r.model.layers]
        from llm_mini_infer.models.gemma4.model import SLIDING

        return ["sliding" if layer.self_attn.kind == SLIDING else "full" for layer in self.r.model.layers]

    # -- the steps --------------------------------------------------------------------------------------------------

    def _wrap_steps(self) -> None:
        import torch

        r = self.r
        lf, ls, wt = r.launch_forward, r.launch_sample, r.wait

        def launch_forward(plan: Any, _internal: bool = False, _capture: Any = None) -> Any:
            if not _internal and _capture is None and len(plan.sched_slot):
                step, slots = int(plan.step_id), plan.sched_slot.tolist()
                by = {s: int(self.sched.fe_rid[s]) for s in slots}
                self.rids[step] = self.cur = by
                self.rows[step] = list(zip(slots, plan.sched_n_draft.tolist()))
                for rid in by.values():
                    if rid in self.reqs:
                        self.reqs[rid].last_step = step
            return lf(plan, _internal=_internal, _capture=_capture)

        def launch_sample(h: Any, n_masks: int = 0, _heads: Any = None) -> Any:
            sp = h.split
            if sp is not None and not h.internal:  # positions as the body computes them, before its advance
                lay, t = sp[3], sp[3].T
                s, tb = r.static, r.tables
                pin, slot = s.pos[:t], s.slot[:t]
                pos = torch.where(pin >= 0, pin, tb.seq_len.index_select(0, slot) + (-1 - pin).clamp(min=0))
                hid = idx = None
                if self.hid_out:
                    if self.every:
                        hid = s.hid_out[:t].clone()
                    else:
                        idx, hid = s.s_idx[:lay.n_stok].clone(), s.hid_out[:lay.n_stok].clone()
                self.records.append((int(h.step_id), slot.clone(), pos, r._ids(t), pin == -1, hid, idx))
            out = ls(h, n_masks, _heads)
            if len(self.records) >= DRAIN or self.waiting:
                self.drain()
            return out

        def wait(h: Any) -> Any:
            res = wt(h)
            rows = self.rows.pop(int(h.step_id), None)
            if rows is not None:
                for (slot, nd), n in zip(rows, res.n_out.tolist()):
                    if nd:
                        self.verify[(int(h.step_id), slot)] = int(n)
                self.waited = max(self.waited, int(h.step_id))
            return res

        r.launch_forward, r.launch_sample, r.wait = launch_forward, launch_sample, wait

    def finished(self, rid: int) -> None:
        if rid in self.reqs and self.on_ready is not None:
            self.waiting.add(rid)

    def drain(self, final: bool = False) -> None:
        """The captured steps whose results are back (`final`: all of them) onto the host: the accepted count of each
        verify window whose first token is the reference's, short of its last token (a window there has nothing of the
        reference to verify), and with graphs the states from reference inputs; then the finished requests none of
        whose steps is in flight go to `on_ready`."""
        import torch

        ready = [rec for rec in self.records if final or rec[0] <= self.waited]
        self.records = [rec for rec in self.records if not (final or rec[0] <= self.waited)]
        for step, slot, pos, tok, first, hid, idx in ready:
            slot, pos, tok, first = (x.cpu().numpy() for x in (slot, pos, tok, first))
            valid = valid_rows(slot, pos, tok, self.rids.pop(step, {}), self.true)
            ok = {j: (rid, p) for j, rid, p in valid}
            for j in np.flatnonzero(first).tolist():
                n = self.verify.pop((step, int(slot[j])), None)
                if n is not None and j in ok and ok[j][1] < len(self.true[ok[j][0]]) - 1:
                    rid, p = ok[j]
                    self.reqs[rid].accept.append((p, n - 1))
            if hid is None or not valid:
                continue
            row_of = {int(j): i for i, j in enumerate(idx.cpu().tolist() if idx is not None else range(len(slot)))}
            pick = [(row_of[j], rid, p) for j, rid, p in valid if j in row_of]
            if pick:
                rows = hid.index_select(0, torch.tensor([i for i, _, _ in pick], device=hid.device)).cpu()
                for rid, ks, ps in _groups([(rid, p) for _, rid, p in pick]):
                    self.reqs[rid].put_hidden(ps, rows.index_select(0, ks))
        for rid in sorted(self.waiting):
            q = self.reqs[rid]
            if final or q.last_step <= self.waited:
                self.on_ready(rid, q)
                self.waiting.discard(rid)
                q.saved = True
                q.hidden = q.taps = None
                q.gdn, q.attn = {}, {}

    # -- eager steps: the forward and its layers ----------------------------------------------------------------------

    def _wrap_forward(self) -> None:
        import torch

        model, fwd = self.r.model, self.r.model.forward

        def forward(input_ids: Any, ctx: Any, select: Any = None, embeds: Any = None) -> Any:
            if select is not None:  # under MTP both runners take every token's state outside decode graphs
                raise RuntimeError("an eager forward selected rows: the captures need every token's state")
            t = input_ids.shape[0]
            valid = valid_rows(self.r.static.slot[:t].cpu().numpy(), ctx.meta.positions[:t].cpu().numpy(),
                               input_ids.cpu().numpy(), self.cur, self.true)
            self.vmap = {j: (rid, p) for j, rid, p in valid}
            self.sel = None
            if valid:
                js = torch.tensor([j for j, _, _ in valid], device=input_ids.device)
                self.sel = (js, _groups([(rid, p) for _, rid, p in valid]))
            out = fwd(input_ids, ctx, select=select, embeds=embeds)
            if not self.hid_out:
                self._put(out, "hidden")
            self.sel = None
            self.vmap = {}
            return out

        model.forward = forward

    def _put(self, x: Any, name: str, layer: int = 0) -> None:
        """This forward's reference tokens' rows of `x` (a [T, D] tensor of the step's tokens) to their requests."""
        if self.sel is None:
            return
        js, groups = self.sel
        rows = x.index_select(0, js).cpu()
        for rid, ks, ps in groups:
            part = rows.index_select(0, ks)
            if name == "hidden":
                self.reqs[rid].put_hidden(ps, part)
            else:
                self.reqs[rid].put_tap(name, layer, ps, part, self.tap_layers)

    def _out_tap(self, f: Callable[..., Any], name: str, i: int) -> Callable[..., Any]:
        def tapped(*a: Any) -> Any:
            out = f(*a)
            self._put(out, name, i)
            return out

        return tapped

    def _wrap_layers(self, embeds: bool = False) -> None:
        """The taps (module docstring): each layer's stream, mixer and MLP outputs, by methods on the instances;
        `embeds`: layer 0's stream alone (the embeddings, image rows included)."""
        model, layers = self.r.model, self.r.model.layers
        last = len(layers) - 1
        if embeds:
            if self.engine.kind == "qwen":
                layers[0].input_layernorm.apply = self._qwen_stream(layers[0].input_layernorm.apply, 0)
            else:
                layers[0].forward = self._gemma_stream(layers[0], layers[0].forward, 0, None)
            return
        for i, layer in enumerate(layers):
            mixer = layer.self_attn if self.kinds[i] != "gdn" else layer.linear_attn
            mixer.forward = self._out_tap(mixer.forward, "mixer", i)
            layer.mlp.forward = self._out_tap(layer.mlp.forward, "mlp", i)
            if self.engine.kind == "qwen":
                layer.input_layernorm.apply = self._qwen_stream(layer.input_layernorm.apply, i)
            else:
                layer.forward = self._gemma_stream(layer, layer.forward, i, model.norm.weight if i == last else None)
        if self.engine.kind == "qwen":  # the final norm's sum: the last MLP output and the post-attention residual
            end = layers[last]
            post, mlp = end.post_attention_layernorm.apply, end.mlp.forward
            res: list[Any] = [None]

            def post_apply(*a: Any) -> Any:
                h, res[0] = post(*a)
                return h, res[0]

            def mlp_end(*a: Any) -> Any:
                m = mlp(*a)
                if self.sel is not None:
                    self._put(model.norm.forward_add(m, res[0])[1], "stream", last + 1)
                return m

            end.post_attention_layernorm.apply, end.mlp.forward = post_apply, mlp_end

    def _qwen_stream(self, apply: Callable[..., Any], i: int) -> Callable[..., Any]:
        def tapped(*a: Any) -> Any:
            h, res = apply(*a)  # res: the stream entering layer i (x + residual, rounded; layer 0: x)
            self._put(res, "stream", i)
            return h, res

        return tapped

    def _gemma_stream(self, layer: Any, f: Callable[..., Any], i: int, norm: Any) -> Callable[..., Any]:
        from llm_mini_infer.kernels import gemma_ops as gops

        def tapped(x: Any, residual: Any, ctx: Any) -> Any:
            self._put(residual, "stream", i)
            m, mid = f(x, residual, ctx)
            if norm is not None and self.sel is not None:  # the last sandwich's residual, as the model loop forms it
                r, _ = gops.sandwich(m, mid, layer.post_feedforward_layernorm.weight, norm, layer.eps,
                                     scalar=layer.layer_scalar)
                self._put(r, "stream", i + 1)
            return m, mid

        return tapped

    # -- eager steps: kernels in situ ----------------------------------------------------------------------------------

    def _wrap_core(self, core_layers: Sequence[int]) -> None:
        """`--core-layers`: Qwen's GDN prefill (`GDN.prefill_rows`, the prefill kernel's call) and full attention (the
        target's `attn.run`), Gemma 4's full attention (`attn_f.run`), on the chosen model layers."""
        r, layers = self.r, self.r.model.layers
        for i in core_layers:
            if not 0 <= i < len(layers):
                raise ValueError(f"core layer {i}: the model has {len(layers)} layers")
            if self.kinds[i] == "sliding":
                raise ValueError(f"core layer {i}: a sliding layer (Gemma 4's core captures are its full layers')")
        gdn = {layers[i].linear_attn.index: i for i in core_layers if self.kinds[i] == "gdn"}
        full = {i for i in core_layers if self.kinds[i] == "full"}
        if gdn:
            self._wrap_gdn(gdn)
        if full and self.engine.kind == "qwen":
            idx = {layers[i].self_attn.index: i for i in full}
            run, pools = r.attn.run, r.pools

            def qwen_run(meta: Any, index: int, q: Any, out: Any) -> Any:
                res = run(meta, index, q, out)
                i = idx.get(index)
                if i is not None and self.sel is not None:
                    js = self.sel[0]
                    page, off = meta.kv_page.index_select(0, js), meta.kv_off.index_select(0, js)
                    kv = pools.kv[index]
                    self._put_attn(i, {"q": q.index_select(0, js), "k": kv[page, 0, off], "v": kv[page, 1, off],
                                       "o": out.index_select(0, js)})
                return res

            r.attn.run = qwen_run
        elif full:
            from llm_mini_infer.kernels.gemma_ops import kv_read

            mods = {id(layers[i].self_attn): i for i in full}
            run, pools = r.attn_f.run, r.pools

            def gemma_run(meta: Any, layer: Any, q: Any, out: Any) -> Any:
                res = run(meta, layer, q, out)
                i = mods.get(id(layer))  # the target's layers only (the assistant's are its own modules)
                if i is not None and self.sel is not None:
                    js = self.sel[0]
                    page, off = meta.f_page.index_select(0, js), meta.f_off.index_select(0, js)
                    kv = pools.fkv[layer.index]
                    planes = {"v": kv[page, off]} if layer.k_eq_v else {"k": kv[page, 0, off], "v": kv[page, 1, off]}
                    planes = {n: kv_read(x, q.dtype) for n, x in planes.items()}  # an FP8 pool's, dequantized
                    self._put_attn(i, {"q": q.index_select(0, js), **planes, "o": out.index_select(0, js)})
                return res

            r.attn_f.run = gemma_run

    def _put_attn(self, i: int, parts: dict[str, Any]) -> None:
        rows = {k: v.cpu() for k, v in parts.items()}
        for rid, ks, ps in self.sel[1]:
            self.reqs[rid].put_attn(i, ps, {k: v.index_select(0, ks) for k, v in rows.items()})

    def _wrap_gdn(self, layers: dict[int, int]) -> None:
        """The prefill kernel's call (`GDN.prefill`: q, k, v, alpha, beta, the layer's state pool, the rows' slots, the
        step's meta) on the chosen GDN layers, its rows from reference inputs kept with its output and their initial
        states."""
        g = self.r.gdn
        rows_of, prefill = g.prefill_rows, g.prefill

        def prefill_rows(meta: Any, layer: Any, x: Any, a: Any, b: Any) -> Any:
            i = layers.get(layer.index)
            if i is None or self.sel is None:
                return rows_of(meta, layer, x, a, b)
            tok0 = meta.num_tokens - x.shape[0]  # the step's first prefill token

            def kernel(q: Any, k: Any, v: Any, alpha: Any, beta: Any, pool: Any, slots: Any, m: Any) -> Any:
                init0 = pool[slots]  # a copy, before the call writes the final states over them
                o = prefill(q, k, v, alpha, beta, pool, slots, m)
                self._put_gdn(i, tok0, m.pf_cu_host, dict(q=q, k=k, v=v, alpha=alpha, beta=beta, o=o), init0)
                return o

            g.prefill = kernel
            try:
                return rows_of(meta, layer, x, a, b)
            finally:
                g.prefill = prefill

        g.prefill_rows = prefill_rows

    def _put_gdn(self, i: int, tok0: int, cu: np.ndarray, parts: dict[str, Any], init: Any) -> None:
        for r in range(len(cu) - 1):
            a, b = int(cu[r]), int(cu[r + 1])
            hits = [self.vmap.get(tok0 + j) for j in range(a, b)]
            if not hits or None in hits or len({rid for rid, _ in hits}) > 1:
                continue  # a row with an input off the reference (never under forcing: explicit tokens)
            rid, p0 = hits[0]
            self.reqs[rid].gdn.setdefault(i, []).append(
                (p0, b - a, {k: v[a:b].cpu() for k, v in parts.items()}, init[r].cpu()))


def _groups(pairs: list[tuple[int, int]]) -> list[tuple[int, Any, Any]]:
    """(rid, position) per row -> per rid: (rid, its rows' indices, their positions), int64 CPU tensors."""
    import torch

    by: dict[int, tuple[list[int], list[int]]] = {}
    for k, (rid, p) in enumerate(pairs):
        ks, ps = by.setdefault(rid, ([], []))
        ks.append(k)
        ps.append(p)
    return [(rid, torch.tensor(ks), torch.tensor(ps)) for rid, (ks, ps) in by.items()]


def accept_summary(accept: list[tuple[int, int]], k: int) -> dict[str, Any]:
    a = np.asarray([n for _, n in accept], np.int64)
    if not len(a):
        return {"verify_steps": 0, "accepted": 0, "tokens_per_verify": None, "per_pos": []}
    return {"verify_steps": len(a), "accepted": int(a.sum()), "tokens_per_verify": float(1 + a.mean()),
            "per_pos": [float((a > j).mean()) for j in range(k)]}


# -- the KV fake-quant -------------------------------------------------------------------------------------------------


def e4m3_round(x: Any, scale: float = 1.0) -> Any:
    """x stored as float8_e4m3fn at `scale` and read back in x's dtype: clamp(x / scale, ±448) (PTX's `.satfinite`: an
    overflow or an infinity saturates, a NaN stays NaN), rounded to nearest even, times `scale`. Every E4M3 value is a
    BF16 value, so with a power-of-two scale the read is exact: what an FP8 pool dequantized into BF16 holds."""
    import torch

    y = x.float() if scale == 1.0 else x.float() / scale
    y = y.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
    return (y if scale == 1.0 else y * scale).to(x.dtype)


def pow2_scale(amax: float) -> float:
    """The smallest power of two s >= 1 with amax / s <= 448 (1.0 for a NaN or an infinity)."""
    return 2.0 ** max(0, math.ceil(math.log2(amax / E4M3_MAX))) if amax > E4M3_MAX and math.isfinite(amax) else 1.0


def load_kv_scales(path: str | Path) -> dict[tuple[str, int], tuple[float, float]]:
    """`--kv-scales`: a JSON object {"<kind>:<pool index>": [K's scale, V's scale]} (kind "full" or "sliding"), or a
    forced run's run.json, whose `kv_fake_quant.pow2_scales` is one (the scales its largest values ask for)."""
    d = json.loads(Path(path).read_text())
    if "kv_fake_quant" in d:
        d = (d["kv_fake_quant"] or {}).get("pow2_scales")
        if d is None:
            raise ValueError(f"{path}: a forced run without --kv-dtype, so no KV scales")
    out = {}
    for key, ss in d.items():
        kind, _, i = key.partition(":")
        if kind not in ("full", "sliding") or not i.isdigit() or len(ss) != 2:
            raise ValueError(f"{path}: KV scales are {{\"full:3\": [k, v], ...}}, not {key!r}: {ss!r}")
        out[(kind, int(i))] = (float(ss[0]), float(ss[1]))
    return out


class KvFakeQuant:
    """`--kv-dtype`: the KV an FP8 pool would hold, in today's BF16 pools. Each layer's KV write goes through one of two
    context methods (`Gemma4Context.qkv_store`, Qwen's `ForwardContext.qk_rope_store`: the store ops' only callers);
    wrapped here, each rounds the step's written slots in place (`e4m3_round`) right after the store, before that
    layer's attention reads them, so a step's own new keys are rounded too. Graph capture runs the Python once: the
    rounding is in every graph. `fp8`: Gemma 4's full layers (its one stored plane with `attention_k_eq_v`, else K and
    V) and Qwen's every attention layer, the MTP layer included (the pool's last; K after its norm and RoPE, V);
    `fp8-all`: Gemma 4's sliding layers too. The drafter reads the rounded KV like the target, and the precise prefix
    and a hit's recomputed KV write through the same methods. Counters per layer and plane stay on the device (no host
    sync inside a graph): the values real tokens wrote (padding rows write the null page, 0), those beyond 448 × the
    scale (saturated by the clamp) and the largest magnitude. `scales`: (kind, pool index) -> (K's, V's), each a power
    of two (default 1.0, the engines' default without checkpoint scales; neither checkpoint ships any). Its temporaries
    count in the memory profile, so an arm's pools can hold a few pages fewer than its BF16 twin's (`--num-pages` pins
    them)."""

    SLOTS = 256  # (kind, layer) pairs counted

    def __init__(self, dtype: str, device: str, scales: dict[tuple[str, int], tuple[float, float]] | None = None):
        import torch

        if dtype not in KV_DTYPES:
            raise ValueError(f"KV dtype {dtype!r}: one of {', '.join(KV_DTYPES)}")
        for key, ss in (scales or {}).items():
            if not all(s > 0 and math.frexp(s)[0] == 0.5 for s in ss):
                raise ValueError(f"KV scales {ss} of {key}: powers of two (their dequantization is exact)")
        self.dtype, self.scales = dtype, dict(scales or {})
        self.slot: dict[tuple[str, int], int] = {}
        self.values = torch.zeros((self.SLOTS, 2), dtype=torch.int64, device=device)
        self.saturated = torch.zeros_like(self.values)
        self.amax = torch.zeros((self.SLOTS, 2), dtype=torch.float32, device=device)
        self._undo: list[tuple[Any, str, Any]] = []

    @property
    def scaled(self) -> bool:
        return any(s != 1.0 for ss in self.scales.values() for s in ss)

    def settings(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "format": "float8_e4m3fn", "clamp": E4M3_MAX,
                "layers": "full and sliding" if self.dtype == "fp8-all" else "full",
                "scales": {f"{k}:{i}": list(ss) for (k, i), ss in sorted(self.scales.items())} or 1.0}

    def install(self) -> None:
        """The wrappers, before the engine is built (its memory profile and graph capture store KV)."""
        from llm_mini_infer.models.gemma4.backend import SLIDING, Gemma4Context
        from llm_mini_infer.models.qwen3_5.backend import ForwardContext

        gemma, qwen = Gemma4Context.qkv_store, ForwardContext.qk_rope_store
        every = self.dtype == "fp8-all"

        def gemma_store(ctx: Any, layer: Any, qkv: Any) -> Any:
            q = gemma(ctx, layer, qkv)
            sliding = layer.kind == SLIDING
            if every or not sliding:
                m, p = ctx.meta, ctx.pools
                kv = p.wkv[layer.index] if sliding else p.fkv[layer.index]
                planes = {1: kv} if kv.dim() == 4 else {0: kv[:, 0], 1: kv[:, 1]}  # k_eq_v: V alone
                self.round("sliding" if sliding else "full", layer.index, planes,
                           m.w_page if sliding else m.f_page, m.w_off if sliding else m.f_off)
            return q

        def qwen_store(ctx: Any, layer: Any, qkv: Any) -> Any:
            q = qwen(ctx, layer, qkv)
            kv = ctx.pools.kv[layer.index]
            self.round("full", layer.index, {0: kv[:, 0], 1: kv[:, 1]}, ctx.meta.kv_page, ctx.meta.kv_off)
            return q

        self._undo = [(Gemma4Context, "qkv_store", gemma), (ForwardContext, "qk_rope_store", qwen)]
        Gemma4Context.qkv_store, ForwardContext.qk_rope_store = gemma_store, qwen_store

    def uninstall(self) -> None:
        for cls, name, f in self._undo:
            setattr(cls, name, f)
        self._undo = []

    def round(self, kind: str, index: int, planes: dict[int, Any], page: Any, off: Any) -> None:
        """Rounds `planes` (0: K, 1: V; [pages, page_size, heads, dim] views) at the step's (`page`, `off`) slots."""
        import torch

        if not page.numel():
            return
        slot = self.slot.setdefault((kind, index), len(self.slot))
        if slot >= self.SLOTS:
            raise RuntimeError(f"more than {self.SLOTS} KV layers")
        real = (page != 0)[:, None, None]
        scales = self.scales.get((kind, index), (1.0, 1.0))
        if any(plane.dtype == torch.uint8 for plane in planes.values()):
            raise ValueError("the KV fake-quant rounds a BF16 pool: this one is FP8 already (cache.kv_cache_dtype fp8)")
        for j, plane in planes.items():
            x = plane[page, off]
            a = torch.where(real, x.abs().float(), 0.0)
            self.values[slot, j] += real.sum() * x[0].numel()
            self.saturated[slot, j] += (a > E4M3_MAX * scales[j]).sum()
            self.amax[slot, j] = torch.maximum(self.amax[slot, j], a.amax())
            plane[page, off] = e4m3_round(x, scales[j])

    def reset(self) -> None:
        """Zeroes the counters in place (a captured graph holds their addresses)."""
        for t in (self.values, self.saturated, self.amax):
            t.zero_()

    def report(self) -> dict[str, Any]:
        """The counters by layer (`kind:index`, K and V; a plane never written has 0 values), their totals, and the
        power-of-two scales (>= 1) that would have kept every value within 448 (`--kv-scales` takes them)."""
        vals, sat, amax = self.values.tolist(), self.saturated.tolist(), self.amax.tolist()
        layers = {f"{k}:{i}": {"values": vals[s], "saturated": sat[s], "amax": amax[s]}
                  for (k, i), s in sorted(self.slot.items())}
        return {**self.settings(), "layers": layers,
                "values": sum(sum(e["values"]) for e in layers.values()),
                "saturated": sum(sum(e["saturated"]) for e in layers.values()),
                "amax": max((max(e["amax"]) for e in layers.values()), default=0.0),
                "pow2_scales": {key: [pow2_scale(a) for a in e["amax"]] for key, e in layers.items()}}


# -- references --------------------------------------------------------------------------------------------------------


def make_refs(model: str | Path, requests: Sequence[dict[str, Any]], *, assistant: str | Path | None = None,
              grammars: dict[str, str] | None = None, sets: dict[str, Any] | None = None,
              max_tokens: int = MAX_TOKENS, switch: str = "on", concurrency: int = 1,
              options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Greedy references (module docstring): `requests` as `build_requests` gives them (rid, workload, index, parts,
    grammar, forced), each request's grammar its text in `grammars` (by name; "" none), through the engine of arm
    `switch` with the settings `sets` (`--set`). Returns the references (refs.json's content); `options`: what built the
    requests, recorded."""
    from llm_mini_infer.engine.messages import OPENAI_FINISH

    model_dir = resolve(model)
    asst = resolve(assistant) if assistant else None
    cfg = engine_config(model_dir, asst, switch, sets)
    texts = grammars or {}
    unknown = sorted({q["grammar"] for q in requests if q["grammar"] and q["grammar"] not in texts})
    if unknown:
        raise ValueError(f"no grammar text for {', '.join(unknown)}")
    g = None
    if (model_dir / "tokenizer.json").exists():  # structured output on, as the server's with a tokenizer
        g = _grammars(model_dir)
    elif any(q["grammar"] for q in requests):
        raise ValueError(f"{model_dir} has no tokenizer.json: its requests can have no grammar")
    eng = Engine(cfg, grammars=g, requests=requests, sets=dict(sets or {}))
    try:
        by = {q["rid"]: q for q in requests}
        prompts = {rid: eng.expand(q["parts"]) for rid, q in by.items()}
        max_len = eng.settings["max_model_len"]  # a forced run asks the answer's length + 2
        long = sorted(rid for rid, (ids, _) in prompts.items() if len(ids) + max_tokens + 2 > max_len)
        if long:
            raise ValueError(f"requests {long}: the prompt and {max_tokens} + 2 answer tokens pass max_model_len "
                             f"{max_len} (raise model.max_model_len: 65,536 for --input-tokens 32768)")
        t0 = time.perf_counter()

        def add(rid: int) -> None:
            eng.add(rid, *prompts[rid], max_tokens=max_tokens, grammar=texts.get(by[rid]["grammar"], ""))

        eng.drive(list(by), add, concurrency,
                  lambda rid: log.info("reference %d: %d tokens", rid, len(eng.out[rid])))
        out = []
        for rid, q in by.items():
            ans = eng.out[rid]
            if ans and ans[-1] in eng.eos:
                ans = ans[:-1]
            ids, images = prompts[rid]
            out.append({**q, "prompt": ids, "prompt_len": len(ids),
                        "images": [[ref.offset, ref.tokens] for ref in images], "answer": ans,
                        "finish": OPENAI_FINISH.get(eng.finish.get(rid, 0), "none")})
        return {"model": eng.kind, "model_name": str(model), "model_dir": str(model_dir),
                "assistant_name": str(assistant) if assistant else None, "assistant_dir": str(asst) if asst else None,
                "options": {**(options or {}), "soft_tokens": cfg.images.max_soft_tokens, **pixels(cfg),
                            "max_tokens": max_tokens},
                "settings": eng.settings, "counters": eng.counters(), "grammars": texts, "requests": out,
                "timings": {"load_s": round(eng.load_s, 2), "run_s": round(time.perf_counter() - t0, 2)}}
    finally:
        eng.close()


# -- forced runs -------------------------------------------------------------------------------------------------------


def run_arm(refs: dict[str, Any] | str | Path, *, switch: str, sets: dict[str, Any] | None = None,
            taps: bool = False, embeds: bool = False, core_layers: Sequence[int] = (), concurrency: int = 1,
            rids: Sequence[int] | None = None, out: str | Path | None = None,
            model: str | Path | None = None, assistant: str | Path | None = None,
            hid_out: bool | None = None, kv_dtype: str | None = None,
            kv_scales: dict[tuple[str, int], tuple[float, float]] | None = None) -> dict[str, Any]:
    """One arm's forced run of the references (`refs`: refs.json's content or its path; module docstring): its captures
    to `<out>/<arm>/r<rid>.pt` and `<out>/<arm>/run.json` (`out` default: the references' folder). `sets`: the engine's
    settings (`--set`; `model.max_model_len` the references' unless set, `dev.speculative.draft_vocab` 0: the whole
    head), always with free drafts (no draft universe, no draft overrides) and the references' image budget. `taps`,
    `embeds` (the taps' stream[0] alone) and `core_layers` (which needs `taps`) run with graphs off
    (`dev.runner.cuda.graphs` false). `model`, `assistant`:
    other folders of the same checkpoints. `hid_out`: where the final states
    come from (`Recorder`; None: `hid_out` with graphs, the forward's output eagerly). `kv_dtype`, `kv_scales`: the KV
    fake-quant (`KvFakeQuant`), its counters in run.json's `kv_fake_quant`. Returns run.json's content; raises after
    writing it when an output is not its reference."""
    import torch

    from llm_mini_infer.grammar.engine import Grammars

    src = None
    if not isinstance(refs, dict):
        src = Path(refs)
        refs = json.loads(src.read_text())
    if core_layers and not taps:
        raise ValueError("core layers need taps (--taps): their captures live in the taps (taps.core)")
    if taps and embeds:
        raise ValueError("taps or embeds: the embeddings are the taps' stream[0]")
    model_dir = resolve(model) if model else Path(refs["model_dir"])
    asst = resolve(assistant) if assistant else Path(refs["assistant_dir"]) if refs.get("assistant_dir") else None
    if kv_dtype == "fp8-all" and model_kind(model_dir) != "gemma":
        raise ValueError("--kv-dtype fp8-all adds Gemma 4's sliding layers: fp8 rounds every layer of this model")
    opt = refs.get("options", {})  # the references' image budget: their prompts' spans
    budget: dict[str, Any] = {}
    if opt.get("soft_tokens") is not None:
        budget["images.max_soft_tokens"] = opt["soft_tokens"]
    for k in ("min_pixels", "max_pixels"):
        if opt.get(k) is not None:
            budget[f"images.{k}"] = opt[k]
    cfg = engine_config(model_dir, asst, switch, sets,
                        defaults={"model.max_model_len": refs.get("settings", {}).get("max_model_len", MAX_LEN),
                                  "dev.speculative.draft_vocab": 0},
                        fixed={"dev.speculative.draft_universe": False, "dev.speculative.draft_overrides": False,
                               **budget})
    graphs = bool(cfg.dev.runner.cuda.graphs)
    if (taps or embeds) and graphs:
        raise ValueError("taps, embeds and core layers need eager steps: --set dev.runner.cuda.graphs=false")
    if kv_dtype is not None and cfg.cache.kv_cache_dtype != "auto":
        raise ValueError("--kv-dtype rounds a BF16 pool's KV as an FP8 pool would hold it; with cache.kv_cache_dtype "
                         "fp8 the pool is FP8 already")
    want = set(rids) if rids is not None else None
    reqs = [q for q in refs["requests"] if want is None or q["rid"] in want]
    if want is not None and want - {q["rid"] for q in reqs}:
        raise ValueError(f"no reference for rids {sorted(want - {q['rid'] for q in reqs})}")
    kvq = KvFakeQuant(kv_dtype, cfg.dev.runner.cuda.device, kv_scales) if kv_dtype is not None else None
    arm = arm_name(switch, cfg.cache.enable_prefix_caching, graphs, kv_dtype, kvq is not None and kvq.scaled,
                   cfg.cache.kv_cache_dtype)
    folder = Path(out) if out else src.parent if src else results_dir("forced")
    (folder / arm).mkdir(parents=True, exist_ok=True)
    _, eos = grammar_eos(model_dir)
    answers = {q["rid"]: [int(t) for t in q["answer"]] for q in reqs}
    forced = Grammars(ForcedEach(vocab_size(model_dir), eos, answers, {q["rid"]: int(q["forced"]) for q in reqs}))
    if kvq is not None:
        kvq.install()
    try:
        eng = Engine(cfg, grammars=forced, requests=reqs, sets=dict(sets or {}))
    except BaseException:
        if kvq is not None:
            kvq.uninstall()
        raise
    early = taps or embeds  # captures with taps go to disk as their requests finish
    k = cfg.speculative.num_speculative_tokens
    summary: dict[str, Any] = {}
    try:
        if kvq is not None:
            kvq.reset()  # the memory profile and graph capture stored KV too
        by = {q["rid"]: q for q in reqs}
        prompts = {rid: eng.expand(q["parts"]) for rid, q in by.items()}
        for rid, (ids, _) in prompts.items():
            if ids != by[rid]["prompt"]:
                raise ValueError(f"request {rid}: its prompt rebuilds differently from the references' (another "
                                 "checkpoint, tokenizer or image budget?)")

        conf = {**eng.settings, "arm": arm, "refs": str(src.resolve()) if src else None, "taps": taps,
                "embeds": embeds,
                "core_layers": list(core_layers),
                "concurrency": concurrency, "teacher_forced": True,
                "kv_fake_quant": kvq.settings() if kvq is not None else None}

        def save(rid: int, q: Request) -> None:
            ids, images = prompts[rid]
            cap = capture(eng, q, arm, conf, ids, images, forced=int(by[rid]["forced"]),
                          kinds=rec.kinds if taps or embeds else None, final=not early, embeds=embeds)
            torch.save(cap, folder / arm / f"r{rid}.pt")
            adm = eng.admits.get(rid, [])
            summary[rid] = {"rid": rid, "workload": by[rid]["workload"], "index": by[rid]["index"],
                            "prefix": by[rid].get("prefix", 0), "item": by[rid].get("item", by[rid]["index"]),
                            "prompt_len": len(ids), "answer_len": len(answers[rid]), "cached": eng.cached.get(rid, 0),
                            "from": adm[0]["from"] if adm else None, "refine": adm[0]["refine"] if adm else 0,
                            "admits": adm,
                            "hvalid": int(q.hvalid.sum()) if q.hvalid is not None else 0,
                            "tvalid": int(q.tvalid.sum()) if q.tvalid is not None else None,
                            **accept_summary(q.accept, k)}

        rec = Recorder(eng, {rid: ids + answers[rid] for rid, (ids, _) in prompts.items()}, taps=taps,
                       embeds=embeds, core_layers=core_layers, on_ready=save if early else None, hid_out=hid_out)
        t0 = time.perf_counter()

        def add(rid: int) -> None:
            eng.add(rid, *prompts[rid], max_tokens=len(answers[rid]) + 2, grammar=f"forced:{rid}")

        def finished(rid: int) -> None:
            rec.finished(rid)
            rec.drain()
            n = accept_summary(rec.reqs[rid].accept, k)
            log.info("%s: request %d finished, %d verify steps, %s tokens a step (%.0f s)", arm, rid,
                     n["verify_steps"], f"{n['tokens_per_verify']:.3f}" if n["tokens_per_verify"] else "-",
                     time.perf_counter() - t0)

        eng.drive([q["rid"] for q in reqs], add, concurrency, finished)
        rec.drain(final=True)
        run_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        for rid, q in rec.reqs.items():
            if not q.saved:
                save(rid, q)
        wrong = sorted(rid for rid in by if eng.out[rid][:len(answers[rid])] != answers[rid])
        res = {"model": eng.kind, "model_dir": str(model_dir), "assistant_dir": str(asst) if asst else None,
               "arm": arm, "settings": conf, "counters": eng.counters(),
               "kv_fake_quant": kvq.report() if kvq is not None else None,
               "requests": [summary[rid] for rid in sorted(summary)], "wrong": wrong,
               "timings": {"load_s": round(eng.load_s, 2), "run_s": round(run_s, 2),
                           "save_s": round(time.perf_counter() - t1, 2)}}
        (folder / arm / "run.json").write_text(json.dumps(res, indent=1, default=str))
        if wrong or res["counters"]["grammar_errors"]:
            raise RuntimeError(f"{arm}: outputs off their references for rids {wrong}, "
                               f"{res['counters']['grammar_errors']} grammar errors")
        return res
    finally:
        try:
            eng.close()
        finally:
            if kvq is not None:
                kvq.uninstall()


def capture(eng: Engine, q: Request, arm: str, conf: dict[str, Any], ids: list[int], images: list[Any], *,
            forced: int, kinds: list[str] | None, final: bool, embeds: bool = False) -> dict[str, Any]:
    """A request's capture (module docstring); `embeds`: its taps hold stream[0] alone."""
    import torch

    from llm_mini_infer.vision.family import ImageSize, Span

    r, n = eng.runner, len(q.true)
    rope = None
    if eng.kind == "qwen" and images:
        spans = [Span(ref.offset, ImageSize(ref.height, ref.width, (ref.grid_t, ref.grid_h, ref.grid_w), ref.tokens))
                 for ref in images]
        got = eng.fam.positions(n, spans)[0]
        rope = torch.from_numpy(np.asarray(got, np.int64)) if got is not None else None
    hidden = q.hidden if q.hidden is not None else torch.zeros((n, r.cfg.hidden_size), dtype=r.dtype)
    hvalid = q.hvalid if q.hvalid is not None else np.zeros(n, bool)
    counters = eng.counters()
    counters["final"] = final and counters["final"]
    cap: dict[str, Any] = {
        "model": eng.kind, "model_dir": str(eng.model_dir),
        "assistant_dir": str(eng.assistant) if eng.assistant else None, "arm": arm, "settings": conf,
        "tokens": torch.from_numpy(q.true.copy()), "prompt_len": len(ids), "forced": forced,
        "images": [(ref.offset, ref.tokens) for ref in images], "rope": rope, "hidden": hidden,
        "hvalid": torch.from_numpy(hvalid), "accept": torch.tensor([a for _, a in q.accept], dtype=torch.int64),
        "accept_pos": torch.tensor([p for p, _ in q.accept], dtype=torch.int64), "counters": counters}
    if kinds is not None:
        taps = q.taps or {}
        if not taps:  # no step of it ran eagerly with a reference input (never: its prompt is the reference's)
            d, L = r.cfg.hidden_size, 0 if embeds else len(kinds)
            taps = {"stream": torch.zeros((L + 1, n, d), dtype=r.dtype),
                    "mixer": torch.zeros((L, n, d), dtype=r.dtype), "mlp": torch.zeros((L, n, d), dtype=r.dtype)}
        core: dict[int, dict[str, Any]] = {}
        for i, rows in q.gdn.items():
            rows = sorted(rows, key=lambda row: row[0])
            core[i] = {k: torch.cat([row[2][k] for row in rows]) for k in rows[0][2]}
            core[i].update(init=torch.stack([row[3] for row in rows]), rows=[(p0, m) for p0, m, _, _ in rows])
        core.update(q.attn)
        tvalid = q.tvalid if q.tvalid is not None else np.zeros(n, bool)
        cap["taps"] = {"kinds": kinds, **taps, "tvalid": torch.from_numpy(tvalid), "core": core}
    return cap


# -- reports -----------------------------------------------------------------------------------------------------------


def table(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
    """Markdown (`md`): `cols` (key, header) of each row."""
    return md([h for _, h in cols], [[r.get(k) for k, _ in cols] for r in rows])


def refs_table(refs: dict[str, Any]) -> str:
    rows = [{**q, "n_images": len(q["images"]), "answer_len": len(q["answer"])} for q in refs["requests"]]
    return table(rows, [("rid", "rid"), ("workload", "workload"), ("index", "index"), ("prompt_len", "prompt"),
                        ("n_images", "images"), ("forced", "forced"), ("answer_len", "answer"), ("finish", "finish")])


def run_tables(res: dict[str, Any]) -> str:
    c = res["counters"]
    a = c["attention"]
    head = {"arm": res["arm"], "requests": len(res["requests"]),
            "tokens": sum(q["answer_len"] for q in res["requests"]), "drafts": c["spec_drafts"],
            "tpv": c["tokens_per_verify"], "per_pos": c["accept_per_pos"], "steps": c["steps"],
            "modes": " ".join(f"{k} {v}" for k, v in sorted(c["modes"].items())),
            "plans": f"{a['replans']}/{a['kept']}/{a['unsplit']}", "forced": c["forced_tokens"],
            "hits": c["prefix_hits"], "refines": c["refines"], "precise_hits": c.get("precise_hits")}
    top = table([head], [("arm", "arm"), ("requests", "requests"), ("tokens", "answer tokens"),
                         ("drafts", "verify steps"), ("tpv", "tokens / verify"), ("per_pos", "accepted by position"),
                         ("steps", "steps"), ("modes", "bodies"), ("plans", "replans/kept/unsplit"),
                         ("forced", "forced tokens"), ("hits", "cache hits"), ("refines", "refines"),
                         ("precise_hits", "precise hits")])
    per = table(res["requests"], [("rid", "rid"), ("workload", "workload"), ("index", "index"),
                                  ("prefix", "prefix"), ("prompt_len", "prompt"), ("cached", "cached"),
                                  ("from", "from"), ("refine", "refine"), ("answer_len", "answer"),
                                  ("verify_steps", "verify"), ("tokens_per_verify", "tokens / verify"),
                                  ("per_pos", "by position"), ("hvalid", "states"), ("tvalid", "taps")])
    kv = res.get("kv_fake_quant")
    if not kv:
        return f"{top}\n\n{per}"
    rows = [{"layer": key, "values": e["values"], "saturated": e["saturated"], "amax": [round(a, 2) for a in e["amax"]],
             "scales": kv["pow2_scales"][key]} for key, e in kv["layers"].items()]
    lay = table(rows, [("layer", "KV layer"), ("values", "values K V"), ("saturated", "saturated K V"),
                       ("amax", "max |x| K V"), ("scales", "power-of-two scales")])
    return f"{top}\n\n{per}\n\n{kv['dtype']} KV, {kv['saturated']} of {kv['values']} values saturated:\n\n{lay}"


# -- the command line --------------------------------------------------------------------------------------------------


def _engine_args(p: argparse.ArgumentParser, run: bool = False) -> None:
    g = p.add_argument_group("the engine (the module docstring's)")
    g.add_argument("--assistant", default=None, help="Gemma 4's assistant: a folder or a repo id")
    own = {**DEFAULTS, "model.max_model_len": "the references'", "dev.speculative.draft_vocab": 0} if run else DEFAULTS
    g.add_argument("--set", action="append", default=[], metavar="GROUP.KEY=VALUE",
                   help="a setting, as `llm-mini-infer serve --set` takes it (repeatable), over the script's defaults: "
                        + ", ".join(f"{k}={v}" for k, v in own.items()) + "; e.g. dev.runner.cuda.device=cpu, "
                        "cache.enable_prefix_caching=true, runner.cuda.fp8_cold_prefill=fp8, "
                        "dev.runner.cuda.graphs=false, cache.kv_cache_dtype=fp8")
    g.add_argument("--concurrency", type=int, default=1, help="requests in flight (a closed loop)")


def _sets(p: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    from llm_mini_infer.config import parse_override

    try:
        return dict(parse_override(o) for o in args.set)
    except ValueError as exc:
        p.error(str(exc))


def cmd_refs(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    sets = _sets(p, args)
    workloads = [w for w in args.workload.split(",") if w]
    indices = parse_ids(args.indices)
    model_dir = resolve(args.model)
    asst = resolve(args.assistant) if args.assistant else None
    im = engine_config(model_dir, asst, args.arm, sets).images  # the image budget the engine takes
    lengths = parse_ids(args.prefix_tokens)
    reqs, grammars = build_requests(model_dir, workloads, indices, soft_tokens=im.max_soft_tokens,
                                    input_tokens=args.input_tokens, seed=args.seed, min_pixels=im.min_pixels,
                                    max_pixels=im.max_pixels, per_prefix=args.per_prefix, prefix_tokens=lengths)
    refs = make_refs(args.model, reqs, assistant=args.assistant, grammars=grammars, sets=sets,
                     max_tokens=args.max_tokens, switch=args.arm, concurrency=args.concurrency,
                     options={"workloads": workloads, "indices": indices, "input_tokens": args.input_tokens,
                              "seed": args.seed, "per_prefix": args.per_prefix, "prefix_tokens": lengths})
    out = args.out or results_dir("forced")
    out.mkdir(parents=True, exist_ok=True)
    (out / "refs.json").write_text(json.dumps(refs, indent=1, default=str))
    print(refs_table(refs), flush=True)
    log.info("wrote %s", out / "refs.json")


def cmd_run(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.kv_scales is not None and args.kv_dtype is None:
        raise SystemExit("--kv-scales needs --kv-dtype")
    res = run_arm(args.refs, switch=args.arm, sets=_sets(p, args), taps=args.taps, embeds=args.embeds,
                  core_layers=parse_ids(args.core_layers), concurrency=args.concurrency,
                  rids=parse_ids(args.rids) if args.rids else None, out=args.out, model=args.model,
                  assistant=args.assistant, kv_dtype=args.kv_dtype,
                  kv_scales=load_kv_scales(args.kv_scales) if args.kv_scales else None)
    print(run_tables(res), flush=True)


def same(a: str | Path, b: str | Path, *, common: bool = False, accept: bool = True,
         head: Callable[[Any], Any] | None = None) -> list[dict[str, Any]]:
    """Two arms' forced runs request by request (the module docstring, bit for bit): for each `r<rid>.pt` in either
    folder, whether it is in both (`missing`: the folder without it), whether the tokens, the positions with a hidden
    state (`hvalid`), the hidden states there and the acceptance at every verify step (its drafts accepted and their
    positions) are the same, and where the hidden states differ, the rows and the largest difference. `ok`: all of
    them (the acceptance only with `accept`), over at least one position.

    `common`: the hidden states at the positions both runs computed (a run that resumed a prefix from the cache has
    none of its own there; the positions after it attend to the cached prefix, so they show what it holds), the
    positions each run alone computed counted apart (`only_a`, `only_b`), and every answer position either computed
    required in both. `head`: hidden states [M, D] -> each row's greedy token (`numerics_fp32`'s fp32 head, `--head`),
    run on the rows that differ: how many of them change the argmax (`argmax`)."""
    import torch

    def runs(folder: str | Path) -> dict[int, Path]:
        return {int(m[1]): f for f in Path(folder).glob("r*.pt") if (m := re.fullmatch(r"r(\d+)\.pt", f.name))}

    fa, fb = runs(a), runs(b)
    out = []
    for rid in sorted(fa.keys() | fb.keys()):
        if rid not in fa or rid not in fb:
            out.append({"rid": rid, "missing": str(b if rid in fa else a), "ok": False})
            continue
        ca, cb = (torch.load(f, map_location="cpu", weights_only=True) for f in (fa[rid], fb[rid]))
        tokens = torch.equal(ca["tokens"], cb["tokens"])
        va, vb = ca["hvalid"].bool(), cb["hvalid"].bool()
        only_a = only_b = 0
        if common and tokens:
            v = va & vb
            only_a, only_b = int((va & ~vb).sum()), int((vb & ~va).sum())
            ans = torch.arange(len(v)) >= int(ca["prompt_len"])
            masks = bool(v.any()) and torch.equal(va & ans, vb & ans)
        else:
            masks = tokens and torch.equal(va, vb)
            v = va
        if not masks:
            v = torch.zeros(0, dtype=torch.bool)
        ha, hb = (ca["hidden"][v], cb["hidden"][v]) if masks else (torch.zeros(0), torch.zeros(0))
        rows = (ha != hb).flatten(1).any(1) if len(ha) else torch.zeros(0, dtype=torch.bool)
        same_accept = torch.equal(ca["accept"], cb["accept"]) and torch.equal(ca["accept_pos"], cb["accept_pos"])
        hidden = masks and not bool(rows.any())
        argmax = None
        if head is not None and bool(rows.any()):
            argmax = int((head(ha[rows]) != head(hb[rows])).sum())
        out.append({"rid": rid, "missing": None, "tokens": tokens, "masks": masks, "positions": int(v.sum()),
                    "only_a": only_a, "only_b": only_b, "hidden": hidden, "rows": int(rows.sum()),
                    "max_diff": float((ha.float() - hb.float()).abs().max()) if bool(rows.any()) else 0.0,
                    "argmax": argmax, "accept": same_accept,
                    "ok": tokens and hidden and (same_accept or not accept) and int(v.sum()) > 0})
    return out


def fp32_head(model: str | Path, device: str | None = None) -> Callable[[Any], Any]:
    """`same --head`: the checkpoint's head in fp32 (`numerics_fp32.head_top`, Gemma's softcap), each row's greedy
    token."""
    import torch

    from .numerics_fp32 import head_top, make_ref

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ref = make_ref(resolve(model), device=dev)
    return lambda h: head_top(h.to(dev, torch.float32), ref.head, ref.softcap)[0].cpu()


def cmd_same(args: argparse.Namespace) -> None:
    head = None
    if args.head:
        first = next(Path(args.a).glob("r*.pt"), None)
        if first is None:
            raise SystemExit(f"no request in {args.a}")
        import torch

        head = fp32_head(torch.load(first, map_location="cpu", weights_only=True)["model_dir"])
    res = same(args.a, args.b, common=args.common, accept=not args.hidden_only, head=head)
    if not res:
        raise SystemExit(f"no request in {args.a} or {args.b}")
    for r in res:
        if r["missing"]:
            print(f"r{r['rid']}: not in {r['missing']}")
            continue
        hidden = ("same" if r["hidden"] else f"differ ({r['rows']} rows, max {r['max_diff']:.4g}" +
                  (f", argmax {r['argmax']}" if r["argmax"] is not None else "") + ")" if r["masks"]
                  else "at other positions")
        alone = f" (+{r['only_a']} / +{r['only_b']} alone)" if r["only_a"] or r["only_b"] else ""
        print(f"r{r['rid']}: {r['positions']} positions{alone}, tokens {'same' if r['tokens'] else 'differ'}, hidden "
              f"{hidden}, accept {'same' if r['accept'] else 'differ'}")
    bad = [r["rid"] for r in res if not r["ok"]]
    what = "the same" + (" (tokens and hidden states)" if args.hidden_only else "")
    print(f"{len(res) - len(bad)} of {len(res)} requests bit for bit {what}" + (f"; not: {bad}" if bad else ""))
    if bad:
        raise SystemExit(1)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python3 -m tests.scripts.numerics_forced",
                                 description="\n\n".join(__doc__.split("\n\n")[:2]), formatter_class=HelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("refs", help="greedy references under the real grammars (refs.json)",
                       formatter_class=HelpFormatter)
    p.add_argument("--model", required=True, help="a checkpoint folder or a repo id")
    p.add_argument("--workload", default="scene", help="scene, chat, recall, classify, or several (comma-separated)")
    p.add_argument("--indices", default="0-3", help="the workloads' request indices, e.g. 0-7,14")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="a reference answer's tokens at most")
    p.add_argument("--input-tokens", type=int, default=CHAT_TOKENS, help="chat, recall: each prompt's tokens")
    p.add_argument("--seed", type=int, default=0, help="chat, recall, classify: the prompts' seed")
    p.add_argument("--per-prefix", type=int, default=None,
                   help=f"requests a system prompt: index i shares prompt i // N (classify's default {PER_PREFIX}; "
                        "scene's default: one prompt for every index)")
    p.add_argument("--prefix-tokens", default=",".join(map(str, PREFIX_TOKENS)),
                   help="classify: each system prompt's tokens, cycled over the prompts")
    p.add_argument("--arm", default="on", choices=ARMS, help="dev.runner.cuda.batch_invariant on or off")
    p.add_argument("--out", type=Path, default=None,
                   help="the folder for refs.json (default: results/numerics/forced/<UTC time>)")
    _engine_args(p)
    p.set_defaults(fn=functools.partial(cmd_refs, p))
    p = sub.add_parser("run", help="a forced run of one arm (<out>/<arm>/r<rid>.pt, run.json)",
                       formatter_class=HelpFormatter)
    p.add_argument("--refs", type=Path, required=True, help="refs.json")
    p.add_argument("--arm", required=True, choices=ARMS, help="dev.runner.cuda.batch_invariant on or off")
    p.add_argument("--model", default=None, help="the references' checkpoint in another folder")
    p.add_argument("--taps", action="store_true",
                   help="each layer's stream, mixer and MLP outputs (with --set dev.runner.cuda.graphs=false)")
    p.add_argument("--embeds", action="store_true",
                   help="the taps' stream[0] alone, the embeddings with the image rows the fp32 chain starts "
                   "from (with --set dev.runner.cuda.graphs=false; not with --taps)")
    p.add_argument("--core-layers", default="",
                   help="model layers whose kernels' inputs and outputs to keep (--taps), e.g. 3,31")
    p.add_argument("--rids", default="", help="the references to force (default: all), e.g. 0-3")
    p.add_argument("--kv-dtype", default=None, choices=KV_DTYPES,
                   help="round the KV each step writes through float8_e4m3fn (the module docstring): fp8 the "
                        "full-attention layers', fp8-all Gemma 4's sliding layers' too (default: BF16 KV)")
    p.add_argument("--kv-scales", type=Path, default=None,
                   help="per-layer power-of-two KV scales (`load_kv_scales`: a JSON object, or a run.json whose "
                        "largest values set them; default: 1.0)")
    p.add_argument("--out", type=Path, default=None, help="the run's folder, <out>/<arm>/ (default: refs.json's)")
    _engine_args(p, run=True)
    p.set_defaults(fn=functools.partial(cmd_run, p))
    p = sub.add_parser("same", help="two arms' runs bit for bit (tokens, hidden states, acceptance)",
                       formatter_class=HelpFormatter)
    p.add_argument("a", type=Path, help="an arm's folder (<out>/<arm>)")
    p.add_argument("b", type=Path, help="another arm's folder")
    p.add_argument("--common", action="store_true",
                   help="compare the hidden states at the positions both runs computed (a prefix-cache arm against "
                        "one without: the positions after a cached prefix attend to it)")
    p.add_argument("--hidden-only", action="store_true",
                   help="leave the acceptance out of the verdict (the drafter depends on the batch: concurrency)")
    p.add_argument("--head", action="store_true",
                   help="where hidden states differ, whether the fp32 head's greedy token differs too (loads the "
                        "captures' checkpoint's head)")
    p.set_defaults(fn=cmd_same)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
