# Benchmarks

0.10.0 has no record of its own: the [changelog](../CHANGELOG.md#0100) gives its speed against 0.9.0. This page summarizes two records of comparisons on one GPU:
- [bench/reports/v0.9.0/](../bench/reports/v0.9.0/README.md): llm-mini-infer at the commit whose engine 0.9.0 ships, against vLLM v0.34.0.
- [bench/reports/v0.8.0/](../bench/reports/v0.8.0/README.md): llm-mini-infer 0.8.0 against vLLM v0.33.0 and SGLang v0.5.23. SGLang and batch invariance under load were not measured again, so [those cells](#the-v080-record) are that record's.

Each record's README holds its method, definitions and every deviation, its `summary.md` and `summary.json` hold the tables, and `commands.sh` holds the commands. Where this page and a record differ, the record is right.

**The author of llm-mini-infer wrote the harness.** llm-mini-infer is built for this GPU and these two model families. vLLM and SGLang are general-purpose engines, run with their documented recipe flags.

## Conditions

- One NVIDIA RTX PRO 6000 Blackwell Server Edition at 600 W a host. Three hosts measured: `h1` (Gemma 4 scene, Gemma 4's repeats and start-up), `h2` (Gemma 4 chat) and `h3` (Qwen3.8, with its repeats and start-up). **Every ratio is between two engines on one host.**
- Gemma 4 31B FP8 with its assistant (5 drafts), and Qwen3.8 27B FP8 with its MTP layer (3 drafts). Both engines use the same drafter and draft count.
- A context of 8,184 tokens and 64 sequences.
- vLLM v0.34.0 from its release wheel, pinned to the package versions of its own image except its tracing packages, ten of which are newer.
- Synthetic workloads: scene (an image and a strict JSON schema; each engine's own answers) and chat (1,024-token prompts and 256-token replies under `ignore_eos`, so both engines decode the same number of tokens).
- Streaming at temperature 0, with the client on the same host.
- llm-mini-infer's speed rows ran with batch invariance on, its default. vLLM's ran with it off, its default.
- At 1 in flight both engines answer the same prompts, paired by index, on two fresh servers each (six each for Gemma 4 chat, whose 500 prompts took four more). A ratio is llm-mini-infer over vLLM with a 95% bootstrap interval. An interval that holds 1 reads "within ±x%" and ranks nothing.
- At 64 in flight each engine ran two fresh servers. A ratio comes with a band from the servers' range and the spread of its estimators, and ranks only when requests/s and tokens/s both leave 1 on the same side.
- Results move with versions.

## Gemma 4 31B FP8

| | llm-mini-infer | vLLM v0.34.0 | llm-mini-infer / vLLM |
|---|---|---|---|
| [Time per output token, 1 in flight, scene (ms, token-weighted; `h1`)](../bench/reports/v0.9.0/summary.md#gemma-4-scene-h1) | 5.74 (228 tokens a reply) | 7.01 (192) | 0.818 [0.812, 0.825], 300 prompts |
| [The same, both replies of at least 100 tokens](../bench/reports/v0.9.0/summary.md#gemma-4-scene-h1) | | | 0.827 [0.821, 0.833], 204 prompts |
| [TTFT p50, 1 in flight, scene (ms; `h1`)](../bench/reports/v0.9.0/summary.md#gemma-4-scene-h1) | 79.4 | 135.2 | |
| [Time per output token, 1 in flight, chat (ms, mean; `h2`)](../bench/reports/v0.9.0/summary.md#gemma-4-chat-h2) | 15.87 | 16.26 | 0.976 [0.950, 1.003], 500 prompts: within ±5.0% |
| [A verify step, 1 in flight, chat (ms; `h2`)](../bench/reports/v0.9.0/summary.md#gemma-4-chat-h2) | 29.47 (1.86 tokens a step) | 30.06 (1.85) | 0.980 |
| [TTFT p50, 1 in flight, chat (ms; `h2`)](../bench/reports/v0.9.0/summary.md#gemma-4-chat-h2) | 133.3 | 168.2 | |
| [Requests/s, 64 in flight, scene (`h1`)](../bench/reports/v0.9.0/summary.md#gemma-4-scene-h1) | 8.30 (227 tokens a reply) | 7.12 (185) | 1.166 ± 0.3% |
| [Tokens/s, 64 in flight, chat (`h2`)](../bench/reports/v0.9.0/summary.md#gemma-4-chat-h2) | 709¹ | 677¹ | 1.047 ± 0.4% |
| [Start-up to the first answer, cold / warm (s; `h1`)](../bench/reports/v0.9.0/summary.md#start-up) | 25.9 / 19.8 | 204.6 / 66.7 | |
| [Identical answers on a second fresh server, 50 scene / 50 chat prompts (`h1`)](../bench/reports/v0.9.0/summary.md#repeats) | 50 / 50 | 50 / 50 | |

1. Neither engine runs all 64 chat requests at once at a memory fraction of 0.9: llm-mini-infer about 54 at a time and vLLM about 49, and both preempt ([who ran how many](../bench/reports/v0.9.0/summary.md#who-ran-how-many-at-once)).

On scene vLLM answers 31% of the images in under 50 tokens, against 17%, so the first row mixes long and short replies. The second row keeps the prompts that both engines answer at length.

## Qwen3.8 27B FP8

| | llm-mini-infer | vLLM v0.34.0 | llm-mini-infer / vLLM |
|---|---|---|---|
| [Time per output token, 1 in flight, scene (ms, token-weighted; `h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 5.97² | 9.24² | 0.646 [0.629, 0.663], 300 prompts |
| [TTFT p50, 1 in flight, scene (ms; `h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 133.5 | 212.2 | |
| [Time per output token, 1 in flight, chat (ms, mean; `h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 8.81 | 10.81 | 0.815 [0.792, 0.838], 300 prompts |
| [A verify step, 1 in flight, chat (ms; `h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 24.02 | 29.57 | 0.812 |
| [TTFT p50, 1 in flight, chat (ms; `h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 114.0 | 135.7 | |
| [Requests/s, 64 in flight, scene (`h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 8.49³ | 6.47³ | 1.312 ± 0.8% |
| [Tokens/s, 64 in flight, chat (`h3`)](../bench/reports/v0.9.0/summary.md#qwen38-h3) | 1,474⁴ | 1,221⁴ | 1.207 ± 0.2% (requests/s: 1.208 ± 0.5%) |
| [Start-up to the first answer, cold / warm (s; `h3`)](../bench/reports/v0.9.0/summary.md#start-up) | 32.7 / 26.2 | 166.7 / 70.6 | |
| [Identical answers on a second fresh server, 50 scene / 50 chat prompts (`h3`)](../bench/reports/v0.9.0/summary.md#repeats) | 50 / 50 | 49 / 50 | |

2. Qwen3.8's scene replies have about 30 tokens, so a token's time carries the request's fixed cost.
3. llm-mini-infer runs about 18 of these requests at a time, with about 39 waiting for their prefill (a step of 2,048 tokens against vLLM's 8,192); vLLM runs about 49, with a few waiting.
4. llm-mini-infer runs about 55 of these requests at a time, with a few waiting; vLLM runs about 59.

## Disclosures

- llm-mini-infer is built for this GPU and these two families; vLLM is a general-purpose engine.
- llm-mini-infer ran as the measured commit's tree on the GPU tests' image of an earlier commit, whose kernel sources, lockfile and Dockerfile are the measured commit's. The record's README names both.
- vLLM ran from its wheel, not from its own image. A fourth host, `h4`, checked the image against the wheel: time per output token on scene at 1 in flight differed by 0.1%, inside the 5% bound set before the check.
- Both engines ran 5 drafts on Gemma 4. vLLM's own recipe gives 4: on `h4` that took 8.7% more time per token on scene at 1 in flight.
- KV capacity, the tokens of one step (2,048 for llm-mini-infer, 8,192 for vLLM), the FP8 kernel and the attention backend are not matched. vLLM runs Gemma 4's FP8 layers on DeepGEMM, its default, and Qwen3.8's on CUTLASS, since it turns DeepGEMM off for that model itself. llm-mini-infer runs CUTLASS on both. The record's [resolved settings](../bench/reports/v0.9.0/summary.md#resolved-settings) list each arm's.
- Scene replies differ in length by engine. Read scene rows beside their reply tokens.
- A TTFT belongs to its host: an image's path to the first token is partly CPU work, and the hosts' CPUs differ.
- The repeats sent indexes 0 to 49 again, at 1 in flight and without a warm-up, to each engine's second server, after its loads at 64 in flight. On `h1` that was a short chat load, which evicted the scene prompt's cached prefix. No batch varies at 1 in flight, so the repeats do not test batch invariance.
- On `h1` to `h3`, loads at 64 in flight draw 531 to 601 W of the 600 W limit, with the GPU clock at 2,265 to 2,347 MHz against 2,370 to 2,422 MHz at 1 in flight ([clocks](../bench/reports/v0.9.0/summary.md#clocks-and-gpu-controls)).
- The cold start empties each engine's cache folders and advises the weights out of the page cache. llm-mini-infer's kernels come prebuilt in its image and are not emptied; vLLM's cold start includes its compiles and graph captures. vLLM's own image was checked against its wheel for time per token only, not for start-up.
- This record has no rate search, no structured-output validity run, no multi-turn result and no comparison of answers under load.
- On `h4`, vLLM v0.33.0 was also run against 0.34.0, to tell what vLLM changed between the two records ([the validation](../bench/reports/v0.9.0/summary.md#the-validation-h4-q-vllm)).

## The v0.8.0 record

llm-mini-infer 0.8.0, vLLM v0.33.0 and SGLang v0.5.23 on three other hosts of the same type (`p1`, `p2`, `p3`), one run a cell. A row that names two hosts sets cells from different machines side by side: they are not ranked against each other. Its cells are not ranked against the tables above: other hosts, another version of llm-mini-infer and other statistics. [Its summary](../bench/reports/v0.8.0/summary.md) has vLLM v0.33.0's speed rows.

### SGLang v0.5.23

| | llm-mini-infer 0.8.0 | SGLang v0.5.23 |
|---|---|---|
| [Gemma 4: TPOT p50, 1 in flight, scene (ms; `p1`)](../bench/reports/v0.8.0/summary.md#gemma-a1-1-in-flight-ms-tokens) | 5.86 | 12.27 |
| [Gemma 4: requests/s, 64 in flight, scene (`p1`)](../bench/reports/v0.8.0/summary.md#gemma-a1-64-in-flight-ms-tokens) | 7.90 (232 tokens a reply) | 3.82 (176) |
| [Gemma 4: tokens/s, 64 in flight, chat (`p1`)](../bench/reports/v0.8.0/summary.md#gemma-a1-64-in-flight-ms-tokens) | 661 | 316 |
| [Gemma 4: start-up to the first answer, cold / warm (s; `p2`)](../bench/reports/v0.8.0/summary.md#gemma-start-up-seconds) | 24.1 / 21.6 | 140.9 / 36.5 |
| [Qwen3.8: TPOT p50, 1 in flight, scene (ms; `p3`)](../bench/reports/v0.8.0/summary.md#qwen-a1-1-in-flight-ms-tokens) | 5.91 | 9.69 |
| [Qwen3.8: tokens/s, 64 in flight, chat (`p3`)](../bench/reports/v0.8.0/summary.md#qwen-a1-64-in-flight-ms-tokens) | 1,528 | 1,289⁵ |
| [Qwen3.8: start-up to the first answer, cold / warm (s)](../bench/reports/v0.8.0/summary.md#qwen-start-up-seconds) | 27.7 / 24.9 (`p2`) | 155.3 / 61.8 (`p3`) |

5. SGLang ran 48 sequences on Qwen3.8: at 64 its float32 SSM states do not fit. At 64 in flight, 16 requests queue in its server.

SGLang ran from its wheel, and a check of its own image against that wheel failed the 5% bound (5.0%, the wheel faster). It has no structured-output row and no rate search on Qwen3.8.

### Batch invariance under load (the v0.8.0 record)

Two fresh servers answered the same 500 scene requests at 16 in flight, and a second pair of loads measured what the switch costs.

| | llm-mini-infer 0.8.0 | vLLM v0.33.0 | SGLang v0.5.23 |
|---|---|---|---|
| [Gemma 4: identical answers, invariance on](../bench/reports/v0.8.0/summary.md#gemma-stability-answers-identical-between-two-passes-percent-95-wilson-interval) | 500/500 (`p2`) | 500/500 with DeepGEMM off (`p3`); 57.2% with its default DeepGEMM (`p2`) | —⁶ |
| [Gemma 4: chat tokens/s at 64 in flight, invariance on / off (`p3`)](../bench/reports/v0.8.0/summary.md#gemma-cost-of-invariance-at-64-in-flight-family-i-both-modes-from-fresh-servers-on-one-host-other-mode--the-engines-non-default-mode) | 678 / 708 (4.2% less) | 602 / 661 (9.0% less)⁷ | 175 / 329 (47% less)⁸ |
| [Qwen3.8: identical answers, invariance on](../bench/reports/v0.8.0/summary.md#qwen-stability-answers-identical-between-two-passes-percent-95-wilson-interval) | 496/500 (`p2`) | refused⁹ | 320/500 (`p3`)¹⁰ |
| [Qwen3.8: chat tokens/s at 64 in flight, invariance on / off](../bench/reports/v0.8.0/summary.md#qwen-cost-of-invariance-at-64-in-flight-a1-against-the-c-pass-1-load-of-the-other-mode-both-from-one-host-other-mode--the-engines-non-default-mode) | 1,528 / 1,515 (`p2`) | refused⁹ | 956 / 1,289 (`p3`)¹⁰ |

6. SGLang's deterministic mode gave 496–498 of 500 scene requests one and the same short answer, so its answers stopped depending on the image. Its 99.2% identical is not compared.
7. vLLM's invariance held only with DeepGEMM off, so its "on" figure also changes the FP8 kernel from DeepGEMM to CUTLASS. Both arms' logs show invariance active.
8. In this mode SGLang's scene answers degenerate (26 tokens against 163). The chat row compares the same work.
9. vLLM v0.33.0 refuses batch invariance on Qwen3.8 ("not supported for GDN_ATTN").
10. SGLang's deterministic mode on Qwen3.8 also switches its attention from FlashInfer to Triton.

Every engine gave Qwen3.8's 500 requests only 13 to 20 distinct answers, so its rows rest on few distinct answers. Since 0.8.0, llm-mini-infer's batch invariance is on by default at more contexts ([batch invariance](architecture.md#batch-invariance)); at this context it was on in both releases.

## Running it again

Each record's README tells how to run it again ([v0.9.0](../bench/reports/v0.9.0/README.md#running-it-again), [v0.8.0](../bench/reports/v0.8.0/README.md#running-it-again)), and its `commands.sh` holds the driver's commands. To measure one load against a server of your own:

```bash
uv run python bench/load/run.py --model RedHatAI/gemma-4-31B-it-FP8-block --workload chat --concurrency 1,8,32 \
    --input-tokens 1024 --max-tokens 256 --ignore-eos
```

The benchmark's llm-mini-infer ran with the image's configuration file and `--set model.max_model_len=8184`. [bench/README.md](../bench/README.md) describes the tools.

## What not to conclude

- Nothing about other GPUs, MoE models or tensor parallelism.
- No ranking across hosts: where a row names two hosts, its cells come from different machines of the same type. None across the two records.
- Not a latency lead on Gemma 4 chat at 1 in flight: its interval holds 1. A verify step is 2.0% shorter, and the tokens a step do not differ.
- Not that Gemma 4's scene ratio compares equal work: vLLM's replies are shorter. Read it beside the ratio over long replies.
- Not a decode speed from Qwen3.8's scene row: its replies have about 30 tokens.
- Not that all 64 requests run at once in every cell at 64 in flight: footnotes 1, 3 and 4 say where they do not, and the record lists every load.
- Not that reproducible answers are llm-mini-infer's alone: vLLM v0.34.0 repeated 199 of 200 answers at 1 in flight, and vLLM v0.33.0 gave 500 of 500 under load on Gemma 4 with DeepGEMM off.
- Not that invariance is free: in the v0.8.0 record it cost llm-mini-infer 4.2% of chat throughput on Gemma 4 at 64 in flight, on one host. It was not measured again.
- Not that SGLang v0.5.23's deterministic mode reproduces Gemma 4's answers: in the v0.8.0 record it gave nearly every image one answer.
- Not that llm-mini-infer's Qwen3.8 answers are always identical: 496 of 500 were under load in the v0.8.0 record, and [batch invariance](architecture.md#batch-invariance) lists the cases where a resume from the cache can still differ.
