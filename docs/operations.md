# Operations

This document tells how to deploy, configure and monitor llm-mini-infer's image. [architecture.md](architecture.md) tells how the engine works, and [api.md](api.md) gives the API. [vllm-compatibility.md](vllm-compatibility.md) gives the vLLM names, rules and settings that the server follows, and where it differs.

A server is one container on one GPU: the launcher (the main process, which supervises the others), the engine, the HTTP frontend and the image pool, which decodes images ([architecture.md](architecture.md#processes)).

## Deploying

### The image

The image is `ghcr.io/deftinfer/llm-mini-infer:0.10.0` ([tags](development.md#building-the-image)). It holds a virtual environment from `uv.lock`, llm-mini-infer's kernels prebuilt for SM120, the configuration file `/etc/llm-mini-infer/config.yaml` ([below](#the-images-configuration-file)), and the third-party notices. The `docker` commands below take the image's name from `$IMAGE`. Set it first: `export IMAGE=ghcr.io/deftinfer/llm-mini-infer:0.10.0`.

The image runs as the user `llm-mini-infer` (uid 10001), listens on port 8000, and keeps its caches and downloads in `/cache`. Its entrypoint runs `serve` (the default: `llm-mini-infer serve` with `$LLM_MINI_INFER_CONFIG` and the further arguments), `hostcheck` ([the host check](#the-host-check)), or any other command as given.

Before the server starts, `serve` checks the configuration, the model (a mounted `config.json`, or a repo id that it downloads into the cache) and, with images on, that the container's memory holds the pixel arena. A failed check exits 2 with one line that tells what to fix, in the image and from `llm-mini-infer serve` alike. The arena is anonymous shared memory (`dev.images.arena_mb`, at least 256 MiB): it counts against the container's memory limit and needs no `/dev/shm` beyond a runtime's default. A server that was killed (SIGKILL, the OOM killer) leaves only its socket directory in `/tmp`, a few socket files, until `/tmp` is cleaned: at a restart when `/tmp` is a tmpfs (`--tmpfs /tmp` below, the compose file) or the container is replaced (Kubernetes).

**Requirements:** those of the [quickstart](../README.md#quickstart).

### The image's model limit

The image's FlashInfer modules cover only the attention of Gemma 4 31B and Qwen3.8 27B (`FLASHINFER_AOT` in `deploy/Dockerfile`). The image has no nvcc, so it cannot build other modules, or its kernels for another GPU: on a GPU other than SM120, it fails at startup. A missing FlashInfer module fails with `MissingJITCacheError` (the image sets `FLASHINFER_DISABLE_JIT=1`, and `FLASHINFER_CUTE_DSL_DISABLE_CACHE=1` so that FlashInfer's CuTe DSL kernels, Qwen3.8's GDN prefill, compile in the process at startup; `CUTE_DSL_COMPILER_OPT` keeps their compiler's notices out of the log). Another model family needs a new image ([development.md](development.md#building-the-image)).

### docker run

The [quickstart](../README.md#quickstart) gives the command. `--init` reaps child processes and passes SIGTERM to the launcher. The cache volume must be writable by uid 10001. On a machine with several GPUs, run one container per GPU (`--gpus device=1`), each with its own name and port.

`model.path` takes a repo id, downloaded into the cache volume (`HF_HOME=/cache/huggingface`) with `HF_TOKEN` if set. `HF_HUB_OFFLINE=1` uses only the cache. To serve a local checkpoint, mount it at `/models/checkpoint`, the image's default `model.path`:

```bash
docker run -d --name llm-mini-infer --gpus all --init --tmpfs /tmp -p 8000:8000 \
    -v llm-mini-infer-cache:/cache -v /models/gemma-4-31B-it-FP8-block:/models/checkpoint:ro -e LLM_MINI_INFER_API_KEY \
    "$IMAGE" serve --set speculative.model=google/gemma-4-31B-it-assistant
curl -s localhost:8000/health               # {"status":"ok","ready":true}
docker stop -t 60 llm-mini-infer                  # the default of 10 s cuts the drain short
```

A mounted checkpoint's served name is its path, unless `model.served_model_name` is set. It takes one name or a YAML list (`served_model_name: [primary, alternate]`), and `--served-model-name primary alternate` gives the same list. A client may send any listed name as `model`; `/v1/models` lists each, and the responses' `model` and the metrics' `model_name` carry the first.

### docker compose

`deploy/docker-compose.yaml` runs one server on one GPU from a checkpoint on the host, with a restart policy and a 60 s stop grace:

```bash
export LLM_MINI_INFER_IMAGE=$IMAGE                                   # without it, compose builds deploy/Dockerfile
export LLM_MINI_INFER_MODEL_DIR=/models/gemma-4-31B-it-FP8-block    # required: mounted at /models/checkpoint
export LLM_MINI_INFER_API_KEY=$(openssl rand -hex 16)               # compose passes it, VLLM_API_KEY and HF_TOKEN
docker compose -f deploy/docker-compose.yaml up -d
```

Put the model's settings (the served names, the drafter) in the file's `command:`, as `--set` arguments after `serve`. Compose's volume is `<project>_llm-mini-infer-cache`, not `docker run`'s `llm-mini-infer-cache`. For several GPUs, run one project per GPU (`-p`, `LLM_MINI_INFER_PORT`, `device_ids`).

### Kubernetes

The Helm chart in `deploy/helm/llm-mini-infer/` runs one replica per GPU, and never two on one node:

```bash
helm install llm-mini-infer deploy/helm/llm-mini-infer --namespace llm-mini-infer --create-namespace \
    --set model.id=RedHatAI/gemma-4-31B-it-FP8-block \
    --set config.speculative.model=google/gemma-4-31B-it-assistant
```

For Qwen3.8 27B FP8, `--set model.id=Qwen/Qwen3.8-27B-FP8` alone: it drafts with the checkpoint's MTP layer. `values.yaml` documents every value. The main ones:
- `model.id` (required: the chart refuses to render without it): a repo id, or a path on the cache volume. `model.hfToken` and `apiKey` name existing Secrets: the chart creates none.
- `config`: llm-mini-infer's configuration file. It replaces the image's file, so its defaults repeat that file's settings, and add `server.drain_grace_s: 20`.
- `cache`: an `emptyDir` by default, so each new pod downloads the model. `cache.existingClaim` keeps it.
- `resources`: 10 CPUs and 32 GiB. Set limits, because the derived defaults read the CPU quota.
- `terminationGracePeriodSeconds` (90): the chart refuses a value 20 s or less above `drain_grace_s + drain_timeout_s` ([drain](#health-drain-and-restarts)).

The chart's ClusterIP Service listens on port 80.

## Upgrading from 0.9.0

0.9.0's shipped configuration, its compose file's settings and its chart's defaults start on 0.10.0 as they are. The [changelog](../CHANGELOG.md#0100) lists every change. An operator of a 0.9.0 server checks these:

- **Settings that stop the start** (exit 2, one line that names the setting): `server.num_frontends`, `server.request_id_header`, and the dev settings `dev.cache.refine_after`, `dev.cache.refine_min`, `dev.cache.refine_chunk_tokens` and `dev.runner.fake.precise_rows` at any value, and `bf16` for `runner.cuda.fp8_cold_prefill`. The flag `--frontends` stops it too, with the command line's usage text. 0.9.0 starts without them too, so remove them before the upgrade. With one replica a refused value is an outage until the rollback, since the chart stops a pod before its successor starts.
- **A setting that only warns:** `runner.cuda.fp8_cold_prefill` at `fp8` or `reuse`. Remove it; 0.11.0 refuses it. A server that set `reuse` can give other answers on shared prefixes.
- **Metrics that are gone:** `llm_mini_infer:prefix_cache_refines_total`, the three `llm_mini_infer:prefix_cache_precise_*` counters, and the label values `source="refine"` and `cause="precise"`. Look for them in dashboards and alerts. `/debug/engine`'s checkpoint lists changed their order.
- **`dev.speculative.draft_overrides` is on by default** with Gemma 4's assistant and structured output. Requests without a `cache_salt` share its table, as they share the prefix cache. If clients must not learn of each other's replies, give each its own `cache_salt` or set it to `false`.
- **Answers.** Gemma 4 31B FP8's text answers at the defaults are 0.9.0's, except where two tokens nearly tie. Answers to images, and Qwen3.8's, can differ.
- **Schemas.** Of 17,317 public schemas, 0.10.0 refuses 4 that 0.9.0 served, for a `$schema` that names no known draft, and serves 30 that 0.9.0 refused. New caps can refuse a schema with a large `multipleOf`, unusual `x-guidance` options or much fixed output ([structured output](vllm-compatibility.md#structured-output)).
- **Host memory** rises by about 0.35 GiB on both models.
- **The chart** is version 0.2.1. Its only change is the default image, 0.10.0.

## Upgrading from 0.8.0

The [changelog](../CHANGELOG.md) lists every change. An operator of a 0.8.0 server checks these, and the list above:

- **The chart since 0.2.0 needs an image since 0.9.0.** The chart no longer mounts a `/dev/shm` volume, and the 0.8.0 image with images on refuses to start without one (`/dev/shm has 64 MiB free ...`). The images since 0.9.0 do not use the old chart's `/dev/shm` volume. A values file that still sets `shm.sizeLimit` keeps working: Helm ignores the key. `docker run`'s `--shm-size` and compose's `shm_size` are no longer needed. The pixel arena counts against the container's memory limit, as it did inside the shm volume: a start that does not hold it with 1 GiB beside it exits 2.
- **Retired settings.** One frontend process serves, and `X-Request-Id` is always echoed. `server.num_frontends`, its flag `--frontends` and `server.request_id_header` stop the start at any value: remove them. (0.9.x still loads `1` and `true`, with a warning.) The dev settings `dev.speculative.draft_head_dtype`, `dev.runner.cuda.always_split` and `dev.server.cpus` (now `dev.server.cpu`) stop it at any value, and so does the value `flashinfer` of `dev.runner.cuda.fp8_gemm`. Each message names the setting, and for a dev setting what holds now. Helm does not check the configuration, and the chart stops a pod before its successor starts (`maxSurge: 0`), so with one replica a refused value is an outage until the rollback.
- **A refused start exits 2** with one log line, `ERROR ... [launcher] ...`, from the image and from `llm-mini-infer serve` alike. 0.8.0 exited 1 with a traceback in some cases, and the image's checks logged as `[entrypoint]`. A start that fails later, while the engine loads, still exits 1.
- **Names and log lines.** `/metrics` no longer has `llm_mini_infer:spec_first_rejections_total` and `llm_mini_infer:spec_window_mask_tokens`, and the host check's report no longer has `spec_first_rejections`. `/server_info` no longer has `config.pixel_arena`, `config.server.num_frontends`, `config.server.request_id_header`, `config.dev.runner.cuda.always_split`, `config.dev.server.cpus`, `config.dev.speculative.draft_head_dtype`, `runner.stats.always_split`, or their `reasons`. `llm_mini_infer:frontends_paused` is 0 or 1, and `/debug/engine`'s `stats.paused_frontends` is now `stats.backpressure_paused`. `llm_mini_infer:engine_aborts_total` has a new `reason`, `shutdown`, for the requests a stopping engine aborts: 0.8.0 counted them as `disconnect`. Log lines that numbered the frontend (`frontend 0 serving on ...`, `(1 frontend, cuda runner)`) lost the number.
- **Batch invariance is on at more contexts.** 0.8.0 turned it on only up to a `model.max_model_len` of 8,184. It is now on for Gemma 4 at any context, and for Qwen3.8 with an FP8 checkpoint up to 32,768. A Gemma 4 server past 8,184, which includes one that sets no context, and such a Qwen3.8 server from 8,185 to 32,768 now run other attention kernels. Their answers can differ from 0.8.0's, and a request's output no longer depends on the requests beside it, within [these limits](architecture.md#batch-invariance). On Gemma 4 the switch costs a few percent of chat throughput at saturation. `dev.runner.cuda.batch_invariant: false` turns it off. A Qwen3.8 server past 32,768, or with a BF16 checkpoint, keeps it off as before. At every context, Gemma 4's full-attention kernel now rounds some outputs differently in their last bits.
- **Answers on shared prefixes can differ from 0.8.0's.** Every prompt is computed and reused on the FP8 path, in one copy, so an answer no longer depends on which copy of a shared prefix its request resumed from. 0.8.0's default for `runner.cuda.fp8_cold_prefill`, `reuse`, recomputed a shared prefix with BF16 activations after its first reuse. 0.9.0 made `fp8` the default and kept `reuse`; the setting is now retired ([configuration](#how-settings-are-given)). The KV pool is larger than under `reuse` (by 0.8% on Gemma 4 31B FP8 and 4.3% on Qwen3.8 27B FP8), and a start is 2 to 3 s shorter. The log line `request <id> refines a shared prefix`, `llm_mini_infer:prefix_cache_refines_total` and the `llm_mini_infer:prefix_cache_precise_*` counters are gone.
- **The attention-plan counters.** 0.8.0 could attend wrongly in some decode steps with drafts on and batch invariance off; the changelog's Fixed entries say which servers and what to set on one that stays on 0.8.0. In 0.8.0 `llm_mini_infer:attention_plans_kept_total` counted every kept plan, the drafter's exact ones included. It now counts only plans that could attend wrongly, and stays 0. `attention_plans_waited_total` and `attention_plans_kept_exact_total` are new ([metrics](#metrics)).
- **A grammar failure is an error, not a stop.** A request whose schema reaches llguidance's lexer limits now fails with the engine's error (HTTP 500, or an error event on a stream), where 0.8.0 ended it as a `stop` with a document that does not parse, or an empty reply. The OpenAI SDKs retry a 500 by default. `llm_mini_infer:grammar_errors_total` counts each of these failures. 0.8.0 counted only a token that a request's matcher refused, so it missed the requests that ended as a `stop`.
- **Images.** A few requests that 0.8.0 served now get a 400: a data URI with a character outside ASCII, with more than 64 whitespace characters at an end of its base64 or with more than 1,024 characters before its `,`, and a JPEG with more than 4,096 markers and fill runs before its frame header. An image is oriented by Pillow's reading of its EXIF alone, as vLLM orients it.
- **The host check.** The shipped reference's loads and acceptance were measured again with batch invariance on, so a host's verdicts compare with other numbers than under 0.8.0.
- **The forced-token table's counts** (`dev.speculative.draft_overrides`) are in `/debug/engine`'s stats, which need `observability.debug_endpoints`. `/metrics` does not export them.

## Configuration

### How settings are given

- A YAML file of what differs from the defaults: `llm-mini-infer serve --config <file>`. The image's entrypoint gives it `$LLM_MINI_INFER_CONFIG`.
- `--set group.key=value`, repeatable, the value parsed as YAML: a list is `--set 'model.served_model_name=[a,b]'` (`a,b` is one name). A few flags too (`--model`, `--max-model-len`, `--port`, ...: `llm-mini-infer serve --help`).
- Environment variables for secrets and paths ([below](#environment-variables)).

Every setting has a default: a constant, or a value derived from the model's files, the GPU's memory or the CPU quota. The startup log (`effective configuration:`) and `GET /server_info` give every value with its reason. Invalid YAML, an unknown key, a wrong type or a dev setting outside `dev.` stops the load, and the container exits 2. So does a removed setting, or a removed value of one. `runner.cuda.fp8_cold_prefill` is retired after 0.9.0: every prompt is computed and reused on the FP8 path ([FP8](architecture.md#fp8)). Through 0.10.x a value of `reuse` (0.8.0's default) or `fp8` loads with a warning, and `bf16` stops the load; 0.11.0 removes the key.

### The image's configuration file

`deploy/config.yaml` sets only what the image fixes:

| setting | value |
|---|---|
| `model.path` | `/models/checkpoint` |
| `runner.kind` | `cuda` |
| `scheduler.seed` | 0: a request without a seed draws from the server's seeded generator, so from a start the same requests in the same order get the same seeds |
| `structured_output.backend`, `disable_any_whitespace` | `guidance`, `true`: canonical forcing and compact JSON, fewer tokens ([grammar-aware heads](architecture.md#grammar-aware-heads)) |
| `server.port` | 8000 |

A deployment sets the rest with `--set`, the chart's `config`, or a file mounted over this one.

### Settings

`llm_mini_infer/config.py` comments the settings, and `GET /server_info` gives each effective value with its reason. The table lists the settings that a deployment is likely to set.

| setting | default | what it does |
|---|---|---|
| `model.path` | (required) | a checkpoint directory, or a Hugging Face repo id |
| `model.served_model_name` | the path as given | the name that clients send as `model`, or a list of names; responses and metrics carry the first |
| `model.max_model_len` | `config.json`'s position limit (8,192 if none) | the context. A derived value is lowered, with a warning, to what the KV pool holds. A set value past the position limit, or that does not fit, stops the startup, naming what fits |
| `model.chat_template_kwargs` | `{}` | defaults for the chat template's variables |
| `sampling.temperature`, `top_p`, `top_k`, `min_p` | `generation_config.json`'s, else 1.0, 1.0, 0 (off), 0.0 | defaults for the fields that a request leaves out (the file's penalties too, with `server.penalties`) |
| `sampling.max_tokens` | `generation_config.json`'s `max_new_tokens`, else the room left in the context | the same |
| `scheduler.max_num_batched_tokens` | 2048 | the tokens of one step: prefill chunks and decode rows |
| `scheduler.max_num_seqs` | 64 | the requests that run at the same time |
| `scheduler.max_num_queued_reqs` | off | caps the requests in the server, running and queued: past it chat completions get vLLM's 503. Set `max_num_seqs` plus the queue depth wanted |
| `scheduler.max_num_queued_tokens` | off | caps the prompt tokens of requests with no output yet: past it chat completions get vLLM's 503. Set the TTFT target times the prefill throughput |
| `scheduler.policy` | `fcfs` | or `priority` ([the scheduler](architecture.md#the-scheduler)) |
| `scheduler.seed` | random | the seed of the seeds that requests without one get |
| `cache.enable_prefix_caching` | `true` | the radix prefix cache |
| `cache.kv_cache_dtype` | `auto` | or `fp8`: Gemma 4's full-attention layers' KV in FP8, twice the positions a page, the sliding layers' in BF16 ([sliding-window models](architecture.md#sliding-window-models)). It can change the answers, and a long cold prefill takes a few percent longer |
| `speculative.model` | none | a separate drafter: Gemma 4's assistant |
| `speculative.num_speculative_tokens` | 5 with an assistant, 3 with an MTP layer, else 0 | the drafts per step: 0 to 7 (Qwen3.8: at most 3) |
| `images.enabled` | on with a vision tower | image inputs. On Gemma 4, `false` gives the KV pool about 2.3 GiB more |
| `images.min_pixels`, `max_pixels` | `preprocessor_config.json`'s | Qwen3.8's resize bounds |
| `images.max_soft_tokens` | the checkpoint's, else 280 | Gemma 4's tokens per image: 70, 140, 280, 560 or 1120 |
| `images.max_per_request`, `max_bytes`, `fetch_timeout_s` | 16, 20 MiB, 10 | the images in one request, the bytes of one image, the seconds for one URL |
| `images.max_source_pixels` | 178,956,970 | the largest declared size before decoding (Pillow's decompression-bomb bound); it can only be lowered |
| `images.max_request_decode_bytes` | 715,827,880 | the bytes the request's images decode to, 4 a stored pixel, as vLLM's budget; 0: no limit |
| `images.max_request_download_mb` | 256 | the MiB the request's `http(s)` downloads may total, as vLLM's budget; 0: no limit |
| `images.allow_urls` | `false` | fetch `http(s)` URLs; private, loopback, link-local, metadata and reserved addresses refused ([access](#access)) |
| `images.allowed_networks` | none | CIDRs fetched from despite that, such as an in-cluster image store |
| `images.allowed_domains` | none | only these hostnames, on the URL and on every redirect |
| `images.workers` | the CPU quota less the engine's and the frontend's cores, 1 to 8 | the image pool's processes |
| `structured_output.backend` | `auto` | `guidance`, or `auto` and `xgrammar` ([how they differ](architecture.md#structured-output)) |
| `structured_output.disable_any_whitespace` | `false` | compact JSON, with `guidance` only |
| `structured_output.max_schema_bytes` | 1 MiB | the largest schema, the tools' included; a call grammar takes at most 4 × (their bytes + 128 and the name's bytes a tool) + 64 KiB |
| `tool_calls.parser` | the model family's, when its chat template renders that format; else `none` | `gemma4`, `qwen3_coder`, or `none`: requests with tools are 400s ([tool calls](architecture.md#tool-calls)) |
| `reasoning.parser` | the model family's, when its chat template renders the markers; else `none` | `gemma4`, `qwen3`, or `none`: no thought is parsed ([reasoning](architecture.md#reasoning)) |
| `reasoning.effort_map` | the family's: Qwen3.8 `minimal` and `low` to `low`, `high`, `xhigh` and `max` to `xhigh`; Gemma 4 none | `reasoning_effort` values onto the template's, a JSON object; an effort it leaves out passes as it is |
| `runner.kind` | `cuda` | or `fake` (random tokens, for tests). `cuda` without a GPU fails |
| `runner.cuda.memory_utilization` | 0.9 | the part of the GPU's memory that llm-mini-infer takes |
| `server.host`, `port` | `0.0.0.0`, 8000 | where the frontend listens |
| `server.drain_grace_s` | 0 | after SIGTERM, the time that new requests are still served |
| `server.drain_timeout_s` | 30 | then, the time that requests in flight have to complete |
| `server.logprobs` | `false` | answer `logprobs` and `top_logprobs` (off: a 400); the CUDA runner then keeps a buffer of its head's logits for them |
| `server.penalties` | `false` | answer `frequency_penalty`, `presence_penalty`, `repetition_penalty` and `logit_bias` (off: a 400), and take `generation_config.json`'s penalties as defaults; the CUDA runner then keeps an int32 per sequence slot and token, 69 MB at 64 sequences and Gemma 4's vocabulary (65 MB for Qwen3.8's) |
| `server.keep_alive_s` | 5 | the idle time of an HTTP connection |
| `server.stop_with_parent` | `false` | stop as on SIGTERM when the launcher's parent process exits |
| `engine.watchdog_s` | 60 | stop an engine whose step loop is stuck this long; 0 disables it |
| `engine.plan_at_boundary` | `false` | [plan at the forward/sampling boundary](architecture.md#planning-at-the-forwardsampling-boundary): Gemma 4 with structured output only |
| `observability.log_level`, `log_requests` | `info`, `true` | the log, and a line per chat request |
| `observability.debug_endpoints` | `false` | `/debug/*`: timings, and the event loop's lag (`/debug/loop`) |

### The dev settings

`dev.<group>.<key>` holds the settings of tests and benchmarks, which a deployment does not set, but for one: `dev.speculative.draft_overrides` false, on a server whose clients must not learn of each other's replies and do not each send a `cache_salt` ([The prefix cache](#the-prefix-cache)). These switches turn a feature off, as a fallback: `dev.runner.cuda.graphs` (eager steps), `fused_ops` (torch ops), `pdl`, `batch_invariant` ([batch invariance](architecture.md#batch-invariance)), `sparse_head`, `dev.speculative.draft_universe`, `draft_overrides` (the grammar's forced tokens drafted from a table the server learns), `dev.structured_output.forced_prefix`, `eos_free_finish`, `dev.cache.decode_checkpoint_interval` (0) and `dev.cache.demote_superseded` (false). `llm_mini_infer/config.py` comments each, and [architecture.md](architecture.md) describes most. `pdl` keeps the outputs the same; the other switches can change the GPU's rounding. `dev.speculative.adaptive` turns one on, off by default: a draft count per step chosen from the load ([speculative decoding](architecture.md#speculative-decoding)), with `adaptive_counts` the counts below k it may run and `adaptive_cap` a fitted cap on them past a row bucket.

### Environment variables

| variable | what it does |
|---|---|
| `LLM_MINI_INFER_API_KEY`, `VLLM_API_KEY` | the API key (either one). Never in a configuration file |
| `HF_TOKEN`, `HF_HOME`, `HF_HUB_OFFLINE` | Hugging Face's token, cache (the image: `/cache/huggingface`) and offline mode |
| `LLM_MINI_INFER_CONFIG` | the file that the image's entrypoint and `llm-mini-infer hostcheck` read (`/etc/llm-mini-infer/config.yaml`) |
| `LLM_MINI_INFER_KERNEL_PREBUILT`, `LLM_MINI_INFER_KERNEL_CACHE` | the prebuilt kernels (the image: `/opt/llm-mini-infer/kernels`), and where kernels are built outside the image |
| `FLASHINFER_WORKSPACE_BASE`, `CUTE_DSL_CACHE_DIR`, `CUDA_CACHE_PATH` | compile caches (the image: in `/cache`) |

## Access

**The API key.** With `LLM_MINI_INFER_API_KEY` or `VLLM_API_KEY` set, every request needs `Authorization: Bearer <key>` except OPTIONS and `/health`, `/ready`, `/live` and `/metrics`, for probes and scrapes. Without a key every path is open, `/tokenize`, `/server_info` and `/debug/*` included, and the startup line warns when `server.host` is not a loopback address. `/metrics` names the model and counts traffic: keep it on a trusted network.

**Image URLs.** With `images.allow_urls` on, the server fetches `http(s)` image URLs and follows at most 5 redirects. It refuses loopback, private, link-local, cloud-metadata and reserved addresses, after DNS and on every redirect, unless `images.allowed_networks` holds them; with `images.allowed_domains` set, it fetches only those hostnames. A refusal is a 400 that names no address. The block is about addresses, not about what an address serves. It cannot catch a service on a public address (the node's own, a public load balancer or ingress in front of internal services, a name that also resolves publicly), a network that `images.allowed_networks` exempts, or a route through a proxy or mesh that rewrites destinations: the server uses no proxy and assumes its connections go straight out. A fetch's status, timing and errors still tell a client whether a public URL answers. Turn URLs on only for clients that may make the server fetch from any public host.

## Health, drain and restarts

`GET /health` (also `/ready`) answers 200 when the server is ready, and 503 during a drain or after the engine stopped. Nothing listens before the server is ready. `GET /live` answers 200 while the process serves HTTP: use it for liveness, because `/health` fails during a drain.

**SIGTERM drains:**
1. `/health` answers 503, so balancers stop sending requests.
2. For `server.drain_grace_s`, new requests are still served, with `Connection: close`.
3. Then new chat completions get a 503. Requests in flight, their upload included, have `server.drain_timeout_s` to complete, then fail.
4. The processes stop: exit 0, or 1 if one failed meanwhile.

The supervisor's grace period (`docker stop -t`, `stop_grace_period`, `terminationGracePeriodSeconds`) must exceed `drain_grace_s + drain_timeout_s` by about 20 s. A second signal fails the requests at once (exit 1). SIGINT drains without the grace.

The stop needs no reader of stderr. If nothing reads the log and its pipe is full, each process gives up on its last lines after about 2 s, and the server drains and exits as it would otherwise.

**Other stops.** A signal before the server is ready ends the start: the engine's stacks go to the log, and the container exits 143 (130 for SIGINT). A signal during a model download ends it at once, with the same codes. With `server.stop_with_parent` on, the exit of the launcher's parent process (a wrapper such as `uv run`, if one started it) sends the server SIGTERM within about two seconds, and the stop then goes as for SIGTERM; a parent of PID 1, or none (the launcher is PID 1), is not watched. Turn it on under a supervisor that is not PID 1 and may die without stopping the server, such as a test runner or a script. In a container it does nothing.

**Failures.** An engine or frontend that exits, or a step loop stuck for `engine.watchdog_s`, fails the requests in flight (503, or an error event on a stream), and the container exits 1. The launcher replaces an image pool worker that crashes or holds an image past its deadline (45 s at the default): that image fails with a 400, and nothing else stops. More than 3 worker deaths in 60 s stop the container. A non-finite result or a grammar error fails only its request, with a 500.

## Metrics

`GET /metrics` serves vLLM's metric names and buckets ([vLLM compatibility](vllm-compatibility.md#metrics)). Each metric's `# HELP` tells what it counts.

**vLLM's metrics** (the server exports only these):
- requests: `vllm:num_requests_running`, `_waiting` (it includes requests whose grammar is being built), `vllm:request_success_total{finished_reason}`, `vllm:num_preemptions_total`, `vllm:admission_rejections_total{reason}` (the queue caps' 503s);
- the cache: `vllm:kv_cache_usage_perc`, `vllm:prefix_cache_queries_total`, `_hits_total`, `vllm:cache_config_info`;
- tokens and latency: `vllm:prompt_tokens_total`, `generation_tokens_total`, the request histograms, `time_to_first_token_seconds`, `inter_token_latency_seconds`, `e2e_request_latency_seconds` and the queue, prefill and decode times ([clocks](vllm-compatibility.md#metrics));
- speculative decoding: `vllm:spec_decode_num_drafts_total`, `_num_draft_tokens_total`, `_num_accepted_tokens_total`, `_num_accepted_tokens_per_pos_total{position}`;
- `http_requests_total{method,status,handler}` ([which requests it counts](vllm-compatibility.md#metrics)).

**llm-mini-infer's own,** to watch:

| metric | what to watch |
|---|---|
| `llm_mini_infer:ttft_overhead_seconds` | the host's time to a stream's first byte, without device time. A slow host shows here first |
| `llm_mini_infer:gpu_idle_seconds_total`, `gpu_busy_seconds_total` | the GPU idle time caused by the CPU: idle over busy plus idle must stay at a few percent |
| `llm_mini_infer:requests_failed_total`, `grammar_errors_total`, `grammar_rejects_total` | `requests_failed_total`: the requests the engine failed. None is expected but those that `grammar_errors_total` also counts: a request failed by its grammar, on a token the grammar rejected or on a schema that llguidance cannot lex within its limits. A client's schema can cause these, and the log line names the request and the library's reason. `grammar_rejects_total`: the requests whose schema the engine could not compile, or not within its compile time limit |
| `llm_mini_infer:chat_requests_inflight` | chat requests from the drain gate to the end of their response, those still being prepared included (the queue caps count them only once sent to the engine) |
| `llm_mini_infer:http_responses_total{handler,method,status}` | exact codes, probe paths aside: 499 if the client left before the status line |
| `llm_mini_infer:client_disconnects_total`, `engine_aborts_total{reason}` | clients that left, and requests that the engine stopped |
| `llm_mini_infer:page_waits_total`, `prefix_cache_lost_tokens_total{cause}` | waits for KV pages, and cached tokens computed again |
| `llm_mini_infer:image_stage_seconds{stage}`, `image_pool_restarts_total`, `_hangs_total` | the image path, and the pool's workers |
| `llm_mini_infer:attention_plans_kept_total` | must stay 0: a decode graph ran a plan whose verify rows could attend wrongly. Nothing counts here any more: such a plan waits and counts in the next row. The series stays for alerts written on it |
| `llm_mini_infer:attention_plans_waited_total`, `attention_plans_kept_exact_total` | attention plans that fit no safe KV split, both correct. Waited: a verify step that waited for the step in flight and planned from exact lengths, at the price of that launch's overlap. It rises only without batch invariance (Qwen3.8's verify rows, Gemma 4's sliding layers), when the rows that decode together have short contexts or, in the planner's model, all end just past a chunk boundary. In load tests on an RTX PRO 6000, 32-token chat prompts with 64 requests in flight raised it on about 7% of steps, and 96-token prompts with 48 or 64 in flight a few times a run; 256-token and 1,024-token prompts and the image workload did not, requests of one length that started together included. Kept exact: one-query plans (the drafter's), which need no wait and are no fault. It rises with or without batch invariance, most where short contexts decode together, and stayed at 0 on the image workload in those tests |
| `llm_mini_infer:vision_plan_waits_total` | vision plans that waited for a free buffer: a lost overlap with the previous step, never a wrong plan. It rises under batch invariance when the steps in flight encode more than four images |
| `llm_mini_infer:attention_plan_buffer_waits_total` | attention plans that FlashInfer made wait for a free buffer: each of its attention wrappers alternates two, and a wrapper planned again before its plan two calls back has reached the GPU waits for it. A lost overlap with the previous step, never a wrong plan. A decode graph's attention planned twice in one step (a re-plan, `attention_replans_total`) and again in the next can raise it |
| `llm_mini_infer:gc_seconds_total{process,generation}`, `engine_phase_seconds_total{phase}` | time in Python's collector against wall time; a pause of 10 ms or more is also logged. Where the engine loop's time goes |

`engine_aborts_total` uses `disconnect` when a client leaves and `stop` when a stop string ends a request. It uses `failed` for frontend failures and `shutdown` when the engine stops requests during shutdown.

## Caches

### The prefix cache

The prefix cache is on by default ([architecture.md](architecture.md#the-cache)). A `cache_salt` separates the encoder cache too: one image under two salts is encoded twice. It also separates the keys of `dev.speculative.draft_overrides`' forced-token table: requests without a `cache_salt` share that table, as they share the prefix cache, so a server whose clients must not learn of each other's replies gives each its own `cache_salt` or sets `dev.speculative.draft_overrides` false.

The server sizes the pools at startup from the free memory, and logs them. The log warns when the KV pool holds fewer than `max_num_seqs` requests of `model.max_model_len` tokens (Gemma 4's KV arena: of 4,096 tokens). Then a request waits until the pages it will come to hold fit beside what the running requests will still take ([architecture.md](architecture.md#the-scheduler)): `llm_mini_infer:page_waits_total` rises while a request waits, and `vllm:kv_cache_usage_perc` reads below 100% then, since the pages kept for the running requests' replies are not yet in use. On Gemma 4, where the reply counts too (`traffic`), `vllm:num_preemptions_total` stays near 0. On Qwen3.8 only the known tokens count by default (`sequence`), so a reply that outgrows the pool still preempts the newest request; `dev.scheduler.admission_need: traffic` counts replies there too, which suits long prompts with short replies. `dev.scheduler.admission_need: off` admits on the first chunk's pages alone: more requests start, and when their replies outgrow the pool the newest are preempted and computed again. `/debug/engine`'s stats (with `observability.debug_endpoints`) split the page waits by where they happen (`page_waits_by`: at admission, at a later prefill chunk) and the preemptions by what needed the pages (`preemptions`: a decode row, a prefill chunk), and count the admissions the check deferred (`admissions_deferred`) and the tokens readmissions computed again (`recomputed_tokens`); each of its step samples ends with the running and the waiting requests.

On traffic where conversations come back (agents, chats), these counters show whether the checkpoints suffice:
- `llm_mini_infer:prefix_cache_lost_tokens_total{cause="checkpoint"}` against `vllm:prefix_cache_hits_total` is the KV the cache held but could not resume from: no checkpoint was taken there, it was evicted, or it lies inside an image span.
- `llm_mini_infer:checkpoint_evictions_total{source,served}` separates checkpoints evicted after serving a resume (`served="yes"`, expected) from those evicted without serving one (`served="no"`). A `finish` checkpoint in the second case is a conversation that lost its resume point, or a client that does not send the reply back as generated (a chat template that drops the reasoning, re-serialized tool calls), whose next turn resumes at the previous prompt's end-of-prefill checkpoint.
- When the second rises, the conversations outnumber the checkpoint budget, by default `min(max_num_seqs, the slots that fit in 25% of the memory left)` ([architecture.md](architecture.md#pools)); a benchmark sets it with `dev.cache.checkpoint_slots`. `bench/load/run.py --turns N` gives the hit rate by turn index.

### Compile caches

The cache volume holds the downloads and the compile caches that the warm-up writes. To start clean, remove the volume: it holds only caches and downloads.

## Logging

Logs go to stderr as `LEVEL MM-DD HH:MM:SS.mmm [process] message`. The startup lines give the effective configuration, the pools, the ATen CPU capability, the compile and warm-up times and the features in effect. With `observability.log_requests`, each chat completion gets one line of metadata: `request id=<id> status=<code> finish=<reason> stream=<0|1> prompt=<n> cached=<n> images=<n> out=<n> ttft_ms=<ms> e2e_ms=<ms> receive_ms=<ms> metric_ttft_ms=<ms> metric_e2e_ms=<ms> verify_steps=<n> verify_tokens=<n>`. `ttft_ms` and `e2e_ms` count from the request's receipt, `receive_ms` is its body's upload, the `metric_` times are those the TTFT and e2e histograms observe (from the request parsed), and under speculative decoding `verify_steps` and `verify_tokens` are its verify steps and the tokens they delivered (`-` for none, and for a request that failed or whose client left). For a request that a stop string ended they run up to the step that held the stop string, that step's tokens after it included. The status is 499 when the client left before the response started. A stream whose client left later keeps its 200, with `finish=abort`.

Request lines hold no contents. The engine loop, the frontend and the image workers log an exception's type and frames, but not its message, which can quote a request. Startup errors keep their messages, which name what to fix. Secrets are never logged.

**Request ids.** A client's `X-Request-Id` (1 to 256 printable ASCII characters, no spaces, quotes or backslashes) names the request in its `id`, its response header and the log. Without a valid one, the server makes a 24-digit hexadecimal id.

## The host check

`llm-mini-infer hostcheck` checks, in the container, that a machine runs llm-mini-infer as fast as it should. It needs the GPU for itself:

```bash
docker run --rm --gpus all --init -v llm-mini-infer-cache:/cache -e HF_TOKEN \
    "$IMAGE" hostcheck \
    --set model.path=RedHatAI/gemma-4-31B-it-FP8-block --set speculative.model=google/gemma-4-31B-it-assistant
```

It measures the GPU and the host (`--no-server` stops there), the server's start twice (a warm start over 60 s is `SLOW`), and load: Gemma 4's image requests with a JSON schema at 2 and 4 requests/s, at most 32 and 64 in flight, extras dropped (`--rates`, `--slots`). The synthetic workload is a scene task: a landscape or portrait test-pattern image, a generated prompt and strict schema (`--prompt-tokens`, `--tall-share`). Verdicts need a reference (`llm_mini_infer/hostcheck_references.json`) naming the run's GPU, power limit, model, drafter and workload, and whether `dev.speculative.draft_overrides` is on (it raises tokens a verify step); else the report has raw numbers.

For your own workload, give `--inputs DIR`, a mounted directory (layout in `--help`). `frames/` needs about 1,000 JPEG images at the defaults, and `reference.json` is the `as_reference` of a healthy host's report. `deploy/helm/examples/` has a Job for Kubernetes.

The report and the server logs go to `/cache/hostcheck/`. The exit status is 0 when no verdict failed (read the `SLOW` and `LOW` rows), 1 when one failed or the check itself failed (the report then holds `error` and what it measured before), and 2 when the check could not run. `llm-mini-infer hostcheck --help` lists every option.

## Troubleshooting

| symptom | cause |
|---|---|
| `configuration: model.path ... has no config.json` | no checkpoint at `model.path`: mount one there, or give a Hugging Face repo id |
| `configuration ...: invalid configuration: ...` | a wrong key or value in the file or a `--set`; the message names it |
| `... Gemma 4 sizes images by images.max_soft_tokens ...` | pixel bounds on Gemma 4: set `images.max_soft_tokens` |
| clients get 404 ``The model `X` does not exist. Valid aliases: ...`` | the client's name is none of the served names (`model.served_model_name`) |
| clients get 401 | no `Authorization: Bearer` key, or the wrong one, on a path other than the probes' and `/metrics` |
| `model <repo id> (revision ...): RepositoryNotFoundError ...` | the repo id, the revision or `HF_TOKEN`; offline, a missing snapshot |
| `the Hugging Face cache ... is not writable` | a download into a cache volume that is missing, read-only, or another user's |
| `dev.images.arena_mb: the pixel arena takes N MiB of memory ... but M MiB are available` | a larger memory limit for the container, or a smaller `dev.images.arena_mb` |
| `Free memory on device cuda:0 ... is less than ...` | another process holds GPU memory, or lower `runner.cuda.memory_utilization` |
| `runner.kind cuda (the default) needs a CUDA GPU ...` | no GPU in the container |
| `... needs llm-mini-infer's CUDA kernel library, which is unavailable: failed to build: nvcc not found ...` | in the image: a GPU other than SM120, which the message names. Outside it: install nvcc |
| `the FP8 GEMM library is unavailable: no SM 12.x GPU ...` | an FP8 checkpoint on a GPU other than SM 12.x |
| `SIGTERM while starting (waiting for ...)` | a stop before the server was ready, often a startup probe |
| `the engine loop made no progress for N s (engine.watchdog_s)` | a hung GPU call; the stacks are in the log |
| `llm-mini-infer-engine: SIG... as its interpreter ended; it printed ...` | a library crashed after the engine had ended its work, or hung there until the launcher killed it (SIGKILL, or SIGABRT after `the engine loop made no progress ...`). This itself loses no request. If the engine failed first, the lines above say so |
| `the frontend is M outputs behind: pausing admissions` | a starved frontend core |
| `the KV arena holds about N requests ...`, `the KV pool holds N requests ...` | too little GPU memory for `max_num_seqs` or `max_model_len` |
| `llm-mini-infer-pool-N exited unexpectedly ...`, `... past the job deadline ...` | an image pool worker died or hung on an image, which fails with a 400 |
| `... image pool worker deaths in 60 s, a crash loop ...` | workers die again and again: read the stacks and the node's memory |
| `engine.plan_at_boundary is set, but ...` | too little margin on this host: unset it |
| `cannot start N grammar compile threads ...` | an address-space limit (`ulimit -v`, `vm.overcommit_memory=2`) refuses their stacks. A frontend and the engine reserve 64 MiB each (two threads of 32 MiB) |
