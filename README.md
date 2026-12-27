# llm-mini-infer

llm-mini-infer is an LLM inference server for one NVIDIA RTX Blackwell GPU (SM120). It serves Gemma 4 31B and Qwen3.8 27B through an OpenAI-compatible API: chat completions with streaming, images, reasoning, tool calls and JSON-schema structured output.

## Why it exists

A general-purpose server supports many models, GPUs and deployment shapes. llm-mini-infer supports two model families on one GPU architecture. This narrow scope lets it derive every default from the model and the GPU, ship prebuilt kernels and plan each step before the GPU finishes the last one.

The aim is lower latency and higher saturated throughput than vLLM on this hardware, with reproducible answers. A client made for vLLM works unchanged: the server keeps vLLM's request fields, metric names and settings, within the features that [the API](#the-api) lists ([vLLM compatibility](docs/vllm-compatibility.md)).

The price is the scope. [Models and GPUs](#models-and-gpus) gives the limits.

## How it works

```
                     ┌──── frontend process ────┐         ┌── engine process: one Python thread ──┐
 client ──HTTP/SSE─► │ chat template, tokenizer │ ──ZMQ─► │ scheduler, prefix cache, grammar masks│ ──► GPU
        ←─────────── │ streaming detokenizer    │ ←────── │ runner: PyTorch, FlashInfer, CUTLASS, │
                     └────────────┬─────────────┘         │ our CUDA kernels, CUDA graphs         │
                                  ▼                       └───────────────────▲───────────────────┘
                     ┌── image pool: CPU processes ──┐                        │
                     │ exact decode and resize       │ ──────── pixels ───────┘
                     └───────────────────────────────┘
```

A request takes this path:
1. The frontend process accepts the HTTP request, renders the chat template and tokenizes the prompt. The image pool decodes any images.
2. The engine's scheduler admits the request, finds its cached prefix and plans each step.
3. The step loop launches each plan on the GPU, one step ahead of the results. With a drafter, a step also verifies the tokens that the drafter proposed.
4. The frontend detokenizes the new tokens and streams them to the client.

What it does differently:
- **One thread drives the GPU.** The scheduler, the cache, the grammar masks and the runner share one Python thread, which plans step N+1 while step N runs.
- **A radix prefix cache for hybrid and sliding-window models.** The prefill pass writes state checkpoints at prompt ends and branch points. A client can ask for one at any message's end (`cache_control`).
- **Grammar-aware sampling.** When every sampled row has a mask and the masks allow at most 1,024 tokens, the LM head scores only those ([grammar-aware heads](docs/architecture.md#grammar-aware-heads)).
- **Reproducible answers.** Sampling noise depends only on a request's seed and position. By default on Gemma 4, an answer does not depend on the other requests in its step or on the cache's history. [Batch invariance](docs/architecture.md#batch-invariance) gives the limits and the conditions for Qwen3.8.
- **Exact images.** CPU processes decode and resize images with the reference processors' exact integer path. The GPU caches each image's embeddings.
- **Prebuilt kernels.** The image carries its kernels. No kernel compiles or autotunes while the server serves requests.

[docs/architecture.md](docs/architecture.md) gives the whole design.

## Performance

One RTX PRO 6000 Blackwell Server Edition at 600 W serves Gemma 4 31B FP8 with its assistant (5 drafts) at a context of 8,184. The comparison is between llm-mini-infer 0.9.0 and vLLM v0.34.0, with the same drafter and draft count ([record](bench/reports/v0.9.0/README.md)). No row compares two hosts. 0.10.0 was measured against 0.9.0 only: see the [changelog](CHANGELOG.md#0100).

| Gemma 4 31B FP8 | llm-mini-infer 0.9.0 | vLLM v0.34.0 | Difference |
|---|---|---|---|
| Time per output token at 1 in flight, scene (ms) | 5.74 | 7.01 | 18% less (17.5% to 18.8%) |
| Time per output token at 1 in flight, chat (ms) | 15.87 | 16.26 | within ±5%: no ranking |
| Requests/s at 64 in flight, scene | 8.30 | 7.12 | 17% more (±0.3%) |
| Tokens/s at 64 in flight, chat | 709 | 677 | 4.7% more (±0.4%) |
| Start-up to the first answer, cold / warm (s) | 25.9 / 19.8 | 204.6 / 66.7 | |

The scene workload sends an image and asks for JSON under a strict schema. The chat workload asks for 256-token replies to 1,024-token prompts. On scene vLLM gives more short replies: over the 204 prompts that both engines answer with at least 100 tokens, a token takes 17% less time.

The author of llm-mini-infer wrote the harness, the engines' settings are not all matched, and results move with versions. [docs/benchmarks.md](docs/benchmarks.md) gives every condition, Qwen3.8, SGLang, the repeated answers and what not to conclude.

## Quickstart

You need an SM120 GPU with enough memory, such as the RTX PRO 6000 Blackwell (96 GB), NVIDIA driver 580 or newer and the NVIDIA Container Toolkit. Driver 580 is [NVIDIA's minimum for CUDA 13](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). llm-mini-infer is tested on driver 595; a CUDA 12 driver is untested. This command serves Gemma 4 31B in FP8 with its assistant as the drafter. The first start downloads both (about 34 GB) into the cache volume.

```bash
export LLM_MINI_INFER_API_KEY=$(openssl rand -hex 16)
docker run -d --name llm-mini-infer --gpus all --init -p 8000:8000 \
    -v llm-mini-infer-cache:/cache -e LLM_MINI_INFER_API_KEY \
    ghcr.io/deftinfer/llm-mini-infer:0.10.0 serve \
    --set model.path=RedHatAI/gemma-4-31B-it-FP8-block \
    --set speculative.model=google/gemma-4-31B-it-assistant
docker logs -f llm-mini-infer            # wait for "ready in N s: http://0.0.0.0:8000"
curl -s localhost:8000/v1/chat/completions \
    -H "Authorization: Bearer $LLM_MINI_INFER_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "RedHatAI/gemma-4-31B-it-FP8-block",
         "messages": [{"role": "user", "content": "Name three prime numbers."}], "max_tokens": 64}'
```

For Qwen3.8 27B FP8, give `--set model.path=Qwen/Qwen3.8-27B-FP8` alone: it drafts with the checkpoint's MTP layer.

The image tag is a release ([tags](docs/development.md#building-the-image)). Add `-e HF_TOKEN` for a gated model. Each `--set` changes a [setting](docs/operations.md#settings). Stop the server with `docker stop -t 60 llm-mini-infer`, which lets it [drain](docs/operations.md#health-drain-and-restarts).

[docs/api.md](docs/api.md#examples) has examples with the OpenAI client: a stream, an image and a JSON schema. [docs/operations.md](docs/operations.md#deploying) covers docker compose and Kubernetes.

## Models and GPUs

| Model | Checkpoints | Drafter |
|---|---|---|
| Gemma 4 31B (instruction-tuned) | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) (BF16), [`RedHatAI/gemma-4-31B-it-FP8-block`](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block) (block FP8) | the assistant, [`google/gemma-4-31B-it-assistant`](https://huggingface.co/google/gemma-4-31B-it-assistant): 5 drafts by default |
| Qwen3.8 27B | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (BF16), [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (block FP8) | the checkpoint's MTP layer: 3 drafts |

The GPU is SM120. A GeForce RTX 50 card (at most 32 GB) is too small for these checkpoints. A server uses one GPU, and the container image runs only on SM120 ([the image's model limit](docs/operations.md#the-images-model-limit)). llm-mini-infer does not support the mixture-of-experts variants (Gemma 4 26B-A4B, Qwen3.5 MoE).

## The API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | chat completions, streamed (server-sent events) or not |
| `GET /v1/models` | the served model, under each of its names |
| `POST /tokenize`, `POST /detokenize` | a prompt or chat messages to token ids, and back, in vLLM's shapes |
| `GET /health` (also `/ready`), `GET /live` | readiness and liveness ([health](docs/operations.md#health-drain-and-restarts)) |
| `GET /metrics` | Prometheus metrics, with vLLM's names ([metrics](docs/operations.md#metrics)) |
| `GET /server_info` | the effective configuration, with the reason for each derived value |

`/v1/chat/completions` takes text and image messages, the sampling fields, `response_format` with a JSON schema, tools, reasoning and the extension fields of vLLM's server. The server refuses a top-level field that it does not know with a 400. With `LLM_MINI_INFER_API_KEY` set, a request needs `Authorization: Bearer <key>`.

[docs/api.md](docs/api.md) lists every field, refusal and response field.

## Documentation

- [docs/operations.md](docs/operations.md): deploy and run it.
- [docs/architecture.md](docs/architecture.md): how the engine works.
- [docs/api.md](docs/api.md): the request and response fields.
- [docs/vllm-compatibility.md](docs/vllm-compatibility.md): what follows vLLM and what differs.
- [docs/benchmarks.md](docs/benchmarks.md): the comparison with vLLM and SGLang.
- [docs/development.md](docs/development.md): work on it (tests, the image's build, releases).

## Status

llm-mini-infer is before 1.0: settings and metrics can change between releases. The [changelog](CHANGELOG.md) lists each change. It is tested on the RTX PRO 6000 Blackwell (SM120) only. [SECURITY.md](SECURITY.md) tells how to report a vulnerability, and [CONTRIBUTING.md](CONTRIBUTING.md) how to contribute.

## Licence

llm-mini-infer is licensed under the [Apache License, Version 2.0](LICENSE). It includes code adapted from vLLM and Hugging Face transformers and follows three of SGLang's designs (all Apache-2.0), and the image's FP8 GEMMs are compiled from NVIDIA CUTLASS (BSD-3-Clause). LICENSE lists every origin. The image's `/usr/share/doc/llm-mini-infer/THIRD_PARTY_NOTICES` ([deploy/THIRD_PARTY_NOTICES](deploy/THIRD_PARTY_NOTICES)) tells where the licences of its third-party software are, and the sources of its GPL and LGPL packages.

## Acknowledgements

llm-mini-infer uses [PyTorch](https://pytorch.org), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [CUTLASS](https://github.com/NVIDIA/cutlass), [llguidance](https://github.com/guidance-ai/llguidance), Hugging Face's [tokenizers](https://github.com/huggingface/tokenizers), [msgspec](https://github.com/msgspec/msgspec), [pyzmq](https://github.com/zeromq/pyzmq) and [uvicorn](https://github.com/Kludex/uvicorn). It learned from [vLLM](https://github.com/vllm-project/vllm), whose code it partly adapts, [SGLang](https://github.com/sgl-project/sglang), whose ReplaySSM verify (from [ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM)) its GDN drafts follow, [mini-sglang](https://github.com/sgl-project/mini-sglang) and [LightLLM](https://github.com/ModelTC/lightllm); its tests' discipline owes much to [DeepInfer](https://github.com/deepseek-ai/DeepInfer). Hugging Face [transformers](https://github.com/huggingface/transformers) is its reference for the models.
