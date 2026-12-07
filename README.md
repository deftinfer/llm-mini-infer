# llm-mini-infer

llm-mini-infer is an LLM inference server for one NVIDIA RTX Blackwell GPU (SM120). It serves Gemma 4 31B and Qwen3.8 27B through an OpenAI-compatible API: chat completions with streaming, images, reasoning, tool calls and JSON-schema structured output. It also serves `/tokenize`, `/detokenize` and vLLM-named metrics. It is built for low latency on these two models, and it keeps vLLM's request fields, metric names and settings, so a client made for vLLM works unchanged within the features that [the API](#the-api) lists ([vLLM compatibility](docs/vllm-compatibility.md)).

- [docs/operations.md](docs/operations.md): deploy and run it.
- [docs/architecture.md](docs/architecture.md): how the engine works.
- [docs/benchmarks.md](docs/benchmarks.md): the comparison with vLLM and SGLang.
- [docs/development.md](docs/development.md): work on it (tests, the image's build, releases).

## Performance

On one RTX PRO 6000 Blackwell Server Edition at 600 W, serving Gemma 4 31B FP8 with its assistant (5 drafts) at a context of 8,184, against vLLM v0.34.0 with the same drafter and draft count. The scene workload sends an image and asks for JSON under a strict schema, and the chat workload asks for 256-token replies to 1,024-token prompts. Each comparison ran on one host. At 1 request in flight both engines answer the same prompts, paired, and a ratio comes with its 95% interval over the prompts. At 64 in flight each engine ran two fresh servers, and a ratio comes with a band from their spread ([the record](bench/reports/v0.9.0/README.md)):
- **Latency.** At 1 request in flight on scene, an output token after the first takes 5.74 ms against vLLM's 7.01, weighted by tokens: 18% less (95% interval 17.5% to 18.8%, 300 prompts). vLLM answers 31% of the images in under 50 tokens against 17%, so that figure mixes long and short replies; the record does not test why the replies differ (vLLM runs this model's FP8 layers on DeepGEMM, its default). Over the 204 prompts where both replies have at least 100 tokens, the time is 17% less (16.7% to 17.9%). On chat a token takes 15.87 ms against 16.26 on average: that is within ±5% over 500 prompts and does not rank the engines, while a verify step takes 2.0% less time ([scene](bench/reports/v0.9.0/summary.md#gemma-4-scene-h1), [chat](bench/reports/v0.9.0/summary.md#gemma-4-chat-h2)).
- **Saturated throughput.** At 64 requests in flight, scene gets 8.30 requests/s against 7.12, with replies of 227 tokens against 185: 17% more (±0.3%). Chat gets 709 tokens/s against 677: 4.7% more (±0.4%). On chat neither engine runs all 64 requests at once at a memory fraction of 0.9 (about 54 and 49 at a time), and both preempt ([who ran how many](bench/reports/v0.9.0/summary.md#who-ran-how-many-at-once)).
- **Reproducible answers.** Batch invariance makes a request's output independent of the other requests in its step. It is on by default on Gemma 4 at any context: each query's attention split comes from its own position. By default an answer does not depend on the prefix cache's history either, within batch invariance's [limits](docs/architecture.md#batch-invariance). Sent again at 1 in flight to a second fresh server, after its loads at 64 in flight (on Gemma 4, one that had evicted the cached scene prefix), 50 of 50 scene prompts and 50 of 50 chat prompts got the same answer, on Gemma 4 and on Qwen3.8 27B. vLLM v0.34.0 gave 50 and 50 on Gemma 4, and 49 and 50 on Qwen3.8 ([table](bench/reports/v0.9.0/summary.md#repeats)). No batch varies at 1 in flight, so these repeats test a fresh start and the cache's history, not batch invariance. Answers under load were last compared for 0.8.0: with invariance on, two fresh servers gave the same answer to 500 of 500 scene requests at 16 in flight, and on one host invariance cost 4.2% of chat throughput at 64 in flight ([the v0.8.0 record](docs/benchmarks.md#batch-invariance-under-load-the-v080-record)).
- **Start-up.** With each engine's cache folders emptied and the weights advised out of the page cache, the first answer comes 25.9 s after the start, against vLLM's 204.6 s. llm-mini-infer's kernels come prebuilt in its image and were not emptied; vLLM, here from its release wheel, compiles its own and captures its graphs at the start. A warm restart takes 19.8 s against 66.7 s ([table](bench/reports/v0.9.0/summary.md#start-up)).

| Gemma 4 31B FP8 | llm-mini-infer | vLLM v0.34.0 | llm-mini-infer / vLLM |
|---|---|---|---|
| Time per output token at 1 in flight, scene (ms, token-weighted; host `h1`) | 5.74 | 7.01 | 0.818 [0.812, 0.825] |
| The same, over the 204 prompts with at least 100 reply tokens from both | | | 0.827 [0.821, 0.833] |
| Time per output token at 1 in flight, chat (ms, mean; `h2`) | 15.87 | 16.26 | 0.976 [0.950, 1.003]: within ±5% |
| Requests/s at 64 in flight, scene (`h1`) | 8.30 | 7.12 | 1.166 ± 0.3% |
| Tokens/s at 64 in flight, chat (`h2`) | 709 | 677 | 1.047 ± 0.4% |
| Start-up to the first answer, cold / warm (s; `h1`) | 25.9 / 19.8 | 204.6 / 66.7 | |
| Identical answers on a second fresh server, 50 scene / 50 chat prompts (`h1`) | 50 / 50 | 50 / 50 | |

The hosts `h1` and `h2` are two machines with the same GPU model at 600 W, and no ratio crosses hosts. llm-mini-infer ran at the commit whose engine this release ships, with batch invariance on, its default. vLLM ran from its wheel with its documented flags, with invariance off, its default. KV capacity, the tokens of one step, the FP8 kernel and the attention backend are not matched. The author of llm-mini-infer wrote the harness, and results move with versions. [docs/benchmarks.md](docs/benchmarks.md) gives Qwen3.8, SGLang's cells from the v0.8.0 record, every condition and what not to conclude.

To reproduce these numbers, run the image with `--set model.max_model_len=8184`: the benchmark did, with the image's configuration file.

## Quickstart

You need an SM120 GPU with enough memory, such as the RTX PRO 6000 Blackwell (96 GB), an NVIDIA driver for CUDA 13.0 and the NVIDIA Container Toolkit. This command serves Gemma 4 31B in FP8 with its assistant as the drafter. The first start downloads both (about 34 GB) into the cache volume.

```bash
export LLM_MINI_INFER_API_KEY=$(openssl rand -hex 16)
docker run -d --name llm-mini-infer --gpus all --init -p 8000:8000 \
    -v llm-mini-infer-cache:/cache -e LLM_MINI_INFER_API_KEY \
    ghcr.io/deftinfer/llm-mini-infer:0.9.0 serve \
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

With the OpenAI client (`pip install openai`):

```python
import base64
import os

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["LLM_MINI_INFER_API_KEY"])
model = "RedHatAI/gemma-4-31B-it-FP8-block"

# Text, streamed
stream = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "Name three prime numbers."}], stream=True)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)

# An image
with open("photo.jpg", "rb") as f:
    image = base64.b64encode(f.read()).decode()
reply = client.chat.completions.create(model=model, max_tokens=128, messages=[{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}]}])
print(reply.choices[0].message.content)

# A JSON schema
schema = {"type": "object", "additionalProperties": False, "required": ["title", "year"],
          "properties": {"title": {"type": "string"}, "year": {"type": "integer"}}}
reply = client.chat.completions.create(
    model=model, temperature=0, messages=[{"role": "user", "content": "Describe a classic novel."}],
    response_format={"type": "json_schema", "json_schema": {"name": "book", "strict": True, "schema": schema}})
print(reply.choices[0].message.content)
```

## Models and GPUs

| Model | Checkpoints | Drafter |
|---|---|---|
| Gemma 4 31B (instruction-tuned) | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) (BF16), [`RedHatAI/gemma-4-31B-it-FP8-block`](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block) (block FP8) | the assistant, [`google/gemma-4-31B-it-assistant`](https://huggingface.co/google/gemma-4-31B-it-assistant): 5 drafts by default |
| Qwen3.8 27B | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (BF16), [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (block FP8) | the checkpoint's MTP layer: 3 drafts |

The GPU is SM120. A GeForce RTX 50 card (at most 32 GB) is too small for these checkpoints. A server uses one GPU, and the container image runs only on SM120 ([the image's model limit](docs/operations.md#the-images-model-limit)). llm-mini-infer does not support the mixture-of-experts variants (Gemma 4 26B-A4B, Qwen3.5 MoE).

## What it does differently

- **One thread drives the GPU.** The scheduler, the cache, the grammar masks and the runner share one Python thread, which plans step N+1 while step N runs. Other processes do HTTP, tokenizing and image decoding.
- **A radix prefix cache for hybrid and sliding-window models.** The prefill pass writes state checkpoints at prompt ends and branch points. A client can ask for one at any message's end (`cache_control`).
- **Grammar-aware sampling.** When every sampled row has a mask and the masks allow at most 1,024 tokens, the LM head scores only those. With the image's `guidance` backend, tokens that a grammar forces at its start need no sampling steps ([grammar-aware heads](docs/architecture.md#grammar-aware-heads)).
- **Reproducible answers.** Sampling noise depends only on a request's seed and position. On Gemma 4, and on Qwen3.8 with an FP8 checkpoint up to a `model.max_model_len` of 32,768, the kernels are [batch-invariant](docs/architecture.md#batch-invariance), so a request's output can be independent of its batch ([measured](#performance)). By default a request's answer does not depend on which requests came before it on a shared prefix (the cache's history) either, within batch invariance's limits.
- **Exact images.** CPU processes decode and resize images with the reference processors' exact integer path. The GPU caches each image's embeddings.

## The API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | chat completions, streamed (server-sent events) or not |
| `GET /v1/models` | the served model |
| `POST /tokenize`, `POST /detokenize` | a prompt or chat messages to token ids, and back, in vLLM's shapes |
| `GET /health` (also `/ready`), `GET /live` | readiness and liveness ([health](docs/operations.md#health-drain-and-restarts)) |
| `GET /metrics` | Prometheus metrics, with vLLM's names ([metrics](docs/operations.md#metrics)) |
| `GET /server_info` | the effective configuration, with the reason for each derived value |

**`/v1/chat/completions` accepts:**
- `messages` with the roles `system`, `developer`, `user`, `assistant` and `tool`. Content is a string, or `text` and `image_url` parts: a base64 data URI, or an `http(s)` URL when `images.allow_urls` is on (private addresses refused: [access](docs/operations.md#access)).
- `model` (another name than the served one is a 404), `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (up to 16), `stop_token_ids` (up to 16 distinct), `ignore_eos`, `stream`, `stream_options.include_usage`.
- `response_format`: `text`, `json_object`, or `json_schema` (`name`, `description`, `schema`, `strict`). llguidance enforces the schema, with or without `strict`.
- `tools` (function tools), `tool_choice` (`none`, `auto`, `required` or a named function) and `parallel_tool_calls`, with `tool_calls.parser` on ([tool calls](docs/architecture.md#tool-calls)).
- `reasoning_effort` (`none` to `max`) and `include_reasoning`, with `reasoning.parser` on: the thought comes back as `reasoning` ([reasoning](docs/architecture.md#reasoning)).
- `logprobs` and `top_logprobs` (0 to 20) with `server.logprobs: true` (off by default: a 400), with vLLM's checks, messages and values ([Sampling](docs/architecture.md#sampling)).
- `frequency_penalty`, `presence_penalty`, `repetition_penalty` and `logit_bias` with `server.penalties: true` (off by default: a 400), with vLLM's semantics and checks ([Sampling](docs/architecture.md#sampling)).
- The extension fields of vLLM's server: `chat_template_kwargs`, `add_generation_prompt`, `skip_special_tokens`, `include_stop_str_in_output`, `return_token_ids`, `cache_salt` (requests with different salts share no cached prompts or image embeddings), and `priority` (`scheduler.policy: priority` uses it).
- `cache_control: {"type": "ephemeral"}` on a message or its last part, in Anthropic's shape ([cache hints](docs/architecture.md#cache-hints)).

The server ignores `user`, and unknown keys inside a message, a tool call or its function (tool loops echo them back). It refuses with a 400 a top-level field that it does not know, and the features that it does not have: `n` other than 1, `thinking_token_budget`, `prompt_logprobs`, `min_tokens`, `echo`, `continue_final_message`, audio, video and file parts, and a chat template of the request's own. A value out of range is a 400, and so is a prompt that leaves no room for an output, as in vLLM ([request checks](docs/vllm-compatibility.md#request-checks)). `max_tokens` is a cap: the output stops where the context ends.

Responses carry `usage.prompt_tokens_details.cached_tokens` (on a stream, with `include_usage`) and the id `chatcmpl-<request id>`. `system_fingerprint` and the `x-llm-engine` header give the version, with `+<commit>` in a published image.

**Authentication.** With `LLM_MINI_INFER_API_KEY` (or `VLLM_API_KEY`) set, every path needs `Authorization: Bearer <key>` except OPTIONS and `/health`, `/ready`, `/live` and `/metrics`, which stay open for probes and scrapes. `/metrics` names the model and counts traffic: keep it off untrusted networks.

## Status

llm-mini-infer is before 1.0: settings and metrics can change between releases. The [changelog](CHANGELOG.md) lists each change, and [Upgrading from 0.8.0](docs/operations.md#upgrading-from-080) tells what a running server must check. It is tested on the RTX PRO 6000 Blackwell (SM120) only, with two model families and no mixture-of-experts models. [SECURITY.md](SECURITY.md) tells how to report a vulnerability, and [CONTRIBUTING.md](CONTRIBUTING.md) how to contribute.

## Licence

llm-mini-infer is licensed under the [Apache License, Version 2.0](LICENSE). It includes code adapted from vLLM and Hugging Face transformers and follows three of SGLang's designs (all Apache-2.0), and the image's FP8 GEMMs are compiled from NVIDIA CUTLASS (BSD-3-Clause). LICENSE holds the Apache text, then lists every origin, and ends with CUTLASS's licence. The image's `/usr/share/doc/llm-mini-infer/THIRD_PARTY_NOTICES` ([deploy/THIRD_PARTY_NOTICES](deploy/THIRD_PARTY_NOTICES)) tells where the licences of its third-party software are, and the sources of its GPL and LGPL packages.

## Acknowledgements

llm-mini-infer uses [PyTorch](https://pytorch.org), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [CUTLASS](https://github.com/NVIDIA/cutlass), [llguidance](https://github.com/guidance-ai/llguidance), Hugging Face's [tokenizers](https://github.com/huggingface/tokenizers), [msgspec](https://github.com/msgspec/msgspec), [pyzmq](https://github.com/zeromq/pyzmq) and [uvicorn](https://github.com/Kludex/uvicorn). It learned from [vLLM](https://github.com/vllm-project/vllm), whose code it partly adapts, [SGLang](https://github.com/sgl-project/sglang), whose ReplaySSM verify (from [ReplaySSM](https://github.com/Johnny-Liou/ReplaySSM)) its GDN drafts follow, [mini-sglang](https://github.com/sgl-project/mini-sglang) and [LightLLM](https://github.com/ModelTC/lightllm); its tests' discipline owes much to [DeepInfer](https://github.com/deepseek-ai/DeepInfer). Hugging Face [transformers](https://github.com/huggingface/transformers) is its reference for the models.
