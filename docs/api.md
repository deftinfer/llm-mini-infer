# The API

What llm-mini-infer's HTTP API accepts, refuses and returns. The [README](../README.md#the-api) lists the endpoints. [vllm-compatibility.md](vllm-compatibility.md) gives the names and rules that follow vLLM, and where the server differs.

## Requests

`POST /v1/chat/completions` accepts:
- `messages` with the roles `system`, `developer`, `user`, `assistant` and `tool`. Content is a string, or `text` and `image_url` parts: a base64 data URI, or an `http(s)` URL when `images.allow_urls` is on (private addresses refused: [access](operations.md#access)).
- `model` (a name that is none of the served names is a 404), `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (up to 16), `stop_token_ids` (up to 16 distinct), `ignore_eos`, `stream`, `stream_options.include_usage`.
- `response_format`: `text`, `json_object`, or `json_schema` (`name`, `description`, `schema`, `strict`). llguidance enforces the schema, with or without `strict`.
- `tools` (function tools), `tool_choice` (`none`, `auto`, `required` or a named function) and `parallel_tool_calls`, with `tool_calls.parser` on ([tool calls](architecture.md#tool-calls)).
- `reasoning_effort` (`none` to `max`) and `include_reasoning`, with `reasoning.parser` on: the thought comes back as `reasoning` ([reasoning](architecture.md#reasoning)).
- `logprobs` and `top_logprobs` (0 to 20) with `server.logprobs: true` (off by default: a 400), with vLLM's checks, messages and values ([Sampling](architecture.md#sampling)).
- `frequency_penalty`, `presence_penalty`, `repetition_penalty` and `logit_bias` with `server.penalties: true` (off by default: a 400), with vLLM's semantics and checks ([Sampling](architecture.md#sampling)).
- The extension fields of vLLM's server: `chat_template_kwargs`, `add_generation_prompt`, `skip_special_tokens`, `include_stop_str_in_output`, `return_token_ids`, `cache_salt` (requests with different salts share no cached prompts, image embeddings or forced-token table keys; requests without one share them), and `priority` (`scheduler.policy: priority` uses it).
- `cache_control: {"type": "ephemeral"}` on a message or its last part, in Anthropic's shape ([cache hints](architecture.md#cache-hints)).

`max_tokens` is a cap: the output stops where the context ends.

## Ignored and refused fields

The server ignores `user`, and unknown keys inside a message, a tool call or its function (tool loops echo them back). It refuses with a 400 a top-level field that it does not know, and the features that it does not have: `n` other than 1, `thinking_token_budget`, `prompt_logprobs`, `min_tokens`, `echo`, `continue_final_message`, audio, video and file parts, and a chat template of the request's own. A value out of range is a 400, and so is a prompt that leaves no room for an output, as in vLLM ([request checks](vllm-compatibility.md#request-checks)).

## Responses

Responses carry `usage.prompt_tokens_details.cached_tokens` (on a stream, with `include_usage`) and the id `chatcmpl-<request id>`. `system_fingerprint` and the `x-llm-engine` header give the version, with `+<commit>` in a published image.

## Authentication

With `LLM_MINI_INFER_API_KEY` (or `VLLM_API_KEY`) set, every path needs `Authorization: Bearer <key>` except OPTIONS and `/health`, `/ready`, `/live` and `/metrics`, which stay open for probes and scrapes. `/metrics` names the model and counts traffic: keep it off untrusted networks.

## Examples

These examples use the OpenAI client (`pip install openai`) against the server of the [quickstart](../README.md#quickstart).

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
