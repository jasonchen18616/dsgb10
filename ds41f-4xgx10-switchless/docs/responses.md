# The OpenAI Responses API

dsfront serves OpenAI's Responses protocol natively on the same tokenizer, prompt encoding,
session prefix reuse, engine and vision pipeline as `/v1/chat/completions` and `/v1/messages`.

| Endpoint | What it does |
|---|---|
| `POST /v1/responses` | create a response, non-streamed JSON or named-event SSE with `"stream": true` |
| `GET /v1/responses/{response_id}` | read a stored response snapshot |
| `POST /v1/responses/{response_id}/cancel` | cancel a queued/in-progress response (a terminal response is returned unchanged) |

A Responses request is normalized into the Chat request shape the encoder already understands,
then follows the common `prepare → admit → start → Gen → Delta` path. The answer is written as
OpenAI output items: `reasoning`, `message` (`output_text`), `function_call`, and
`custom_tool_call`.

## Input

- `input` is a string (one user message) or an array of items.
- Message content accepts `input_text`, `output_text`, `text`, and `input_image`
  (`image_url` as a string or `{url, detail, ...}`; `min_dynamic_patch` / `max_dynamic_patch` are
  forwarded). Image support follows the normal `--vision-addr` path. `input_image.file_id` is not
  supported here; use a data URL.
- `instructions` becomes a leading system message; `role: developer` becomes a system block
  labelled `Developer instructions:`. All system/developer blocks are coalesced at the front, as
  in SGLang's non-Harmony Responses path.
- `function_call` and `custom_tool_call` become assistant `tool_calls`; their `*_output` items
  become `role: tool` messages. Consecutive assistant items (reasoning, message content, tool
  calls) are merged into one assistant message so the next prompt keeps a single turn structure.
- `reasoning` input becomes `reasoning_content`. `summary` is preferred, then `content`, then the
  opaque `encrypted_content` blob.
- Unknown input item types and hosted/built-in tool types are rejected with a 400. Only
  `function` and `custom` tools are executed by the client; dsgb10 does not run OpenAI-hosted
  tools such as web_search, file_search, computer use or image generation.
- `input_audio`, video and file inputs are not supported by this endpoint.

## Namespace tools

RC4 accepts OpenAI Responses `type: "namespace"` groups directly. A namespace contains
`function` and `custom` tools; the frontend lowers each child to the native
`namespace::name` tool identity while preserving the group declaration in the response envelope,
streaming output items and stored history. The CUDA engine and the model prompt therefore use the
same qualified name, so two groups may safely contain a function with the same bare name.

```json
{
  "type": "namespace",
  "name": "filesystem",
  "description": "File operations",
  "tools": [
    {
      "type": "function",
      "name": "read",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
    },
    {"type": "custom", "name": "patch", "format": {"type": "text"}}
  ]
}
```

The resulting calls carry `namespace: "filesystem"` and the bare `name` (`read` or `patch`).
Submit the matching `function_call_output` or `custom_tool_call_output` with the original
`call_id`; `previous_response_id` replay retains the namespace and call identity. A named
`tool_choice` may include `namespace` (or use a unique qualified name), but it is prompt guidance,
not constrained decoding. Nested namespaces, duplicate qualified names, hosted tools and
`defer_loading`/`tool_search` are rejected rather than silently flattened.

## Controls

- `max_output_tokens` → the existing output budget (the pipeline may clamp it to the server cap
  and context remainder). Reaching the limit is reported as `status:"incomplete"` with
  `incomplete_details.reason:"max_output_tokens"`.
- `temperature`, `top_p`, `top_k`, `seed` (extensions) and `stop` (extension) are passed through
  the normal sampling/stop rules.
- `reasoning.effort` accepts none, minimal, low, medium, high, xhigh, max (and the server's usual
  numeric aliases). A present `reasoning` object without an effort defaults to medium, so
  `reasoning:{}` or a summary-only reasoning object asks the model to think; `none` disables
  thinking. The compatibility switches `thinking` (bool or `{type}`), `chat_template_kwargs`
  `thinking` / `enable_thinking`, and `reasoning.enabled` also pass to the existing Chat
  effort/off-switch rules, where an explicit off-switch wins over an effort. Invalid effort names
  return 400. `reasoning.summary: "auto"|"concise"|"detailed"` mirrors the full trace as one
  summary part. The output item always carries the trace in `content` as `reasoning_text`, and
  `usage.output_tokens_details.reasoning_tokens` reports the generated reasoning tokens.
- `include:["reasoning.encrypted_content"]` adds a replayable opaque blob. This is a hex encoding
  of the trace with the `dsgb10-reasoning-v1.` prefix — encoding, not encryption.
- `text.format` `json_object` / `json_schema` is rendered as the model's Response Format schema
  instruction (the existing encoder's `response_format` support). The model is guided by the
  schema; dsgb10 has no grammar-constrained decoder, so arbitrary schema violations are not
  rejected by the server.
- `include:["message.output_text.logprobs"]` is supported for non-streamed responses only
  (`top_logprobs`). Streaming with this include is rejected with 400, matching SGLang.
- `tool_choice` `auto` and `none` are supported. dsgb10's engine has no grammar hook for hard
  `required` / named constraints: those choices are accepted and rendered as an explicit system
  instruction to call a tool now / call the named tool. This is prompt-level guidance, not a
  decoding guarantee. `parallel_tool_calls:false` adds an at-most-one-tool instruction. Named
  choices must name a declared function/custom tool; `required` needs at least one such tool.
- Custom tools are offered to the model as a one-string `{"input": ...}` function shim. Their
  output item is `custom_tool_call` with the decoded freeform `input`; the grammar format is only
  described to the model, not enforced.
- `truncation` is echoed only (`auto` does not truncate the prompt). `max_tool_calls` is accepted
  and echoed; the engine does not enforce a call count. `user`, `metadata`, `store`, `background`,
  `service_tier` are passed through/echoed as applicable.

## Responses and streaming

The response object has `id` (`resp_` + 128 random bits from `/dev/urandom`), `object:"response"`,
`created_at`, `model`, `status`, `error`, `incomplete_details`, `output`, `usage`, and the
request's echoing fields. Usage has `input_tokens`, `input_tokens_details.cached_tokens`,
`output_tokens`, `output_tokens_details.reasoning_tokens`, `total_tokens`.

SSE uses named `event:` frames with the payload's `type` equal to the event name and contiguous
zero-based `sequence_number`s. It emits created / in_progress, then per-item
`output_item.added` / `.done`, message `content_part.added/done` and `output_text.delta/done`,
reasoning text or summary events, function `function_call_arguments.delta/done`, custom
`custom_tool_call_input.delta/done`, and one terminal `response.completed`,
`response.incomplete` or `response.failed`. There is no `[DONE]`. The stream uses the same
cancellation/backpressure path as chat/completions; client disconnect drops the generator.
For live streaming calls, concatenate the argument or custom-input deltas by item ID and output
index. Strings stream as escaped fragments, non-string JSON values are validated before release,
and noncanonical custom wrappers can require a buffered suffix. Wait for the matching `.done`
events and a successful terminal response before acting. Truncation or a parser error does not
manufacture a completed invocation or add its pending arguments to replay history.

## Store, background and cancel

- Responses are stored only when `store` is true (default true) and the request succeeds or is
  accepted as a background job. The store is in-memory, bounded to 512 terminal responses with a
  one-hour idle TTL; it is not persisted across dsfront restarts and is not shared between
  workers. Stored history includes raw input items and output items; it does not contain images
  separately from the input items.
- `previous_response_id` starts from the stored raw history, which is normalized again and the
  current request's input appended; only the current request's `instructions` apply. Unknown or
  malformed ids give 404/400. `store:false` responses cannot be retrieved or chained from.
- `background:true, store:true, stream:false` returns `status:"queued"` immediately, runs in a
  detached task (status becomes `in_progress`), and stores the terminal result. Poll with GET.
  `background:true` requires `store:true`. Streaming with `background:true` streams inline on the
  same connection (the SGLang compatibility behaviour).
- Cancel is accepted only for queued/in-progress stored responses; it sets `status:"cancelled"`
  and aborts the background worker. Terminal responses are returned unchanged. Foreground
  responses are not in the store while running, so they cannot be cancelled by id; disconnect the
  HTTP request for foreground cancellation.
- GET and cancel require the same bearer/x-api-key auth as create.

## Example

```sh
curl -s http://127.0.0.1:9527/v1/responses -H 'content-type: application/json' -d '{
  "model": "yuelan_qwen_opus_asr_gx_20260421",
  "input": "Reply with READY.",
  "store": false
}'
```

```json
{"model":"...","input":"What is the weather in Paris?","tools":[{"type":"function","name":"get_weather","description":"Get weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"tool_choice":"auto"}
```
