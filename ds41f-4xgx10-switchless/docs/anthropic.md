# The Anthropic Messages API

dsfront answers Anthropic's Messages API besides OpenAI's chat completions, so Claude Code and the
Anthropic SDKs reach the model without a proxy (issue #42):

| route | what |
|---|---|
| `POST /v1/messages` | streamed (`"stream": true`) and not; thinking, text and `tool_use` blocks |
| `POST /v1/messages/count_tokens` | the prompt the same request would be answered with, in tokens; the engine is not involved |
| `GET /v1/models` | the OpenAI list, with Anthropic's fields beside them (`type`, `display_name`, `created_at`, `has_more`, `first_id`, `last_id`) |

The key is taken from `x-api-key` (what an SDK sends with an API key) or `Authorization: Bearer` (an
auth token), on every route. A query string (`?beta=true`) and the `anthropic-version` and
`anthropic-beta` headers are accepted and do not change anything.

## Claude Code

```bash
ANTHROPIC_BASE_URL=http://HEAD:8888 \
ANTHROPIC_AUTH_TOKEN=$(cat ~/api-key) \
ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1017 \
ANTHROPIC_SMALL_FAST_MODEL=DeepSeek-V4.1-Flash-1017 \
claude
```

The model name is not checked (any name is served by the one model), and it comes back in the
answer as the request gave it. Thinking follows Claude Code's own request: it sends `"thinking":
{"type": "adaptive"}` with `"output_config": {"effort": "high"}` by default, which is thinking on at
effort 75. `/effort` changes the effort.

## How a request is read

A request is translated into the chat route's request (`frontend/src/anthropic.rs`,
`to_chat_request`) and answered by the same pipeline: the same chat encoding, effort rules, session
prefix reuse, gate, stop strings and loop guard.

| Anthropic | becomes |
|---|---|
| `system` (a string or text blocks) | the system message, the blocks joined by a blank line; a part that starts with `x-anthropic-` is dropped (Claude Code's billing header, which changes with every request and would otherwise end the reused prefix at the first tokens) |
| a `system` message inside `messages` | a system message where it stands, including [DeepSeek tool updates](#dynamic-tools-in-deepseek-messages) |
| user `text`, `document` (text sources) | the user message's text, blocks joined by a blank line; a PDF document is a 400 |
| user `image` (base64 or url) | an `image_url` part, using the same native vision path as Chat |
| user `tool_result` | a tool message before the user's other blocks; text blocks joined by a blank line, interleaved images preserved, `is_error` written as an `Error: ` prefix |
| assistant `thinking` | the turn's `reasoning_content` (see below); `redacted_thinking` is dropped |
| assistant `text`, `tool_use` | the turn's content and its `tool_calls` (the input as JSON arguments) |
| `tools` (`name`, `description`, `input_schema`) | function tools; server tools (`web_search_*` and the like, a `type` other than `custom`) are skipped |
| `tool_choice` | `none` offers no tools; `auto`, `any` and `tool` offer the active set: the model cannot be forced to call a particular tool |
| `thinking` | `enabled` and `adaptive` switch thinking on, `disabled` off; without it `--thinking` decides. `display: omitted` is not honoured: the reasoning is returned so that it can come back (below) |
| `output_config.effort` | the effort: `low` 50, `medium` the server's `--effort` (75), `high` and `xhigh` 75, `max` 100; without it, `thinking.budget_tokens` picks one (under 4,096 low, under 16,384 medium, under 32,768 high, else max). An effort alone does not switch thinking on |
| `max_tokens` (required), `stop_sequences`, `temperature`, `top_p`, `top_k` | as on the chat route (`max_tokens` capped by `--max-tokens`) |
| `cache_control`, `metadata`, `context_management`, `service_tier` | ignored |

Unknown system blocks are rejected. Unsupported user and assistant blocks are normally skipped; top-level tool updates in those roles are rejected.

## Dynamic tools in DeepSeek Messages

This is a DeepSeek Messages extension, **not** a requirement for ordinary Anthropic clients. The rank-0 frontend on `main` after RC2 accepts it on both `POST /v1/messages` (JSON and SSE) and `POST /v1/messages/count_tokens`. `GET /v1/models` advertises `api_capabilities.anthropic_messages.tool_update: "in-history"`. A client configured for `addition-only` can also send additions and rebuild its baseline on removal.

For example, an agent installs a plugin and discovers a new tool after a tool-result turn. Older frontends replied `400 ... system[0]: unsupported block type tool_addition`. The new frontend renders the new tool at the update, not at the start of the conversation. To try this on a keyless loopback instance:

```bash
curl -sS http://127.0.0.1:8888/v1/messages -H 'Content-Type: application/json' -d '{
  "model": "DeepSeek-V4.1-Flash-1214", "max_tokens": 128, "temperature": 0,
  "tools": [
    {"name":"check_updates", "description":"Check available tools.", "input_schema":{"type":"object","properties":{}}},
    {"name":"weather_now", "description":"Get local weather.", "defer_loading":true,
     "input_schema":{"type":"object","properties":{}}}
  ],
  "messages": [
    {"role":"user", "content":"Check for updates, then get local weather if available."},
    {"role":"assistant", "content":[{"type":"tool_use","id":"u1","name":"check_updates","input":{}}]},
    {"role":"user", "content":[{"type":"tool_result","tool_use_id":"u1","content":"Check complete."}]},
    {"role":"system", "content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"weather_now"}}]}
  ]
}'
```

**Replay rules:**

1. Send one declaration per name in `tools`. Omitted or false `defer_loading` means initially active. True delays the schema until its first addition. Server-managed tools remain unsupported.
2. Append updates as blocks of `role: "system"` **within `messages`**, not in the top-level `system` prompt. `tool` must be a `tool_reference` with the declared `name`. Text and updates can be interleaved. The first activation uses the encoder's system tool template with DSML control tokens.
3. To revoke, append `{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_reference","name":"weather_now"}}]}`. Keep the original declaration, earlier calls and results. A later addition reactivates that name, even if initially active. Removal and reactivation are rendered as explicit system notices; a repeated state is a no-op. They do not repeat or retroactively erase the schema.
4. Resend the full declaration set and update history on each request. No mutable registry is shared between requests. To change a schema, replace the declaration and rebuild the baseline or use a new name. Two different versions under one name in one request are not supported. Unknown references, malformed blocks, duplicate names and non-boolean `defer_loading` return HTTP 400. With `tool_choice: {"type":"none"}` updates are still validated, but tools are not offered.
5. The final active set controls **new calls only**. In a dynamic request, a named `tool_choice` must be active. An inactive or undeclared model invocation fails before its `tool_use` start event (JSON `api_error`, or an SSE `error` if already streaming). The server does not execute client tools. Clients must still validate arguments and permissions before executing a completed call.

**Cache and counting.** Keep the initial declarations, text, tool order and history stable. Late additions need not invalidate an earlier prefix. A changed baseline, truncated invocation, eviction or restart can still cause a cold read. Generation and token counting use the same tool replay and prompt. For text requests compare `count_tokens.input_tokens` with `usage.input_tokens + usage.cache_read_input_tokens` (final `message_delta` for SSE). As before, counting uses placeholders for images, not expanded visual tokens.

Run the [synthetic regression](../frontend/tools/dynamic_tools_test.py) from the repository root. Supply a key file after the URL if required. The optional large test makes two additional generations with 323 → 324 declarations on an isolated **1M** service; it checks actual cache reuse, not just a matching string. Neither test executes any tool.

```bash
python3 ds41f-4xgx10-switchless/frontend/tools/dynamic_tools_test.py http://127.0.0.1:8888 --long-history
# Optional, expensive; run only on an idle test fleet:
python3 ds41f-4xgx10-switchless/frontend/tools/dynamic_tools_test.py http://127.0.0.1:8888 --large-prefix
```

**Four-GB10 check (2026-12-19).** One synthetic 1214 run, temperature 0, on an isolated 1M service. The initial 323-tool prompt had 601,431 tokens and completed a 23-token tool call. After a tool result and a `tool_addition` at `messages[291]`, the prompt had 601,721 tokens; **601,454 reused, 267 new**. This checks preservation of a completed prefix, not a guaranteed hit rate. In the short JSON and SSE cases the model called `weather_now` after activation and reactivation, but not before activation or after removal. Both routes rejected unknown references. No private transcript is required to reproduce the test.

## The answer

- Reasoning is a `thinking` block, text a `text` block, each tool call a `tool_use` block (`toolu_…`
  id, incremental `input_json_delta` fragments). Concatenate `partial_json` in order. Do not execute
  a block before its `content_block_stop`; an interrupted open invocation ends in an error.
  An answer of reasoning alone gets an empty text block after it.
- `stop_reason`: `tool_use` for tool calls, `max_tokens` at the limit, `stop_sequence` (with
  `stop_sequence` naming it) for a stop string, else `end_turn` (also after the loop guard).
- `usage`: `cache_read_input_tokens` are the prompt tokens the session table reused, `input_tokens`
  the rest of the prompt (Anthropic's meaning: the two add up to the prompt),
  `cache_creation_input_tokens` 0, `output_tokens` the reply's tokens. `message_start` carries the whole
  prompt as `input_tokens`; `message_delta` carries the final usage, split.
- Streams: `message_start`, `content_block_start` / `_delta` / `_stop` per block, `message_delta`,
  `message_stop`; `ping` events while nothing else is sent for 5 s (a long prompt being read, or
  waiting for the engine); a failure is an `error` event. Error answers are Anthropic's
  `{"type": "error", "error": {"type", "message"}}`, with the type following the status
  (`invalid_request_error` 400, `authentication_error` 401, `rate_limit_error` 429,
  `overloaded_error` 503 with `Retry-After`, `api_error` 500).

## Reasoning across tool calls, and the cache

DeepSeek's encoding keeps the reasoning of every assistant turn of a conversation that has tools.
The thinking block carries the reasoning to the client with an opaque `signature` (nothing checks
it), and the client sends the block back with the next turn, where it is rendered as that turn's
`reasoning_content`. Together with the tool calls rendered back as the model wrote them, turn N+1's
prompt starts with turn N's prompt and the model's output, byte for byte, so the session table
resumes from all of it: a tool-result turn reads only the tool result
(`anthropic::tests::next_turn_extends_the_last`; on the mock, the `tool_result` turn reuses all of
the previous turn but one token). There is no explicit cache to write: every prompt's longest known
prefix is reused, marked with `cache_control` or not.

Clients rewrite the tool calls they send back. Claude Code drops a leading `cd <cwd> &&` from a Bash
command and puts defaults first in an input (`"replace_all": false` in an Edit). Rendered as sent,
the next prompt would leave the last one inside the model's own output. On the live endpoint, before
this was handled, two of five turns of a Claude Code bug-fix session lost 92 and 228 tokens of the
previous turn that way. So the server remembers the arguments of every tool call it answered with, by
`tool_use` id (the last 16,384 calls, at most 64 MiB of retained string data, in memory: a restart
forgets them). When a call comes back from the same direct TCP peer with that id and tool name, it is
rendered as the model wrote it, whatever the client did to its input; each remembered id is used at
most once per request. The model's history then shows what it actually wrote. The tool's result is
for the client's version, which, for these rewrites, does the same thing
(`anthropic::tests::rewritten_tool_calls_are_rendered_as_written`). With the fix live, a Claude Code
session in which the client rewrote three calls (two Bash, one Edit) reused all of the previous turn
on every turn.

A returned tool id selects remembered arguments, so the ids are unguessable: message ids (which tool
ids extend) come from the OS's entropy (`/dev/urandom`), not from the time and a counter. Forwarded
client headers do not choose the peer. A client whose IP changes falls back to the inputs it sends; a
shared proxy is a single TCP peer, so this is not tenant isolation. Keep an unauthenticated listener on
a trusted network, and treat tool ids as private conversation data.

A client that drops the thinking blocks still gets answers, but its next prompt differs from the
last one where the reasoning was, and only what comes before is reused.

## Testing

`cargo test` covers translation, event sequences, cache prefixes and inactive-call rejection. Set
`DSGB10_TEST_TOKENIZER` to the 1214 tokenizer path to include the token-ID prefix check. Use
`frontend/tools/smoke_test.py` against `dsfront mock-engine` for shared frontend checks, and
`tools/validate/anthropiccheck.py` from the repository root for the ordinary Messages API.
