# dsbg10 Responses API black-box tests

Standalone client for the `/v1/responses` endpoint. It uses only Python's
standard library (`urllib`) plus Pillow for the optional image probe; there is no
OpenAI SDK dependency. It never starts, stops, or edits the service.

## Run

```powershell
cd ds41f-4xgx10-switchless/frontend/tests/responses
python responses_e2e.py
python responses_e2e.py --stream-only --timeout 30
python responses_e2e.py --select nonstream_text,tool_roundtrip
python responses_e2e.py --include-optional
python responses_e2e.py --list
python responses_advanced.py --base-url http://127.0.0.1:19527/v1 --model YOUR_MODEL
python responses_stream_advanced.py --base-url http://127.0.0.1:19527/v1 --model YOUR_MODEL
python responses_reasoning_controls.py --base-url http://127.0.0.1:19527/v1 --model YOUR_MODEL
```

Defaults: `--base-url http://127.0.0.1:9527/v1`, `--model
yuelan_qwen_opus_asr_gx_20260421`, `--timeout 180`. Other flags:
`--api-key` (optional Bearer token), `--no-chat-template-kwargs` (omit the
optional `{"thinking": true}` hint in the reasoning test).

Exit status is `0` when no selected test fails (PASS or SKIP), otherwise `1`.
Each test prints `PASS`, `FAIL`, or `SKIP` with a concise reason.

## Coverage

Core tests (default):

- `nonstream_text`: `instructions`, message item + `output_text`, completed,
  `usage.input_tokens` / `usage.output_tokens`, and the instructed marker.
- `stream_text`: SSE `Content-Type`, named events matching `payload.type`,
  strictly increasing integer `sequence_number`, required created/in-progress/
  output-item/text lifecycle, and final text equal to accumulated deltas.
  A failure prints the complete raw SSE event sequence.
- `reasoning`: sends `reasoning.effort=low` plus, by default,
  `chat_template_kwargs.thinking=true`. If a 400/422 rejects the optional kwargs,
  it retries once without them. A reasoning output item or reasoning stream
  event is validated when exposed; no reasoning surface is tolerated with PASS.
- `tool_roundtrip`: flat Responses function tool schema + `tool_choice=auto`,
  validates `function_call` (`id`, `call_id`, `name`, JSON-string `arguments`
  against the schema), feeds `function_call_output` with the same `call_id`, and
  expects a final message. SKIP if the model chooses a message instead.
- `store_chain`: `store=true`, response id, GET `/v1/responses/{id}` equality,
  and `previous_response_id` with a short second input that must recall a
  codeword from the first turn.
- `unknown_id_404`: GET a random unknown response id must return HTTP 404.

Optional probes (`--include-optional`, or explicitly via `--select`):

- `image_input`: sends `tiny_red.png` as an `input_image` data URL and expects
  the answer `red`. Known-unsupported HTTP errors SKIP.
- `background_cancel`: starts a long `background=true` request, cancels it, and
  checks `cancelled` via cancel and GET. SKIP if unsupported or if it finishes
  before cancellation can be exercised.

`--stream-only` runs only `stream_text`. `--select` accepts a comma-separated
list and can name optional tests directly.

## Files

- `responses_e2e.py` — the complete client/test suite (no local dependencies).
- `tiny_red.png` — 32x32 solid red PNG fixture for `image_input`.

The extra `input_image` test uses Pillow and is optional because it is beyond
the required text/tool/state coverage. The fixture can also be reused in a
manual curl request.
