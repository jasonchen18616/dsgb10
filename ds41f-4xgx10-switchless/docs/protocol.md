# Front-end ↔ rank-0 protocol

The Rust front-end (`frontend/`, binary `dsfront`) owns HTTP, chat encoding, tokenisation, stop
strings, output parsing and session matching. Rank 0 of the engine owns everything that touches the
model: scheduling, prefill, decode, sampling and the per-session KV state. They talk over one Unix
stream socket that rank 0 listens on. The message layouts are in
[`engine/common/frontend_protocol.h`](../engine/common/frontend_protocol.h) (C++, plain structs) and
`frontend/src/protocol.rs` (Rust); this page is the contract.

## Transport

- `AF_UNIX`, `SOCK_STREAM`. Rank 0 creates the socket (default `/tmp/dsgb10-engine.sock`, mode
  0600) and accepts one front-end at a time; a new connection replaces the old one, whose requests
  are cancelled.
- Every frame is an 8-byte header followed by `size` bytes of payload:

  ```
  struct FrameHeader { uint32_t size; uint16_t type; uint16_t reserved; };   // little-endian
  ```

- Payloads are a fixed struct (a multiple of 8 bytes) followed by arrays in the order given below.
  All integers are little-endian, floats are IEEE `float`. There is no padding between arrays.
- Both sides send `HELLO` first and close the connection if the other side's `version` differs.
- Version 1: on `HELLO` from rank 0 only, header `reserved` bit 1 (`0x0002`) advertises
  paged image submission and bit 0 (`0x0001`) advertises `VISION_LOOKUP`. Prefer paging,
  else use legacy leases with optional lookup. Do not reuse capabilities across connections.
- Either side may close the socket at any time. The front-end reconnects with backoff and fails the
  requests that were in flight; rank 0 cancels everything the old connection submitted.
- The socket readers run independently of prefill and image processing. Frames from rank 0 for
  different requests interleave freely, but for one request all `TOKENS` come before its `DONE`.

## Messages

Front-end → rank 0

| type | name | payload |
|---|---|---|
| 0x01 | `HELLO` | `{u32 version; u32 reserved}` |
| 0x02 | `SUBMIT` | `SubmitHeader`, `u32 stop_ids[n_stop_ids]`, `u32 prompt[n_prompt]` |
| 0x03 | `CANCEL` | `{u64 req_id}` |
| 0x04 | `RELEASE` | `{u64 session_id}`: the front-end will not continue this session; free its state |
| 0x05 | `VISION_PREPARE` | `{u64 id; u32 h, w, npatches, reserved}`, bf16 patches `[h*w][588]` |
| 0x06 | `VISION_RELEASE` | `{u64 lease}`: drop one unused grant on this connection (idempotent) |
| 0x07 | `VISION_LOOKUP` | `{u64 id; u32 count, reserved=0}` then `count` × `{u32 rows; u8 digest[32]}` |
| 0x08 | `VISION_SUPPLY` | `{u64 req_id, ticket; u32 index, status}`, then BF16 patches or a bounded error |

Rank 0 → front-end

| type | name | payload |
|---|---|---|
| 0x81 | `HELLO` | `{u32 version; u32 max_context; u32 vocab_size; u32 eos_id; u32 max_sessions; u32 name_len}`, `char name[name_len]` |
| 0x82 | `TOKENS` | `{u64 req_id; u32 n; u32 flags}`, `u32 ids[n]`, then `f32 logprob[n]` if `flags & 1`, then `n * n_top` pairs `{u32 id; f32 logprob}` if `flags & 2` |
| 0x83 | `DONE` | `DoneHeader`, `char error[error_len]` |
| 0x84 | `VISION_RESULT` | `{u64 id; u32 rows, status, error_len, reserved; u64 lease; u8 digest[32]}`, then `error_len` bytes |
| 0x85 | `VISION_LOOKUP_RESULT` | `{u64 id; u32 count, status}` then `u64 leases[count]` |
| 0x86 | `VISION_NEED` | `{u64 req_id, ticket; u32 index, reserved=0}` |

`IMAGES | REUSE_CAP | IMAGES_PAGED` (`8 | 32 | 128`, never `64`) appends `u32 count`, then
all `count` spans `{u32 start, rows; u64 hash}`, then all `count` descriptors
`{u32 h, w; u8 sha256[32]}`. These follow the prediction, if any. The envelope permits
1..min(16384, n_prompt/3) occurrences. The 64-bit hash is informational. Each descriptor
identifies original image bytes and patch grid, not a URL, disk path, lease or tensor address.
Validate sorted, non-overlapping spans over image tokens with a trailing position left for text;
`rows = ceil(h/3) * (ceil(w/3)+1) + 2`, at most 1100; `1 <= h*w <= 16384`.

Rank 0 chooses `q` before pulling anything. A source not covered by KV and missing from RAM and
disk triggers `VISION_NEED` with a zero-based index and unique connection-local ticket. For status
0 the matching `VISION_SUPPLY` carries exactly `h*w*588` little-endian BF16 values. For status 1
it carries 1–1024 bytes of error text. No extra length word. One outstanding pull per connection;
each has a 30-second deadline. A stale ticket cannot fill a different request. A page is staged
in full before initiating its collective; failed staging discards the flight's partial state.
Sources are retained through any later replays until `DONE`, cancellation or disconnect. A warm
turn may complete without any `VISION_NEED`. See [paging](native-vision.md#paged-image-history).

`VISION_LOOKUP` asks for 1–100 previously observed SHA-256 digests of **output rows**, each
paired with the original row count. Status 0 returns a fresh one-use lease per hit (including
repeated keys) or zero for each miss, in order. Status 1 grants nothing (all zeros): insufficient
lease slots or IDs. Only misses need `VISION_PREPARE`. With `IMAGES | IMAGES_LEASE` (`8 | 64`),
`SUBMIT` appends the span table and the ordered leases instead of inline rows. Bit 32 caps prefix
reuse at `prefix_hint`. Never submit or release grants on a replacement connection. See
[native vision](native-vision.md#protocol-and-leases) for the full lifecycle.

```
struct SubmitHeader {            // 72 bytes
  uint64_t req_id;               // unique per connection, chosen by the front-end
  uint64_t session_id;           // KV state to continue (or create); never 0
  uint64_t base_session_id;      // 0, or a resident session a new one may start from (see below)
  uint64_t seed;                 // used when flags & SEED, otherwise rank 0 picks one
  float    temperature;          // 0 = greedy
  float    top_p;                // 1 = off
  uint32_t top_k;                // 0 = off
  uint32_t max_new_tokens;       // >= 1; the front-end has already clamped it to the context
  uint32_t flags;                // 1 SEED, 2 KEEP, 4 LOGPROBS, 8 IMAGES, 16 PREDICTION, 32 REUSE_CAP, 64 LEASE, 128 PAGED
  uint32_t n_top_logprobs;       // 0..20, with LOGPROBS
  uint32_t prefix_hint;          // prompt tokens the front-end expects to match the session
  uint32_t n_stop_ids;           // token ids that end generation (the front-end sends EOS here)
  uint32_t n_prompt;             // >= 1
  uint32_t reserved;             // with PREDICTION: the number of prediction token ids after prompt[]; else 0
};

struct DoneHeader {              // 56 bytes
  uint64_t req_id;
  uint32_t reason;               // 0 STOP, 1 LENGTH, 2 CANCELLED, 3 CONTEXT, 4 ERROR
  uint32_t prompt_tokens;        // n_prompt
  uint32_t cached_tokens;        // prompt tokens whose KV was reused, not computed
  uint32_t completion_tokens;    // ids sent in TOKENS frames for this request
  uint64_t queue_us;             // SUBMIT received → prefill started
  uint64_t prefill_us;           // prefill started → first token sampled
  uint64_t decode_us;            // first token → DONE
  uint32_t error_len;
  uint32_t reserved;
};
```

## Requests

- Every `SUBMIT` gets exactly one `DONE`, also when it is rejected, cancelled or fails. `TOKENS`
  frames carry the sampled ids in order, as soon as they are accepted (a speculative step may send
  several at once). A sampled stop id is sent as the last token and ends the request with `STOP`.
  `LENGTH` means `max_new_tokens` ids were sent, `CONTEXT` that the context window is full.
- `CANCEL` for a finished or unknown `req_id` is ignored. Cancelling is how the front-end ends a
  request on a stop string, on a repetition loop, or when the HTTP client goes away. Late ids
  are not streamed to the client; cleanup can count them to verify `DONE`.
- Rank 0 may reject a `SUBMIT` (prompt longer than the context, bad arguments, out of memory) with
  `DONE{reason = ERROR}` and a message, and no `TOKENS`.
- Sampling: `temperature` scales logits; then `top_k`, then `top_p` filter; the seed makes a request
  reproducible on its own (one RNG stream per request). Greedy (`temperature == 0`) ignores the rest.
- With `LOGPROBS`, `TOKENS` carries the log-probability of each sampled id under the distribution it
  was sampled from (after temperature, before top-k/top-p), and, if `n_top_logprobs > 0`, the top
  ids of that distribution. The mock engine sends zeros.

## Sessions and exact prefix reuse

DESIGN decision 6: a new turn continues from the state its conversation left behind.

- A session is rank 0's KV state (global KV, compressed KV, SWA window) for one token history,
  keyed by `session_id`. After a request with `KEEP` ends, however it ends, the session holds the
  history whose KV was computed: the prompt (or the part of it prefilled before a `CANCEL`) and the
  generated ids except the last sampled one. A request that ends with `ERROR` leaves the session
  undefined; the front-end then `RELEASE`s it.
- On `SUBMIT`, rank 0 looks up `session_id`. If it is resident, rank 0 computes the longest common
  prefix (LCP) of the session's history and the new prompt, keeps the state up to the latest position
  at or before the LCP that it can rebuild exactly (the live rings, the end snapshot or a window
  snapshot: [engine.md](engine.md#serving), "Exact reuse"), and prefills the rest. `cached_tokens` in
  `DONE` reports the reused length. If the session is not resident and `base_session_id` is, rank 0
  may start the new session from the base's state up to their LCP (a fork); otherwise it is a cold
  prefill. Either way the session then holds the new history. When device memory runs short, sessions
  leave the store least recently used first, to each rank's disk tier (`--disk-gib`, default 32 GiB),
  and come back from it on their next request; only a session dropped from the disk tier, or any
  evicted session with `--disk-gib 0`, comes back cold. The encoder-side SWA bounded replay first planned here is not
  built ([correctness review](review/correctness.md)).
- The front-end never has two requests in flight on one `session_id`, and it only sends `RELEASE`
  for sessions it will not name again. `prefix_hint` is advisory **unless** bit 32
  (`FLAG_REUSE_CAP`) is set. Then both disk preflight and the initial restart must cap their
  own ID comparison at that value. This applies even to text without an image payload.

How the front-end picks the session and the token ids (frontend/src/session.rs):

1. The prompt is rendered to text with the chat encoding. Clients such as pi send no session id,
   so the front-end compares the text with the text of each recent session (prompt text plus the
   text of the generated ids) and takes the one with the longest common prefix.
2. Token ids for the shared part are the session's own ids, i.e. what the model actually saw and
   generated, not a re-tokenisation of the text (BPE of generated text often differs from the
   sampled ids). The cut is the last position, within the shared text, that is a token boundary in
   the session's ids and sits next to an added token (`<｜User｜>`, `<｜end▁of▁sentence｜>`, `</think>`,
   ...) in the new text, so the rest tokenises exactly as it would on its own. The rest is
   tokenised normally.
3. If the shared text covers the session's prompt (a continuation, a regeneration, or a turn whose
   last reasoning was dropped by the encoding), the request continues that session. If it shares
   less (another conversation with the same system prompt, or an edited earlier turn) the request
   gets a new session id with `base_session_id` set, so the old conversation keeps its state.
4. Ordinary text may fork from busy text. Requests involving image KV only consider idle
   candidates. Image-to-image reuse checks every intersecting span's position, length and
   fingerprint; an incompatible image ends the reusable prefix, even if its token IDs agree.
   Changing kind always forks under a new ID. Only the identical text before the first added
   or removed image can be reused. Never continue a text session in place as an image session,
   or vice versa: the original kind must remain unambiguous for outstanding forks and cancels.
5. The 1214 path compares final token IDs directly. On legacy encodings the byte cut above is
   computed first, independently of KV selection. The saved frontend table can contain more
   histories than rank 0 restored; when comparing ID prefixes we discount unconfirmed saved
   candidates by `min(prefix / 16, 128)` tokens, preferring a current candidate on a score tie.
   The discount affects ranking only, not the submitted IDs or actual verified reuse cap. It
   cannot guarantee residency. Only `DONE.cached_tokens` reports the actual hit.

With tools present the encoding keeps every turn's reasoning, so an agent loop (assistant tool
call → tool result → assistant ...) re-sends exactly the history that is in the KV state, and each
turn prefills only the new tool results. Without tools, thinking-mode history drops the previous
reasoning, so a turn reuses the prefix up to the previous assistant message.

### Interrupted turns

`CANCEL` stops a request. `RELEASE` frees the session, including valid input snapshots. For a
disconnect during an image-history turn or an open tool block, the frontend now sends `CANCEL`
without immediately sending `RELEASE`. Ordinary interrupted plain text keeps its existing path.

- The HTTP request lets go of its gate pass and image sources. A bounded cleanup task counts late
  `TOKENS` without parsing or emitting them. The session is unavailable, even as a fork parent,
  until confirmation. A matching rendered prompt stem can wait up to 500 ms before planning;
  it is **not** evidence of a KV match. After that the ordinary planner may choose another source.
- A queued cancellation also reports the full input length. Require at least one sampled ID,
  matching request, input and sent counts, a valid cached count and a non-error `DONE`. A normal
  end can race the disconnect. Fail closed on missing or inconsistent confirmation, connection
  loss, timeout (3 s) or cleanup saturation (16 pending). Do not promote late events after timeout.
- On success, store only the input IDs and original image marks (text for text-only tools), not
  the interrupted answer. An incomplete tool block or cancelled image turn ending with the HTTP
  client still attached uses the same checkpoint rule. Parser and engine errors still discard
  the session. Text-only prompt checkpoints also set `FLAG_REUSE_CAP` on reuse or fork, including
  after restoring the text index. Rank 0 remains responsible for choosing a valid restart point.
- Look for `interrupted: ... indexed input only`, then the next request's `restart:` and actual
  usage. A retry may fork from a slightly earlier snapshot if the client omits the partial answer
  and changes the prompt ending. Image indexes are not persisted across frontend restarts. There
  is no automatic replay of a cancelled tool or modification of Responses history semantics.

From the project directory on a **test** host, use the matching 1214 tokenizer. The first check
starts a scripted local peer. The others require an isolated loopback service with native vision:

```sh
python3 frontend/tools/cancel_protocol_test.py frontend/target/release/dsfront "$DSGB10_TEST_TOKENIZER"
python3 tools/vision/cancel_resume_test.py --base http://127.0.0.1:19528/v1 --api both
python3 tools/vision/cancel_resume_test.py --base http://127.0.0.1:19528/v1 --api both --drop-partial
python3 tools/vision/cancel_resume_test.py --base http://127.0.0.1:19528/v1 --tokens 580000
```

## Front-end behaviour that rank 0 can rely on

- Prompts start with `<｜begin▁of▁sentence｜>` (id 0) and are at most `max_context - 1` tokens;
  `max_new_tokens` is clamped so that prompt + output fits `max_context`.
- `stop_ids` always holds EOS (1) unless the client asked to ignore it.
- Stop strings, repetition loops and client disconnects end a request with `CANCEL`.

## Testing without the engine

`dsfront mock-engine --socket PATH` is a rank 0 stand-in: it speaks this protocol, keeps sessions
(and reports `cached_tokens` from the LCP), and streams scripted text built from the prompt:
reasoning when the prompt ends in `<think>`, a short answer that quotes the last user message or
tool result, and a DSML tool call when the last user message contains `MOCK_TOOL <name> <json
arguments>`. `MOCK_LOOP` makes it repeat itself (to test the loop guard) and `MOCK_LONG <n>`
streams n filler tokens.
A `SUBMIT` with a prediction (`FLAG_PREDICTION`, copy drafts: [copy.md](copy.md)) carries the client's predicted
output as token ids right after `prompt[]` (before an image part), their count in the header's `reserved` word.
The ids only ever serve as drafts. Only requests with a prediction set the flag, and only a front-end started with
`--prediction`; every other `SUBMIT` is the frame of before.

A `SUBMIT` with images (`FLAG_IMAGES`) is taken under the checks rank 0 applies to its image part
(1 to 100 spans of 3 to 1100 rows, exactly the spans' rows after them) and with its spans on the
prompt's image placeholders; the rows themselves do not change the scripted answer. With a stand-in
for the image encoder this tests image requests end to end without a GPU.

[`engine/common/frontend_echo_engine.cpp`](../engine/common/frontend_echo_engine.cpp) is the same
loop on the C++ side, written against `frontend_protocol.h` alone: it answers each `SUBMIT` with the
last 8 prompt ids reversed plus EOS, which checks the header against the Rust side end to end
(`stop`/`length` reasons, usage counts, streaming) and is a starting point for rank 0's socket
thread.
