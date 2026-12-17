# Vision input (image_url / image parts)

> **Current image path:** still images now use [KV-aware paging](native-vision.md#paged-image-history)
> with the native CUDA ViT/aligner. The 100-image limit below is historical. The PyTorch sidecar (`--vision-addr`) is no longer
> used for images. See [native-vision.md](native-vision.md) for the current architecture, limits,
> caches and verification. This page is kept for the original sidecar design and for the legacy
> video-frame path.
>
> **Update 2026-12-17:** the front-end `--max-image-rows-in-flight` estimate gate described below
> no longer exists. Native image rows are immutable shared blocks (cache/lease/request share
> references) admitted by an engine ledger of actual unique resident rows; see
> [native-vision.md](native-vision.md#caches-and-memory). The text below describes the retired
> sidecar path.

DeepSeek-V4.1-Flash-1017 ships a vision tower (`vision.*`, `aligner.*`, `image_start/newline/end`, 259 tensors,
~0.4B parameters) and per-layer image routing biases (`ffn.gate.bias_vl`). This build serves it with no change to
the text path: text requests run the same code, the same kernels and the same memory as before.

## Design

```
client --image_url/base64--> dsfront --records--> vision encoder (tools/vision, torch, 127.0.0.1:18950, ~1 GB GPU)
                                  <--span rows (bf16 [rows][5120])--
dsfront: placeholder <｜deepseek_image｜> -> rows x 129264, SUBMIT flag 8 + spans + rows --> rank 0 --kCmdImages--> ranks 1-3
engine prefill chunk: embed, then inject the span rows (4 hc copies); span rows route with bias_vl; Engram dead on spans
decode: untouched (no flag, no branch, same graphs)
```

- **Encoder** (`tools/vision/vision_encoder.py`) imports the checkpoint's own `inference/vision.py` and
  `inference/image_processor.py` (mounted read-only), so preprocessing (min 544x544 pixels, gray padding,
  (x/255-0.5)/0.5, patch 14, 2D RoPE, 3x3 aligner, <= 1024 tokens per image) and the span layout
  `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]` are the publisher's. It returns every row of
  the span, delimiters included (the learned vectors). One shim: the reference calls
  `scaled_dot_product_attention` on 3D strided views, which only PyTorch's MATH backend accepts (42 ms per layer at
  3.8k patches on GB10); the shim passes contiguous 4D views and gets the flash kernel (0.65 ms), same values to
  bf16 rounding. http(s) URLs are fetched with a size cap and only from public addresses (no SSRF into the LAN).
  The encoder process keeps a bounded in-memory LRU of the encoded span bytes by SHA-256 of the raw image
  (`VISION_CACHE_MIB`, default 1024 here vs upstream 128; `VISION_CACHE_MAX_ENTRY_MIB` default 16; 0 disables;
  cleared below 4 GiB host MemAvailable). A hit returns the identical bf16 row bytes and counts against
  `--max-rows` exactly like a miss; a miss runs the same measure + ViT/aligner path.
- **dsfront**: with `--vision-addr HOST:PORT`, `image_url` and `image` parts are accepted (without it they are
  refused as before). The chat encoding already wrote one placeholder per image (encoding.py's rules). An image
  request gets an image session (SessionKind::Image) in the same table and is submitted with FLAG_KEEP;
  text-only requests match only text sessions and image requests only image sessions. An image history records
  each span (start, rows) and a SHA-256 fingerprint of the exact bf16 rows sent. A candidate is reused only when
  every image span and fingerprint in the token-ID prefix being compared is identical, so an appended new image
  (`[A] -> [A, B]`) reuses the old image-span prefix. A changed, reordered or removed image rejects that
  candidate entirely and starts a fresh session with base 0: the engine's LCP compares token ids only (every
  image position is IMAGE_TOKEN_ID), so naming an old session across a changed image would reuse its stale KV.
  Only an idle image session is continued in place; image requests never fork from a base_session_id (the engine
  reads a fork base's LIVE history, which may include an in-flight turn's new image rows). A busy or partial
  image candidate is skipped and gets a fresh cold session. On the SUBMIT, only spans that intersect the
  prefill `[q, n)` are sent with their rows: a request that reuses the whole image prefix sends 0 spans/0 rows,
  an appended new image sends only its span/rows, and a span crossing q is sent whole. The full span list is
  still used for Engram masking and token-delta matching. Image sessions are in memory only: the session-table
  save skips them, so after a restart image turns start cold. Text session reuse is unchanged.
- **Protocol**: `SubmitFlags::kFlagImages = 8`; after `prompt[]`: `u32 n`, `ImageSpan {u32 start, u32 rows,
  u64 hash}[n]`, then the rows. A text SUBMIT is byte-identical to before.
- **Engine**: rank 0 checks that every span covers image ids only, broadcasts the spans/rows that intersect the
  selected prefill `[q, n)` (`kCmdImages`, ~25-45 ms for 200-450 rows), and marks span positions -1 in the
  Engram history. Fully reused spans (end <= q) are not broadcast again; the state at q already holds their
  KV. The prefill chunk embeds as
  before, then overwrites the span rows; the MoE router reruns `router_topk` with `bias_vl` on span rows only
  (model.py `Gate`); Engram's value contribution is zeroed on span rows and their n-grams are dead
  (model.py `token_mask`), via the existing `live` rule in `hash_positions` (a negative id is dead). Span rows always
  take the chunk path (the small-rows step path has no injection). After the prompt, the spans are cleared.
  Every new line of engine code is behind `!img_span.empty()` or the flag.

The served checkpoint's vision tensors and `bias_vl` are byte-identical to stock 1017.

## Measured (2026-11-07, 4x GB10, same scripts as the 05f572f gates)

Text, test build vs the live 05f572f gate runs:

| bench | 05f572f | + vision | |
|---|---|---|---|
| chat c1 (9-run median) | 79.7 | 81.9 | noise |
| code c1 (9-run median) | 138.4 | 144.4 | noise |
| abbench chat / code c1 | 78.1 / 133.8 | 77.8 / 139.7 | noise |
| code c4 / c8 / c16 (copies) | 222.1 / 330.4 / 438.4 | 238.0 / 333.7 / 438.0 | |
| 16 distinct users | 367 | 380.4 | |
| agent load (8 x 80-300K) | 259.9 | 265.9 | |
| prefill 32K | 10.0k tok/s | 10.04k tok/s | |
| needle 948K | 3/3, 9.56k tok/s | 3/3, 9.70k tok/s | |
| qeval c4 / c16 | 71 / 71 of 75 | 71 / 72 of 75 | |
| session store, slots | 12 GiB, 16 (4 at 1M) | 12 GiB, 16 (4 at 1M) | |

Images (15 checks, temperature 0, through the OpenAI API): 10 known-answer images (OCR sign, receipt, red circle
count, squares/triangles count, bar chart, table, code screenshot, flag colours, arithmetic, position), two images in
one request, an image after 28K tokens of text with a fact in the middle, an http URL, a broken image (400), and a
text request afterwards: 15/15 on the test port and 15/15 through the public gateway.

| | per image |
|---|---|
| encoder (warm) | 100-160 ms for 200-450 tokens; ~0.4-0.55 s for the first image after a start |
| TTFT added vs the same question without the image | 0.17-0.34 s (median ~0.26 s) test port; 0.18-0.47 s public |
| rows per image here | 214-460 tokens (max 1024) |

Concurrency, 8 distinct text users decoding 512 tokens, one request fired 4 s in (2 runs each):

| | text per-user tok/s | during that request's prefill | after it |
|---|---|---|---|
| no extra request | 43.1 / 43.0 | - | - |
| + image request (455 tokens) | 40.9 / 40.9 | 20.2 / 16.2 | 43.05 / 43.05 |
| + text request of the same length (control) | 41.1 / 41.1 | 22.0 / 20.8 | 42.1 / 42.1 |

An image costs the text users what a text prompt of the same token count costs, only while it prefills.

## Memory

Encoder on rank 0's box: 0.95 GiB of GPU memory (bf16 weights + activations), ~0.4 GiB host RSS. Rank 0's free
device memory at ready 11.15 -> 10.31 GiB; the session store reservation (12 GiB on every rank, the smallest offer
across ranks) and the slot layout are unchanged. Workers are untouched.

## Running it

Each chat-completions request accepts up to **100 images across all messages**, including prior
turns. Image URLs and base64 data URLs are supported. The JSON body limit is 64 MiB unless
`dsfront serve --max-body-mb N` raises it (a larger body is answered 413); image tokens
and text must together fit the context window. Images are encoded sequentially. The encoder and
engine frame limits include room for all 100 images' embedding rows. Large image batches take
longer than single-image requests; the encoder timeout scales with image count to allow URL fetches.

Memory follows image **tokens**, not the number of images. Every image token is one embedding row of
10 KiB (bf16 x 5120) in the encoder's reply, again in the front-end and again in rank 0's request, on
the box that also holds rank 0's weights. A 768 x 768 picture is about 380 rows; the largest an image
gets is 994. Measured on 4 Sparks with the engine up: 100 pictures of 383 rows (38,300 rows) took about
2 GB on rank 0's box; 40 full-size images (39,760 rows) took its free memory from 11.6 to 8.4 GiB, and
100 full-size ones (99,400 rows) would have exhausted it. So the rows of all the images of one request
are capped as well: **40,000 by default**, `dsfront serve --max-image-rows N` (up to 110,000, which is
what the frame limits have room for) and the encoder's `--max-rows N`; the lower of the two applies.
A request over the cap is answered 400 (`at most 40000 image tokens per request ...`) from the
encoder's reply header, before the front-end reads or allocates any row and before anything reaches
the engine; an encoder with `--max-rows` also stops at the image that crosses it, before the ViT runs on that image (its rows are known from its size). Raise both
flags together, and only with the memory to spare: budget 50 to 80 MiB of rank 0's box per 1,000 rows
of one request (the two measurements above, taken before the front-end's copies of the rows were
halved; expect less), times the image requests in flight.

Image requests in flight are limited together as well: `--max-image-rows-in-flight N` (80,000: two
requests at the default cap; not below `--max-image-rows`). A request with images takes its share
before anything is done for it: first the most its images can take (1,100 rows each, at most the
request cap), then, once the encoder has answered, what they do take; it gives the share back when it
ends, however it ends. A request that does not fit is answered at once with 429, `Retry-After: 5` and
a message that says how much is held; it is not queued, because a queued request is its body held in
memory while it waits (inline images are megabytes), and OpenAI-style clients retry a 429 after
`Retry-After` by themselves. A clip's frames count like images (they are image parts by then; the
decoding before that is one clip at a time in the encoder). Text requests are never counted, delayed or refused by this limit. What it
does not bound: the bodies of requests while they are being received and parsed, which is what
`--max-body-mb` is for.

What a request costs in the front-end itself, as peak resident memory over idle (mock engine and a
stand-in encoder, no GPU):

| request | before | now |
|---|---|---|
| rows: 100 pictures of 383 rows (374 MiB of rows), peak | 1,496 MiB (4.0x) | 748 MiB (2.0x) |
| rows: resident after the request | 375 MiB | 1 MiB |
| body: 60 MiB with 20 inline images, peak | 716 MiB (12x) | 444 MiB (7.4x) |
| body: while the encoder works | 476 MiB (7.9x) | 295 MiB (4.9x) |

The rows are read from the encoder into the SUBMIT's image part directly and exist once more only
while the frame is written. A body of inline images is still copied while its request is prepared
(the bytes, the parsed JSON, the converted messages, the image records, the encoder's request), which
is why the body limit stays at 64 MiB unless `--max-body-mb` raises it. Images given by URL cost the
front-end nothing of this: the encoder fetches them.

The encoder's request limits have CPU tests that need only torch (no model, no GPU):
`python3 -m unittest discover -s tools/vision -p test_encoder_limits.py -v`.

```
docker run -d --name dsgx10-vision --restart unless-stopped --gpus all --net=host --memory=6g -e VISION_PRELOAD=1 \
  -v $MODEL:/model:ro -v $PWD/tools/vision:/app:ro --entrypoint python3 <image with torch + PIL + safetensors> \
  /app/vision_encoder.py --host 127.0.0.1 --port 18950 --max-images 100
dsfront serve ... --vision-addr 127.0.0.1:18950
```

If the encoder is down, image requests answer 503 and text requests are unaffected. Tests: `tools/vision/imgtest.py`
(correctness + TTFT), `tools/vision/conc_img.py` (8 users + one image / text control).

For a running vision-enabled endpoint, the 100-image smoke test generates numbered OCR cards
locally (Pillow and a TrueType font required), checks the first and last image of the full batch,
verifies that 101 images and broken image bytes return 400, and checks text afterwards:

```bash
python3 tools/vision/smoke_100.py http://127.0.0.1:PORT/v1/chat/completions --key-file ~/api-key --output vision-100.json
```

Omit `--key-file` for an unauthenticated test server; `--font PATH` selects another font.

## Video input

Chat-completions requests also accept `video_url` content parts. Public HTTP(S) URLs and base64
data URLs work, for example:

```json
{"messages": [{"role": "user", "content": [
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,...", "max_frames": 32}},
  {"type": "text", "text": "Describe what happens in this clip, in order."}
]}]}
```

The encoder needs PyAV (`av`) as well as the image dependencies. It samples up to 32 frames per clip
by default, uniformly from the start through the end; `max_frames` accepts integers from 1 to 100.
For several clips, the available frame budget is divided between them. Video frames and still
images together share the 100-image limit across all messages. Each frame is resized to fit within
768x768 pixels and is inserted as an image with its timestamp and the clip duration, preserving
its place in the conversation. Frame extraction runs in a separate process with a 60-second timeout.
Clips are limited to 128 MiB (`--max-video-bytes`). A clip sent inline as base64 must also fit the
HTTP JSON limit, 64 MiB unless `dsfront serve --max-body-mb N` raises it (about 47 MiB of video at
the default); larger clips go by URL. Nested media protocols are disabled,
and video URLs use the same public-address-only fetch rules as images.

Video frames are images to everything after the decoder, so they count against the cap on a
request's image tokens (`--max-image-rows`, 40,000 by default; see above) together with its still
images. A frame is at most 768x768, about 380 tokens, so a clip alone stays under the default cap
even at 100 frames (the 32-frame default is 7,000 to 12,000 tokens); a clip next to many large images
may not, and is then answered 400 like any request over the cap.

This is visual video analysis through the existing vision tower. Audio tracks are ignored. Streaming
and non-streaming chat requests both work; video decoding happens before generation starts.

A clip that cannot be used is answered 400 in plain words: `cannot read the video: not a readable
video` for anything the decoder cannot open (corrupt or truncated files, playlists, other formats),
`the clip has no video stream`, `video url must be a data: URL or http(s)`, `video URL host H is not
a public address`, `could not fetch the video from its URL`. The decoder's and the libraries' own
error text goes to the encoder's log, not to the client.

CPU-only decoder tests (PyAV and Pillow required; `test_video_errors.py` also needs torch, CPU only):

```bash
python3 -m unittest discover -s tools/vision -p test_video_frames.py -v
python3 -m unittest discover -s tools/vision -p test_video_errors.py -v
```

For a running endpoint, test a local clip with streaming and non-streaming requests, bad inputs,
the shared frame budget, then ordinary image and text requests:

```bash
python3 tools/vision/smoke_video.py http://127.0.0.1:PORT/v1/chat/completions clip.mp4 --key-file ~/api-key --output video-results.json
```

With a clip showing known codes in successive scenes, add `--expected 1111 2222 3333` to assert
their order. The live smoke script needs Pillow; generating or decoding clips on the client is not required.

## Limits (v2)

- Image prefix reuse is append-only for a conversation whose earlier images are unchanged. A changed,
  reordered or removed earlier image falls back to a cold fresh session: the engine has no enforced reuse cap
  (prefix_hint is advisory), so it cannot safely reuse only the prefix before the edited image.
- Image requests only continue a finished, idle image session in place; they never fork from a
  base_session_id. A concurrent (busy) or partially matching image conversation starts cold.
- Image sessions are not saved across a restart (text sessions are).
- Images are encoded one at a time on one GPU; no batching across requests.
- `input_image` (Responses API) and audio parts are refused.
