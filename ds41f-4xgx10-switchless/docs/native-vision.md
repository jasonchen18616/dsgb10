# Native in-engine vision (ViT + aligner)

DeepSeek-V4.1-Flash image input running inside the `dsgb10_rank` engine process: a 32-layer
vision transformer + 3x3 aligner in CUDA, with Pillow-compatible pre-processing in the Rust `dsfront` and no
PyTorch / Python / Docker sidecar on the serving path.

Implemented on the `ds41f-4xgx10-switchless` tree on 2026-12-16 (`main` at `c2f187a` at the time of
this note). The older [vision.md](vision.md) describes the previous external-encoder design; its
numbers and `--vision-addr` instructions for images are superseded by this file. (The legacy
video-frame path is the exception: it still uses `--vision-addr`.)

## At a glance

```
POST /v1/chat/completions | /v1/messages | /v1/responses
        │  (message images, Anthropic tool_result images, Responses function_call_output images)
        ▼
dsfront  Rust: content normalisation, URL fetch with SSRF checks, SHA-256 of raw image bytes
        │  known: T_VISION_LOOKUP -> fresh leases for hits (no patches)
        │  new/missed: patch LRU or Pillow-compatible decode/resize + bf16 patchify
        │              T_VISION_PREPARE: bf16 patches [n_vit_h*n_vit_w][588] + grid
        ▼
dsgb10_rank rank 0  C++/CUDA: engine/vision encodes 32-layer ViT -> RMSNorm -> 3x3 aligner
        -> complete image span rows (bf16 [rows][5120], delimiters included)
        -> rows SHA-256, lease id, rows LRU cache
        │  T_VISION_RESULT: {rows, sha256, lease}  (no rows bytes)
        ▼
dsfront  SUBMIT with kFlagImagesLease: span table + u64 lease ids
        ▼
engine prefill: kCmdImages -> Model::set_images -> image rows / bias_vl / Engram mask -> decode
```

Image rows are never sent from the engine back to dsfront, and never resent to the engine. A warm
request that reuses the whole image prefix sends `0 of N spans` to the worker ranks.

## What is native

| part | file(s) |
|---|---|
| CUDA encoder, weights, kernels | `engine/vision/{vision.h,vision.cu,vision_kernels.cuh}` |
| mmap weight container loader | `engine/vision/vision_weights.{h,cpp}` |
| weight packer / golden tooling | `tools/vision/pack_native.py`, `tools/vision/gen_native_golden.py` |
| Rust Pillow-compatible image pre-processing | `frontend/src/vision_preproc.rs` |
| native encode client, cache, session fingerprint | `frontend/src/vision.rs`, `frontend/src/engine.rs` |
| request normalisation (incl. tool images) | `frontend/src/{server.rs,anthropic.rs,responses.rs}` |
| engine protocol / lease store / rows cache | `engine/server/serve.cpp`, `engine/server/vision_cache.h`, `engine/common/frontend_protocol.h`, `engine/common/sha256.h` |
| kernel self-test and golden checker | `engine/vision/test_vision.cu` |

The tool-side `tools/vision/vision_encoder.py` (PyTorch) is kept only for the old video path and
for generating goldens; it is not started for image serving.

## Model and preprocessing contract

The implementation reproduces the publisher's `ref/inference/vision.py` and
`ref/inference/image_processor.py`, not an approximation:

- 32 blocks, hidden 1024, 16 heads x 64, MLP intermediate 2816; full bidirectional attention,
  scale `0.125`, no causal mask / dropout / sink.
- 2D half-split RoPE: per head `(d, 32+d)` pairs, frequencies `theta^(-2k/32)` over
  `[hpos, wpos]`; computed in FP32 then rounded to BF16.
- RMSNorm weights are the checkpoint's BF16 values widened to FP32, `eps=1e-6`, evaluated in FP32.
- SwiGLU without the text model's clamp; exact GELU for the aligner.
- 3x3 aligner: zero pad only to a multiple of 3 on the right/bottom, `F.unfold` ordering
  `[channel, ky, kx]`, Linear `9216 -> 5120 -> 5120`.
- Delimiter rows come from the learned `image_start` / `image_newline` / `image_end` vectors.
- Span layout: `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`.
- Patching: `ceil` to multiples of 14, minimum 544x544 pixels, `ImageOps.pad` default bicubic,
  pad colour 127, normalize `(x/255-0.5)/0.5` then bf16 round-to-nearest-even, patch order
  H-major/W-major; no EXIF transpose.

The native weight container has 266 tensors / 485,268,480 parameters:
201 BF16 tensors (970,403,840 bytes) plus 65 FP32 RMSNorm weights (266,240 bytes), total
970,670,080 bytes (`vision_weights.bin` + `vision_weights.manifest`). Linear weights stay BF16
row-major; RMSNorm weights are FP32 as the reference uses them. The 201 BF16 + 65 FP32 layout is
validated against the checkpoint/safetensors bytes.

Important kernel details: patch embedding `K=588` is zero-padded to 640 so the existing
`dsk::gemm_bf16_rows_p` can be used; attention never materialises `[16,N,N]` (FlashAttention-style
tiled kernel with FP32 online softmax); all Linear layers reuse `dsk::gemm_bf16_rows_p` with
epilogues that apply bias / BF16 rounding / residual / SwiGLU / GELU at the torch op boundaries.

## Protocol and leases

* `kVisionPrepare` (`0x05`): `VisionPrepareHeader {u64 id, u32 n_vit_h, u32 n_vit_w, u32 n_patches,
  u32 reserved}` then bf16 patches `[n_vit_h*n_vit_w][588]`. Engine replies `kVisionResult` (`0x84`).
* `VisionResultHeader` is 64 bytes: `{u64 id, u32 rows, u32 status, u32 error_len, u32 reserved,
  u64 lease, u8 digest[32]}`; an error appends text, a success appends **no rows**. `digest` is
  SHA-256 of the exact BF16 rows (the engine computes it).
* **Warm resends**: the frontend keeps up to 4,096 hints per connection, keyed by SHA-256 of the
  image file bytes. Each hint is a row count and full output digest learned from a successful
  PREPARE, not a lease or an HTTP parameter. Remote URLs are fetched again, not trusted by name.
  If rank 0 advertises [batch lookup](protocol.md#messages), `kVisionLookup` (`0x07`) asks for
  those rows. `kVisionLookupResult` (`0x85`) returns a distinct fresh lease for each match in
  order, including duplicate images. A miss uses the original bytes for PREPARE. No capability
  means PREPARE only. Hints and leases never cross an engine connection change.
* Consecutive known images are batched; a new image or 16 MiB of staged source data ends a run
  (at most one size-checked image beyond that threshold). Rank 0 checks its bounded LRU under
  the lease lock, preflights lease capacity, then refreshes hits. Lookup does not hold a second
  cache of rows. Every occurrence still counts toward the per-request limits.
* `kFlagImagesLease = 64`: SUBMIT payload is `u32 n`, `ImageSpan spans[n]` (`start, rows,
  u64 hash`), then `u64 lease_ids[n]`; no bf16 rows on the wire. Legacy `kFlagImages=8` inline rows
  remain supported by the decoder.
* A lease is one-use and is a reference, not a copy: SUBMIT takes a `shared_ptr` to the immutable
  rows into the request's `r.img` (one block per image), then erases the lease. Leases are per
  connection (cleared when the front-end connection is replaced or closed). Only 4,096 outstanding
  leases (metadata) are allowed; their rows share the ledger below and are not charged per lease.
* `kVisionRelease` (`0x06`, `u64 lease`): return an unconsumed lease; an unknown or repeated id is
  a no-op. The reader attaches a release guard to each reply before delivery. Even a late or
  buffered reply for a cancelled caller returns all grants. `VisionBatch` disarms the guards only
  after SUBMIT is queued on the same writer.
* Image-session safety keeps the previous invariants: ImageHistory records span start/rows and
  the SHA-256 of the actual rows; changed/reordered/removed images cap the reusable prefix with
  `kFlagReuseCap`; only idle image sessions are continued in place. A compatible partial match
  can fork at a safe prefix. A row hit alone does not imply KV reuse.
* `frontend/src/vision.rs` keeps the existing `Encoded`/`row_fingerprints`/`payload` code with a
  lease path additionally. All three API spellings reach the same path after normalisation:
  `/v1/chat/completions`, `/v1/messages` (including `tool_result` images), `/v1/responses`
  (including `function_call_output.output` images). `/v1/messages/count_tokens` and
  `/v1/responses/{id}` are auxiliary.

## Caches and memory

* **Shared immutable rows**: a cache entry, every lease and every request's `r.img` hold
  `shared_ptr<const VisionRowBlock>` references to the same immutable rows allocation (one block
  per image). SUBMIT no longer copies rows: its request keeps the references it received from the
  lease store, so the same screenshot across turns or users occupies one block. A cache hit adds
  no ViT work and no new row allocation; it only mints another lease to the same block.
* **Vision row ledger**: the block constructor adds `rows` to an atomic ledger and its destructor
  (when the last `shared_ptr` is gone) subtracts them. The budget is
  `DSGB10_VISION_ROW_BUDGET` unique resident rows (default **110,000**, ~1.05 GiB), covering cache +
  leases + requests. A cache miss at the row budget first evicts cache-only LRU entries; if every
  remaining row is still pinned, `kVisionPrepare` returns `native vision row store is busy: ...`
  and dsfront answers non-streaming requests with HTTP 429 `rate_limit_error` + `Retry-After: 5`
  (streams that have already sent 200 headers use their API's SSE error or `response.failed`
  event). A cache eviction drops only the cache reference: blocks held by leases/requests stay
  alive and remain charged until the last reference is dropped. There is no per-request worst-case
  row reservation and no front-end `RowsInFlight` gate; `--max-image-rows-in-flight` is accepted
  and ignored for old launch files.
* **Engine rows cache LRU**: `serve.cpp` keys entries by `sha256(patches) || n_vit_h || n_vit_w`,
  value = shared rows + digest, and keeps at most 55,000 cached rows (~537 MiB) and 4,096 entries.
  A hit allocates no GPU work. A front-end reconnect or SUBMIT does not clear the cache; an engine
  restart does.
* **dsfront preprocessing cache**: 512 MiB / 4,096 entries LRU keyed by SHA-256 of raw image bytes,
  holding prepared bf16 patches + grid/rows. A hit skips Pillow work; it still requests a fresh
  lease from the engine. On a miss the image is fetched/decoded/preprocessed and then encoded.
* **Startup ordering**: `init_vision(getenv("DSGB10_VISION_WEIGHTS"))` runs in `main.cpp` before
  `state_reserve`/pool sizing, so the ~971 MB of weights and the encoder workspace reduce the
  observed free memory before the 12 GiB session pool is offered. The encoder workspace grows on
  demand (about 100-145 MB at typical/max grids) and weights are loaded from the local manifest.
  Per-request temporary device buffers are freed after encoding; cache rows persist under the row
  cap. Keep the process memory guard enabled (default thresholds) — as before, MemAvailable can
  dip after a start while pages settle.
* **Docker removal**: the PyTorch vision container was stopped and is not started by the service
  script. After removal MemAvailable went roughly 8.35 -> 9.18 GiB on the test box (weights now
  live inside rank0 instead of the sidecar), and the service was verified healthy without it.
* Before batch lookup, a cold/resend test measured encoder `15769 ms -> 2059 ms` for the same 100
  images and TTFT `25.19 s -> 2.56 s` on the warm repeat (`cached_tokens 37888`, same answer).
  A 43-image tool-resend measured encoder `12683 ms -> 1602 ms` and TTFT `39.183 s -> 0.132 s`
  (`351197` cached ids; rank0 sent `0 of 43 spans`). Same image twice: `72 ms -> 11 ms`.

## Limits (current deployment)

| limit | deployed value |
|---|---:|
| images per request | 100 (101 -> 400) |
| rows per request (`--max-image-rows`) | 55,000 |
| unique resident rows (`DSGB10_VISION_ROW_BUDGET`, engine ledger) | 110,000 (shared blocks count once) |
| max rows per image | 1,100 |
| HTTP request body | 64 MiB by default (413 above) |
| engine rows cache | 55,000 rows |
| outstanding leases | 4,096 (metadata; their shared rows are in the ledger) |
| dsfront patches cache | 512 MiB / 4,096 entries |

The old front-end estimate (`min(images*1100, max_rows)`) and its in-flight reservation are gone:
before, a request with 44 images reserved 48,400 rows before encoding although it actually needed
22,163, and held that budget until its reply finished. Now a new block is charged its actual
`lay.rows` only at allocation; a cache hit (or any other reference to the same block) costs zero
extra ledger rows. Large tool-image histories (e.g. 1280x720 screenshots at 578 rows each) may exceed
the single-request cap at 100 images and get a clear 400. No silent truncation.
A request body of 100 big screenshots, base64-encoded, is close to the 64 MiB default body limit.

## Warm resend benchmark

This fork, four GB10s, 2026-12-17. Client wall time from sending the HTTP request until the
first nonempty `response.output_text.delta` (not HTTP headers). Same LAN client, 43 distinct
synthetic 1280×720 PNGs in a tool result, greedy `OK`, `store=false`. Medians exclude the
initial request; each repeat reused all but one prompt token.

| Prompt tokens | Body bytes | Repeats | Before (`69d981c`) | Batch lookup |
|---:|---:|---:|---:|---:|
| 24,944 | 12,346,245 | 5 | 2.229 s | 0.668 s |
| 351,344 | 14,957,445 | 3 | 2.252 s | 0.878 s |

On the long repeats, `encoder` fell from a median 1,442 ms to 19 ms (`lookup_hits=43 batches=1
patch_bytes=0`). Tokenization overlaps the image path. `handler_to_submit_ms` and
`handler_ttft_ms` start **after** the body is read. The old `ttft` starts after SUBMIT. An SSE
`access` line times the return of the HTTP response object, not the first text. Do not add
these overlapping timers. The same long body over loopback took a median 0.108 s to first text.
With no KV prefix, even 43 row hits took 35.314 s on the first long prompt. These are samples,
not latency guarantees.

From the model subdirectory, with Python 3 and Pillow:

```bash
python3 tools/vision/bench_resend.py --base http://HOST:9527/v1
python3 tools/vision/bench_resend.py --base http://HOST:9527/v1 --padding 326400 --repeat 3
```

Optional `--follow-up` stores the initial synthetic response and repeats a short new turn with
`previous_response_id` instead of uploading the full body. This is a different workload: the
long example sent 259 bytes per follow-up, median 0.209 s over three requests. Keep a fallback
for missing IDs: stored history consumes memory and may expire, be evicted, or disappear on
frontend restart. Treat IDs as private. The server never opts a stateless client into storage.

## Verification (GB10, .189, 1214 checkpoint)

CUDA golden checks against the publisher's PyTorch reference (bf16, same checkpoint) at
`atol=0.05, rtol=0.02`:

| grid | patches | rows | max abs | rel L2 | warm encode |
|---|---:|---:|---:|---:|---:|
| 10x13 | 130 | 26 | 0.00732 | 0.0151 | 7.3 ms |
| 27x27 | 729 | 92 | 0.00488 | 0.0143 | 20.5 ms |
| 45x47 | 2115 | 257 | 0.0391 | 0.0259 | 67.8 ms |
| 72x72 | 5184 | 602 | 0.00781 | 0.0159 | 199.7 ms |
| 90x90 | 8100 | 932 | 0.0547 | 0.0201 | 373.7 ms |
| 32x48 (320x213 PNG) | 1536 | 189 | 0.0361 | 0.0314 | 42.1 ms |

All `bad=0`. Typical 768x768 (55x55 patches, 382 rows) measured about 100.7 ms warm before
caching. The differences are bf16/softmax accumulation across 32 layers, not shape/layout errors.

Functional checks performed on the .189 service:

- one-layer and multi-layer `test_vision selftest` cases pass (tiny grids and non-square grids);
- 100-image smoke: 100-image OCR, 2-image OCR, 101 image -> 400, corrupt image -> 400, text after;
- concurrent 8 text + 4 image requests all HTTP 200;
- streaming client disconnect then a normal request -> 200 (no stuck gate);
- `/v1/responses` with `function_call_output.input_image` and `/v1/messages` with
  `tool_result.image` both HTTP 200 and log `images: 1 (189 rows)` after the adapter fixes;
- a real 43-image DSH tool session: cold prefill 39.1 s; the next turn reused all 43 spans with
  TTFT 0.132 s; 14/14 turns completed (no 4xx/5xx);
- the service is healthy with the Docker vision container absent; `docker ps` shows no container.
- after the shared-row change (2026-12-17): three simultaneous 44-image requests with the same PNG
  all returned HTTP 200 (old 110k estimate gate would reject the third); the service was then
  restarted with `DSGB10_VISION_ROW_BUDGET=100` (below one 189-row image) and both API spellings
  returned HTTP 429 `rate_limit_error` / `native vision row store is busy: 0 of 100 unique rows`,
  then with the default 110,000 both smoke requests were 200 again.

After batch lookup, 98 Rust library and 2 binary tests passed (`cargo test --locked --offline`).
These include ordered tool images, mixed hits/misses, lease cleanup, connection changes and replay.
The host-only C++ test below covers bounded parsing, duplicate grants, atomic capacity failure,
LRU refresh and pinned rows. On the live service, three concurrent 44-image requests all returned
200; same-size color swaps and reordering produced the expected last color. Corrupt data, 101 images
and 100 images over the row cap returned 400, followed by successful image requests.

## Build and run

```bash
# 1. Build weight container from the checkpoint (pure stdlib Python; needs shards + index)
python3 tools/vision/pack_native.py --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
        --out /home/jason/dsgb10/vision/vision_weights
#    -> vision_weights.bin (970,670,080 B) + vision_weights.manifest

# 2. Engine (GB10, CUDA 13 / sm_121a) and front-end
cd engine && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target dsgb10_rank test_vision
cd ../frontend && cargo build --release

# 3. Start: pass the manifest to the engine on rank 0 (service settings use --setenv)
#    Engine args include: --setenv DSGB10_VISION_WEIGHTS=/home/jason/dsgb10/vision/vision_weights.manifest
#    The dsfront image path no longer requires --vision-addr.
#    Per-request cap e.g. --max-image-rows 55000. The engine admits by actual unique rows:
#    DSGB10_VISION_ROW_BUDGET (default 110000) is read from the rank-0 environment.
```

Checks:

```bash
g++ -std=c++20 -O2 -Iengine engine/server/tests/vision_lookup_test.cpp -o /tmp/vision_lookup_test
/tmp/vision_lookup_test
./engine/build/vision/test_vision selftest --layers 1 --grid 5 7
./engine/build/vision/test_vision golden "$MANIFEST" patches.bin 10 13 golden_rows.bin 0.05 0.02
./engine/build/vision/test_vision encode "$MANIFEST" patches.bin 55 55 out_rows.bin --iters 3
```

`tools/vision/gen_native_golden.py` exports a matching PyTorch golden pair from inside the old
vision container (write to a writable path such as `/tmp`, then copy to the host; the mounted
checkout is read-only there).

## Known limits and non-goals

- **Video** is not native here. `video_url` still uses the old `vision_encoder.py` PyAV path and
  therefore needs an external encoder (`--vision-addr`); with the Docker container stopped, images
  work and `video_url` does not.
- **JPEG bit parity**: the Rust `image` crate's decoder is zune-jpeg, not Pillow's libjpeg-turbo.
  Decoded RGB can differ by a few LSBs on arbitrary JPEGs; PNG/RGBA/gray/palette/BMP controls are
  byte-identical in the test set, and the resize/BICUBIC/pad/bf16 stages are byte-exact. If exact
  JPEG parity matters, feed RGB from libjpeg-turbo via the `prepare_rgb` seam.
- **Cache / ledger**: caches are in-process and lost on restart; the row budget counts unique
  resident shared blocks, and the LRU can evict old images and cause re-encoding on old sessions.
- **Snapshot thinning**: after a DSH compaction, a fork whose shared prefix is below the first
  surviving snapshot point restarts cold (observed: common prefix 129,721 < first restart point
  131,072, hence TTFT 28.4 s). This is a deliberate sparse-snapshot policy, not a correctness
  failure.
- `docs/vision.md` is retained as the old sidecar design document. New image limits and
  deployment flags should refer to this file.
- No model weights are stored in the git repository; the native vision manifest is derived from
  the separately distributed checkpoint.

## Attribution and licence

This repository (`dsgb10`) is based on **Mia's AI Lab v1.2**
([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks),
MIT) and the engine lineage of `Picom-code/pico-dgx-ds4` and `blaesus/dsgx10` (MIT, Copyright
(c) 2026 Andy Shu). `LICENSE`, `NOTICE` and `CREDITS.md` are kept intact. The native vision
additions are covered by the same MIT licence. Publishing a separate GitHub repository or fork is
allowed: keep the original copyright / licence / notices, do not redistribute model weights unless
their own licence allows it (DeepSeek's checkpoint is MIT), and add a short credit for the
native-vision work.

Measurements above were taken on the test fleet (`192.168.1.189`, 4 x GB10, 12-slot service with
1M context) on 2026-12-16 and the following morning; use them as observed data, not as a guarantee
for other settings.
