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
dsfront  verified source bytes + header geometry; order, expand, match safe KV prefix
        │  SUBMIT (paged): prompt + span table + source SHA-256 and patch grid per occurrence
        ▼
rank 0   choose actual KV restart q; stage intersections with each prefill window
        │  KV covered: skip         RAM hit: reuse         NVMe hit: verify & load
        │  miss: VISION_NEED -> dsfront patch LRU or preprocess -> VISION_SUPPLY
        │        CUDA ViT -> RMSNorm -> aligner -> immutable BF16 rows, SHA-256
        ▼
all ranks  kCmdImages -> Model::set_images -> image rows / bias_vl / Engram mask -> decode
```

Images fully covered by the actual KV restart require no patch RPCs or image data broadcasts.
Only compressed originals or references are needed for possible replay, never a history of leases.

## What is native

| part | file(s) |
|---|---|
| CUDA encoder, weights, kernels | `engine/vision/{vision.h,vision.cu,vision_kernels.cuh}` |
| mmap weight container loader | `engine/vision/vision_weights.{h,cpp}` |
| weight packer / golden tooling | `tools/vision/pack_native.py`, `tools/vision/gen_native_golden.py` |
| Rust Pillow-compatible image pre-processing | `frontend/src/vision_preproc.rs` |
| source ownership, history and patch service | `frontend/src/{vision,vision_paged,history_images,engine}.rs` |
| request normalisation (incl. tool images) | `frontend/src/{server.rs,anthropic.rs,responses.rs}` |
| engine protocol / staging / caches | `engine/server/serve.cpp`, `engine/server/vision_{pager,cache,disk}.h`, `engine/common/{frontend_protocol,sha256}.h` |
| kernel self-test and golden checker | `engine/vision/test_vision.cu` |

The tool-side `tools/vision/vision_encoder.py` (PyTorch) is kept only for the old video path and
for generating goldens; it is not started for image serving.

## Model and preprocessing contract

The native adapter reads EXIF orientation during metadata-only planning and applies it once to
decoded pixels before resize. Codes 5–8 swap the axes. The `rust-exif-v2` disk cache epoch also
invalidates unchanged-grid flips and 180° rotations from older versions. Deploy rank and frontend
together; rolling only one side can mix different preprocessing contracts.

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

## Paged image history

The native v1 [wire protocol](protocol.md#messages) advertises paging in the engine HELLO.
Unlike the older lease protocol, the **request** carries a description of every occurrence, while
only the **current prefill window** needs actual rows. Text and all image tokens still occupy KV.
This is neither compression of the model's input nor a claim of perfect recall.

1. The frontend computes grid/row counts from dimensions with the same resize planner as full
   preprocessing. A source is identified by the full SHA-256 of its original bytes. The image KV
   mark includes that digest, the grid and an engine connection epoch. Different byte encodings
   may conservatively miss even if visually identical. HTTP(S) sources are checked and fetched
   again on a new request (same SSRF defenses); a single request never refetches during replay.
2. The session planner compares token IDs **and** ordered image marks. When adding the first
   image or removing the last, it also checks idle sessions of the opposite kind. A better match
   forks a new session with a hard `prefix_hint` cap **before** the first image on either side.
   No image KV is treated as plain text. Actual restart `q` depends on live state, snapshots and
   what the disk tier can restore. It may be zero. Paged image histories are not saved as text
   sessions across restarts. See [prefix reuse](protocol.md#sessions-and-exact-prefix-reuse).
3. Starting at `q`, rank 0 resolves only images intersecting the current window: shared RAM LRU,
   verified NVMe cache, then an indexed pull for patches from the submitted source. Pixel decode
   and GPU encoding happen only on miss. The scheduler installs only complete pages. Optional
   SP4 uses the ring to encode one cold image before the page is installed.
   Absolute span bounds are clipped to the window, including images split across chunks. The
   last CED window includes the 128-token decoder replay so VL routing still sees earlier positions.
   The full span table remains available for Engram masking. Never alter GPU chunk shape to fit a page.
4. At most one page is staged across all slots. Per-image references drop after the needed slice
   is copied. A waiting page can yield before installation. The scheduler uses remaining rows,
   not total prompt length. Resident decoders can run between layer slices; no other prefill can
   replace an installed page during a slice or pending CED replay. Full slot saturation, the final
   replay, queueing and slow pages can still delay others. See [agent serving](agent-serving.md).
5. On cancellation the frontend releases pending sources, and late supply tickets are ignored.
   Missing or corrupt disk blocks are cache misses; if necessary source decoding fails, return an
   error rather than continue with missing rows. An engine error discards partial state. A resumed
   flight can request an image again, even after the cache has evicted it.

The [long-read launcher](long-weave.md) sends page bounds over the control socket and bulk BF16
rows from rank zero through the existing mapped GPU ring (`DSGB10_VISION_RING=1`). Mode 2 also
compares SHA-256 of every installed page across ranks for diagnostics. Mode 0 uses the previous
socket transport. Never mix old and new rank builds. Worker-side supply, ViT and disk times can
overlap prefill or decode; do not sum them with scheduler wait and page installation wall time.

## Single-image sequence parallelism

`DSGB10_VISION_SP4=1` is an opt-in **single-image** fast path, not whole-image data parallelism.
Rank 0 broadcasts the BF16 patches of one image. Each GPU computes a contiguous range of patch
positions through all 32 transformer blocks. RoPE uses global 2D coordinates. Each block gathers
rotated K and unmodified V in raster order, so local queries attend to every real patch. Padding
never enters the softmax. A final gather restores the normalized sequence before the original
3×3 aligner and learned delimiters run on each rank. No independent crops, reduced resolution,
floating-point cross-rank sums or new inference processes. [CUDA implementation](../engine/vision/vision.cu)

**Enable it.** Build the updated `dsgb10_rank` and deploy that exact binary everywhere. Install
the same packed `vision_weights.manifest` and its referenced binary at the configured absolute
path on all four hosts. Set `VISION=0` for stills without the legacy video service. In the public
launcher set `DSGB10_VISION_SP4=1`; a custom launcher must pass `--setenv DSGB10_VISION_SP4=1`
to every rank, along with `DSGB10_VISION_WEIGHTS`. Mode `2` also re-encodes on rank 0 and checks
all BF16 rows before caching; **do not time that mode**. Mode `0` (default) needs weights only
on rank 0. Use a fresh spill location when changing binaries or profiles if you need the old
snapshots for rollback. The first request can be cold. Keep the memory guard enabled.

All ranks compare execution profiles and the identity of actual packed bytes and tensor layouts
at startup. Each additional worker reserves its own ~971 MB of weights plus CUDA workspace and
I/O buffers **before** session pool sizing. SP4 reuses existing workspace for the gathers. Only
rank 0 owns the feature caches. Check each rank's `vision SP4 mode` log and the resulting pool
size; the selected pool is limited by the smallest offer.

**When it runs.** KV, RAM and disk hits bypass encoding. A demand page with just one intersecting
image and at least 2,048 patches can return its checked patch payload from the staging worker to
the scheduler. Only the scheduler issues the ring command, and only with a single read, no active
decoders, no pending submissions and no layer or replay owner. Prefetch, small images, multi-span
pages, busy traffic, resumed slices and legacy leases keep the local path. A new arrival during
patch supply can turn the job back into an asynchronous local encode. After dispatch, every rank
must complete the command before serving a cancellation or new arrival. Check `vision SP4: grid=`
in the rank-0 log; `vit=1` alone does not identify which path ran. `DSGB10_VISION_RING` controls
the subsequent row installation, not the encoder collectives.

### Four-GB10 measurements (2026-12-20)

1214 weights, CUDA 13, direct opposite-rank transport, 16 MiB per-rank ring capacity. The native
benchmark alternates local/SP4 order, regenerates BF16 inputs and compares all output bits on
every rank, including the warmups. Medians over five measured iterations after two warmups,
including the SP4 input broadcast and gathers, excluding host copies and verification:

| Patch grid | Patches | Local ms | SP4 ms | Speedup |
|---|---:|---:|---:|---:|
| 39×39 | 1,521 | 41.42 | 24.39 | 1.70× |
| 52×92 | 4,784 | 184.53 | 78.77 | 2.34× |
| 65×120 | 7,800 | 348.47 | 147.10 | 2.37× |
| 70×112 | 7,840 | 353.99 | 149.93 | 2.36× |
| 78×120 | 9,360 | 491.61 | 192.94 | 2.54× |

All five grids matched the local native result byte for byte on every rank. A second run with a
1 MiB cap tested eight more grids including odd patch counts, portrait, wide and tiny shapes.
All matched; 4×4 was slower in SP4. This is not a claim of bitwise parity with PyTorch.

In separate loopback Messages runs (previous rank build first, then SP4; 11 distinct synthetic
1568×980 PNGs per build, short color answers, same fleet, NVMe caching on), median service ViT
time went from **357.1 to 154.0 ms** and median client first text from **652.09 to 447.46 ms**.
Both runs retained a 12 GiB session pool per rank. Warm replay skipped encoding, a same-size
red-to-blue change returned blue, and a fresh image arriving during a 768-token text stream
used the local encoder. These are latency probes, not OCR, sustained throughput, or switchless
fabric measurements. New traffic arriving *after* an SP4 command starts may wait for that image.

```bash
# From the project directory. Use an idle test ring, not a running service.
cmake --build engine/build --target bench_sp4 dsgb10_rank -j 6
# Run once on each rank concurrently, using the same fleet, topology and arguments except RANK.
engine/build/vision/bench_sp4 --rank "$RANK" --fleet "$FLEET" --manifest "$DSGB10_VISION_WEIGHTS" \
  --cap 16777216 --warmup 2 --iters 5 --grid 39 39 --grid 52 92 --grid 65 120 --grid 70 112 --grid 78 120
# Separately, against an isolated running service. Python is only the external HTTP test client.
python3 tools/vision/sp4_test.py --base http://127.0.0.1:19528/v1 --iters 11 --mixed
```

## Client usage

No new client fields are required for full resends. For a long tool loop, POST to `/v1/responses`
with `store: true` and keep the returned `id`. Then POST only the new input, for example:

```json
{"model":"YOUR_MODEL","store":true,"previous_response_id":"resp_...","input":"Read the latest screenshot."}
```

Chain each new stored ID. `store:false` may read an existing prefix but does not store the new
turn. The store shares immutable input/output segments and deduplicates inline `input_image` and
`image_url` bytes, including tool outputs. Only the selected history can resolve its internal
references. Response IDs are bearer capabilities: do not share or log them. A missing ID returns
404; resubmit the original history. The frontend store is in-process only (512 responses, idle
TTL one hour, lazy GC). Retain originals outside the service if restart recovery is needed. Disk
rows do not restore a `previous_response_id`. This feature does not change third-party clients.

## NVMe and privacy

Disk caching is off unless `DSGB10_VISION_CACHE_DIR` names a private absolute local directory
outside Git. The parent must exist; the leaf is created with mode 0700. The rank-0 cache requires
exclusive directory ownership/lock, refuses symlinks and publishes only private 0600 regular files.
It stores **sensitive BF16 image features** (also for stateless clients), not source pixels or URLs.
Use an isolated encrypted volume where appropriate. Do not share a cache directory across trust
domains. `store:false` disables Responses retention, not the server's model cache. Use
`DSGB10_VISION_CACHE_MIB=0` or omit the directory if features must not persist.

Keys bind the source SHA and grid to the mapped vision weights, tensor layout and processing schema.
Bump the epoch string in `init_vision_disk` when changing preprocessing or CUDA output semantics.
Reads check the row count and full SHA-256 of the BF16 data. Logical bytes include headers; at most
65,536 managed files across epochs. `DSGB10_VISION_CACHE_TTL_S` defaults to 86,400 seconds (0:
no TTL); expiration is checked on startup and matching reads, not a guaranteed erasure deadline.
The cache is expendable. A disabled/unavailable cache does not disable paging.

## Protocol and leases

The following describes **legacy fallback**, negotiated if the engine lacks paging capability or
is started with `DSGB10_VISION_PAGED=0`. Both client and engine must support paging to exceed 100.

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

* **Shared immutable rows**: a cache entry, a page loader, legacy leases and legacy `r.img` hold
  `shared_ptr<const VisionRowBlock>` references to the same immutable rows allocation (one block
  per image). SUBMIT no longer copies rows: its request keeps the references it received from the
  lease store, so the same screenshot across turns or users occupies one block. A cache hit adds
  no ViT work and no new shared row allocation. Paged turns mint no leases.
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
* **Engine rows cache LRU**: `serve.cpp` keys paged entries by a separate source + grid namespace,
  and legacy entries by `sha256(patches) || n_vit_h || n_vit_w`,
  value = shared rows + digest, and keeps at most 55,000 cached rows (~537 MiB) and 4,096 entries.
  A hit allocates no GPU work. A front-end reconnect or SUBMIT does not clear the cache; an engine
  restart does.
* **dsfront preprocessing cache**: 512 MiB / 4,096 entries LRU keyed by SHA-256 of raw image bytes,
  holding prepared BF16 patches + grid/rows. Only a paged pull or legacy prepare needs patches.
* **Startup ordering**: `init_vision` runs on rank 0 (all ranks for SP4) in `main.cpp` before
  `state_reserve`/pool sizing, so the ~971 MB of weights and the encoder workspace reduce the
  observed free memory before the 12 GiB session pool is offered. Native serving reserves ViT and
  aligner workspaces, one nonblocking stream and reusable I/O buffers up to the per-image limits.
  This avoids device-wide allocation fences per picture. Cache rows persist under the row
  cap. Keep the frontend memory guard enabled. The Engram cache can grow after startup.
* **Generation admission** (after `v1.6.0-rc.1`): `dsfront` samples local `MemAvailable`, not
  `MemFree` or a fleet average. Warn, Protect and Drain now share a 1,536 MiB threshold. Below
  it Drain wins, so new text and media generation requests receive HTTP 503 together; there is
  no earlier warning or media-only band. Below 1,024 MiB the guard reports Critical. Recovery
  still uses a 512 MiB margin and a 10-second hold (2,048 MiB from Drain, 1,536 MiB from
  Critical). This reduces the safety margin, not the memory consumed by the server.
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
| prompt + output tokens per slot (12 slots) | 1,048,576 |
| paged image descriptors | 16,384 wire safety bound; context usually runs out first |
| paged total image rows | count every occurrence against context; no separate 55,000 cap |
| legacy non-paged fallback | 100 images and `--max-image-rows` (55,000 here) |
| unique resident rows (`DSGB10_VISION_ROW_BUDGET`, engine ledger) | 110,000 (shared blocks count once) |
| max rows per image | 1,100 |
| ordinary HTTP request body | 64 MiB by default |
| inline-image extension for generation | 512 MiB total here, disabled by default |
| compressed image per source | 32 MiB |
| stored inline source bytes | 512 MiB by default (`DSGB10_HISTORY_IMAGE_MIB`) |
| NVMe rows | 32 GiB here; opt-in |
| engine rows cache | 55,000 rows |
| outstanding leases | 4,096 (metadata; their shared rows are in the ledger) |
| dsfront patches cache | 512 MiB / 4,096 entries |

`--max-inline-mb 512` does **not** raise the ordinary body limit. For larger generation requests,
send an accurate `Content-Length` with canonical data URLs (Anthropic: base64 image blocks).
The excess must be removed by compacting actual image parts. Only one large body is admitted at
a time, with a 180-second upload deadline and a 500,000 structural-character guard. Independently
of the generation thresholds, uploads above the ordinary limit require at least `3072 + 4 × floor(body MiB)`
MiB available, based on the declared body length (for example, 5 GiB for a 512 MiB body).
Debug dumps and unknown-length bodies use the ordinary limit. Requests over a byte limit return
413; retry a busy large upload after 429. Transient large inline inputs and ordinary paged source
bytes have separate 512 MiB pools. These are not caps on total process memory. An 8,192-position
window holds up to 80 MiB of row values per staging copy, in addition to cache, prefetch, model
and transport buffers. Prefer incremental Responses calls to avoid repeated large uploads.

## First-image prefix regression (2026-12-18)

Run on isolated four-GB10 instances with identical rank binaries, configuration, empty KV and
fresh vision caches. From the project directory, run the same driver against each frontend:

```sh
python3 tools/vision/modal_reuse_test.py --tokens 180010 --panels --deep-decoy --baseline --out old.json
# Switch from the old frontend to the new frontend on a fresh test instance.
python3 tools/vision/modal_reuse_test.py --tokens 180010 --panels --deep-decoy --compare old.json --out new.json
```

One synthetic run per version: a 608,098-token image session shared 129,692 tokens, below its
first retained restart at 131,072. A different hot text conversation then received two new
panels (646 image rows, 5,348 patches). On the resulting 181,042-token request the old
frontend (`8c7361f`) selected the image session, reused zero and returned first content in
13.116 s. The new one selected the text parent, reused 180,012 and returned first content in
0.487 s. Both encoded both panels. All nine output digests and prompt lengths matched,
including replacing and removing a panel. This is not an upper bound on latency or proof
that an arbitrary edited prefix is reusable. Check the frontend's `text-only prefix across
modalities` marker and the engine's actual `reused` count separately.

## Paged verification on four GB10s

Measured 2026-12-17, native 1214, 1,048,576-token slots, 8,192-position prefill chunks. The
client ran **on the server via loopback**. Times include sending the request through the first
nonempty SSE text delta, excluding generation of the synthetic PNGs. These are individual samples,
not an SLA or LAN measurements. Each 1,000-image tool result contains 1,000 different source PNGs.

| Test | Input tokens | KV reused | First text | Result |
|---|---:|---:|---:|---|
| 96×96, new process, cold KV, 1,000 disk hits | 185,081 | 0 | 53.935 s | Green, 23 windows, no ViT |
| Full resend twice | 185,081 | 185,080 | 0.055 / 0.053 s | all 1,000 skipped |
| 1280×720, noise strips, 286,041,734-byte request, cold images and KV | 579,081 | 0 | 394.492 s | Green, ViT × 1,000 |
| Full large resend | 579,081 | 579,080 | 0.952 s | Green, no rows sent |
| Append one 96×96 image by response ID (785 bytes) | 579,289 | 579,083 | 0.241 s | Red, only 184 new rows |
| Replace last 1280×720 image, unchanged length | 579,081 | 577,536 | 1.709 s | Blue, 997 skipped, one ViT |

The large cold run staged 578,000 image rows in 71 windows, peaking at 8,178 rows/window,
and serviced independent requests between chunks. An idle cold run may time differently.
The peak refers to row payload per window, not peak process RSS. A separate stored chain grew
from 1,000 to 1,008 images with the expected new color at each turn. Three simultaneous 44-image
requests returned 200. A 300-image job was cancelled after engine admission; subsequent jobs ran.
The old boundary smoke test now accepts 101 images (use `--legacy` for the earlier limit).
All three generation APIs accepted >64 MiB inline-image bodies. Non-image overage returned 413,
a second simultaneous large upload 429, and corrupt pixels, private URLs and over-context
image history returned 400. 109 Rust library + 2 binary tests and all three host tests passed.

The test labels the last target without naming its color. **Retrieval limitation:** `--unmarked`
leaves the target in a long alternating red/blue sequence. At 1,000 images the model said Blue
instead of Green. The old non-paged binary also gave Blue at 44 and 100 in comparable unmarked
cases. For identical Chat inputs of 3, 44, 90 and 100 images, old vs paged output, input token
counts and returned top-five log probabilities matched exactly, including a 74-token last chunk.
The old binary cannot take the 1,000-image case. Successful transport is not proof of perfect vision.

Reproduce on an idle endpoint (Pillow required; `--panels` can take several minutes and consumes
substantial client RAM). Run the small case again after a restart to observe NVMe hits. The
`--unmarked` variant intentionally fails its color check on a wrong answer.

```bash
python3 tools/vision/bench_paged.py --images 1000 --unique 1000 --repeat 2 --swap --cancel
python3 tools/vision/bench_paged.py --panels --images 1000 --unique 1000 --swap
python3 tools/vision/smoke_100.py http://127.0.0.1:9527/v1/chat/completions
```

Inspect rank 0's `paged images=... q=... kv_skipped=... windows=... peak_rows=... sent_rows=...`
line. `ram/disk/vit` count **loads**, so an image split across windows can generate multiple hits.
`patch_bytes` counts source patches, not HTTP bytes. Frontend `metadata_ms` excludes actual ViT
work: the engine now does that after SUBMIT. Compare client first-text times, not old `encoder`
versus new `metadata_ms` or engine TTFT alone.

## Warm resend benchmark

Historical lease builds, four GB10s, 2026-12-17. Client wall time from sending the HTTP request until the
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

Historical checks performed on the non-paged service:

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
#    Optional rank-0 args: --setenv DSGB10_VISION_CACHE_DIR=/private/vision-rows --setenv DSGB10_VISION_CACHE_MIB=32768
#    Optional frontend args: --max-inline-mb 512 (known-length inline image generation only).
#    --max-image-rows 55000 applies only to legacy non-paged fallback.
#    DSGB10_VISION_ROW_BUDGET (default 110000) is read from the rank-0 environment.
```

Checks:

```bash
for name in vision_lookup vision_disk vision_pager; do
  g++ -std=c++20 -O2 -pthread -Iengine engine/server/tests/${name}_test.cpp -o /tmp/${name}_test && /tmp/${name}_test || exit 1
done
(cd frontend && cargo test --locked --offline)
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
- **Cache / ledger**: RAM caches are lost on restart. NVMe hits skip ViT, not KV reconstruction.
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
