<h1 align="center">dsgb10 — DeepSeek-V4.1-Flash-1214 for 4x DGX Sparks</h1>

<p align="center">
  <img src=".github/banner.webp" alt="DeepSeek-V4.1-Flash-1214 on 4x DGX Sparks" width="100%" />
</p>

> [!IMPORTANT]
> **Recommended deployment: [v1.6.0-rc.2](https://github.com/jasonchen18616/dsgb10/tree/v1.6.0-rc.2) · 2026-12-18** (release candidate)
>
> Choose **RC2, not RC1**, for agents that add screenshots to long text conversations.
> In a four-GB10 replay, adding two new images to a warm 180K-token conversation took
> **0.487 s to first text instead of 13.116 s**. Both images were freshly encoded.
>
> [New install](#quick-start) · [Upgrade from RC1](#upgrade-from-rc1) · [Verify a cache hit](#verify-first-image-reuse) · [Changelog](CHANGELOG.md)

<p align="center">
  <sub><strong>dsgb10</strong> · native-vision fork based on <a href="https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks"><strong>Mia's AI Lab v1.2</strong></a> · original by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

> **Fork attribution.** This repository is **dsgb10**, a fork **based on Mia's AI Lab v1.2**
> ([MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks))
> and its engine lineage (`Picom-code/pico-dgx-ds4`, `blaesus/dsgx10`; see `CREDITS.md` and `NOTICE`).
> The upstream v1.2 engine, benchmarks and recipes remain Mia's work. Our additions are **native
> in-engine vision**: a CUDA ViT + aligner inside `dsgb10_rank`, Pillow-compatible Rust
> pre-processing, lease-based image rows (no rows back on the wire), image/result caches,
> Responses/Anthropic tool-image support, access logging, and the [native-vision
> notes](ds41f-4xgx10-switchless/docs/native-vision.md). This fork now also incorporates selected
> [v1.5 changes](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/2e1ff66c5d92eb34c5d37463d8ae83af40535ae2).
> See the [integration and validation notes](ds41f-4xgx10-switchless/docs/agent-serving.md) for
> the differences from upstream and reproducible tests.

Serve [**DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) at native FP8/FP4 precision on four NVIDIA DGX Sparks (GB10, 128 GB each) at tensor-parallel 4, over either a **200G ConnectX-7 RoCE switch** (`./start.sh`) or a **switchless 4-box ConnectX-7 ring** (`./start-switchless.sh`). Upstream v1.2 ships **16M total live KV** (16 × 1M context slots); the **dsgb10 deployment runs 12 × 1M slots (12M live KV)** with native vision to keep memory headroom.

```
spark1  rank 0: OpenAI (/v1/chat/completions, /v1/responses), Anthropic (/v1/messages), /metrics, supervisor
spark2  rank 1 ┐
spark3  rank 2 ├ TP=4 workers over 200G ConnectX-7 RoCE (switch or switchless ring)
spark4  rank 3 ┘
```

What you get with `./start.sh`:

- **Native FP8/FP4 weights (`DERISKED=0|1`):** defaults to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`DERISKED=0`, `8108c1f4`, 510 GB, 96,085 tensors, nothing requantised) — or set `DERISKED=1` for [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8). Auto-downloaded, converted to four `72.38 GiB` rank files + `50.7 GB` Engram shard pairs, synced over ConnectX-7, and GPU CRC-verified on first run.
- **12 × 1M context slots** by default with prefix reuse, kept KV on compatible planned restarts, and headroom for vision. A new rank binary invalidates saved KV. Responses history handles are process-local.
- **Native images (fork):** CUDA ViT and aligner run inside `dsgb10_rank`; Rust `dsfront` prepares images for Chat, Responses and Anthropic Messages, including tool results. Set the native vision manifest as described in [the setup guide](ds41f-4xgx10-switchless/docs/native-vision.md#build-and-run). Video still requires the legacy PyAV sidecar.
- **Paged image history (fork):** rank 0 selects the real KV restart point, skips covered images and stages the rest by prefill window. A 1,000-image synthetic tool history was tested on four GB10s, including a cold KV rebuild from NVMe, a 1,001st image and same-size replacement. Paged requests are bounded by context and resources, not the legacy 100 images / 55,000 rows. [Limits, measured results and client examples](ds41f-4xgx10-switchless/docs/native-vision.md#paged-image-history).
- **Strictly lossless by default (`OEA=off`):** DSpark speculative drafting, MXFP4 single-user draft head, learned confidence gate, certified LM head, Gumbel-max sampling (`GSAMPLE=2` in the launcher), and copy drafts (`--prediction`).
- **Ready for Claude Code, OpenAI clients, and sparkDash on port `8888`** (default; restrict access to trusted clients):
  - OpenAI: `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/models` (`DeepSeek-V4.1-Flash-1214`)
  - Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
  - Monitoring: `GET /health`, `GET /metrics`

## What changed in RC2

The first screenshot used to make the frontend ignore an otherwise reusable text session.
RC2 can fork the matching text prefix **before the first image**. It also handles removing the
last image, keeps the original branch available, and favors a recently used session over a
nearly identical saved entry whose KV may no longer exist. The fix is in **`dsfront`**, not the
model weights. It requires no new client fields or feature flag.

| Warm conversation + two new images | Before the fix (`8c7361f`) | RC2 (`733c069` code) |
|---|---:|---:|
| Input tokens | 181,042 | 181,042 |
| Tokens reused | 0 | **180,012** |
| Tokens computed | 181,042 | **1,030** |
| Time to first text | 13.116 s | **0.487 s** |

One synthetic run per build on the same four-GB10 fleet, with a competing 608K-token image
history. All nine output hashes matched, including replacement and removal. This measures a
**cache hit**, not a faster cold prefill or an image-accuracy guarantee. A missing parent,
edited prefix or unavailable snapshot can still cause a cold read.
[Reproduce the test](ds41f-4xgx10-switchless/docs/native-vision.md#first-image-prefix-regression-2026-12-18).

**Memory policy change from RC1:** ordinary text and media generation now both stop accepting
new requests below 1,536 MiB of rank-0 `MemAvailable` (Critical below 1,024 MiB). This leaves
less headroom, not more free memory. [Large uploads retain their separate check](ds41f-4xgx10-switchless/docs/native-vision.md#limits-current-deployment).

### Upgrade from RC1

On rank 0, start from a clean checkout and back up your binaries and site settings.
Keep your existing `scripts/local.sh` and fleet file. Older examples set 16 slots; check both
`SLOTS` and `BIG_SLOTS` against the tested value of 12. Frontend restarts invalidate old
`previous_response_id` handles. If you are already running the frontend built from `733c069`,
you already have the fix.

```bash
# Assuming origin points to this fork. Fetch and build before stopping the service.
git fetch origin tag v1.6.0-rc.2
git switch --detach v1.6.0-rc.2
(cd ds41f-4xgx10-switchless/frontend && cargo build --locked --release)
DRY_RUN=1 ./start.sh
# After verifying the plan and draining requests:
./stop.sh
./start.sh
./status.sh
```

For a direct cable ring, use `./start-switchless.sh` for **both** the preview and start.
RC1 and RC2 use the same rank source. Custom launchers must actually install the rebuilt
`frontend/target/release/dsfront` on rank 0; pulling source alone does not update the running
process. For versions older than RC1, build the matching frontend and all four ranks together.

### Verify first-image reuse

After restarting, warm a long text conversation, then **append** a screenshot without editing
earlier turns. In `front.log`, `text-only prefix across modalities` identifies the selected
branch. Confirm the actual hit in `rank.0.log` (`reused N`) or the Responses result
(`usage.input_tokens_details.cached_tokens`). A large nonzero count is expected when that
prefix is still available. The two logs are under the fleet's `SERVICE_DIR/logs` on rank 0.

## RC1 benchmarks: long histories beside live generation

The following measurements are from **RC1**, not a rerun of the RC2 first-image test.

Opening an old conversation is not necessarily a cache hit: text similarity does not fill an
engine slot whose KV has been evicted or belongs to another model build. The RC targets that
workload and the opposite failure mode, a resident decoder falling back to one-token runs
whenever the reader is paged or resumed.

- **Size the work to what must be computed.** With one or two active decoders, a long uncached
  suffix can use 8,192-row encoder pieces instead of the 2,048-row short-turn window. Short
  turns, larger batches and idle prefill retain their existing policies. Gap feedback can
  shrink later pieces; the 260 ms objective is soft, not a latency guarantee.
- **Make each generation turn useful.** Long-read turns may verify up to three speculative
  steps. Layer boundaries preserve in-flight encoder work and a staged image page keeps its
  bounds through its own slices and replay. A blocked page poll does not spend fairness credit.
- **Keep validated Copy Draft state across pauses.** Eligible solo copy requests carry their
  matcher and bounded verified prefix across planned pauses, invalidating on replacement,
  mode changes, batch joins, cancellation or a bad prefix. Routine pause logs are summarized;
  `DSGB10_COPY_RESUME=0` reverts this optimization.
- **Move complete image rows without the CPU-socket bottleneck.** The RC mapped page transport
  uses the existing ordered GPU ring, with an optional cross-rank SHA-256 check, while limiting
  queued vision work to four layers at a time. Page bounds remain on the control channel.
  See [paged image history](ds41f-4xgx10-switchless/docs/native-vision.md#paged-image-history).

### Measured on the four-GB10 test fleet

These are **controlled synthetic tests**, not a replay of private conversations. Each row is
one run on the same TP4 fleet with a fresh engine cache and a separate profile launch. The
resident request primes about 275K text tokens, reuses them, and generates up to 4,096 tokens.
After output is flowing, a different ~211K-token request is inserted and must rebuild its KV.
“Resident tok/s” is generation during the cold request's prefill window, not whole-request
decode speed. The two native builds produce matching output hashes on these probes.

| Cold insertion beside a resident decoder | Previous dsgb10 | Mia stock v1.5 | **dsgb10 v1.6.0-rc.1** |
|---|---:|---:|---:|
| Text: time to first content in new conversation | 27.99 s | 67.13 s | **25.08 s** |
| Text: resident generation while that prefill runs | 15.23 tok/s | 37.80 tok/s | **25.99 tok/s** |
| Text: worst resident content gap | 106.67 ms | **74.13 ms** | 208.16 ms |
| Text: content time to finish 4,096 resident tokens | 67.05 s | 83.55 s | **62.43 s** |
| Four fresh 720p images: time to first content | 30.75 s | — | **26.04 s** |
| Four fresh 720p images: resident generation during prefill | 15.03 tok/s | — | **27.49 tok/s** |
| Varied-symbol synthetic text + four fresh 720p images: first content | 32.28 s | — | **27.06 s** |
| Same varied/images case: resident generation during prefill | 13.69 tok/s | — | **24.66 tok/s** |

The previous/new comparison uses the same frontend and native defaults; Mia is a **stock
upstream profile** with its 512-row active window and 5/4 draft settings, not a kernel-only
comparison. The tradeoff is explicit: Mia gives the resident writer substantially higher
throughput and lower gaps, but the newly opened conversation waits much longer. This RC favors
making both usable. A two-step trial reached first content sooner on text (22.29 s) but served
only 19.30 resident tok/s during the prefill; the release candidate uses three steps. The
four-image case always encodes four genuinely new images, while two larger text+image runs in
final validation had cached feature rows. See the [complete protocol, results and limitations](ds41f-4xgx10-switchless/docs/long-weave.md).

**This is a scheduling result, not a slower decoder.** In the earlier dedicated C1 code-decode
benchmark, before this RC's mixed-workload tuning, the integrated native fork measured
150.71 tok/s against Mia's 148.55 tok/s (the older fork was 147.27 tok/s). That is steady
single-stream generation, where our decoder was already at least on par and nominally slightly
quicker within the noise of that small comparison. The RC does not change the decode arithmetic.
Its single-run code smoke during final validation measured 159.93 tok/s. The 25.99 tok/s above
is the **service rate of the resident stream while another request is rebuilding 211K KV
tokens**, not its standalone decode speed: this profile intentionally gives that new reader a
larger share of the fleet. Mia reports 37.80 tok/s under the same overlap because its stock
512-row active window gives the writer more turns. Choose the column by the quantity you need:
standalone decode, time to first token for a newly opened history, or progress of an already
streaming answer during that cold read.

After rollout, five **production** requests with zero KV reuse and 256K–747K prompt tokens
logged 11,489–12,379 tok/s uncached prefill, about 11,870 tok/s weighted. The largest,
747,076 tokens, reached its first token in 65.026 s. Those five had no recorded decoder
interleaving during prefill. Under the controlled resident-writer test above, the effective
cold throughput for the larger workloads is about 8.1–8.5K tok/s when the whole wait is counted,
including the time spent serving the resident writer. Single-request 10K+ measurements should
not be presented as a concurrent-load guarantee.

### RC validation and known limits

- **Checks exercised:** CUDA fused-kernel reference checks (1,359 passed), speculative batch
  checks (4,796,434 passed), scheduler and ring-loss models (841,788 and 75,958 states),
  2,200 sliced Copy Resume cases, and Copy Draft output matching its uninterrupted reference
  (758 accepted drafts across 17 copy steps). The live suite passed Chat, Responses and
  Anthropic tool flows, 8/8 concurrent-vs-solo replies, 8/8 saved replies, EXIF and replacement,
  cancellation, and a 1,000-image paged history with warm resend, append, replacement and
  post-cancel recovery. The restored deployment reported no watchdog, numerical-corruption or
  error-log entries. The legacy video check was skipped in this round because PyAV was absent.
- **Deployment scope:** test and rollout used one four-GB10 fleet and the recipe's direct-opposite
  transport. This RC round did not claim a separate physical-switchless validation, a new
  sampling-accuracy matrix, or parity with every optional profile. The historical tables
  below are retained for reference and are not the evidence for these numbers.
- **Latency:** Prefill and decode share the fleet. Expect larger gaps while a big history or
  fresh image encoder is running; worst resident gaps above are **208 ms** on the text case
  and **264 ms** on the four-image case. “Cold” above refers to conversation KV reuse, not
  necessarily fresh image encoding. A history full of new large images remains encoder-bound.
- **Upgrade together:** stop all four ranks, back up binaries and configuration, and install
  the matching rank/frontend build. A new rank protocol or algorithm profile invalidates kept
  KV, so the first old conversation after an upgrade may need a cold read. Keep rank binaries
  and decision knobs identical across the fleet. To revert just the new scheduling policy set
  `DSGB10_PF_LONG_ROWS=0`, `DSGB10_COPY_RESUME=0`, `DSGB10_VISION_RING=0` and
  `DSGB10_VISION_QUEUE_LAYERS=0`; to revert any incompatible code change, restore the previous
  paired binaries. See [configuration](#configuration) for defaults.

## Historical performance (upstream v1.2 reference)

These upstream figures are retained for context. They use a different workload/profile from
the mixed cold-read-plus-resident-generator tests above.

Measured with [**sparkDash**](https://github.com/MiaAI-Lab/sparkDash) on four DGX Sparks (`spark1`–`spark4`) over a 200G ConnectX-7 RoCE switch (`DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`, `DSGB10_WIDE=64`, `DSGB10_COPY=1`, `DSGB10_GSAMPLE=2`, `DSGB10_GCOUPLE=0`, `DSGB10_BATCH_EXACT=1`, `OEA=off`).

### Decode (Prose, `temperature=1.0`, thinking on)

| Concurrency | Aggregate | Per stream | TTFT |
|---:|---:|---:|---:|
| **×1** | **99.1 tok/s** | 99.1 tok/s | 54 ms |
| **×2** | **126.0 tok/s** | 64.1 tok/s | 219 ms |
| **×4** | **176.1 tok/s** | 45.9 tok/s | 380 ms |
| **×8** | **226.3 tok/s** | 30.1 tok/s | 596 ms |
| **×16** | **276.9 tok/s** | 18.8 tok/s | 993 ms |

### Prefill

| Context | Prefill | TTFT | Tokens |
|---:|---:|---:|---:|
| **4K** | **11,464.9 tok/s** | 476 ms | 4,112 |
| **8K** | **10,717.0 tok/s** | 884 ms | 8,212 |
| **16K** | **10,983.9 tok/s** | 1.61 s | 16,401 |
| **32K** | **10,826.8 tok/s** | 3.15 s | 32,787 |
| **64K** | **10,827.1 tok/s** | 6.17 s | 65,556 |
| **128K** | **10,737.9 tok/s** | 12.33 s | 131,095 |
| **256K** | **10,588.9 tok/s** | 24.88 s | 262,165 |

### Quality & optional `OEA=4,12,9` (16 concurrent streams, `temperature=0`)

`OEA=off` is the default for strictly lossless multi-user serving. Setting `OEA=4,12,9` in `scripts/local.sh` adds ~15–16% multi-user throughput (never activates for a single user) with no measured accuracy drop across 298 paired tasks:

| Benchmark (16 concurrent streams) | `OEA=off` (default, lossless) | `OEA=4,12,9` (opt-in) | Delta |
|---|---:|---:|---:|
| **MATH-500 Level 5** (134 tasks, `thinking=True`, 8K max) | 130/134 (**97.01%**) · 225.2 tok/s | 131/134 (**97.76%**) · 258.9 tok/s | +1 task (*p* = 1.0) · **+15.0%** tok/s |
| **HumanEval** (164 tasks, `thinking=False`, 512 max) | 160/164 (**97.56%**) · 271.1 tok/s | 159/164 (**96.95%**) · 294.7 tok/s | -1 task (*p* = 1.0) · **+8.7%** tok/s |
| **`bench.py distinct 16`** (3-run median, 512 tokens) | 352.0 tok/s | 408.4 tok/s | **+16.0%** tok/s |

## Quick start

### 1. Prerequisites

- Four DGX Spark / GB10 boxes (`spark1`–`spark4`), passwordless SSH from rank 0 to ranks 1–3, Ubuntu 24.04 with CUDA 13.0, `libibverbs-dev`, CMake 3.28+, Rust (`cargo`), Python 3, `rsync`, `curl`, `flock`, `hf` (or `huggingface-cli`), and `kho=off` in `/proc/cmdline` on every box.
- Uniform GPU clock ceiling on all four Sparks (`sudo nvidia-smi -lgc 0,2200` on each): all ranks synchronize twice per layer, so the slowest GPU sets the pace.
- Free NVMe: ~650 GB on rank 0 (510 GB checkpoint + rank 0 files), ~200 GB each on ranks 1–3.

### 2. Configure your four Sparks

```bash
git clone --branch v1.6.0-rc.2 https://github.com/jasonchen18616/dsgb10.git
cd dsgb10
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh for your workers, network, and checkpoint.
```

Place your fleet topology at `~/fleet.conf` (see [the example](ds41f-4xgx10-switchless/fleet/homelab.conf)).
Set `RANK1_SSH` through `RANK3_SSH` to match `WORKER`, `WORKER2`, `WORKER3` exactly. Adapt the
RDMA interfaces, IPs and storage paths to your machines. The example enables keyless LAN access;
set `LISTEN_ADDRS=127.0.0.1` for local testing or configure `API_KEY_FILE` and trusted interfaces.

**For native screenshots**, prepare the checkpoint first. For a fresh install using the default
checkpoint path, run the following from the repository root. Skip the first command if the
weights and checkpoint are already prepared. Use your actual checkpoint path if it differs.

```bash
./scripts/prepare-weights.sh
python3 ds41f-4xgx10-switchless/tools/vision/pack_native.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214" \
  --out "$HOME/dsgb10/vision/vision_weights"
```

Then set these in `scripts/local.sh` for still images without the Python video service:

```bash
VISION=0
DSGB10_VISION_WEIGHTS="$HOME/dsgb10/vision/vision_weights.manifest"
```

`VISION` controls the legacy video sidecar, **not** the native image encoder. Confirm
`DSGB10_VISION_WEIGHTS` appears in the dry run and `native vision loaded` in the rank-0 log.

### 3. Preview and start

Choose **one** launcher for your network. For a 200G RoCE switch:

```bash
DRY_RUN=1 ./start.sh    # review fleet, addresses, model, vision manifest and slots
./start.sh
./status.sh
```

For later maintenance, `./stop.sh` stops all ranks gracefully and archives logs. Only use
`./stop.sh --forget` if you intend to **discard kept sessions**. To use the alternate
checkpoint, set `DERISKED=1` before weight preparation and use its matching vision manifest.

### Four Sparks cabled as a ring (no switch)

For four Sparks cabled directly in a ConnectX-7 ring (`rank 0 -> rank 1 -> rank 2 -> rank 3 -> rank 0`, one subnet per cable):

```bash
DRY_RUN=1 ./start-switchless.sh
./start-switchless.sh
./status.sh
```

`./start-switchless.sh` runs `./start.sh` with `FABRIC_MODE=ring`, keeping `DSGB10_RING_DIRECT` and `DSGB10_RING_RSBAL` off so neighbours relay to the opposite rank.

## Using with Claude Code

```bash
export ANTHROPIC_BASE_URL=http://<spark1-lan-ip>:8888
export ANTHROPIC_API_KEY=none
export ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214
claude
```

## Validation and optional systemd unit

End-to-end HTTP validation scripts (adapted from Mia's AI Lab's 2x-Spark suite) live in [`tools/validate/`](tools/validate/):

```bash
python3 tools/validate/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214
python3 tools/validate/anthropiccheck.py
python3 tools/validate/toolcheck.py
python3 tools/validate/prompt_reuse.py
python3 tools/validate/needle.py
```

For optional boot persistence, copy [`systemd/ds41f-1214.service`](systemd/ds41f-1214.service) to `~/.config/systemd/user/`, set `WorkingDirectory`, and enable it with `systemctl --user enable --now ds41f-1214.service`.

## Configuration

Every default is defined in [`scripts/config.sh`](scripts/config.sh). Exported environment variables override `scripts/local.sh`.

| Variable | Default | Purpose |
|---|---|---|
| `WORKER`, `WORKER2`, `WORKER3` | `spark2`, `spark3`, `spark4` | SSH targets for ranks 1–3 |
| `FLEET_FILE` | `~/fleet.conf` | Fleet topology and per-rank paths |
| `FABRIC_MODE` | `switch` | `switch` (`./start.sh`) or `ring` (`./start-switchless.sh`) |
| `PORT` | `8888` | HTTP listen port (`DSGB10_PROD=1` set automatically for `8888`) |
| `API_KEY_FILE` | `none` | `none` for keyless LAN serving, or path to a `chmod 600` key file |
| `LISTEN_ADDRS` | `auto` | `auto` binds loopback + all non-Docker local IPv4 addresses |
| `DERISKED` | `0` | `0`: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); `1`: [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) |
| `MODEL_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model ID (`DeepSeek-V4.1-Flash-1214-DERISKED-FP8` when `DERISKED=1`) |
| `CHECKPOINT_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214` | Local HF checkpoint dir (`...-DERISKED-FP8` when `DERISKED=1`) |
| `AUTO_DOWNLOAD` | `1` | `1`: auto-download, convert, and distribute weights if missing |
| `MAX_CTX`, `SLOTS`, `BIG_SLOTS` | `1048576`, `12`, `SLOTS` | Context and live slot counts; check machine-specific overrides before upgrading. |
| `PREFILL_ROWS`, `RING_CAP_BYTES` | `12288`, `16777216` | Idle prefill window and per-collective capacity. |
| `WEAVE_ROWS`, `WEAVE_MS` | `2048`, `76` | Base active window and soft decode-turn budget. See the [long-read profile](ds41f-4xgx10-switchless/docs/long-weave.md). |
| `DSGB10_PF_LONG_ROWS`, `DSGB10_PF_LONG_STEPS`, `DSGB10_PF_LONG_TARGET_US` | `8192`, `3`, `260000` | Up to two active decoders and at least 32K newly read rows. Set long rows to 0 to disable. |
| `DSGB10_COPY_RESUME` | `1` | Continue an eligible solo copy matcher after a planned pause. |
| `DSGB10_VISION_RING`, `DSGB10_VISION_QUEUE_LAYERS` | `1`, `4` | Mapped BF16 page transport and limited GPU enqueue depth. Set both to 0 for the old paths. |
| `SESSION_MARGIN_GIB` | `3.25` | Kept clear when sizing the session pool, in addition to the growing Engram cache. |
| `DSGB10_SSE_PACE_MS` | `0` | Immediate delivery; set 1–35 to opt in to pacing. |
| `ENCODING` | `1214` | `1214`: 1214 `tokenize_prompt` control-token boundaries (`1017` or `v4.1` legacy) |
| `VISION` | `1` | upstream recipe: enable the legacy video side-encoder (native image vision is loaded by `DSGB10_VISION_WEIGHTS`; see below) |
| `VISION_MAX_IMAGES` | `100` | Legacy sidecar/video setting, not a paged still-image limit. |
| `VISION_MAX_ROWS` | `55000` | Legacy non-paged `--max-image-rows`; paged inputs count against context instead. |
| `DSGB10_VISION_PAGED` | `1` with native weights | Set `0` in the rank-0 environment for the legacy lease protocol. |
| `DSGB10_VISION_CACHE_DIR` | unset | Optional private absolute local directory outside Git. `DSGB10_VISION_CACHE_MIB` defaults to 32768, `DSGB10_VISION_CACHE_TTL_S` to 86400. Contains sensitive derived image data. |
| `--max-inline-mb` (frontend) | `0` (no extension) | Optional larger total HTTP allowance for inline images only, at most 512 MiB. Ordinary bodies still default to 64 MiB. |
| `VISION_PYTHON` | `auto` | legacy video side-encoder Python (PyTorch+CUDA, Pillow, safetensors, PyAV); native images do not need it |
| `DSGB10_VISION_WEIGHTS` (fork) | unset in `config.sh` | Absolute path to the rank-0 native vision manifest. Weights load before session pool sizing; follow [Quick start](#quick-start) to pack them. |
| `DSGB10_VISION_ROW_BUDGET` (fork) | `110000` | rank-0 engine env: hard ceiling on unique resident shared vision rows across cache, outstanding leases and requests; a shared block counts once. |
| `OEA` | `off` | `off` for strictly lossless multi-user MoE; `4,12,9` for opt-in +15–16% c16 tok/s |
| `THINKING` | `0` | `0`: off unless requested; `1`: on by default |
| `DRY_RUN` | `0` | `1`: print resolved configuration and exit |

## Credits

See [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE) for full authorship and licence notices.

- **Base release:** Mia's AI Lab ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab)) — [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) **v1.2** (MIT); this fork is built on that release.
- **dsgb10 native-vision fork additions:** in-engine CUDA ViT/aligner (`engine/vision`), Pillow-compatible Rust pre-processing, lease-based rows transfer, rows/pre-processing caches, tool-image adapter fixes, access logging and docs (MIT, same licence).
- **Native GB10 engine, kernels, RoCE ring, drafter, and Rust frontend:** authored by Andy Shu ([`@blaesus`](https://github.com/blaesus)) in [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) (MIT).
- **Multi-user serving, 1M context, wide-step batching, stack4, stack5, and copy drafts:** authored by Pico (Patrick Moorhead, [`@Picom-code`](https://github.com/Picom-code)) in [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT).
- **Model weights, reference code, DSpark drafter, and chat encoding:** authored by DeepSeek ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT).
- **Optional `DERISKED=1` FP8 weights:** authored by Blackfrost Research ([`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)).
- **Hardware platform and SPEED-Bench / AIPerf tooling:** NVIDIA (DGX Spark / GB10).
- **Integrated upstream pull requests:**
  - [`@ajclark`](https://github.com/ajclark) — PR [`#40`](https://github.com/Picom-code/pico-dgx-ds4/pull/40) (`+inf` Gumbel noise fix in `sample.cu` and `dspark.cu`).
  - [`@grisetio`](https://github.com/grisetio) — PR [`#19`](https://github.com/Picom-code/pico-dgx-ds4/pull/19) (`DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set).
  - [`@SvangenStudios`](https://github.com/SvangenStudios) — PR [`#10`](https://github.com/Picom-code/pico-dgx-ds4/pull/10) (RoCE v2 GID lookup by IPv4 address).
  - [`@meanaverage`](https://github.com/meanaverage) and [`@piresbruno`](https://github.com/piresbruno) — PRs [`#39`](https://github.com/Picom-code/pico-dgx-ds4/pull/39) and [`#49`](https://github.com/Picom-code/pico-dgx-ds4/pull/49) (`/metrics` Prometheus and sparkDash counters and timings).
  - [`@mfellner`](https://github.com/mfellner) — PR [`#47`](https://github.com/Picom-code/pico-dgx-ds4/pull/47) (Anthropic Messages API `/v1/messages` and `/v1/messages/count_tokens`).
  - [`@cawilliamson`](https://github.com/cawilliamson) — PR [`#37`](https://github.com/Picom-code/pico-dgx-ds4/pull/37) (Engram `io-wq` workers off the reader's CPU).
  - [`@cryptobandit-builds`](https://github.com/cryptobandit-builds) — PR [`#55`](https://github.com/Picom-code/pico-dgx-ds4/pull/55) (opt-in `--engram-prefault` startup row-cache commit).
  - [`@MiaAI-Lab`](https://github.com/MiaAI-Lab) — PRs [`#4`](https://github.com/Picom-code/pico-dgx-ds4/pull/4), [`#5`](https://github.com/Picom-code/pico-dgx-ds4/pull/5), and [`#6`](https://github.com/Picom-code/pico-dgx-ds4/pull/6) (thinking options, 100-image requests, video input), plus the `DeepSeek-V4.1-Flash-1214` recipe harness (`start.sh`, `start-switchless.sh`, `stop.sh`, `status.sh`, `scripts/`).
- **Validation suite (`tools/validate/`, Apache-2.0):** Eduardo Florencio (`anthropiccheck.py`), Alexbob0 (`end_of_turn.py`), and Mia's AI Lab (`validate.py`, `toolcheck.py`, `prompt_reuse.py`, `prefix_fanout.py`, `needle.py`, `client.py`, `checklib.py`).
- **Published methods implemented in `pico-dgx-ds4` stack4:** DeepSeek's DSpark (arXiv 2607.05147), Carryover Drafting (arXiv 2609.14717), certhead by Nick Harris ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)), CSV-Decode (arXiv 2511.21702), FR-Spec (arXiv 2502.14856), and TVP (arXiv 2611.00588).
- **Clean-room `v1.2` audit reference:** Christopher Owen ([`@christopherowen`](https://github.com/christopherowen)) authored [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), whose audit surfaced several (not all) of the `v1.2` reliability, validation, and ops concepts; zero code was copied (see [`CREDITS.md`](CREDITS.md)).

## Licence

MIT — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
