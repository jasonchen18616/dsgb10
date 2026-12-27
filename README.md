<h1 align="center">
  <img src=".github/dsgb10.png" width="100%" alt="dsgb10 — Native vision for long-running agents · DeepSeek-V4.1-Flash-1214 on four DGX Sparks" />
</h1>

<p align="center">
  <strong><a href="https://github.com/jasonchen18616/dsgb10/tree/v1.6.0-rc.4">Recommended: v1.6.0-rc.4</a></strong> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#upgrade-to-rc4">Upgrade to RC4</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#configuration">Configuration</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

> [!IMPORTANT]
> **We strongly recommend [cloning the `v1.6.0-rc.4` tag](#quick-start) for new deployments and benchmarks.** RC4 adds [namespace tools](ds41f-4xgx10-switchless/docs/responses.md#namespace-tools) directly to the OpenAI Responses API. No proxy or extra port is needed.
>
> **Already deployed?** [Upgrade to RC4](#upgrade-to-rc4). From RC3, rebuild only the rank-0 Rust frontend. From RC2 or earlier, rebuild the frontend and CUDA engine together.

**dsgb10** serves [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four NVIDIA DGX Sparks. It's built for coding and computer-use agents that read large repositories, call tools and bring screenshots back into the same conversation.

**One screenshot, four GPUs.** [Native vision SP4](ds41f-4xgx10-switchless/docs/native-vision.md#single-image-sequence-parallelism) splits one image's patch sequence across four ranks while keeping full-image attention. In the RC3 test on four idle Sparks, median time to first text for a fresh 1568×980 PNG fell from 652 to 447 ms. Opt-in; requires a matching rank build and vision weights on all four nodes. No Python vision service.

**Stop and continue.** RC3 can retain the verified input when the client disconnects during generation. In a [four-Spark replay](#stop-and-continue), the next turn reused 582,578 of 583,041 tokens. No new launch flags.

**[DeepSeek Messages dynamic tools](#deepseek-messages-dynamic-tools).** Installing or disabling a plugin mid-session no longer requires rewriting the initial tool list. RC3 fixes `unsupported block type tool_addition`.

**An agent has already read 180,000 tokens. Should it read them all again when you add screenshots?** In our [RC2 test](#what-changed-in-rc2), dsgb10 reused that history, encoded two new screenshots and returned the first text in **0.487 seconds**. The previous build reread the entire conversation and took **13.116 seconds**.

| Deployment | Native images | Client APIs |
|---|---|---|
| 4 × GB10 · TP4 · native FP8/FP4 | Rust preprocessing · CUDA ViT + aligner | OpenAI Responses & Chat Completions |
| 12 slots · up to 1,048,576 tokens each | Paged history · RAM + optional NVMe cache | Anthropic Messages · streaming tool calls |

## What dsgb10 adds

Follow a screenshot from a tool result through the Rust frontend, the CUDA vision encoder and the four-rank scheduler:

| When the agent… | What the server does | Implementation |
|---|---|---|
| Adds its first screenshot or removes the last one | Forks the matching text prefix into a new session. Reuse stops before the first image on either side, preserving the original branch. | [Session matching](ds41f-4xgx10-switchless/frontend/src/session.rs) · [KV rules](ds41f-4xgx10-switchless/docs/protocol.md#sessions-and-exact-prefix-reuse) |
| Returns a screenshot from a tool | Reads orientation and dimensions in Rust. On a cache miss, the CUDA vision tower and aligner run inside the inference engine. Still images need no Python service. | [Preprocessing](ds41f-4xgx10-switchless/frontend/src/vision_preproc.rs) · [CUDA vision](ds41f-4xgx10-switchless/engine/vision/vision.cu) |
| Resends a long image history | Skips images already covered by KV. For the rest, stages only the current window and shares BF16 image rows over the GPU ring. A same-size replacement is checked by fingerprint, not dimensions alone. | [Pager](ds41f-4xgx10-switchless/engine/server/vision_pager.h) · [Transport](ds41f-4xgx10-switchless/engine/comm/collectives.cu) · [Disk cache](ds41f-4xgx10-switchless/engine/server/vision_disk.h) |
| Starts another long conversation while one is generating | Chooses prefill work by **uncached** length and active streams. Decoders run between layer slices, and an eligible solo request can carry its copy matcher across pauses. | [Scheduler](ds41f-4xgx10-switchless/engine/server/weave.h) · [Copy resume](ds41f-4xgx10-switchless/engine/server/copy.h) |
| Continues a tool loop with `previous_response_id` | Shares earlier turns and inline image sources across branches. Clients can send just the next input instead of a growing archive. | [Responses](ds41f-4xgx10-switchless/frontend/src/responses.rs) · [Image history](ds41f-4xgx10-switchless/frontend/src/history_images.rs) |
| Changes tools during a Messages conversation | Defers schemas until activation, replays additions and removals in order, and checks new calls against the active names before streaming them. | [Tool replay](ds41f-4xgx10-switchless/frontend/src/anthropic/tool_updates.rs) · [Protocol](ds41f-4xgx10-switchless/docs/anthropic.md#dynamic-tools-in-deepseek-messages) |

[Project lineage and credits](#credits) · [Native vision design](ds41f-4xgx10-switchless/docs/native-vision.md) · [Serving protocol](ds41f-4xgx10-switchless/docs/protocol.md)

## Benchmarks

These tests answer different questions. **Time to first text** is measured at the client. A warm hit, a cold image encode and a second conversation competing for compute are different workloads.

### What changed in RC2

A competing 608K-token image history shared a shorter prefix with the new request. Before the fix, the frontend ignored the better text parent. RC2 checks both types, verifies the token boundary and asks the engine to reuse only that safe prefix.

| Warm text conversation + two new images | Before (`8c7361f`) | RC2 (`733c069` code) |
|---|---:|---:|
| Input tokens | 181,042 | 181,042 |
| Tokens reused | 0 | **180,012** |
| Tokens computed | 181,042 | **1,030** |
| Time to first text | 13.116 s | **0.487 s** |

One synthetic run per build on the same four Sparks. Both builds encoded both images. All nine output hashes matched, including image replacement, removal and a return to the original text branch. This is a cache-reuse improvement, not a 27× speedup in raw model compute. [Method and commands](ds41f-4xgx10-switchless/docs/native-vision.md#first-image-prefix-regression-2026-12-18) · [Regression test](ds41f-4xgx10-switchless/tools/vision/modal_reuse_test.py)

### A tool history with 1,000 screenshots

In an earlier paging test, the engine processed **1,000 distinct 1280×720 images** in 71 windows. Only 8,178 image rows were staged in the largest window, out of 578,000 across the request.

| Operation on the same history | Input tokens | KV reused | First text |
|---|---:|---:|---:|
| First load, all 1,000 images new | 579,081 | 0 | 394.492 s |
| Resend the entire request | 579,081 | 579,080 | **0.952 s** |
| Append one 96×96 image by response ID | 579,289 | 579,083 | **0.241 s** |
| Replace the last 720p image with one of the same size | 579,081 | 577,536 | 1.709 s |

The test used loopback, an 8,192-row window and an opt-in large upload limit. **Paging removes the legacy 100-image / 55,000-row limits for still images**, but every image still consumes context. Transporting the history doesn't guarantee the model can identify an arbitrary frame in a repetitive sequence. [Full results and retrieval limits](ds41f-4xgx10-switchless/docs/native-vision.md#paged-verification-on-four-gb10s)

### A cold conversation beside a live agent

In the RC1 scheduling test, a second conversation submitted **210,962 uncached tokens** while a resident agent was generating 4,096 tokens from a 275K-token history. RC2 retains this rank implementation.

| Client or engine measurement | Earlier dsgb10 | Mia v1.5 reference | dsgb10 RC1 |
|---|---:|---:|---:|
| New conversation: first text | 27.99 s | 67.13 s | **25.08 s** |
| Resident agent: tokens/s during cold prefill | 15.23 | **37.80** | 25.99 |
| Resident agent: worst content gap | 107 ms | **74 ms** | 208 ms |
| Resident agent: total time for 4,096 tokens | 67.05 s | 83.55 s | **62.43 s** |

The reference profile gave the resident stream smoother output. Our profile let the new conversation start sooner. These are single runs with different scheduling and draft settings; the reference generated different text. The overlap rate is **not** standalone decode speed. An earlier two-run single-stream code comparison measured 150.71 tok/s for dsgb10 and 148.55 for the reference, a small difference that may be noise.

With **no interleaved decode**, five zero-KV production reads of 256K–747K tokens logged **11,489–12,379 prefill tok/s**. Two requests reused image features. Those are engine measurements, not concurrent throughput guarantees.

[Mixed-workload method and results](ds41f-4xgx10-switchless/docs/long-weave.md) · [Single-stream and multi-stream tests](ds41f-4xgx10-switchless/docs/agent-serving.md) · [Historical upstream tables](https://github.com/jasonchen18616/dsgb10/blob/v1.6.0-rc.2/README.md#historical-performance-upstream-v12-reference)

### Independent RC2 evaluation on a switchless ring

[Muwahhidun's four-Spark test in Issue #1](https://github.com/jasonchen18616/dsgb10/issues/1#issuecomment-7854266390) paired 43 new 1280×720 PNGs (24,912 input tokens) with a 209,503-token text request. The image request reached first text in roughly half the time on RC2 at all three launch offsets. Median time to finish **both** requests fell from 34.81 to 30.07 s (13.6%).

| Text started 3 s before images | Muwahhidun's Mia v1.6 build | dsgb10 RC2 |
|---|---:|---:|
| Image request: first text | 32.009 s | 14.510 s |
| Text request: first text | 27.603 s | 29.863 s (slower) |
| Both requests complete | 35.058 s | 29.918 s |

One pair per offset per build, short “OK” replies, same hardware and checkpoint. This compares **complete configurations**, not encoders alone: patched Mia with PyTorch Vision and 16 slots ran first, then RC2 with rank-0 native paged Vision, 12 slots and no disk vision cache. Schedulers differed. In a separate control, changing text before the same images yielded **zero prompt KV hits** on both builds but RC2 did no new ViT work.

Muwahhidun's [later four-encoder experiment](https://github.com/jasonchen18616/dsgb10/issues/1#issuecomment-7868487050) used a modified Mia build, **not** stock RC2. It targets fresh images, not [KV reuse after stopping a turn](#stop-and-continue).

## Quick start

**Use the RC4 tag for a reproducible installation.** Start on rank 0. The other three machines run tensor-parallel workers. For an existing checkout, follow the [upgrade steps](#upgrade-to-rc4).

### 1. Prepare the fleet

- Four 128 GB DGX Spark / GB10 machines, with a 200G ConnectX-7 RoCE switch or a four-box cable ring. Rank 0 needs noninteractive SSH to all three workers.
- Ubuntu 24.04, CUDA 13.0, `libibverbs-dev`, CMake 3.28+, Rust with Cargo, Python 3, `rsync`, `curl`, `flock`, and `hf` or `huggingface-cli`. On kernel `7.0.0-1019-nvidia`, the [launcher preflight](scripts/common.sh#L342-L370) requires `kho=off` on each machine.
- Allow about 650 GB of free NVMe on rank 0 for the default checkpoint and rank files, and about 200 GB on each worker. Reserve extra space for optional caches.

```bash
git clone --branch v1.6.0-rc.4 https://github.com/jasonchen18616/dsgb10.git
cd dsgb10
git describe --tags --exact-match  # v1.6.0-rc.4
cp scripts/local.sh.example scripts/local.sh
```

Create `~/fleet.conf` using the [fleet example](ds41f-4xgx10-switchless/fleet/homelab.conf) as a template. Set the actual hostnames, RDMA devices, addresses, lock and storage paths. Match `RANK1_SSH` through `RANK3_SSH` to `WORKER`, `WORKER2`, `WORKER3` in `scripts/local.sh`.

> [!WARNING]
> The example defaults to **unauthenticated LAN access**. For a local trial, set `LISTEN_ADDRS=127.0.0.1` in `scripts/local.sh`. For shared use, configure trusted interfaces and `API_KEY_FILE` with mode `0600` before starting.

### 2. Enable native screenshots

The launcher uses the [official 1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by default. If the checkpoint and rank weights are already prepared, skip the first command. Use the matching checkpoint directory if yours differs.

```bash
./scripts/prepare-weights.sh
python3 ds41f-4xgx10-switchless/tools/vision/pack_native.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214" \
  --out "$HOME/dsgb10/vision/vision_weights"
```

In `scripts/local.sh`:

```bash
VISION=0  # disables the legacy video service, not native images
DSGB10_VISION_WEIGHTS="$HOME/dsgb10/vision/vision_weights.manifest"
```

For text only, omit the manifest and set `VISION=0`. Video needs the separate Python/PyAV service. [Vision setup and limits](ds41f-4xgx10-switchless/docs/native-vision.md#build-and-run)

**To use single-image SP4**, first place the same `vision_weights.manifest` and `vision_weights.bin` at the configured paths on **all four machines**. The launcher distributes the rank executable, **not** these weights. Then add this line to `scripts/local.sh`:

```bash
DSGB10_VISION_SP4=1  # default 0: local encoder; 2: also check against rank 0
```

With the fleet idle, send one new large screenshot and look for `vision SP4: grid=` in the rank-0 log. A cache hit skips encoding; small images and busy streams can use the local path. [Deployment, memory, verification and benchmarks](ds41f-4xgx10-switchless/docs/native-vision.md#single-image-sequence-parallelism)

### 3. Preview and start

For a **RoCE switch**:

```bash
DRY_RUN=1 ./start.sh
./start.sh
./status.sh
```

#### Four Sparks cabled as a ring (no switch)

For a [switchless ring](ds41f-4xgx10-switchless/docs/ring.md), use these commands *instead*. List the workers in physical cable order, with one subnet per link.

```bash
DRY_RUN=1 ./start-switchless.sh
./start-switchless.sh
./status.sh
```

Check the preview for the intended addresses, 12 slots and `DSGB10_VISION_WEIGHTS`. Look for `native vision loaded` in the rank-0 log. For a graceful shutdown use `./stop.sh`; `./stop.sh --forget` also discards kept sessions.

<a name="upgrade-to-rc3"></a>

## Upgrade to RC4

Run on rank 0 from a clean checkout. Back up your site settings and binaries. **Restarting `dsfront` invalidates `previous_response_id` handles**, even if engine KV survives. Keep client-side history for replay. On a cable ring, substitute `./start-switchless.sh` for `./start.sh` in both the preview and start commands.

```bash
git fetch origin tag v1.6.0-rc.4
git switch --detach v1.6.0-rc.4
git describe --tags --exact-match  # v1.6.0-rc.4
```

**From RC3:** only the OpenAI Responses implementation in `dsfront` changed. Keep the existing CUDA rank binaries, weights and launch settings. No worker rebuild or new flags are required. Build before draining clients:

```bash
(cd ds41f-4xgx10-switchless/frontend && cargo build --locked --release)
DRY_RUN=1 ./start.sh
# Check the preview, pause new submissions and let in-flight requests finish.
./stop.sh
./start.sh
./status.sh
```

**From RC2 or earlier:** rebuild both the Rust frontend and CUDA engine. Check slot overrides and [prepare the vision weights](#2-enable-native-screenshots) on all four nodes if enabling SP4. Use a separate spill directory to preserve old KV snapshots for rollback: a different engine build or execution profile can force a cold first turn.

```bash
DRY_RUN=1 ./start.sh
# Verify the fleet and SP4 settings, then drain clients before stopping.
./stop.sh
REBUILD=1 ./start.sh
./status.sh
```

Custom launchers must install the new `dsfront` on rank 0. Keep all four ranks on the same `dsgb10_rank` build. Check for `packed weights and layouts agree` on each rank when SP4 is enabled.

## Connect an agent

| Interface | Routes |
|---|---|
| OpenAI Responses | `POST /v1/responses` · `GET /v1/responses/{id}` · `POST /v1/responses/{id}/cancel` |
| OpenAI Chat | `POST /v1/chat/completions` · `GET /v1/models` |
| Anthropic / DeepSeek Messages | `POST /v1/messages` · `POST /v1/messages/count_tokens` |
| Operations | `GET /health` · `GET /metrics` |

### OpenAI Responses namespace tools

**New in RC4.** `POST /v1/responses` accepts `type: "namespace"` groups containing `function` and `custom` tools. For example, both `docs` and `tickets` can declare `search`. Use the call's `namespace` and `name` to select the tool, then return its result with the original `call_id`. The namespace is preserved in JSON, streaming output items and history replay.

Named `tool_choice` is prompt guidance, not a decoding guarantee. The client executes tools; RC4 does not add hosted `tool_search`. [Request format, examples and limitations](ds41f-4xgx10-switchless/docs/responses.md#namespace-tools)

### Stop and continue

**New in RC3.** If you stop a reply in a conversation with screenshots or interrupt a tool call while its arguments are streaming, you can immediately ask the agent to continue or change direction.

The client must resend the conversation with the next instruction, but can omit the partial answer. The frontend verifies that prefill finished and indexes only the input. This **reuses the prompt prefix**; it does not resume a tool or recover lost history. Editing earlier turns, restarting the service or evicting the cache can still force a cold read. Replacing an image, even with one of the same size, ends reuse at or before that image.

**How to verify:** interrupt **after generation starts**. Look for `indexed input only` in the frontend log, then check `reused … (snapshot)` or `reused … (live)` in the next rank-0 `restart:` line. For streaming Messages, read `usage.cache_read_input_tokens` from the retry's final `message_delta`, not `message_start`. `vit=0` alone only means no new vision encoding. A cancellation with zero generated tokens does not establish a new input checkpoint.

Synthetic Messages replays on four GB10s (1214, greedy, thinking off), closing the stream during generation and immediately resubmitting. One run per row; independent prefixes prevent accidental reuse. Times are client time to first text on the **retry**.

| Replay | Input | Cached | Recomputed | First text |
|---|---:|---:|---:|---:|
| Before (`a09129a`), 32K padding | 35,805 | 0 | 35,805 | 2.721 s |
| After, 32K padding | 35,807 | 35,344 | 463 | 0.270 s |
| After, 580K padding | 583,041 | 582,578 | 463 | 0.316 s |
| After, 49 synthetic images + a tool schema, partial answer omitted | 589,392 | 588,800 | 592 | 0.350 s |

[Recovery rules and test commands](ds41f-4xgx10-switchless/docs/protocol.md#interrupted-turns) · [Single-image Messages / Responses replay](ds41f-4xgx10-switchless/tools/vision/cancel_resume_test.py)

### DeepSeek Messages dynamic tools

**DeepSeek Harness:** If installing a plugin mid-conversation triggers `unsupported block type tool_addition`, [upgrade to RC4](#upgrade-to-rc4) and continue in the same conversation. There's no need to clear the history or reinstall the plugin. The client must preserve tool declarations and updates. The first request after a restart may need a fresh prefill.

Dynamic tools and interrupted-turn recovery are frontend features introduced in RC3. They do not require SP4.

Declare a tool once in `tools` with `defer_loading: true`. After a user or tool-result turn, append an update **inside `messages`**:

```json
{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"lookup"}}]}
```

Use `tool_removal` with the same reference to deactivate it. Keep the declaration and previous updates when replaying history. A changed schema or a client that rebuilds the initial catalog can still cause a cache miss. [Complete example, validation and limits](ds41f-4xgx10-switchless/docs/anthropic.md#dynamic-tools-in-deepseek-messages) · [Loopback regression test](ds41f-4xgx10-switchless/frontend/tools/dynamic_tools_test.py)

### Send only the next screenshot

This Python 3 example uses only the standard library. On a keyless, loopback-only test instance with native vision enabled, it stores a text turn, then sends just one local PNG and a question. Keep the returned response ID private.

```python
import base64, json, urllib.request
from pathlib import Path

base = "http://127.0.0.1:8888/v1"
with urllib.request.urlopen(base + "/models", timeout=10) as reply:
    model = json.load(reply)["data"][0]["id"]

def respond(**turn):
    payload = json.dumps(dict(model=model, store=True, max_output_tokens=128, **turn)).encode()
    req = urllib.request.Request(base + "/responses", payload, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as reply:
        return json.load(reply)

first = respond(input="We are debugging a settings dialog. Focus on the Save button.")
png = base64.b64encode(Path("screenshot.png").read_bytes()).decode()
next_turn = respond(previous_response_id=first["id"], input=[{
    "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + png},
        {"type": "input_text", "text": "What state is the Save button in?"},
    ],
}])
print(next_turn["output"])
print("Cached tokens:", next_turn["usage"]["input_tokens_details"]["cached_tokens"])
```

You can also resend the full conversation. Stored response IDs refer to frontend history, not guaranteed engine KV hits. Keep source history on the client if you need to recover after a restart. [History and privacy](ds41f-4xgx10-switchless/docs/native-vision.md#client-usage)

### Verify first-image reuse

Warm a long text conversation, then append a screenshot **without editing earlier turns**. The frontend logs `text-only prefix across modalities` when it selects a cross-type parent. Verify the actual hit in `usage.input_tokens_details.cached_tokens` or the engine's `reused N` entry in `rank.0.log`. Both `front.log` and `rank.0.log` live under `SERVICE_DIR/logs` on rank 0.

### Using with Claude Code

For a loopback-only, keyless test service running on the same host:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8888
export ANTHROPIC_API_KEY=none
export ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214
claude
```

## RC validation and known limits

- **Coverage:** we tested [RC3 single-image SP4](ds41f-4xgx10-switchless/docs/native-vision.md#single-image-sequence-parallelism) on four GB10s with direct opposite-rank transport. [Muwahhidun's switchless-ring evaluation](#independent-rc2-evaluation-on-a-switchless-ring) covers RC2, not RC3 SP4. Neither test validates legacy video.
- **Memory:** the RC2 default guard rejects new text and media generation below 1,536 MiB of rank-0 `MemAvailable`. Critical starts below 1,024 MiB. This leaves less headroom than RC1. Large uploads have an [independent memory check](ds41f-4xgx10-switchless/docs/native-vision.md#limits-current-deployment).
- **History:** context, HTTP body limits, image budgets and the 16,384-descriptor safety bound still apply. Identical image features do not guarantee matching conversation KV. Missing snapshots or changed prefixes can force a cold read.
- **Concurrency:** the 12 × 1M profile describes capacity, not a test of twelve simultaneous million-token conversations. Cold reads and live decoders compete for compute.

### Validation and optional systemd unit

Run the [HTTP checks](tools/validate/) against an isolated test instance. The longer [image history](ds41f-4xgx10-switchless/tools/vision/bench_paged.py) and [mixed-load](ds41f-4xgx10-switchless/tools/long_weave.py) tests consume substantial resources.

```bash
python3 tools/validate/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 --require-vision
python3 tools/validate/anthropiccheck.py http://127.0.0.1:8888
python3 tools/validate/toolcheck.py http://127.0.0.1:8888
```

For boot persistence, copy the [example systemd unit](systemd/ds41f-1214.service) to `~/.config/systemd/user/`, set `WorkingDirectory`, and enable it with `systemctl --user enable --now ds41f-1214.service`.

## Configuration

Start with [the local example](scripts/local.sh.example). Exported variables override `scripts/local.sh`, which overrides [launcher defaults](scripts/config.sh). The [operating profile](ds41f-4xgx10-switchless/docs/agent-serving.md#operating-profile) explains the numerical settings and tradeoffs.

<details>
<summary><strong>Fleet, model and endpoint settings</strong></summary>

| Variable | Default | Purpose |
|---|---|---|
| `WORKER`, `WORKER2`, `WORKER3` | `spark2`, `spark3`, `spark4` | SSH targets for ranks 1–3. |
| `FLEET_FILE` | `~/fleet.conf` | Required topology and per-rank paths. |
| `FABRIC_MODE` | `switch` | `switch` or `ring`; choose the matching launcher. |
| `PORT` | `8888` | HTTP listen port. |
| `API_KEY_FILE` | `none` | Keyless by default. Set a private mode-600 file for authentication. |
| `LISTEN_ADDRS` | `auto` | Loopback plus detected private IPv4 interfaces. |
| `DERISKED` | `0` | Official checkpoint. Set `1` before preparation for the [Blackfrost variant](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8). |
| `MODEL_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model ID; changes with `DERISKED`. |
| `CHECKPOINT_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214` | Checkpoint root; use its matching vision manifest. |
| `AUTO_DOWNLOAD` | `1` | Download, convert and distribute missing weights. |
| `DRY_RUN` | `0` | Preview resolved settings instead of starting. |

</details>

<details>
<summary><strong>Context, prefill and decode settings</strong></summary>

| Variable | Default | Purpose |
|---|---|---|
| `MAX_CTX`, `SLOTS`, `BIG_SLOTS` | `1048576`, `12`, `SLOTS` | Context and live slot counts. |
| `PREFILL_ROWS`, `RING_CAP_BYTES` | `12288`, `16777216` | Idle prefill window and collective capacity. |
| `WEAVE_ROWS`, `WEAVE_MS` | `2048`, `76` | Base active window and soft decode-turn budget. |
| `DSGB10_PF_LONG_ROWS`, `DSGB10_PF_LONG_STEPS`, `DSGB10_PF_LONG_TARGET_US` | `8192`, `3`, `260000` | Adaptive window, step cap and soft gap target. Set long rows to 0 to disable widening. |
| `DSGB10_COPY_RESUME` | `1` | Resume a validated solo copy matcher after a planned pause. |
| `SESSION_MARGIN_GIB` | `3.25` | Headroom when sizing the session pool, not a runtime guarantee. |
| `DSGB10_SSE_PACE_MS` | `0` | Immediate delivery; set 1–35 to opt in to pacing. |
| `ENCODING` | `1214` | Template-aware control-token boundaries; `1017` and `v4.1` are legacy. |
| `OEA` | `off` | No expert pruning. `4,12,9` opts into lossy multi-user routing. |
| `THINKING` | `0` | Off unless requested. Set `1` to default to thinking. |

</details>

<details>
<summary><strong>Still images, video and storage</strong></summary>

| Variable | Default | Purpose |
|---|---|---|
| `DSGB10_VISION_WEIGHTS` | unset | Absolute path to the native vision manifest on rank 0, or on all four ranks for SP4. |
| `DSGB10_VISION_SP4` | `0` | `1`: shard an eligible single-image miss across the idle fleet. `2`: also compare the result against rank 0's local encoder. |
| `DSGB10_VISION_PAGED` | `1` with native weights | Set `0` in the rank-0 environment for legacy leases. |
| `DSGB10_VISION_RING`, `DSGB10_VISION_QUEUE_LAYERS` | `1`, `4` | Mapped BF16 transport and bounded ViT enqueue depth. |
| `DSGB10_VISION_ROW_BUDGET` | `110000` | Engine budget for unique resident rows, not total history length. |
| `DSGB10_VISION_CACHE_DIR` | unset | Opt-in, private absolute directory outside Git. Stores sensitive derived features. [Privacy and expiry](ds41f-4xgx10-switchless/docs/native-vision.md#nvme-and-privacy) |
| `--max-inline-mb` (frontend) | `0` | Optional inline-image request ceiling up to 512 MiB. Ordinary bodies default to 64 MiB. |
| `VISION`, `VISION_PORT` | `1`, `18950` | Legacy video sidecar. Not required for still images. |
| `VISION_MAX_IMAGES`, `VISION_MAX_ROWS` | `100`, `55000` | Legacy video and non-paged limits. |
| `VISION_PYTHON` | `auto` | Python environment for the legacy sidecar, including PyAV. |

</details>

## Credits

**dsgb10** is a fork of the [four-Spark v1.2 release by Mia's AI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), with [selected v1.5 changes](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/2e1ff66c5d92eb34c5d37463d8ae83af40535ae2). Mia's team provided the deployment recipe, benchmarks and upstream optimizations. [Support Mia's AI Lab](https://github.com/sponsors/MiaAI-Lab) · [Follow on X](https://x.com/MiaAI_lab)

The original GB10 inference engine and Rust frontend are by [Andy Shu](https://github.com/blaesus/dsgx10). The multi-user engine, 1M context support and copy drafts come from [Pico / Patrick Moorhead](https://github.com/Picom-code/pico-dgx-ds4). [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) provides the model, encoding and reference implementation. [Full credits and contributions](CREDITS.md) · [Third-party notices](NOTICE)

## Licence

[MIT](LICENSE) for the project. See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for third-party terms. Model weights are not included.
