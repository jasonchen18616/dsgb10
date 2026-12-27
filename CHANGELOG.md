# Changelog

Detailed upstream engine history is preserved in [`CHANGES.md`](CHANGES.md).

## v1.6.0-rc.4 — 2026-12-27 — recommended release candidate

**We strongly recommend [cloning the RC4 tag](README.md#quick-start) or [upgrading to RC4](README.md#upgrade-to-rc4).**

- **OpenAI Responses only.** `POST /v1/responses` accepts [namespace tools](ds41f-4xgx10-switchless/docs/responses.md#namespace-tools) natively. Group `function` and `custom` tools without a proxy. Calls with the same name in different groups retain their namespace in JSON, SSE output items and conversation history.
- Namespace-qualified `tool_choice` guides the model through the prompt; it does not enforce a call during decoding. Tools still run on the client. No hosted `tool_search` was added.
- **From RC3:** rebuild `dsfront` on rank 0 and restart with the same settings. No CUDA, worker or weight changes are needed. Restarting the frontend invalidates `previous_response_id` handles. From RC2 or earlier, rebuild the engine and frontend together.

## v1.6.0-rc.3 — 2026-12-20 — single-image SP4, interrupted turns and dynamic tools

[Tested engine: 953b558](https://github.com/jasonchen18616/dsgb10/commit/953b558c650a2a7a783cfd5c54cc8a34cb63d6a5) · [Upgrade to RC4](README.md#upgrade-to-rc4)

### Native single-image SP4

- Four GB10s can encode **one** image together using native CUDA and the existing GPU ring. Full-image attention is preserved. In an idle four-Spark test, median time to first text for a fresh 1568×980 PNG fell from 652 to 447 ms.
- SP4 is opt-in. Deploy matching rank binaries and packed vision weights on **all four nodes** before setting `DSGB10_VISION_SP4=1`. A frontend-only rebuild is not enough. [Eligibility, memory and verification](ds41f-4xgx10-switchless/docs/native-vision.md#single-image-sequence-parallelism)

### Stop and continue

- **Rank-0 frontend fix.** A disconnect during image-history generation or an unfinished tool call no longer unconditionally releases the entire KV session. Keep only the confirmed input, with image fingerprints and a hard prefix limit. No worker, weight or wire-format changes.
- Added [cancellation checks](ds41f-4xgx10-switchless/docs/protocol.md#interrupted-turns) and [four-Spark results](README.md#stop-and-continue) for immediate retries with and without partial assistant text. This does not recover previously released state.

### DeepSeek Messages dynamic tools

- **Frontend fix.** RC3 resolves HTTP 400 `unsupported block type tool_addition` when a client changes tools mid-conversation. This feature is independent of SP4.
- Replay `defer_loading`, `tool_addition`, `tool_removal` and named `tool_reference` blocks per request for generation and token counting. Retain old calls and schemas in their historical positions; prevent inactive names from becoming new executable tool calls, including over SSE.
- Advertise `api_capabilities.anthropic_messages.tool_update: in-history` through `/v1/models`. See [protocol and upgrade notes](README.md#deepseek-messages-dynamic-tools) and [regression tests](ds41f-4xgx10-switchless/docs/anthropic.md#dynamic-tools-in-deepseek-messages).

## v1.6.0-rc.2 — 2026-12-18 — first-image prefix reuse

[Upgrade to RC4](README.md#upgrade-to-rc4) · [First-image test](ds41f-4xgx10-switchless/docs/native-vision.md#first-image-prefix-regression-2026-12-18)

- **Rebuild and deploy `dsfront` on rank 0.** The rank source and model weights are unchanged
  from RC1. `733c069` lets a warm text conversation fork into an image request and back using
  only the verified text prefix. Near-tied restored histories no longer automatically outrank a
  hot branch just because they match a few more tokens.
- On one four-GB10 replay with two new images, the frontend reused 180,012 of 181,042 input
  tokens. First text took 0.487 s versus 13.116 s on `8c7361f`. All nine output hashes matched.
- `8c7361f` changed the default memory guard: Warn, Protect and Drain share 1,536 MiB, Critical
  is 1,024 MiB. This removes the earlier media-only refusal band; the separate large-upload
  check and recovery hysteresis remain in effect.
- The example configuration now matches the tested 12 × 1M profile. Existing local overrides
  are not replaced. Check for `SLOTS=16` and `BIG_SLOTS=16` if upgrading an older example.

## v1.6.0-rc.1 — 2026-12-17 — release candidate

First tagged RC of this fork, combining native vision, selected upstream v1.5 integration and
the long mixed-read serving profile. Tested on one four-GB10 fleet; see [the RC notes and
limits](README.md#rc-validation-and-known-limits). Upgrade engine, frontend and all ranks together.

- [Long mixed-read profile](ds41f-4xgx10-switchless/docs/long-weave.md): adaptive prefill based on actual suffix length, decode intervals and active streams; bounded multi-step turns, verified solo matcher continuation, mapped page broadcast and bounded ViT enqueue depth. Includes separate cold-reader and concurrent-decoder measurements, CPU model checks and live regression drivers.
- [Selected v1.5 integration](ds41f-4xgx10-switchless/docs/agent-serving.md). Preserve the fork's Responses API, SHA-256 reuse caps, native CUDA ViT, bounded paged image history and optional NVMe row cache. No display-memory lender or expert pruning required.
- Incremental authenticated tool calls on Chat, Responses (including custom input) and Messages, cancellation rollback, EXIF-aware geometry and decoding. **Upgrade rank and frontend together.** The derived-image cache epoch and engine KV identity change.
- Token-owner prefill with reference attention, guarded direct-MR ring reuse, correct raw compressor tails on odd restarts, adaptive layer scheduling through image pages and replay, draft, peer and numerical safety fixes. Optional faster attention order and extra output requantization are **off** by default.

## v1.2 (2026-12-15)

*Note: All `v1.2` code was written clean-room from scratch for this C++/CUDA and Rust engine — zero code was copied from external repositories. All decode/prefill kernel optimizations were developed independently; several (not all) of the reliability, validation, and operational feature ideas below were surfaced by auditing Christopher Owen's [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (see [`CREDITS.md`](CREDITS.md)).*

### Correctness, Reliability & Production Hardening

- **Strict batch invariance (`8/8` `C=8 == solo`):**
  - Decoupled `DSGB10_BATCH_EXACT=1` from copy-graph layout (`DSGB10_EXACT_SOLO=136`) in `engine/model/model.cu` and `scripts/common.sh` so shared wide batches (`R > 16`) use the exact wide row-group kernels and fused RMSNorm order. `tools/validate/validate.py` `concurrent == solo` improved from `4/8` to **`8/8` equal**.
- **Exact sampling coverage & 192-bit radix primitives (`engine/model/{sample.cu,sample_exact.cuh}`):**
  - Tightened `k_sample` coverage certification to catch candidate exhaustion without crossing `top_p`, `top_k > exact`, and `n_top > exact`, and normalized `top_k >= kVocab` to unrestricted vocabulary.
  - Added clean-room `ExactSum192` + 8-bit distributed radix key primitives (`sample_exact.cuh`) and adversarial unit test `engine/model/tests/sample_exact_test.cu` (`5/5` PASS, including flat 122,816-token nuclei and `K > 256`).
- **Per-request numerical corruption quarantine (`engine/model/{ops.h,sample.cu}`, `engine/server/{cmd.h,cmd.cpp,serve.cpp}`, `frontend/src/server.rs`):**
  - Added inline register `!isfinite` detection (`__syncthreads_or`) and rank-consistent `kSampNumerical` propagation with zero extra DRAM traffic or collectives.
  - Quarantines only the affected request with typed HTTP `503` `numerical_error` (`numerical_corruption`), excludes poisoned sessions from KV/prefix reuse, and leaves healthy concurrent requests bit-identical.
- **1214 tool namespace parity & output token-ID provenance (`frontend/src/{encoding.rs,server.rs}`):**
  - Fixed `tool_payload()` in `server.rs` to preserve nested `function.namespace`.
  - Added authenticated special-token provenance (`ControlMarker::{ThinkEnd, Eos, Dsml}`) through `StopMatcher` and `StreamParser::with_tools_provenance` so ordinary BPE text quoting `</think>` or `｜DSML｜` delimiters cannot terminate reasoning or trigger forged tool calls.
  - Moved `LoopGuard::check` inside the per-token loop in `Gen::next` so repetition detection is invariant to speculative token frame boundaries.
- **Unified-memory pressure guard & capacity ledger (`frontend/src/pressure.rs`, `scripts/capacity.py`):**
  - Added zero-fork `/proc/meminfo` 5-state hysteresis monitor (`Normal → Warn → Protect → Drain → Critical`) integrated into `server.rs::admit()` *before* `video::expand` (`DSGB10_MEMORY_GUARD=1` default).
  - Added `scripts/capacity.py` grounded in exact per-rank unified-memory allocation formulas (`13.992 GiB` for 16×1M main KV + Engram + vision) without double-counting host and CUDA memory.
- **Cryptographic integrity, fleet doctor & release qualification (`scripts/{weights-integrity.py,fleet-doctor.py,qualify.sh}`, `tools/validate/qualify.py`):**
  - Added `scripts/weights-integrity.py` (`--generate` / `--verify --mode fast|full`) generating canonical JSON SHA-256 manifests and a cluster-wide `generation_id` across all 4 Sparks (`0.4s` fast check).
  - Added read-only `scripts/fleet-doctor.py` checking 4-rank binary/env hashes, kernel/page size, GPU thermals/clocks, RoCE link/error counters, clock skew, and ext4 extents (`0.5s`).
  - Added single-command `./scripts/qualify.sh --profile smoke|numerical|release` with frozen baseline hashes (`tools/validate/fixtures/v4_baseline.json`) and JSON receipts (`9/9` PASS).

### API, Cache & Operational Upgrades

- **OpenAI HTTP & SSE `logprobs` + `log1p` numerical stability (`frontend/src/server.rs`, `engine/model/sample.cu`, `tools/validate/logprobs.py`):**
  - Exposed `logprobs: true` and `top_logprobs: 0..=20` over both non-streaming and SSE streaming responses using original token bytes (zero retokenization, zero generated-token drift, HTTP `400` validation on out-of-range values).
  - Upgraded `sample.cu` log-probability computation to `(x - M) * invT - log1pf(Z - 1)` to eliminate catastrophic cancellation near `p ≈ 1.0`.
- **Engram 2-bit CLOCK prefill pollution shield (`engine/engram/{cache.h,store.cpp}`):**
  - Reused the existing 1-byte reference array (zero extra memory) for a phase-aware 2-bit CLOCK (`DSGB10_CLOCK_BITS=2` default: decode hits saturate at `3`, prefill hits at `2`, newly admitted prefill rows start at `0`) so burst prefills do not evict decode-hot Engram rows.
- **3-tier adaptive deep-idle RoCE proxy (`engine/comm/ring.cpp`):**
  - Added a deep-idle sleep tier (`DSGB10_PROXY_DEEP_IDLE=1` default, up to `5 ms` poll after extended inactivity) while preserving dedicated busy-polling on all active traffic.
- **Repeated-image vision LRU cache (`tools/vision/vision_encoder.py`):**
  - Added a byte-bounded (`VISION_CACHE_MIB=128`), memory-pressure-evicted CPU LRU cache keyed by full 32-byte `SHA-256(raw)` before `measure()`/`encode()`, reducing repeated-image encode latency from `62 ms` to **`0.0 ms` (`CACHED`)** with byte-identical embeddings.

### Lossless Decode & Prefill Performance Improvements (4× DGX Spark GB10)

- **Throughput gains (strictly lossless, `OEA=off`, exact `T=0.7` / `T=0.0` parity):**
  - **Prose C=1 (`T=0.7`):** `80.32 → 83.67 tok/s` (`top_p=0.95`, `+4.2%`), `80.18 → 84.97 tok/s` (`top_p=1.0`, `+6.0%`).
  - **Prose C=2 / C=4 (`T=0.7, top_p=0.95`):** `101.18 → 114.11 agg` (`+12.8%`), `131.96 → 148.75 agg` (`+12.7%`, `R=16` step latency `66.8 → 56.0 ms`).
  - **Long-Context Prose 16K / 64K (`T=0.7`):** `80.72 → 84.88 tok/s` at 16K (`+5.2%`), up to **`83.80 tok/s`** at 64K (`+14.5%` vs 3-seed baseline).
  - **Code C=1 / C=4 (`T=0.7`):** up to **`128.45 tok/s`** (C=1) and **`196.74 agg`** (C=4, peak `198.4`).
  - **Cold Prefill (`reused=0`):** 4K `6,403 → 7,133–7,310 tok/s`, 16K `6,363 → 9,423 tok/s`, 32K `6,712 → 9,986 tok/s`, 64K `7,958 → 10,308–10,527 tok/s` (`5.61 s` TTFT).
- **Key engine optimizations:**
  - Extended certified LM head (`DSGB10_CERT=1`, `99.7%` 1st-pass certified) to non-greedy `T > 0` (`top_p=1.0` and `<1.0`) up to `R <= 16` with shared graph bodies (`-220–320 MiB/rank` VRAM).
  - Greedy drafts under lossless shared-Gumbel target sampling (`GCOUPLE=0`, `GSAMPLE=2`) + conditional exact-Gumbel Top-2 draft switcher (`DSGB10_TOP2`).
  - Standalone non-PDL routing + `FusedRouter=false` MoE specialization (`0 B` stack) + compact 7-slot `k_moe_down` (`4 CTAs/SM` at `R=1`, single barrier at `R <= 16`) + native 4-slot compact DSpark top-3 MoE.
  - Batched `HEAD4` (`R16`/`R32`), `DSGB10_DRAFT_MAXB=4`, batched `Draft::accept_batch()`, fused DSpark `all_reduce_hc`, nonlinear Dinkelbach `R <= 16` batch row allocator, and `k_gemv_fp8<MT=2>` stack-spill elimination.
  - Packed BF16×2 decode `indexer.cu`, tensor-core prefill compressor (`compressor_emit_p`), strided prefill `index_p` (`DSGB10_PF_IDX_STRIDE=1`), small-chunk `ffn_p` fusion (`ced_replay -4 ms`), and compressed `w2` scales in `k_moe_down_g`.

## v1.1 (2026-12-14)

- **`ENCODING=1214` default (`tokenize_prompt` control-token boundaries):**
  - Added `Encoding::V41_1214` (`ENCODING=1214`, default) in `dsfront`, porting DeepSeek-V4.1-Flash-1214's `tokenize_prompt()` semantics: template-emitted control tokens and genuine `<｜deepseek_image｜>` placeholders retain their special token IDs, while special-token spellings inside user text or tool results tokenize as ordinary BPE text (preventing control-token prompt injection). The 8 grounding markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>`, and their closing tags) remain special only in assistant content, reasoning, and tool arguments.
  - Added `Tokenizer::encode_plain*` and `Tokenizer::encode_prompt` (parallel BPE without added-token splitting on non-control slices) and `SessionTable::plan_ids` (token-ID prefix matching for `1214`, preventing control-vs-literal collisions in the session cache).
- **`DERISKED=0|1` weight selection flag:**
  - Added `DERISKED=0|1` (default `0`): `0` auto-downloads and serves [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 48 shards); `1` auto-downloads and serves [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`aa419736`, 48 shards) under `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` and `~/dsgb10/{weights,engram}/ds41f-1214-derisked/`, auto-deriving a matching runtime fleet file from `FLEET_FILE`.
  - Forwarded resolved `DERISKED`, `HF_REPO`, `HF_REVISION`, `CHECKPOINT_DIR`, and `WEIGHTS_SUBDIR` explicitly into `scripts/prepare-weights.sh` during auto-download, and added Blackfrost Research to [`CREDITS.md`](CREDITS.md) and [`README.md`](README.md).
- **Images & video enabled by default (up to 50 images/frames per request):**
  - Enabled the checkpoint's native ViT + aligner side-encoder (`vision_encoder.py` + `video_frames.py`) by default (`VISION=1`, `VISION_PORT=18950`, `VISION_MAX_IMAGES=50`, `VISION_MAX_ROWS=55000`, `VISION_MAX_ROWS_IN_FLIGHT=55000`), preferring a CUDA Python environment with PyAV (`av`) for video frame extraction.
  - Clamped `frame_budget` in `vision_encoder.py` to `min(budget, a.max_images)` so `dsfront`'s 100-frame budget works cleanly with `--max-images 50`.
- **16M total live KV & docs:**
  - Defaulted `BIG_SLOTS=16` (16 × 1M = **16M total live KV**), highlighted 16M KV and `v1.1` in [`README.md`](README.md), and merged PR `#2` (`FoundTheWei`, fixing the `OEA=4,12,9` heading).

## v1.0 (2026-12-14) — Initial Mia's AI Lab 4x DGX Spark Release

### Full Adversarial Review Remediation (Codex `gpt-6.3-astra`)

- **Deployment integrity (`scripts/`, `start.sh`, `stop.sh`):**
  - Atomic `.tmp` staging + revision-bound per-rank manifests (`rank<r>.manifest` with `REPO`, `REVISION`, and verified file byte sizes) so interrupted transfers or revision changes are never treated as ready.
  - Added fleet consistency validation (`check_fleet_consistency`), standalone locking in `prepare-weights.sh`, stale-binary auto-rebuild detection (`REBUILD=1` or newer sources), RFC1918+Tailscale private-IP filtering for `LISTEN_ADDRS=auto`, strict smoke-test timeouts/assertions, and clearing switch-only vars in `ring` mode.
- **Frontend & engine session safety (`frontend/src/`, `engine/server/main.cpp`):**
  - Added refcounted `fork_pins` in `SessionTable` so concurrent `plan()` calls cannot evict a fork parent before submission; added `PlanGuard` RAII cleanup to prevent leaked `busy` sessions on cancellation; enforced table limits after `finish()`.
  - Hashed computation-changing env flags (`DSGB10_OEA`, `DSGB10_WIDE_OEA`, `DSGB10_NORM_EXACT`, `DSGB10_EXACT_SOLO`, `DSGB10_WIDE_EXACT*`, `DSGB10_GSAMPLE`, `DSGB10_GCOUPLE`) into `run_id()` so kept KV state invalidates across semantic flag changes.
  - Prevented malformed Anthropic tool arguments from executing as `{}` (emitted as non-executable text without logging raw argument bytes).
- **Validation suite, systemd & credits (`tools/validate/`, `frontend/tools/smoke_test.py`, `systemd/`, `CREDITS.md`):**
  - Updated `smoke_test.py` for `session_table_sessions`/`session_table_tokens`; fixed `checklib.py` plain `"ok"` `/health` parsing, `anthropiccheck.py` warm-cache `count_tokens` comparison, `validate.py` optional vision skip, and `prompt_reuse.py` strict counter check.
  - Updated `systemd/ds41f-1214.service` timeouts and `ExecReload`, and added full validation-suite author credits (Eduardo Florencio, Alexbob0, Mia's AI Lab) to `CREDITS.md` and `README.md`.

### Engine Spill Hardening & Engram Polish (`#37`, `#55`)

- **Spill & restore safety (`engine/model/{spill.cpp,state.cu}`, `engine/server/serve.cpp`):**
  - Check `fdatasync()` return value in `spill.cpp` buffered fallback.
  - Fail closed on any spill checksum mismatch in `state.cu` (prevents silent cross-rank divergence on corrupted spills).
  - Skip impossible disk restores in `serve.cpp` using `choose()` before reading from disk, avoiding wasted I/O on cold forks and cold replacements.
- **Engram I/O & memory polish:**
  - `#37` (`cawilliamson`): keep `io-wq` workers off the Engram reader's CPU.
  - `#55` (`cryptobandit-builds`): opt-in `--engram-prefault` flag (off by default).

### Stability, Prompt Cache & Mixed-Load Hardening (Codex `gpt-6.3-astra` audit)

- **Deployment stability (`start.sh`, `stop.sh`, `scripts/`):**
  - Fixed `ssh -n` stdin-consumption bug in `run_on_rank` / `ensure_cfmlp` so rank loops always verify all 4 Sparks (`spark1`–`spark4`).
  - Hardened `stop.sh` to validate `FLEET_FILE`, reject unknown arguments, propagate `service.sh stop` failures, and fail if any worker is unreachable during verification.
  - Added lifecycle `flock` (`~/dsgb10/lifecycle.lock`), GPU-busy guard before weight conversion, `--revision` pinning on HF downloads, SHA-256 verification for `cfmlp_cml.bin` across all 4 ranks, and explicit `unset DSGB10_OEA` when `OEA=off`.
- **Prompt cache & prefix reuse (`frontend/src/{session.rs,server.rs,main.rs}`):**
  - Fixed 256-session fork-base eviction bug in `SessionTable::evict` so a fork parent is never evicted before its child submits, plus unit test `evict_protects_fork_base_at_capacity`.
  - Made equal-length prefix tie-breaking deterministic (`longest -> idle in-place -> most recent -> session ID`).
  - Added configurable `--table-sessions` (default `512`) and `--table-tokens` (default `16777216`), bound TCP listeners before loading the saved session table, and exported `tensorfold:session_table_sessions` / `tensorfold:session_table_tokens` in `/metrics`.
- **Mixed-workload throughput:** enabled `DSGB10_END_EARLY=1` (`END_EARLY=1` default) so finished streams close immediately without waiting for longer requests in the same batch.

### Core Recipe Harness & Upstream PR Integrations

- **Weights:** switched default checkpoint to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 510 GB, 96,085 tensors). Verified identical `config.json`, `tokenizer.json`, `engram_hashmap.bin` (`2405ae1d…`), and tensor inventory against 1017.
- **Engine fixes integrated:**
  - `#40` (`ajclark`): fix `+inf` Gumbel noise in `sample.cu` and `dspark.cu`.
  - `#19` (`grisetio`): apply `DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set.
  - `#10` (`SvangenStudios`): RoCE v2 GID lookup by IPv4 address fallback (including direct-mode opposite QPs).
- **Frontend features integrated:**
  - `#39` (`meanaverage`) + `#49` (`piresbruno`): `GET /metrics` (Prometheus / sparkDash counters, TTFT/prefill/queue/decode timings, in-flight context).
  - `#47` (`mfellner`): Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`), reconciled with `#49` so both OpenAI and Anthropic requests feed `/metrics`.
- **Operations & recipe harness:**
  - Added `DSGB10_KEY_FILE=none` support to `ds41f-4xgx10-switchless/engine/server/service.sh` for keyless LAN serving on port `8888`.
  - Added Mia's AI Lab top-level scripts: `start.sh` (200G RoCE switch), `start-switchless.sh` (direct ring), `stop.sh` (with open-request warning, log archiving, and process verification), `status.sh`, and `scripts/{config.sh,common.sh,local.sh.example,prepare-weights.sh}`.
