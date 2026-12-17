# Agent serving: integration notes and test receipt (2026-12-17)

Base: dsgb10 `2a4ff29`. Selective port of Mia's AI Lab [through `2e1ff66`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/2e1ff66c5d92eb34c5d37463d8ae83af40535ae2), not a replacement of the native-vision fork. See [credits](../../CREDITS.md). The older upstream benchmark tables are not numbers for this build.

## Operating profile

Use the same rank binary, calibration file and execution settings everywhere. The new command frame is **not compatible with old peers**. Stop all four ranks, install the frontend and engine together and use the same fleet and model as before. Back up the old executables and launcher first. Build and run from this directory:

```sh
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build --target dsgb10_rank -j 6
(cd frontend && cargo build --locked --release)
```

Example overrides for the top-level launcher (explicitly check `scripts/local.sh` for older site overrides):

```sh
SLOTS=12 BIG_SLOTS=12 MAX_CTX=1048576 VISION=0 \
DSGB10_VISION_WEIGHTS=/absolute/path/vision_weights.manifest \
PREFILL_ROWS=12288 RING_CAP_BYTES=16777216 SESSION_MARGIN_GIB=3.25 \
WEAVE_ROWS=2048 WEAVE_MS=76 DSGB10_SSE_PACE_MS=0 \
DRY_RUN=1 ../start.sh
```

Check the dry run, fabric and private model configuration before launching. `VISION=0` disables the **legacy video** service; native images require the manifest, not Python. For opt-in NVMe or larger inline images see [native vision](native-vision.md). The measured profile had a private 32 GiB image cache, a 512 MiB special inline-body ceiling and the ordinary 64 MiB limit. Keep these opt-in. Do not expose an unauthenticated service to the Internet.

- The launcher keeps `DRAFT1=4`, `DRAFT_MAXB=5`, `DRAFT_MAX=7`, `COPY_SHARED=0`, OEA off. No spark-attic. The rank executable's standalone fallback options are not the launcher's settings.
- Active decoders use a smaller prefill window and may run between layer slices. A single future services vision pulls for all reads. Bounds are rechecked on shape changes. Model-global image rows belong to one piece and its pending replay only. A queued submit cannot perpetually postpone an owned replay. The final 128 CED positions and the image-prefix cap are preserved. Scheduling is not a latency guarantee under saturated slots, slow media or connection failure.
- Direct-MR W2 gates reads/writes and publication separately: a producer for band `g` waits for local consumption through `g-2` and for arrival of `g-1` before publication. See [the ordering model](../engine/comm/tests/dmr_model.py). The local-pair compressor also gathers each shard's last 16 raw projections so an odd warm restart sees the correct carry even for a ragged final partition.
- Token ownership, packed QKV, DMR/TMA and overlap remain available. **`DSGB10_PF_ATTN64` and `DSGB10_PF_WOA_FP8` default off.** With WO-A requantization already disabled, enabling P64 changed 4/5 longer greedy code probes; max absolute first-token logprob difference 0.0871925. The P64 path has different softmax blocking. Turning it off restored all five code and three image output hashes and first-token scores. Treat both flags as experiments and invalidate old KV between profiles. Matching these probes is not a proof of equivalence on all prompts.
- The supervisor checks available memory on all four hosts and gives delayed driver reclamation up to a minute before counting a failed start. It does not lower the threshold. A binary change invalidates saved engine KV. `previous_response_id` remains a frontend process-local capability. Image row reuse is separate from both. Roll back as a paired deployment with original flags, expect a cold start and do not mix new rank commands with old workers.

## Same-machine comparison (historical, before long-read tuning)

The long-history changes after `345cad2` are measured [separately](long-weave.md). The 20K insertion below does not exercise that path.

One four-GB10 fleet, same 1214 deployment, direct opposite-rank transport, no public traffic. Sequential runs on a loopback-only instance with a separate disk tag and empty engine KV per build. Stock Mia used the pinned source, 12 slots, 12,288-row idle window, 512-row active window and its 5/4 draft combination with display lending disabled; only the common Chat workloads were compared. Our prior and final builds used 4/5. This compares **profiles**, not a single isolated code change. Two repetitions per case; arithmetic means except for maximum gaps. Small differences can be noise.

| Synthetic workload | Prior fork | Mia reference | New fork |
|---|---:|---:|---:|
| C1 code decode, tok/s | 147.27 | 148.55 | 150.71 |
| C2 aggregate including initial wait, tok/s | 188.64 | 170.48 | 185.27 |
| 32K cold prompt tokens / client TTFT | 11,223 | 14,449 | 13,132 |
| 128K cold prompt tokens / client TTFT | 11,404 | 15,107 | 13,605 |
| 128K time to first content, s | 11.23 | 8.47 | 9.41 |
| Worst content-event gap, four streams plus 20K insertion, ms | 1,883 | 83 | 133 |
| Inserted 20K request TTFT, s | 1.89 | 8.43 | 3.40 |
| Responses first argument delta, ms | 1,051 | — | 312 |
| Responses argument fragments per call | 1 | — | 248 |
| Responses arguments complete, ms | 1,051 | — | 1,132 |

The 22 old/new results and 20 common Mia results matched by content hash. The scripted tool returns 996 argument bytes. Early fragments do **not** imply earlier execution. The shorter active window reduces stalls at a cost to the inserted request. The chosen larger active window trades a somewhat larger gap than Mia for a much shorter inserted-request wait. The conservative math profile gives up peak prefill speed. Additional new-build probes: a 483,663-token cold text request returned `OK` after 36.811 s; twelve simultaneous code streams generated 3,072 tokens and rank 0 logged a batch of 12. This does not fill 12 million tokens at once.

## Correctness and operational checks

- 129 library + 2 binary Rust tests, 17 Python harness/diagnostic tests. Two 80-check mock smoke runs with pacing off and a 3 ms cap; separate exact metrics test. 8/8 concurrent vs solo and 8/8 vs old saved replies. Live Chat tool round trip, SSE logprobs, Messages, history reuse, 36 Responses probes including custom streaming, reasoning, cancellation and images. Video was skipped (no PyAV in this test interpreter).
- GPU fused suite: 1,359 comparisons, zero differences. ViT one-layer 5×7 synthetic self-test within tolerance. Speculative batch host test: 4,796,434 checks. Three vision host suites. Scheduler model: 841,788 states; peer model: 75,958 states; 22/22 mutants detected in each. DMR model: 1,196 ordering checks; deliberate weakened gates reproduced the missing-order witness. Models check stated assumptions, not arbitrary GPU execution.
- EXIF 1–8 unit tests, real JPEG 1/3/6/8 including warm resends. Aligned 512-token cold start reused 511 positions on repeat. Three overlapping 76-image histories returned the correct distinct colors; a short text request completed first. Cached-image and text continuation probes both admitted a short request before the longer suffix in all three runs each.
- **1,000 different synthetic 1280×720 screenshots**, 286,041,734 request bytes, 579,081 tokens. 48 windows, peak 12,267 rows, 1,000 actual ViT encodes. Cold first text 401.157 s; warm 0.967 s, 579,080 cached, zero image rows sent. Append via ID 0.249 s; changed last image 1.780 s; active cancellation and follow-up passed. This was on the final rank with the preceding frontend (before the last malformed-tool guard); the earlier 394.492 s cold run is not evidence of a speedup. Final pair on 1,000 distinct 96×96 images: 185,081 tokens, 1,000 disk hits, no ViT, 50.395 s cold KV, 0.054 s warm, add/swap/cancel passed. These are marked-target synthetic tests, not an OCR accuracy claim.
- Lab only: SIGTERM to the verified first follower while idle; rank 0 logged peer closure within 0.407 s including remote identity checks. This is **detection**, not time to restart. Three preflight deferrals on an earlier immediate restart were low available memory during reclamation, not rank crashes; the subsequent supervisor grace logic was tested separately. Live rank hashes, context, launch flags and LAN tool and image smoke were verified after installation.

```sh
# Use a fresh isolated instance, substituting the intended endpoint. The large tests consume substantial resources.
python3 tools/validate_agent.py --base http://127.0.0.1:19527/v1 --out trial.json --repeat 2
python3 tools/vision/paged_interleave_test.py --base http://127.0.0.1:19527/v1 --out visual.json
python3 tools/vision/bench_paged.py --base http://127.0.0.1:19527/v1 --images 1000 --unique 1000 --swap --cancel
# Optional heavy run: add --panels. On a separate fresh baseline use --baseline in the interleave
# test and pass its output with --compare on the new server. Do not restore old KV across tests.
```
