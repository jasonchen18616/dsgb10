# Credits

This repository builds on upstream open-source work and community pull requests. Every component's author and licence is listed below; see also [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

## Base release and this fork

- **Mia's AI Lab ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab)) — [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) v1.2 (MIT):** authored the v1.2 release on which this fork is based: the DeepSeek-V4.1-Flash-1214 recipe harness, 16-slot 1M-context serving recipe and benchmarks.
- **dsgb10 additions (MIT, same licence):** the in-engine CUDA vision tower and aligner, Rust image preprocessing, paged image history and legacy leases, image-feature caching on RAM/NVMe, and mapped BF16 page broadcast. The fork also adds the Responses API with shared history, tool-image handling, capped text/image session forks, long-read scheduling and solo copy-matcher resume. See the [vision design and tests](ds41f-4xgx10-switchless/docs/native-vision.md), [prefix reuse rules](ds41f-4xgx10-switchless/docs/protocol.md#sessions-and-exact-prefix-reuse) and [scheduler measurements](ds41f-4xgx10-switchless/docs/long-weave.md).

## Core engine and fork

- **Mia's AI Lab and contributors** — selected changes from [v1.3–v1.5 through 2e1ff66](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/2e1ff66c5d92eb34c5d37463d8ae83af40535ae2), including CUDA kernels, ring monitoring, DSML streaming, adaptive prefill and validation. See upstream PRs [#17](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/17), [#19](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/19), [#21](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/21) and [#27](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/27). Thanks to [@Muwahhidun](https://github.com/Muwahhidun) for the cached-image scheduling work and review of the native fork.
- **Zbigniew Majewski ([@knapcio](https://github.com/knapcio))** — [ds41-fast](https://github.com/knapcio/ds41-fast) prefill techniques, hardware measurements and methodology that informed Mia's reimplementation of Direct-MR W2, TMA and attention optimizations. This port uses the implementations from Mia's repository, not ds41-fast code.

- **Andy Shu ([`@blaesus`](https://github.com/blaesus)) — [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) (MIT):** authored the from-scratch C++/CUDA GB10 (`sm_121a`) inference engine, FP8/FP4 kernels, ConnectX-7 RoCE ring, Engram store, DSpark drafter integration, `service.sh` supervisor, and the `dsfront` Rust frontend.
- **Pico / Patrick Moorhead ([`@Picom-code`](https://github.com/Picom-code)) — [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT):** authored the multi-user fork, 1M context window, 16-slot scheduler, wide-step batching (`DSGB10_WIDE`), 1-pass drafter, vision side-encoder integration, stack4 (MXFP4 draft head, learned confidence gate, certified LM head), stack5 (`DSGB10_RING_DIRECT=2` one-hop switch collectives), Gumbel-max coupled drafting, and copy drafts (`DSGB10_COPY`).

## Model, hardware, and upstream methods

- **DeepSeek — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT):** authored the DeepSeek-V4.1-Flash-1214 model weights, architecture, DSpark drafter, reference inference code, and chat encoding (`encoding.py`).
- **Blackfrost Research — [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8):** authored the optional `DERISKED=1` FP8 weights (`DeepSeek-V4.1-Flash-1214-DERISKED-FP8`).
- **NVIDIA:** DGX Spark / GB10 hardware platform, CUDA 13.0 toolchain, and SPEED-Bench / AIPerf benchmarking tools.
- **Stack4 algorithms referenced in `pico-dgx-ds4`:** DeepSeek's DSpark (arXiv 2607.05147), Carryover Drafting (arXiv 2609.14717), certhead by Nick Harris ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)), CSV-Decode (arXiv 2511.21702), FR-Spec (arXiv 2502.14856), and TVP (arXiv 2611.00588).
- **Christopher Owen ([`@christopherowen`](https://github.com/christopherowen)) — [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f):** authored the `spark-ds41f` vLLM/TileLang stack whose audit surfaced several (not all) of the `v1.2` reliability, validation, and operational concepts (per-request numerical corruption quarantine, SHA-256 artifact manifests, output token-ID provenance, unified-memory pressure guard, fleet doctor, and 2-bit CLOCK Engram caching). Zero code was copied from `spark-ds41f`; all `v1.2` implementations were written clean-room from scratch in C++/CUDA, Rust, and Python for this engine, and all `v1.2` decode/prefill kernel optimizations were developed independently.

## Integrated pull requests and Mia's AI Lab additions

- **[`@ajclark`](https://github.com/ajclark) — [`Picom-code/pico-dgx-ds4#40`](https://github.com/Picom-code/pico-dgx-ds4/pull/40):** authored the fix for `+inf` Gumbel noise in `engine/model/sample.cu` and `engine/dspark/dspark.cu`.
- **[`@grisetio`](https://github.com/grisetio) — [`Picom-code/pico-dgx-ds4#19`](https://github.com/Picom-code/pico-dgx-ds4/pull/19):** authored the fix applying `DSGB10_NORM_EXACT` to 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set, plus kernel and batch regression tests.
- **[`@SvangenStudios`](https://github.com/SvangenStudios) — [`Picom-code/pico-dgx-ds4#10`](https://github.com/Picom-code/pico-dgx-ds4/pull/10):** authored IPv4-address-based RoCE v2 GID fallback discovery in `engine/comm/ring.cpp`.
- **[`@meanaverage`](https://github.com/meanaverage) — [`Picom-code/pico-dgx-ds4#39`](https://github.com/Picom-code/pico-dgx-ds4/pull/39) and [`@piresbruno`](https://github.com/piresbruno) — [`Picom-code/pico-dgx-ds4#49`](https://github.com/Picom-code/pico-dgx-ds4/pull/49):** authored Prometheus / sparkDash `/metrics` counters, TTFT/prefill/queue/decode timings, and in-flight context gauges in `dsfront`.
- **[`@mfellner`](https://github.com/mfellner) — [`Picom-code/pico-dgx-ds4#47`](https://github.com/Picom-code/pico-dgx-ds4/pull/47):** authored the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) in `dsfront`.
- **[`@cawilliamson`](https://github.com/cawilliamson) — [`Picom-code/pico-dgx-ds4#37`](https://github.com/Picom-code/pico-dgx-ds4/pull/37):** authored Engram `io-wq` worker CPU affinity off the reader's core (`engine/engram/`).
- **[`@cryptobandit-builds`](https://github.com/cryptobandit-builds) — [`Picom-code/pico-dgx-ds4#55`](https://github.com/Picom-code/pico-dgx-ds4/pull/55):** authored opt-in `--engram-prefault` startup row-cache commitment (`engine/engram/cache.h`, `store.cpp`, `server/main.cpp`).
- **Mia's AI Lab ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab)):** authored PRs [`#4`](https://github.com/Picom-code/pico-dgx-ds4/pull/4), [`#5`](https://github.com/Picom-code/pico-dgx-ds4/pull/5), and [`#6`](https://github.com/Picom-code/pico-dgx-ds4/pull/6) (thinking options, 100-image requests, video input); reconciled `#49` + `#47` so both OpenAI and Anthropic routes report `/metrics`; added `DSGB10_KEY_FILE=none` keyless LAN support to `service.sh`; and authored the `DeepSeek-V4.1-Flash-1214` recipe harness (`start.sh`, `start-switchless.sh`, `stop.sh`, `status.sh`, `scripts/`).

## Validation suite (`tools/validate/`)

Imported from Mia's AI Lab's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) and GLM-5.3-Flash recipes (Apache-2.0):

- **Eduardo Florencio:** authored `tools/validate/anthropiccheck.py` (Anthropic Messages API live validation).
- **Alexbob0:** authored `tools/validate/end_of_turn.py` (end-of-turn / EOS termination check).
- **Mia's AI Lab:** authored `tools/validate/prompt_reuse.py`, `validate.py`, `toolcheck.py`, `prefix_fanout.py`, `needle.py`, `client.py`, and `checklib.py`.
