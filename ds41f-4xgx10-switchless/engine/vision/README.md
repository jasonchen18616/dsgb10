# Native vision encoder (`engine/vision`)

Native CUDA implementation of DeepSeek-V4.1-Flash's vision tower: a 32-layer ViT
(hidden 1024, 16 heads x 64, MLP intermediate 2816, 2D half-split RoPE, full
bidirectional SDPA with scale 0.125) -> final RMSNorm -> 3x3 aligner
(9216 -> 5120 exact GELU -> 5120) -> complete image span rows
`[image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]`.

Output rows are bf16 `[n_llm_h * (n_llm_w + 1) + 2][5120]`, with
`n_llm_h = ceil(n_vit_h / 3)`, `n_llm_w = ceil(n_vit_w / 3)`, exactly the layout of
`ref/inference/image_processor.py` / `tools/vision/vision_encoder.py`.

## Files

- `vision.h`: public API (`dsv::VisionEncoder`, `dsv::Config`, `dsv::EncoderLayout`,
  `dsv::TensorView` / `dsv::TensorLookup`).
- `vision.cu`: weight loading into owned device buffers, workspace management and
  the encode orchestration (calls `dsk::gemm_bf16_rows_p` for all Linear layers).
- `vision_kernels.cuh`: custom CUDA kernels (fp32-weight RMSNorm, 2D RoPE, fused
  flash attention, GEMM epilogues, patch padding, aligner gather, delimiter fill).
- `vision_weights.h/.cpp`: host mmap weight-container loader (written separately;
  linked into `dsv` and used by the test and the `VisionWeights` init overload).
- `test_vision.cu`: optional self-test / golden checker.
- `bench_sp4.cu`: four-rank bitwise comparison against the local native path and paired latency measurements.
- `CMakeLists.txt`: static library `dsv` (uses `dsgb10_comm`), `bench_sp4` and `test_vision`.

## API

```cpp
#include "vision/vision.h"
#include "vision/vision_weights.h"

dsw::VisionWeights weights = dsw::VisionWeights::load(manifest_path);  // host mmap
dsv::VisionEncoder enc;
dsv::Config cfg;                       // 32 layers; cfg.max_patches optional hint
std::string err;
if (!enc.init(cfg, weights, &err)) { /* err */ }

const dsv::EncoderLayout l = dsv::VisionEncoder::layout(n_vit_h, n_vit_w);
// patches: device bf16 [n_vit_h*n_vit_w][588] (row-major grid, h outer, w inner)
// rows:    device bf16 [l.rows][5120]
if (!enc.encode_patches(d_patches, n_vit_h, n_vit_w, d_rows, stream, &err)) { /* err */ }
cudaStreamSynchronize(stream);         // work is enqueued asynchronously on stream
```

Generic weight sources may instead use
`enc.init(cfg, lookup_fn, user, &err)` or
`enc.init(cfg, std::function<TensorView(const char*)>, &err)`.
Required names are the checkpoint's own: `vision.patch_embed.proj.{weight,bias}`,
`vision.blocks.{i}.{norm1,norm2}.weight`,
`vision.blocks.{i}.attn.{wqkv,wo}.{weight,bias}`,
`vision.blocks.{i}.mlp.{w1,w2}.weight`, `vision.norm.weight`,
`aligner.{w1,w2}.{weight,bias}`, `image_{start,newline,end}` (266 tensors).
Linear weights are bf16 `[out][in]` row-major; RMSNorm weights are f32 `[1024]`
in the native container (the generic loader also accepts bf16 and widens it
exactly to f32). Shapes are validated when `TensorView::ndim != 0`.

For [single-image sequence parallelism](../../docs/native-vision.md#single-image-sequence-parallelism),
call `enc.encode_sp4(d_patches, h, w, d_rows, ring.dev(), stream, &err)` on **all four ranks**
with the same grid, encoder and weights. Allocate the full patch buffer (round bytes up to 16)
and output on every rank. Only rank 0 supplies patches. The supported patch count is 16–16,384;
serving also checks the 1,100-row limit. Give the operation exclusive ring access through stream
completion. All ranks get the full output. A collective failure is fatal to the group, not a
rank-local fallback opportunity.

The encoder owns its GPU weights (~971 MB on the current CUDA device) and a
reusable workspace (~145 MB at 8100 patches, ~100 MB typical; grows on demand and
synchronises the device only when it has to grow). `release()` frees everything;
the destructor does the same.

## Implementation notes

- **Patch embedding K=588**: the patch weight is copied to `[1024][640]` with zero
  columns 588..639 and the input is padded `[N][588] -> [N][640]`, so the regular
  `dsk::gemm_bf16_rows_p` (K % 64 == 0, N % 64 == 0, fp32 out) can be used. All
  other Linear shapes already satisfy its constraints: qkv 1024->3072, wo
  1024->1024, MLP 1024->5632 & 2816->1024, aligner 9216->5120 & 5120->5120.
- **RMSNorm**: checkpoint weights are f32; custom `k_rmsnorm_f32w` computes
  `bf16(w * (x * rsqrt(mean(x^2) + 1e-6)))` in fp32 with `w` first (matching the
  reference's `(self.weight * x).to(dtype)`), one 256-thread CTA per row.
- **RoPE**: per head, pairs `(d, 32+d)` use cos/sin of
  `[hpos * inv_freq[0..15], wpos * inv_freq[0..15]]` with
  `inv_freq[k] = theta^(-2k/32)` (this is the reference's
  `stack([hpos,wpos]).flatten(1) * inv_freq` layout, i.e. half-split with h/w
  frequencies interleaved). Computed in fp32 with `sincosf`, rounded to bf16.
- **Attention**: one fused FlashAttention-style kernel (`k_flash_attn`), CTA per
  (64 query rows, head), 4 warps x 16 query rows, BM=BN=64, head_dim=64, bf16
  `mma.sync.m16n8k16` QK and PV, fp32 online softmax, scale=0.125, full
  bidirectional with keys >= N masked. It never materialises `[16,N,N]`; shared
  rows are padded to 72 bf16 (144 B) for conflict-free mma operand loads.
  No causal mask, no dropout.
- **GEMM chunking**: Linear layers run over at most `kRowChunk=2048` rows per
  `dsk::gemm_bf16_rows_p` call into a fp32 `[2048][5632]` scratch (`yf`, 44 MiB),
  with epilogue kernels applying bias/bf16 round + residual/SwiGLU/GELU as the
  reference does (bf16 rounding at each torch op boundary). Only images with
  more than 2048 patches re-read a layer's weights per chunk.
- **Aligner**: `k_aligner_gather` unfolds with zero padding to multiples of 3 in
  `F.unfold` order `[c][kh][kw]` (9216); `w1` + bias -> bf16 -> exact GELU
  (`0.5*x*(1+erf(x/sqrt2))`, fp32 math) -> bf16 -> `w2` + bias -> bf16, written
  straight into the mapped feature rows of the span; delimiter rows are copied
  from the learned `image_start`/`image_newline`/`image_end` vectors.

## Verification and performance (GB10 / .189, 1214 checkpoint)

Against PyTorch reference (`ref/inference/vision.py`, bf16 CUDA, same 1214
checkpoint), raw bf16 outputs compared at `atol=0.05, rtol=0.02`:

| grid (n_vit_h x n_vit_w) | patches | rows | max abs | mean abs | rel L2 | warm encode |
|---|---|---|---|---|---|---|
| 10 x 13 | 130 | 26 | 0.00732 | 0.00036 | 0.0151 | 7.3 ms |
| 27 x 27 | 729 | 92 | 0.00488 | 0.00039 | 0.0143 | 20.5 ms |
| 45 x 47 | 2115 | 257 | 0.0391 | 0.00050 | 0.0259 | 67.8 ms |
| 72 x 72 | 5184 | 602 | 0.00781 | 0.00044 | 0.0159 | 199.7 ms |
| 90 x 90 | 8100 | 932 | 0.0547 | 0.00042 | 0.0201 | 373.7 ms |

Typical 768x768 image (55x55 = 3025 patches, 382 rows) measures ~100.7 ms warm
(same ballpark as the previous torch encoder's 100-160 ms). No golden row
exceeded tolerance in any case; the small differences are bf16/softmax rounding
accumulated over 32 layers.

```bash
# optional checks (need a GPU and a native manifest from tools/vision/pack_native.py)
./test_vision selftest --layers 1 --grid 5 7
./test_vision golden /path/vision_weights.manifest patches.bin 10 13 golden_rows.bin 0.05 0.02
./test_vision encode /path/vision_weights.manifest patches.bin 55 55 out_rows.bin --iters 3
```
