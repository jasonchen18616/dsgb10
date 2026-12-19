// CUDA kernels for the native DeepSeek-V4.1 vision tower (ViT-32L + 3x3 aligner).
// Included only by vision.cu. All arithmetic follows the bf16 reference in
// ref/inference/vision.py: fp32 accumulation and softmax, bf16 rounding at the
// same boundaries as the corresponding torch ops.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/common.cuh"
#include "vision.h"

namespace dsv {
namespace detail {

using bf16 = __nv_bfloat16;

// ---------------------------------------------------------------------------------------------
// Data conversion / padding

__global__ void k_cvt_f32_to_bf16(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_cvt_bf16_to_f32(const bf16* __restrict__ src, float* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = __bfloat162float(src[i]);
}

// Row-major [1024][588] -> [1024][640] with zero columns 588..639 (for dsk's K % 64 GEMM).
__global__ void k_pad_patch_weight(const bf16* __restrict__ src, bf16* __restrict__ dst) {
  constexpr int rows = kDim, in = kPatchDim, out = kPatchPaddedDim;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)rows * out;
       i += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(i / out);
    const int c = (int)(i - (size_t)r * out);
    dst[i] = c < in ? src[(size_t)r * in + c] : __float2bfloat16_rn(0.f);
  }
}

// [N][588] -> [N][640], zero padded. 588 = 147 * 4 and 640 = 160 * 4, so 8-byte vector copies work.
__global__ void k_pad_patches(const bf16* __restrict__ src, bf16* __restrict__ dst, int n_patches) {
  constexpr int in4 = kPatchDim / 4;           // 147
  constexpr int out4 = kPatchPaddedDim / 4;    // 160
  const size_t total = (size_t)n_patches * out4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / out4;
    const int c = (int)(i - r * out4);
    uint2 v = make_uint2(0, 0);
    if (c < in4) v = *reinterpret_cast<const uint2*>(src + r * kPatchDim + (size_t)c * 4);
    *reinterpret_cast<uint2*>(dst + r * kPatchPaddedDim + (size_t)c * 4) = v;
  }
}

// ---------------------------------------------------------------------------------------------
// RMSNorm: y = bf16(w_f32 * (x * rsqrt(mean(x^2) + eps))), D = 1024, one CTA per row.
// The multiplication order w * (x * r) matches rmsnorm_rows in kernels/common.cuh.

__global__ void __launch_bounds__(256)
k_rmsnorm_f32w(const bf16* __restrict__ x, const float* __restrict__ w, int M, float eps,
               bf16* __restrict__ y) {
  __shared__ float red[8];
  __shared__ float sscale;
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint2 xv = *reinterpret_cast<const uint2*>(x + (size_t)row * kDim + tid * 4);
  const float4 wv = *reinterpret_cast<const float4*>(w + tid * 4);
  const float v0 = dsk::bf16_lo(xv.x);
  const float v1 = dsk::bf16_hi(xv.x);
  const float v2 = dsk::bf16_lo(xv.y);
  const float v3 = dsk::bf16_hi(xv.y);
  float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float t = lane < 8 ? red[lane] : 0.f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sscale = rsqrtf(t * (1.f / (float)kDim) + eps);
  }
  __syncthreads();
  const float r = sscale;
  uint2 out;
  out.x = dsk::pack_bf16x2(wv.x * (v0 * r), wv.y * (v1 * r));
  out.y = dsk::pack_bf16x2(wv.z * (v2 * r), wv.w * (v3 * r));
  *reinterpret_cast<uint2*>(y + (size_t)row * kDim + tid * 4) = out;
}

// ---------------------------------------------------------------------------------------------
// 2D RoPE on Q and K in-place inside qkv [N][3072]. Half-split: per head the pairs are
// (d, 32+d), with the 32 frequencies laid out as [h-freqs 0..15, w-freqs 0..15] (vision.py
// get_vision_cos_sin: freqs = stack([hpos, wpos]).flatten(1) * inv_freq).

__global__ void k_rope_qk(bf16* __restrict__ qkv, int n_patches, int n_vit_w,
                          const float* __restrict__ inv_freq, int first_patch) {
  const size_t total = (size_t)n_patches * kHeads * kRopeDim;
  constexpr int qkv_stride = 3 * kDim;  // 3072
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int d = (int)(i & 31);
    const size_t t1 = i >> 5;
    const int h = (int)(t1 & 15);
    const size_t row = t1 >> 4;
    const size_t global = row + first_patch;
    const int ph = (int)(global / (size_t)n_vit_w);
    const int pw = (int)(global - (size_t)ph * n_vit_w);
    const float coord = d < 16 ? (float)ph : (float)pw;
    const float angle = coord * __ldg(inv_freq + (d & 15));
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const size_t base = row * qkv_stride + (size_t)h * kHeadDim;
    {
      bf16* p = qkv + base + d;
      const float x1 = __bfloat162float(p[0]);
      const float x2 = __bfloat162float(p[kRopeDim]);
      p[0] = __float2bfloat16_rn(x1 * cs - x2 * sn);
      p[kRopeDim] = __float2bfloat16_rn(x2 * cs + x1 * sn);
    }
    {
      bf16* p = qkv + base + kDim + d;
      const float x1 = __bfloat162float(p[0]);
      const float x2 = __bfloat162float(p[kRopeDim]);
      p[0] = __float2bfloat16_rn(x1 * cs - x2 * sn);
      p[kRopeDim] = __float2bfloat16_rn(x2 * cs + x1 * sn);
    }
  }
}

// Pack this shard's rotated K and unmodified V, never Q. Only the last rank
// may need a few zero rows to make the collective's contributions equal.
__global__ void k_pack_kv(const bf16* __restrict__ qkv, bf16* __restrict__ packed, int valid) {
  static_assert(2 * kDim == 256 * 8);
  const int row = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)row * 3 * kDim + kDim);
  reinterpret_cast<uint4*>(packed)[row * 256 + threadIdx.x] =
      row < valid ? src[threadIdx.x] : make_uint4(0, 0, 0, 0);
}

// ---------------------------------------------------------------------------------------------
// Full bidirectional SDPA for 16 heads, head_dim 64, scale = 1/sqrt(64) = 0.125.
// FlashAttention-style online softmax, one CTA (4 warps, 128 threads) per (64 q rows, head).
// Warp w owns 16 q rows; each lane holds rows g and g+8 for the mma m16n8k16 fragments.
// K/V (64 x 64 bf16) are loaded once per key tile; no [N][N] score matrix is materialised.

constexpr int kAttnBM = 64;
constexpr int kAttnBN = 64;
constexpr int kAttnLD = kHeadDim + 8;  // 72 bf16 = 144 B: conflict-free mma operand loads
constexpr int kAttnThreads = 128;

template <bool Sharded>
__global__ void __launch_bounds__(kAttnThreads)
k_flash_attn(const bf16* __restrict__ qkv, int queries, bf16* __restrict__ out,
             const bf16* __restrict__ global_kv, int N) {
  constexpr int qkv_stride = 3 * kDim;
  constexpr int kv_stride = Sharded ? 2 * kDim : qkv_stride;
  const bf16* keys = Sharded ? global_kv : qkv + kDim;
  constexpr int vec_per_tile = kAttnBM * kHeadDim / 8;  // 512 uint4
  const int head = blockIdx.y;
  const int q0 = blockIdx.x * kAttnBM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ __align__(16) bf16 sQ[kAttnBM * kAttnLD];
  __shared__ __align__(16) bf16 sK[kAttnBN * kAttnLD];
  __shared__ __align__(16) bf16 sV[kAttnBN * kAttnLD];

  // Q tile is local; the K/V traversal and online softmax order are global.
  for (int i = tid; i < vec_per_tile; i += kAttnThreads) {
    const int r = i >> 3;
    const int c = (i & 7) * 8;
    const int row = q0 + r;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row < queries)
      v = *reinterpret_cast<const uint4*>(qkv + (size_t)row * qkv_stride + head * kHeadDim + c);
    *reinterpret_cast<uint4*>(&sQ[r * kAttnLD + c]) = v;
  }
  __syncthreads();

  float O[8][4];
#pragma unroll
  for (int nd = 0; nd < 8; ++nd)
#pragma unroll
    for (int j = 0; j < 4; ++j) O[nd][j] = 0.f;
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.f, 0.f};
  const int qrow0 = warp * 16 + g;  // row inside the BM tile for O[..][0..1]

  for (int k0 = 0; k0 < N; k0 += kAttnBN) {
    for (int i = tid; i < vec_per_tile; i += kAttnThreads) {
      const int r = i >> 3;
      const int c = (i & 7) * 8;
      const int row = k0 + r;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (row < N) {
        const bf16* key = keys + (size_t)row * kv_stride + head * kHeadDim + c;
        kv = *reinterpret_cast<const uint4*>(key);
        vv = *reinterpret_cast<const uint4*>(key + kDim);
      }
      *reinterpret_cast<uint4*>(&sK[r * kAttnLD + c]) = kv;
      *reinterpret_cast<uint4*>(&sV[r * kAttnLD + c]) = vv;
    }
    __syncthreads();

    float S[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int j = 0; j < 4; ++j) S[ni][j] = 0.f;

    // S = Q(16x64) * K^T(64x64): 4 k-steps of 16 x 8 n-tiles of 8.
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int kc = kk * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[qrow0 * kAttnLD + kc + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[(qrow0 + 8) * kAttnLD + kc + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[qrow0 * kAttnLD + kc + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[(qrow0 + 8) * kAttnLD + kc + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int key = ni * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[key * kAttnLD + kc + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[key * kAttnLD + kc + 2 * t + 8]);
        dsk::mma_bf16(S[ni], a0, a1, a2, a3, b0, b1);
      }
    }

    // Scale, then mask keys past N to -inf.
    constexpr float kScale = 0.125f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int col = k0 + ni * 8 + 2 * t;
      float s0 = S[ni][0] * kScale, s1 = S[ni][1] * kScale;
      float s2 = S[ni][2] * kScale, s3 = S[ni][3] * kScale;
      if (col >= N) s0 = s2 = -INFINITY;
      if (col + 1 >= N) s1 = s3 = -INFINITY;
      S[ni][0] = s0; S[ni][1] = s1; S[ni][2] = s2; S[ni][3] = s3;
    }

    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      mx0 = fmaxf(mx0, fmaxf(S[ni][0], S[ni][1]));
      mx1 = fmaxf(mx1, fmaxf(S[ni][2], S[ni][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float mnew0 = fmaxf(m[0], mx0);
    const float mnew1 = fmaxf(m[1], mx1);
    const float alpha0 = expf(m[0] - mnew0);
    const float alpha1 = expf(m[1] - mnew1);

    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      S[ni][0] = expf(S[ni][0] - mnew0);
      S[ni][1] = expf(S[ni][1] - mnew0);
      S[ni][2] = expf(S[ni][2] - mnew1);
      S[ni][3] = expf(S[ni][3] - mnew1);
      sum0 += S[ni][0] + S[ni][1];
      sum1 += S[ni][2] + S[ni][3];
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l[0] = l[0] * alpha0 + sum0;
    l[1] = l[1] * alpha1 + sum1;
    m[0] = mnew0;
    m[1] = mnew1;

#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      O[nd][0] *= alpha0; O[nd][1] *= alpha0;
      O[nd][2] *= alpha1; O[nd][3] *= alpha1;
    }

    // O += bf16(P) * V: 4 k-steps of 16 keys, 8 n-tiles of 8 output dims.
    const uint16_t* sv16 = reinterpret_cast<const uint16_t*>(sV);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int nt0 = 2 * kk;
      const uint32_t a0 = dsk::pack_bf16x2(S[nt0][0], S[nt0][1]);
      const uint32_t a1 = dsk::pack_bf16x2(S[nt0][2], S[nt0][3]);
      const uint32_t a2 = dsk::pack_bf16x2(S[nt0 + 1][0], S[nt0 + 1][1]);
      const uint32_t a3 = dsk::pack_bf16x2(S[nt0 + 1][2], S[nt0 + 1][3]);
      const int keyA = kk * 16 + 2 * t;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int dim = nd * 8 + g;
        const uint32_t b0 = (uint32_t)sv16[keyA * kAttnLD + dim] |
                            ((uint32_t)sv16[(keyA + 1) * kAttnLD + dim] << 16);
        const uint32_t b1 = (uint32_t)sv16[(keyA + 8) * kAttnLD + dim] |
                            ((uint32_t)sv16[(keyA + 9) * kAttnLD + dim] << 16);
        dsk::mma_bf16(O[nd], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv0 = 1.0f / l[0];
  const float inv1 = 1.0f / l[1];
  const int row0 = q0 + qrow0;
  const int row1 = row0 + 8;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    const int col = head * kHeadDim + nd * 8 + 2 * t;
    if (row0 < queries)
      *reinterpret_cast<uint32_t*>(out + (size_t)row0 * kDim + col) =
          dsk::pack_bf16x2(O[nd][0] * inv0, O[nd][1] * inv0);
    if (row1 < queries)
      *reinterpret_cast<uint32_t*>(out + (size_t)row1 * kDim + col) =
          dsk::pack_bf16x2(O[nd][2] * inv1, O[nd][3] * inv1);
  }
}

// ---------------------------------------------------------------------------------------------
// GEMM epilogues

// out = bf16(y + bias), row-major [m][cols]. grid.x tiles columns, grid.y walks rows.
__global__ void k_bias_round_bf16(const float* __restrict__ y, const bf16* __restrict__ bias,
                                  bf16* __restrict__ out, int m, int cols) {
  for (int r = blockIdx.y; r < m; r += gridDim.y) {
    const float* yr = y + (size_t)r * cols;
    bf16* orow = out + (size_t)r * cols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x) {
      const float b = bias ? __bfloat162float(__ldg(bias + c)) : 0.f;
      orow[c] = __float2bfloat16_rn(yr[c] + b);
    }
  }
}

// x = x + bf16(y + bias) in bf16 (both additions round to bf16 as separate torch ops).
template <bool HAS_BIAS>
__global__ void k_add_residual_epilogue(const float* __restrict__ y, const bf16* __restrict__ bias,
                                        bf16* __restrict__ x, int m, int cols) {
  for (int r = blockIdx.y; r < m; r += gridDim.y) {
    const float* yr = y + (size_t)r * cols;
    bf16* xrow = x + (size_t)r * cols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x) {
      float v = yr[c];
      if constexpr (HAS_BIAS) v += __bfloat162float(__ldg(bias + c));
      const bf16 part = __float2bfloat16_rn(v);
      xrow[c] = __float2bfloat16_rn(__bfloat162float(xrow[c]) + __bfloat162float(part));
    }
  }
}

// w1 output [m][2*2816] -> bf16(silu(gate) * up) [m][2816], with torch's bf16 boundaries.
__global__ void k_swiglu(const float* __restrict__ y, bf16* __restrict__ out, int m) {
  constexpr int inter = kInterDim;
  constexpr int w1cols = 2 * kInterDim;
  for (int r = blockIdx.y; r < m; r += gridDim.y) {
    const float* yr = y + (size_t)r * w1cols;
    bf16* orow = out + (size_t)r * inter;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < inter; c += blockDim.x * gridDim.x) {
      const float g = __bfloat162float(__float2bfloat16_rn(yr[c]));
      const float u = __bfloat162float(__float2bfloat16_rn(yr[inter + c]));
      const float silu = g / (1.0f + expf(-g));
      const bf16 sb = __float2bfloat16_rn(silu);
      orow[c] = __float2bfloat16_rn(__bfloat162float(sb) * u);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Aligner

// Vit features [n_vit_h][n_vit_w][1024] -> unfold windows [n_llm_h*n_llm_w][9216] in
// F.unfold order: inner index = c*9 + kh*3 + kw; positions past the grid are zero
// (F.pad right/bottom by (-n % 3)).
__global__ void k_aligner_gather(const bf16* __restrict__ x, bf16* __restrict__ out,
                                 int n_vit_h, int n_vit_w, int n_llm_h, int n_llm_w) {
  constexpr int out_cols = kAlignerInDim;  // 9216
  const int total_rows = n_llm_h * n_llm_w;
  for (int row = blockIdx.y; row < total_rows; row += gridDim.y) {
    const int oh = row / n_llm_w;
    const int ow = row - oh * n_llm_w;
    bf16* orow = out + (size_t)row * out_cols;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < out_cols; j += blockDim.x * gridDim.x) {
      const int c = j / 9;
      const int kp = j - c * 9;
      const int ih = oh * 3 + kp / 3;
      const int iw = ow * 3 + (kp % 3);
      bf16 v = __float2bfloat16_rn(0.f);
      if (ih < n_vit_h && iw < n_vit_w)
        v = __ldg(x + ((size_t)ih * n_vit_w + iw) * kDim + c);
      orow[j] = v;
    }
  }
}

// aligner w1 epilogue: r = bf16(y + bias); out = bf16(gelu_exact(r)).
__global__ void k_gelu_epilogue(const float* __restrict__ y, const bf16* __restrict__ bias,
                                bf16* __restrict__ out, int m, int cols) {
  for (int r = blockIdx.y; r < m; r += gridDim.y) {
    const float* yr = y + (size_t)r * cols;
    bf16* orow = out + (size_t)r * cols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x) {
      const bf16 rb = __float2bfloat16_rn(yr[c] + __bfloat162float(__ldg(bias + c)));
      const float v = __bfloat162float(rb);
      const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
      orow[c] = __float2bfloat16_rn(g);
    }
  }
}

// aligner w2 epilogue: out[span_row(row0 + r)][c] = bf16(y[r][c] + bias[c]).
__global__ void k_aligner_out_epilogue(const float* __restrict__ y, const bf16* __restrict__ bias,
                                       bf16* __restrict__ out, int row0, int m, int n_llm_w) {
  constexpr int cols = kOutDim;  // 5120
  for (int lr = blockIdx.y; lr < m; lr += gridDim.y) {
    const int i = row0 + lr;
    const int oh = i / n_llm_w;
    const int ow = i - oh * n_llm_w;
    const int out_row = 1 + oh * (n_llm_w + 1) + ow;
    const float* yr = y + (size_t)lr * cols;
    bf16* orow = out + (size_t)out_row * cols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += blockDim.x * gridDim.x) {
      orow[c] = __float2bfloat16_rn(yr[c] + __bfloat162float(__ldg(bias + c)));
    }
  }
}

// Fill the delimiter rows of the span:
//   row 0: image_start; row 1 + h*(w+1): image_end;
//   row 1 + r*(w+1) + w (r=0..h-1): image_newline.
// One block row per delimiter row; copies 5120 bf16 = 640 uint4 vectors.
__global__ void k_fill_delims(bf16* __restrict__ out, const bf16* __restrict__ start,
                              const bf16* __restrict__ newline, const bf16* __restrict__ end,
                              int n_llm_h, int n_llm_w) {
  const int y = blockIdx.y;  // 0: start, 1..h: newline, h+1: end
  const bf16* src;
  int dst_row;
  if (y == 0) {
    src = start;
    dst_row = 0;
  } else if (y == n_llm_h + 1) {
    src = end;
    dst_row = 1 + n_llm_h * (n_llm_w + 1);
  } else {
    src = newline;
    const int r = y - 1;
    dst_row = 1 + r * (n_llm_w + 1) + n_llm_w;
  }
  bf16* dst = out + (size_t)dst_row * kOutDim;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  constexpr int nvec = kOutDim / 8;  // 640
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) d4[i] = __ldg(&s4[i]);
}

}  // namespace detail
}  // namespace dsv
