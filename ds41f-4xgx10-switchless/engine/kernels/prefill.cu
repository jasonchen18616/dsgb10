// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>

#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

#include <cuda.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace dsk {

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2, kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
  else
    cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ void widen8(uint2 u, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  uint16_t p0, p1, p2, p3;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(v[1] * inv), "f"(v[0] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(v[3] * inv), "f"(v[2] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(v[5] * inv), "f"(v[4] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(v[7] * inv), "f"(v[6] * inv));
  return make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1, kEpiBf16Sum4 = 2 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  const __nv_bfloat16* sum_part = nullptr;  // kEpiBf16Sum4: part[0..2] base pointer
  size_t sum_slot = 0;                      // kEpiBf16Sum4: stride between partials (elements)
};

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // n-tiles along x: the CTAs that read the same activation rows run together
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  // weight row of tile row r (SwiGLU: rows [0, BN/2) of w1, then the same rows of w3)
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit load (KB is even), a stage ahead
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    dsk::cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      dsk::cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi],
                        sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiBf16Sum4) {
    const Fp8Seg& sg = a.seg[si];
    const size_t ld = sg.ld ? sg.ld : sg.N;
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M) {
        const size_t off = (size_t)row * ld + n_base + 8 * c8;
        float s[8], f[8];
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + off), s);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + 2 * a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = pack_bf16x2(s[2 * j], s[2 * j + 1]);
        *reinterpret_cast<uint4*>(sg.y + off) = make_uint4(out[0], out[1], out[2], out[3]);
      }
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, a);
}

// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
};

// Fused MXFP8 x MXFP8 grouped wo_a GEMM: quantizes BF16 x -> e4m3+ue8m0 on-the-fly during K-tile load,
// runs m16n8k32 e4m3 x e4m3 MMA (214 TF), and fuses BF16 -> block-32 act_quant directly to q/qs (zero DRAM intermediates).
template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_woa_fp8(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, SSA = BM * 2, STG = SA + SB + SSA;
  constexpr int BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && BCH * NTH == BN * 4 && (BM * 8) % NTH == 0, "woa_fp8 tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int grp = n0 / a.group_rows;

  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n0 + r;
    bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int n = n0 + wn * WN + ni * 8;
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(a.S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfb_n[NI];
  auto load_sfb = [&](int kt) {
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_b = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };
  auto quant_a = [&](int kt, int buf) {
    uint8_t* smA = smem + buf * STG;
    uint8_t* smSA = smA + SA + SB;
    constexpr int APASS = (BM * 8) / NTH;
#pragma unroll
    for (int j = 0; j < APASS; ++j) {
      const int i = tid + j * NTH, r = i >> 3, v = i & 7;
      const int row = min(m0 + r, M - 1);
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(
          a.x + (size_t)row * a.lda + (size_t)grp * K + kt * 64 + v * 8));
      float f[8];
      bf16x8(u, f);
      uint32_t e;
      const uint2 qv = quant8(f, e);
      const int c16 = v >> 1, sw = c16 ^ ((r >> 1) & 3);
      *reinterpret_cast<uint2*>(smA + r * 64 + sw * 16 + (v & 1) * 8) = qv;
      if ((v & 3) == 0) smSA[r * 2 + (v >> 2)] = (uint8_t)e;
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_b(s, s);
    dsk::cp_async_commit();
    if (s < KT) quant_a(s, s);
  }
  load_sfb(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfb[2][NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sfb(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) load_b(nk, nk % STAGES);
    dsk::cp_async_commit();
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
    const uint8_t* smSA = smem + (kt % STAGES) * STG + SA + SB;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2], sfa[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        sfa[mi] = smSA[(wm * WM + mi * 16 + g + 8 * (lane & 1)) * 2 + kb];
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[mi],
                        sfb[kb][ni]);
    }
    if (nk < KT) quant_a(nk, nk % STAGES);
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "woa_fp8 epilogue passes");
  for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
    const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
    uint32_t e;
    const uint2 qv = quant8(v, e);
    if (row < M) {
      *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
      if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES>
void launch_woa_fp8(const G16Args& a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 64 + BN * 64 + BM * 2), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_woa_fp8<BM, BN, WM, WN, STAGES>, smem), attr = true;
  launch_pdl(k_gemm_woa_fp8<BM, BN, WM, WN, STAGES>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, false,
             a);
}

struct WoaPqArgs {
  const uint8_t *xq, *xs;  // pre-quantized e4m3 [M][lda], ue8m0 [M][lda/32]
  int lda, M, K;
  const uint8_t *W, *S;
  int N, group_rows;
  uint8_t *q, *qs;
};

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_woa_fp8_pq(WoaPqArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "woa_fp8_pq tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32, ldas = a.lda / 32;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int grp = n0 / a.group_rows;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    aok[j] = m0 + r < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? m0 + r : 0) * a.lda + (size_t)grp * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n0 + r;
    bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)r * ldas + (size_t)grp * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int n = n0 + wn * WN + ni * 8;
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(a.S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_ab = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_ab(s, s);
    dsk::cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) load_ab(nk, nk % STAGES);
    dsk::cp_async_commit();
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi],
                        sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "woa_fp8_pq epilogue passes");
  for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
    const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
    uint32_t e;
    const uint2 qv = quant8(v, e);
    if (row < M) {
      *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
      if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES>
void launch_woa_fp8_pq(const WoaPqArgs& a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM * 64 + BN * 64), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_woa_fp8_pq<BM, BN, WM, WN, STAGES>, smem), attr = true;
  launch_pdl(k_gemm_woa_fp8_pq<BM, BN, WM, WN, STAGES>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true,
             a);
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;  // n-tiles along x, as in k_gemm_fp8
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];  // both scale bytes of the next stage (K / 32 is even)
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    dsk::cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      dsk::cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  }
  cp_async_wait<0>();

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
void launch_gemm16(const G16Args& a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  // ViT page prefetch and the text prefill may first use this specialization concurrently.
  static const bool attr = (set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), true);
  (void)attr;
  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true,
             a);
}

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
};

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    const unsigned peers = __match_any_sync(__activemask(), x);
    if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
  }
  __syncthreads();
  const int c = sc[e];
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = wsum[lane], wi = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wi, o);
        if (lane >= o) wi += u;
      }
      wsum[lane] = wi - w;
    }
    __syncthreads();
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + kTileRows - 1) / kTileRows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * kTileRows, min(kTileRows, c - j * kTileRows), c);
}

__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's six bucket positions in ascending expert id (the order the combine sums them in).
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) pos_srt[m * kTopK + k] = pos[k];
}

// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ __align__(16) uint8_t sA[2][kTileRows * KC];
  __shared__ __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, read beside the token ids (in shared memory: in registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 16) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * kTileRows * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < kTileRows)
      cp_async8<H>(sS0 + buf * kTileRows * (KC / 32) + tid * (KC / 32),
                   a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    dsk::cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u,
                               pol_w);
        s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u,
                               pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            uint32_t b0, b1;
            e2m1x8_expand(word, b0, b1);
            const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <bool H>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[kTopK], pos[kTopK];
    if (ok) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
      for (int i = 1; i < kTopK; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP;  // 9 steps in 3 batches
  __shared__ __align__(16) uint8_t sA[kTileRows * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[kTileRows * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, sp[i] + (size_t)(p0 + u) * 32, cp[i] + p0 + u, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[kTileRows], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
  }
}

// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P : nullptr;
  uint32_t fl_cur[2] = {}, fl_nxt[2] = {};
  auto load_fl = [&](int b, uint32_t (&fl)[2]) {
    if constexpr (CS) {
#pragma unroll
      for (int i = 0; i < 2; ++i) fl[i] = __ldg(c0 + (size_t)(8 * b + i) * kB2P + kP2P);
    }
  };
  if constexpr (CS) {
    load_fl(0, fl_cur);
    if (nb > 1) load_fl(1, fl_nxt);
  }
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b_l, int p_l, const uint32_t (&fl_l)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b_l + i) * kP2P + p_l;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_sel<H>(fl_l[i], 1u << p_l, s0 + st * 32, c0 + (size_t)(8 * b_l + i) * kB2P + p_l, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j, fl_cur);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!(fl_cur[i] >> p & 1u)) sw[i] = ((sw[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            uint32_t b0, b1;
            e2m1x8_expand(word, b0, b1);
            const uint32_t sfb = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
      // the slot's next step: D past this one, in this block or the next
      const int db = (p + D) / NS;
      if (b + db < nb) load(j, b + db, (p + D) % NS, db ? fl_nxt : fl_cur);
    }
    if constexpr (CS) {
      fl_cur[0] = fl_nxt[0];
      fl_cur[1] = fl_nxt[1];
      if (b + 2 < nb) load_fl(b + 2, fl_nxt);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 4, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums = [&](int m, int col) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint2 v[kTopK + 1];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k] * kDimP + col));
      v[kTopK] = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
#pragma unroll
      for (int k = 0; k <= kTopK; ++k)
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
    }
    return make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 4;  // element of the quarter's stream
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; k++) sb[(size_t)k * pl + j] = sums(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);  // s - 1's send buffer, as in comm's reduce_scatter_bulk_kernel
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *done;
  int4* tiles;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  size_t bytes;
};

MoePWs carve(void* base, int M, int E) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / kTileRows + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  w.dout = reinterpret_cast<__nv_bfloat16*>(take(P * kDimP * 2));
  w.shout = reinterpret_cast<__nv_bfloat16*>(take((size_t)M * kDimP * 2));
  w.bytes = o;
  return w;
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 0;  // k_moe_up_p's L2 prefetch distance in chunks by default (0: none)

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, bool cs, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_g<3, false, false, false>, k_moe_down_g<3, false, false, true>},
        {k_moe_down_g<3, false, true, false>, k_moe_down_g<3, false, true, true>}},
       {{k_moe_down_g<3, true, false, false>, k_moe_down_g<3, true, false, true>},
        {k_moe_down_g<3, true, true, false>, k_moe_down_g<3, true, true, true>}}},
      {{{k_moe_down_g<9, false, false, false>, k_moe_down_g<9, false, false, true>},
        {k_moe_down_g<9, false, true, false>, k_moe_down_g<9, false, true, true>}},
       {{k_moe_down_g<9, true, false, false>, k_moe_down_g<9, true, false, true>},
        {k_moe_down_g<9, true, true, false>, k_moe_down_g<9, true, true, true>}}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl(ks[g_tune.dring == 9][fused][h][cs], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem, st,
             true, a);
}

void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  const int v = g_tune.fp8;
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    return;
  }
  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
  if (pf_sm && v == 0 && M <= 128) {
    int total_n = 0;
    bool all32 = true;
    for (int i = 0; i < nseg; ++i) {
      total_n += segs[i].N;
      all32 &= (segs[i].N % 32 == 0);
    }
    if (M <= 32) {
      // M <= 32: 1 M-tile either way (1x weight read), 4x less M padding, 2x-4x more CTAs (bit-exact K order).
      const int sb = (all32 && total_n / 32 <= 96) ? 32 : 64;
      a.tile0[0] = 0;
      for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
      if (sb == 32) launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
      else launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
      return;
    }
    if (total_n / 128 < 48) {
      // 32 < M <= 128: 1 M-tile of 128 (1x weight read), BN=64 fills all 48 SMs (e.g. wqb 64 CTAs, sh_w2 80 CTAs).
      a.tile0[0] = 0;
      for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
      launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
      return;
    }
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  if (bn == 64) launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
}

}  // namespace

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_sum4_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg& seg, int K,
                     const __nv_bfloat16* part, size_t slot, cudaStream_t st) {
  if (M < 1 || K % 64 || seg.N % 128) die("gemm_fp8_sum4_p: M=%d K=%d N=%d", M, K, seg.N);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = 1, a.seg[0] = seg;
  a.tile0[0] = 0, a.tile0[1] = seg.N / 128;
  a.sum_part = part, a.sum_slot = slot;
  launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16Sum4>(a, seg.N / 128, st);
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
  // small-M tiles (the router gate: N = 384 in 12 or 24 CTAs per M tile instead of 3; and M <= 32 replay/short chunks)
  if ((g_tune.small == 1 || (pf_sm && M <= 32) || (N == 384 && M <= g_tune.gate_m)) && N % 32 == 0)
    return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (g_tune.w16 == 2) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else if (g_tune.w16 == 3) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  else if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_woa_fp8_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                    uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 256 || group_rows % 256) die("gemm_woa_fp8_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, nullptr, q, qs};
  launch_woa_fp8<128, 256, 64, 64, 3>(a, st);
}

void gemm_woa_fp8_pq_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                       int group_rows, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 256 || group_rows % 256) die("gemm_woa_fp8_pq_p: M=%d N=%d K=%d", M, N, K);
  WoaPqArgs a{xq, xs, K * (N / group_rows), M, K, W, S, N, group_rows, q, qs};
  launch_woa_fp8_pq<128, 256, 64, 64, 3>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  // one M tile of 128 rows: W read once
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  int hc = 0, gate = 0, sh = 0, down = 0;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down)", tok.c_str());
  }
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down;
  hc_boundary_split(hc, 0);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d\n", g_pf_rank, hc, gate, sh, down);
}
}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

size_t moe_prefill_workspace_bytes(int M, int E) { return carve(nullptr, M, E).bytes; }

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

bool moe_p24a_out_ptrs(void* ws, int M, int E, int rq, float** ymoe, float** ysum) {
  static const int pf_w2_p24a =
      std::getenv("DSGB10_PF_W2_P24A") ? std::atoi(std::getenv("DSGB10_PF_W2_P24A")) : 0;
  if (pf_w2_p24a <= 0 || moe_prefill_fuses(M) || M < 1024) return false;
  const MoePWs b = carve(ws, M, E);
  const int B = pf_w2_p24a;
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  size_t off = align256((size_t)M * B * 256 * 4) + align256((size_t)M * B * 4) + align256(maxt128 * 16) +
               align256(4) + align256(4) + align256(P);
  const size_t need_y = align256((size_t)4 * rq * kDimP * 4);
  const size_t need_s = align256((size_t)rq * kDimP * 4);
  const size_t dout_bytes = P * kDimP * 2;
  if (off + need_y + need_s > dout_bytes) return false;
  uint8_t* ptr = reinterpret_cast<uint8_t*>(b.dout);
  *ymoe = reinterpret_cast<float*>(ptr + off);
  *ysum = reinterpret_cast<float*>(ptr + off + need_y);
  return true;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  CombRsArgs a{b.dout, b.shout, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  k_moe_combine_rs<<<blocks, 256, 0, st>>>(ch, a, (ch.cap / 4) & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ float4 ldg_cg_f4(const float4* p, uint64_t pol) {
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void stg_cg_f4(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "l"(pol)
               : "memory");
}

// Build ascending-expert 128-row tiles + per-pick ascending slot (0..5) for k_moe_down_p24a.
__global__ void __launch_bounds__(256) k_moe_prep_p24a(const int* __restrict__ off, int E,
                                                        const int* __restrict__ pos_srt, int M,
                                                        int4* __restrict__ tiles128, int* __restrict__ ntiles128,
                                                        uint32_t* __restrict__ work_ctr,
                                                        uint8_t* __restrict__ perm_slot, int n_ctrs = 1) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      const int o0 = off[e], cnt = off[e + 1] - o0;
      for (int m0 = 0; m0 < cnt; m0 += 128) tiles128[nt++] = make_int4(e, o0 + m0, min(128, cnt - m0), cnt);
    }
    *ntiles128 = nt;
    for (int i = 0; i < n_ctrs; ++i) work_ctr[i] = 0u;
  }
  if (tid < M) {
#pragma unroll
    for (int k = 0; k < kTopK; ++k) perm_slot[pos_srt[tid * kTopK + k]] = (uint8_t)k;
  }
}

__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  asm volatile(
      "{\n .reg .pred P1;\n MBAR_W_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      " @!P1 bra MBAR_W_%=;\n}\n" ::"r"(addr),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                            int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

static bool get_l3_tmap(const void* ptr, int E, int T_per_e, int P_steps, uint32_t box_k4, uint32_t box_n16,
                        CUtensorMap& out) {
  struct Key {
    const void* p;
    int e, t, p_st;
    uint32_t bk, bn;
    bool operator==(const Key& o) const {
      return p == o.p && e == o.e && t == o.t && p_st == o.p_st && bk == o.bk && bn == o.bn;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return ((uintptr_t)k.p >> 4) ^ ((size_t)k.e * 2654435761u) ^ ((size_t)k.t << 16) ^ k.bk;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, E, T_per_e, P_steps, box_k4, box_n16};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {128u, (cuuint64_t)(4 * P_steps), (cuuint64_t)E * (cuuint64_t)T_per_e};
  const cuuint64_t gstr[2] = {128u, (cuuint64_t)P_steps * 512u};
  const cuuint32_t bdim[3] = {128u, box_k4, box_n16};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  static const int l2p_mode =
      std::getenv("DSGB10_PF_TMA_L2P") ? std::atoi(std::getenv("DSGB10_PF_TMA_L2P")) : 1;
  const CUtensorMapL2promotion l2p = l2p_mode == 2   ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                     : l2p_mode == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                     : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, l2p,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}

// P3.1: 128x256 512-thread (2x8 warps) persistent 3-stage cp.async Banded Ordered-Ticket W2 + Fused Combine + L2 Discard.
// 0-ULP bit-identical to k_moe_down_g + k_moe_combine: each K64 step is 1 cp.async16/thread for smA and 1 for smB,
// hiding 100% of DRAM latency with ZERO weight-prefetch registers (REG:128, STACK:0).
constexpr int kDownP24aSmem = 65536 + 128 * kKB2P + 16 * kP2P * 8 * 4 + 128 * 4 + 128 + 16;  // ~73.5 KiB <= 99 KiB

template <bool H, bool CS, bool DMR = false, bool TMA = false, bool PERM_A = false>
__global__ __maxnreg__(128) void k_moe_down_p24a(
    MoePArgs a, const int4* __restrict__ tiles128, const int* __restrict__ ntiles128,
    uint32_t* __restrict__ work_ctr, const uint8_t* __restrict__ perm_slot, float* __restrict__ band,
    uint32_t* __restrict__ tickets, int cb256_0, int ncb256, int B,
    const __grid_constant__ CUtensorMap tmW2,
    comm::DevChannel ch = {}, uint32_t* __restrict__ band_done = nullptr,
    const uint32_t* __restrict__ rs_consumed = nullptr, int rq = 0, int ab_remap = 0) {
  constexpr int M_TILE = 128, N_TILE = 256, NS = kP2P, ST = 3;
  uint64_t s0_dmr = 0;
  if constexpr (DMR) s0_dmr = comm::next_seq(ch);
  __shared__ bool sm_last_tile;
  __shared__ __align__(8) uint64_t tma_mbar[ST];
  extern __shared__ __align__(128) uint8_t dsm[];
  // Union (65,536 B): 3-stage smA[3][128*64] (24 KiB) + smB[3][16*512] (24 KiB) = 48 KiB, reused as sO[128][256] bf16 (64 KiB)
  uint8_t* smA = dsm;                                      // [ST][128][64]
  uint4* smB = reinterpret_cast<uint4*>(dsm + ST * 8192);  // [ST][16][32]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm);
  uint8_t* sS = dsm + 65536;                               // [128][18]
  uint32_t* sSW = reinterpret_cast<uint32_t*>(sS + M_TILE * kKB2P);  // [16][9][8] decoded w2 scale words
  int* sm_tok = reinterpret_cast<int*>(sSW + 16 * NS * 8);           // [128]
  uint8_t* sm_slot = reinterpret_cast<uint8_t*>(sm_tok + M_TILE);    // [128]
  __shared__ int sm_tile_id;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp >> 3, nw = warp & 7;  // 2 M-warps (64 rows each) x 8 N-warps (32 cols each)
  const int nt = *ntiles128;
  const bool skip_epi = (B < 0);
  if (skip_epi) B = -B;
  const int n_groups = (ncb256 + B - 1) / B;
  const int total_work = n_groups * nt * B;

  const uint32_t smA0 = smem_addr(smA), smB0 = smem_addr(smB);
  const int band_stride = B * N_TILE;
  // Thread mapping for 1 cp.async16 per thread:
  //   smA: 128 rows x 4 uint4s (64 B) = 512 -> rA = tid >> 2, c16A = tid & 3
  //   smB: 16 n16_grps x 32 lanes (512 B) = 512 -> gB = warp, lB = lane
  const int rA = tid >> 2, c16A = tid & 3;
  const int swA_off = PERM_A ? (rA * 64 + 16 * (c16A ^ ((rA >> 1) & 3)))
                             : (rA * 64 + 32 * ((c16A >> 1) ^ ((rA >> 1) & 1)) + 16 * (c16A & 1));
  uint32_t tma_ph = 0u;
  if constexpr (TMA) {
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&tma_mbar[s], 1u);
    }
    __syncthreads();
  }

  while (true) {
    if (tid == 0) sm_tile_id = (int)atomicAdd(work_ctr, 1u);
    __syncthreads();
    const int tile_id = sm_tile_id;
    if (tile_id >= total_work) break;

    const int grp_span = nt * B;
    const int g_idx = (n_groups == 1) ? 0 : tile_id / grp_span;
    const int rem = tile_id - g_idx * grp_span;
    const int nb_base = g_idx * B;
    const int cur_B = min(B, ncb256 - nb_base);
    const int wt = (cur_B == 1) ? rem : rem / cur_B;
    const int loc = (cur_B == 1) ? 0 : rem - wt * cur_B;
    if (wt >= nt) continue;

    const int4 te = tiles128[wt];
    const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
    const int cb256 = cb256_0 + nb_base + loc;
    const int col_global = cb256 * N_TILE;
    const int mt = min(4, max(0, (rows - mw * 64 + 15) >> 4));
    const bool warp_active = (mt > 0);

    const uint64_t pol_w = l2_policy(ecnt <= M_TILE ? 1 : 0);
    const uint64_t pol_h = l2_policy(loc + 1 < cur_B ? 0 : 1);

    const uint8_t* hq_row = a.hq + (size_t)(base + (rA < rows ? rA : 0)) * kInterP + 16 * c16A;
    const uint8_t* w2_base = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb256 * 16 + warp) * kP2P * 32 + lane) * 16;

    auto issue_stage = [&](int st, int p) {
      cp_async16<false>(smA0 + st * 8192 + swA_off, hq_row + p * 64, rA < rows, 0);
      if constexpr (TMA) {
        if (tid == 0) {
          mbar_expect_tx(&tma_mbar[st], 8192u);
          tma_load_3d(smB0 + st * 8192, &tmW2, smem_addr(&tma_mbar[st]), 0, 4 * p, e * 320 + cb256 * 16);
        }
      } else {
        cp_async16<false>(smB0 + st * 8192 + tid * 16, w2_base + (size_t)p * 512, true, 0);
      }
      dsk::cp_async_commit();
    };

    // Prime first 2 stages into 3-stage ring while loading scales + metadata
    issue_stage(0, 0);
    issue_stage(1, 1);

    for (int i = tid; i < M_TILE * kKB2P; i += 512) {
      const int r = i / kKB2P;
      sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
    }
    if (!skip_epi && tid < rows) {
      sm_tok[tid] = __ldg(a.perm_tok + base + tid);
      sm_slot[tid] = __ldg(perm_slot + base + tid);
    }
    // Load & decode all 16 x 9 x 8 = 1152 w2 scale words into sSW (2-3 loads per thread, completely overlapped!)
    {
      const uint8_t* s2_e = a.w.s2 + (size_t)e * kS2P;
      const uint32_t* c2_e = CS ? a.w.c2.code + (size_t)e * kT2P * kB2P : nullptr;
      for (int idx = tid; idx < 16 * NS * 8; idx += 512) {
        const int g8 = idx & 7, p = (idx >> 3) % NS, ng16 = idx / (NS * 8);
        const int n16 = cb256 * 16 + ng16;
        uint32_t sw;
        if constexpr (CS) {
          const uint32_t fl = __ldg(c2_e + (size_t)n16 * kB2P + kP2P);
          sw = ldg32_sel<H>(fl, 1u << p, s2_e + (((size_t)n16 * kP2P + p) * 8 + g8) * 4,
                            c2_e + (size_t)n16 * kB2P + p, pol_w);
          if (!(fl >> p & 1u)) sw = ((sw >> g8) & 0x01010101u) + a.w.c2.base4;
        } else {
          sw = ldg32<H>(s2_e + (((size_t)n16 * kP2P + p) * 8 + g8) * 4, pol_w);
        }
        sSW[idx] = sw;
      }
    }

    float acc[4][4][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    }

    // Wait for stage 0 (1 stage still in flight), then compute p = 0..8 while issuing p + 2
    dsk::cp_async_wait<1>();
    if constexpr (TMA) {
      if (tid == 0) mbar_wait(&tma_mbar[0], tma_ph & 1u);
      tma_ph ^= 1u;
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      if (p + 2 < NS) issue_stage((p + 2) % ST, p + 2);
      if (warp_active) {
        const uint8_t* A_cur = smA + (p % ST) * 8192;
        const uint4* B_cur = smB + (p % ST) * 512;
        const uint4 w0 = B_cur[(2 * nw) * 32 + lane];
        const uint4 w1 = B_cur[(2 * nw + 1) * 32 + lane];
        const uint32_t sw0 = sSW[((2 * nw) * NS + p) * 8 + g];
        const uint32_t sw1 = sSW[((2 * nw + 1) * NS + p) * 8 + g];
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * p + blk;
          uint32_t b0[4], b1[4];
          e2m1x8_expand((&w0.x)[blk], b0[0], b1[0]);
          e2m1x8_expand((&w0.x)[2 + blk], b0[1], b1[1]);
          e2m1x8_expand((&w1.x)[blk], b0[2], b1[2]);
          e2m1x8_expand((&w1.x)[2 + blk], b0[3], b1[3]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r = mw * 64 + mi * 16 + g;
            uint32_t a0, a1, a2, a3;
            if constexpr (PERM_A) {
              const int rl = mw * 64 + mi * 16 + (lane & 15), cl = 2 * blk + (lane >> 4);
              ldsm4(smA0 + (p % ST) * 8192 + rl * 64 + 16 * (cl ^ ((rl >> 1) & 3)), a0, a1, a2, a3);
            } else {
              const int off = 32 * (blk ^ ((r >> 1) & 1)) + 8 * t;
              const uint2 lo = *reinterpret_cast<const uint2*>(A_cur + r * 64 + off);
              const uint2 hi = *reinterpret_cast<const uint2*>(A_cur + (r + 8) * 64 + off);
              a0 = lo.x; a1 = hi.x; a2 = lo.y; a3 = hi.y;
            }
            const uint32_t sfa = sS[(r + 8 * (lane & 1)) * kKB2P + unit];
            if (blk == 0) {
              mma_e4m3_e2m1_bid<0, 0>(acc[mi][0], a0, a1, a2, a3, b0[0], b1[0], sfa, sw0);
              mma_e4m3_e2m1_bid<0, 2>(acc[mi][1], a0, a1, a2, a3, b0[1], b1[1], sfa, sw0);
              mma_e4m3_e2m1_bid<0, 0>(acc[mi][2], a0, a1, a2, a3, b0[2], b1[2], sfa, sw1);
              mma_e4m3_e2m1_bid<0, 2>(acc[mi][3], a0, a1, a2, a3, b0[3], b1[3], sfa, sw1);
            } else {
              mma_e4m3_e2m1_bid<0, 1>(acc[mi][0], a0, a1, a2, a3, b0[0], b1[0], sfa, sw0);
              mma_e4m3_e2m1_bid<0, 3>(acc[mi][1], a0, a1, a2, a3, b0[1], b1[1], sfa, sw0);
              mma_e4m3_e2m1_bid<0, 1>(acc[mi][2], a0, a1, a2, a3, b0[2], b1[2], sfa, sw1);
              mma_e4m3_e2m1_bid<0, 3>(acc[mi][3], a0, a1, a2, a3, b0[3], b1[3], sfa, sw1);
            }
          }
        }
      }
      if (p + 2 < NS) {
        dsk::cp_async_wait<1>();
      } else if (p + 1 < NS) {
        dsk::cp_async_wait<0>();
      }
      if constexpr (TMA) {
        if (p + 1 < NS) {
          const int nxt = (p + 1) % ST;
          if (tid == 0) mbar_wait(&tma_mbar[nxt], (tma_ph >> nxt) & 1u);
          tma_ph ^= (1u << nxt);
        }
      }
      __syncthreads();
    }

    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mw * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = 32 * nw + 8 * j + 2 * t;
          // XOR-swizzle 16-byte (8-bf16) chunks by row to eliminate bank conflicts on both write and read
          const int c8 = (c >> 3) ^ (r0 & 3), sub = c & 7;
          const int c8_1 = (c >> 3) ^ (r1 & 3);
          if (r0 < rows) *reinterpret_cast<uint32_t*>(&sO[r0 * N_TILE + (c8 << 3) + sub]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          if (r1 < rows) *reinterpret_cast<uint32_t*>(&sO[r1 * N_TILE + (c8_1 << 3) + sub]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
    __syncthreads();
    if (skip_epi) {
      // WRITE_DOUT probe: write 128 x 256 bf16 to a.dout[base+r][col_global..] with evict_first!
      const uint64_t pol_ef = l2_policy(1);
      for (int i = tid; i < rows * 32; i += 512) {
        const int r = i >> 5, c8 = i & 31;
        const int sw = c8 ^ (r & 3);
        stg128<H>(a.dout + (size_t)(base + r) * kDimP + col_global + (c8 << 3),
                  *reinterpret_cast<const uint4*>(&sO[r * N_TILE + (sw << 3)]), pol_ef);
      }
      __syncthreads();
      continue;
    }
    const uint64_t pol_ef = l2_policy(1), pol_el = l2_policy(2);
    const uint32_t tk_base = (uint32_t)g_idx * 6u;
    const bool is_last_grp = (g_idx == n_groups - 1);
    const int band_col = loc * N_TILE;
    uint64_t s_dmr = 0;
    float* sb_dmr = nullptr;
    if constexpr (DMR) {
      s_dmr = s0_dmr + (uint64_t)g_idx;
      sb_dmr = reinterpret_cast<float*>(comm::send_buf(ch, s_dmr));
      // Match the channel's one-deep pipeline (ring.h). Band g reuses g-3's storage. Before
      // writing, every local reader must be finished with g-3 and every NIC done sending it.
      // Consuming through g-2 proves both: its senders had seen g-3 arrive before posting g-2.
      static_assert(comm::kSlots == 3);
      if (g_idx >= 2) {
        if (tid == 0) {
          const uint32_t need = (uint32_t)(g_idx - 1);
          while (ld_acq_gpu_u32(rs_consumed) < need) __nanosleep(32u);
        }
        __syncthreads();
      }
    }
    for (int half = 0; half < 2; ++half) {
      const int r_base = half * 64;
      const int h_valid = min(64, max(0, rows - r_base));
      if (h_valid <= 0) break;

      uint32_t rem_mask = 0u;
#pragma unroll
      for (int rs = 0; rs < 4; ++rs)
        if (warp + rs * 16 < h_valid) rem_mask |= (1u << rs);

      int my_tok = 0;
      uint32_t my_slot = 0u;
      uint32_t* my_tptr = nullptr;
      if (lane < 4 && ((rem_mask >> lane) & 1u)) {
        const int lr = r_base + warp + lane * 16;
        my_tok = sm_tok[lr];
        my_slot = (uint32_t)sm_slot[lr];
        my_tptr = tickets + (size_t)my_tok * B + loc;
      }

      int empty_sweeps = 0;
      while (rem_mask != 0u) {
        bool lane_ready = false;
        if (lane < 4 && ((rem_mask >> lane) & 1u)) {
          const uint32_t expected = tk_base + my_slot;
          lane_ready = (expected == 0u) ? true : (ld_acq_gpu_u32(my_tptr) == expected);
        }
        const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & 0xFu;
        if (ready_mask == 0u) {
          ++empty_sweeps;
          if (empty_sweeps > 8) __nanosleep(64u);
          else if (empty_sweeps > 2) __nanosleep(32u);
          continue;
        }
        empty_sweeps = 0;
        rem_mask &= ~ready_mask;
        uint32_t rel_mask = 0u;

#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
          if ((ready_mask & (1u << rs)) == 0u) continue;
          const int lr = r_base + warp + rs * 16;
          const int tok = sm_tok[lr];
          const uint32_t slot = (uint32_t)sm_slot[lr];
          float4* acc_f4 = reinterpret_cast<float4*>(band + (size_t)tok * band_stride + band_col);

          // Load 8 bf16 for cols [4*lane..+3] and [128+4*lane..+3] so band/out float4 accesses are 100% coalesced!
          const int c4_0 = lane, c4_1 = lane + 32;
          const uint2 bv0 = *reinterpret_cast<const uint2*>(&sO[lr * N_TILE + (((c4_0 >> 1) ^ (lr & 3)) << 3) + ((c4_0 & 1) << 2)]);
          const uint2 bv1 = *reinterpret_cast<const uint2*>(&sO[lr * N_TILE + (((c4_1 >> 1) ^ (lr & 3)) << 3) + ((c4_1 & 1) << 2)]);
          float4 v0 = make_float4(bf16_lo(bv0.x), bf16_hi(bv0.x), bf16_lo(bv0.y), bf16_hi(bv0.y));
          float4 v1 = make_float4(bf16_lo(bv1.x), bf16_hi(bv1.x), bf16_lo(bv1.y), bf16_hi(bv1.y));

          float4 a0, a1;
          if (slot == 0u) {
            a0 = v0;
            a1 = v1;
          } else {
            const uint64_t rpol = (slot == 5u && is_last_grp) ? pol_ef : pol_el;
            a0 = ldg_cg_f4(acc_f4 + lane, rpol);
            a1 = ldg_cg_f4(acc_f4 + lane + 32, rpol);
            a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
            a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
            a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
            a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
          }

          if (slot < 5u) {
            rel_mask |= (1u << rs);
            stg_cg_f4(acc_f4 + lane, a0, pol_el);
            stg_cg_f4(acc_f4 + lane + 32, a1, pol_el);
          } else {
            // Add shared expert LAST (0-ULP exact to k_moe_combine!) with L2 evict_first (single-use 123 MB/L)
            uint2 sv0, sv1;
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(sv0.x), "=r"(sv0.y)
                         : "l"(a.shout + (size_t)tok * kDimP + col_global + 4 * lane), "l"(pol_ef));
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(sv1.x), "=r"(sv1.y)
                         : "l"(a.shout + (size_t)tok * kDimP + col_global + 128 + 4 * lane), "l"(pol_ef));
            a0.x = __fadd_rn(a0.x, bf16_lo(sv0.x)); a0.y = __fadd_rn(a0.y, bf16_hi(sv0.x));
            a0.z = __fadd_rn(a0.z, bf16_lo(sv0.y)); a0.w = __fadd_rn(a0.w, bf16_hi(sv0.y));
            a1.x = __fadd_rn(a1.x, bf16_lo(sv1.x)); a1.y = __fadd_rn(a1.y, bf16_hi(sv1.x));
            a1.z = __fadd_rn(a1.z, bf16_lo(sv1.y)); a1.w = __fadd_rn(a1.w, bf16_hi(sv1.y));
            int dst_tok = tok;
            if constexpr (DMR) {
              if (ab_remap) {
                const int qh = rq >> 1, mh = qh << 2;
                const int half_id = tok >= mh;
                const int t_in = tok - half_id * mh;
                const int rr = t_in / qh;
                dst_tok = rr * rq + half_id * qh + (t_in - rr * qh);
              }
            }
            float4* out_f4 = DMR ? reinterpret_cast<float4*>(sb_dmr + (size_t)dst_tok * N_TILE)
                                 : reinterpret_cast<float4*>(a.y + (size_t)tok * kDimP + col_global);
            stg_cg_f4(out_f4 + lane, a0, pol_ef);
            stg_cg_f4(out_f4 + lane + 32, a1, pol_ef);
            if (is_last_grp) {
              __syncwarp();
              if (lane < 8) asm volatile("discard.global.L2 [%0], 128;" ::"l"(acc_f4 + lane * 8) : "memory");
              if (lane == 0) tickets[(size_t)tok * B + loc] = 0u;
            } else {
              rel_mask |= (1u << rs);
            }
          }
        }
        if (rel_mask != 0u) {
          fence_acq_rel_gpu();
          __syncwarp();
          if (lane < 4 && ((rel_mask >> lane) & 1u)) st_rel_gpu_u32(my_tptr, tk_base + my_slot + 1u);
        }
      }
    }
    __syncthreads();
    if constexpr (DMR) {
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        sm_last_tile = (atomicAdd(band_done + g_idx, 1u) == (uint32_t)(nt - 1));
      }
      __syncthreads();
      if (sm_last_tile) {
        if (4 * rq > a.M) {
          const int pad_rows = 4 * rq - a.M;
          for (int i = tid; i < pad_rows * (N_TILE / 4); i += 512) {
            const int r = i / (N_TILE / 4), c4 = i % (N_TILE / 4);
            reinterpret_cast<float4*>(sb_dmr + (size_t)(a.M + r) * N_TILE)[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          __syncthreads();
        }
        if (tid == 0) {
          asm volatile("fence.acq_rel.sys;" ::: "memory");
          // Gate only publication (not production) on the preceding arrival. A slow peer's
          // g-1 post proves it consumed g-3, so this RDMA write cannot overtake its reads.
          if (g_idx > 0)
            while (comm::ld_acquire_gpu(ch.ready) < s_dmr - 1) __nanosleep(32u);
          comm::Flag* f = ch.post[comm::slot(s_dmr)];
          comm::st_relaxed_sys_u32(&f->nbytes, (uint32_t)((size_t)4 * rq * N_TILE * 4));
          comm::st_relaxed_sys_u32(&f->op, comm::kOpReduceScatter);
          comm::st_release_sys(&f->seq, s_dmr);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) k_rs_finish_bf16_all(comm::DevChannel ch, int n_bands, int rq,
                                                            __nv_bfloat16* __restrict__ out, size_t ld_out,
                                                            uint32_t* __restrict__ rs_arr,
                                                            uint32_t* __restrict__ rs_consumed) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const uint32_t pl = (uint32_t)((size_t)rq * 64);  // 256 cols / 4 floats per thread = 64
  const size_t qoff = (size_t)ch.rank * (size_t)rq * 256 * 4;
  for (int bi = 0; bi < n_bands; ++bi) {
    const uint64_t s = s0 + (uint64_t)bi;
    comm::wait_all(ch, s);
    // wait_all publishes readiness itself only for multi-block consumer grids.
    if (gridDim.x == 1 && threadIdx.x == 0) comm::st_release_gpu(ch.ready, s);
    const int col0 = bi * 256;
    for (uint32_t j = t0; j < pl; j += stride) {
      const float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
      const int r = (int)(j >> 6), col = col0 + (int)((j & 63u) << 2);
      *reinterpret_cast<uint2*>(out + (size_t)r * ld_out + col) =
          make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (atomicAdd(rs_arr + bi, 1u) == gridDim.x - 1) st_rel_gpu_u32(rs_consumed, (uint32_t)(bi + 1));
    }
  }
  comm::finish_grid(ch, s0 + (uint64_t)(n_bands - 1));
}

// P3.3: 96x192x128 384-thread (2x6 warps) 2-stage cp.async MoE W1/W3 + exact SwiGLU + act_quant.
// 3x less xq traffic & 1.5x less W1/W3 traffic than 64x64 k_moe_up_p; 0-ULP bit-identical hq/hs.
__global__ void __launch_bounds__(1024) k_moe_prep_96(const int* __restrict__ off, int E, int4* __restrict__ tiles96,
                                                      int* __restrict__ ntiles96) {
  __shared__ int cnt[1024], ord[1024], base_t[1025], nact_s;
  const int tid = threadIdx.x;
  if (tid < E) cnt[tid] = off[tid + 1] - off[tid];
  if (tid == 0) nact_s = 0;
  __syncthreads();
  // Parallel O(E^2) rank sort (E <= 384): descending count, ascending expert id for ties (bit-exact order).
  if (tid < E && cnt[tid] > 0) {
    const int c = cnt[tid];
    int pos = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = cnt[j];
      if (cj > c || (cj == c && j < tid)) ++pos;
    }
    ord[pos] = tid;
    atomicAdd(&nact_s, 1);
  }
  __syncthreads();
  const int nact = nact_s;
  if (tid == 0) {
    int acc = 0;
    for (int i = 0; i < nact; ++i) {
      base_t[i] = acc;
      acc += (cnt[ord[i]] + 95) / 96;
    }
    base_t[nact] = acc;
    *ntiles96 = acc;
  }
  __syncthreads();
  if (tid < nact) {
    const int e = ord[tid], c = cnt[e], o0 = off[e];
    int dst = base_t[tid];
    for (int m0 = 0; m0 < c; m0 += 96) tiles96[dst++] = make_int4(e, o0 + m0, min(96, c - m0), c);
  }
}

constexpr int kUp96Smem = 73728 + 2 * 96 * 4 + 2 * 192 * 4 * 2 + 96 * 8 + 12 * 6 * 4 + 64 + 64;  // ~78.8 KiB <= 99 KiB

// P3.3: 96x192x128 512-thread Warp-Specialized (12 Consumer warps @ setmaxnreg 152 + 4 Producer warps @ setmaxnreg 48)
// 2-stage mbarrier pipeline, Native-L3 Rank-3 TMA for W1/W3, branchless A-held / B-streamed + e2m1x8_expand + mma_e4m3_e2m1_bid.
template <bool H, bool CS, bool TMA = false>
__global__ __launch_bounds__(512, 1) void k_moe_up_96x192(MoePArgs a, const int4* __restrict__ tiles96,
                                                          const int* __restrict__ ntiles96,
                                                          const __grid_constant__ CUtensorMap tmW1,
                                                          const __grid_constant__ CUtensorMap tmW3, int hq_perm) {
  constexpr int M_TILE = 96, KC = 128, NCH = kDimP / KC;  // 40 chunks of 128 K
  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* smA = dsm;                                            // [2][12288]
  uint4* smB1 = reinterpret_cast<uint4*>(dsm + 24576);           // [2][768]
  uint4* smB3 = reinterpret_cast<uint4*>(dsm + 49152);           // [2][768]
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dsm);     // [96][200]
  uint8_t* smS = dsm + 73728;                                    // [2][384]
  uint32_t* smS1 = reinterpret_cast<uint32_t*>(smS + 768);       // [2][192]
  uint32_t* smS3 = smS1 + 384;                                   // [2][192]
  int* stok = reinterpret_cast<int*>(smS3 + 384);                // [96]
  float* srw = reinterpret_cast<float*>(stok + 96);              // [96]
  uint32_t* sfl = reinterpret_cast<uint32_t*>(srw + 96);         // [12][6]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dsm + 73728 + 768 + 1536 * 2 + 768 + 288 + 16);  // [4]: full[2], empty[2]

  const int tid = threadIdx.x;
  const int tile_idx = blockIdx.y;
  if (tile_idx >= *ntiles96) return;
  const int4 te = tiles96[tile_idx];
  const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
  const int q = blockIdx.x;

  if (tid == 0) {
    mbar_init(&mbar[0], TMA ? 129u : 128u);  // full[0]
    mbar_init(&mbar[1], TMA ? 129u : 128u);  // full[1]
    mbar_init(&mbar[2], 384u);               // empty[0]
    mbar_init(&mbar[3], 384u);               // empty[1]
  }
  if (tid < M_TILE) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS) {
    if (tid < 72) {
      const int ng = tid / 6, f = tid % 6;
      const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
      sfl[tid] = __ldg((f < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + f % 3);
    }
  }
  __syncthreads();

  if (tid >= 384) {
    // ---- 4 Producer Warps (128 threads) @ 48 regs (48*128 + 152*384 = 64512 <= 65536) ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n");
    const int pt = tid - 384;
    const uint32_t smA0 = smem_addr(smA), smB10 = smem_addr(smB1), smB30 = smem_addr(smB3);
    const uint64_t pol_w = l2_policy((a.l2 & 1) && ecnt <= M_TILE);
    uint32_t empty_ph = 0u;
#pragma unroll 1
    for (int ch = 0; ch < NCH; ++ch) {
      const int st = ch & 1, p0 = ch * 2;
      if (ch >= 2) {
        mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
        empty_ph ^= (1u << st);
      }
      if constexpr (TMA) {
        if (pt == 0) {
          mbar_expect_tx(&mbar[st], 24576u);
          tma_load_3d(smB10 + st * 12288, &tmW1, smem_addr(&mbar[st]), 0, 4 * p0, e * 36 + q * 12);
          tma_load_3d(smB30 + st * 12288, &tmW3, smem_addr(&mbar[st]), 0, 4 * p0, e * 36 + q * 12);
        }
      }
      // 6 cp.async16/thread for smA (768/128 = 6)
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        const int u = pt + it * 128, r = u >> 3, c = u & 7;
        const int sw = r * KC + 32 * ((c >> 1) ^ (r & 3)) + 16 * (c & 1);
        cp_async16<false>(smA0 + st * 12288 + sw, a.xq + (size_t)stok[r] * kDimP + ch * KC + 16 * c, r < rows, 0);
      }
      if constexpr (!TMA) {
        // 6 cp.async16/thread for smB1 and smB3 (12 n16 x 2 u x 32 lanes = 768/128 = 6)
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int u = pt + it * 128;
          const int l = u & 31, uu = (u >> 5) & 1, ng = u >> 6;
          const int nq = q * 12 + ng;
          const size_t woff = (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + l) * 16 + (size_t)(p0 + uu) * 512;
          cp_async16<false>(smB10 + st * 12288 + u * 16, a.w.w1 + woff, true, 0);
          cp_async16<false>(smB30 + st * 12288 + u * 16, a.w.w3 + woff, true, 0);
        }
      }
      dsk::cp_async_commit();
      if (pt < M_TILE) {
        *reinterpret_cast<uint32_t*>(smS + st * 384 + pt * 4) =
            pt < rows ? *reinterpret_cast<const uint32_t*>(a.xs + (size_t)stok[pt] * kKB1P + ch * 4) : 0x7F7F7F7Fu;
      }
      for (int idx = pt; idx < 192; idx += 128) {
        const int ng = idx >> 4, uu = (idx >> 3) & 1, g8 = idx & 7;
        const int nq = q * 12 + ng, p = p0 + uu;
        uint32_t sw1, sw3;
        if constexpr (CS) {
          const uint32_t cbo = ((uint32_t)e * kT13P + nq) * kB13P;
          const uint32_t fl1 = sfl[ng * 6 + (p >> 5)];
          const uint32_t fl3 = sfl[ng * 6 + 3 + (p >> 5)];
          sw1 = ldg32_sel<H>(fl1, 1u << (p & 31), a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4,
                             a.w.c1.code + cbo + p, pol_w);
          sw3 = ldg32_sel<H>(fl3, 1u << (p & 31), a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4,
                             a.w.c3.code + cbo + p, pol_w);
          if (!(fl1 >> (p & 31) & 1u)) sw1 = ((sw1 >> g8) & 0x01010101u) + a.w.c1.base4;
          if (!(fl3 >> (p & 31) & 1u)) sw3 = ((sw3 >> g8) & 0x01010101u) + a.w.c3.base4;
        } else {
          sw1 = ldg32<H>(a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
          sw3 = ldg32<H>(a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
        }
        smS1[st * 192 + idx] = sw1;
        smS3[st * 192 + idx] = sw3;
      }
      dsk::cp_async_wait<0>();
      mbar_arrive(&mbar[st]);  // signal full[st]
    }
    return;
  }

  // ---- 12 Consumer Warps (384 threads) @ 152 regs ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6, nw = warp % 6;
  const int mt = min(3, max(0, (rows - mw * 48 + 15) >> 4));
  const bool warp_active = (mt > 0), warp_full = (mt == 3);

  float acc1[3][4][4], acc3[3][4][4];
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
        acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
      }
  }

  uint32_t full_ph = 0u;
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    const int st = ch & 1;
    mbar_wait(&mbar[st], (full_ph >> st) & 1u);
    full_ph ^= (1u << st);
    if (warp_active) {
      const uint8_t* A = smA + st * 12288;
      const uint8_t* S = smS + st * 384;
      const uint4* B1 = smB1 + st * 768;
      const uint4* B3 = smB3 + st * 768;
      const uint32_t* S1 = smS1 + st * 192;
      const uint32_t* S3 = smS3 + st * 192;
      const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 0 + g + 8 * (lane & 1)) * 4);
      const uint32_t sfa1 = (mt > 1) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 16 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      const uint32_t sfa2 = (mt > 2) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 32 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      auto run_unit = [&](auto u_tag, auto blk_tag) {
        constexpr int u = decltype(u_tag)::value;
        constexpr int blk = decltype(blk_tag)::value;
        constexpr uint16_t UNIT = (uint16_t)(2 * u + blk);
        constexpr uint16_t B_LO = (uint16_t)blk;
        constexpr uint16_t B_HI = (uint16_t)(2 + blk);
        const uint32_t* p1_0 = reinterpret_cast<const uint32_t*>(&B1[((2 * nw) * 2 + u) * 32 + lane]);
        const uint32_t* p3_0 = reinterpret_cast<const uint32_t*>(&B3[((2 * nw) * 2 + u) * 32 + lane]);
        const uint32_t* p1_1 = reinterpret_cast<const uint32_t*>(&B1[((2 * nw + 1) * 2 + u) * 32 + lane]);
        const uint32_t* p3_1 = reinterpret_cast<const uint32_t*>(&B3[((2 * nw + 1) * 2 + u) * 32 + lane]);
        const uint32_t sw1_0 = S1[((2 * nw) * 2 + u) * 8 + g], sw3_0 = S3[((2 * nw) * 2 + u) * 8 + g];
        const uint32_t sw1_1 = S1[((2 * nw + 1) * 2 + u) * 8 + g], sw3_1 = S3[((2 * nw + 1) * 2 + u) * 8 + g];
        if (warp_full) {
          uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
          {
            const int r0 = mw * 48 + 0 + g, off0 = 32 * (UNIT ^ (r0 & 3)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r0 * KC + off0);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r0 + 8) * KC + off0);
            a00 = lo.x; a01 = hi.x; a02 = lo.y; a03 = hi.y;
          }
          {
            const int r1 = mw * 48 + 16 + g, off1 = 32 * (UNIT ^ (r1 & 3)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r1 * KC + off1);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r1 + 8) * KC + off1);
            a10 = lo.x; a11 = hi.x; a12 = lo.y; a13 = hi.y;
          }
          {
            const int r2 = mw * 48 + 32 + g, off2 = 32 * (UNIT ^ (r2 & 3)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r2 * KC + off2);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r2 + 8) * KC + off2);
            a20 = lo.x; a21 = hi.x; a22 = lo.y; a23 = hi.y;
          }
          auto rb = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[3][4][4], int ni) {
            constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
            uint32_t b0, b1;
            e2m1x8_expand(word, b0, b1);
            mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb);
            mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb);
            mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb);
          };
          rb(std::integral_constant<uint16_t, B_LO>{}, p1_0[blk], sw1_0, acc1, 0);
          rb(std::integral_constant<uint16_t, B_LO>{}, p3_0[blk], sw3_0, acc3, 0);
          rb(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + blk], sw1_0, acc1, 1);
          rb(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + blk], sw3_0, acc3, 1);
          rb(std::integral_constant<uint16_t, B_LO>{}, p1_1[blk], sw1_1, acc1, 2);
          rb(std::integral_constant<uint16_t, B_LO>{}, p3_1[blk], sw3_1, acc3, 2);
          rb(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + blk], sw1_1, acc1, 3);
          rb(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + blk], sw3_1, acc3, 3);
        } else {
#pragma unroll
          for (int mi = 0; mi < 3; ++mi) {
            if (mi >= mt) break;
            const int r = mw * 48 + mi * 16 + g, off = 32 * (UNIT ^ (r & 3)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + off);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + off);
            const uint32_t a0 = lo.x, a1 = hi.x, a2 = lo.y, a3 = hi.y;
            const uint32_t sfa = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
            auto rb1 = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[4]) {
              constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
              uint32_t b0, b1;
              e2m1x8_expand(word, b0, b1);
              mma_e4m3_e2m1_bid<UNIT, BID_B>(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
            };
            rb1(std::integral_constant<uint16_t, B_LO>{}, p1_0[blk], sw1_0, acc1[mi][0]);
            rb1(std::integral_constant<uint16_t, B_LO>{}, p3_0[blk], sw3_0, acc3[mi][0]);
            rb1(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + blk], sw1_0, acc1[mi][1]);
            rb1(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + blk], sw3_0, acc3[mi][1]);
            rb1(std::integral_constant<uint16_t, B_LO>{}, p1_1[blk], sw1_1, acc1[mi][2]);
            rb1(std::integral_constant<uint16_t, B_LO>{}, p3_1[blk], sw3_1, acc3[mi][2]);
            rb1(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + blk], sw1_1, acc1[mi][3]);
            rb1(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + blk], sw3_1, acc3[mi][3]);
          }
        }
      };
      run_unit(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      run_unit(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
      run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    }
    mbar_arrive(&mbar[2 + st]);  // signal empty[st]
  }

  // Consumer-only barrier before reusing smA/smB as sH (producer has already exited!)
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= mt) break;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = mw * 48 + mi * 16 + g + 8 * hr;
          if (r >= rows) continue;
          const int col = nw * 32 + ni * 8 + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * 200 + col]) = pack_bf16x2(v[0], v[1]);
        }
    }
  }
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  for (int u = warp; u < rows * 6; u += 12) {
    const int r = u / 6, jb = u % 6;
    const float v = bf2f(sH[r * 200 + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    const int dst_lane = hq_perm ? ((((lane >> 3) | ((lane & 4) ? 4 : 0)) << 2) | (lane & 3)) : lane;
    a.hq[(size_t)(base + r) * kInterP + q * 192 + 32 * jb + dst_lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 6 + jb] = (uint8_t)ex;
  }
}

void launch_up_96x192(MoePArgs a, const MoePWs& b, int M, int E, bool h, bool cs, bool hq_perm, cudaStream_t st) {
  static int4* s_tiles96 = nullptr;
  static int* s_ntiles96 = nullptr;
  static size_t s_cap96 = 0;
  const size_t P = (size_t)M * kTopK, maxt96 = (size_t)E + P / 96 + 1;
  if (maxt96 > s_cap96) {
    if (s_tiles96) cudaFree(s_tiles96);
    if (s_ntiles96) cudaFree(s_ntiles96);
    CUDA_CHECK(cudaMalloc(&s_tiles96, maxt96 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles96, 4));
    s_cap96 = maxt96;
  }
  k_moe_prep_96<<<1, 1024, 0, st>>>(b.off, E, s_tiles96, s_ntiles96);
  CUDA_CHECK(cudaGetLastError());
  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW1{}, tmW3{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w1, E, 36, kP1P, 8u, 12u, tmW1) &&
                       get_l3_tmap(a.w.w3, E, 36, kP1P, 8u, 12u, tmW3);
  using K = void (*)(MoePArgs, const int4*, const int*, CUtensorMap, CUtensorMap, int);
  static const K ks[2][2][2] = {
      {{k_moe_up_96x192<false, false, false>, k_moe_up_96x192<false, true, false>},
       {k_moe_up_96x192<true, false, false>, k_moe_up_96x192<true, true, false>}},
      {{k_moe_up_96x192<false, false, true>, k_moe_up_96x192<false, true, true>},
       {k_moe_up_96x192<true, false, true>, k_moe_up_96x192<true, true, true>}},
  };
  K fn = ks[use_tma][h][cs];
  static bool smem_set[2][2][2] = {};
  if (!smem_set[use_tma][h][cs]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kUp96Smem));
    smem_set[use_tma][h][cs] = true;
  }
  fn<<<dim3(kInterP / 192, (unsigned)maxt96), 512, kUp96Smem, st>>>(a, s_tiles96, s_ntiles96, tmW1, tmW3,
                                                                   hq_perm ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void launch_down_p24a(MoePArgs a, const MoePWs& b, int M, int E, int B, bool h, bool cs, cudaStream_t st) {
  const int cb256_0 = a.cb0 / 2, ncb256 = a.ncb / 2;
  const int absB = B < 0 ? -B : B;
  if (absB > ncb256) B = B < 0 ? -ncb256 : ncb256;
  const int B_use = B < 0 ? -B : B;
  static int4* s_tiles128 = nullptr;
  static int* s_ntiles128 = nullptr;
  static uint32_t* s_work_ctr = nullptr;
  static size_t s_tiles_cap = 0;
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  if (B < 0 && maxt128 > s_tiles_cap) {
    if (s_tiles128) cudaFree(s_tiles128);
    if (s_ntiles128) cudaFree(s_ntiles128);
    if (s_work_ctr) cudaFree(s_work_ctr);
    CUDA_CHECK(cudaMalloc(&s_tiles128, maxt128 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles128, 4));
    CUDA_CHECK(cudaMalloc(&s_work_ctr, 4));
    s_tiles_cap = maxt128;
  }
  uint8_t* ptr = reinterpret_cast<uint8_t*>(b.dout);
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  float* band = B > 0 ? reinterpret_cast<float*>(take((size_t)M * B_use * 256 * 4)) : nullptr;
  uint32_t* tickets = B > 0 ? reinterpret_cast<uint32_t*>(take((size_t)M * B_use * 4)) : nullptr;
  int4* tiles128 = B > 0 ? reinterpret_cast<int4*>(take(maxt128 * 16)) : s_tiles128;
  int* ntiles128 = B > 0 ? reinterpret_cast<int*>(take(4)) : s_ntiles128;
  uint32_t* work_ctr = B > 0 ? reinterpret_cast<uint32_t*>(take(4)) : s_work_ctr;
  uint8_t* perm_slot = B > 0 ? take(P) : nullptr;

  if (B > 0) CUDA_CHECK(cudaMemsetAsync(tickets, 0, (size_t)M * B_use * 4, st));
  k_moe_prep_p24a<<<B > 0 ? (M + 255) / 256 : 1, 256, 0, st>>>(b.off, E, b.pos_srt, B > 0 ? M : 0, tiles128, ntiles128,
                                                               work_ctr, perm_slot);
  CUDA_CHECK(cudaGetLastError());

  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW2{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w2, E, 320, kP2P, 4u, 16u, tmW2);
  using K = void (*)(MoePArgs, const int4*, const int*, uint32_t*, const uint8_t*, float*, uint32_t*, int, int, int,
                     CUtensorMap, comm::DevChannel, uint32_t*, const uint32_t*, int, int);
  static const K ks[2][2][2] = {
      {{k_moe_down_p24a<false, false, false, false>, k_moe_down_p24a<false, true, false, false>},
       {k_moe_down_p24a<true, false, false, false>, k_moe_down_p24a<true, true, false, false>}},
      {{k_moe_down_p24a<false, false, false, true>, k_moe_down_p24a<false, true, false, true>},
       {k_moe_down_p24a<true, false, false, true>, k_moe_down_p24a<true, true, false, true>}},
  };
  K fn = ks[use_tma][h][cs];
  static bool smem_set[2][2][2] = {};
  if (!smem_set[use_tma][h][cs]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDownP24aSmem));
    smem_set[use_tma][h][cs] = true;
  }
  // Pin band in GB10's persisting L2 partition (capped at 13 MiB so >= 11 MiB stays for hq/w2!)
  static size_t max_persist = [] {
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0);
    size_t cap = std::min((size_t)v, (size_t)(13u << 20));
    if (cap > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap);
    return cap;
  }();
  const size_t band_bytes = (size_t)M * B_use * 256 * 4;
  cudaStreamAttrValue attr{};
  if (B > 0 && max_persist > 0) {
    attr.accessPolicyWindow.base_ptr = band;
    attr.accessPolicyWindow.num_bytes = band_bytes;
    attr.accessPolicyWindow.hitRatio =
        band_bytes <= max_persist ? 1.0f : (float)max_persist / (float)band_bytes;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
  fn<<<48, 512, kDownP24aSmem, st>>>(a, tiles128, ntiles128, work_ctr, perm_slot, band, tickets, cb256_0, ncb256, B,
                                     tmW2, comm::DevChannel{}, nullptr, nullptr, 0, 0);
  CUDA_CHECK(cudaGetLastError());
  if (B > 0 && max_persist > 0) {
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
}

void moe_shared_slice(const uint8_t* xq, const uint8_t* xs, int M_full, int M_slice, int row_off, int E,
                      const MoeWeights& w, void* ws, cudaStream_t st) {
  const MoePWs b = carve(ws, M_full, E);
  gemm_fp8_swiglu_p(xq + (size_t)row_off * kDimP, xs + (size_t)row_off * (kDimP / 32), M_slice, w.sh_w1, w.sh_s1,
                    w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, st);
  const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout + (size_t)row_off * kDimP, kDimP};
  gemm_fp8_p(b.shq, b.shs, M_slice, &sh2, 1, kInterP, st);
}

bool moe_down_p24a_dmr_can(const comm::DevChannel& ch, int M, int rq) {
  static const int pf_dmr =
      std::getenv("DSGB10_PF_W2_DMR") ? std::atoi(std::getenv("DSGB10_PF_W2_DMR")) : 1;
  static const int pf_up96 = std::getenv("DSGB10_PF_UP96") ? std::atoi(std::getenv("DSGB10_PF_UP96")) : 1;
  if (!pf_dmr || !pf_up96 || M < 2048 || moe_prefill_fuses(M)) return false;
  return (size_t)4 * rq * 256 * 4 <= ch.cap;
}

bool moe_down_p24a_dmr(const comm::DevChannel& ch, void* ws, int M, int E, int rq, const MoeWeights& w,
                       __nv_bfloat16* out, size_t ld_out, cudaStream_t st, cudaStream_t cs, int rs_blocks,
                       bool ab_remap, bool hq_perm) {
  static const int pf_dmr =
      std::getenv("DSGB10_PF_W2_DMR") ? std::atoi(std::getenv("DSGB10_PF_W2_DMR")) : 1;
  if (!pf_dmr || M < 2048 || moe_prefill_fuses(M)) return false;
  const size_t band_tx_bytes = (size_t)4 * rq * 256 * 4;
  if (band_tx_bytes > ch.cap) return false;

  const MoePWs b = carve(ws, M, E);
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  constexpr int kNBands = kDimP / 256;  // 20 bands of 256 cols
  uint8_t* ptr = reinterpret_cast<uint8_t*>(b.dout);
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  float* band = reinterpret_cast<float*>(take((size_t)M * 256 * 4));
  uint32_t* tickets = reinterpret_cast<uint32_t*>(take((size_t)M * 4));
  int4* tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  int* ntiles128 = reinterpret_cast<int*>(take(4));
  // Contiguous zeroed control block: [0]=work_ctr, [1..20]=band_done, [21..40]=rs_arr, [41]=rs_consumed
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(take((size_t)(2 + 2 * kNBands) * 4));
  uint32_t* work_ctr = ctrl;
  uint32_t* band_done = ctrl + 1;
  uint32_t* rs_arr = ctrl + 1 + kNBands;
  uint32_t* rs_consumed = ctrl + 1 + 2 * kNBands;
  uint8_t* perm_slot = take(P);
  if (off > P * kDimP * 2) return false;

  CUDA_CHECK(cudaMemsetAsync(tickets, 0, (size_t)M * 4, st));
  k_moe_prep_p24a<<<(M + 255) / 256, 256, 0, st>>>(b.off, E, b.pos_srt, M, tiles128, ntiles128, ctrl, perm_slot,
                                                   2 + 2 * kNBands);
  CUDA_CHECK(cudaGetLastError());

  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const bool h = (l2 & 1) != 0, cs_flag = w.c2.code != nullptr;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, 0, kColBlocks, l2, 0, kUpPrefetch};

  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW2{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w2, E, 320, kP2P, 4u, 16u, tmW2);
  using K = void (*)(MoePArgs, const int4*, const int*, uint32_t*, const uint8_t*, float*, uint32_t*, int, int, int,
                     CUtensorMap, comm::DevChannel, uint32_t*, const uint32_t*, int, int);
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_p24a<false, false, true, false, false>, k_moe_down_p24a<false, true, true, false, false>},
        {k_moe_down_p24a<true, false, true, false, false>, k_moe_down_p24a<true, true, true, false, false>}},
       {{k_moe_down_p24a<false, false, true, true, false>, k_moe_down_p24a<false, true, true, true, false>},
        {k_moe_down_p24a<true, false, true, true, false>, k_moe_down_p24a<true, true, true, true, false>}}},
      {{{k_moe_down_p24a<false, false, true, false, true>, k_moe_down_p24a<false, true, true, false, true>},
        {k_moe_down_p24a<true, false, true, false, true>, k_moe_down_p24a<true, true, true, false, true>}},
       {{k_moe_down_p24a<false, false, true, true, true>, k_moe_down_p24a<false, true, true, true, true>},
        {k_moe_down_p24a<true, false, true, true, true>, k_moe_down_p24a<true, true, true, true, true>}}},
  };
  K fn = ks[hq_perm][use_tma][h][cs_flag];
  static bool smem_set[2][2][2][2] = {};
  if (!smem_set[hq_perm][use_tma][h][cs_flag]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDownP24aSmem));
    smem_set[hq_perm][use_tma][h][cs_flag] = true;
  }

  static size_t max_persist = [] {
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0);
    size_t cap = std::min((size_t)v, (size_t)(13u << 20));
    if (cap > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap);
    return cap;
  }();
  const size_t band_bytes = (size_t)M * 256 * 4;
  cudaStreamAttrValue attr{};
  if (max_persist > 0) {
    attr.accessPolicyWindow.base_ptr = band;
    attr.accessPolicyWindow.num_bytes = band_bytes;
    attr.accessPolicyWindow.hitRatio =
        band_bytes <= max_persist ? 1.0f : (float)max_persist / (float)band_bytes;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  static thread_local cudaEvent_t ev_prep = nullptr, ev_done = nullptr;
  if (!ev_prep) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
  }
  const int rsb = std::getenv("DSGB10_PF_DMR_RSB") ? std::atoi(std::getenv("DSGB10_PF_DMR_RSB")) : 2;
  const int rsb_use = rsb < 1 ? 1 : rsb > 16 ? 16 : rsb;
  const int w2_ctas = std::max(16, 48 - rsb_use);

  // Sync cs after prep so ctrl (rs_arr, rs_consumed) is zeroed before k_rs_finish_bf16_all starts!
  CUDA_CHECK(cudaEventRecord(ev_prep, st));
  CUDA_CHECK(cudaStreamWaitEvent(cs, ev_prep, 0));
  k_rs_finish_bf16_all<<<rsb_use, 256, 0, cs>>>(ch, kNBands, rq, out, ld_out, rs_arr, rs_consumed);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev_done, cs));

  // ONE single persistent W2 kernel across all 20 bands (zero inter-band grid barriers!)
  fn<<<w2_ctas, 512, kDownP24aSmem, st>>>(a, tiles128, ntiles128, work_ctr, perm_slot, band, tickets, 0, kNBands, 1,
                                          tmW2, ch, band_done, rs_consumed, rq, ab_remap ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());

  if (max_persist > 0) {
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
  CUDA_CHECK(cudaStreamWaitEvent(st, ev_done, 0));
  return true;
}

void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  if (M < 1 || E < kTopK || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
    const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
    gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused)
      launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  static const int pf_up96 = std::getenv("DSGB10_PF_UP96") ? std::atoi(std::getenv("DSGB10_PF_UP96")) : 1;
  if (cfg.phases & 4) {
    if (pf_up96 && M >= 2048)
      launch_up_96x192(a, b, M, E, h, cs13, cfg.hq_perm, st);
    else
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                      : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  static const int pf_w2_p24a =
      std::getenv("DSGB10_PF_W2_P24A") ? std::atoi(std::getenv("DSGB10_PF_W2_P24A")) : 0;
  const bool use_p24a = pf_w2_p24a != 0 && !fused && (cfg.phases & 8) &&
                        (a.cb0 % 2 == 0) && (a.ncb % 2 == 0) && M >= 1024;
  if (use_p24a && (pf_w2_p24a < 0 || (cfg.phases & 16))) {
    launch_down_p24a(a, b, M, E, pf_w2_p24a, h, cs2, st);
    if (pf_w2_p24a > 0) return;
    if (cfg.phases & 16)
      launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
    return;
  }
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
    static const int pf_smg = std::getenv("DSGB10_PF_SMG") ? std::atoi(std::getenv("DSGB10_PF_SMG")) : 10;
    const int G = g_tune.dgrp >= 0 ? g_tune.dgrp
                  : fused          ? (pf_sm && M <= 256 ? pf_smg : kDownGroupF)
                  : g_tune.down_m > 0 && M >= g_tune.down_m ? 10
                                                            : kDownGroup;
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, cs2, st);
    else if (fused)
      launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                     : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                 dim3(maxt, ncb), dim3(128), 0, st, true, a);
    else
      launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                     : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                 dim3(ncb, maxt), dim3(128), 0, st, true, a);
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
}

}  // namespace dsk
