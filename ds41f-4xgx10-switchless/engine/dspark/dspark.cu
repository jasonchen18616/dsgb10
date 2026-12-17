// DSpark draft module: kernels and host side (dspark.h, README.md).
#include <cstdio>
#include <cstdlib>
#include "dspark/dspark.h"

#include <string>
#include <type_traits>

#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"
#include "dspark/cf_gumbel_weights.h"
#include "weights/loader.h"

namespace dspark {
namespace {

using attn::bf2f;
using attn::f2bf;
using attn::launch;
using attn::pdl_trigger;
using attn::pdl_wait;

constexpr float kEps = 1e-20f;       // rms_norm_eps
constexpr float kRouteScale = 1.5f;  // route_scale
constexpr int kHcChunks = 40;        // hc_chunks(0, 20480): each rank's 10, gathered in rank order
constexpr int kChunkBytes = 10 * kDraft * 25 * 4;
constexpr int kSplits = 3;           // sparse_attn CTAs per row: the window's 3 blocks of 64 keys
constexpr int kMarkovCtas = kVocabRank / 64;  // 505 CTAs x 8 warps x 8 rows
constexpr int kStreamBytes = kDraft * kHc * kDim * 2;
constexpr int kTopKPad = dsk::kTopK;  // dsk::moe's picks per row

// blk7: the block rows of draft() (g_nd1) and of the batch passes (g_ndb) in device memory, set once by the
// first Draft (nd_init) and read by the kernels below
__device__ int g_nd1 = kDraftModel, g_ndb = kDraftModel;
__global__ void nd_set_kernel(int a, int b) { g_nd1 = a, g_ndb = b; }
__global__ void nd_get_kernel(int* o) { o[0] = g_nd1, o[1] = g_ndb; }
__global__ void nd_set1_kernel(int a) { g_nd1 = a; }  // DSGB10_DRAFT_DYN: first in each body of the step's draft switch
int nd_env(const char* name) {
  const char* e = getenv(name);
  if (!e || !*e) return kDraftModel;
  const int v = atoi(e);
  if (v < 3 || v > kDraft) die("%s=%s: 3..%d", name, e, kDraft);
  return v;
}
int head4_max_r() {
  static const int v = getenv("DSGB10_HEAD4_MAX_R") ? atoi(getenv("DSGB10_HEAD4_MAX_R")) : 32;
  return v;
}
void draft_mt_cfg(int& qb_mt, int& ob_mt) {
  static const std::pair<int, int> mt = [] {
    int a = 2, b = 2;
    if (const char* e = getenv("DSGB10_DRAFT_MT"); e && *e) {
      if (std::sscanf(e, "%d,%d", &a, &b) != 2 || (a != 1 && a != 2) || (b != 1 && b != 2))
        die("DSGB10_DRAFT_MT=%s (expected 1|2,1|2)", e);
    }
    return std::make_pair(a, b);
  }();
  qb_mt = mt.first, ob_mt = mt.second;
}

__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }
const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }

__device__ __forceinline__ bool better(float v, int id, float bv, int bid) { return v > bv || (v == bv && id < bid); }

// couple: the sampler's noise (model/sample.cu: mix64, unit and the two constants must stay the same there and here)
__device__ __forceinline__ uint64_t nz_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float nz_gumbel(uint64_t seed, int pos, int id) {
  const uint64_t base = nz_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = nz_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float x = fminf(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-x));
}

// ---- kernels ------------------------------------------------------------------------------------------------

// torch's bf16 mean over the 4 copies: an fp32 sum in copy order, times 1/4, rounded. Block (c, r): 256 columns.
__global__ void __launch_bounds__(256) main_hidden_kernel(const uint16_t* x, int slot, uint16_t* mh) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, k = blockIdx.x * 256 + threadIdx.x;
  const uint16_t* p = x + (size_t)r * kHc * kDim + k;
  const float s = __fadd_rn(__fadd_rn(__fadd_rn(bf2f(p[0]), bf2f(p[kDim])), bf2f(p[2 * kDim])), bf2f(p[3 * kDim]));
  mh[(size_t)r * kMainK + slot * kDim + k] = f2bf(__fmul_rn(s, 0.25f));
}

// accept, kernel 1: act_quant of main_hidden's rows [0, count) for main_proj (later rows: zeros), and the anchor
// start = pos0 + count - 1. Block (c, r): 256 columns of row r; a warp is one scale block of 32.
// row0 (device, may be null): the rows start at main_hidden's row *row0 (a batch step's entry; docs/batching.md B3).
__global__ void __launch_bounds__(256) accept_prep_kernel(const uint16_t* mh, const int* count, const int* pos0,
                                                          const int* row0, uint8_t* hq, uint8_t* hs, int* start) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count, off = row0 ? *row0 : 0;
  if (r == 0 && c == 0) *start = *pos0 + n - 1;
  const float v = r < n ? bf2f(mh[(size_t)(r + off) * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// accept_batch, kernel 1: quantizes up to max_rows compacted rows mh[src_rows[r]] (r < *count, else 0) into hq/hs.
__global__ void __launch_bounds__(256) accept_batch_prep_kernel(const uint16_t* mh, const int* src_rows,
                                                                const int* count, uint8_t* hq, uint8_t* hs) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count;
  const float v = r < n ? bf2f(mh[(size_t)src_rows[r] * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// draft, kernel 1: the block's input stream (row 0 the token at start + 1, rows 1-4 the noise token; each embedded
// and copied 4 times), the rows' positions start + 1 .. start + 5 and window bounds, the identity pre-mix, ids[0].
// Block j: row j.
__global__ void __launch_bounds__(kDim / 8) draft_prep_kernel(const int* token, const int* start,
                                                              const uint16_t* embed, uint16_t* x, int* pos, int* lo,
                                                              int* hi, float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, t = threadIdx.x;
  const int id = j == 0 ? *token : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)j * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[j * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = *start;
    pos[j] = p + 1 + j;
    lo[j] = max(0, p - (attn::kWindow - 1));
    hi[j] = p + g_nd1;
    if (j == 0) ids[0] = id;
  }
}

// draft_batch, kernel 1 (B3 phase 2a): draft_prep_kernel over a pass's rows. Block (j, q) is row kDraft q + j,
// entry ent[q]'s: its token (j = 0, tok[ent * tok_stride]) or the noise token, embedded and copied 4 times; its
// positions and window bounds from its own anchor start[ent]; the identity pre-mix; ids[8 ent] its token.
__global__ void __launch_bounds__(kDim / 8) draft_prep_batch_kernel(const int* ent, const int* tok, int tok_stride,
                                                                    const int* start, const uint16_t* embed,
                                                                    uint16_t* x, int* pos, int* lo, int* hi,
                                                                    float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, r = q * g_ndb + j, t = threadIdx.x;
  const int e = ent[q];
  const int id = j == 0 ? tok[e * tok_stride] : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = start[e];
    pos[r] = p + 1 + j;
    lo[r] = max(0, p - (attn::kWindow - 1));
    hi[r] = p + g_ndb;
    if (j == 0) ids[8 * e] = id;
  }
}

// The DSpark router (model.py Gate with 128 experts, top-3): scores sqrt(softplus(l)), top-3 of scores + bias in
// descending order (ties: the lower id), weights = score / (sum + 1e-20) * 1.5 with torch's order for a sum of
// three, (p0 + p2) + p1. dsk::moe takes 6 picks per row: picks 4-6 repeat 1-3 with the same weights (moe() builds
// each row's set of experts, so a repeat changes nothing). A warp per row. BATCH (draft_batch): a block per
// entry, block q's warps rows kDraft q .., the same arithmetic per row.
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) router3_kernel(const float* logits, const float* bias, int* idx,
                                                              float* wts, bool zdup) {
  pdl_trigger();
  const int r = (BATCH ? blockIdx.x * g_ndb : 0) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  float sc[4], key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float l = logits[r * kExperts + lane + 32 * j];
    sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    key[j] = sc[j] + b[j];
  }
  float picked[kTopK];
  int ids[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (key[j] > bv) bv = key[j], bj = j;
    int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (better(ov, oe, bv, be)) bv = ov, be = oe;
    }
    ids[k] = be;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[2]), picked[1]), 1e-20f);
  if (lane < kTopKPad) {
    const int k = lane % kTopK;
    idx[r * kTopKPad + lane] = ids[k];
    // zdup (the wide pass's moe_prefill counts every pick): the repeats weigh 0, adding +0 to each row's sum
    wts[r * kTopKPad + lane] = zdup && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(picked[k], sum), kRouteScale);
  }
}

// Step j of the Markov chain on this rank's vocab slice: the Markov embedding e of the step's token (ids[0] for
// j = 0, else the gathered argmax of step j - 1; forced[j] when given), bias = head slice . e (fp32), dl[j] =
// logits[j] + bias, and dl[j]'s argmax (ties: the lowest id). A warp per L2 row group of 8 rows: lane l holds 8
// values of row l/4 per 512-byte chunk; the last CTA to finish reduces the CTAs' candidates into cand[j].
// F8: the Markov head as markov_fp8() lays it out (mhead e4m3, mscale its 32x32 blocks' ue8m0), the same values
// per lane: each decoded to fp32 times its block's scale (exact) and multiplied in the same order, so the bias
// is sim_fp8_l2's bit for bit.
// BATCH (draft_batch): grid (CTAs, entries); entry q = blockIdx.y works on its own row kDraft q + j of logits, dl
// and emb, its ids (ids + 8 ent[q]), column q of the pass's candidates [j][4] (gcand, cand), its own CTA
// candidates and counter: the chain of each entry as alone, in the same order. Without BATCH every offset is
// zero and the kernel is the one-session one.
__device__ __forceinline__ Cand2 merge_cand2(Cand2 a, Cand2 b) {
  if (better(b.v1, b.id1, a.v1, a.id1)) {
    Cand2 t = a;
    a = b;
    b = t;
  }
  if (b.id1 != a.id1 && better(b.v1, b.id1, a.v2, a.id2)) {
    a.v2 = b.v1;
    a.id2 = b.id1;
  }
  if (b.id2 != a.id1 && better(b.v2, b.id2, a.v2, a.id2)) {
    a.v2 = b.v2;
    a.id2 = b.id2;
  }
  return a;
}
__device__ __forceinline__ Cand2 shfl_xor_cand2(Cand2 a, int o) {
  Cand2 b;
  b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
  b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
  b.id1 = __shfl_xor_sync(0xffffffffu, a.id1, o);
  b.id2 = __shfl_xor_sync(0xffffffffu, a.id2, o);
  return b;
}
__device__ __forceinline__ int pick_top2(const Cand2& gc, const NoiseSamp* nz, int en, int pos, Top2Cfg cfg) {
  // A non-finite draft shard may leave an argmax sentinel. The target still verifies this
  // proposal; never index the next draft embedding with an invalid id.
  if (gc.id1 < 0 || gc.id1 >= kVocab) return 0;
  if (!cfg.on || !nz || gc.id2 >= kVocab || gc.id2 < 0) return gc.id1;
  const NoiseSamp sp = nz[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || !(sp.top_k & kNoiseGumbel)) return gc.id1;
  const float d = gc.v1 - gc.v2;
  const bool p10 = sp.top_p >= 1.f;
  const float dmax = p10 ? cfg.dmax_p10 : cfg.dmax_p95;
  if (!(d < dmax)) return gc.id1;
  const float a = p10 ? cfg.a_p10 : cfg.a_p95;
  const float b = p10 ? cfg.b_p10 : cfg.b_p95;
  const float g1 = nz_gumbel(sp.seed, pos, gc.id1);
  const float g2 = nz_gumbel(sp.seed, pos, gc.id2);
  return (g2 - g1) > (a * d + b) / sp.temperature ? gc.id2 : gc.id1;
}
__device__ __forceinline__ int pick_top8(const Cand2* raw4, const Cand2& gc, const NoiseSamp* nz, int en, int pos,
                                         Top2Cfg cfg) {
  if (!raw4) return pick_top2(gc, nz, en, pos, cfg);
  if (gc.id1 < 0 || gc.id1 >= kVocab) return 0;
  if (!cfg.on || !nz || gc.id2 >= kVocab || gc.id2 < 0) return gc.id1;
  const NoiseSamp sp = nz[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || !(sp.top_k & kNoiseGumbel)) return gc.id1;
  const float d2 = gc.v1 - gc.v2;
  const bool p10 = sp.top_p >= 1.f;
  const float dmax = p10 ? cfg.dmax_p10 : cfg.dmax_p95;
  if (!(d2 < dmax)) return gc.id1;
  const float a = p10 ? cfg.a_p10 : cfg.a_p95;
  const float b = p10 ? cfg.b_p10 : cfg.b_p95;
  const float invT = 1.f / sp.temperature;
  const float g0 = nz_gumbel(sp.seed, pos, gc.id1);
  int best_id = gc.id1;
  float best_margin = b * invT;
#pragma unroll
  for (int k = 0; k < kRanks; ++k) {
    const Cand2 r = raw4[k];
    const float vs[2] = {r.v1, r.v2};
    const int ids[2] = {r.id1, r.id2};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int cid = ids[i];
      if (cid == gc.id1 || cid < 0 || cid >= kVocab) continue;
      const float d = gc.v1 - vs[i];
      if (!(d < dmax)) continue;
      const float m = (nz_gumbel(sp.seed, pos, cid) - g0) - (a * d) * invT;
      if (m > best_margin || (m == best_margin && best_id != gc.id1 && cid < best_id)) {
        best_margin = m;
        best_id = cid;
      }
    }
  }
  return best_id;
}

template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256) markov_kernel(int j, const int* ids, const Cand2* gcand, const Cand2* graw4,
                                                     const int* forced, const uint16_t* membed, const uint8_t* mhead,
                                                     const uint8_t* mscale, const float* logits, float* dl,
                                                     float* bias_out, uint16_t* emb, Cand2* cta, Cand2* cand,
                                                     unsigned* counter, int vbase, const int* ent,
                                                     const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                     const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float e[kMarkov];
  __shared__ Cand2 red[8];
  __shared__ int s_tok;
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const int q = BATCH ? blockIdx.y : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int en = BATCH ? ent[q] : 0;  // couple: the entry (its sampling, its anchor)
  if constexpr (BATCH) {
    ids += 8 * ent[q];
    cta += q * kMarkovCtas;
    counter += q;
  }
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 4096 + kc * 512 + lane * 16));
  }
  pdl_wait();
  if (threadIdx.x == 0) {
    const int idx_prev = (j - 1) * cs + q;
    s_tok = forced ? forced[j]
                   : j == 0 ? ids[0]
                            : pick_top8(graw4 ? graw4 + idx_prev * kRanks : nullptr, gcand[idx_prev], t2_nz, en,
                                        start ? start[en] + j : 0, t2);
  }
  __syncthreads();
  const int tok = s_tok;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
  const bool owner = (lane & 3) == 0;
  if (owner) {
    dl[(size_t)jr * kVocabRank + row] = v;
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  const int id = vbase + row;
  if (nz) {  // couple: a sampled entry on the Gumbel path picks by its own noise (the lanes that reach the reduction)
    const NoiseSamp sp = nz[en];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
      v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
  }
  Cand2 cur = owner ? Cand2{v, -INFINITY, id, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
  if (lane == 0) red[warp] = cur;
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand2 b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&cta[i]));
    b = merge_cand2(b, Cand2{__uint_as_float(cw.x), __uint_as_float(cw.y), (int)cw.z, (int)cw.w});
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_xor_cand2(b, o));
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cand[j * cs + q] = b;
    *counter = 0;
  }
}

// Register-shared multi-entry FP8 Markov step: loads mhead ONCE per warp and processes all n_ents entries (n_ents <= MAX_Q)
// simultaneously in registers, bit-identical per entry to markov_kernel<true, true>.
template <int MAX_Q>
__global__ void __launch_bounds__(256) markov_batch_kernel(int j, int n_ents, const int* ids, const Cand2* gcand,
                                                           const Cand2* graw4, const uint16_t* membed,
                                                           const uint8_t* mhead, const uint8_t* mscale,
                                                           const float* logits, float* dl, uint16_t* emb, Cand2* cta,
                                                           Cand2* cand, unsigned* counter, int vbase, const int* ent,
                                                           const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                           const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float e[MAX_Q][kMarkov];
  __shared__ Cand2 red[8];
  __shared__ int s_tok[MAX_Q];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  if (threadIdx.x < n_ents) {
    const int q = threadIdx.x, en = ent[q], idx_prev = (j - 1) * kCandStride + q;
    s_tok[q] = j == 0 ? ids[8 * en]
                      : pick_top8(graw4 ? graw4 + idx_prev * kRanks : nullptr, gcand[idx_prev], t2_nz, en,
                                  start[en] + j, t2);
  }
  __syncthreads();
  for (int q = 0; q < n_ents; ++q) {
    const int tok = s_tok[q];
    if (threadIdx.x < kMarkov / 2) {
      const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
      e[q][2 * threadIdx.x] = bf2f(v & 0xFFFF);
      e[q][2 * threadIdx.x + 1] = bf2f(v >> 16);
      if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[threadIdx.x] = v;
    }
  }
  __syncthreads();
  float acc[MAX_Q];
#pragma unroll
  for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      wf[i] = __fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc);
    for (int q = 0; q < n_ents; ++q) {
      const float* eq = &e[q][kc * 32 + e0];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[q] = fmaf(wf[i], eq[i], acc[q]);
    }
  }
  const int row = g * 8 + (lane >> 2);
  const int id0 = vbase + row;
  const bool owner = (lane & 3) == 0;
  for (int q = 0; q < n_ents; ++q) {
    float a = acc[q];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    const int jr = q * g_ndb + j;
    float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], a);
    if (owner) dl[(size_t)jr * kVocabRank + row] = v;
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
        v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id0);
    }
    Cand2 cur = owner ? Cand2{v, -INFINITY, id0, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
    if (lane == 0) red[warp] = cur;
    __syncthreads();
    if (threadIdx.x == 0) {
      Cand2 b = red[0];
      for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
      cta[q * kMarkovCtas + blockIdx.x] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int q = 0; q < n_ents; ++q) {
    const Cand2* qcta = cta + q * kMarkovCtas;
    Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
    for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
      const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&qcta[i]));
      b = merge_cand2(b, Cand2{__uint_as_float(cw.x), __uint_as_float(cw.y), (int)cw.z, (int)cw.w});
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_xor_cand2(b, o));
    if (lane == 0) red[warp] = b;
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
      cand[j * kCandStride + q] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *counter = 0;
}

// Compile-time fixed-Q multi-entry FP8 Markov step (Q = 2, 3, 4): eliminates dynamic acc[q] local-memory
// spills (STACK:0 vs 48 B / 70 LDL+STL) while preserving bit-identical per-entry arithmetic.
template <int Q>
__global__ void __launch_bounds__(256) markov_batch_fixed(int j, const int* ids, const Cand2* gcand,
                                                          const Cand2* graw4, const uint16_t* membed,
                                                          const uint8_t* mhead, const uint8_t* mscale,
                                                          const float* logits, float* dl, uint16_t* emb, Cand2* cta,
                                                          Cand2* cand, unsigned* counter, int vbase, const int* ent,
                                                          const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                          const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float e[Q][kMarkov];
  __shared__ Cand2 red[8];
  __shared__ int s_tok[Q];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  if (threadIdx.x < Q) {
    const int q = threadIdx.x, en = ent[q], idx_prev = (j - 1) * kCandStride + q;
    s_tok[q] = j == 0 ? ids[8 * en]
                      : pick_top8(graw4 ? graw4 + idx_prev * kRanks : nullptr, gcand[idx_prev], t2_nz, en,
                                  start[en] + j, t2);
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int tok = s_tok[q];
    if (threadIdx.x < kMarkov / 2) {
      const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
      e[q][2 * threadIdx.x] = bf2f(v & 0xFFFF);
      e[q][2 * threadIdx.x + 1] = bf2f(v >> 16);
      if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[threadIdx.x] = v;
    }
  }
  __syncthreads();
  float acc[Q];
#pragma unroll
  for (int q = 0; q < Q; ++q) acc[q] = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      wf[i] = __fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc);
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float* eq = &e[q][kc * 32 + e0];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[q] = fmaf(wf[i], eq[i], acc[q]);
    }
  }
  const int row = g * 8 + (lane >> 2);
  const int id0 = vbase + row;
  const bool owner = (lane & 3) == 0;
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    float a = acc[q];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    const int jr = q * g_ndb + j;
    float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], a);
    if (owner) dl[(size_t)jr * kVocabRank + row] = v;
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
        v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id0);
    }
    Cand2 cur = owner ? Cand2{v, -INFINITY, id0, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
    if (lane == 0) red[warp] = cur;
    __syncthreads();
    if (threadIdx.x == 0) {
      Cand2 b = red[0];
      for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
      cta[q * kMarkovCtas + blockIdx.x] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const Cand2* qcta = cta + q * kMarkovCtas;
    Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
    for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
      const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&qcta[i]));
      b = merge_cand2(b, Cand2{__uint_as_float(cw.x), __uint_as_float(cw.y), (int)cw.z, (int)cw.w});
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_xor_cand2(b, o));
    if (lane == 0) red[warp] = b;
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
      cand[j * kCandStride + q] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *counter = 0;
}

// ---- Phase 3A: 16-byte MarkovPacket fused top-2 + local sumexp (zero dl write, zero cf_scan, zero trailing gather) ----
__device__ __forceinline__ uint32_t pack_pkt_ids(int lid1, int lid2) {
  const uint32_t v1 = (lid1 >= 0 && lid1 < kVocabRank) ? ((1u << 30) | (uint32_t)lid1) : 0u;
  const uint32_t v2 = (lid2 >= 0 && lid2 < kVocabRank) ? ((1u << 31) | ((uint32_t)lid2 << 15)) : 0u;
  return v1 | v2;
}
__device__ __forceinline__ int pkt_id1(uint32_t pk) { return (pk & (1u << 30)) ? (int)(pk & 0x7FFFu) : (1 << 30); }
__device__ __forceinline__ int pkt_id2(uint32_t pk) { return (pk & (1u << 31)) ? (int)((pk >> 15) & 0x7FFFu) : (1 << 30); }

__device__ __forceinline__ MarkovPkt merge_pkt(MarkovPkt a, MarkovPkt b) {
  const float nm = fmaxf(a.v1, b.v1);
  const float sa = (a.v1 > -INFINITY) ? (a.sumexp * expf(a.v1 - nm)) : 0.f;
  const float sb = (b.v1 > -INFINITY) ? (b.sumexp * expf(b.v1 - nm)) : 0.f;
  const float se = sa + sb;
  int ai1 = pkt_id1(a.packed), ai2 = pkt_id2(a.packed);
  int bi1 = pkt_id1(b.packed), bi2 = pkt_id2(b.packed);
  float av1 = a.v1, av2 = a.v2, bv1 = b.v1, bv2 = b.v2;
  if (better(bv1, bi1, av1, ai1)) {
    float tv1 = av1, tv2 = av2; int ti1 = ai1, ti2 = ai2;
    av1 = bv1, av2 = bv2, ai1 = bi1, ai2 = bi2;
    bv1 = tv1, bv2 = tv2, bi1 = ti1, bi2 = ti2;
  }
  if (bi1 != ai1 && better(bv1, bi1, av2, ai2)) av2 = bv1, ai2 = bi1;
  if (bi2 != ai1 && better(bv2, bi2, av2, ai2)) av2 = bv2, ai2 = bi2;
  return MarkovPkt{av1, av2, se, pack_pkt_ids(ai1, ai2)};
}
__device__ __forceinline__ MarkovPkt shfl_xor_pkt(MarkovPkt a, int o) {
  MarkovPkt b;
  b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
  b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
  b.sumexp = __shfl_xor_sync(0xffffffffu, a.sumexp, o);
  b.packed = __shfl_xor_sync(0xffffffffu, a.packed, o);
  return b;
}

// C=1 fused FP8 Markov step producing 16-byte MarkovPkt (top-2 + local sumexp) without writing dl[].
__global__ void __launch_bounds__(256) markov_pkt_kernel(int j, const int* ids, const Cand2* gcand, const int* forced,
                                                         const uint16_t* membed, const uint8_t* mhead,
                                                         const uint8_t* mscale, const float* logits, uint16_t* emb,
                                                         MarkovPkt* cta, MarkovPkt* pkt_out, unsigned* counter,
                                                         const int* start, const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float e[kMarkov];
  __shared__ MarkovPkt red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int tok = forced ? forced[j]
                         : j == 0 ? ids[0]
                                  : pick_top2(gcand[j - 1], t2_nz, 0, start ? start[0] + j : 0, t2);
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + j * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  const float v = __fadd_rn(logits[(size_t)j * kVocabRank + row], acc);
  const bool owner = (lane & 3) == 0;
  Cand2 cur = owner ? Cand2{v, -INFINITY, row, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
  const float wmax = __shfl_sync(0xffffffffu, cur.v1, 0);
  float se = (owner && wmax > -INFINITY) ? expf(v - wmax) : 0.f;
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
  if (lane == 0) red[warp] = MarkovPkt{cur.v1, cur.v2, se, pack_pkt_ids(cur.id1, cur.id2)};
  __syncthreads();
  if (threadIdx.x == 0) {
    MarkovPkt b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  MarkovPkt b{-INFINITY, -INFINITY, 0.f, 0u};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&cta[i]));
    b = merge_pkt(b, MarkovPkt{__uint_as_float(cw.x), __uint_as_float(cw.y), __uint_as_float(cw.z), cw.w});
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) b = merge_pkt(b, shfl_xor_pkt(b, o));
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
    pkt_out[j] = b;
    *counter = 0;
  }
}

// Fixed-Q batched fused FP8 Markov step (Q = 1..4): STACK:0, zero bdl[] write, emits MarkovPkt (top-2 + local sumexp).
template <int Q>
__global__ void __launch_bounds__(256) markov_batch_pkt_fixed(int j, const int* ids, const Cand2* gcand,
                                                              const uint16_t* membed, const uint8_t* mhead,
                                                              const uint8_t* mscale, const float* logits, uint16_t* emb,
                                                              MarkovPkt* cta, MarkovPkt* pkt_out, unsigned* counter,
                                                              const int* ent, const int* start, const NoiseSamp* t2_nz,
                                                              Top2Cfg t2) {
  __shared__ float e[Q][kMarkov];
  __shared__ MarkovPkt red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int en = ent[q];
    const int tok =
        j == 0 ? ids[8 * en] : pick_top2(gcand[(j - 1) * kCandStride + q], t2_nz, en, start[en] + j, t2);
    if (threadIdx.x < kMarkov / 2) {
      const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
      e[q][2 * threadIdx.x] = bf2f(v & 0xFFFF);
      e[q][2 * threadIdx.x + 1] = bf2f(v >> 16);
      if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[threadIdx.x] = v;
    }
  }
  __syncthreads();
  float acc[Q];
#pragma unroll
  for (int q = 0; q < Q; ++q) acc[q] = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      wf[i] = __fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc);
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float* eq = &e[q][kc * 32 + e0];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[q] = fmaf(wf[i], eq[i], acc[q]);
    }
  }
  const int row = g * 8 + (lane >> 2);
  const bool owner = (lane & 3) == 0;
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    float a = acc[q];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    const int jr = q * g_ndb + j;
    const float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], a);
    Cand2 cur = owner ? Cand2{v, -INFINITY, row, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
    const float wmax = __shfl_sync(0xffffffffu, cur.v1, 0);
    float se = (owner && wmax > -INFINITY) ? expf(v - wmax) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
    if (lane == 0) red[warp] = MarkovPkt{cur.v1, cur.v2, se, pack_pkt_ids(cur.id1, cur.id2)};
    __syncthreads();
    if (threadIdx.x == 0) {
      MarkovPkt b = red[0];
      for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
      cta[q * kMarkovCtas + blockIdx.x] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const MarkovPkt* qcta = cta + q * kMarkovCtas;
    MarkovPkt b{-INFINITY, -INFINITY, 0.f, 0u};
    for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
      const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&qcta[i]));
      b = merge_pkt(b, MarkovPkt{__uint_as_float(cw.x), __uint_as_float(cw.y), __uint_as_float(cw.z), cw.w});
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) b = merge_pkt(b, shfl_xor_pkt(b, o));
    if (lane == 0) red[warp] = b;
    __syncthreads();
    if (threadIdx.x == 0) {
      b = red[0];
      for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
      pkt_out[j * kCandStride + q] = b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *counter = 0;
}

// The confidence head: conf[j] = [x_j, e_j] . w in fp32 (x_j the head's input before its norm, e_j the Markov
// embedding of ids[j]); survival[j] = prod_{k <= j} sigmoid(conf[k]) at conf + 8; ids[1..5] = the drafts. A warp
// per row. BATCH (draft_batch): a block per entry, block q over rows kDraft q .. of hx and emb, column q of the
// candidates [j][4], into entry ent[q]'s ids (ids + 8 ent[q]) and conf (conf + 16 ent[q]).
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_kernel(const uint16_t* hx, const uint16_t* emb,
                                                           const uint16_t* w, const Cand2* gcand, const Cand2* graw4,
                                                           int* ids, float* conf, const int* ent, const NoiseSamp* nz,
                                                           float ca, float cb, const int* start, const NoiseSamp* t2_nz,
                                                           Top2Cfg t2) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    const int e = ent[q];
    ids += 8 * e;
    conf += 16 * e;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    const int idx_j = j * cs + q;
    ids[1 + j] = pick_top8(graw4 ? graw4 + idx_j * kRanks : nullptr, gcand[idx_j], t2_nz, en,
                           start ? start[en] + 1 + j : 0, t2);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    // couple (DSGB10_GCOUPLE_CFB): a coupled entry's survival from A c + B (conf[] keeps the head's logit)
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[en];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    for (int i = 0; i < nd; ++i) {
      p *= 1.f / (1.f + expf(-(cpl ? __fmaf_rn(ca, c[i], cb) : c[i])));
      conf[8 + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[8 + i] = 0.f;
  }
}

// ---- EXPERIMENT, bench only: the probe (Draft::probe; docs/engine.md, "Draft trees") ------------------------

// a rank's record per depth, in words: its top kProbeK (value, id), its max and sum of exp(v - max), path[j]'s
// logit and whether the rank's slice holds path[j]
constexpr int kProbeRec = 2 * kProbeK + 4;
constexpr int kProbeBytes = kDraft * kProbeRec * 4;

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
}
// the block's best (value, id) by better(), in every thread; sv, si: 32 entries of shared memory
__device__ void block_best(float& v, int& id, float* sv, int* si) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  warp_best(v, id);
  __syncthreads();
  if (lane == 0) sv[warp] = v, si[warp] = id;
  __syncthreads();
  v = lane < nw ? sv[lane] : -INFINITY;
  id = lane < nw ? si[lane] : (1 << 30);
  warp_best(v, id);
}
// the block's sum, in every thread
__device__ float block_sum(float v, float* sv) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  v = attn::warp_sum(v);
  __syncthreads();
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  return attn::warp_sum(lane < nw ? sv[lane] : 0.f);
}

// The Markov chain's tokens along the path: the anchor's token, then path[0 .. 3] (a missing one: any id; the
// depths after it have no path token).
__global__ void probe_prep_kernel(const int* ids, const int* path, int* forced) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j < kDraft) forced[j] = j == 0 ? ids[0] : max(path[j - 1], 0);
}

// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the top kProbeK in kProbeK passes,
// each taking the best below the one before (better() is a strict order).
__global__ void __launch_bounds__(1024) probe_topk_kernel(const float* dl, const int* path, int vbase, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  float* out = rec + j * kProbeRec;
  float m = -INFINITY;
  int unused = 0;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) m = fmaxf(m, x[i]);
  block_best(m, unused, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - m);
  s = block_sum(s, sv);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
      const float v = x[i];
      const int id = vbase + i;
      if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
    }
    block_best(bv, bi, sv, si);
    if (threadIdx.x == 0) out[2 * k] = bv, out[2 * k + 1] = __int_as_float(bi);
    pv = bv, pi = bi;
  }
  if (threadIdx.x == 0) {
    const int t = path[j];
    const bool mine = t >= vbase && t < vbase + kVocabRank;
    out[2 * kProbeK] = m;
    out[2 * kProbeK + 1] = s;
    out[2 * kProbeK + 2] = mine ? x[t - vbase] : -INFINITY;
    out[2 * kProbeK + 3] = __int_as_float(mine ? 1 : 0);
  }
}

// Every rank's records (gathered in rank order) -> ProbeOut, a thread per depth: the top kProbeK of the ranks'
// candidates, the log-sum-exp over the ranks in rank order, path[j]'s probability and rank.
__global__ void probe_merge_kernel(const float* grec, const int* path, const float* conf, ProbeOut* out) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j >= g_nd1) return;
  auto rec = [&](int r) { return grec + (r * kDraft + j) * kProbeRec; };
  float m = -INFINITY;
  for (int r = 0; r < kRanks; ++r) m = fmaxf(m, rec(r)[2 * kProbeK]);
  float s = 0.f;
  for (int r = 0; r < kRanks; ++r) s += rec(r)[2 * kProbeK + 1] * expf(rec(r)[2 * kProbeK] - m);
  const float lse = m + logf(s);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int r = 0; r < kRanks; ++r)
      for (int c = 0; c < kProbeK; ++c) {
        const float v = rec(r)[2 * c];
        const int id = __float_as_int(rec(r)[2 * c + 1]);
        if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
      }
    out->id[j][k] = bi, out->p[j][k] = expf(bv - lse);
    pv = bv, pi = bi;
  }
  const int t = path[j];
  int rank = -1;
  float pp = 0.f;
  if (t >= 0) {
    rank = kProbeK;
    for (int k = kProbeK - 1; k >= 0; --k)
      if (out->id[j][k] == t) rank = k;
    for (int r = 0; r < kRanks; ++r)
      if (__float_as_int(rec(r)[2 * kProbeK + 3])) pp = expf(rec(r)[2 * kProbeK + 2] - lse);
  }
  out->rank[j] = rank, out->p_path[j] = pp, out->conf[j] = conf[j], out->lse[j] = lse;
}

// ---- stack4 + neon: single-pass online-softmax + top-2 confidence scan (Gumbel-aware for T > 0) ----------------
__device__ __forceinline__ void merge_top2(float& m1, int& i1, float& m2, int& i2, float v, int id) {
  if (better(v, id, m1, i1)) {
    m2 = m1, i2 = i1;
    m1 = v, i1 = id;
  } else if (id != i1 && better(v, id, m2, i2)) {
    m2 = v, i2 = id;
  }
}

__device__ void block_cf_reduce(float& m1, int& i1, float& m2, int& i2, float& s, float* sm1, int* si1, float* sm2,
                                int* si2, float* ss) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om1 = __shfl_xor_sync(0xffffffffu, m1, o);
    const int oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
    const float om2 = __shfl_xor_sync(0xffffffffu, m2, o);
    const int oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
    const float os = __shfl_xor_sync(0xffffffffu, s, o);
    const float nm = fmaxf(m1, om1);
    s = (m1 > -INFINITY ? s * expf(m1 - nm) : 0.f) + (om1 > -INFINITY ? os * expf(om1 - nm) : 0.f);
    merge_top2(m1, i1, m2, i2, om1, oi1);
    merge_top2(m1, i1, m2, i2, om2, oi2);
  }
  __syncthreads();
  if (lane == 0) sm1[warp] = m1, si1[warp] = i1, sm2[warp] = m2, si2[warp] = i2, ss[warp] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    m1 = sm1[0], i1 = si1[0], m2 = sm2[0], i2 = si2[0], s = ss[0];
    for (int w = 1; w < nw; ++w) {
      const float om1 = sm1[w];
      const float nm = fmaxf(m1, om1);
      s = (m1 > -INFINITY ? s * expf(m1 - nm) : 0.f) + (om1 > -INFINITY ? ss[w] * expf(om1 - nm) : 0.f);
      merge_top2(m1, i1, m2, i2, om1, si1[w]);
      merge_top2(m1, i1, m2, i2, sm2[w], si2[w]);
    }
  }
}

// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: single-pass (max, second, sum exp).
// When cf_gumbel is active on a coupled T > 0 entry, scans effective logits dl[i] + (T * Td) * G_i so the MLP sees
// the actual Gumbel-perturbed margin and probability of the drafted token!
__global__ void __launch_bounds__(1024) cf_scan_kernel(const float* dl, int vbase, float* rec, const NoiseSamp* nz,
                                                       const int* start, CoupleTd ctd, bool cf_gumbel) {
  __shared__ float sm1[32], sm2[32], ss[32];
  __shared__ int si1[32], si2[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  bool cpl = false;
  float t_td = 0.f;
  uint64_t seed = 0;
  int pos = 0;
  if (cf_gumbel && nz) {
    const NoiseSamp sp = nz[0];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel)) {
      cpl = true;
      t_td = sp.temperature / ctd.inv[j];
      seed = sp.seed;
      pos = start[0] + 1 + j;
    }
  }
  float m1 = -INFINITY, m2 = -INFINITY, s = 0.f;
  int i1 = 1 << 30, i2 = 1 << 30;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const int id = vbase + i;
    const float v = cpl ? (x[i] + t_td * nz_gumbel(seed, pos, id)) : x[i];
    if (v > m1) {
      s = (m1 > -INFINITY ? s * expf(m1 - v) : 0.f) + 1.f;
    } else if (m1 > -INFINITY) {
      s += expf(v - m1);
    }
    merge_top2(m1, i1, m2, i2, v, id);
  }
  block_cf_reduce(m1, i1, m2, i2, s, sm1, si1, sm2, si2, ss);
  if (threadIdx.x == 0) rec[4 * j] = m1, rec[4 * j + 1] = m2, rec[4 * j + 2] = s, rec[4 * j + 3] = 0.f;
}
__device__ __forceinline__ float apply_cf_res(float lg, int j, float gm, float gap, float prev_gap, float inv_td_t,
                                              const CfRes& res) {
  const float gm_c = fminf(fmaxf(gm, 0.f), 20.f);
  const float gap_c = fminf(fmaxf(gap, 0.f), 20.f);
  const float gaps_c = fminf(gap_c * inv_td_t, 20.f);
  const float is_mode = gap_c <= 1e-5f ? 1.f : 0.f;
  const float pgap_c = fminf(fmaxf(prev_gap, 0.f), 20.f);
  float r = __fmaf_rn(res.w_lg, lg, res.b[j]);
  r = __fmaf_rn(res.w_gm, gm_c, r);
  r = __fmaf_rn(res.w_loggm, log1pf(gm_c), r);
  r = __fmaf_rn(res.w_gap, gap_c, r);
  r = __fmaf_rn(res.w_gaps, gaps_c, r);
  r = __fmaf_rn(res.w_mode, is_mode, r);
  r = __fmaf_rn(res.w_pgap, pgap_c, r);
  return r;
}

__device__ __forceinline__ float apply_gumbel_mlp(float lg_clean, int j, const Cand2& gc, int d_tok, float gap_12,
                                                  float neg_log_z, float prev_non_mode, const NoiseSamp& sp, int pos,
                                                  const GumbelMlpW& W) {
  const float gd = nz_gumbel(sp.seed, pos, d_tok);
  const bool is_mode = (d_tok == gc.id1);
  const float m_minus_vd = is_mode ? 0.f : fmaxf(0.f, gc.v1 - gc.v2);
  const float rk = is_mode ? 1.f : 2.f;
  const float z_inv = expf(fminf(0.f, neg_log_z));
  const float a_mass = fminf(1.f, (1.f + expf(-fmaxf(0.f, gap_12))) * z_inv);
  float m1 = -20.f;
  if (gc.id2 >= 0 && gc.id2 < kVocab && gc.id2 != gc.id1) {
    const float g_other = nz_gumbel(sp.seed, pos, is_mode ? gc.id2 : gc.id1);
    const float dv = is_mode ? (gc.v2 - gc.v1) : (gc.v1 - gc.v2);
    m1 = __fmaf_rn(sp.temperature, __fsub_rn(g_other, gd), dv);
  }
  const float clamped = fminf(8.f, fmaxf(-8.f, __fadd_rn(lg_clean, gd)));
  const float race = fmaxf(-16.f, -expf(-clamped));
  const float f[12] = {lg_clean, gd, gap_12, m_minus_vd, rk, neg_log_z, a_mass, m1, 0.f, prev_non_mode,
                       (float)(j + 1), race};
  float xn[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) xn[i] = __fmul_rn(__fsub_rn(f[i], W.mu[i]), W.inv_sd[i]);
  float res = W.b2;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float h = W.b1[k];
#pragma unroll
    for (int i = 0; i < 12; ++i) h = __fmaf_rn(W.w1[k * 12 + i], xn[i], h);
    h = fmaxf(h, 0.f);
    res = __fmaf_rn(W.w2[k], h, res);
  }
  // Protect high-confidence code & long-context spans (singleton nucleus at top_p < 1) from negative prose-mean bias.
  if (sp.top_p < 1.f && (lg_clean > 1.0f || gap_12 > 3.0f) && res < 0.f) res = 0.f;
  return __fadd_rn(lg_clean, res);
}

// Every rank's records (gathered in rank order) and the shipped confidence logits -> the MLP's logits in conf[0..4] and
// their survival in conf[8..12]. One thread, a fixed order of fp32 operations: the same bits on every rank.
__global__ void cf_mlp_kernel(const float* grec, const float* w, const Cand2* gcand, const int* ids, float* conf,
                              int dbg, float* rawout, float tail_a, float tail_b, const NoiseSamp* nz,
                              const NoiseSamp* samp, const int* start, int gumbel_mlp_on, CoupleTd ctd, float ca,
                              float cb, CfRes res) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x) return;
  // couple (DSGB10_GCOUPLE_CF / DSGB10_CF_RES): a coupled session's gate logits
  bool cpl = false;
  float temp = 0.f;
  if (nz) {
    const NoiseSamp sp = nz[0];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    temp = sp.temperature;
  }
  const int nd = g_nd1;  // blk7: the gathered records are [rank][nd]; the MLP covers the first min(nd, kCfD) depths
  const int nd_mlp = nd < kCfD ? nd : kCfD;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  float x[kCfIn], raw[kCfIn], c[kDraft], M_arr[kCfD];
  for (int i = 0; i < kCfIn; ++i) raw[i] = mu[i];  // mean-impute missing depth features when nd < kCfD
  for (int j = 0; j < kCfD; ++j) c[j] = 0.f, M_arr[j] = 0.f;
  for (int j = kCfD; j < nd; ++j) c[j] = conf[j];
  for (int j = 0; j < nd_mlp; ++j) {
    auto rec = [&](int r) { return grec + (r * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float a = rec(r)[0];
      if (a == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, a);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(a - M), s);
    }
    M_arr[j] = M;
    c[j] = conf[j];
    raw[j] = c[j], raw[kCfD + j] = M - S2, raw[2 * kCfD + j] = -logf(s);
  }
  for (int i = 0; i < kCfIn; ++i) rawout[i] = raw[i];
  for (int i = 0; i < kCfIn; ++i) x[i] = __fdiv_rn(__fsub_rn(raw[i], mu[i]), sd[i]);
  float out[kCfD];
  for (int j = 0; j < kCfD; ++j) out[j] = b2[j];
  for (int k = 0; k < kCfHid; ++k) {
    float h = b1[k];
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(w1[k * kCfIn + i], x[i], h);
    h = fmaxf(h, 0.f);
    for (int j = 0; j < kCfD; ++j) out[j] = __fmaf_rn(w2[j * kCfHid + k], h, out[j]);
  }
  bool use_gmlp = false;
  NoiseSamp gsp{};
  int st_pos = 0;
  if (gumbel_mlp_on && !cpl && samp && start) {
    gsp = samp[0];
    if (gsp.temperature > 0.f && gsp.top_k > 0 && (gsp.top_k & kNoiseGumbel) &&
        (gumbel_mlp_on == 1 || gsp.top_p >= 0.999f)) {
      use_gmlp = true;
      st_pos = start[0];
    }
  }
  float p = 1.f, prev_gap = 0.f, prev_nm = 0.f;
  for (int j = 0; j < nd_mlp; ++j) {
    const float lg_clean = __fmaf_rn(a[j], c[j], out[j]);
    const Cand2 gc = gcand[j];
    const float gm = gc.v1 - gc.v2;
    const float gap = M_arr[j] - gc.v1;
    rawout[15 + j] = lg_clean;
    rawout[20 + j] = gm;
    rawout[25 + j] = gap;
    float lg = lg_clean;
    if (cpl) {
      if (res.on) lg = apply_cf_res(lg_clean, j, gm, gap, prev_gap, ctd.inv[j] / temp, res);
      else lg = __fmaf_rn(ca, lg, cb);
    } else if (use_gmlp) {
      const int d_tok = ids[1 + j];
      const GumbelMlpW& W = (gsp.top_p >= 0.999f) ? kGumbelMlpP10 : kGumbelMlpP95;
      lg = apply_gumbel_mlp(lg_clean, j, gc, d_tok, raw[kCfD + j], raw[2 * kCfD + j], prev_nm, gsp, st_pos + 1 + j, W);
      prev_nm = (d_tok == gc.id1) ? 0.f : 1.f;
    }
    prev_gap = gap;
    p *= 1.f / (1.f + expf(-lg));
    if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
    else conf[8 + j] = raw[dbg * kCfD + j];
  }
  rawout[30] = cpl ? temp : 0.f;
  rawout[31] = 0.f;
  // blk7: the drafts past the MLP's depths: the shipped confidence logit, scaled (DSGB10_CF_TAIL=A,B: A c + B)
  for (int j = kCfD; j < nd; ++j) {
    float lg = __fmaf_rn(tail_a, c[j], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
    else conf[8 + j] = 0.f;
  }
  for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
}

// Batch confidence MLP scan: block (j, q) reduces entry q's depth j biased logits bdl[q * g_ndb + j] in one pass.
__global__ void __launch_bounds__(1024) cf_scan_batch_kernel(const float* dl, int vbase, float* rec, const int* ent,
                                                             const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                             bool cf_gumbel) {
  __shared__ float sm1[32], sm2[32], ss[32];
  __shared__ int si1[32], si2[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, nd = g_ndb;
  const int jr = q * nd + j;
  const float* x = dl + (size_t)jr * kVocabRank;
  bool cpl = false;
  float t_td = 0.f;
  uint64_t seed = 0;
  int pos = 0;
  if (cf_gumbel && nz) {
    const int en = ent[q];
    const NoiseSamp sp = nz[en];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel)) {
      cpl = true;
      t_td = sp.temperature / ctd.inv[j];
      seed = sp.seed;
      pos = start[en] + 1 + j;
    }
  }
  float m1 = -INFINITY, m2 = -INFINITY, s = 0.f;
  int i1 = 1 << 30, i2 = 1 << 30;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const int id = vbase + i;
    const float v = cpl ? (x[i] + t_td * nz_gumbel(seed, pos, id)) : x[i];
    if (v > m1) {
      s = (m1 > -INFINITY ? s * expf(m1 - v) : 0.f) + 1.f;
    } else if (m1 > -INFINITY) {
      s += expf(v - m1);
    }
    merge_top2(m1, i1, m2, i2, v, id);
  }
  block_cf_reduce(m1, i1, m2, i2, s, sm1, si1, sm2, si2, ss);
  if (threadIdx.x == 0) rec[4 * jr] = m1, rec[4 * jr + 1] = m2, rec[4 * jr + 2] = s, rec[4 * jr + 3] = 0.f;
}

// Batch confidence MLP evaluation: block q evaluates the MLP for entry ent[q] into bconf + 16 * ent[q].
__global__ void cf_mlp_batch_kernel(const float* grec, int n_ents, const float* w, const Cand2* bgcand,
                                    const int* bids, float* bconf, const int* ent, float tail_a, float tail_b,
                                    const NoiseSamp* nz, const NoiseSamp* samp, const int* start, int gumbel_mlp_on,
                                    CoupleTd ctd, float ca, float cb, CfRes res) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x) return;
  const int q = blockIdx.x, e = ent[q], nd = g_ndb;
  float* conf = bconf + 16 * e;
  bool cpl = false;
  float temp = 0.f;
  if (nz) {
    const NoiseSamp sp = nz[e];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    temp = sp.temperature;
  }
  const int nd_mlp = nd < kCfD ? nd : kCfD;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  float x[kCfIn], raw[kCfIn], c[kDraft], M_arr[kCfD];
  for (int i = 0; i < kCfIn; ++i) raw[i] = mu[i];  // mean-impute missing depth features when nd < kCfD
  for (int j = 0; j < kCfD; ++j) c[j] = 0.f, M_arr[j] = 0.f;
  for (int j = kCfD; j < nd; ++j) c[j] = conf[j];
  for (int j = 0; j < nd_mlp; ++j) {
    auto rec = [&](int r) { return grec + ((r * n_ents + q) * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float a = rec(r)[0];
      if (a == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, a);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(a - M), s);
    }
    M_arr[j] = M;
    c[j] = conf[j];
    raw[j] = c[j], raw[kCfD + j] = M - S2, raw[2 * kCfD + j] = -logf(s);
  }
  for (int i = 0; i < kCfIn; ++i) x[i] = __fdiv_rn(__fsub_rn(raw[i], mu[i]), sd[i]);
  float out[kCfD];
  for (int j = 0; j < kCfD; ++j) out[j] = b2[j];
  for (int k = 0; k < kCfHid; ++k) {
    float h = b1[k];
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(w1[k * kCfIn + i], x[i], h);
    h = fmaxf(h, 0.f);
    for (int j = 0; j < kCfD; ++j) out[j] = __fmaf_rn(w2[j * kCfHid + k], h, out[j]);
  }
  bool use_gmlp = false;
  NoiseSamp gsp{};
  int st_pos = 0;
  if (gumbel_mlp_on && !cpl && samp && start) {
    gsp = samp[e];
    if (gsp.temperature > 0.f && gsp.top_k > 0 && (gsp.top_k & kNoiseGumbel) &&
        (gumbel_mlp_on == 1 || gsp.top_p >= 0.999f)) {
      use_gmlp = true;
      st_pos = start[e];
    }
  }
  const int* eids = bids + 8 * e;
  float p = 1.f, prev_gap = 0.f, prev_nm = 0.f;
  for (int j = 0; j < nd_mlp; ++j) {
    const float lg_clean = __fmaf_rn(a[j], c[j], out[j]);
    const Cand2 gc = bgcand[j * kCandStride + q];
    const float gm = gc.v1 - gc.v2;
    const float gap = M_arr[j] - gc.v1;
    float lg = lg_clean;
    if (cpl) {
      if (res.on) lg = apply_cf_res(lg_clean, j, gm, gap, prev_gap, ctd.inv[j] / temp, res);
      else lg = __fmaf_rn(ca, lg, cb);
    } else if (use_gmlp) {
      const int d_tok = eids[1 + j];
      const GumbelMlpW& W = (gsp.top_p >= 0.999f) ? kGumbelMlpP10 : kGumbelMlpP95;
      lg = apply_gumbel_mlp(lg_clean, j, gc, d_tok, raw[kCfD + j], raw[2 * kCfD + j], prev_nm, gsp, st_pos + 1 + j, W);
      prev_nm = (d_tok == gc.id1) ? 0.f : 1.f;
    }
    prev_gap = gap;
    p *= 1.f / (1.f + expf(-lg));
    conf[j] = lg, conf[8 + j] = p;
  }
  for (int j = kCfD; j < nd; ++j) {
    float lg = __fmaf_rn(tail_a, c[j], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    conf[j] = lg, conf[8 + j] = p;
  }
  for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
}

// ---- STAND-IN collectives -----------------------------------------------------------------------------------

struct GatherArgs {
  GatherSeg s[kMaxGatherSegs];
  int n;
};
// all-gather: this rank's rows into every rank's slot (4-byte words)
__global__ void standin_gather_kernel(GatherArgs a) {
  pdl_trigger();
  pdl_wait();
  for (int i = 0; i < a.n; ++i) {
    const GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per_row = words * kRanks;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * per_row; t += gridDim.x * blockDim.x) {
      const int r = t / per_row, q = t % per_row / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// all-reduce: this rank's partial as the sum
__global__ void standin_reduce_kernel(const void* src, bool f32, uint16_t* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = f32 ? f2bf(static_cast<const float*>(src)[i]) : static_cast<const uint16_t*>(src)[i];
}
// argmax: this rank's candidate as the winner
__global__ void standin_argmax_kernel(const Cand* src, Cand* dst) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) *dst = *src;
}
__global__ void standin_argmax2_kernel(const Cand2* src, Cand2* dst, int rows) {
  pdl_trigger();
  pdl_wait();
  for (int r = threadIdx.x; r < rows; r += blockDim.x) dst[r] = src[r];
}

class StandinComm final : public Comm {
 public:
  void all_gather(const GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kMaxGatherSegs) die("standin all_gather: %d segments", n);
    GatherArgs a{};
    for (int i = 0; i < n; ++i) {
      a.s[i] = segs[i];
      if (segs[i].width % 4) die("standin all_gather: width %zu", segs[i].width);
    }
    a.n = n;
    launch(standin_gather_kernel, dim3(8), dim3(256), 0, s, true, a);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    launch(standin_reduce_kernel, dim3(20), dim3(256), 0, s, true, src, f32, dst, (int)n);
  }
  void argmax(const Cand* src, Cand* dst, cudaStream_t s) override {
    launch(standin_argmax_kernel, dim3(1), dim3(32), 0, s, true, src, dst);
  }
  void argmax2_rows(const Cand2* src, Cand2* dst, int rows, cudaStream_t s, Cand2* raw4 = nullptr) override {
    (void)raw4;
    launch(standin_argmax2_kernel, dim3(1), dim3(32), 0, s, true, src, dst, rows);
  }
};

// ---- weights --------------------------------------------------------------------------------------------------

struct Finder {
  std::initializer_list<const dsw::WeightFile*> files;
  const void* get(const std::string& name, uint64_t bytes) const {
    for (const dsw::WeightFile* f : files) {
      const dsw::DeviceTensor* t = f->find(name);
      if (!t || !t->data) continue;
      if (t->bytes != bytes) die("dspark: %s has %llu bytes, expected %llu", name.c_str(), (unsigned long long)t->bytes,
                                 (unsigned long long)bytes);
      return t->data;
    }
    die("dspark: no loaded tensor %s", name.c_str());
  }
  const uint8_t* u8(const std::string& n, uint64_t b) const { return static_cast<const uint8_t*>(get(n, b)); }
  const uint16_t* u16(const std::string& n, uint64_t elems) const {
    return static_cast<const uint16_t*>(get(n, elems * 2));
  }
  const float* f32(const std::string& n, uint64_t elems) const { return static_cast<const float*>(get(n, elems * 4)); }
};

}  // namespace

Weights weights_from(std::initializer_list<const dsw::WeightFile*> files) {
  const Finder f{files};
  Weights w{};
  for (int i = 0; i < kBlocks; ++i) {
    const std::string p = "mtp." + std::to_string(i) + ".";
    const std::string a = p + "attn.", e = p + "ffn.experts.", sh = p + "ffn.shared_experts.";
    BlockW& b = w.b[i];
    b.wq_a = f.u8(a + "wq_a.weight", 320ull * kDim), b.wq_a_s = f.u8(a + "wq_a.scale", 10 * 160);
    b.wkv = f.u8(a + "wkv.weight", 128ull * kDim), b.wkv_s = f.u8(a + "wkv.scale", 4 * 160);
    b.wq_b = f.u8(a + "wq_b.weight", 8192ull * kQLora), b.wq_b_s = f.u8(a + "wq_b.scale", 256 * 40);
    b.wo_a = f.u8(a + "wo_a.weight", 2048ull * 4096), b.wo_a_s = f.u8(a + "wo_a.scale", 64 * 128);
    b.wo_b = f.u8(a + "wo_b.weight", 5120ull * 2048), b.wo_b_s = f.u8(a + "wo_b.scale", 160 * 64);
    b.q_norm = f.u16(a + "q_norm.weight", kQLora), b.kv_norm = f.u16(a + "kv_norm.weight", 512);
    b.attn_norm = f.u16(p + "attn_norm.weight", kDim), b.ffn_norm = f.u16(p + "ffn_norm.weight", kDim);
    b.sink = f.f32(a + "attn_sink", 16);
    b.attn_fn = f.f32(p + "hc_attn_fn", 24 * kDim), b.attn_base = f.f32(p + "hc_attn_base", 24);
    b.attn_scale = f.f32(p + "hc_attn_scale", 3);
    b.ffn_fn = f.f32(p + "hc_ffn_fn", 24 * kDim), b.ffn_base = f.f32(p + "hc_ffn_base", 24);
    b.ffn_scale = f.f32(p + "hc_ffn_scale", 3);
    b.gate = f.u8(p + "ffn.gate.weight", 32ull * kDim * 2), b.gate_bias = f.f32(p + "ffn.gate.bias", kExperts);
    const uint64_t up = 128ull * 576 * 2560, up_s = 128ull * 576 * 160, dn = 128ull * 5120 * 288,
                   dn_s = 128ull * 5120 * 18;
    b.moe = {f.u8(e + "w1.weight", up),           f.u8(e + "w1.scale", up_s),         f.u8(e + "w3.weight", up),
             f.u8(e + "w3.scale", up_s),          f.u8(e + "w2.weight", dn),          f.u8(e + "w2.scale", dn_s),
             f.u8(sh + "w1.weight", 576ull * kDim), f.u8(sh + "w1.scale", 18 * 160), f.u8(sh + "w3.weight", 576ull * kDim),
             f.u8(sh + "w3.scale", 18 * 160),     f.u8(sh + "w2.weight", 576ull * kDim), f.u8(sh + "w2.scale", 160 * 18)};
  }
  w.main_proj = f.u8("mtp.0.main_proj.weight", 1280ull * kMainK);
  w.main_proj_s = f.u8("mtp.0.main_proj.scale", 40 * 480);
  w.main_norm = f.u16("mtp.0.main_norm.weight", kDim);
  w.norm = f.u16("mtp.2.norm.weight", kDim);
  w.embed = f.u16("embed.weight", (uint64_t)kVocab * kDim);
  w.head = f.u8("head.weight", (uint64_t)kVocabRank * kDim * 2);
  w.markov_embed = f.u16("mtp.2.markov_head.embed.weight", (uint64_t)kVocab * kMarkov);
  w.markov_head = f.u8("mtp.2.markov_head.head.weight", (uint64_t)kVocabRank * kMarkov * 2);
  w.conf = f.u16("mtp.2.confidence_head.proj.weight", kDim + kMarkov);
  return w;
}

int draft_rows() {
  static const int v = nd_env("DSGB10_DRAFT_MAX");
  return v;
}
int draft_rows_batch() {
  static const int v = nd_env("DSGB10_DRAFT_MAXB");
  return v;
}

void main_hidden(const uint16_t* x, int rows, int slot, uint16_t* mh, bool pdl, cudaStream_t s) {
  if (rows < 1 || rows > kMaxHidden || slot < 0 || slot > 2) die("dspark::main_hidden: rows %d slot %d", rows, slot);
  launch(main_hidden_kernel, dim3(kDim / 256, rows), dim3(256), 0, s, pdl, x, slot, mh);
}

namespace {
// head_fp8: a warp per 32x32 block, lane = column; bf16 L2 tiles [N/8][2K/64][8][64 B] in, e4m3 L1 tiles
// [N/8][K/64][8][64 B] and ue8m0 [N/32][K/32] out
__global__ void __launch_bounds__(256) head_fp8_kernel(const uint8_t* head, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

void head_fp8(const uint8_t* head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(head_fp8_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s);
}

namespace {
// head_fp8_kernel's walk (a warp per 32x32 block, lane = column) over the head and its finished FP8 copy
__global__ void __launch_bounds__(256) head_fp8_bound_kernel(const uint8_t* head, const uint8_t* q, const uint8_t* s,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  const float sc = attn::ue8m0_to_f(s[blk]);
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const float w8 = __fmul_rn(attn::e4m3_to_f(q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]), sc);
    const float d = __fsub_rn(v, w8);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w8, w8));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp8_bound(const uint8_t* head, const uint8_t* q, const uint8_t* s, double* acc, cudaStream_t st) {
  launch(head_fp8_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s, acc);
}

namespace {
__global__ void __launch_bounds__(256) head_fp4_bound_kernel(const uint8_t* head, const uint8_t* q4, const uint8_t* s4,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    const uint8_t byte = q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2];
    const uint32_t code = (lane & 1) ? (byte >> 4) : (byte & 0xFu);
    const float sc = attn::ue8m0_to_f(s4[tile * 32 + (n % 8) * 4 + kk / 32]);
    const float w4 = __fmul_rn(attn::e2m1_to_f(code), sc);
    const float d = __fsub_rn(v, w4);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w4, w4));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp4_bound(const uint8_t* head, const uint8_t* q4, const uint8_t* s4, double* acc, cudaStream_t st) {
  launch(head_fp4_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q4, s4, acc);
}

namespace {
// head_fp4: a warp per 32x32 block of the FP8 copy, lane = column, row i's 32 values one group (sim_fp4's
// walk): each value's simulated r (e2m1 under the group's g, halved into e4m3 under the block's scale doubled,
// read back), then the least power-of-two scale from g up (at most 8g) under which every r of the group is an
// e2m1 value; the codes and scales in dsk::gemv_fp4w_f32's layouts. cnt[0]: groups without one; cnt[1]: groups
// whose scale moved up from g; cnt[2]: groups whose scale is above 2 (gemv_fp4w_f32 takes ue8m0 bytes up to 128).
__global__ void __launch_bounds__(256) head_fp4_kernel(const uint8_t* q8, const uint8_t* s8, uint8_t* q4, uint8_t* s4,
                                                       unsigned* cnt) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  const int e8 = s8[blk];
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float v = attn::e4m3_to_f(q8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]);
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    const float r = __fmul_rn(attn::e4m3_to_f(attn::f_to_e4m3(__fmul_rn(q, 0.5f))), 2.0f);
    float gs = g;
    uint32_t c = attn::fp4_code(r, gs);
    int up = 0;
    while (!__all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r) && up < 3)
      gs = __fmul_rn(gs, 2.0f), c = attn::fp4_code(r, gs), ++up;
    const bool ok = __all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r);
    const bool zero = __all_sync(0xffffffffu, r == 0.0f);  // any scale holds them: the block's own
    const int e4 = zero ? e8 : e8 + (int)(__float_as_uint(gs) >> 23) - 127;
    const uint32_t c1 = __shfl_down_sync(0xffffffffu, c, 1);
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    if (!(lane & 1)) q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2] = (uint8_t)(c | c1 << 4);
    if (lane == 0) {
      s4[tile * 32 + (n % 8) * 4 + kk / 32] = (uint8_t)e4;
      if (!(ok || zero)) atomicAdd(cnt, 1u);
      else if (e4 < 0 || e4 > 128) atomicAdd(cnt + 2, 1u);
      if (up && !zero) atomicAdd(cnt + 1, 1u);
    }
  }
}

// markov_fp8: a warp per 32x32 block, lane = column, sim_fp8_l2's values, into markov_kernel<true>'s order
__global__ void __launch_bounds__(256) markov_fp8_kernel(const uint8_t* mh, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kMarkov;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, kc = blk % (K / 32), k = kc * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(mh + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[(size_t)(n / 8) * 2048 + (kc / 2) * 512 + ((n % 8) * 4 + lane / 8) * 16 + (kc % 2) * 8 + lane % 8] =
        attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

long head_fp4(const uint8_t* head8, const uint8_t* head8_s, uint8_t* q, uint8_t* s, cudaStream_t st) {
  unsigned* cnt;
  CUDA_CHECK(cudaMalloc(&cnt, 12));
  CUDA_CHECK(cudaMemsetAsync(cnt, 0, 12, st));
  launch(head_fp4_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head8, head8_s, q, s, cnt);
  unsigned h[3];
  CUDA_CHECK(cudaMemcpyAsync(h, cnt, 12, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(cnt));
  if (h[0] || h[2])
    die("dspark::head_fp4: %u groups without an MXFP4 scale for their simulated values, %u under a scale above 2",
        h[0], h[2]);
  return h[1];
}

void markov_fp8(const uint8_t* markov_head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(markov_fp8_kernel, dim3(kVocabRank / 32 * (kMarkov / 32) / 8), dim3(256), 0, st, false, markov_head, q, s);
}

// ---- EXPERIMENT, measurement only: the draft pass study's rounded weights ---------------------------------------

namespace {
// a warp per 32x32 block, lane = column; row i's 32 values are one group
__global__ void __launch_bounds__(256) sim_fp4_kernel(uint8_t* w, uint8_t* s, int N, int K, bool l1) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = l1 ? ((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64 : (size_t)n * K + k;
    const float v = attn::e4m3_to_f(w[off]);  // in units of the block's scale
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    w[off] = attn::f_to_e4m3(__fmul_rn(q, 0.5f));
  }
  if (lane == 0) s[blk] = (uint8_t)(s[blk] + 1);
}

__global__ void __launch_bounds__(256) sim_fp8_l2_kernel(uint8_t* w, int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float r = __fmul_rn(attn::e4m3_to_f(attn::fp8_code(v[i], sc)), sc);  // exact in bf16
    *reinterpret_cast<uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2) =
        attn::f2bf(r);
  }
}
}  // namespace

void sim_fp4(uint8_t* w, uint8_t* s, int N, int K, bool l1, cudaStream_t st) {
  if (N % 32 || K % (l1 ? 64 : 32)) die("dspark::sim_fp4: %d x %d", N, K);
  launch(sim_fp4_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, s, N, K, l1);
}

void sim_fp8_l2(uint8_t* w, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 32) die("dspark::sim_fp8_l2: %d x %d", N, K);
  launch(sim_fp8_l2_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, N, K);
}

Comm* standin_comm() {
  static StandinComm c;
  return &c;
}

// ---- Draft -----------------------------------------------------------------------------------------------------

struct Draft::Buf {
  void* arena = nullptr;
  // accept
  uint8_t *hq, *hs;
  int* start;
  uint16_t *mp_r, *mp, *main_x, *mkv_r, *mkv;
  attn::Window ring[kBlocks];
  // draft
  int *pos, *lo, *hi;
  uint16_t *xa, *xb;
  float *chunks_r, *chunks, *pre, *post, *comb;
  uint16_t *y, *qa_r, *kvp_r, *qa, *kvp, *qb, *o, *part, *sub, *hx, *hxn, *emb;
  uint8_t *xq, *xs, *qq, *qs, *oq, *os;
  float *so, *sml, *lg_r, *lg, *wts, *ymoe, *logits, *dl;
  int* idx;
  void* moe_ws;
  Cand2 *cta, *cand, *gcand, *graw4;
  MarkovPkt *pkt_cta, *pkt_out;
  unsigned* counter;
  int* ids;
  float* conf;
  // EXPERIMENT: the probe's, in their own arena (enable_probe)
  void* probe_arena = nullptr;
  int *pr_forced, *pr_ids;
  float *pr_dl, *pr_conf, *pr_rec, *pr_grec;
  uint16_t* pr_emb;
  Cand2* pr_cand;
  ProbeOut* pr_out;
  // B3 phase 2a: a batch pass's buffers (enable_batch), draft()'s at kBatchRows rows, in their own arena; per
  // entry its anchor and results (bstart, bids [8], bconf [16]); the Markov chain's candidates [kDraft][4]
  void* batch_arena = nullptr;
  int *bstart, *bids;
  float* bconf;
  int *bpos, *blo, *bhi;
  uint16_t *bxa, *bxb;
  float *bchunks_r, *bchunks, *bpre, *bpost, *bcomb;
  uint16_t *by, *bqa_r, *bkvp_r, *bqa, *bkvp, *bqb, *bo, *bpart, *bsub, *bhx, *bhxn, *bemb;
  uint8_t *bxq, *bxs, *bqq, *bqs, *boq, *bos;
  float *bso, *bsml, *blg_r, *blg, *bwts, *bymoe, *blogits, *bdl;
  int* bidx;
  void* bmoe_ws;
  void* bpws;  // wide64: moe_prefill's workspace (the wide pass)
  Cand2 *bcta, *bcand, *bgcand, *bgraw4;
  MarkovPkt *bpkt_cta, *bpkt_out;
  unsigned* bcounter;
  // neon: batched accept (up to 16 rows) and batch confidence MLP scratch
  uint8_t *ahq, *ahs, *amx_q, *amx_s;
  uint16_t *amp_r, *amp, *amx, *amkv_r, *amkv;
  float *bcf_rec, *bcf_grec;
};

Draft::Draft(const Weights& w, int rank, Comm* comm, const float2* table, int slots)
    : w_(w), rank_(rank), comm_(comm), table_(table), slots_(slots), b_(new Buf) {
  if (rank < 0 || rank >= kRanks || !comm || !table || slots < 1) die("dspark::Draft: rank %d, %d slots", rank, slots);
  Buf& b = *b_;
  // one arena, carved in two passes: sizes, then pointers
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  constexpr size_t R = kDraft, A = kMaxAcc;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.hq, A * kMainK), take(b.hs, A * kMainK / 32), take(b.start, 4);
    take(b.mp_r, A * 1280 * 2), take(b.mp, A * kDim * 2), take(b.main_x, A * kDim * 2);
    take(b.mkv_r, kBlocks * A * 128 * 2), take(b.mkv, kBlocks * A * 512 * 2);
    for (attn::Window& r : b.ring) take(r.kv, slots_ * attn::kRing * 512), take(r.sc, slots_ * attn::kRing * 16);
    take(b.pos, R * 4), take(b.lo, R * 4), take(b.hi, R * 4);
    take(b.xa, kStreamBytes), take(b.xb, kStreamBytes);
    take(b.chunks_r, kChunkBytes), take(b.chunks, kChunkBytes * kRanks);
    take(b.pre, R * 4 * 4), take(b.post, R * 4 * 4), take(b.comb, R * 16 * 4);
    take(b.y, R * kDim * 2), take(b.xq, R * kDim), take(b.xs, R * kDim / 32);
    take(b.qa_r, R * 320 * 2), take(b.kvp_r, R * 128 * 2), take(b.qa, R * kQLora * 2), take(b.kvp, R * 512 * 2);
    take(b.qq, R * kQLora), take(b.qs, R * kQLora / 32), take(b.qb, R * 8192 * 2);
    take(b.so, R * kSplits * 16 * 512 * 4), take(b.sml, R * kSplits * 16 * 2 * 4), take(b.o, R * 8192 * 2);
    take(b.oq, R * 2048), take(b.os, R * 2048 / 32), take(b.part, R * kDim * 2), take(b.sub, R * kDim * 2);
    take(b.lg_r, R * 32 * 4), take(b.lg, R * kExperts * 4), take(b.idx, R * kTopKPad * 4), take(b.wts, R * kTopKPad * 4);
    take(b.ymoe, R * kDim * 4), take(b.moe_ws, dsk::moe_workspace_bytes());
    take(b.hx, R * kDim * 2), take(b.hxn, R * kDim * 2), take(b.logits, R * kVocabRank * 4), take(b.dl, R * kVocabRank * 4);
    take(b.emb, R * kMarkov * 2), take(b.cta, kMarkovCtas * sizeof(Cand2)), take(b.cand, 8 * sizeof(Cand2));
    take(b.pkt_cta, kMarkovCtas * sizeof(MarkovPkt)), take(b.pkt_out, 8 * sizeof(MarkovPkt));
    take(b.gcand, 8 * sizeof(Cand2)), take(b.graw4, 8 * kRanks * sizeof(Cand2)), take(b.counter, 4), take(b.ids, 8 * 4), take(b.conf, 16 * 4);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.arena, off));
      CUDA_CHECK(cudaMemset(b.arena, 0, off));
      base = static_cast<char*>(b.arena);
    }
  }
  ids_ = b.ids;
  conf_ = b.conf;
  {  // blk7: the block rows into device memory, read back (every rank the same environment)
    int* o;
    int got[2] = {-1, -1};
    CUDA_CHECK(cudaMalloc(&o, 8));
    nd_set_kernel<<<1, 1>>>(draft_rows(), draft_rows_batch());
    nd_get_kernel<<<1, 1>>>(o);
    CUDA_CHECK(cudaMemcpy(got, o, 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(o));
    if (got[0] != draft_rows() || got[1] != draft_rows_batch()) die("dspark::Draft: block rows %d %d on the device", got[0], got[1]);
    if (rank == 0)
      std::fprintf(stderr, "dspark: block rows %d (one session, DSGB10_DRAFT_MAX), %d (batch passes, DSGB10_DRAFT_MAXB; %d entries a narrow pass)\n",
                   got[0], got[1], batch_ents());
  }
  if (const char* v = getenv("DSPARK_VROWS")) {  // EXPERIMENT, bench only
    vrows_ = atoi(v);
    if (vrows_ < 64 || vrows_ > kVocabRank || vrows_ % 64) die("DSPARK_VROWS=%s", v);
  }
}

Draft::~Draft() {
  cudaFree(b_->arena);
  cudaFree(b_->probe_arena);
  cudaFree(b_->batch_arena);
  delete b_;
}

const float* Draft::logits() const { return b_->dl; }
const Cand2* Draft::gcand() const { return b_->gcand; }
attn::Window Draft::window(int b) const { return win(b, nullptr); }

void Draft::use_slot(int s) {
  if (s < 0 || s >= slots_) die("dspark::Draft: slot %d of %d", s, slots_);
  cur_ = s;
}

attn::Window Draft::win(int b, const int* slot) const {
  constexpr size_t kv = attn::kRing * 512, sc = attn::kRing * 16;
  attn::Window w = b_->ring[b];  // slot 0's
  if (slot && slots_ > 1) {
    w.slot = slot, w.kv_stride = kv, w.sc_stride = sc;
  } else {
    w.kv += cur_ * kv, w.sc += cur_ * sc;
  }
  return w;
}

namespace {
// tests: a Taps pointer gets a copy out, an Inject pointer is copied in (null: nothing, so no graph node)
void tap(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (dst) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void copy_in(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (src) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void tap_mix(float* dst, const float* pre, const float* post, const float* comb, cudaStream_t s) {
  if (!dst) return;
  CUDA_CHECK(cudaMemcpy2DAsync(dst, 24 * 4, pre, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 4, 24 * 4, post, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 8, 24 * 4, comb, 64, 64, kDraft, cudaMemcpyDeviceToDevice, s));
}
}  // namespace

void Draft::accept(const uint16_t* mh, const int* count, const int* pos0, cudaStream_t s, const int* slot,
                   const int* row0, int* start_out) {
  Buf& b = *b_;
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  tap(taps.main_hidden, mh, (size_t)kMaxAcc * kMainK * 2, s);
  launch(accept_prep_kernel, dim3(kMainK / 256, kMaxAcc), dim3(256), 0, s, true, mh, count, pos0, row0, b.hq, b.hs,
         start_out ? start_out : b.start);
  dsk::gemv_fp8(b.hq, b.hs, kMaxAcc, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8, s);
  const GatherSeg g{b.mp_r, 1280 * 2, b.mp, kDim * 2, 1280 * 2, kMaxAcc};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of main_proj's outputs
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.mkv_r + (size_t)i * kMaxAcc * 128, *full = b.mkv + (size_t)i * kMaxAcc * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, kMaxAcc};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
  }
  dsk::gemv_fp8_norm(bf(b.mp), bf(w_.main_norm), kEps, kMaxAcc, seg, kBlocks, kDim, c8k, s, bf(b.main_x));
  tap(taps.main_x, b.main_x, (size_t)kMaxAcc * kDim * 2, s);
  comm_->all_gather(gk, kBlocks, s);  // COLLECTIVE: all-gather of the 3 blocks' wkv(main_x)
  attn::kv_write_sets(sets, kMaxAcc, count, pos0, table_, true, s);
}

void Draft::accept_batch(const uint16_t* mh, const int* src_rows, const int* pos, const int* slot, const int* count,
                         int max_rows, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: accept_batch() before enable_batch()");
  if (max_rows != 8 && max_rows != 16) die("dspark::Draft: accept_batch max_rows=%d (expected 8 or 16)", max_rows);
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  launch(accept_batch_prep_kernel, dim3(kMainK / 256, max_rows), dim3(256), 0, s, true, mh, src_rows, count, b.ahq,
         b.ahs);
  dsk::gemv_fp8(b.ahq, b.ahs, max_rows, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.amp_r), c8, s);
  const GatherSeg g{b.amp_r, 1280 * 2, b.amp, kDim * 2, 1280 * 2, max_rows};
  comm_->all_gather(&g, 1, s);
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.amkv_r + (size_t)i * max_rows * 128, *full = b.amkv + (size_t)i * max_rows * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, max_rows};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
  }
  if (max_rows <= 8) {
    dsk::gemv_fp8_norm(bf(b.amp), bf(w_.main_norm), kEps, max_rows, seg, kBlocks, kDim, c8k, s, bf(b.amx));
  } else {
    dsk::rmsnorm(bf(b.amp), bf(w_.main_norm), max_rows, kDim, kEps, bf(b.amx), b.amx_q, b.amx_s, s);
    dsk::gemv_fp8_multi(b.amx_q, b.amx_s, max_rows, seg, kBlocks, kDim, c8k, s);
  }
  comm_->all_gather(gk, kBlocks, s);
  attn::kv_write_sets(sets, max_rows, count, nullptr, table_, true, s, pos);
}

// mHC before a sublayer: this rank's projection chunks, gathered (or, with the whole projection, all 40 here),
// then the mixes, the pre-mix with the previous sublayer's pre (pre_in = pre: read, then overwritten with this
// sublayer's), the norm and act_quant -> y, xq, xs
void Draft::mix(const uint16_t* x, const float* fn, const float* fn_all, const float* scale, const float* base,
                const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  const int nd = nd_cur_ ? nd_cur_ : draft_rows();
  const size_t chunk_bytes = (size_t)10 * nd * 25 * 4;  // this rank's 10 chunks of the rows
  if (fn_all) {
    attn::hc_project(x, nd, fn_all, 0, kHc * kDim, b.chunks, true, s, 0);
  } else {
    attn::hc_project(x, nd, fn, kDim * rank_, kDim * (rank_ + 1), b.chunks_r, true, s, kDim);
    const GatherSeg g{b.chunks_r, chunk_bytes, b.chunks, chunk_bytes, chunk_bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.chunks, kHcChunks, nd, scale, base, norm, b.pre, b.post, b.comb, b.y, b.xq, b.xs, true, s,
               b.pre);
}

void Draft::draft(const int* token, cudaStream_t s, const int* slot, int rows) {
  Buf& b = *b_;
  if (rows && (rows < 3 || rows > draft_rows())) die("dspark::Draft: draft() of %d rows", rows);
  const int nd = rows ? rows : draft_rows();
  nd_cur_ = nd;
  if (rows) nd_set1_kernel<<<1, 1, 0, s>>>(nd);  // this body's rows, before its kernels read them
  const size_t stream_bytes = (size_t)nd * kHc * kDim * 2;
  // wq_b and wo_b with two MMA tiles per warp (tunable via DSGB10_DRAFT_MT=qb,ob)
  int qb_mt = 2, ob_mt = 2;
  draft_mt_cfg(qb_mt, ob_mt);
  dsk::GemvCfg c8k{1, 1, 8}, cqb{qb_mt, 1, 8}, cob{ob_mt, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8}, ch{2, 1, 16}, ch8{2, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  static const bool use_compact3 = !getenv("DSGB10_MOE_COMPACT3") || atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  dsk::MoeCfg mc{};
  mc.down = 4;
  mc.compact3 = use_compact3;
  const size_t rows_bytes = (size_t)nd * kDim * 2;
  // the pass's prefetch sites (Comm::prefetch; nothing unless DSGB10_L2PF names "d:" budgets)
  auto pf_attn = [&](int site, const BlockW& w) {  // a block's attention weights, in the order it reads them
    const void* const p[4] = {w.wq_a, w.wkv, w.wq_b, w.wo_a};
    const size_t n[4] = {(size_t)320 * kDim, (size_t)128 * kDim, (size_t)8192 * kQLora, (size_t)2048 * 4096};
    comm_->prefetch(site, p, n, 4, s);
  };
  pf_attn(0, w_.b[0]);
  launch(draft_prep_kernel, dim3(nd), dim3(kDim / 8), 0, s, true, token, (const int*)b.start, w_.embed, b.xa,
         b.pos, b.lo, b.hi, b.pre, ids_);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: SWA over the window's last 128 main positions and the block itself
    copy_in(b.xa, inject.stream[i], stream_bytes, s);
    copy_in(b.pre, inject.pre[i], nd * 16, s);
    mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    tap_mix(taps.mix[i][0], b.pre, b.post, b.comb, s);
    tap(taps.attn_in[i], b.y, rows_bytes, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
    dsk::gemv_fp8_multi(b.xq, b.xs, nd, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.qa_r, 320 * 2, b.qa, kQLora * 2, 320 * 2, nd},
                            {b.kvp_r, 128 * 2, b.kvp, 512 * 2, 128 * 2, nd}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    tap(taps.qa[i], b.qa, (size_t)nd * kQLora * 2, s);
    attn::DecodePrep a;
    a.pos = b.pos, a.table = table_, a.qa = b.qa, a.q_norm = w.q_norm, a.qq = b.qq, a.qs = b.qs;
    a.kv_pre = b.kvp, a.kv_norm = w.kv_norm, a.win = win(i, slot);
    attn::decode_prep(a, nd, true, s);
    dsk::gemv_fp8(b.qq, b.qs, nd, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
    tap(taps.q_pre[i], b.qb, (size_t)nd * 8192 * 2, s);
    attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, nd, table_, win(i, slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.o, kSplits, {b.so, b.sml, kSplits}, s, true);
    tap(taps.attn_o[i], b.o, (size_t)nd * 8192 * 2, s);
    dsk::gemv_woa(bf(b.o), nd, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
    dsk::gemv_fp8(b.oq, b.os, nd, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
    {  // draft-pass prefetch site 1: the router rows and the shared expert, under the all-reduce and the FFN's mHC front
      const void* const p[4] = {w.gate_all, w.moe.sh_w1, w.moe.sh_w3, w.moe.sh_w2};
      const size_t n[4] = {w.gate_all ? (size_t)kExperts * kDim * 2 : 0, (size_t)576 * kDim, (size_t)576 * kDim,
                           (size_t)kDim * 576};
      comm_->prefetch(1, p, n, 4, s);
    }
    if (!comm_->all_reduce_hc(b.part, false, nd, b.xa, b.post, b.comb, b.xb, taps.attn_out[i] ? b.sub : nullptr, s)) {
      comm_->all_reduce(b.part, false, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.sub, b.xa, b.post, b.comb, nd, b.xb, s, true);
    }
    tap(taps.attn_out[i], b.sub, rows_bytes, s);
    tap(taps.mid[i], b.xb, stream_bytes, s);
    // ---- FFN sublayer: 128 experts, top-3, and the shared expert
    copy_in(b.xb, inject.mid[i], stream_bytes, s);
    copy_in(b.pre, inject.attn_pre[i], nd * 16, s);
    mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    tap_mix(taps.mix[i][1], b.pre, b.post, b.comb, s);
    tap(taps.ffn_in[i], b.y, rows_bytes, s);
    if (w.gate_all) {
      dsk::gemv_bf16(bf(b.y), nd, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.y), nd, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, nd};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    launch(router3_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
           b.wts, false);
    tap(taps.route_idx[i], b.idx, nd * kTopKPad * 4, s);
    tap(taps.route_w[i], b.wts, nd * kTopKPad * 4, s);
    dsk::moe(b.xq, b.xs, nd, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
    if (i + 1 < kBlocks) {  // draft-pass prefetch site 2: the next block's attention weights, under the all-reduce and its mHC front
      pf_attn(2, w_.b[i + 1]);
    } else {  // draft-pass prefetch site 3: the head the pass reads (the same choice as below)
      const void* const p[1] = {w_.head4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t n[1] = {w_.head4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, p, n, 1, s);
    }
    if (!comm_->all_reduce_hc(b.ymoe, true, nd, b.xb, b.post, b.comb, b.xa, taps.ffn_out[i] ? b.sub : nullptr, s)) {
      comm_->all_reduce(b.ymoe, true, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.sub, b.xb, b.post, b.comb, nd, b.xa, s, true);
    }
    tap(taps.ffn_out[i], b.sub, rows_bytes, s);
    tap(taps.out[i], b.xa, stream_bytes, s);
  }
  // ---- head: hc_pre with the last pre-mix, norm, the vocab slice; the Markov chain; the confidence head
  copy_in(b.xa, inject.head_stream, stream_bytes, s);
  copy_in(b.pre, inject.head_pre, nd * 16, s);
  attn::hc_pre(b.xa, b.pre, nd, w_.norm, b.hxn, b.hx, s, true);
  tap(taps.head_x, b.hx, rows_bytes, s);
  tap(taps.head_xn, b.hxn, rows_bytes, s);
  if (w_.head4)  // ch8's wk: the FP8 kernel's sums, on the MXFP4 values
    dsk::gemv_fp4w_f32(bf(b.hxn), nd, w_.head4, w_.head4_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head8)
    dsk::gemv_fp8w_f32(bf(b.hxn), nd, w_.head8, w_.head8_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head_coded)
    dsk::gemv_bf16x(bf(b.hxn), nd, w_.head_coded, kVocabRank, kDim, b.logits, nullptr, ch, s);
  else
    dsk::gemv_bf16(bf(b.hxn), nd, w_.head, kVocabRank, kDim, b.logits, nullptr, ch, false, s);
  tap(taps.logits, b.logits, (size_t)nd * kVocabRank * 4, s);
  static const bool cf_gumbel = getenv("DSGB10_CF_GUMBEL") && atoi(getenv("DSGB10_CF_GUMBEL")) != 0;
  static const int cf_gmlp = getenv("DSGB10_CF_GUMBEL_MLP") ? atoi(getenv("DSGB10_CF_GUMBEL_MLP")) : 2;
  static const bool markov_pkt_env = getenv("DSGB10_MARKOV_PKT") && atoi(getenv("DSGB10_MARKOV_PKT")) != 0;
  static const bool use_top8 = getenv("DSGB10_TOP8") && atoi(getenv("DSGB10_TOP8")) != 0;
  const bool use_pkt = markov_pkt_env && comm_->has_markov_pkt() && w_.markov8 && cf_w_ && !cpl_ && !cf_gumbel &&
                       !taps.bias && !taps.logits && vrows_ == kVocabRank;
  const Cand2* raw4_ptr = use_top8 ? b.graw4 : nullptr;
  for (int j = 0; j < nd; ++j) {
    if (use_pkt) {
      launch(markov_pkt_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand,
             inject.ids, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.logits, b.emb, b.pkt_cta,
             b.pkt_out, b.counter, (const int*)b.start, top2_samp_, top2_cfg_);
      comm_->markov_reduce_rows(b.pkt_out + j, b.gcand + j, cf_grec_, nd, j, 1, s);
    } else {
      launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
             true, j, (const int*)ids_, (const Cand2*)b.gcand, raw4_ptr, inject.ids, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.dl, taps.bias, b.emb,
             b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_, (const int*)b.start, cpl_td_,
             top2_samp_, top2_cfg_);
      comm_->argmax2(b.cand + j, b.gcand + j, s, use_top8 ? b.graw4 + j * kRanks : nullptr);  // COLLECTIVE (16 B)
    }
  }
  tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
         w_.conf, (const Cand2*)b.gcand, use_pkt ? (const Cand2*)nullptr : raw4_ptr, ids_, conf_, (const int*)nullptr,
         cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0], cpl_cfb_[1], (const int*)b.start, top2_samp_, top2_cfg_);
  if (cf_w_) {  // stack4 + neon v4: confidence MLP + exact-Gumbel residual survival head
    if (!use_pkt) {
      launch(cf_scan_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.dl, kVocabRank * rank_, cf_rec_, cpl_,
             (const int*)b.start, cpl_td_, cf_gumbel);
      const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
      comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' (max, second, sum exp) per depth
    }
    launch(cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_, (const float*)cf_w_,
           (const Cand2*)b.gcand, (const int*)ids_, conf_, cf_dbg_, cf_raw_, cf_tail_[0], cf_tail_[1],
           (cpl_cf_on_ || cf_res_.on || cpl_) ? cpl_ : nullptr, samp_, (const int*)b.start, cf_gmlp, cpl_td_,
           cpl_cf_on_ ? cpl_cf_[0] : 1.f, cpl_cf_on_ ? cpl_cf_[1] : 0.f, cf_res_);
  }
  comm_->prefetch_join(s);
}

void Draft::set_couple(const NoiseSamp* samp, const float* td) {
  if (!samp) die("dspark::Draft: set_couple without the sessions' sampling");
  for (int j = 0; j < kDraft; ++j) {
    if (!(td[j] > 0.f)) die("dspark::Draft: set_couple: Td[%d] = %g", j, td[j]);
    cpl_td_.inv[j] = 1.f / td[j];
  }
  cpl_ = samp;
  auto ab = [](const char* name, float* v) {
    const char* e = getenv(name);
    if (!e || !*e) return false;
    if (std::sscanf(e, "%f,%f", &v[0], &v[1]) != 2) die("%s=%s: A,B", name, e);
    return !(v[0] == 1.f && v[1] == 0.f);
  };
  cpl_cf_on_ = ab("DSGB10_GCOUPLE_CF", cpl_cf_);
  cpl_cfb_on_ = ab("DSGB10_GCOUPLE_CFB", cpl_cfb_);
  if (const char* e = getenv("DSGB10_CF_RES"); e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0) {
    CfRes r{};
    const int got = std::sscanf(e, "%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f",
                                &r.w_lg, &r.w_gm, &r.w_loggm, &r.w_gap, &r.w_gaps, &r.w_mode, &r.w_pgap,
                                &r.b[0], &r.b[1], &r.b[2], &r.b[3], &r.b[4]);
    if (got != 12) die("DSGB10_CF_RES=%s: expected 12 floats (w_lg,w_gm,w_loggm,w_gap,w_gaps,w_mode,w_pgap,b0..b4)", e);
    r.on = 1;
    cf_res_ = r;
    if (rank_ == 0)
      std::fprintf(stderr, "dspark: Gumbel-aware residual hazard calibrator on (DSGB10_CF_RES): w_lg=%.3f w_gm=%.3f w_loggm=%.3f w_gap=%.3f w_gaps=%.3f w_mode=%.3f w_pgap=%.3f b=[%.3f %.3f %.3f %.3f %.3f]\n",
                   r.w_lg, r.w_gm, r.w_loggm, r.w_gap, r.w_gaps, r.w_mode, r.w_pgap, r.b[0], r.b[1], r.b[2], r.b[3], r.b[4]);
  }
  if (rank_ == 0 && (cpl_cf_on_ || cpl_cfb_on_))
    std::fprintf(stderr, "dspark: coupled drafts' gate logit A lg + B: one-session MLP %g, %g (DSGB10_GCOUPLE_CF); shipped head %g, %g (DSGB10_GCOUPLE_CFB)\n",
                 cpl_cf_[0], cpl_cf_[1], cpl_cfb_[0], cpl_cfb_[1]);
}

void Draft::enable_cf(const float* w, int dbg) {
  if (cf_w_) return;
  CUDA_CHECK(cudaMalloc(&cf_w_, kCfWords * 4));
  CUDA_CHECK(cudaMemcpy(cf_w_, w, kCfWords * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&cf_rec_, kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_grec_, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_rec_, 0, kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_grec_, 0, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_raw_, 32 * 4));
  CUDA_CHECK(cudaMemset(cf_raw_, 0, 32 * 4));
  cf_dbg_ = dbg;
  if (const char* e = getenv("DSGB10_CF_TAIL"))
    if (std::sscanf(e, "%f,%f", &cf_tail_[0], &cf_tail_[1]) != 2) die("DSGB10_CF_TAIL=%s: A,B", e);
}

// ---- B3 phase 2a: one pass over several entries (docs/batching.md) ------------------------------------------------
// draft() over a pass's rows, side by side, in the batch buffers: the same launches with rows = kDraft n and the
// kernels' row dimension (an activation row per MMA lane group; hc_mix, decode_prep and the attention a CTA per
// row; the MoE's union of the rows' experts with each row's own sum), so each row's arithmetic is draft()'s for it
// alone (dspark.h). No taps or injects here (the tests take draft()).

void Draft::enable_batch() {
  Buf& b = *b_;
  if (b.batch_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  // wide64: sized for the one-pass drafter's kWideRows rows of kWideEnts entries; C: a pass's candidates [kDraft][16]
  constexpr size_t R = kWideRows, E = kWideEnts, C = kDraft * kCandStride;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.bstart, kMaxEnts * 4), take(b.bids, kMaxEnts * 8 * 4), take(b.bconf, kMaxEnts * 16 * 4);
    take(b.bpos, R * 4), take(b.blo, R * 4), take(b.bhi, R * 4);
    take(b.bxa, R * kHc * kDim * 2), take(b.bxb, R * kHc * kDim * 2);
    take(b.bchunks_r, 10 * R * 25 * 4), take(b.bchunks, kHcChunks * R * 25 * 4);
    take(b.bpre, R * 4 * 4), take(b.bpost, R * 4 * 4), take(b.bcomb, R * 16 * 4);
    take(b.by, R * kDim * 2), take(b.bxq, R * kDim), take(b.bxs, R * kDim / 32);
    take(b.bqa_r, R * 320 * 2), take(b.bkvp_r, R * 128 * 2), take(b.bqa, R * kQLora * 2), take(b.bkvp, R * 512 * 2);
    take(b.bqq, R * kQLora), take(b.bqs, R * kQLora / 32), take(b.bqb, R * 8192 * 2);
    take(b.bso, R * kSplits * 16 * 512 * 4), take(b.bsml, R * kSplits * 16 * 2 * 4), take(b.bo, R * 8192 * 2);
    take(b.boq, R * 2048), take(b.bos, R * 2048 / 32), take(b.bpart, R * kDim * 2), take(b.bsub, R * kDim * 2);
    take(b.blg_r, R * 32 * 4), take(b.blg, R * kExperts * 4), take(b.bidx, R * kTopKPad * 4), take(b.bwts, R * kTopKPad * 4);
    take(b.bymoe, R * kDim * 4), take(b.bmoe_ws, dsk::moe_workspace_bytes());
    take(b.bhx, R * kDim * 2), take(b.bhxn, R * kDim * 2), take(b.blogits, R * kVocabRank * 4), take(b.bdl, R * kVocabRank * 4);
    take(b.bemb, R * kMarkov * 2), take(b.bcta, E * kMarkovCtas * sizeof(Cand2)), take(b.bcand, C * sizeof(Cand2));
    take(b.bpkt_cta, E * kMarkovCtas * sizeof(MarkovPkt)), take(b.bpkt_out, C * sizeof(MarkovPkt));
    take(b.bgcand, C * sizeof(Cand2)), take(b.bgraw4, C * kRanks * sizeof(Cand2)), take(b.bcounter, E * 4);
    take(b.bpws, std::max(dsk::moe_prefill_workspace_bytes(kWideRows, kExperts), dsk::moe_rows_workspace_bytes()));
    // neon: batched accept (16 rows) and batch CF MLP scratch
    constexpr size_t BA = 16;
    take(b.ahq, BA * kMainK), take(b.ahs, BA * kMainK / 32);
    take(b.amp_r, BA * 1280 * 2), take(b.amp, BA * kDim * 2), take(b.amx, BA * kDim * 2);
    take(b.amx_q, BA * kDim), take(b.amx_s, BA * kDim / 32);
    take(b.amkv_r, kBlocks * BA * 128 * 2), take(b.amkv, kBlocks * BA * 512 * 2);
    take(b.bcf_rec, E * kDraft * 16), take(b.bcf_grec, kRanks * E * kDraft * 16);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.batch_arena, off));
      CUDA_CHECK(cudaMemset(b.batch_arena, 0, off));
      base = static_cast<char*>(b.batch_arena);
    }
  }
}

int* Draft::batch_start() const {
  if (!b_->batch_arena) die("dspark::Draft: batch_start() before enable_batch()");
  return b_->bstart;
}
const int* Draft::batch_ids(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_ids(%d)", k);
  return b_->bids + 8 * k;
}
const float* Draft::batch_confidence(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_confidence(%d)", k);
  return b_->bconf + 16 * k;
}

void Draft::bmix(const uint16_t* x, int rows, const float* fn, const float* fn_all, const float* scale,
                 const float* base, const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  if (fn_all) {
    attn::hc_project(x, rows, fn_all, 0, kHc * kDim, b.bchunks, true, s, 0);
  } else {
    attn::hc_project(x, rows, fn, kDim * rank_, kDim * (rank_ + 1), b.bchunks_r, true, s, kDim);
    const size_t bytes = (size_t)10 * rows * 25 * 4;  // this rank's 10 chunks of the rows
    const GatherSeg g{b.bchunks_r, bytes, b.bchunks, bytes, bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.bchunks, kHcChunks, rows, scale, base, norm, b.bpre, b.bpost, b.bcomb, b.by, b.bxq, b.bxs, true,
               s, b.bpre);
}

void Draft::draft_batch(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: draft_batch() before enable_batch()");
  if (p.n < 1 || p.n > kWideEnts || !p.ent || !p.tok || p.tok_stride < 1 || !p.slot)
    die("dspark::Draft: draft_batch of %d entries (1..%d, with tokens and a slot table)", p.n, kWideEnts);
  static const bool force_wide = getenv("DSGB10_DRAFT_FORCE_WIDE") && atoi(getenv("DSGB10_DRAFT_FORCE_WIDE")) != 0;
  if (p.n > batch_ents() || (force_wide && p.n >= 2)) return draft_batch_wide(p, s);
  const int ndb = draft_rows_batch();
  const int R = ndb * p.n;
  // draft()'s configs: the same k order, split-K slices and folds per output
  int qb_mt = 2, ob_mt = 2;
  draft_mt_cfg(qb_mt, ob_mt);
  dsk::GemvCfg c8k{1, 1, 8}, cqb{qb_mt, 1, 8}, cob{ob_mt, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  static const bool use_compact3 = !getenv("DSGB10_MOE_COMPACT3") || atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  dsk::MoeCfg mc{};
  mc.down = 4;
  mc.compact3 = use_compact3;
  auto pf_attn = [&](int site, const BlockW& w) {
    const void* const p0[4] = {w.wq_a, w.wkv, w.wq_b, w.wo_a};
    const size_t n0[4] = {(size_t)320 * kDim, (size_t)128 * kDim, (size_t)8192 * kQLora, (size_t)2048 * 4096};
    comm_->prefetch(site, p0, n0, 4, s);
  };
  pf_attn(0, w_.b[0]);
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: each row's SWA over its own window's last 128 main positions and its block
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
    dsk::gemv_fp8_multi(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    attn::DecodePrep a;
    a.pos = b.bpos, a.table = table_, a.qa = b.bqa, a.q_norm = w.q_norm, a.qq = b.bqq, a.qs = b.bqs;
    a.kv_pre = b.bkvp, a.kv_norm = w.kv_norm, a.win = win(i, p.slot);
    attn::decode_prep(a, R, true, s);
    dsk::gemv_fp8(b.bqq, b.bqs, R, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb), cqb, s);
    attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.bo, kSplits, {b.bso, b.bsml, kSplits}, s, true);
    dsk::gemv_woa(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.boq, b.bos);
    dsk::gemv_fp8(b.boq, b.bos, R, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.bpart), cob, s);
    {
      const void* const pp[4] = {w.gate_all, w.moe.sh_w1, w.moe.sh_w3, w.moe.sh_w2};
      const size_t nn[4] = {w.gate_all ? (size_t)kExperts * kDim * 2 : 0, (size_t)576 * kDim, (size_t)576 * kDim,
                            (size_t)kDim * 576};
      comm_->prefetch(1, pp, nn, 4, s);
    }
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, nullptr, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    // ---- FFN sublayer: 128 experts, top-3 per row, and the shared expert
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (w.gate_all) {
      dsk::gemv_bf16(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.by), R, w.gate, 32, kDim, b.blg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.blg_r, 32 * 4, b.blg, kExperts * 4, 32 * 4, R};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
           b.bwts, false);
    dsk::moe(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bmoe_ws, b.bymoe, mc, s);
    if (i + 1 < kBlocks) {
      pf_attn(2, w_.b[i + 1]);
    } else {
      const bool use4 = w_.head4 && (R <= head4_max_r() || p.n == 1 || !w_.head8);
      const void* const pp[1] = {use4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t nn[1] = {use4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, pp, nn, 1, s);
    }
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, nullptr, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, s);
}

// The head of a pass (either kind): hc_pre with the last pre-mix, norm, the vocab slice; each entry's Markov chain;
// the confidence head.
void Draft::draft_batch_head(const BatchPass& p, int R, cudaStream_t s) {
  Buf& b = *b_;
  const int ndb = draft_rows_batch(), brows = batch_rows();
  dsk::GemvCfg ch{2, 1, 16}, ch8{2, 1, 8};
  attn::hc_pre(b.bxa, b.bpre, R, w_.norm, b.bhxn, b.bhx, s, true);
  // Batched HEAD4 (k_gemv_fp4w supports R <= 32 in 1 call: R<=8, R<=16, R<=32) controlled by DSGB10_HEAD4_MAX_R.
  const bool use4 = w_.head4 && (R <= head4_max_r() || p.n == 1 || !w_.head8);
  if (use4) {
    for (int r0 = 0; r0 < R; r0 += 32) {
      const int m = std::min(32, R - r0);
      dsk::gemv_fp4w_f32(bf(b.bhxn) + (size_t)r0 * kDim, m, w_.head4, w_.head4_s, vrows_, kDim,
                         b.blogits + (size_t)r0 * kVocabRank, ch8, s);
    }
  } else if (w_.head8 && R > brows && vrows_ == kVocabRank) {
    // wide64: the FP8 head as one GEMM over every entry's rows (the head read once, not once per 3 entries)
    dsk::gemm_fp8w_f32_p(bf(b.bhxn), R, w_.head8, w_.head8_s, kVocabRank, kDim, b.blogits, s);
  } else {
    for (int r0 = 0; r0 < R; r0 += brows) {  // calls of at most 3 entries (the GEMVs' 16 rows)
      const int m = std::min(brows, R - r0);
      const __nv_bfloat16* hx = bf(b.bhxn) + (size_t)r0 * kDim;
      float* lo = b.blogits + (size_t)r0 * kVocabRank;
      if (w_.head8) dsk::gemv_fp8w_f32(hx, m, w_.head8, w_.head8_s, vrows_, kDim, lo, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(hx, m, w_.head_coded, kVocabRank, kDim, lo, nullptr, ch, s);
      else dsk::gemv_bf16(hx, m, w_.head, kVocabRank, kDim, lo, nullptr, ch, false, s);
    }
  }
  static const bool markov_fixed = !getenv("DSGB10_MARKOV_FIXED") || atoi(getenv("DSGB10_MARKOV_FIXED")) != 0;
  static const bool cf_batch = !getenv("DSGB10_CF_BATCH") || atoi(getenv("DSGB10_CF_BATCH")) != 0;
  static const bool cf_gumbel = getenv("DSGB10_CF_GUMBEL") && atoi(getenv("DSGB10_CF_GUMBEL")) != 0;
  static const int cf_gmlp = getenv("DSGB10_CF_GUMBEL_MLP") ? atoi(getenv("DSGB10_CF_GUMBEL_MLP")) : 2;
  static const bool markov_pkt_env = getenv("DSGB10_MARKOV_PKT") && atoi(getenv("DSGB10_MARKOV_PKT")) != 0;
  static const bool use_top8 = getenv("DSGB10_TOP8") && atoi(getenv("DSGB10_TOP8")) != 0;
  const bool use_bpkt = markov_pkt_env && comm_->has_markov_pkt() && w_.markov8 && cf_w_ && cf_batch && !cpl_ &&
                        !cf_gumbel && vrows_ == kVocabRank && p.n >= 1 && p.n <= 4;
  const Cand2* braw4_ptr = use_top8 ? b.bgraw4 : nullptr;
  for (int j = 0; j < ndb; ++j) {
    if (use_bpkt) {
      if (p.n == 1)
        launch(markov_batch_pkt_fixed<1>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits, b.bemb,
               b.bpkt_cta, b.bpkt_out, b.bcounter, p.ent, (const int*)b.bstart, top2_samp_, top2_cfg_);
      else if (p.n == 2)
        launch(markov_batch_pkt_fixed<2>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits, b.bemb,
               b.bpkt_cta, b.bpkt_out, b.bcounter, p.ent, (const int*)b.bstart, top2_samp_, top2_cfg_);
      else if (p.n == 3)
        launch(markov_batch_pkt_fixed<3>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits, b.bemb,
               b.bpkt_cta, b.bpkt_out, b.bcounter, p.ent, (const int*)b.bstart, top2_samp_, top2_cfg_);
      else
        launch(markov_batch_pkt_fixed<4>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits, b.bemb,
               b.bpkt_cta, b.bpkt_out, b.bcounter, p.ent, (const int*)b.bstart, top2_samp_, top2_cfg_);
      comm_->markov_reduce_rows(b.bpkt_out + j * kCandStride, b.bgcand + j * kCandStride, b.bcf_grec, ndb, j, p.n, s);
    } else {
      if (w_.markov8 && markov_fixed && p.n == 2) {
        launch(markov_batch_fixed<2>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               b.bdl, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart,
               cpl_td_, top2_samp_, top2_cfg_);
      } else if (w_.markov8 && markov_fixed && p.n == 3) {
        launch(markov_batch_fixed<3>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               b.bdl, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart,
               cpl_td_, top2_samp_, top2_cfg_);
      } else if (w_.markov8 && markov_fixed && p.n == 4) {
        launch(markov_batch_fixed<4>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               b.bdl, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart,
               cpl_td_, top2_samp_, top2_cfg_);
      } else if (w_.markov8 && p.n >= 2 && p.n <= 4) {
        launch(markov_batch_kernel<4>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, p.n, (const int*)b.bids,
               (const Cand2*)b.bgcand, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               b.bdl, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart,
               cpl_td_, top2_samp_, top2_cfg_);
      } else if (w_.markov8 && p.n > 4) {
        launch(markov_batch_kernel<kWideEnts>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, p.n, (const int*)b.bids,
               (const Cand2*)b.bgcand, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               b.bdl, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart,
               cpl_td_, top2_samp_, top2_cfg_);
      } else {
        launch(w_.markov8 ? markov_kernel<true, true> : markov_kernel<false, true>, dim3(vrows_ / 64, p.n), dim3(256), 0,
               s, true, j, (const int*)b.bids, (const Cand2*)b.bgcand, braw4_ptr, (const int*)nullptr, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.blogits, b.bdl, (float*)nullptr,
               b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_,
               top2_samp_, top2_cfg_);
      }
      comm_->argmax2_rows(b.bcand + j * kCandStride, b.bgcand + j * kCandStride, p.n, s,
                          use_top8 ? b.bgraw4 + (size_t)j * kCandStride * kRanks : nullptr);  // COLLECTIVE (16 B/entry)
    }
  }
  launch(conf_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx, (const uint16_t*)b.bemb,
         w_.conf, (const Cand2*)b.bgcand, use_bpkt ? (const Cand2*)nullptr : braw4_ptr, b.bids, b.bconf, p.ent,
         cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0], cpl_cfb_[1], (const int*)b.bstart, top2_samp_, top2_cfg_);
  if (cf_w_ && cf_batch) {
    if (!use_bpkt) {
      launch(cf_scan_batch_kernel, dim3(ndb, p.n), dim3(1024), 0, s, true, (const float*)b.bdl, kVocabRank * rank_,
             b.bcf_rec, p.ent, cpl_, (const int*)b.bstart, cpl_td_, cf_gumbel);
      const size_t bytes = (size_t)p.n * ndb * 16;
      const GatherSeg g{b.bcf_rec, bytes, b.bcf_grec, bytes, bytes, 1};
      comm_->all_gather(&g, 1, s);
    }
    launch(cf_mlp_batch_kernel, dim3(p.n), dim3(32), 0, s, true, (const float*)b.bcf_grec, p.n, (const float*)cf_w_,
           (const Cand2*)b.bgcand, (const int*)b.bids, b.bconf, p.ent, cf_tail_[0], cf_tail_[1],
           (cpl_cf_on_ || cf_res_.on || cpl_) ? cpl_ : nullptr, samp_, (const int*)b.bstart, cf_gmlp, cpl_td_,
           cpl_cf_on_ ? cpl_cf_[0] : 1.f, cpl_cf_on_ ? cpl_cf_[1] : 0.f, cf_res_);
  }
  comm_->prefetch_join(s);
}

// wide64, the one-pass drafter: every entry's rows in one pass (up to kWideEnts entries, kWideRows rows), the dense
// projections as prefill GEMMs and the MoE as moe_prefill, so each weight is read once for all the entries instead of
// once per 3. decode_prep runs in calls of 3 entries (its 16 rows); everything else takes the pass's rows at once.
// Each row is still its own (no cross-row sums), within ~1 ulp of the 15-row pass: the drafts may differ, the
// tokens of a spec decode cannot (the target verifies every one).
void Draft::draft_batch_wide(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  const int ndb = draft_rows_batch(), brows = batch_rows();
  const int R = ndb * p.n;
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  // DSGB10_DRAFT1_GEMM=0: wq_b, wo_a and wo_b as the narrow pass's GEMV calls too (only the MoE and head wide)
  static const bool gemm = !getenv("DSGB10_DRAFT1_GEMM") || atoi(getenv("DSGB10_DRAFT1_GEMM")) != 0;
  // DSGB10_DRAFT1_RG: 0=legacy moe_prefill+r0-loops, 1=moe_rows+gemv_*_rows for wq_a/wkv/gate, 2=also wq_b/wo_a/wo_b (default)
  static const int rg = getenv("DSGB10_DRAFT1_RG") ? atoi(getenv("DSGB10_DRAFT1_RG")) : 2;
  const bool use_rg = rg >= 1 && R <= 64;
  const bool use_rg_proj = rg >= 2 && R <= 64;
  auto pf_attn = [&](int site, const BlockW& w) {
    const void* const p0[4] = {w.wq_a, w.wkv, w.wq_b, w.wo_a};
    const size_t n0[4] = {(size_t)320 * kDim, (size_t)128 * kDim, (size_t)8192 * kQLora, (size_t)2048 * 4096};
    comm_->prefetch(site, p0, n0, 4, s);
  };
  pf_attn(0, w_.b[0]);
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    if (use_rg) {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
      dsk::gemv_fp8_rows(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {  // small matrices: the narrow pass's GEMV calls (its bits)
        const int m = std::min(brows, R - r0);
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r) + (size_t)r0 * 320, 320},
                                    {w.wkv, w.wkv_s, bf(b.bkvp_r) + (size_t)r0 * 128, 128}};
        dsk::gemv_fp8_multi(b.bxq + (size_t)r0 * kDim, b.bxs + (size_t)r0 * (kDim / 32), m, seg, 2, kDim, c8k, s);
      }
    }
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    for (int r0 = 0; r0 < R; r0 += brows) {
      const int m = std::min(brows, R - r0);
      attn::DecodePrep a;
      a.pos = b.bpos + r0, a.table = table_, a.qa = b.bqa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
      a.qq = b.bqq + (size_t)r0 * kQLora, a.qs = b.bqs + (size_t)r0 * (kQLora / 32);
      a.kv_pre = b.bkvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, p.slot + r0);
      attn::decode_prep(a, m, true, s);
    }
    if (use_rg_proj) {
      const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
      dsk::gemv_fp8_rows(b.bqq, b.bqs, R, &qb, 1, kQLora, cqb, s);
    } else if (gemm) {
      const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
      dsk::gemm_fp8_p(b.bqq, b.bqs, R, &qb, 1, kQLora, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows)
        dsk::gemv_fp8(b.bqq + (size_t)r0 * kQLora, b.bqs + (size_t)r0 * (kQLora / 32), std::min(brows, R - r0),
                      w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb) + (size_t)r0 * 8192, cqb, s);
    }
    attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.bo, kSplits, {b.bso, b.bsml, kSplits}, s, true);
    if (use_rg_proj) {
      dsk::gemv_woa_rows(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, s, b.boq, b.bos);
      const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
      dsk::gemv_fp8_rows(b.boq, b.bos, R, &ob, 1, 2048, cob, s);
    } else if (gemm) {
      dsk::gemm_woa_p(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, b.boq, b.bos, s);
      const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
      dsk::gemm_fp8_p(b.boq, b.bos, R, &ob, 1, 2048, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {
        const int m = std::min(brows, R - r0);
        dsk::gemv_woa(bf(b.bo) + (size_t)r0 * 8192, m, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s,
                      b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32));
        dsk::gemv_fp8(b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32), m, w.wo_b, w.wo_b_s, kDim, 2048,
                      bf(b.bpart) + (size_t)r0 * kDim, cob, s);
      }
    }
    {
      const void* const pp[4] = {w.gate_all, w.moe.sh_w1, w.moe.sh_w3, w.moe.sh_w2};
      const size_t nn[4] = {w.gate_all ? (size_t)kExperts * kDim * 2 : 0, (size_t)576 * kDim, (size_t)576 * kDim,
                            (size_t)kDim * 576};
      comm_->prefetch(1, pp, nn, 4, s);
    }
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, nullptr, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (!w.gate_all) die("dspark::Draft: the wide pass needs the whole router (gate_all)");
    if (use_rg) {
      dsk::gemv_bf16_rows(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, cg, s);
      launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
             b.bwts, false);
      dsk::moe_rows(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bpws, b.bymoe, s, 0, true);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows)  // 1.3 MB: the narrow pass's GEMV calls
        dsk::gemv_bf16(bf(b.by) + (size_t)r0 * kDim, std::min(brows, R - r0), w.gate_all, kExperts, kDim,
                       b.blg + (size_t)r0 * kExperts, nullptr, cg, false, s);
      launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
             b.bwts, true);
      dsk::moe_prefill(b.bxq, b.bxs, R, b.bidx, b.bwts, kExperts, w.moe, b.bpws, b.bymoe, s);
    }
    if (i + 1 < kBlocks) {
      pf_attn(2, w_.b[i + 1]);
    } else {
      const bool use4 = w_.head4 && (R <= head4_max_r() || p.n == 1 || !w_.head8);
      const void* const pp[1] = {use4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t nn[1] = {use4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, pp, nn, 1, s);
    }
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, nullptr, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, s);
}

// ---- EXPERIMENT, bench only: the probe --------------------------------------------------------------------------

void Draft::enable_probe() {
  Buf& b = *b_;
  if (b.probe_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.pr_forced, 8 * 4), take(b.pr_ids, 8 * 4), take(b.pr_dl, (size_t)kDraft * kVocabRank * 4);
    take(b.pr_conf, 16 * 4), take(b.pr_rec, kProbeBytes), take(b.pr_grec, kRanks * kProbeBytes);
    take(b.pr_emb, kDraft * kMarkov * 2), take(b.pr_cand, 8 * sizeof(Cand2)), take(b.pr_out, sizeof(ProbeOut));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.probe_arena, off));
      CUDA_CHECK(cudaMemset(b.probe_arena, 0, off));
      base = static_cast<char*>(b.probe_arena);
    }
  }
}

const ProbeOut* Draft::probe_out() const { return b_->pr_out; }

// The Markov chain along the path into the probe's own buffers (the CTA candidates and the counter are
// draft()'s scratch, free again once its chain is done), then each rank's record, gathered, merged.
void Draft::probe(const int* path, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.probe_arena) die("dspark::Draft: probe() before enable_probe()");
  const int vbase = kVocabRank * rank_;
  launch(probe_prep_kernel, dim3(1), dim3(32), 0, s, true, (const int*)ids_, path, b.pr_forced);
  const int nd = draft_rows();
  for (int j = 0; j < nd; ++j)
    launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(kMarkovCtas), dim3(256), 0, s,
           true, j, (const int*)ids_, (const Cand2*)b.gcand, (const Cand2*)nullptr, (const int*)b.pr_forced,
           w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.pr_dl,
           nullptr, b.pr_emb, b.cta, b.pr_cand, b.counter, vbase, (const int*)nullptr, (const NoiseSamp*)nullptr,
           (const int*)nullptr, CoupleTd{}, (const NoiseSamp*)nullptr, Top2Cfg{});
  launch(probe_topk_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.pr_dl, path, vbase, b.pr_rec);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.pr_emb,
         w_.conf, (const Cand2*)b.pr_cand, (const Cand2*)nullptr, b.pr_ids, b.pr_conf, (const int*)nullptr,
         (const NoiseSamp*)nullptr, 1.f, 0.f, (const int*)nullptr, (const NoiseSamp*)nullptr, Top2Cfg{});
  const GatherSeg g{b.pr_rec, kProbeBytes, b.pr_grec, kProbeBytes, kProbeBytes, 1};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' probe records
  launch(probe_merge_kernel, dim3(1), dim3(32), 0, s, true, (const float*)b.pr_grec, path, (const float*)b.pr_conf,
         b.pr_out);
}

}  // namespace dspark
