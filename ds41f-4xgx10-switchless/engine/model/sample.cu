// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's 32320 logits of the row to a RowCand, the consumer half picks the token from the
// four RowCands in rank order, so every rank picks the same one.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "attn/launch.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/spec_batch.h"

namespace model::ops {
namespace {

constexpr int kThreads = 1024;
constexpr int kVec = kVocabPart / 4;  // float4 per row
static_assert(kVocabPart % 4 == 0, "vocab part");

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  float tlo;       // certified top-p: lower-bound pruned tail sum exp (scaled to M_lo)
  float thi;       // certified top-p: upper-bound pruned tail sum exp (scaled to M_lo)
  float tu;        // certified top-p: max pruned upper bound
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
struct CompactCand {  // compact per-row exchange when no row in the step needs candidates (!any_cand)
  float m;
  int32_t mi;
  float z;
  float gv;
  int32_t gi;
  float gl;
  float dl;
  int32_t pad_;
};
static_assert(sizeof(CompactCand) == 32, "CompactCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
// a rank's contribution: the control word and a RowCand per block (RB = sample's max_rows: kLowRows or kMaxRows)
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;
constexpr int kCompactChunks = sizeof(CompactCand) / 16;

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float unit(uint64_t h) {
  return fminf(((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}
__device__ __forceinline__ float gumbel(uint64_t h) {
  const float x = fminf(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-x));
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// Block reductions (fixed order, the result in every thread).
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}
__device__ float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}
__device__ float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is below 256 (within 64 of the max).
__device__ __forceinline__ int bin_of(float m, float l) {
  const float d = (m - l) * 4.f;
  return d < 256.f ? (int)d : 256;
}

// RB rows (the step's at most RB): the instance of kLowRows is the kernel of before B4, launch and bytes alike,
// the one of kDecodeRows serves steps of 9..16 rows; both a block per row (G = RB). wide64: kMaxRows rows in G = 16
// blocks (a kernel that waits must have every block resident), block g taking rows g, g + 16, .. in turn, each row
// by the same arithmetic.
template <int RB>
constexpr int sample_grid() { return RB < 16 ? RB : 16; }
template <int RB>
__global__ void __launch_bounds__(kThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                     const StepIn* in, const uint32_t* ctl, SampleOut* outs,
                                                     int32_t* fb, uint32_t* counter, SpecState* ss, float relax,
                                                     float lpmin, CertSample cert) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  __shared__ __align__(16) RowCand all[PER][kRanks];
  __shared__ float uv[kRanks * kCand];
  __shared__ int ui[kRanks * kCand];
  __shared__ uint32_t s_ctl;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  const bool cert_on = cert.active != nullptr && (*cert.active != 0u);
  // Check whether any active row needs candidate lists (same on all 4 ranks).
  bool any_cand = false;
  for (int r = 0; r < R; ++r) {
    const StepSamp sp0 = in->samp[min(max(in->sess[r], 0), kMaxSess - 1)];
    const int tk0 = sp0.top_k > 0 ? (sp0.top_k & (kSampGumbel - 1)) : 0;
    const bool tr0 = (sp0.temperature > 0.f) && (tk0 > 0 || sp0.top_p < 1.f);
    if (tr0 || sp0.n_top > 0) {
      any_cand = true;
      break;
    }
  }
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint32_t c = ch.rank == 0 ? *reinterpret_cast<const volatile uint32_t*>(ctl) : 0u;
    *reinterpret_cast<uint4*>(sb) = make_uint4(c, 0, 0, 0);
  }
#define ROW_PARAMS                                                                                          \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)]; /* row b's session's */ \
  const float T = sp.temperature;                                                                           \
  const bool greedy = !(T > 0.f);                                                                           \
  const float invT = greedy ? 1.f : 1.f / T;                                                                \
  const int raw_top_k = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0; /* couple: the bit is not a top-k */ \
  const int top_k = raw_top_k >= kVocab ? 0 : raw_top_k;                                                    \
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;                                \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                              \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                    \
  const bool cand = trunc || n_top > 0;                                                                     \
  const int pos = in->pos[b];                                                                               \
  const bool cert_mode2 = cert_on && !greedy && trunc && gum && top_k == 0;                                 \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k, (void)cert_mode2;
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  RowCand* mine = any_cand ? (reinterpret_cast<RowCand*>(sb + kHdr) + b) : nullptr;
  CompactCand* cmine = !any_cand ? (reinterpret_cast<CompactCand*>(sb + kHdr) + b) : nullptr;
  if (b < R) {
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)
    float m = -INFINITY;
    int mi = INT_MAX;
    uint32_t bad_local = 0;
    for (int i = t; i < kVec; i += kThreads) {
      if (cert_on && cert.mask[i >> 2] == 0) continue;
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (!isfinite(e[c]))
          bad_local = 1u;
        else if (e[c] > m)
          m = e[c], mi = vocab0 + 4 * i + c;
      }
    }
    const bool row_bad = __syncthreads_or(bad_local) != 0;
    block_argmax(m, mi, sv, si);
    // candidates first so we know nc before deciding whether a full-vocab Gumbel pass is needed
    float tcut = -INFINITY;
    int nc = 0;
    // row_bad is block-uniform. Never bin a nonfinite logit (+inf could index hist before
    // its start). Still post this rank's negative z sentinel in the usual collective.
    if (cand && !row_bad) {
      for (int k = t; k < 257; k += kThreads) hist[k] = 0;
      if (t == 0) s_n = 0;
      __syncthreads();
      for (int i0 = 0; i0 < kVec; i0 += kThreads) {  // whole warps in step (__match_any_sync)
        const int i = i0 + t;
        const bool active_i = i < kVec && (!cert_on || cert.mask[i >> 2] != 0);
        const float4 q = active_i ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k = active_i ? bin_of(m, e[c]) : 256;
          // warp-aggregated: one atomic per distinct bin of the warp
          const unsigned peers = __match_any_sync(0xffffffffu, k);
          if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
        }
      }
      __syncthreads();
      if (t == 0) {
        int cum = 0, last = -1;
        for (int k = 0; k < 256 && cum + hist[k] <= kCand; ++k) cum += hist[k], last = k;
        s_b = last;
      }
      __syncthreads();
      const int last = s_b;
      float ex = -INFINITY;
      for (int i = t; i < kVec; i += kThreads) {
        if (cert_on && cert.mask[i >> 2] == 0) continue;
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (bin_of(m, e[c]) <= last) {
            const int k = atomicAdd(&s_n, 1);
            cv[k] = e[c];
            ci[k] = vocab0 + 4 * i + c;
          } else {
            ex = fmaxf(ex, e[c]);
          }
        }
      }
      tcut = block_max(ex, sv);  // its barriers also publish cv, ci, s_n
      nc = s_n;
      if (t < nc) {  // sort by counting: rank = the candidates that come before
        const float v = cv[t];
        const int id = ci[t];
        int rk = 0;
        for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
        mine->v[rk] = v;
        mine->id[rk] = id;
      }
    }
    // partition sum, Gumbel-max winner (ONLY when untruncated or degenerate nc == 0), and certified Mode 2 tail bounds
    float z = 1.f, gv = -INFINITY, gl = 0.f;
    float tlo = 0.f, thi = 0.f, tu = -INFINITY;
    int gi = INT_MAX;
    const bool need_gum = !row_bad && !greedy && (!trunc || nc == 0);
    const bool need_z = !greedy || n_top > 0 || relax > 0.f;
    if (!row_bad && (need_z || need_gum || cert_mode2)) {
      z = 0.f;
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      const float4* c4 = cert_mode2 ? reinterpret_cast<const float4*>(cert.clog + (size_t)b * kVocabPart) : nullptr;
      const float4* b4 = cert_mode2 ? reinterpret_cast<const float4*>(cert.B) : nullptr;
      const float xn_b = cert_mode2 ? cert.xn[b] : 0.f;
      const float M_lo = cert_mode2 ? cert.gcand[b].v : 0.f;
      for (int i = t; i < kVec; i += kThreads) {
        const bool pruned = cert_on && cert.mask[i >> 2] == 0;
        if (!pruned) {
          const float4 q = l4[i];
          const float e[4] = {q.x, q.y, q.z, q.w};
          if (need_z) {
#pragma unroll
            for (int c = 0; c < 4; ++c) z += expf((e[c] - m) * invT);
          }
          if (need_gum) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int id = vocab0 + 4 * i + c;
              const float g = e[c] * invT + gumbel(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
              if (g > gv) gv = g, gi = id, gl = e[c];
            }
          }
        } else if (cert_mode2) {
          const float4 cv4 = c4[i], bv4 = b4[i];
          const float cv_[4] = {cv4.x, cv4.y, cv4.z, cv4.w};
          const float bv_[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float err = xn_b * bv_[c] + 1e-3f;
            const float lo = cv_[c] - err;
            const float hi = cv_[c] + err;
            tlo += expf((lo - M_lo) * invT);
            thi += expf((hi - M_lo) * invT);
            tu = fmaxf(tu, hi);
          }
        }
      }
      if (need_z) z = block_sum(z, sv);
      if (need_gum) {
        const int my = gi;
        const float myl = gl;
        block_argmax(gv, gi, sv, si);
        if (gi == INT_MAX ? t == 0 : my == gi) s_gl = myl;
      }
      if (cert_mode2) {
        tlo = block_sum(tlo, sv);
        thi = block_sum(thi, sv);
        tu = block_max(tu, sv);
      }
    }
    __syncthreads();
    if (t == 0) {
      float dl = -INFINITY;
      if (relax > 0.f && greedy && ss && in->spec == kSpecVerify && !in->sbatch && b + 1 < R) {
        const int d = in->tokens[b + 1];
        if (d >= vocab0 && d < vocab0 + kVocabPart) dl = logits[(size_t)b * kVocabPart + (d - vocab0)];
      }
      const float z_pub = row_bad ? -1.f : z;
      if (any_cand) {
        mine->dl = dl;
        mine->tlo = tlo, mine->thi = thi, mine->tu = tu;
        mine->m = m, mine->mi = mi, mine->z = z_pub;
        mine->gv = gv, mine->gi = gi, mine->gl = need_gum ? s_gl : 0.f;
        mine->t = tcut, mine->n = nc;
      } else {
        cmine->m = m, cmine->mi = mi, cmine->z = z_pub;
        cmine->gv = gv, cmine->gi = gi, cmine->gl = need_gum ? s_gl : 0.f;
        cmine->dl = dl, cmine->pad_ = row_bad ? 1 : 0;
      }
    }
  }
  if (PER > 1) __syncthreads();  // wide64: the block's shared memory serves the next row
  }
  const uint32_t post_bytes = kHdr + (uint32_t)R * (any_cand ? (uint32_t)sizeof(RowCand) : (uint32_t)sizeof(CompactCand));
  comm::post_grid(ch, s, post_bytes);
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R) {
      if (any_cand) {
        for (int k = t; k < kRanks * kChunks; k += kThreads) {
          const int r = k / kChunks, c = k % kChunks;
          reinterpret_cast<uint4*>(&all[j][r])[c] =
              comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
        }
      } else if (t < kRanks * kCompactChunks) {
        const int r = t / kCompactChunks, c = t % kCompactChunks;
        const uint4 u = comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(CompactCand) + 16 * c);
        if (c == 0) {
          reinterpret_cast<uint4*>(&all[j][r])[0] = u;  // m, mi, z, gv
        } else {
          // u = {gi, gl, dl, pad_}
          all[j][r].gi = (int32_t)u.x;
          all[j][r].gl = __uint_as_float(u.y);
          all[j][r].dl = __uint_as_float(u.z);
          all[j][r].t = -INFINITY;
          all[j][r].n = 0;
          all[j][r].tlo = 0.f, all[j][r].thi = 0.f, all[j][r].tu = -INFINITY;
        }
      }
    }
  }
  if (t == 0) s_ctl = comm::ld_cv16(comm::src(ch, s, 0)).x;
  comm::finish_grid(ch, s);  // starts with a barrier: the copies above are done

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  const RowCand* all_ = all[j];
  if (b < R) {
    // the union of the candidates, sorted (thread k: candidate k)
    int nu = 0;
    float tx = -INFINITY;
    if (cand) {
      int off[kRanks + 1];
      off[0] = 0;
      for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
      nu = off[kRanks];
      if (t < nu) {
        int r = 0;
        while (t >= off[r + 1]) ++r;
        const float v = all_[r].v[t - off[r]];
        const int id = all_[r].id[t - off[r]];
        int rk = 0;
        for (int q = 0; q < kRanks; ++q)
          for (int j = 0; j < all_[q].n; ++j) rk += better(all_[q].v[j], all_[q].id[j], v, id);
        uv[rk] = v;
        ui[rk] = id;
      }
      __syncthreads();
    }
    if (t == 0) {
      float M = -INFINITY;
      int Mi = INT_MAX;
      for (int r = 0; r < kRanks; ++r)
        if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
      float Z = 0.f;
      bool num_bad = !isfinite(M);
      for (int r = 0; r < kRanks; ++r) {
        if (all_[r].z < 0.f || !isfinite(all_[r].z))
          num_bad = true;
        else if (all_[r].z > 0.f)
          Z += all_[r].z * expf((all_[r].m - M) * invT);
      }
      if (!isfinite(Z) || !(Z > 0.f)) num_bad = true;
      const float log_z_rel = num_bad ? 0.f : (Z < 2.f ? log1pf(fmaxf(0.f, Z - 1.f)) : logf(Z));
      const float logZ = num_bad ? 0.f : (M * invT + log_z_rel);
      int tok = Mi;
      float val = M, lp = -log_z_rel;
      uint32_t fl = num_bad ? kSampNumerical : 0;
      if (!greedy && (!trunc || nu == 0)) {  // Gumbel-max over the whole vocabulary
        if (cert_mode2 && cert.fb_flag) atomicOr(cert.fb_flag, 1u);
        float g = -INFINITY, gl = 0.f;
        int gi = INT_MAX;
        for (int r = 0; r < kRanks; ++r)
          if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
        tok = gi, val = g, lp = (gl - M) * invT - log_z_rel;
        if (trunc) fl |= kSampApprox;
      } else if (trunc) {  // temperature -> top-k -> top-p over the union, one uniform from (seed, position)
        int exact = 0;
        while (exact < nu && uv[exact] > tx) ++exact;
        int K = nu;
        if (top_k > 0 && top_k < K) K = top_k;
        bool exact_ok = (top_k == 0 || top_k <= exact) && (n_top <= exact);
        float lz = logZ;
        if (top_k > 0) {  // renormalised over the top k
          float zz = 0.f;
          for (int i = 0; i < K; ++i) zz += expf((uv[i] - uv[0]) * invT);
          lz = uv[0] * invT + logf(zz);
        }
        int keep = K;
        bool crossed = (sp.top_p >= 1.f);
        if (cert_mode2) {
          const float M_lo = cert.gcand[b].v;
          float tlo_s = 0.f, thi_s = 0.f, T_u = -INFINITY;
          for (int r = 0; r < kRanks; ++r) {
            tlo_s += all_[r].tlo;
            thi_s += all_[r].thi;
            T_u = fmaxf(T_u, all_[r].tu);
          }
          const float sc = (fabsf(M_lo) < INFINITY && fabsf(M) < INFINITY) ? expf((M_lo - M) * invT) : INFINITY;
          const float Z_min = (Z + sc * tlo_s) * 0.9999f;
          const float Z_max = (Z + sc * thi_s) * 1.0001f;
          int keep_lo = K + 1, keep_hi = K + 1;
          float cum = 0.f, cum_hi = 0.f;
          for (int i = 0; i < K; ++i) {
            cum += expf((uv[i] - M) * invT);
            if (keep_lo > K && cum >= sp.top_p * Z_min) keep_lo = i + 1;
            if (keep_hi > K && cum >= sp.top_p * Z_max) {
              keep_hi = i + 1;
              cum_hi = cum;
              break;
            }
          }
          const bool ok = isfinite(Z_min) && isfinite(Z_max) && keep_lo == keep_hi && keep_hi <= K &&
                          keep_hi <= exact && uv[keep_hi - 1] > T_u && cum_hi >= sp.top_p * Z_max;
          if (!ok) {
            if (cert.fb_flag) atomicOr(cert.fb_flag, 1u);
            exact_ok = false;
          } else {
            keep = keep_hi;
            crossed = true;
          }
        } else if (sp.top_p < 1.f) {
          float cum = 0.f;
          for (int i = 0; i < K; ++i) {
            cum += expf(uv[i] * invT - lz);
            if (cum >= sp.top_p) {
              keep = i + 1;
              crossed = true;
              break;
            }
          }
        }
        if (!exact_ok || !crossed || keep > exact) fl |= kSampApprox;
        int pick = keep - 1;
        if (gum) {
          // couple: the Gumbel-max winner among the kept tokens uv[0 .. keep): token i wins with probability
          // exp(uv[i] / T) / sum over the kept, which is what the walk below draws. The noise is the untruncated
          // sampler's g(seed, position, id), so a draft row and the row that verifies it see the same noise.
          const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
          float bg = -INFINITY;
          int bid = INT_MAX;
          for (int i = 0; i < keep; ++i) {
            const float g = uv[i] * invT + gumbel(mix64(base + (uint64_t)ui[i] * 0xD1B54A32D192ED03ull));
            if (better(g, ui[i], bg, bid)) bg = g, bid = ui[i], pick = i;
          }
        } else {
          float tot = 0.f;
          for (int i = 0; i < keep; ++i) tot += expf(uv[i] * invT - lz);
          const float target = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)) * tot;
          float acc = 0.f;
          for (int i = 0; i < keep; ++i) {
            acc += expf(uv[i] * invT - lz);
            if (acc > target) {
              pick = i;
              break;
            }
          }
        }
        tok = ui[pick], val = uv[pick], lp = (uv[pick] - M) * invT - log_z_rel;
      }
      // c1fast (DSGB10_RELAX, lossy, greedy one-session verify steps only): row b + 1's draft becomes row b's
      // token when its logit is within relax of the max, so the verdict accepts it
      if (relax > 0.f && greedy && tok == Mi) {
        float D = -INFINITY;
        for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
        if (D > -INFINITY && M - D <= relax && (D - M) * invT - log_z_rel >= lpmin) {
          const int d = in->tokens[b + 1];
          if (d != tok) tok = d, val = D, lp = (D - M) * invT - log_z_rel;
        }
      }
      // Only decide from the gathered row. A queued step (or this step's drafter) can
      // index the embedding with fb before the host sees the error and drops the session.
      if (num_bad || tok < 0 || tok >= kVocab) {
        fl |= kSampNumerical;
        tok = 0, lp = val = 0.f;
      }
      o.row[b] = SampleRow{tok, lp, val, fl};
      fb[b] = tok;
      for (int i = 0; i < n_top; ++i) {
        o.top_id[b][i] = i < nu ? ui[i] : -1;
        o.top_lp[b][i] = i < nu ? ((uv[i] - M) * invT - log_z_rel) : -INFINITY;
      }
    }
  }
  if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step
  __threadfence_system();
  __syncthreads();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    if (cert.fb_flag) {
      const uint32_t raw_fb = atomicExch(cert.fb_flag, 0u);
      const uint32_t need_fb = cert_on ? raw_fb : 0u;
      if (cert.has_hfb) {
        const unsigned val = need_fb ? (cert.fb_switch ? (R <= kLowRows ? 1u : 2u) : 1u) : 0u;
        cudaGraphSetConditional(cert.h_fb, val);
      }
      if (need_fb) {
        if (cert.stats) cert.stats[6] += 1u;
        return;
      }
    }
    o.ctl = s_ctl;
    int nt = 0;  // the most of any session's
    for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
    o.n_top = nt;
    const int spec = ss ? in->spec : kSpecOff;
    if (spec == kSpecOff) {
      o.rows = R;
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;
    }
    const volatile int32_t* vfb = fb;
    if (in->sbatch) {
      // A batch spec step (docs/batching.md, B3): the verdict per entry over its own rows, each by exactly the
      // one-session rule below (spec_batch.h; no row reads another entry's). Entry k's rows are consecutive,
      // sess[r] = k; the step is published after the entries' draft passes (spec.cu, k_spec_publish_batch).
      SpecVerdict v[kMaxSess];
      spec_batch_verdicts(*in, vfb, spec == kSpecVerify || spec == kSpecHostVerify, v);
      for (int k = 0; k < kMaxSess; ++k) {
        o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
        o.sess_pos0[k] = v[k].pos0;
        o.next_srows[k] = 0, o.next_spos0[k] = 0;
        if (!v[k].step_rows) continue;
        ss[k].count = v[k].rows;
        ss[k].pos0 = v[k].pos0;
        ss[k].bonus = in->force >= 0 ? in->force : v[k].bonus;
      }
      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      return;
    }
    // A spec step's final rows: a verify step's up to the first draft that is not the sample of the row
    // before it (row[] then holds exactly the tokens it emits), and the token after them. Published
    // after the draft pass (spec.cu).
    int n = R - 1;
    if (spec == kSpecVerify || spec == kSpecHostVerify) {
      n = 0;
      while (n < R - 1 && vfb[n] == in->tokens[n + 1]) ++n;
    }
    o.rows = n + 1;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->count = n + 1;
    ss->pos0 = in->pos[0];
    ss->bonus = in->force >= 0 ? in->force : vfb[n];
  }
}

}  // namespace

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint32_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
            CertSample cert) {
  // c1fast: DSGB10_RELAX=G (logit gap) and/or DSGB10_RELAX_P=P (the draft's probability floor); either on turns the
  // relaxed accept on, both must hold when both are set
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g: greedy one-session drafts accepted near the max (lossy)\n", v, lpmin);
    return v;
  }();
  if (kBytes<kMaxRows> > ch.cap) die("sample: %u bytes exceed the channel's %u", kBytes<kMaxRows>, ch.cap);
  if (max_rows == kLowRows)
    attn::launch(k_sample<kLowRows>, dim3(kLowRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs, fb,
                 counter, ss, relax, lpmin, cert);
  else if (max_rows == kDecodeRows)
    attn::launch(k_sample<kDecodeRows>, dim3(kDecodeRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs,
                 fb, counter, ss, relax, lpmin, cert);
  else if (max_rows == kMaxRows)
    attn::launch(k_sample<kMaxRows>, dim3(sample_grid<kMaxRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin, cert);
  else
    die("sample: max_rows %d (%d, %d or %d)", max_rows, kLowRows, kDecodeRows, kMaxRows);
}

}  // namespace model::ops
