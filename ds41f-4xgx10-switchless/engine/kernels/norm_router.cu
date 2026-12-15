// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y + row * D, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// One warp per row. When PDL=false, the kernel is launched without programmatic stream serialization
// so it does not overlap the upstream gate GEMV, while still triggering downstream moe_up's
// independent shared-expert weight prefetch (moe_up waits on pdl_wait() before reading idx/wts).
template <bool PDL>
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_launch_dependents();
  if constexpr (PDL) pdl_wait();
  if (warp >= M) return;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, const int* sess,
                                                          const int* rows) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    if (lane < k0) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    if (multi) router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, k0, kp, id, w);
    else router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's rows: router_topk's
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

// Single-CTA router selection + precomputed sorted union & per-row ascending-ID ordinals for M <= kMaxRows (16).
// M == 1 runs in 1 warp (32 threads) with zero barriers and zero atomics.
template <bool PDL>
__global__ void __launch_bounds__(512) k_router_topk_union(const float* __restrict__ logits,
                                                           const float* __restrict__ bias, int E, int M,
                                                           int* __restrict__ idx, float* __restrict__ wts,
                                                           RouteUnion* __restrict__ u, float route_scale) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  if constexpr (PDL) pdl_wait();
  if (M == 1) {
    int id;
    float wv;
    router_row(logits, bias, E, route_scale, id, wv);
    if (lane < kTopK) idx[lane] = id, wts[lane] = wv;
    int ord = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      const int oid = __shfl_sync(0xffffffffu, id, j);
      ord += (oid < id);
    }
    if (lane == 0) u->n = kTopK;
    if (lane < kTopK) {
      u->id[ord] = id;
      u->rows[ord] = 1u;
      u->ord_pk[ord] = (uint64_t)ord;
      u->rw[ord][0] = wv;
    }
    return;
  }
  __shared__ uint32_t mask[16];
  __shared__ int pre[16];
  __shared__ uint32_t s_rows[kMaxUnion];
  __shared__ uint32_t s_ord_lo[kMaxUnion];
  __shared__ uint32_t s_ord_hi[kMaxUnion];
  __shared__ uint16_t row_ids[kMaxRows][kTopK];
  __shared__ int s_n;
  const int ne = M * kTopK;
  for (int i = tid; i < 16; i += blockDim.x) mask[i] = 0;
  for (int i = tid; i < ne; i += blockDim.x) s_rows[i] = 0, s_ord_lo[i] = 0, s_ord_hi[i] = 0;
  __syncthreads();
  int id = 0;
  float wv = 0.f;
  if (warp < M) {
    router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
    if (lane < kTopK) {
      idx[warp * kTopK + lane] = id;
      wts[warp * kTopK + lane] = wv;
      row_ids[warp][lane] = (uint16_t)id;
      atomicOr(&mask[id >> 5], 1u << (id & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = lane < 16 ? __popc(mask[lane]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane < 16) pre[lane] = incl - c;
    if (lane == 31) s_n = incl, u->n = incl;
  }
  __syncthreads();
  if (warp < M && lane < kTopK) {
    const int r = pre[id >> 5] + __popc(mask[id >> 5] & ((1u << (id & 31)) - 1));
    int ord = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) ord += ((int)row_ids[warp][j] < id);
    u->id[r] = id;
    u->rw[r][warp] = wv;
    atomicOr(&s_rows[r], 1u << warp);
    if (warp < 8) atomicOr(&s_ord_lo[r], (uint32_t)ord << (4 * warp));
    else atomicOr(&s_ord_hi[r], (uint32_t)ord << (4 * (warp - 8)));
  }
  __syncthreads();
  const int un = s_n;
  for (int i = tid; i < un; i += blockDim.x) {
    u->rows[i] = s_rows[i];
    u->ord_pk[i] = ((uint64_t)s_ord_hi[i] << 32) | (uint64_t)s_ord_lo[i];
  }
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 16) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, sess, rows);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st, bool pdl) {
  if (E > 512) die("router_topk: E=%d", E);
  if (pdl)
    launch_pdl(k_router_topk<true>, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
  else
    launch_pdl(k_router_topk<false>, dim3((M + 3) / 4), dim3(128), 0, st, false, logits, bias, E, M, idx, wts, route_scale);
}

void router_topk_union(const float* logits, const float* bias, int M, int E, int* idx, float* wts, RouteUnion* u,
                       float route_scale, cudaStream_t st, bool pdl) {
  if (E > 512 || M < 1 || M > kMaxRows) die("router_topk_union: M=%d E=%d", M, E);
  const int threads = 32 * M;
  if (pdl)
    launch_pdl(k_router_topk_union<true>, dim3(1), dim3(threads), 0, st, true, logits, bias, E, M, idx, wts, u, route_scale);
  else
    launch_pdl(k_router_topk_union<false>, dim3(1), dim3(threads), 0, st, false, logits, bias, E, M, idx, wts, u, route_scale);
}

}  // namespace dsk
