// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/state.h"

namespace model {

using namespace detail;

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), M4 = 4 * Q;  // CED replays 128 rows
  p.cap = M, p.Q = Q;
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  p.wpf = dalloc<float>((size_t)Q * kIdxHeads);
  p.wpf_all = dalloc<float>((size_t)M4 * kIdxHeads);
  p.wpf_s = dalloc<float>((size_t)Q * kIdxHeads);
  p.iq = dalloc<bf16>((size_t)Q * kIdxQ);
  p.part = dalloc<bf16>((size_t)M4 * kDim);
  p.qa = dalloc<bf16>((size_t)M4 * kQLora);
  p.kvx = dalloc<bf16>((size_t)M4 * kHead);
  p.qr = dalloc<bf16>((size_t)M * kQLora);
  p.q = dalloc<bf16>((size_t)M * kQ);
  p.o = dalloc<bf16>((size_t)M * kQ);
  // Reserve the four rank-local raw carry tails beyond the padded input, so that an
  // in-flight collective cannot overwrite its own input at a ring post boundary.
  p.ckvf = dalloc<float>((size_t)(M4 + kRanks * 16) * kHead);
  p.cscf = dalloc<float>((size_t)(M4 + kRanks * 16) * kHead);
  p.rwts = dalloc<float>((size_t)M4 * kTopK);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>((size_t)M4 * kDim);
  p.ys = dalloc<uint8_t>((size_t)M4 * kDim / 32);
  p.qq = dalloc<uint8_t>((size_t)M4 * kQLora);
  p.qs = dalloc<uint8_t>((size_t)M4 * kQLora / 32);
  p.qq_s = dalloc<uint8_t>((size_t)Q * kQLora);
  p.qs_s = dalloc<uint8_t>((size_t)Q * kQLora / 32);
  p.oq = dalloc<uint8_t>((size_t)M * kOPart);
  p.os = dalloc<uint8_t>((size_t)M * kOPart / 32);
  p.oqa = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.osa = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.gath = dalloc<uint8_t>((size_t)kRanks * kDim * 2);
  p.lin_kv = dalloc<uint8_t>((size_t)(M4 + 127) * kHead);
  p.lin_sc = dalloc<uint8_t>((size_t)(M4 + 127) * kHead / 32);
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.pos_s = dalloc<int>(Q);
  p.ridx = dalloc<int>((size_t)M4 * kTopK);
  p.counters = dalloc<int>(Q);
  p.topk_mine = dalloc<int>((size_t)Q * kIdxTopk);
  for (auto& t : p.topk) t = dalloc<int>((size_t)M4 * kIdxTopk);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  p.keys = dalloc<uint16_t>(std::max((size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8));
  p.bkeys = dalloc<uint16_t>((size_t)kIdxBatch * kstride / 8);
  p.iqf = dalloc<uint8_t>((size_t)Q * kIdxHeads * 64);
  p.iqsc = dalloc<uint32_t>((size_t)Q * kIdxHeads);
  p.iqw = dalloc<float>((size_t)Q * kIdxHeads);
  p.topkey = dalloc<uint16_t>((size_t)Q * kIdxTopk);
  p.poolkey = dalloc<uint16_t>((size_t)Q * kPoolBlocks);
  p.moe_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, kExperts));
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
  }
  p.tok_h = halloc<int32_t>(M);
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;  // one rank may own every cell
  for (int set = 0; set < 2; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = halloc<uint8_t>(seg);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>(4);
  p.e_wait = halloc<uint64_t>(4);
  p.e_gath = dalloc<uint8_t>(kRanks * seg);
  p.e_xq = dalloc<uint8_t>((size_t)Q * kEngramK);
  p.e_xs = dalloc<uint8_t>((size_t)Q * kEngramK / 32);
  p.e_kv = dalloc<bf16>((size_t)kRanks * Q * kEngramN);
  p.e_part = dalloc<uint8_t>((size_t)kRanks * Q * kEngramPartBytes);
  p.e_usrc = dalloc<int>((size_t)Q);
  p.e_umap = dalloc<int>((size_t)Q);
  p.e_usrc_h = halloc<int>((size_t)2 * Q);
  p.e_umap_h = halloc<int>((size_t)2 * Q);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
    g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, g.wob, (size_t)kDim * kOPart},
                               {w.sob, g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1) / 1073741824.0, free1 / 1073741824.0);
  // Token-owner 64-head encoder attention (DSGB10_PF_TOA, L < 20): replicate wq_b, wo_a, and attn_sink across
  // all 4 ranks (~1.06 GiB/rank) when every rank has >= 6.5 GiB free, eliminating all 20 WO-A all-to-alls and
  // 17 of 20 Q-LoRA all-gathers while preserving bit-identical rank-order WO-B partials.
  static const bool want_toa = !std::getenv("DSGB10_PF_TOA") || std::atoi(std::getenv("DSGB10_PF_TOA")) != 0;
  if (want_toa && opt.n_layers >= 20) {
    uint64_t f_loc[2] = {(uint64_t)free1, 0};
    uint64_t f_all[kRanks][2] = {};
    CUDA_CHECK(cudaMemcpyAsync(p.gath + (size_t)rank * 16, f_loc, 16, cudaMemcpyHostToDevice, st));
    comm::allgather(ch, p.gath + (size_t)rank * 16, p.gath, 16, st);
    CUDA_CHECK(cudaMemcpyAsync(f_all, p.gath, sizeof(f_all), cudaMemcpyDeviceToHost, st));
    sync();
    uint64_t min_free = f_all[0][0];
    for (int r = 1; r < kRanks; ++r) min_free = std::min(min_free, f_all[r][0]);
    if (min_free >= (uint64_t)(6.5 * 1073741824.0)) {
      const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      for (int L = 0; L < 20; ++L) {
        PLayer& g = p.pl[L];
        g.wqb = dalloc<uint8_t>(kRanks * wqb_b);
        g.sqb = dalloc<uint8_t>(kRanks * sqb_b);
        g.woa = dalloc<uint8_t>(kRanks * woa_b);
        g.soa = dalloc<uint8_t>(kRanks * soa_b);
        g.sink = dalloc<float>((size_t)kRanks * kHeads);
      }
      if (ring) ring->barrier();
      for (int L = 0; L < 20; ++L) {
        const LayerW& w = lw[L];
        PLayer& g = p.pl[L];
        const comm::AgSeg gt[5] = {{w.wqb, g.wqb, wqb_b},
                                   {w.sqb, g.sqb, sqb_b},
                                   {w.woa, g.woa, woa_b},
                                   {w.soa, g.soa, soa_b},
                                   {w.sink, g.sink, (size_t)kHeads * sizeof(float)}};
        comm::allgather_multi(ch, gt, 5, st);
      }
      sync();
      p.toa = true;
      size_t free2 = 0;
      CUDA_CHECK(cudaMemGetInfo(&free2, &total));
      if (rank == 0)
        std::printf("rank 0: prefill token-owner 64-head attention (DSGB10_PF_TOA=1): %.2f GiB (%.2f GiB free)\n",
                    (double)(free1 - free2) / 1073741824.0, free2 / 1073741824.0);
    }
  }
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered), then every rank's quarter of the
// keys and the value with every rank's weights (one GEMM of four segments), the partial dots in the
// decode step's per-rank pieces, and the combine summing them in rank order.
void Model::Impl::engram_apply_p(int L, int M, int set) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  if (p.e_ag_prepped == L) {
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    p.e_ag_prepped = -1;
  } else {
    ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
    comm::allgather(ch, p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
  }
  const int n = p.n;
  if (n == 0) return;
  static const bool pf_engram_dedup =
      !std::getenv("DSGB10_PF_ENGRAM_DEDUP") || std::atoi(std::getenv("DSGB10_PF_ENGRAM_DEDUP")) != 0;
  int U = n;
  const int* d_usrc = nullptr;
  const int* d_umap = nullptr;
  if (pf_engram_dedup && n >= 64) {
    // Exact 24-ID row deduplication: identical 24 Engram IDs produce bit-identical packed rows and WKV outputs.
    // Image tokens all share identical blocked-lookback IDs, collapsing vision spans to 1 unique row automatically.
    int* const usrc = p.e_usrc_h + (size_t)e * p.Q;
    int* const umap = p.e_umap_h + (size_t)e * p.Q;
    uint32_t tab_sz = 128;
    while (tab_sz < (uint32_t)(n * 2)) tab_sz <<= 1;
    std::vector<int> ht(tab_sz, -1);
    const uint32_t mask = tab_sz - 1;
    const uint32_t* const all_ids = p.ids[set].data();
    auto row_ids = [&](int i) -> const uint32_t* {
      return all_ids + ((size_t)(p.r0 + i) * 2 + e) * kEngramCols;
    };
    int nu = 0;
    for (int i = 0; i < n; ++i) {
      const uint32_t* const id = row_ids(i);
      uint64_t h = 14695981039346656037ULL;
      for (int c = 0; c < kEngramCols; ++c) h = (h ^ id[c]) * 1099511628211ULL;
      uint32_t slot = (uint32_t)((h ^ (h >> 32)) & mask);
      int found = -1;
      while (ht[slot] >= 0) {
        const int u = ht[slot];
        if (std::memcmp(row_ids(usrc[u]), id, kEngramCols * sizeof(uint32_t)) == 0) {
          found = u;
          break;
        }
        slot = (slot + 1) & mask;
      }
      if (found < 0) {
        found = nu;
        usrc[nu++] = i;
        ht[slot] = found;
      }
      umap[i] = found;
    }
    if (nu * 100 <= n * 85) {
      U = nu;
      CUDA_CHECK(cudaMemcpyAsync(p.e_usrc, usrc, (size_t)U * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.e_umap, umap, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st));
      d_usrc = p.e_usrc;
      d_umap = p.e_umap;
    }
  }
  ops::engram_pack(p.e_gath, p.e_off[set][e] + (size_t)p.r0 * kEngramCols, U, p.e_xq, p.e_xs, st, d_usrc);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
  dsk::gemm_fp8_p(p.e_xq, p.e_xs, U, seg, kRanks, kEngramK, st);
  for (int r = 0; r < kRanks; ++r)
    ops::engram_partial(p.x, p.e_kv + (size_t)r * p.Q * kEngramN, w.e_w, r, n, p.e_part + (size_t)r * n * kEngramPartBytes,
                        st, d_umap);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  b.x_out = U(p.yraw);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y), b.xq = p.yq + (size_t)p.r0 * kDim, b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// Strided causal load balancing for encoder prefill index_p (L < 20):
// rank r processes interleaved rows row = 4*i + r so every rank sees identical causal scan lengths.
__global__ void __launch_bounds__(160) k_idx_gather(const uint8_t* __restrict__ qq, const uint8_t* __restrict__ qs,
                                                    const float* __restrict__ wpf_all, const int* __restrict__ pos,
                                                    uint8_t* __restrict__ qq_s, uint8_t* __restrict__ qs_s,
                                                    float* __restrict__ wpf_s, int* __restrict__ pos_s, int rank) {
  const int i = blockIdx.x, t = threadIdx.x;
  const int row = i * kRanks + rank;
  // kQLora = 1280 bytes = 160 * 8 bytes (uint2 per thread)
  reinterpret_cast<uint2*>(qq_s + (size_t)i * kQLora)[t] =
      reinterpret_cast<const uint2*>(qq + (size_t)row * kQLora)[t];
  if (t < kQLora / 32) qs_s[(size_t)i * (kQLora / 32) + t] = qs[(size_t)row * (kQLora / 32) + t];
  if (t < kIdxHeads) wpf_s[(size_t)i * kIdxHeads + t] = wpf_all[(size_t)row * kIdxHeads + t];
  if (t == 0) pos_s[i] = pos[row];
}

__global__ void __launch_bounds__(128) k_idx_unperm(const int* __restrict__ src, int* __restrict__ dst, int Q) {
  const int row = blockIdx.x, t = threadIdx.x;
  const int r = row & (kRanks - 1), i = row >> 2;
  // kIdxTopk = 512 ints = 128 uint4s
  reinterpret_cast<uint4*>(dst + (size_t)row * kIdxTopk)[t] =
      reinterpret_cast<const uint4*>(src + (size_t)(r * Q + i) * kIdxTopk)[t];
}

// Query preparation for index_p (p_wproj, ix_wqb, index_q_prep): depends only on p.y, p.qq/p.qs, and p.pos,
// so attention_p can run it on st before rs_join to overlap with ring_copy + kv_write + compressor_emit_p on p.cs.
void Model::Impl::index_prep_p(int L, int M, bool wpf_ready) {
  NVTX_RANGE("index_prep L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  if (idx_stride && L < 20 && !reindex(L) && M >= 512) {
    if (!wpf_ready) {
      if (n > 0) {
        dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
        ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
      }
      comm::allgather(ch, p.wpf, p.wpf_all, (size_t)Q * kIdxHeads * 4, st);
    }
    const int ns = rank < M ? (M - 1 - rank) / kRanks + 1 : 0;
    if (ns > 0) {
      k_idx_gather<<<ns, 160, 0, st>>>(p.qq, p.qs, p.wpf_all, p.pos, p.qq_s, p.qs_s, p.wpf_s, p.pos_s, rank);
      CUDA_CHECK(cudaGetLastError());
      const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
      dsk::gemm_fp8_p(p.qq_s, p.qs_s, ns, &qs, 1, kQLora, st);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf_s, p.pos_s, rope_yarn, q, nullptr, ns, st);
    }
    return;
  }
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    dsk::gemm_fp8_p(p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * kQLora / 32, n, &qs, 1, kQLora, st);
    dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
    ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
    if (!reindex(L)) {
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf, p.pos + r0, rope_yarn, q, nullptr, n, st);
    }
  }
}

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M, bool prepped, bool wpf_ready, bool async_ag) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  if (!prepped) index_prep_p(L, M, wpf_ready);
  if (idx_stride && L < 20 && !reindex(L) && M >= 512) {
    const int ns = rank < M ? (M - 1 - rank) / kRanks + 1 : 0;
    if (ns > 0) {
      const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      const int idx_b = max_scan > 32768 ? 64 : kIdxBatch;
      dsk::index_topk_p(q, p.pos_s, ns, ratio, ik, max_scan, idx_b, p.keys, kstride, kIdxTopk, p.topk_mine,
                        p.topkey, nullptr, kPoolBlocks, p.pool, p.poolkey, st, a + rank, kRanks);
    }
    int* tmp = p.topk[kIdxSlots - 1];  // layer 36's slot is unused during L < 20 encoder chunks
    if (async_ag) {
      CUDA_CHECK(cudaEventRecord(p.ev_grp[0], st));
      CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[0], 0));
      comm::allgather(ch, p.topk_mine, tmp, (size_t)Q * kIdxTopk * 4, p.cs);
      k_idx_unperm<<<M, 128, 0, p.cs>>>(tmp, p.topk[slot], Q);
    } else {
      comm::allgather(ch, p.topk_mine, tmp, (size_t)Q * kIdxTopk * 4, st);
      k_idx_unperm<<<M, 128, 0, st>>>(tmp, p.topk[slot], Q);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (n > 0) {
    const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
    if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
      attn::IndexScan sc;
      sc.blocks = p.pool;
      sc.nblocks = kPoolBlocks;
      const attn::IndexSel top{kIdxTopk, p.topk_mine, p.topkey, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                        kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      dsk::index_topk_p(q, p.pos + r0, n, ratio, ik, max_scan, kIdxBatch, p.keys, kstride, kIdxTopk, p.topk_mine,
                        p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, p.pool, p.poolkey, st);
    }
  }
  comm::allgather(ch, p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin, cudaStream_t s) {
  Prefill& p = *pf;
  const cudaStream_t stream = s ? s : st;
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    uint8_t* rk = ring_kv[L] + slot * kv;
    uint8_t* rs = ring_sc[L] + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, stream));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

static bool ab_ffn_on(int M, int Q, size_t ch_cap) {
  static const int on = std::getenv("DSGB10_PF_AB_FFN") ? std::atoi(std::getenv("DSGB10_PF_AB_FFN")) : 1;
  static const int dmr_on = std::getenv("DSGB10_PF_W2_DMR") ? std::atoi(std::getenv("DSGB10_PF_W2_DMR")) : 1;
  return on && dmr_on && M == 4 * Q && Q >= 2048 && (Q % 2) == 0 && (size_t)4 * Q * 256 * 4 <= ch_cap;
}

// The asymmetric 64-head kernel changes the lazy-softmax update interval and BF16
// rounding order. Explicit opt-in only: keep token ownership with reference math.
static bool attn64_on() {
  static const bool on = std::getenv("DSGB10_PF_ATTN64") && std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
  return on;
}

static bool ab_wob3_on(bool p_toa, int L, int M, int Q, size_t ch_cap, int cap, bool has_wp) {
  static const bool on = !std::getenv("DSGB10_PF_AB_WOB3") || std::atoi(std::getenv("DSGB10_PF_AB_WOB3")) != 0;
  const bool pf_attn64 = attn64_on();
  static const bool pf_sum4_fuse =
      !std::getenv("DSGB10_PF_SUM4_FUSE") || std::atoi(std::getenv("DSGB10_PF_SUM4_FUSE")) != 0;
  return on && pf_attn64 && pf_sum4_fuse && p_toa && L < 20 && !has_wp && ab_ffn_on(M, Q, ch_cap) &&
         Q * kRanks <= cap && (Q / 2) >= 256;
}

static bool ab_wo_on(bool p_toa, int L, int M, int Q, size_t ch_cap, int cap, bool has_wp) {
  static const bool on = std::getenv("DSGB10_PF_AB_WO") && std::atoi(std::getenv("DSGB10_PF_AB_WO")) != 0;
  const bool pf_attn64 = attn64_on();
  return on && pf_attn64 && p_toa && L < 20 && !has_wp && ab_ffn_on(M, Q, ch_cap) && Q * kRanks <= cap;
}

static bool pf_prof_on(int rank, int L, int M) {
  static const int mode = std::getenv("DSGB10_PF_PROFILE") ? std::atoi(std::getenv("DSGB10_PF_PROFILE")) : 0;
  return mode && rank == 0 && (mode >= 2 || L == 10) && M >= 8192;
}
static cudaEvent_t g_pev[12] = {};
static void pev_rec(int i, cudaStream_t st) {
  if (!g_pev[0])
    for (auto& e : g_pev) CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(g_pev[i], st));
}

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  const bool prof = pf_prof_on(rank, L, M);
  if (prof) pev_rec(0, st);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  // this rank's rows of wq_a, wkv, compressor, and (on encoder strided index layers) wproj, then one all-gather
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  static const bool pf_wpf_fuse = !std::getenv("DSGB10_PF_WPF_FUSE") || std::atoi(std::getenv("DSGB10_PF_WPF_FUSE")) != 0;
  static const bool pf_pack_qkv = !std::getenv("DSGB10_PF_PACK_QKV") || std::atoi(std::getenv("DSGB10_PF_PACK_QKV")) != 0;
  static const bool pf_local_pair =
      !std::getenv("DSGB10_PF_LOCAL_PAIR") || std::atoi(std::getenv("DSGB10_PF_LOCAL_PAIR")) != 0;
  const bool fuse_wpf = pf_wpf_fuse && idx_stride && idx_src(L) && L < 20 && !reindex(L) && M >= 512;
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  const bool toa = p.toa && L < 20 && win_lo < 0 && M >= 64;
  const bool pack_qkv = (pf_pack_qkv && M >= 64) || toa;
  const bool need_q_ag = !toa || (idx_stride && idx_src(L) && M >= 512);
  const bool local_pair = pf_local_pair && ncomp == 2 && (a & 7) == 0 && (M & 1) == 0 && M >= 64 &&
                          (a / 2 + 2 * Q) <= kvs[kv_slot(L)].cap;
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (pack_qkv) {
      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);
      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
      if (local_pair) {
        const KvSrc& k = kvs[kv_slot(L)];
        const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
        dsk::compressor_emit_p(p.ckvf + (size_t)r0 * kHead, p.cscf + (size_t)r0 * kHead, p.pos + r0, n, cw,
                               attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(), st,
                               false);
      }
    }
    if (fuse_wpf) {
      dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
      ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
    }
  }
  comm::AgSeg ag[comm::kMaxAgSegs];
  int nag = 0;
  if (pack_qkv) {
    uint8_t* const lk0 = p.lin_kv + (size_t)(a - base) * kHead;
    uint8_t* const ls0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
    if (need_q_ag) {
      ag[nag++] = {p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora};
      ag[nag++] = {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)};
    }
    ag[nag++] = {lk0 + (size_t)r0 * kHead, lk0, (size_t)Q * kHead};
    ag[nag++] = {ls0 + (size_t)r0 * (kHead / 32), ls0, (size_t)Q * (kHead / 32)};
  } else {
    ag[nag++] = {p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
    ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
  }
  const size_t carry_off = (size_t)kRanks * Q * kHead;
  if (local_pair) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::Compressed ckv = k.compressed();
    const attn::IndexKeys ik = k.keys();
    const size_t j0 = (size_t)(a / 2), jr = (size_t)(r0 / 2), jq = (size_t)(Q / 2);
    ag[nag++] = {ckv.kv + (j0 + jr) * 256, ckv.kv + j0 * 256, jq * 256};
    ag[nag++] = {ckv.sc + (j0 + jr) * 32, ckv.sc + j0 * 32, jq * 32};
    ag[nag++] = {ik.k + (j0 + jr) * 64, ik.k + j0 * 64, jq * 64};
    ag[nag++] = {ik.sc + (j0 + jr) * 4, ik.sc + j0 * 4, jq * 4};
    // Q is padded to a multiple of eight. M >= 64 guarantees Q >= 16. Only rows
    // below n on the owning rank are consumed, even when the fourth shard is empty.
    const size_t tail = size_t(r0 + std::max(n - 16, 0)) * kHead;
    ag[nag++] = {p.ckvf + tail, p.ckvf + carry_off, 16 * kHead * sizeof(float)};
    ag[nag++] = {p.cscf + tail, p.cscf + carry_off, 16 * kHead * sizeof(float)};
  } else if (ncomp) {
    ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
    if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
  }
  if (fuse_wpf) ag[nag++] = {p.wpf, p.wpf_all, (size_t)Q * kIdxHeads * 4};
  const bool pf_attn64 = attn64_on();
  static const bool pf_wqb_ov =
      !std::getenv("DSGB10_PF_WQB_OV") || std::atoi(std::getenv("DSGB10_PF_WQB_OV")) != 0;
  const bool wqb_ov_qkv = pf_wqb_ov && toa && !idx_src(L) && pf_attn64 && Q * kRanks <= p.cap;
  const bool wqb_ov_idx = pf_wqb_ov && toa && idx_src(L) && idx_stride && L < 20 && !reindex(L) && M >= 512 &&
                          pf_attn64 && Q * kRanks <= p.cap;
  auto run_local_wqb = [&]() {
    if (n <= 0) return;
    const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
    const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;
    const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);
    for (int k = 0; k < kRanks; ++k) {
      const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + (size_t)k * n * kQ, kQ};
      dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);
    }
  };
  if (wqb_ov_qkv) {
    // Non-index TOA layer: overlap QKV/compressor allgather + ring_copy on p.cs with local wq_b on st!
    cs_after(p, st, 0);
    comm::allgather_multi(ch, ag, nag, p.cs, 8);
    ring_copy(L, base, a, base, true, p.cs);
    if (!pack_qkv) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, p.cs);
    if (ncomp && !local_pair) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                             k.compressed(), k.keys(), p.cs);
    }
    if (prof) pev_rec(1, st);
    run_local_wqb();
    rs_join(p, st);
    if (prof) pev_rec(2, st);
  } else {
    comm::allgather_multi(ch, ag, nag, st);
    // the window: the 127 positions before the chunk (none in the replay), then the chunk's own keys.
    // Overlap ring_copy (+ kv_write + compressor_emit_p when not packed/local) on p.cs with wq_b on st.
    cs_after(p, st, 0);
    ring_copy(L, base, a, base, true, p.cs);
    if (!pack_qkv) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, p.cs);
    if (ncomp && !local_pair) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                             k.compressed(), k.keys(), p.cs);
    }
  }
  if (local_pair) {
    // Both paths above ordered their allgather before st; the carry is slot-local.
    const KvSrc& k = kvs[kv_slot(L)];
    dsk::compressor_carry_p(p.ckvf + carry_off, p.cscf + carry_off, a, M, Q,
                            attn::CompressorCarry{k.carry_kv, k.carry_sc}, st);
  }
  // queries: q_norm, act_quant (when not packed), wq_b (+ pure-compute index query prep overlapped with p.cs); then join p.cs
  static const bool pf_idx_ov = std::getenv("DSGB10_PF_IDX_OVERLAP") && std::atoi(std::getenv("DSGB10_PF_IDX_OVERLAP")) != 0;
  const bool do_idx_prep = pf_idx_ov && idx_src(L);
  if (toa) {
    if (!wqb_ov_qkv) {
      if (do_idx_prep) index_prep_p(L, M, fuse_wpf);
      rs_join(p, st);
      if (idx_src(L)) index_p(L, a, M, do_idx_prep, fuse_wpf, wqb_ov_idx);
      if (wqb_ov_idx) {
        if (prof) pev_rec(1, st);
        run_local_wqb();
        rs_join(p, st);
        if (prof) pev_rec(2, st);
      }
    }
    // Ring writeback + snapshot copies only read p.lin_kv/p.lin_sc: overlap on p.cs with all 4 local head groups.
    cs_after(p, st, 0);
    ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false, p.cs);
    for (const auto& sn : snaps) {
      const size_t off = (size_t)(sn.first - kSnapRows - base);
      CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, p.cs));
      CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, p.cs));
    }
    const bool defer_wo = ab_wo_on(p.toa, L, M, Q, ch.cap, p.cap, (opt.wave_probe >> L & 1) != 0);
    if (n > 0) {
      const int kmax = L < 2 ? 0 : kIdxTopk;
      const int* tk_r0 = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))] + (size_t)r0 * kIdxTopk;
      const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
      const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;
      const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);
      if (pf_attn64 && n * kRanks <= p.cap) {
        if (!wqb_ov_qkv && !wqb_ov_idx) {
          if (prof) pev_rec(1, st);
          run_local_wqb();
          if (prof) pev_rec(2, st);
        }
        static const bool pf_woa_fp8 =
            std::getenv("DSGB10_PF_WOA_FP8") && std::atoi(std::getenv("DSGB10_PF_WOA_FP8")) != 0;
        static const bool pf_woa_pq =
            !std::getenv("DSGB10_PF_WOA_PQ") || std::atoi(std::getenv("DSGB10_PF_WOA_PQ")) != 0;
        const bool attn_fp8 = !defer_wo && pf_woa_fp8 && pf_woa_pq && n >= 256;
        uint8_t* const oq_all = reinterpret_cast<uint8_t*>(p.o);
        const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);
        uint8_t* const os_all = oq_all + oq_all_sz;
        dsk::sparse_attn_p64(U(p.q), (size_t)n * kQ, p.pos + r0, n, tab, win, ckv, tk_r0, kmax, g.sink, U(p.o), st, 0,
                             attn_fp8 ? oq_all : nullptr, attn_fp8 ? os_all : nullptr);
        if (prof) pev_rec(3, st);
        if (!defer_wo) {
          static const bool pf_sum4_fuse =
              !std::getenv("DSGB10_PF_SUM4_FUSE") || std::atoi(std::getenv("DSGB10_PF_SUM4_FUSE")) != 0;
          const bool fuse_s4 = pf_sum4_fuse && n >= 256;
          const bool defer_wob3 = ab_wob3_on(p.toa, L, M, Q, ch.cap, p.cap, (opt.wave_probe >> L & 1) != 0);
          for (int k = 0; k < kRanks; ++k) {
            if (attn_fp8) {
              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,
                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
            } else if (pf_woa_fp8 && n >= 256) {
              dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,
                                  kOGroupRows, p.oq, p.os, st);
            } else {
              dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,
                              kOGroupRows, nullptr, p.oq, p.os, st);
            }
            if (fuse_s4 && k == kRanks - 1) {
              if (!defer_wob3) {
                const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,
                                       g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};
                dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);
              }
            } else {
              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                                     p.part + (size_t)k * Q * kDim, kDim};
              dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
            }
          }
          if (!fuse_s4) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
          if (prof) pev_rec(4, st);
          if (!ab_ffn_on(M, Q, ch.cap))
            boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
        }
      } else {
        for (int k = 0; k < kRanks; ++k) {
          const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q, kQ};
          dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);
          dsk::sparse_attn_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk_r0, kmax, g.sink + (size_t)k * kHeads, U(p.o), st,
                             0);
          dsk::gemm_woa_p(p.o, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os,
                          st);
          const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                                 p.part + (size_t)k * Q * kDim, kDim};
          dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
        }
        dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
        if (prof) pev_rec(4, st);
        if (!ab_ffn_on(M, Q, ch.cap))
          boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
      }
    }
    rs_join(p, st);
    return;
  }
  if (!pack_qkv) {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
  }
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
  if (do_idx_prep) index_prep_p(L, M, fuse_wpf);
  rs_join(p, st);
  if (idx_src(L)) index_p(L, a, M, do_idx_prep, fuse_wpf);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos, M, tab, win, ckv, tk, kmax, w.sink, U(p.o), st, std::max(win_lo, 0));
  // Overlap ring writeback + snapshot copies on p.cs with gemm_woa_p on st; alltoall_rows follows on p.cs.
  cs_after(p, st, 0);
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false, p.cs);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, p.cs));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, p.cs));
  }
  // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
  // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
  // the comm stream while this rank's own slice computes. The bf16 partials, added in rank order, are
  // the sums a reduce-scatter of every row's partials gives, for a fifth of its traffic. Then the
  // boundary on this rank's rows: mid and the FFN's input
  dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  cs_after(p, st, 1);
  const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                              {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
  comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
  auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
    const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                          p.part + (size_t)k * Q * kDim, kDim};
    dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
  };
  if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
  rs_join(p, st);
  if (n > 0) {
    for (int k = 0; k < kRanks; ++k)
      if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
    dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
    if (!ab_ffn_on(M, Q, ch.cap))
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}

void Model::Impl::ffn_p(int L, int M) {
  NVTX_RANGE("ffn L%02d", L);
  const bool prof = pf_prof_on(rank, L, M);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  if (ab_ffn_on(M, Q, ch.cap)) {
    const int Qh = Q / 2, Mh = 4 * Qh;
    auto run_abnd_gate = [&](int h) {
      const int off = h * Qh;
      dsk::HcBoundary b;
      b.sub = U(p.sub + (size_t)off * kDim);
      b.res = U(p.x + (size_t)off * kHcDim);
      b.post = p.a_post + (size_t)off * 4;
      b.comb = p.a_comb + (size_t)off * 16;
      b.pre = p.a_pre + (size_t)off * 4;
      b.y = U(p.mid + (size_t)off * kHcDim);
      b.fn_parts = w.p_hcfn[1];
      b.scale = w.hc_scale[1];
      b.base = w.hc_base[1];
      b.norm_w = U(w.ffn_norm);
      b.x_out = U(p.y + (size_t)off * kDim);
      b.xq = p.yq + (size_t)(h * Mh + rank * Qh) * kDim;
      b.xs = p.ys + (size_t)(h * Mh + rank * Qh) * (kDim / 32);
      b.pre_out = p.pm + (size_t)off * 4;
      b.post_out = p.f_post + (size_t)off * 4;
      b.comb_out = p.f_comb + (size_t)off * 16;
      dsk::hc_boundary_p(b, Qh, st);
      dsk::gemm_bf16_p(p.y + (size_t)off * kDim, Qh, w.gate, kExperts, kDim, p.gl + (size_t)off * kExperts, st);
      int* ridx_h = p.ridx + (size_t)h * Mh * kTopK;
      float* rwts_h = p.rwts + (size_t)h * Mh * kTopK;
      dsk::router_topk(p.gl + (size_t)off * kExperts, w.gate_bias, Qh, kExperts, ridx_h + (size_t)rank * Qh * kTopK,
                       rwts_h + (size_t)rank * Qh * kTopK, kRouteScale, st);
      if (!img_span.empty() && w.gate_bias_vl)
        img_runs(p.a_cur + r0 + off, Qh, [&](size_t, int i0, int i1) {
          dsk::router_topk(p.gl + (size_t)(off + i0) * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                           ridx_h + (size_t)(rank * Qh + i0) * kTopK, rwts_h + (size_t)(rank * Qh + i0) * kTopK,
                           kRouteScale, st);
        });
    };
    auto launch_ag = [&](int h) {
      const size_t base_row = (size_t)h * Mh;
      const size_t my_row = base_row + (size_t)rank * Qh;
      const comm::AgSeg ag[4] = {
          {p.yq + my_row * kDim, p.yq + base_row * kDim, (size_t)Qh * kDim},
          {p.ys + my_row * (kDim / 32), p.ys + base_row * (kDim / 32), (size_t)Qh * (kDim / 32)},
          {p.ridx + my_row * kTopK, p.ridx + base_row * kTopK, (size_t)Qh * kTopK * 4},
          {p.rwts + my_row * kTopK, p.rwts + base_row * kTopK, (size_t)Qh * kTopK * 4},
      };
      comm::allgather_multi(ch, ag, 4, p.cs, 8);
    };
    // 1. Half A (deferred WO_A+WO_B+sum4 if ab_wo) + boundary + router on st, then launch ag(A) on p.cs
    //    while Half B (deferred WO_B + boundary + router) runs on st — completely hiding AG-A!
    const bool do_wo = ab_wo_on(p.toa, L, M, Q, ch.cap, p.cap, (opt.wave_probe >> L & 1) != 0);
    auto run_wo_half = [&](int h) {
      const PLayer& g = p.pl[L];
      const int off = h * Qh;
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      static const bool pf_woa_fp8 =
          std::getenv("DSGB10_PF_WOA_FP8") && std::atoi(std::getenv("DSGB10_PF_WOA_FP8")) != 0;
      for (int k = 0; k < kRanks; ++k) {
        const bf16* ok = p.o + ((size_t)k * n + off) * kQ;
        if (pf_woa_fp8 && Qh >= 256)
          dsk::gemm_woa_fp8_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
        else
          dsk::gemm_woa_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os,
                          st);
        const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                               p.part + (size_t)k * Qh * kDim, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, Qh, &bseg, 1, kOPart, st);
      }
      dsk::sum4_bf16_p(p.part, (size_t)Qh * kDim, (size_t)Qh * kDim, p.sub + (size_t)off * kDim, st);
    };
    const bool do_wob3 = !do_wo && ab_wob3_on(p.toa, L, M, Q, ch.cap, p.cap, (opt.wave_probe >> L & 1) != 0);
    auto run_wob3_half = [&](int h) {
      const PLayer& g = p.pl[L];
      const int off = h * Qh;
      constexpr int k = kRanks - 1;
      const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                             p.sub + (size_t)off * kDim, kDim};
      dsk::gemm_fp8_sum4_p(p.oq + (size_t)off * kOPart, p.os + (size_t)off * (kOPart / 32), Qh, bseg, kOPart,
                           p.part + (size_t)off * kDim, (size_t)Q * kDim, st);
    };
    if (do_wo) run_wo_half(0);
    else if (do_wob3) run_wob3_half(0);
    run_abnd_gate(0);
    if (prof && do_wo) pev_rec(4, st);
    cs_after(p, st, 0);
    launch_ag(0);
    if (do_wo) run_wo_half(1);
    else if (do_wob3) run_wob3_half(1);
    run_abnd_gate(1);
    if (prof) pev_rec(5, st);
    // 2. Wait for ag(A), immediately launch ag(B) on p.cs while Half A shared expert runs on st!
    rs_join(p, st);
    if (prof) pev_rec(6, st);
    cs_after(p, st, 1);
    launch_ag(1);
    dsk::moe_shared_slice(p.yq, p.ys, M, Mh, 0, kExperts, w.moe, p.moe_ws, st);
    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!
    if (prof) pev_rec(7, st);
    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)
    cs_after(p, st, 2);
    dsk::moe_shared_slice(p.yq, p.ys, M, Mh, Mh, kExperts, w.moe, p.moe_ws, p.cs);
    static const bool pf_ldsm_a =
        !std::getenv("DSGB10_PF_LDSM_A") || std::atoi(std::getenv("DSGB10_PF_LDSM_A")) != 0;
    const bool hq_perm = pf_ldsm_a && dsk::moe_down_p24a_dmr_can(ch, M, Q);
    dsk::MoePCfg mc;
    mc.phases = 1 | 4;
    mc.side = nullptr;
    mc.hq_perm = hq_perm;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    rs_join(p, st);  // sh(B) finished long ago during up(M)!
    if (prof) pev_rec(8, st);
    // 4. ONE single FULL-M 1-launch Direct-MR W2 + RS with 4-op ab_remap!
    if (!dsk::moe_down_p24a_dmr(ch, p.moe_ws, M, kExperts, Q, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1], true,
                                hq_perm))
      die("ab_ffn: dmr(M) unexpectedly declined");
    if (prof) pev_rec(9, st);
    const bool next_engram = L + 1 < kLayers && engram_layer(L + 1) && store;
    if (next_engram) {
      const int ne = engram_index(L + 1);
      ops::wait_seq(&p.e_done[2 * p.e_last + ne], &p.e_wait[2 * p.e_last + ne], p.cs);
      comm::allgather(ch, p.e_send[p.e_last][ne], p.e_gath, p.e_seg[p.e_last][ne], p.cs);
      p.e_ag_prepped = L + 1;
    }
    const int nL = L + 1 < kLayers && !next_engram ? L + 1 : -1;
    boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
               p.a_comb);
    if (prof) {
      pev_rec(10, st);
      CUDA_CHECK(cudaEventSynchronize(g_pev[10]));
      auto dt = [&](int a, int b) { float ms = 0; cudaEventElapsedTime(&ms, g_pev[a], g_pev[b]); return ms; };
      std::fprintf(stderr,
                   "pf_prof_ab L%02d M=%d: qkv+ag+idx=%.2f wqb=%.2f attn64=%.2f woa+wob+sum4=%.2f abnd_ab=%.2f "
                   "agA_exp=%.2f shA_agB=%.2f up_shB=%.2f dmr=%.2f fbnd=%.2f TOTAL=%.2f ms\n",
                   L, M, dt(0, 1), dt(1, 2), dt(2, 3), dt(3, 4), dt(4, 5), dt(5, 6), dt(6, 7), dt(7, 8), dt(8, 9),
                   dt(9, 10), dt(0, 10));
    }
    return;
  }
  // Overlap the 99% payload all-gather (yq, ys, ready on entry) on p.cs with gate + router_topk on st.
  cs_after(p, st, 0);
  const comm::AgSeg ag_y[2] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                               {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)}};
  comm::allgather_multi(ch, ag_y, 2, p.cs, kRsBlocks);
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (!img_span.empty() && w.gate_bias_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  rs_join(p, st);
  static const bool pf_sh_ov =
      std::getenv("DSGB10_PF_SH_OVERLAP") && std::atoi(std::getenv("DSGB10_PF_SH_OVERLAP")) != 0;
  dsk::MoePCfg mc;
  if (pf_sh_ov) {
    // Launch shared expert on p.cs right after ag_y finishes (needs only p.yq/p.ys), overlapping ag_r + bucketing + routed up!
    mc.phases = 2;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, p.cs, mc);
  }
  // gather the small router outputs (ridx, rwts)
  const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                               {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
  comm::allgather_multi(ch, ag_r, 2, st);
  if (prof) pev_rec(6, st);
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  // the MoE (bucketing, shared expert overlapped on p.cs, up), then down in column groups. Each group's combine and its
  // reduce-scatter by rows (fp32 sums in rank order, rounded to bf16) run as one kernel on the comm
  // stream under the next group's down; for chunks whose combine runs inside the down kernel
  // (moe_prefill_fuses), each group's fp32 outputs are reduce-scattered instead
  static const bool pf_ldsm_a =
      !std::getenv("DSGB10_PF_LDSM_A") || std::atoi(std::getenv("DSGB10_PF_LDSM_A")) != 0;
  const bool hq_perm = pf_ldsm_a && dsk::moe_down_p24a_dmr_can(ch, M, Q);
  if (pf_sh_ov) {
    mc.phases = 1 | 4;
    mc.side = nullptr;
    mc.hq_perm = hq_perm;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    rs_join(p, st);
  } else {
    mc.phases = 1 | 2 | 4;
    mc.side = p.cs;
    mc.hq_perm = hq_perm;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    mc.side = nullptr;
  }
  if (prof) pev_rec(7, st);
  const bool dmr =
      dsk::moe_down_p24a_dmr(ch, p.moe_ws, M, kExperts, Q, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1], false, hq_perm);
  float *p24_ymoe = nullptr, *p24_ysum = nullptr;
  const bool p24a = !dmr && dsk::moe_p24a_out_ptrs(p.moe_ws, M, kExperts, Q, &p24_ymoe, &p24_ysum);
  const bool fuses = !dmr && (dsk::moe_prefill_fuses(M) || p24a);
  float* const ymoe_use = p24a ? p24_ymoe : p.ymoe;
  float* const ysum_use = p24a ? p24_ysum : p.ysum;
  if (p24a && M < 4 * Q)
    CUDA_CHECK(cudaMemsetAsync(ymoe_use + (size_t)M * kDim, 0, (size_t)(4 * Q - M) * kDim * 4, st));
  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
  static const int pf_cgroups = [] {
    int g = std::getenv("DSGB10_PF_CGROUPS") ? std::atoi(std::getenv("DSGB10_PF_CGROUPS")) : kColGroups;
    if (g < 1 || kDim % g != 0 || (kDim / g) % 128 != 0) g = kColGroups;
    return g;
  }();
  if (dmr) {
    // Already completed Direct-MR banded W2 + RS directly into BF16 p.sub!
  } else if (pf_sm && fuses && !p24a && M <= 256) {
    mc.phases = 8 | 16, mc.col0 = 0, mc.cols = kDim;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, ymoe_use, st, mc);
    comm::reduce_scatter_rows_f32(ch, ymoe_use, kDim, ysum_use, kDim, Q, kDim, st, kCombRsBlocks);
  } else {
    const int ng = (p24a && (kDim / pf_cgroups) % 256 != 0) ? kColGroups : pf_cgroups;
    const int gcols = kDim / ng;
    for (int c = 0; c < ng; ++c) {
      mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * gcols, mc.cols = gcols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, ymoe_use, st, mc);
      cs_after(p, st, c % kColGroups);
      if (fuses)
        comm::reduce_scatter_rows_f32(ch, ymoe_use + mc.col0, kDim, ysum_use + mc.col0, kDim, Q, gcols, p.cs,
                                      pf_rsb()[2]);
      else
        dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, gcols, p.sub, kDim, p.cs, pf_rsb()[1]);
    }
    rs_join(p, st);
  }
  if (prof) pev_rec(8, st);
  if (n == 0) return;
  if (fuses) ops::f32_to_bf16(ysum_use, p.sub, n * kDim, st);
  // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
  // layer only the head's collapse
  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
             p.a_comb);
  if (prof) {
    pev_rec(9, st);
    CUDA_CHECK(cudaEventSynchronize(g_pev[9]));
    auto dt = [&](int a, int b) { float ms = 0; cudaEventElapsedTime(&ms, g_pev[a], g_pev[b]); return ms; };
    std::fprintf(stderr,
                 "pf_prof L10 M=%d: qkv+ag+idx=%.2f wqb=%.2f attn64=%.2f woa+wob+sum4=%.2f abnd=%.2f "
                 "ffn_ag=%.2f sh+bkt+up=%.2f down+rs=%.2f fbnd=%.2f TOTAL=%.2f ms\n",
                 M, dt(0, 1), dt(1, 2), dt(2, 3), dt(3, 4), dt(4, 5), dt(5, 6), dt(6, 7), dt(7, 8), dt(8, 9), dt(0, 9));
  }
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int a, int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  static const bool pf_local_pair =
      !std::getenv("DSGB10_PF_LOCAL_PAIR") || std::atoi(std::getenv("DSGB10_PF_LOCAL_PAIR")) != 0;
  const bool local_emit = pf_local_pair && (a & 3) == 0 && M >= 64 && (a + 4 * p.rq) <= k.cap;
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.y, p.n, p.pl[L].ckv, kHead, kDim, p.ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
    if (local_emit)
      dsk::compressor_emit_p(p.ckvf + (size_t)p.r0 * kHead, p.cscf, p.pos + p.r0, p.n, cw,
                             attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(), st,
                             false);
  }
  if (local_emit) {
    const attn::Compressed ckv = k.compressed();
    const attn::IndexKeys ik = k.keys();
    const size_t j0 = (size_t)a, jr = (size_t)p.r0, jq = (size_t)p.rq;
    const comm::AgSeg ag[4] = {{ckv.kv + (j0 + jr) * 256, ckv.kv + j0 * 256, jq * 256},
                               {ckv.sc + (j0 + jr) * 32, ckv.sc + j0 * 32, jq * 32},
                               {ik.k + (j0 + jr) * 64, ik.k + j0 * 64, jq * 64},
                               {ik.sc + (j0 + jr) * 4, ik.sc + j0 * 4, jq * 4}};
    comm::allgather_multi(ch, ag, 4, st);
    return;
  }
  const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
  comm::allgather_multi(ch, &ag, 1, st);
  dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                         k.compressed(), k.keys(), st);
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
  for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
    const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
    int cnt = 1;
    while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
    ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
    i += cnt;
  }
  ops::iota(p.pos, s, M, st);
  for (int L = 20; L < kLayers; ++L) {
    NVTX_RANGE("rep L%02d", L);
    // here x holds this rank's replay rows' layer-L input (DSpark's hidden-state hook, a = s, M = 128)
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, snaps, s);
    ffn_p(L, M);
  }
}

// ---- a chunk ---------------------------------------------------------------------------------------

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced, int lbeg, int lend) {
  NVTX_RANGE("chunk a=%d M=%d%s%s L=[%d,%d)", a, M, ced ? " ced" : "", sp ? " sample" : "", lbeg, lend);
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  if (M < 1 || M > p.cap || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  const int L_max = ced ? 20 : kLayers;
  const bool sliced = (lbeg != 0 || lend != 0);
  const int l0 = sliced ? lbeg : 0;
  const int l1 = sliced ? lend : L_max;
  if (l0 < 0 || l0 >= l1 || l1 > L_max) die("model: bad prefill slice [%d, %d) (max %d)", l0, l1, L_max);
  const bool first_slice = (l0 == 0);
  const bool last_slice = (l1 == L_max);
  if (!last_slice && sp) die("model: prefill intermediate slice [%d, %d) cannot sample", l0, l1);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  int set = -1;
  std::vector<std::pair<int, uint8_t*>> snaps;
  if (first_slice) {
    if (p.sl_active) die("model: prefill start [%d, +%d) while slice active (slot=%d next_L=%d)", a, M, p.sl_slot, p.sl_next_L);
    // this chunk's Engram lookups, unless prefill_lookup() started them
    for (int k = 0; k < 2; ++k)
      if (p.e_pos0[k] == a && p.e_n[k] == M) set = k;
    if (set < 0) {  // after the drain either set is free on the device
      set = 1 - p.e_last;
      prefill_engram(a, M, set);
    }
    p.e_last = set;
    for (int s : snap_pos) {
      if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
      if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
    }
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    if (!last_slice) {
      p.sl_active = true;
      p.sl_ced = ced;
      p.sl_replay = false;
      p.sl_slot = cur_slot;
      p.sl_handle = handle;
      p.sl_a = a;
      p.sl_M = M;
      p.sl_next_L = l1;
      p.sl_set = set;
      p.sl_snaps = snaps;
    }
  } else {
    if (!p.sl_active || p.sl_replay || p.sl_ced != ced || p.sl_slot != cur_slot || p.sl_handle != handle ||
        p.sl_a != a || p.sl_M != M || p.sl_next_L != l0) {
      die("model: prefill resume mismatch active=%d rep=%d ced=%d/%d slot=%d/%d h=%d/%d a=%d/%d M=%d/%d L=%d/%d",
          (int)p.sl_active, (int)p.sl_replay, (int)p.sl_ced, (int)ced, p.sl_slot, cur_slot, p.sl_handle, handle,
          p.sl_a, a, p.sl_M, M, p.sl_next_L, l0);
    }
    set = p.sl_set;
    snaps = p.sl_snaps;
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = a;
    p.sl_next_L = l1;
  }
  const int slot = (last_slice && sp) ? (int)(n_steps % ops::kOutSlots) : -1;
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  if (first_slice) {
    std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
    p.a_cur = a;
    if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
      for (int i = 0; i < M; ++i)
        if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
    CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
    ops::iota(p.pos, a, M, st);
    if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
    if (!img_span.empty() && p.n > 0)
      img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
        const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
        ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
      });
    if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
    p.ced_end = ced ? a + M : -1;
  }
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  for (int L = l0; L < l1; ++L) {
    NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (spec) spec_prefill_hidden(L, a, M, snap_pos);  // DSpark: main_hidden of the rows its windows take
    if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);  // drafter2: feature dump
    attention_p(L, a, M, snaps);
    if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
    ffn_p(L, M);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!last_slice) {
    if (p.e_ag_prepped >= 0) die("model: prefill yielded at L=%d with pending engram allgather for L=%d", l1, p.e_ag_prepped);
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
    return ~0ull;
  }
  p.sl_active = false;
  p.sl_snaps.clear();
  p.e_pos0[set] = -1;  // used
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  if (ced) {
    ced_project(a, M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];  // vision: -1 marks an image position
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

uint64_t Model::Impl::prefill_ced_replay(int P, const Sampling& sp, int handle, const std::vector<int>& snap_pos,
                                         int lbeg, int lend) {
  NVTX_RANGE("ced_replay_only P=%d L=[%d,%d)", P, lbeg, lend);
  if (!bound) die("model: prefill_ced_replay before bind");
  dsk::l2pf_tune_poll();
  prefill_alloc();
  Prefill& p = *pf;
  if (P < kReplay || P > slot_ctx_[cur_slot]) die("model: bad ced_replay P=%d in slot %d", P, cur_slot);
  if ((int)hist.size() < P) die("model: ced_replay P=%d with %zu tokens", P, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: ced_replay runs the whole model");
  if (p.ced_end != P) die("model: ced_replay P=%d without matching ced_end=%d", P, p.ced_end);
  const bool sliced = (lbeg != 0 || lend != 0);
  const int l0 = sliced ? lbeg : 20;
  const int l1 = sliced ? lend : kLayers;
  if (l0 < 20 || l0 >= l1 || l1 > kLayers) die("model: bad ced_replay slice [%d, %d)", l0, l1);
  const bool first_slice = (l0 == 20);
  const bool last_slice = (l1 == kLayers);
  drain();
  std::vector<std::pair<int, uint8_t*>> at_end;
  const int s = P - kReplay, M = kReplay;
  if (first_slice) {
    if (p.sl_active) die("model: ced_replay start P=%d while slice active (slot=%d next_L=%d)", P, p.sl_slot, p.sl_next_L);
    for (int sn : snap_pos) {
      if (sn != P) die("model: ced_replay snapshot at %d != %d", sn, P);
      // Look up existing snapshot allocated during the encoder phase (never allocate a half-filled one).
      if (uint8_t* b = state_snap_find(handle, sn)) at_end.emplace_back(sn, b);
    }
    if (!last_slice) {
      p.sl_active = true;
      p.sl_ced = true;
      p.sl_replay = true;
      p.sl_slot = cur_slot;
      p.sl_handle = handle;
      p.sl_a = P;
      p.sl_M = kReplay;
      p.sl_next_L = l1;
      p.sl_set = -1;
      p.sl_snaps = at_end;
    }
  } else {
    if (!p.sl_active || !p.sl_replay || p.sl_slot != cur_slot || p.sl_handle != handle || p.sl_a != P ||
        p.sl_next_L != l0) {
      die("model: ced_replay resume mismatch active=%d rep=%d slot=%d/%d h=%d/%d P=%d/%d L=%d/%d",
          (int)p.sl_active, (int)p.sl_replay, p.sl_slot, cur_slot, p.sl_handle, handle, p.sl_a, P, p.sl_next_L, l0);
    }
    at_end = p.sl_snaps;
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = s;
    p.sl_next_L = l1;
  }
  const int slot = last_slice ? (int)(n_steps % ops::kOutSlots) : -1;
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (first_slice) {
#ifdef DSGB10_NVTX
    g_dump_a = s;
#endif
    for (int q = s; q < P; ++q)
      if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = s;
    comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
    for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
      const int cslot = (s + p.r0 + i) % kReplay, src = p.ced_src[cslot];
      int cnt = 1;
      while (i + cnt < p.n && cslot + cnt < kReplay && p.ced_src[cslot + cnt] == src) ++cnt;
      ced_copy(p, p.ced_gath + ((size_t)src * kReplay + cslot) * kCedRow, i, cnt, false, st);
      i += cnt;
    }
    ops::iota(p.pos, s, M, st);
  }
  for (int L = l0; L < l1; ++L) {
    NVTX_RANGE("rep L%02d", L);
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, at_end, s);
    ffn_p(L, M);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  if (!last_slice) {
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
    return ~0ull;
  }
  p.sl_active = false;
  p.sl_snaps.clear();
  const int Mh = kReplay;
  uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  {
    NVTX_RANGE("head");
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    const int32_t t = hist[P - 1] < 0 ? 129264 : hist[P - 1];
    next_in(n, 1, P - 1, &t, sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(P - kReplay, kReplay, handle, snap_pos, true, true);
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  // A cancelled/yielded prompt can leave an unused Engram lookahead tagged by position and
  // length alone. A new token history is a new generation, even at the same coordinates.
  if (d_->pf) d_->pf->e_pos0[0] = d_->pf->e_pos0[1] = -1;
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  // not the set of the chunk in flight; the other one's chunk has finished (prefill() drains first)
  d_->prefill_engram(a, M, 1 - p.e_last);
}

void Model::prefill_fresh() {
  if (!d_->pf) return;
  Prefill& p = *d_->pf;
  // a set whose lookups still run is waited for before its buffers are used again (prefill_engram)
  p.e_pos0[0] = p.e_pos0[1] = -1;
  p.ced_end = -1;
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced,
                        int lbeg, int lend) {
  return d_->prefill(a, M, sp, handle, snaps, ced, lbeg, lend);
}

uint64_t Model::prefill_ced_replay(int P, const Sampling& sp, int handle, const std::vector<int>& snaps,
                                   int lbeg, int lend) {
  return d_->prefill_ced_replay(P, sp, handle, snaps, lbeg, lend);
}

}  // namespace model
