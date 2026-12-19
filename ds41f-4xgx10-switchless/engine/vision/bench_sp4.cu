// Four real ranks, one image per step. No LLM, frontend, media decoder or Python.
// On every host: bench_sp4 --rank R --fleet fleet.conf --manifest vision_weights.manifest
// Timings are rank-0 wall time from enqueue to stream completion; SP4 includes the
// input broadcast and all encoder collectives. Validation is outside both timers.
#include "comm/collectives.h"
#include "common/frontend_protocol.h"
#include "common/sha256.h"
#include "vision/vision.h"
#include "vision/vision_weights.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
using bf16 = __nv_bfloat16;
static_assert(comm::kRanks == 4 && sizeof(bf16) == 2);

[[noreturn]] void fail(const std::string& why) {
  std::fprintf(stderr, "bench_sp4: %s\n", why.c_str());
  std::exit(1);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

struct Args {
  comm::Options ring;
  std::string manifest;
  int iters = 5, warmup = 2;
  std::vector<std::pair<int, int>> grids;
};

Args parse(int argc, char** argv) {
  Args a;
  a.ring.port = 19620;
  a.ring.cap = 16 << 20;
  a.ring.bootstrap_timeout_s = 90;
  for (int i = 1; i < argc; ++i) {
    const std::string name = argv[i];
    auto value = [&]() {
      if (++i >= argc) fail("missing value for " + name);
      return argv[i];
    };
    auto number = [&](int lo, int hi) {
      const char* first = value();
      const char* last = first + std::strlen(first);
      int n = 0;
      const auto res = std::from_chars(first, last, n);
      if (res.ec != std::errc{} || res.ptr != last || n < lo || n > hi) fail("invalid " + name);
      return n;
    };
    if (name == "--rank") a.ring.rank = number(0, 3);
    else if (name == "--fleet") a.ring.fleet = value();
    else if (name == "--manifest") a.manifest = value();
    else if (name == "--port") a.ring.port = number(1024, 65535);
    else if (name == "--cap") a.ring.cap = number(4096, 64 << 20);
    else if (name == "--iters") a.iters = number(1, 10000);
    else if (name == "--warmup") a.warmup = number(0, 1000);
    else if (name == "--grid") {
      const int h = number(1, fe::kMaxVisionPatches), w = number(1, fe::kMaxVisionPatches);
      if (h * w < 16 || unsigned(h * w) > fe::kMaxVisionPatches ||
          unsigned(dsv::VisionEncoder::layout(h, w).rows) > fe::kMaxImageRows) fail("grid exceeds serving limits");
      a.grids.emplace_back(h, w);
    } else fail("unknown option: " + name);
  }
  if (a.ring.rank < 0 || a.manifest.empty())
    fail("--rank R --manifest FILE [--fleet FILE] [--port P] [--cap BYTES] [--grid H W]... [--iters N] [--warmup N]");
  if (a.grids.empty()) a.grids = {{39, 39}, {52, 92}, {65, 120}, {78, 120}};
  return a;
}

// Rank-local paths can differ; actual weight bytes, layout and collective schedule must agree.
void preflight(comm::Ring& ring, const Args& a, const dsw::VisionWeights& weights) {
  std::ifstream file(a.manifest, std::ios::binary);
  const std::string manifest((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (manifest.empty() || file.bad()) fail("cannot read weight manifest");
  std::string schedule = std::to_string(a.ring.cap) + ":" + std::to_string(a.iters) + ":" + std::to_string(a.warmup);
  for (const auto& [h, w] : a.grids) schedule += ":" + std::to_string(h) + "x" + std::to_string(w);
  using Profile = std::array<std::array<uint8_t, 32>, 3>;
  const Profile sig{fe::sha256(schedule.data(), schedule.size()), fe::sha256(manifest.data(), manifest.size()),
                    fe::sha256(weights.data(), weights.data_bytes())};
  Profile all[comm::kRanks];
  ring.allgather_host(&sig, all, sizeof sig);
  for (const auto& peer : all) {
    if (peer[0] != sig[0]) fail("rank benchmark options differ");
    if (peer[1] != sig[1] || peer[2] != sig[2]) fail("rank manifests or packed weights differ");
  }
}

double report(const char* name, std::vector<double> samples) {
  std::printf(" %s_ms=[", name);
  for (size_t i = 0; i < samples.size(); ++i) std::printf("%s%.3f", i ? "," : "", samples[i]);
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  const double median = (samples[(n - 1) / 2] + samples[n / 2]) / 2;
  std::printf("] min=%.3f median=%.3f mean=%.3f p95=%.3f", samples.front(), median,
              std::accumulate(samples.begin(), samples.end(), 0.0) / n, samples[(95 * n - 1) / 100]);
  return median;
}

void measure(comm::Ring& ring, const Args& a, dsv::VisionEncoder& enc, bf16* input, bf16* reference,
             bf16* distributed, cudaStream_t stream, int h, int w) {
  const bool root = ring.rank() == 0;
  const int rows = dsv::VisionEncoder::layout(h, w).rows;
  std::vector<uint16_t> host_input(root ? size_t(h) * w * dsv::kPatchDim : 0);
  std::vector<uint16_t> expected(size_t(rows) * dsv::kOutDim), actual(expected.size());
  const size_t bytes = expected.size() * sizeof(uint16_t);
  std::mt19937 rng(0x4e533400u ^ (unsigned(h) << 16) ^ unsigned(w));
  std::vector<double> local_ms, sp4_ms;
  for (int i = -a.warmup; i < a.iters; ++i) {
    alarm(90);  // fail boundedly even if one peer loses a GPU or an outstanding collective stalls
    if (root) {
      // Independent random signs and mantissas in the normal pixel range, no zero patches.
      for (auto& x : host_input) x = uint16_t(0x3e00u | (rng() & 0x81ffu));
    } else {
      // Poison every round: a local fallback or a stale input broadcast must not pass.
      check(cudaMemsetAsync(input, 0xff, size_t(fe::kMaxVisionPatches) * dsv::kPatchDim * 2, stream));
    }
    check(cudaMemsetAsync(reference, 0xff, bytes, stream));
    check(cudaMemsetAsync(distributed, 0x5a, bytes, stream));
    check(cudaStreamSynchronize(stream));
    for (int phase = 0; phase < 2; ++phase) {
      const bool parallel = (phase != 0) != ((i + a.warmup) % 2 != 0);
      if (root) {
        check(cudaMemcpyAsync(input, host_input.data(), host_input.size() * 2, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
      }
      ring.barrier();
      if (!root && !parallel) continue;
      std::string err;
      const auto start = std::chrono::steady_clock::now();
      const bool ok = parallel ? enc.encode_sp4(input, h, w, distributed, ring.dev(), stream, &err)
                               : enc.encode_patches(input, h, w, reference, stream, &err);
      if (!ok) fail(err);
      check(cudaStreamSynchronize(stream));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (root && i >= 0) (parallel ? sp4_ms : local_ms).push_back(ms);
    }
    ring.barrier();
    comm::broadcast_from_zero(ring.dev(), reference, bytes, stream);
    check(cudaMemcpyAsync(expected.data(), reference, bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), distributed, bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    size_t bad = 0;
    for (size_t j = 0; j < expected.size(); ++j) {
      if (expected[j] == actual[j] && (expected[j] & 0x7f80) != 0x7f80) continue;
      if (!bad++) std::fprintf(stderr, "rank %d grid=%dx%d iter=%d first mismatch or nonfinite at [%zu,%zu]: %04x vs %04x\n",
                              ring.rank(), h, w, i, j / dsv::kOutDim, j % dsv::kOutDim, unsigned(expected[j]), unsigned(actual[j]));
    }
    size_t errors[comm::kRanks];
    ring.allgather_host(&bad, errors, sizeof bad);
    if (std::any_of(std::begin(errors), std::end(errors), [](size_t n) { return n != 0; })) {
      std::fprintf(stderr, "FAIL grid=%dx%d rank_errors=%zu,%zu,%zu,%zu\n", h, w, errors[0], errors[1], errors[2], errors[3]);
      std::exit(1);
    }
  }
  if (root) {
    std::printf("PASS grid=%dx%d patches=%d rows=%d exact=4/4 warmup=%d iters=%d", h, w, h * w, rows, a.warmup, a.iters);
    const double one = report("local", local_ms);
    const double four = report("sp4", sp4_ms);
    std::printf(" speedup=%.3fx\n", one / four);
  }
}
}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const Args a = parse(argc, argv);
  alarm(150);
  check(cudaSetDevice(0));
  comm::Ring ring(a.ring);
  dsv::VisionEncoder enc;
  try {
    const auto weights = dsw::VisionWeights::load(a.manifest);
    preflight(ring, a, weights);
    dsv::Config cfg;
    cfg.max_patches = fe::kMaxVisionPatches;
    cfg.max_aligner_rows = fe::kMaxImageRows;
    std::string err;
    if (!enc.init(cfg, weights, &err)) fail(err);
  } catch (const std::exception& e) {
    fail(e.what());
  }
  bf16 *input, *reference, *distributed;
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaMalloc(&input, size_t(fe::kMaxVisionPatches) * dsv::kPatchDim * 2));
  check(cudaMalloc(&reference, size_t(fe::kMaxImageRows) * dsv::kOutDim * 2));
  check(cudaMalloc(&distributed, size_t(fe::kMaxImageRows) * dsv::kOutDim * 2));
  for (const auto& [h, w] : a.grids) measure(ring, a, enc, input, reference, distributed, stream, h, w);
  check(cudaStreamDestroy(stream));
  check(cudaFree(distributed));
  check(cudaFree(reference));
  check(cudaFree(input));
  ring.barrier();
  return 0;
}
