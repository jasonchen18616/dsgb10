// Adversarial unit test for ExactSum192 + 8-bit distributed radix selection over 4 sharded ranks
// (129,280 vocab = 4 x 32,320) covering flat, tied, single-rank, K > 256, and top_p edge cases.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "model/sample_exact.cuh"

static constexpr int kRanks = 4;
static constexpr int kPart = 32320;
static constexpr int kVocab = kRanks * kPart;

struct Tok {
  float logit;
  uint32_t id;
};

// Reference exact CPU oracle: sort by (descending logit, ascending id), compute ExactSum192 over top-K,
// find smallest prefix whose exact mass >= top_p * Z_K.
static int oracle_nucleus_count(const std::vector<float>& logits, float T, int top_k, float top_p,
                                uint64_t& out_boundary_key) {
  std::vector<Tok> all(kVocab);
  float M = -INFINITY;
  for (int i = 0; i < kVocab; ++i) {
    all[i] = {logits[i], (uint32_t)i};
    if (logits[i] > M) M = logits[i];
  }
  std::sort(all.begin(), all.end(), [](const Tok& a, const Tok& b) {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
  });
  int K = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
  float invT = 1.f / T;
  ops::ExactSum192 Zk;
  for (int i = 0; i < K; ++i) Zk.add_f32_unit(expf((all[i].logit - M) * invT));
  double thresh = (double)top_p * Zk.to_double();
  if (top_p >= 1.f) {
    out_boundary_key = ops::make_desc_key(all[K - 1].logit, all[K - 1].id);
    return K;
  }
  ops::ExactSum192 cum;
  for (int i = 0; i < K; ++i) {
    cum.add_f32_unit(expf((all[i].logit - M) * invT));
    if (cum.to_double() >= thresh) {
      out_boundary_key = ops::make_desc_key(all[i].logit, all[i].id);
      return i + 1;
    }
  }
  out_boundary_key = ops::make_desc_key(all[K - 1].logit, all[K - 1].id);
  return K;
}

// 8-bit distributed radix selector (simulating 4 independent rank shards exchanging 256-bin histograms).
static int radix_nucleus_count(const std::vector<float>& logits, float T, int top_k, float top_p,
                               uint64_t& out_boundary_key) {
  float M = -INFINITY;
  for (int i = 0; i < kVocab; ++i)
    if (logits[i] > M) M = logits[i];
  float invT = 1.f / T;

  // Step 1: if top_k > 0 && top_k < kVocab, find exact K-th key via 8-bit radix passes
  uint64_t k_bound = ~0ull;
  int K = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
  if (K < kVocab) {
    uint64_t prefix = 0;
    int rem = K;
    for (int pass = 7; pass >= 0; --pass) {
      int shift = pass * 8;
      uint64_t mask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
      int hist[256] = {};
      for (int r = 0; r < kRanks; ++r) {
        int base = r * kPart;
        for (int j = 0; j < kPart; ++j) {
          uint64_t key = ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
          if ((key & mask) == prefix) hist[(key >> shift) & 0xffu]++;
        }
      }
      int chosen = 0;
      for (int b = 0; b < 256; ++b) {
        if (rem <= hist[b]) {
          chosen = b;
          break;
        }
        rem -= hist[b];
      }
      prefix |= ((uint64_t)chosen << shift);
    }
    k_bound = prefix;
  }

  // Step 2: compute exact Z_K across the 4 ranks using ExactSum192 (order-independent!)
  ops::ExactSum192 Zk;
  for (int r = 0; r < kRanks; ++r) {
    ops::ExactSum192 local_z;
    int base = r * kPart;
    for (int j = 0; j < kPart; ++j) {
      uint64_t key = ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
      if (key <= k_bound) local_z.add_f32_unit(expf((logits[base + j] - M) * invT));
    }
    Zk.add(local_z);
  }
  if (top_p >= 1.f) {
    out_boundary_key = k_bound;
    return K;
  }

  // Step 3: 8-bit radix descent by exact mass to locate exact top_p boundary key
  double thresh = (double)top_p * Zk.to_double();
  uint64_t prefix = 0;
  ops::ExactSum192 acc;
  int count = 0;
  for (int pass = 7; pass >= 0; --pass) {
    int shift = pass * 8;
    uint64_t mask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
    ops::ExactSum192 bmass[256];
    int bcnt[256] = {};
    for (int r = 0; r < kRanks; ++r) {
      int base = r * kPart;
      for (int j = 0; j < kPart; ++j) {
        uint64_t key = ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
        if (key <= k_bound && (key & mask) == prefix) {
          int bin = (int)((key >> shift) & 0xffu);
          bmass[bin].add_f32_unit(expf((logits[base + j] - M) * invT));
          bcnt[bin]++;
        }
      }
    }
    int chosen = 255;
    for (int b = 0; b < 256; ++b) {
      ops::ExactSum192 cand = acc;
      cand.add(bmass[b]);
      if (cand.to_double() >= thresh) {
        chosen = b;
        break;
      }
      acc = cand;
      count += bcnt[b];
    }
    prefix |= ((uint64_t)chosen << shift);
  }
  out_boundary_key = prefix;
  return count + 1;
}

int main() {
  struct Case {
    const char* name;
    float T;
    int K;
    float P;
  };
  Case cases[] = {
      {"flat_4_spikes_p95", 1.0f, 0, 0.95f},       // Codex counterexample: 122,816 tokens in nucleus!
      {"all_equal_p95", 1.0f, 0, 0.95f},           // All 129,280 logits identical
      {"tied_k257_p10", 0.7f, 257, 1.0f},          // K > 256 boundary
      {"tied_k4096_p90", 1.0f, 4096, 0.90f},       // Combined large K + top_p
      {"single_rank_hot_p99", 0.7f, 512, 0.99f},   // Concentrated mass on rank 2
  };

  int fails = 0;
  for (int ci = 0; ci < 5; ++ci) {
    std::vector<float> logits(kVocab, 0.f);
    if (ci == 0) {
      for (int r = 0; r < kRanks; ++r) logits[r * kPart + 7] = 1.0f;
    } else if (ci == 1) {
      std::fill(logits.begin(), logits.end(), 3.5f);
    } else if (ci == 2 || ci == 3) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -0.001f * (i % 500);
    } else if (ci == 4) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -5.f;
      for (int j = 0; j < 600; ++j) logits[2 * kPart + j] = 2.0f - 0.003f * j;
    }
    uint64_t ok_key = 0, rk_key = 0;
    int ok_n = oracle_nucleus_count(logits, cases[ci].T, cases[ci].K, cases[ci].P, ok_key);
    int rk_n = radix_nucleus_count(logits, cases[ci].T, cases[ci].K, cases[ci].P, rk_key);
    bool pass = (ok_n == rk_n && ok_key == rk_key);
    printf("[%s] %-22s K=%-5d P=%.2f -> oracle=%d radix=%d key_match=%d\n",
           pass ? "PASS" : "FAIL", cases[ci].name, cases[ci].K, cases[ci].P, ok_n, rk_n, ok_key == rk_key);
    if (!pass) fails++;
  }
  return fails == 0 ? 0 : 1;
}
