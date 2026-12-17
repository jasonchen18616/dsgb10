// Unified calibrated per-(active S, body bucket) step-latency tables for batch speculative decoding (v7 Bet 1).
// Indexed by b = model::ops::spec_body(R) + 1:
//   b = 0      : invalid
//   b = 1..16  : exact bodies R = 1..16
//   b = 17..24 : wide64 buckets {20, 24, 28, 32, 40, 48, 56, 64}
// Deterministic integer microseconds used identically on all 4 TP ranks.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "model/spec_batch.h"

namespace model {

constexpr int kBatchCostBuckets = 25;

// Representative full-step GPU microseconds C[S][b] for active session count S = 0..16, bucket b = 0..24.
// S = 1..5, b = 1..16 retain the calibrated R<=16 empirical table; S = 6..16 and wide buckets b = 17..24
// are fit to live 4x GB10 (sm_121a) OEA=off, CERT=1, WIDE=64, WIDE_EXACT=95, WIDE_AR=2 telemetry.
inline constexpr uint32_t kBatchCostUsV7[ops::kMaxSess + 1][kBatchCostBuckets] = {
    {0},
    // S = 1 (exact 1..16, wide 20..64)
    {0, 18800, 21900, 25000, 27600, 30800, 33100, 35800, 38200, 40500, 42800, 45100, 47400, 49700, 52000, 54300, 56600,
     71000, 78200, 85400, 92600, 107000, 121400, 135800, 150200},
    // S = 2
    {0, 18400, 22900, 26000, 28800, 31700, 34700, 38800, 39300, 40400, 43700, 45300, 47000, 49300, 51600, 53900, 56200,
     71600, 78800, 86000, 93200, 107600, 122000, 136400, 150800},
    // S = 3
    {0, 18600, 22900, 26200, 29400, 32800, 35600, 39000, 40800, 43800, 46100, 48300, 50500, 52700, 54900, 57100, 59300,
     72200, 79400, 86600, 93800, 108200, 122600, 137000, 151400},
    // S = 4
    {0, 18700, 22100, 25700, 31400, 36000, 39200, 42200, 44300, 45300, 48100, 50500, 51600, 54000, 54800, 57500, 59000,
     72800, 80000, 87200, 94400, 108800, 123200, 137600, 152000},
    // S = 5
    {0, 18700, 22100, 25700, 31400, 37000, 40200, 42800, 45600, 46800, 49800, 52200, 53400, 56000, 57200, 59600, 61200,
     73400, 80600, 87800, 95000, 109400, 123800, 138200, 152600},
    // S = 6
    {0, 19400, 22800, 26400, 32100, 37700, 40900, 43500, 46300, 47500, 50500, 52900, 54100, 56700, 57900, 60300, 61900,
     74400, 81600, 88800, 96000, 110400, 124800, 139200, 153600},
    // S = 7
    {0, 20100, 23500, 27100, 32800, 38400, 41600, 44200, 47000, 48200, 51200, 53600, 54800, 57400, 58600, 61000, 62600,
     75200, 82400, 89600, 96800, 111200, 125600, 140000, 154400},
    // S = 8 (live: R=12: 55.8ms, R=14: 60.5ms, R=15: 62.5ms, R=16: 64.3ms, Rb=20: 76.5ms, Rb=24: 85.7ms, Rb=28: 91.6ms)
    {0, 20800, 24200, 27800, 33500, 39100, 42300, 44900, 47700, 48900, 51900, 54300, 55800, 58300, 60500, 62500, 64300,
     76500, 85700, 91600, 98500, 112400, 126800, 141200, 155600},
    // S = 9
    {0, 21300, 24700, 28300, 34000, 39600, 42800, 45400, 48200, 49400, 52400, 54800, 56300, 58800, 60500, 63000, 64800,
     76600, 83800, 91400, 98600, 113000, 127400, 141800, 156200},
    // S = 10
    {0, 21800, 25200, 28800, 34500, 40100, 43300, 45900, 48700, 49900, 52900, 55300, 56800, 59300, 61000, 63500, 65300,
     77200, 84400, 92000, 99200, 113600, 128000, 142400, 156800},
    // S = 11
    {0, 22300, 25700, 29300, 35000, 40600, 43800, 46400, 49200, 50400, 53400, 55800, 57300, 59800, 61500, 64000, 65800,
     77800, 85000, 92600, 99800, 114200, 128600, 143000, 157400},
    // S = 12
    {0, 22800, 26200, 29800, 35500, 41100, 44300, 46900, 49700, 50900, 53900, 56300, 57800, 60300, 62000, 64500, 66300,
     78400, 85600, 93200, 100400, 114800, 129200, 143600, 158000},
    // S = 13
    {0, 23300, 26700, 30300, 36000, 41600, 44800, 47400, 50200, 51400, 54400, 56800, 58300, 60800, 62500, 65000, 66800,
     79000, 86200, 93800, 101000, 115400, 129800, 144200, 158600},
    // S = 14
    {0, 23800, 27200, 30800, 36500, 42100, 45300, 47900, 50700, 51900, 54900, 57300, 58800, 61300, 63000, 65500, 67300,
     79600, 86800, 94400, 101600, 116000, 130400, 144800, 159200},
    // S = 15
    {0, 24300, 27700, 31300, 37000, 42600, 45800, 48400, 51200, 52400, 55400, 57800, 59300, 61800, 63500, 66000, 67800,
     80200, 87400, 95000, 102200, 116600, 131000, 145400, 159800},
    // S = 16 (live: R=16: 68.3ms, Rb=24: 87.5ms, Rb=28: 95.1ms, Rb=32: 102.5ms, Rb=40: 119.5ms)
    {0, 24800, 28200, 31800, 37500, 43100, 46300, 48900, 51700, 52900, 55900, 58300, 59800, 62300, 64000, 66500, 68300,
     80800, 87800, 95200, 102500, 119500, 134000, 148500, 163000},
};

inline uint32_t batch_tail_us(int S, int b) {
  if (S < 1 || S > ops::kMaxSess || b < 1 || b >= kBatchCostBuckets) return 0;
  const uint32_t base = kBatchCostUsV7[S][b];
  // Upper-tail guard: +6% for exact R<=16, +8% for wide64 buckets.
  return b <= kDecodeRows ? (base * 106u) / 100u : (base * 108u) / 100u;
}

// Per-S ITL latency cap in microseconds (DSGB10_BATCH_MAX_STEP_US: "auto", "0", or explicit us).
inline uint32_t batch_max_step_us(int S) {
  static const int mode = [] {
    const char* v = std::getenv("DSGB10_BATCH_MAX_STEP_US");
    if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;  // auto
    return std::atoi(v);
  }();
  if (mode >= 0) return (uint32_t)mode;
  // Auto per-S ITL tail caps (compared against batch_tail_us = 1.06x..1.08x representative):
  //   S <= 5  : uncapped (R<=16 already <= 62ms)
  //   S = 6..8: 72ms tail cap (keeps C=6..8 in exact R<=16 <= 64.3ms, eliminating 85-112ms wide spikes)
  //   S = 9..12: 95ms tail cap (allows up to Rb=24 <= 86ms)
  //   S = 13..16: 104ms tail cap (allows up to Rb=28 <= 95ms, eliminating 102-126ms Rb>=32 spikes)
  if (S <= 5) return 0;
  if (S <= 8) return 72000u;
  if (S <= 12) return 95000u;
  return 104000u;
}

inline uint32_t batch_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > ops::kMaxSess) return 0;
  uint32_t mask = 0;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && kBatchCostUsV7[S][b] > 0) {
      if (max_step_us == 0 || batch_tail_us(S, b) <= max_step_us) mask |= (1u << b);
    }
  }
  // Always allow mandatory R = S (0 drafts) so every live session makes progress.
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1u << b0);
  return mask;
}

inline int batch_resume_row_cap(int S, int rows_cap, uint32_t max_step_us) {
  if (max_step_us == 0 || S < 1 || S > ops::kMaxSess) return rows_cap;
  const uint32_t mask = batch_allowed_mask(S, rows_cap, max_step_us);
  int best = S;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if ((mask >> b) & 1u) best = R;
  }
  return best;
}

}  // namespace model
