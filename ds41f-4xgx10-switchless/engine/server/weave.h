// The prefill interleave's decisions (serve.cpp: weave, chunk, run), apart from the server's commands and
// I/O, so that tests/weave_model.cpp runs these same functions through every state of a small universe.
// Plain values only: no clock, no I/O.
#pragma once
#include <algorithm>
#include <cstdint>

namespace srv::weave {

// A span ending at the confirmed restart point is already in KV. A partial hit
// still installs image rows in the model shared by all reads.
constexpr bool needs_image_rows(uint32_t start, uint32_t rows, int pos) {
  return uint64_t(start) + rows > uint64_t(pos);
}

constexpr bool can_interleave(int weave_ms, bool ced, bool owns_images) {
  return weave_ms > 0 && ced && !owns_images;
}

// No SUBMIT can be admitted between the encoder's final piece and its replay (nor during a
// layer slice). A queued SUBMIT must not repeatedly re-arm the decode turn in that interval.
constexpr bool consumed_turn(bool slice_active, uint64_t replay, bool waiting, bool grace) {
  return slice_active || replay != 0 || !waiting || grace;
}

constexpr uint32_t slack_us(uint32_t target, uint32_t guard, double elapsed_s) {
  const double remaining = double(target) - double(guard) - 1e6 * std::max(0.0, elapsed_s);
  return remaining <= 0 ? 0u : std::max(1u, uint32_t(remaining));
}

// A long *uncached* suffix competes with one or two ongoing streams. Keep ordinary
// turns and saturated batches on the low-latency policy. Only rank 0 makes timing
// decisions; the other ranks receive literal rows, layer ranges and step counts.
struct LongPolicy {
  int rows = 0;
  int steps = 3;
  uint32_t gap_us = 260000;

  bool eligible(int uncached, int active, int base) const {
    return rows > base && base > 0 && uncached >= 32768 && active >= 1 && active <= 2;
  }

  int width(int uncached, int remaining, int active, int base, int ceiling) const {
    if (!eligible(uncached, active, base)) return base;
    // Keep the high-throughput AB-FFN path for the bulk of a long history. Avoid
    // fragmentation at the tail; the last partial piece is clipped by piece().
    int cap = uncached >= 65536 ? rows : std::min(rows, 4096);
    if (active > 1) cap = std::min(cap, 6144);
    if (remaining <= 16384) cap = std::min(cap, 4096);
    return std::max(base, std::min(cap, ceiling));
  }

  // As in the regular interleave, ms is a soft target rounded to a whole number of
  // steps. The step ceiling, rather than a wall clock on each rank, is authoritative.
  int budget(int ms, double first_ms, double step_ms) const {
    if (ms <= 0 || steps <= 1 || first_ms >= ms || !(step_ms > 0)) return 1;
    return std::min(steps, 1 + int((ms - first_ms) / std::max(1., step_ms) + .5));
  }
};

// Never yield between an Engram allgather and its consumer (after layers 0 and 13).
// An already staged full-size page can encounter new decoders; subdivide its compute,
// not its ownership. Large pieces deliberately use more, shorter layer ranges.
constexpr int encoder_cut(int begin, int rows, bool adaptive, bool staging = false) {
  // A concurrent ViT submission competes with the resident's next verify launch on
  // rank 0. Leave extra room even when the preceding text-only slices were fast.
  if (adaptive && (rows > 8192 || (staging && rows > 4096)))
    return begin < 4 ? 4 : begin < 7 ? 7 : begin < 10 ? 10 : begin < 13 ? 13 : begin < 16 ? 16 : 20;
  if (adaptive && rows > 6144) return begin < 5 ? 5 : begin < 10 ? 10 : begin < 15 ? 15 : 20;
  return begin < 7 ? 7 : begin < 15 ? 15 : 20;
}

// Feedback controls *future* shapes, never a piece with staging or layers in progress.
// Shrink rapidly on a late first decode. Grow only after several consecutive comfortable gaps.
struct GapFeedback {
  int ceiling = 12288, comfortable = 0;
  void note(int rows, int base, int limit, double gap_ms, uint32_t target_us) {
    if (rows < base || gap_ms <= 0 || base >= limit) return;
    if (gap_ms * 1000 > target_us) {
      ceiling = std::max(base, std::min(ceiling, rows - 2048));
      comfortable = 0;
    } else if (gap_ms * 1000 < .81 * target_us) {
      if (++comfortable >= 3) {
        ceiling = std::min(limit, ceiling + 2048);
        comfortable = 0;
      }
    } else comfortable = 0;
  }
};

constexpr uint64_t kWaitedEvery = 4;  // every fourth chunk is the longest-waiting read's

// A prompt read in progress, as the decisions see it.
struct Entry {
  uint64_t serial = 0;  // the server's count of reads
  int n = 0, pos = 0;   // the prompt's positions; the next to read
  bool ced = false;     // a CED read: its sampling chunk replays the last `replay` positions its chunks kept
  bool again = true;    // its next chunk comes right after this one, as far as the server can tell
  uint64_t picked = 0;  // the count of chunks given when it last had one
};

// The read that has chunk number `no`, of the reads in progress: the one with the fewest rows left (a short
// prompt is not held up by a long one); every kWaitedEvery-th chunk the one that waited longest for one
// (every read keeps going whatever arrives).
template <class It>
It pick(It first, It last, uint64_t no) {
  It it = first;
  const bool waited = no % kWaitedEvery == 0;
  for (It k = first; k != last; ++k)
    if (waited ? k->picked < it->picked : k->n - k->pos < it->n - it->pos) it = k;
  return it;
}

// The model's prefill state (the Engram lookups started ahead, CED's kept positions) is that of the read
// whose chunk the last prefill command was, up to where that chunk ended.
struct Last {
  uint64_t serial = 0;
  int end = -1;
};

// A read's next prefill command.
struct Piece {
  int rows = 0;
  bool last = false;       // the read's last: it samples
  bool fresh = false;      // it does not go on from the last prefill command (kPfFresh)
  bool lookahead = false;  // the piece after it comes next: its Engram lookups start with this one
  bool more = false;       // the piece after it may not be parted from this one: it is issued at once
};
// Prevent a CED remainder shorter than `replay` (which would force Piece::more = true and run two chunks
// back-to-back without yielding to decode).
inline int ced_chunk_rows(int rem, int cr, int replay) {
  if (rem > cr && rem < cr + replay) {
    const int lead = rem - replay;
    if (lead > 0) return lead;
  }
  return cr;
}

inline Piece piece(const Entry& e, Last& pf, int chunk_rows, int replay) {
  Piece p;
  p.rows = std::min(chunk_rows, e.n - e.pos);
  p.last = e.pos + p.rows == e.n;
  p.fresh = pf.serial != e.serial || pf.end != e.pos;
  pf = {e.serial, e.pos + p.rows};
  const int rest = e.n - e.pos - p.rows;
  // a CED remainder shorter than the replay needs the positions the chunk before it kept
  p.more = rest > 0 && e.ced && rest < replay;
  p.lookahead = rest > 0 && (p.more || e.again);
  return p;
}

// What the loop does with reads in progress: a chunk of one, then a run of the requests decoding (which
// the interleave pauses after weave_ms; nothing, when none decodes), and so on.
struct Sched {
  uint64_t reads = 0;       // reads begun
  uint64_t picks = 0;       // chunks given
  bool decode_due = false;  // a chunk ran since the last run: a run is next, else a chunk (chunk_to)
  Last pf;

  // A read begins. It has waited for a chunk from now on: a new read never passes for the one that waited
  // longest, or reads that keep arriving would take every chunk of the longest-waiting read's.
  void admit(Entry& e) {
    e.serial = ++reads;
    e.picked = picks;
  }
  // The requests decoding had a run (one that a new request cut short does not count), with reads in
  // progress or without: a read that arrives after it has its first chunk before their next.
  void ran() { decode_due = false; }
  // The read that has the next chunk, of chunk_rows rows at most. Its `again`: whether the chunk after
  // that is its own too when nothing arrives.
  template <class It>
  It chunk_to(It first, It last, int chunk_rows) {
    const It it = pick(first, last, ++picks);
    it->picked = picks;
    it->pos += chunk_rows;
    it->again = it->pos < it->n && pick(first, last, picks + 1) == it;
    it->pos -= chunk_rows;
    decode_due = true;
    return it;
  }
};

// Turns (--slice) under the interleave: a request's run that the interleave paused after `sampled` tokens
// goes on with what is left of its turn in its next run; without this a run cut every weave_ms would never
// give the requests waiting for a slot their turn.
inline int turn_left(int turn, int slice) { return std::max(1, slice - turn); }
// true: the turn is over (its runs' tokens add up to a turn's)
inline bool turn_spent(int& turn, int slice, int sampled) {
  turn += sampled;
  if (turn < slice) return false;
  turn = 0;
  return true;
}

}  // namespace srv::weave
