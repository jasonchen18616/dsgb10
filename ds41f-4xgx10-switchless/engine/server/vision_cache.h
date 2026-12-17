// Host-side vision rows, shared by the patch cache, leases and in-flight requests.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/frontend_protocol.h"

namespace srv {

constexpr size_t kVisionCacheRows = 55000;
constexpr size_t kMaxLeases = 4096;

// Counted once per allocation, returned by the shared_ptr's deleter when its last reference is
// dropped (the deleter may run on a request thread while the Io thread allocates, hence atomic).
struct VisionRowLedger {
  std::atomic<size_t> rows{0};
};

// Immutable once constructed.  Its constructor charges the ledger and its destructor (the last
// shared_ptr's) returns the rows; make_shared<VisionRowBlock> does one allocation, so a failure
// cannot leave a half-charged block.  The vector-like accessors keep the row loops unchanged.
struct VisionRowBlock {
  std::vector<uint16_t> v;
  size_t nrows = 0;
  std::shared_ptr<VisionRowLedger> ledger;
  VisionRowBlock(std::vector<uint16_t>&& data, size_t rows, std::shared_ptr<VisionRowLedger> l)
      : v(std::move(data)), nrows(rows), ledger(std::move(l)) {
    ledger->rows.fetch_add(nrows, std::memory_order_relaxed);
  }
  VisionRowBlock(const VisionRowBlock&) = delete;
  VisionRowBlock& operator=(const VisionRowBlock&) = delete;
  ~VisionRowBlock() { ledger->rows.fetch_sub(nrows, std::memory_order_relaxed); }
  size_t size() const { return v.size(); }
  const uint16_t* data() const { return v.data(); }
  std::vector<uint16_t>::const_iterator begin() const { return v.begin(); }
  std::vector<uint16_t>::const_iterator end() const { return v.end(); }
};
using VisionRowPtr = std::shared_ptr<const VisionRowBlock>;
using VisionLeases = std::unordered_map<uint64_t, VisionRowPtr>;

inline VisionRowPtr share_vision_rows(std::vector<uint16_t>&& data, size_t rows,
                                      const std::shared_ptr<VisionRowLedger>& ledger) {
  return std::make_shared<VisionRowBlock>(std::move(data), rows, ledger);
}

struct VisionLookupResult {
  fe::VisionLookupResultHeader header;
  uint64_t leases[fe::kMaxImages];
};

// Caller holds lease_mu_. The patch SHA-256 + grid is the PREPARE key; the digest in the entry
// identifies the actual bf16 output. Unlike connection-local leases this cache survives reconnects.
class VisionCache {
  using Digest = std::array<uint8_t, 32>;
  struct Entry {
    VisionRowPtr rows;
    Digest digest;
    uint64_t used;
  };
  std::unordered_map<std::string, Entry> entries_;
  size_t cached_rows_ = 0;  // cached subset of the ledger, not a second charge
  uint64_t clock_ = 0;

 public:
  VisionRowPtr find(const std::string& key, size_t nrows, Digest& digest) {
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.rows->nrows != nrows) return {};
    it->second.used = ++clock_;
    digest = it->second.digest;
    return it->second.rows;
  }

  // Only evict cache-only blocks: dropping a pinned entry would free no ledger rows and could
  // cause the next PREPARE to encode a second copy while the first is still live.
  bool evict() {
    auto victim = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->second.rows.use_count() != 1) continue;
      if (victim == entries_.end() || it->second.used < victim->second.used) victim = it;
    }
    if (victim == entries_.end()) return false;
    cached_rows_ -= victim->second.rows->nrows;
    entries_.erase(victim);
    return true;
  }

  void insert(std::string key, const VisionRowPtr& rows, const Digest& digest) {
    if (rows->nrows > kVisionCacheRows) return;
    while (cached_rows_ + rows->nrows > kVisionCacheRows || entries_.size() >= kMaxLeases) {
      if (!evict()) return;  // all pinned; leave the new block uncached
    }
    if (entries_.emplace(std::move(key), Entry{rows, digest, ++clock_}).second) cached_rows_ += rows->nrows;
  }

  // False means malformed. Scan at most 100 x 4096 entries, with no secondary index to invalidate.
  // Hit pointers stay local to this locked call; only the separate lease map can rehash.
  bool lookup(const std::vector<char>& payload, VisionLeases& leases, uint64_t& next, VisionLookupResult& out) {
    fe::VisionLookupHeader h;
    if (payload.size() < sizeof h) return false;
    std::memcpy(&h, payload.data(), sizeof h);
    if (!h.count || h.count > fe::kMaxImages || h.reserved ||
        payload.size() != sizeof h + h.count * sizeof(fe::VisionLookupItem)) return false;

    Entry* hits[fe::kMaxImages]{};
    size_t needed = 0;
    for (size_t i = 0; i < h.count; ++i) {
      fe::VisionLookupItem item;
      std::memcpy(&item, payload.data() + sizeof h + i * sizeof item, sizeof item);
      if (item.rows < 3 || item.rows > fe::kMaxImageRows) return false;
      for (auto& kv : entries_) {
        Entry& e = kv.second;
        if (e.rows->nrows == item.rows && std::memcmp(e.digest.data(), item.digest, sizeof item.digest) == 0) {
          hits[i] = &e;
          ++needed;
          break;
        }
      }
    }

    // All-or-none, counting duplicate hits separately. Even at capacity an all-miss batch succeeds.
    out = {{h.id, h.count, 0}, {}};
    if (leases.size() + needed > kMaxLeases || needed > UINT64_MAX - next) {
      out.header.status = 1;
      return true;
    }
    for (size_t i = 0; i < h.count; ++i) {
      if (!hits[i]) continue;
      hits[i]->used = ++clock_;
      out.leases[i] = ++next;
      leases.emplace(next, hits[i]->rows);
    }
    return true;
  }
};

}  // namespace srv
