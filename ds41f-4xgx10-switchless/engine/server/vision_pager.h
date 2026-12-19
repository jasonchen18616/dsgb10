// Host-only part of demand-paged vision. Page coordinates are absolute prompt positions.
#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "server/vision_cache.h"

namespace srv {

inline bool valid_source(const fe::VisionSource& x, uint32_t rows) {
  if (!x.h || !x.w || uint64_t(x.h) * x.w > fe::kMaxVisionPatches) return false;
  if (rows < 3 || rows > fe::kMaxImageRows || rows != ((x.h + 2) / 3) * ((x.w + 2) / 3 + 1) + 2) return false;
  return std::any_of(std::begin(x.digest), std::end(x.digest), [](uint8_t b) { return b != 0; });
}

// Exactly one pull at a time per connection. Ticket, request and ordinal are all checked. A late
// reply after timeout/cancel is harmless (even when a new request uses the same image ordinal).
class VisionSupplySlot {
  std::mutex mu_;
  std::condition_variable cv_;
  fe::VisionNeed waiting_{};
  uint64_t serial_ = 0;
  size_t expected_ = 0;
  std::vector<char> reply_;

 public:
  bool deliver(std::vector<char>&& payload) {
    fe::VisionSupply h{};
    if (payload.size() < sizeof h) return false;
    std::memcpy(&h, payload.data(), sizeof h);
    const size_t n = payload.size() - sizeof h;
    if (h.index >= fe::kMaxImageDescriptors || h.status > 1 || !n ||
        (h.status ? n > fe::kMaxVisionErrorBytes : (n % (588 * 2) || payload.size() > fe::kMaxVisionSupplyBytes)))
      return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!waiting_.ticket || h.ticket != waiting_.ticket) return true;
    if (h.req_id != waiting_.req_id || h.index != waiting_.index || (!h.status && n != expected_) || !reply_.empty())
      return false;
    reply_ = std::move(payload);
    cv_.notify_one();
    return true;
  }

  template<class Send, class Cancel>
  bool pull(uint64_t req, uint32_t index, size_t bytes, std::vector<char>& out, std::string& error,
            Send send, Cancel cancelled) {
    using namespace std::chrono;
    std::unique_lock<std::mutex> lock(mu_);
    if (waiting_.ticket || serial_ == UINT64_MAX) {
      error = "vision: overlapping or exhausted image tickets";
      return false;
    }
    const fe::VisionNeed need{req, ++serial_, index, 0};
    waiting_ = need;
    expected_ = bytes;
    lock.unlock();
    try {
      send(need);
    } catch (...) {
      lock.lock();
      waiting_ = {};
      reply_.clear();
      throw;
    }
    lock.lock();
    const auto deadline = steady_clock::now() + seconds(30);
    while (reply_.empty() && !cancelled() && steady_clock::now() < deadline) cv_.wait_for(lock, milliseconds(25));
    waiting_ = {};
    out = std::exchange(reply_, {});
    if (out.empty()) {
      error = "vision: image source timed out or was cancelled";
      return false;
    }
    fe::VisionSupply h;
    std::memcpy(&h, out.data(), sizeof h);
    if (!h.status) return true;
    // Don't forward arbitrary strings (which could contain image data or local paths).
    const std::string why(out.data() + sizeof h, out.size() - sizeof h);
    error = why.starts_with("cannot read") ? "cannot read image: pixel decode failed at index " + std::to_string(index)
            : why == "native vision source store is busy" ? why : "vision: image source unavailable";
    return false;
  }
};

struct VisionPage {
  std::vector<int32_t> bounds;  // all starts, then all exclusive ends, as kCmdImages expects
  std::vector<uint16_t> data;
  // A lone cold image may return its checked SUPPLY instead of rows. Only the
  // scheduler can turn it into a collective. No page is installable meanwhile.
  std::vector<char> pending;
  std::string error;
  size_t ram = 0, disk = 0, encoded = 0, patch_bytes = 0;
  double supply_s = 0, encode_s = 0, disk_s = 0;

  bool pending_for(uint64_t request, uint32_t index, size_t bytes) const {
    if (pending.size() != sizeof(fe::VisionSupply) + bytes) return false;
    fe::VisionSupply h;
    std::memcpy(&h, pending.data(), sizeof h);
    return h.req_id == request && h.index == index && h.ticket != 0 && !h.status;
  }
};

inline bool sp4_candidate(bool idle, size_t bounds, const fe::VisionSource& src) {
  return idle && bounds == 2 && uint64_t(src.h) * src.w >= 2048;
}

// A sampled CED pass reruns the last 128 positions, including gate_bias_vl. Keep their spans
// even when the final chunk is text-only. Injection itself clips to the actual input chunk.
inline int page_lo(int pos, int end, int n, int replay) {
  return end == n ? std::min(pos, n - replay) : pos;
}

inline auto first_image(const std::vector<fe::ImageSpan>& spans, int pos) {
  return std::partition_point(spans.begin(), spans.end(), [pos](const auto& sp) {
    return int(sp.start + sp.rows) <= pos;
  });
}

// Do every fallible operation before committing the broadcast. The shared references last only
// through the copy for one intersection; a full-history cache pin defeats bounded paging.
template<class Load>
VisionPage stage_page(const std::vector<fe::ImageSpan>& spans, int lo, int hi, Load load) {
  VisionPage page;
  const auto begin = first_image(spans, lo);
  auto end = begin;
  size_t rows = 0;
  for (; end != spans.end() && int(end->start) < hi; ++end)
    rows += std::min(int(end->start + end->rows), hi) - std::max(int(end->start), lo);
  const size_t count = end - begin;
  page.bounds.resize(2 * count);
  page.data.reserve(rows * fe::kImageDim);
  for (auto it = begin; it != end; ++it) {
    const size_t j = it - begin;
    const int a = std::max(int(it->start), lo), b = std::min(int(it->start + it->rows), hi);
    page.bounds[j] = a;
    page.bounds[j + count] = b;
    const VisionRowPtr block = load(uint32_t(it - spans.begin()), page);
    if (count == 1 && !block && page.error.empty() && !page.pending.empty()) {
      page.bounds.clear();
      return page;
    }
    if (!block || !page.pending.empty() || block->size() != size_t(it->rows) * fe::kImageDim) {
      page.pending.clear();
      if (page.error.empty()) page.error = "vision: missing or inconsistent source rows";
      page.data.clear();
      page.bounds.clear();
      return page;
    }
    const auto start = block->begin() + size_t(a - it->start) * fe::kImageDim;
    page.data.insert(page.data.end(), start, start + size_t(b - a) * fe::kImageDim);
  }
  return page;
}

}  // namespace srv
