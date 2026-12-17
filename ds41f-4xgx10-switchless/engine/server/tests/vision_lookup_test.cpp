// From repo root: g++ -std=c++17 -O2 -Iengine engine/server/tests/vision_lookup_test.cpp -o /tmp/vision_lookup_test
#include "server/vision_cache.h"
#include "common/sha256.h"

#undef NDEBUG  // exercise every check even if the host uses release flags
#include <cassert>
#include <cstdio>

namespace {

constexpr uint64_t kId = 0x1020304050607080ULL;

std::vector<char> request(const std::vector<fe::VisionLookupItem>& items, uint32_t reserved = 0) {
  const fe::VisionLookupHeader h{kId, uint32_t(items.size()), reserved};
  const size_t bytes = items.size() * sizeof(fe::VisionLookupItem);
  std::vector<char> payload(sizeof h + bytes);
  std::memcpy(payload.data(), &h, sizeof h);
  if (bytes) std::memcpy(payload.data() + sizeof h, items.data(), bytes);
  return payload;
}

}  // namespace

int main() {
  srv::VisionCache cache;
  srv::VisionLeases leases;
  uint64_t next = 0;
  srv::VisionLookupResult reply;
  auto ledger = std::make_shared<srv::VisionRowLedger>();
  auto add = [&](const char* key, uint32_t n, uint16_t value) {
    auto rows = srv::share_vision_rows(std::vector<uint16_t>(n * fe::kImageDim, value), n, ledger);
    auto digest = fe::sha256(rows->data(), rows->size() * sizeof(uint16_t));
    cache.insert(key, rows, digest);
    fe::VisionLookupItem item{n, {}};
    std::memcpy(item.digest, digest.data(), digest.size());
    return item;
  };
  auto lookup = [&](const std::vector<fe::VisionLookupItem>& items, uint32_t status = 0) {
    assert(cache.lookup(request(items), leases, next, reply));
    assert(reply.header.id == kId && reply.header.count == items.size() && reply.header.status == status);
    if (status) {
      for (size_t i = 0; i < items.size(); ++i) assert(reply.leases[i] == 0);
    }
  };

  const auto a = add("patch A", 3, 0x3f80), b = add("patch B", 4, 0x4000);
  auto miss = a, wrong_rows = a;
  miss.digest[31] ^= 1;  // even an identical 31-byte prefix does not match
  wrong_rows.rows = b.rows;
  lookup({a, miss, b, wrong_rows, a});
  assert(reply.leases[0] == 1 && !reply.leases[1] && reply.leases[2] == 2 && !reply.leases[3] && reply.leases[4] == 3);
  assert(leases.at(1) == leases.at(3) && leases.at(2)->nrows == b.rows && ledger->rows == 7);
  leases.clear();  // disconnect drops leases but keeps the cache and the id counter

  // Invalid batches must neither issue leases nor touch LRU order, even after a valid hit.
  auto invalid = [&](const std::vector<char>& payload) {
    assert(!cache.lookup(payload, leases, next, reply));
    assert(next == 3 && leases.empty() && ledger->rows == 7);
  };
  invalid({});
  invalid(request({}));
  invalid(request({a}, 1));
  invalid(request(std::vector<fe::VisionLookupItem>(fe::kMaxImages + 1, a)));
  auto bad = request({b});
  bad.push_back(0);
  invalid(bad);
  bad.resize(bad.size() - 2);
  invalid(bad);
  invalid(request({b, {2, {}}}));
  invalid(request({b, {fe::kMaxImageRows + 1, {}}}));
  assert(cache.evict() && ledger->rows == 3);  // lookup refreshed A; B was LRU
  lookup({b, a});
  assert(!reply.leases[0] && reply.leases[1] == 4 && !cache.evict());
  std::array<uint8_t, 32> digest{};
  assert(cache.find("patch A", 3, digest) == leases.at(4) && !std::memcmp(digest.data(), a.digest, digest.size()));
  assert(!cache.find("patch B", 4, digest));

  // One free slot cannot serve two hits. One hit plus misses still fits; a full map permits misses.
  while (leases.size() < srv::kMaxLeases - 1) leases.emplace(++next, leases.at(4));
  const uint64_t before = next;
  lookup({a, miss, a}, 1);
  assert(leases.size() == srv::kMaxLeases - 1 && next == before);
  lookup({miss, a});
  assert(!reply.leases[0] && reply.leases[1] == before + 1 && leases.size() == srv::kMaxLeases);
  lookup({{fe::kMaxImageRows, {}}});
  assert(!reply.leases[0]);
  leases.clear();

  std::vector<fe::VisionLookupItem> full(fe::kMaxImages, a);
  assert(request(full).size() == fe::kMaxVisionLookupBytes);
  lookup(full);
  assert(leases.size() == fe::kMaxImages && ledger->rows == 3);
  for (size_t i = 0; i < full.size(); ++i) assert(leases.erase(reply.leases[i]) == 1);
  next = UINT64_MAX - 1;
  lookup({a, a}, 1);
  assert(leases.empty() && next == UINT64_MAX - 1);
  lookup({a});
  assert(reply.leases[0] == UINT64_MAX);
  lookup({a}, 1);
  lookup({miss});
  assert(!reply.leases[0] && next == UINT64_MAX && leases.size() == 1);
  leases.clear();
  assert(cache.evict() && ledger->rows == 0);
  std::puts("vision lookup tests passed");
}
