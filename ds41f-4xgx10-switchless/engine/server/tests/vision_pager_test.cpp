// From repo root: g++ -std=c++20 -O2 -pthread -Iengine engine/server/tests/vision_pager_test.cpp -o /tmp/vision_pager_test
#include "server/vision_pager.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <future>
#include <thread>

namespace {

constexpr int kReplay = 128;
constexpr int kRows = 58;  // 21x21 patches -> 7x(7 + newline) + start and end
constexpr size_t kPatchBytes = 588 * sizeof(uint16_t);

void grids() {
  fe::VisionSource source{4, 7, {}};
  assert(!srv::valid_source(source, 10));  // empty digest
  source.digest[31] = 1;
  assert(srv::valid_source(source, 10));  // ceil both axes separately
  assert(!srv::valid_source(source, 9) && !srv::valid_source(source, 11));
  assert(srv::valid_source({7, 4, {1}}, 11));
  assert(srv::valid_source({1, 1, {1}}, 4));
  assert(srv::valid_source({21, 21, {1}}, kRows));
  assert(srv::valid_source({54, 180, {1}}, fe::kMaxImageRows));
  assert(!srv::valid_source({54, 181, {1}}, 1118));  // too many rows, patch count still fits
  assert(!srv::valid_source({0, 3, {1}}, 2));
  assert(!srv::valid_source({3, 0, {1}}, 3));
  // With 32-bit multiplication this grid would wrap to zero patches and 66 output rows.
  assert(!srv::valid_source({192, 3u << 26, {1}}, 66));
}

srv::VisionRowPtr block(const std::shared_ptr<srv::VisionRowLedger>& ledger, uint16_t tag) {
  std::vector<uint16_t> v(kRows * fe::kImageDim);
  for (int r = 0; r < kRows; ++r)
    for (int c = 0; c < fe::kImageDim; ++c) v[r * fe::kImageDim + c] = uint16_t(tag + 257 * r + c);
  return srv::share_vision_rows(std::move(v), kRows, ledger);
}

void replay() {
  // The final five tokens are text. Only CED needs to replay the preceding images.
  constexpr int n = 4101;
  assert(srv::page_lo(4096, 4100, n, kReplay) == 4096);  // not final
  assert(srv::page_lo(3900, n, n, kReplay) == 3900);     // chunk longer than replay
  assert(srv::page_lo(4096, n, n, 0) == 4096);
  const int lo = srv::page_lo(4096, n, n, kReplay);
  assert(lo == 3973);
  const std::vector<fe::ImageSpan> spans{{3912, kRows, 1}, {3970, kRows, 1}, {4038, kRows, 1}};
  auto ledger = std::make_shared<srv::VisionRowLedger>();
  auto rows = block(ledger, 0);
  unsigned next = 1;
  auto load = [&](uint32_t i, srv::VisionPage&) {
    assert(i == next++);
    return rows;
  };
  const auto text = srv::stage_page(spans, 4096, n, load);
  assert(text.error.empty() && text.data.empty() && text.bounds.empty() && next == 1);
  const auto page = srv::stage_page(spans, lo, n, load);
  assert(page.error.empty() && next == 3);
  assert((page.bounds == std::vector<int32_t>{3973, 4038, 4028, 4096}));
  assert(page.data.size() == (2 * kRows - 3) * fe::kImageDim);
  assert(std::equal(rows->begin() + 3 * fe::kImageDim, rows->end(), page.data.begin()));
  assert(std::equal(rows->begin(), rows->end(), page.data.end() - rows->size()));
  rows.reset();
  assert(ledger->rows == 0);  // neither page pins the repeated block
}

void history() {
  // Over 1 GiB of logical rows; keep just two source templates and one chunk of output.
  constexpr int count = 2048, chunk = 512;
  auto ledger = std::make_shared<srv::VisionRowLedger>();
  auto a = block(ledger, 0), b = block(ledger, 0x8000);
  std::vector<fe::ImageSpan> spans;
  std::vector<int> owner(13, -1);  // independent per-token oracle, -1 for text
  for (int i = 0; i < count; ++i) {
    spans.push_back({uint32_t(owner.size()), kRows, uint64_t(i % 3 == 1 ? 2 : 1)});
    owner.insert(owner.end(), kRows, i);
    owner.insert(owner.end(), i % 4, -1);  // including adjacent images
  }
  const int n = int(owner.size());
  auto run = [&](int q) {
    size_t total = 0;
    for (int pos = q; pos < n; pos += chunk) {
      const int end = std::min(n, pos + chunk);
      const int lo = srv::page_lo(pos, end, n, n - q >= kReplay ? kReplay : 0);
      assert(lo >= q && end - lo <= chunk);
      std::vector<int> loads, starts, ends, expected;
      const auto page = srv::stage_page(spans, lo, end, [&](uint32_t i, srv::VisionPage& p) {
        assert(i < spans.size() && int(spans[i].start + spans[i].rows) > q);
        assert(a.use_count() == 1 && b.use_count() == 1);  // released before next load
        loads.push_back(int(i));
        ++p.ram;
        return spans[i].hash == 1 ? a : b;
      });
      assert(page.error.empty() && page.ram == loads.size());
      assert(page.data.capacity() <= chunk * fe::kImageDim && ledger->rows == 2 * kRows);
      size_t offset = 0;
      for (int x = lo; x < end; ++x) {
        const int i = owner[x];
        if (i < 0) continue;
        if (x == lo || owner[x - 1] != i) {
          starts.push_back(x);
          expected.push_back(i);
        }
        if (x + 1 == end || owner[x + 1] != i) ends.push_back(x + 1);
        const auto& src = i % 3 == 1 ? b : a;
        const auto row = src->begin() + (x - spans[i].start) * fe::kImageDim;
        assert(offset + fe::kImageDim <= page.data.size());
        assert(std::equal(row, row + fe::kImageDim, page.data.begin() + offset));
        offset += fe::kImageDim;
        if (x >= pos) ++total;  // don't count any CED overlap twice
      }
      starts.insert(starts.end(), ends.begin(), ends.end());
      assert(page.bounds == starts && loads == expected && offset == page.data.size());
    }
    return total;
  };
  assert(run(0) == count * kRows);
  assert(run(spans[1900].start + 31) == (count - 1900) * kRows - 31);  // q inside a span
  assert(run(spans.back().start + kRows) == 0);                       // entire image history warm
  a.reset();
  b.reset();
  assert(ledger->rows == 0);
}

void failed_page() {
  const std::vector<fe::ImageSpan> spans{{5, kRows, 1}, {70, kRows, 2}, {130, kRows, 3}};
  auto ledger = std::make_shared<srv::VisionRowLedger>();
  for (bool missing : {true, false}) {
    unsigned calls = 0;
    const auto page = srv::stage_page(spans, 6, 180, [&](uint32_t i, srv::VisionPage& p) -> srv::VisionRowPtr {
      assert(i == calls++ && ledger->rows == 0);
      if (i == 0) return block(ledger, 0);
      assert(i == 1 && p.data.size() == (kRows - 1) * fe::kImageDim);
      if (missing) {
        p.error = "cancelled while loading";
        return {};
      }
      return srv::share_vision_rows(std::vector<uint16_t>((kRows - 1) * fe::kImageDim), kRows - 1, ledger);
    });
    assert(calls == 2 && page.data.empty() && page.bounds.empty() && ledger->rows == 0);
    assert(missing ? page.error == "cancelled while loading" : !page.error.empty());
  }
}

std::vector<char> supply(fe::VisionNeed need, size_t bytes, uint32_t status = 0) {
  const fe::VisionSupply h{need.req_id, need.ticket, need.index, status};
  std::vector<char> data(sizeof h + bytes, 'x');
  std::memcpy(data.data(), &h, sizeof h);
  return data;
}

void deferred_sp4() {
  const fe::VisionSource big{70, 112, {1}}, small{39, 39, {2}};
  assert(srv::sp4_candidate(true, 2, big));
  assert(!srv::sp4_candidate(false, 2, big));
  assert(!srv::sp4_candidate(true, 4, big));
  assert(!srv::sp4_candidate(true, 2, small));
  const std::vector<fe::ImageSpan> spans{{5, kRows, 1}, {70, kRows, 2}};
  auto handoff = [&](uint32_t i, srv::VisionPage& page) -> srv::VisionRowPtr {
    page.pending = supply({7, 11, i, 0}, kPatchBytes);
    return {};
  };
  const auto lone = srv::stage_page(spans, 76, 84, handoff);
  assert(lone.bounds.empty() && lone.data.empty() && lone.error.empty());
  assert(lone.pending_for(7, 1, kPatchBytes));
  assert(!lone.pending_for(8, 1, kPatchBytes) && !lone.pending_for(7, 0, kPatchBytes));
  assert(!lone.pending_for(7, 1, kPatchBytes + 2));
  const auto many = srv::stage_page(spans, 0, 128, handoff);
  assert(!many.error.empty() && many.pending.empty() && many.bounds.empty());
  auto ledger = std::make_shared<srv::VisionRowLedger>();
  auto full = block(ledger, 10);
  const auto clipped = srv::stage_page(spans, 76, 84, [&](uint32_t i, srv::VisionPage&) {
    assert(i == 1);
    return full;
  });
  assert(clipped.data.size() == 8 * fe::kImageDim && clipped.pending.empty());
  assert(std::equal(clipped.data.begin(), clipped.data.end(), full->begin() + 6 * fe::kImageDim));
}

void mailbox() {
  srv::VisionSupplySlot slot;
  constexpr uint64_t req = 0x123456789abcdef0ULL;
  constexpr uint32_t index = 1001;
  std::vector<char> out;
  std::string error;
  fe::VisionNeed old{};
  auto live = [] { return false; };
  assert(!slot.pull(req, index, kPatchBytes, out, error, [&](auto need) { old = need; }, [] { return true; }));
  assert(old.ticket && old.req_id == req && old.index == index && !old.reserved && out.empty() && !error.empty());
  assert(slot.deliver(supply(old, kPatchBytes)));  // late, idle
  auto invalid = old;
  invalid.index = fe::kMaxImageDescriptors;
  assert(!slot.deliver(supply(invalid, kPatchBytes)));  // even stale messages must be well formed

  error.clear();
  auto send = [&](fe::VisionNeed need) {
    assert(need.ticket != old.ticket && need.index == index && need.req_id == req + 1);
    assert(slot.deliver(supply(old, kPatchBytes)));  // late, new request with same ordinal
    std::string busy;
    std::vector<char> other;
    assert(!slot.pull(req + 2, index, kPatchBytes, other, busy, [](auto) { assert(false); }, live));
    assert(!busy.empty());
    assert(!slot.deliver(std::vector<char>(sizeof(fe::VisionSupply) - 1)));
    assert(!slot.deliver(supply(need, 0)) && !slot.deliver(supply(need, 0, 1)));
    assert(!slot.deliver(supply(need, 1, 2)));
    assert(!slot.deliver(supply(need, fe::kMaxVisionErrorBytes + 1, 1)));
    assert(!slot.deliver(supply(need, kPatchBytes - 1)));
    assert(!slot.deliver(supply(need, 2 * kPatchBytes)));  // aligned, wrong grid
    auto bad = need;
    --bad.req_id;
    assert(!slot.deliver(supply(bad, kPatchBytes)));
    bad = need;
    --bad.index;
    assert(!slot.deliver(supply(bad, kPatchBytes)));
    assert(slot.deliver(supply(need, kPatchBytes)));
    assert(!slot.deliver(supply(need, kPatchBytes)));  // duplicate before consumption
    old = need;
  };
  assert(slot.pull(req + 1, index, kPatchBytes, out, error, send, live));
  assert(error.empty() && out == supply(old, kPatchBytes));

  // Send and receive on separate threads. The receiver learns the ticket at the first wait poll.
  std::promise<fe::VisionNeed> pending;
  auto ticket = pending.get_future();
  std::thread receiver([&] {
    const auto need = ticket.get();
    assert(need.ticket != old.ticket && need.req_id == old.req_id && need.index == old.index);
    assert(slot.deliver(supply(old, kPatchBytes)));  // only the ticket distinguishes this reply
    assert(slot.deliver(supply(need, kPatchBytes)));
  });
  fe::VisionNeed current{};
  bool signalled = false;
  assert(slot.pull(req + 1, index, kPatchBytes, out, error, [&](auto need) { current = need; }, [&] {
    if (!signalled) pending.set_value(current);
    signalled = true;
    return false;
  }));
  receiver.join();
  assert(out == supply(current, kPatchBytes) && error.empty());

  const std::string why = "cannot read /private/source.png";
  assert(!slot.pull(req + 2, index, kPatchBytes, out, error, [&](auto need) {
    auto data = supply(need, why.size(), 1);
    std::memcpy(data.data() + sizeof(fe::VisionSupply), why.data(), why.size());
    assert(slot.deliver(std::move(data)));
  }, live));
  assert(error.starts_with("cannot read") && error.find("/private") == std::string::npos);
}

}  // namespace

int main() {
  grids();
  replay();
  history();
  failed_page();
  deferred_sp4();
  mailbox();
  std::puts("vision pager tests passed");
}
