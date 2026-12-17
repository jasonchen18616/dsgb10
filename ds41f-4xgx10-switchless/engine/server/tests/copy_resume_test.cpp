// From repo root: g++ -std=c++17 -O2 -Iengine engine/server/tests/copy_resume_test.cpp -o /tmp/copy_resume_test
#include "server/copy.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <numeric>
#include <utility>

using namespace srv;

int main() {
  constexpr int slot = 3, handle = 9, n = 275000;
  std::vector<int32_t> hist(n, 0), pred(65536);
  hist[n - 13] = -1;  // image separator
  std::iota(pred.begin(), pred.end(), 20);
  std::copy_n(pred.begin(), 12, hist.end() - 12);
  CopyCorpus corpus;
  CopyResume run;
  assert(!run.begin(slot, handle, n, pred[12], hist, corpus, pred));
  assert(run.cs.src == 1 && run.cs.mlen == 13);
  const auto* prediction = run.cs.pred.c.data();
  CopySrc ref;
  ref.init(&corpus, hist.data(), n, pred[12], pred);
  CopyKnobs k;
  k.sw = 1, k.enter = 12, k.mintok = 6, k.exit = 3;
  // One, two, three tokens per slice, through a tail trim. The model can reallocate and leave rejected
  // rows at/above the next bonus position. Compare every resume against the uninterrupted matcher.
  int age = 0;
  for (int slice = 0; slice < 2200; ++slice) {
    if (age < k.mintok) assert(!run.switch_due(k, age));
    if (run.switch_due(k, age)) run.switch_mode(k);
    assert(run.copy == (age >= k.mintok));
    if (run.copy) {
      run.cs.copied(7, 7, 63);
      ref.copied(7, 7, 63);
    }
    hist.resize(n + age);
    for (int j = 0; j <= slice % 3; ++j) {
      hist.push_back(pred[12 + age]);
      ++age;
      run.cs.feed(pred[12 + age]);
      ref.feed(pred[12 + age]);
    }
    if (slice == 3) std::vector<int32_t>(hist).swap(hist);
    hist.insert(hist.end(), 6, -7);
    run.pos = n + age;
    CopyResume saved = std::exchange(run, CopyResume{});
    run = std::move(saved);
    assert(run.begin(slot, handle, n + age, pred[12 + age], hist, corpus, pred));
    assert(run.pos == -1 && run.cs.pred.c.data() == prediction && corpus.ix.size() == n);
    assert(run.cs.tail == ref.tail && run.cs.sp == ref.sp && run.cs.mlen == ref.mlen);
    assert(run.cs.acc == ref.acc && run.cs.width == ref.width && run.cs.visit0 == 0);
    int32_t out[4];
    assert(run.cs.window(out, 4) == 4 && out[0] == pred[13 + age]);
  }
  assert(run.cs.mlen > CopyIndex::kBack && run.cs.width == 63);
  // A productive visit keeps its full idle allowance. An unproductive one backs off even across slices.
  hist.resize(n + age);
  hist.push_back(pred[12 + age]);
  const int p = (int)hist.size();
  run.cs.feed(13);
  run.cs.idle = 2;
  assert(!run.switch_due(k, age));
  ++run.cs.idle;
  assert(run.switch_due(k, age));
  run.switch_mode(k);
  assert(!run.copy && !run.unprod);
  run.switch_mode(k);
  run.cs.copied(7, 2, 63);
  ++run.cs.idle;
  run.pos = p;
  assert(run.begin(slot, handle, p, 13, hist, corpus, pred));
  assert(run.cs.near[1] == 13 + age && run.cs.acc - run.cs.visit0 == 2);
  assert(run.switch_due(k, age));
  run.switch_mode(k);
  assert(run.unprod == 1 && run.enter(k) == 24 && run.cs.fails == 1);

  // Same history, but a different live handle, slot, position, token or committed tail must miss.
  run.pos = p;
  assert(run.matches(slot, handle, p, 13, hist));
  assert(!run.matches(slot, handle + 1, p, 13, hist));
  assert(!run.matches(slot + 1, handle, p, 13, hist));
  assert(!run.matches(slot, handle, p - 1, 13, hist));
  assert(!run.matches(slot, handle, p, 88, hist));
  assert(!run.matches(slot, handle, p, 13, {}));
  ++hist[p - 2];
  assert(!run.begin(slot, handle, p, 13, hist, corpus, {}));
  assert(corpus.c == hist && !run.copy && !run.unprod && !run.cs.fails && !run.cs.acc && run.cs.pred.c.empty());

  // A new prompt/prediction invalidates even identical coordinates and tail, including a replacement far
  // outside kBack. A prompt-only hit must continue at the old source, not re-feed the bonus or index itself.
  std::iota(hist.begin(), hist.begin() + 500, 1);
  std::copy_n(hist.begin(), 10, hist.end() - 10);
  run.pos = p;
  run.invalidate(slot);
  assert(!run.begin(slot, handle, p, 11, hist, corpus, {}));
  assert(corpus.c == hist && run.cs.src == 0 && run.cs.sp == 11);
  hist.push_back(11);
  run.cs.feed(12);
  run.pos = p + 1;
  run.invalidate(slot + 1);
  assert(run.begin(slot, handle, p + 1, 12, hist, corpus, {}));
  assert(run.cs.src == 0 && run.cs.sp == 12 && corpus.ix.size() == p);
  run.pos = p + 1;
  run.invalidate(slot);
  hist[12] = 777;
  assert(!run.begin(slot, handle, p + 1, 12, hist, corpus, {}));
  int32_t next;
  assert(run.cs.window(&next, 1) == 1 && next == 777);
  run.pos = p + 1;
  run.invalidate(slot);
  assert(!run.begin(slot, handle, p + 1, 12, hist, corpus, pred));
  assert(run.cs.pred.ix.size() == (int)pred.size());
  std::puts("copy resume tests passed");
}
