// The prefill interleave's decisions (server/weave.h), model checked: the functions serve.cpp calls, run
// breadth-first through every state a small universe reaches, against an environment that does its worst
// (requests arrive and cancel at any time, between any two steps of the loop). Beside the state the checker carries
// ghosts of what the model keeps between prefill commands (model/prefill.cu: the Engram lookups started
// ahead, matched by position and rows only; CED's kept positions) with the read each came from, which the
// model itself does not know.
//   c++ -std=c++17 -O2 -I engine -o /tmp/weave_model engine/server/tests/weave_model.cpp && /tmp/weave_model
//   python3 engine/server/tests/weave_mutants.py     # each deliberate bug in weave.h must fail this
//
// Invariants, at every state:
//   1  a chunk never takes Engram lookups that were started for another read
//   2  a read's sampling chunk finds the last kReplay positions kept, each by that read (else the model dies,
//      or replays another prompt's rows)
//   3  the requests decoding have a run after every chunk (their pause is one chunk)
//   4  with reads in progress a chunk follows every run: reads keep going, and one that arrives while
//      requests decode has its first chunk before their next run
//   5  no read waits more than kMaxWait chunks for one, whatever arrives
//   6  two chunks in a row never both pass over the read with the fewest rows left
//   7  when nothing arrived since the last chunk: lookups started ahead are used, and a chunk that goes on
//      from the one before has them
//   8  a chunk is held to the one before it only when the replay needs it (the others wait one chunk)
// and from every state, once the environment keeps still, every read ends within the chunks it has left
// and a run after each.
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "server/weave.h"

using srv::weave::Entry;
using srv::weave::Piece;
using srv::weave::Sched;

// The universe. A chunk of 4 rows and a replay of 2 give every kind of read the real sizes (8,192 and 128) do.
constexpr int kChunk = 4, kReplay = 2;
constexpr int kMaxReads = 4;  // contention, and reads that are neither the shortest nor the longest-waiting
struct Spec {
  int n;
  bool ced;
};
// reads that take turns: one chunk and a remainder shorter than the replay (not parted from it); one chunk
// and a remainder of exactly the replay (a chunk of its own); two chunks and a short remainder
constexpr Spec kReads[] = {{5, true}, {6, true}, {9, true}};
// reads that run whole on arrival: a short one without CED, one chunk, and one with images (two chunks and
// a remainder: serve.cpp whole() never gives it turns)
constexpr Spec kWhole[] = {{1, false}, {4, true}, {9, true}};
// lowered until the search failed, then raised by one (with 3 reads: 8): every kWaitedEvery-th chunk goes
// to the read that waited longest, and each of the others in progress may be before it
constexpr int kMaxWait = (kMaxReads - 1) * srv::weave::kWaitedEvery;

struct Lookup {  // the model's pending lookups (one set at most is pending)
  bool on = false;
  uint64_t owner = 0;
  int pos = 0, rows = 0;
};
struct Node {
  Sched s;
  std::vector<Entry> reads;
  // ghosts
  Lookup la;
  int ced_end = -1;
  int kept_pos[kReplay] = {-1, -1};
  uint64_t kept_by[kReplay] = {0, 0};
  bool quiet = false;  // nothing arrived or was cancelled since the last chunk
  int chunks_since_run = 0, runs_since_chunk = 0;
  std::vector<int> waited;    // per read: chunks given to others since its last
  uint64_t passed_over = 0;   // the shortest read, when the last chunk passed over it
  std::string trace;
};

int fails = 0;
void fail(const Node& nd, int inv, const char* what) {
  if (fails++ < 5) std::printf("INVARIANT %d violated: %s\n  trace:%s\n", inv, what, nd.trace.c_str());
}

// What model/prefill.cu does with a prefill command, with the ghosts' owners.
void model_prefill(Node& nd, const Entry& e, const Piece& p, bool in_turn) {
  // Model::prefill_fresh drops the pending lookups; else they are matched by position and rows
  const bool match = !p.fresh && nd.la.on && nd.la.pos == e.pos && nd.la.rows == p.rows;
  if (p.fresh) nd.ced_end = -1;
  if (match && nd.la.owner != e.serial) fail(nd, 1, "a chunk took another read's Engram lookups");
  if (in_turn && nd.quiet) {
    if (nd.la.on && !match) fail(nd, 7, "lookups started ahead were not used, though nothing arrived");
    if (!p.fresh && !match) fail(nd, 7, "a chunk went on from the one before without its lookups, though nothing arrived");
  }
  nd.la.on = false;
  const int a = e.pos, end = e.pos + p.rows;
  if (e.ced && a != nd.ced_end)
    for (int i = 0; i < kReplay; ++i) nd.kept_pos[i] = -1;
  nd.ced_end = e.ced ? end : -1;
  if (e.ced) {
    for (int q = std::max(a, end - kReplay); q < end; ++q) nd.kept_pos[q % kReplay] = q, nd.kept_by[q % kReplay] = e.serial;
    if (p.last)
      for (int q = e.n - kReplay; q < e.n; ++q) {
        if (nd.kept_pos[q % kReplay] != q) fail(nd, 2, "the sampling chunk's replay misses a kept position (the model dies)");
        else if (nd.kept_by[q % kReplay] != e.serial) fail(nd, 2, "the replay reads a position another read kept");
      }
  }
  if (p.lookahead) {
    const int rest = e.n - end;
    if (rest <= 0) fail(nd, 7, "lookups started ahead past the prompt's end");
    nd.la = {true, e.serial, end, std::min(kChunk, rest)};
  }
}

// serve.cpp chunk(): the read's next piece, and those that may not be parted from it. True: the read is over.
bool chunk(Node& nd, Entry& e, bool in_turn, bool step_path = false) {
  for (;;) {
    const Piece p = srv::weave::piece(e, nd.s.pf, kChunk, kReplay);
    if (p.rows < 1 || e.pos + p.rows > e.n) fail(nd, 2, "a piece outside the prompt");
    if (!step_path) model_prefill(nd, e, p, in_turn);  // a short remainder as a decode step leaves the prefill state
    e.pos += p.rows;
    if (e.pos == e.n) return true;
    if (p.more && e.n - e.pos >= kReplay) fail(nd, 8, "a chunk held to the one before it without need");
    if (!p.more) return false;
  }
}

// serve.cpp run(): the requests decoding have a run (nothing, when none decodes). A run that a new request
// cuts short changes nothing here: it is that request's arrival, and the run is still next.
void run(Node& nd) {
  nd.s.ran();
  if (!nd.reads.empty() && ++nd.runs_since_chunk > 1) fail(nd, 4, "two runs without a chunk between, with reads in progress");
  nd.runs_since_chunk = 1;
  nd.chunks_since_run = 0;
}

// serve.cpp weave(): one round of the loop with reads in progress.
void round(Node& nd) {
  if (nd.s.decode_due) return run(nd);
  // the shortest read, when there is one alone
  int u = 0, ties = 0;
  for (size_t i = 0; i < nd.reads.size(); ++i) {
    const int a = nd.reads[i].n - nd.reads[i].pos, b = nd.reads[u].n - nd.reads[u].pos;
    if (a < b) u = (int)i, ties = 0;
    else if (a == b && (int)i != u) ++ties;
  }
  const auto it = nd.s.chunk_to(nd.reads.begin(), nd.reads.end(), kChunk);
  const int k = (int)(it - nd.reads.begin());
  if (ties == 0 && k != u) {
    if (nd.passed_over == nd.reads[u].serial) fail(nd, 6, "two chunks in a row passed over the read with the fewest rows left");
    nd.passed_over = nd.reads[u].serial;
  } else {
    nd.passed_over = 0;
  }
  for (size_t i = 0; i < nd.reads.size(); ++i)
    if ((int)i == k) nd.waited[i] = 0;
    else if (++nd.waited[i] > kMaxWait) fail(nd, 5, "a read waited more than kMaxWait chunks");
  if (++nd.chunks_since_run > 1) fail(nd, 3, "two chunks without a run between");
  nd.runs_since_chunk = 0;
  const bool over = chunk(nd, *it, true);
  nd.quiet = true;
  if (over) nd.reads.erase(it), nd.waited.erase(nd.waited.begin() + k);
}

// The visited set's key: what future behaviour or an invariant reads, with the unbounded counters (serials,
// the count of chunks) as the code reads them: serials by equality, `picked` by order, the count modulo
// kWaitedEvery (quotient_holds checks that nothing else of them matters).
using Key = std::vector<int>;
Key key(const Node& nd) {
  Key k;
  auto who = [&](uint64_t serial) {  // a serial as the read that has it (-1: none in progress)
    for (size_t i = 0; i < nd.reads.size(); ++i)
      if (nd.reads[i].serial == serial) return (int)i;
    return -1;
  };
  k.push_back((int)(nd.s.picks % srv::weave::kWaitedEvery));
  k.push_back(nd.s.decode_due);
  const int pf = who(nd.s.pf.serial);
  k.push_back(pf), k.push_back(pf < 0 ? -1 : nd.s.pf.end);
  for (const Entry& e : nd.reads) {
    int rank = 0;  // its `picked` among the reads'
    for (const Entry& x : nd.reads) rank += x.picked < e.picked;
    k.insert(k.end(), {e.n, e.pos, e.ced, e.again, rank});
  }
  k.push_back(-2);
  k.insert(k.end(), {nd.la.on, nd.la.on ? who(nd.la.owner) : -1, nd.la.on ? nd.la.pos : 0, nd.la.on ? nd.la.rows : 0});
  k.push_back(nd.ced_end);
  for (int i = 0; i < kReplay; ++i) k.push_back(nd.kept_pos[i]), k.push_back(nd.kept_pos[i] < 0 ? -1 : who(nd.kept_by[i]));
  k.push_back(nd.quiet), k.push_back(nd.chunks_since_run), k.push_back(nd.runs_since_chunk);
  k.insert(k.end(), nd.waited.begin(), nd.waited.end());
  k.push_back(nd.passed_over ? who(nd.passed_over) : -1);
  return k;
}

// The environment's moves from a state, and the loop's own round.
std::vector<Node> successors(const Node& nd) {
  std::vector<Node> out;
  auto next = [&](const std::string& label) -> Node& {
    out.push_back(nd);
    out.back().trace += " " + label;
    return out.back();
  };
  if ((int)nd.reads.size() < kMaxReads)
    for (const Spec& sp : kReads) {  // a long read arrives: serve.cpp start(), begin()
      Node& x = next("arrive" + std::to_string(sp.n));
      Entry e;
      e.n = sp.n, e.ced = sp.ced;
      x.s.admit(e);
      if (e.picked != x.s.picks || e.serial == 0) fail(x, 5, "a read admitted without its place in the waiting order");
      x.reads.push_back(e), x.waited.push_back(0);
      x.quiet = false;
    }
  for (const Spec& sp : kWhole)  // a read that runs whole arrives: start(), then its chunks at once
    for (int step = 0; step < (sp.ced ? 1 : 2); ++step) {
      Node& x = next("whole" + std::to_string(sp.n) + (step ? "step" : ""));
      Entry e;
      e.n = sp.n, e.ced = sp.ced;
      x.s.admit(e);
      x.quiet = false;
      while (!chunk(x, e, false, step)) {
      }
    }
  for (size_t i = 0; i < nd.reads.size(); ++i) {  // a read is cancelled between its chunks: sweep()
    Node& x = next("cancel" + std::to_string(i));
    x.reads.erase(x.reads.begin() + (long)i), x.waited.erase(x.waited.begin() + (long)i);
    x.quiet = false;
  }
  if (nd.reads.empty()) run(next("run"));  // serve.cpp loop(): no read in progress
  else round(next("round"));
  return out;
}

// From nd with a still environment: every read ends within its chunks and a run after each.
void converges(const Node& from) {
  Node nd = from;
  int chunks = 0;
  for (const Entry& e : nd.reads) chunks += (e.n - e.pos + kChunk - 1) / kChunk;
  int rounds = 0;
  while (!nd.reads.empty() && rounds <= 2 * chunks) round(nd), ++rounds;
  if (!nd.reads.empty()) fail(from, 0, "the reads did not end within their chunks and a run after each");
}

// The key's quotient: random histories, and beside each the same one with every serial and count shifted;
// the decisions must be the same.
bool quotient_holds() {
  std::mt19937 rng(1);
  for (int walk = 0; walk < 2000; ++walk) {
    Node a, b;
    b.s.reads = 1000 + rng() % 1000, b.s.picks = srv::weave::kWaitedEvery * (1 + rng() % 1000);
    b.s.pf.serial = b.s.reads;  // a read long gone
    for (int i = 0; i < 60; ++i) {
      const std::vector<Node> sa = successors(a), sb = successors(b);
      if (sa.size() != sb.size()) return false;
      const size_t m = rng() % sa.size();
      a = sa[m], b = sb[m];
      a.trace.clear(), b.trace.clear();
      if (key(a) != key(b)) return false;
    }
  }
  return true;
}

// Turns under the interleave: every way of cutting a turn into runs ends it once its tokens add up to a
// turn's, and each run may decode a token at least.
bool turns() {
  constexpr int kSlice = 4;
  for (int cuts = 0; cuts < 1 << 8; ++cuts) {
    int turn = 0, total = 0;
    for (int i = 0; i < 8; ++i) {
      const int left = srv::weave::turn_left(turn, kSlice);
      if (left < 1 || left > kSlice - turn) return false;
      const int sampled = 1 + (cuts >> i & 1) * (left - 1);  // one token, or all that is left
      total += sampled;
      if (srv::weave::turn_spent(turn, kSlice, sampled)) {
        if (total != kSlice || turn != 0) return false;
        total = 0;
      } else if (total >= kSlice || turn != total) {
        return false;
      }
    }
  }
  return true;
}

bool ced_boundaries() {
  constexpr int kCr = 1088, kRep = 128;
  for (int n : {128, 256, 512, 513, 639, 640, 1088, 1089, 1150, 1215, 1216, 2176, 2177, 2303, 2304, 3500}) {
    Entry e{};
    e.serial = 1;
    e.n = n;
    e.pos = 0;
    e.ced = true;
    srv::weave::Last pf{};
    int steps = 0;
    while (e.pos < e.n) {
      const int cr = srv::weave::ced_chunk_rows(e.n - e.pos, kCr, kRep);
      const Piece p = srv::weave::piece(e, pf, cr, kRep);
      if (p.rows < 1 || p.rows > kCr || p.more) return false;
      e.pos += p.rows;
      if (++steps > 16) return false;
    }
    if (e.pos != e.n) return false;
  }
  return true;
}

// Same span decisions as the image upload and whole-read guards.
static bool image_turns() {
  using namespace srv::weave;
  const auto eligible = [](int restart, bool appended) {
    const bool installed = needs_image_rows(20, 100, restart) ||
                           (appended && needs_image_rows(500, 60, restart));
    return can_interleave(100, true, installed);
  };
  return eligible(120, false) && eligible(300, false) && !eligible(119, false) &&
         !eligible(0, false) && !eligible(120, true) && !eligible(559, true) &&
         eligible(560, true) && !can_interleave(0, true, false) &&
         !can_interleave(100, false, false) && can_interleave(100, true, false);
}

static bool long_reads() {
  using namespace srv::weave;
  LongPolicy p{8192, 3, 260000};
  if (p.budget(76, 24, 25) != 3 || p.budget(76, 37, 37) != 2 || p.budget(20, 28, 20) != 1) return false;
  if (p.width(210969, 210969, 1, 2048, 12288) != 8192 || p.width(210969, 210969, 2, 2048, 12288) != 6144 ||
      p.width(210969, 210969, 3, 2048, 12288) != 2048 || p.width(210969, 210969, 0, 2048, 12288) != 2048 ||
      p.width(127, 127, 1, 2048, 12288) != 2048 || LongPolicy{}.eligible(210969, 1, 2048)) return false;
  GapFeedback f;
  f.note(8192, 2048, 8192, 285, p.gap_us);
  if (f.ceiling != 6144) return false;
  for (int i = 0; i < 3; ++i) f.note(6144, 2048, 8192, 160, p.gap_us);
  if (f.ceiling != 8192) return false;
  // Drive real sizes, ragged CED tails, decoders appearing/disappearing between pieces,
  // and a changing feedback cap. Never stop at an outstanding Engram allgather.
  for (int len : {32768, 65536, 210969, 351000, 1048576}) {
    for (int d = 0; d <= 129; ++d) {
      Entry e{};
      e.n = len - d;
      e.ced = true;
      e.serial = 1;
      Last pf{};
      int pieces = 0;
      while (e.pos < e.n) {
        int rem = e.n - e.pos, active = (pieces + d) % 5;
        const int width = active ? p.width(e.n, rem, active, 2048, f.ceiling) : 12288;
        const auto pc = piece(e, pf, ced_chunk_rows(rem, width, 128), 128);
        if (pc.rows < 1 || pc.rows > 12288 || pc.more || (pc.last && pc.rows < 128)) return false;
        for (int i = 0; i < 20;) {
          const int end = encoder_cut(i, pc.rows, true, pieces % 2 == 0);
          if (end <= i || end == 1 || end == 14 || end > 20) return false;
          i = end;
        }
        e.pos += pc.rows;
        f.note(pc.rows, 2048, 8192, (pieces % 7) == 1 ? 310 : 140, p.gap_us);
        if (++pieces > 1024 || f.ceiling < 2048 || f.ceiling > 8192) return false;
      }
      if (e.pos != e.n) return false;
    }
  }
  return true;
}

int main() {
  if (!long_reads()) return std::printf("long mixed reads failed\n"), 1;
  static_assert(srv::weave::slack_us(30000, 50000, 0) == 0);
  static_assert(srv::weave::slack_us(30000, 10000, .0199995) == 1);
  static_assert(srv::weave::consumed_turn(false, 27, true, false));  // arrival during standalone replay
  static_assert(srv::weave::consumed_turn(true, 0, true, false));    // arrival during layer owner
  static_assert(!srv::weave::consumed_turn(false, 0, true, false));  // ordinary admission preempts run
  if (!image_turns()) return std::printf("image restart boundary failed\n"), 1;
  if (!turns()) return std::printf("turns: a turn cut into runs does not end at its tokens\n"), 1;
  if (!ced_boundaries()) return std::printf("ced_boundaries: CED chunking triggered pc.more or out-of-range rows\n"), 1;
  std::map<Key, bool> seen;
  std::deque<Node> queue;
  queue.push_back(Node{});
  seen[key(queue.front())] = true;
  size_t states = 0;
  while (!queue.empty() && fails == 0) {
    const Node nd = std::move(queue.front());
    queue.pop_front();
    ++states;
    converges(nd);
    for (Node& x : successors(nd))
      if (seen.emplace(key(x), true).second) queue.push_back(std::move(x));
  }
  if (fails) return 1;
  constexpr size_t kFloor = 420000;  // about half of a healthy run: a search that stops exploring fails
  if (states < kFloor) return std::printf("only %zu states explored (floor %zu)\n", states, kFloor), 1;
  if (!quotient_holds()) return std::printf("the key's quotient does not hold: a decision reads more of the counters\n"), 1;
  std::printf("weave_model: %zu states, 8 invariants and convergence hold\n", states);
  return 0;
}
