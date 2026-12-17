// Front-end <-> rank-0 protocol over a Unix stream socket: frame layouts (see docs/protocol.md).
// Every frame is a FrameHeader followed by `size` payload bytes: a fixed struct, then arrays.
// Little-endian, no padding between arrays. Plain C++, no CUDA.
#pragma once
#include <cstddef>
#include <cstdint>

namespace fe {

constexpr uint32_t kVersion = 1;
constexpr const char* kDefaultSocket = "/tmp/dsgb10-engine.sock";

enum MsgType : uint16_t {
  // front-end -> rank 0
  kHello = 0x01,    // HelloFe
  kSubmit = 0x02,   // SubmitHeader, uint32 stop_ids[n_stop_ids], uint32 prompt[n_prompt]
  kCancel = 0x03,   // Cancel
  kRelease = 0x04,  // Release
  kVisionPrepare = 0x05,  // VisionPrepareHeader, bf16 patches [n_vit_h*n_vit_w][588]
  kVisionRelease = 0x06,  // uint64 lease: return an unconsumed lease (unknown/repeated ids are a no-op)
  kVisionLookup = 0x07,   // VisionLookupHeader, VisionLookupItem[count]; requires kCapVisionLookup
  kVisionSupply = 0x08,   // VisionSupply, then one requested image's patches or error text
  // rank 0 -> front-end
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, char error[error_len]
  // VisionResultHeader, then (status != 0) char error[error_len].  status == 0 carries a lease
  // of the bf16 rows in the engine and the rows' SHA-256; no rows travel back to the front-end.
  kVisionResult = 0x84,
  kVisionLookupResult = 0x85,  // VisionLookupResultHeader, uint64 leases[count] in request order
  kVisionNeed = 0x86,          // VisionNeed: request one source of a paged SUBMIT
};

constexpr uint16_t kCapVisionLookup = 0x0001;
constexpr uint16_t kCapVisionPaged = 0x0002;
struct FrameHeader {
  uint32_t size;  // payload bytes after this header
  uint16_t type;  // MsgType
  uint16_t reserved;  // kHelloEngine: capability bits; otherwise zero
};

struct HelloFe {
  uint32_t version;
  uint32_t reserved;
};

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,      // use SubmitHeader::seed
  kFlagKeep = 2,      // keep the session's state after DONE
  kFlagLogprobs = 4,  // send logprobs in TOKENS
  // vision (docs/vision.md): after prompt[], uint32 n_images, ImageSpan spans[n_images], then the spans' rows,
  // bf16 [sum rows][5120] in span order. Only image requests set it; a text SUBMIT is unchanged.
  // Legacy inline-row form unless kFlagImagesLease or kFlagImagesPaged selects another form below.
  kFlagImages = 8,
  // copy drafts (docs/copy.md): the client's `prediction` as token ids: SubmitHeader::reserved of them follow
  // prompt[] (before the image part). Drafts only: the engine verifies every token. Only requests with a prediction
  // set it, and only a front-end started with --prediction; other SUBMITs are unchanged.
  kFlagPrediction = 16,
  // vision: prefix_hint is a hard cap on the engine's LCP prefix reuse. The front-end computes the
  // last token before any changed/removed/reordered image and forks from the old session only up
  // to it. kFlagImages requests set this; without it prefix_hint remains advisory only.
  kFlagReuseCap = 32,
  // vision lease: an image request whose part after prompt[] is uint32 n_images,
  // ImageSpan spans[n_images], then uint64 lease_ids[n_images] (no rows).  Each lease comes from a
  // successful kVisionResult or kVisionLookupResult; the engine checks its row count and consumes
  // it once. The front-end sets this together with kFlagImages.
  kFlagImagesLease = 64,
  // Requires kCapVisionPaged, kFlagImages and kFlagReuseCap; incompatible with kFlagImagesLease.
  // After prompt[] and optional prediction[]: uint32 n, ImageSpan spans[n], VisionSource sources[n].
  // No rows or leases. 1 <= n <= min(n_prompt / 3, kMaxImageDescriptors).
  kFlagImagesPaged = 128,
};

// An image's span of the prompt: positions [start, start + rows), every id 129264 (<｜deepseek_image｜>);
// its rows (the encoder's: IMAGE_START, the aligner rows with IMAGE_NEW_LINE after each grid row,
// IMAGE_END) replace the token embeddings there, the span routes with ffn.gate.bias_vl and is dead to Engram.
struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;  // of the image's bytes (logs)
};
constexpr int kImageDim = 5120;
// Engine-native vision (mkvision): the front-end has already decoded the image with Pillow-compatible
// rules and sends the fixed 588-wide bf16 patches.  The result keeps the span rows inside the engine
// and returns only a lease + the SHA-256 digest of those bf16 rows.
struct VisionPrepareHeader {
  uint64_t id;
  uint32_t n_vit_h, n_vit_w;
  uint32_t n_patches, reserved;
};
struct VisionResultHeader {
  uint64_t id;
  uint32_t rows, status, error_len, reserved;  // status: 0 leased rows + digest, 1 error text follows
  uint64_t lease;                               // status 0: nonzero lease id; error: 0
  uint8_t digest[32];                           // status 0: SHA-256 of bf16 rows[rows][5120]; error: zero
};
struct VisionLookupHeader {
  uint64_t id;
  uint32_t count, reserved;  // 1..kMaxImages, zero
};
struct VisionLookupItem {
  uint32_t rows;       // 3..kMaxImageRows
  uint8_t digest[32];  // SHA-256 of the bf16 rows, as in VisionResultHeader
};
struct VisionLookupResultHeader {
  uint64_t id;
  uint32_t count, status;  // 0: fresh lease per hit (zero on miss); 1: lease capacity exhausted, all zero
};
struct VisionSource {
  uint32_t h, w;       // patch grid (not the output row grid)
  uint8_t digest[32];  // SHA-256 of the original image bytes, not of patches or rows
};
struct VisionNeed {
  uint64_t req_id, ticket;
  uint32_t index, reserved;  // zero-based source index, zero
};
struct VisionSupply {
  uint64_t req_id, ticket;  // echo the matching VisionNeed
  uint32_t index, status;   // 0: bf16 patches[h*w][588]; 1: 1..kMaxVisionErrorBytes of UTF-8
};
constexpr uint32_t kMaxImages = 100;
constexpr uint32_t kMaxImageRows = 1100;
constexpr uint32_t kImageTokenId = 129264;
constexpr size_t kMaxVisionLookupBytes = sizeof(VisionLookupHeader) + kMaxImages * sizeof(VisionLookupItem);
constexpr uint32_t kMaxImageDescriptors = 16384;  // paged SUBMIT safety bound only
constexpr uint32_t kMaxVisionPatches = 16384;     // per supplied image
constexpr size_t kMaxVisionErrorBytes = 1024;
constexpr size_t kMaxVisionSupplyBytes = sizeof(VisionSupply) + size_t(kMaxVisionPatches) * 588 * 2;

struct SubmitHeader {
  uint64_t req_id;           // unique per connection
  uint64_t session_id;       // state to continue or create; never 0
  uint64_t base_session_id;  // 0, or a resident session a new session may fork from (up to the LCP)
  uint64_t seed;
  float temperature;         // 0 = greedy
  float top_p;               // 1 = off
  uint32_t top_k;            // 0 = off
  uint32_t max_new_tokens;   // >= 1, already clamped to the context by the front-end
  uint32_t flags;            // SubmitFlags
  uint32_t n_top_logprobs;   // 0..20, with kFlagLogprobs
  uint32_t prefix_hint;      // prompt tokens the front-end expects to match the session; hard cap with kFlagReuseCap
  uint32_t n_stop_ids;       // ids that end generation (EOS is in here)
  uint32_t n_prompt;         // >= 1
  uint32_t reserved;         // kFlagPrediction: the prediction's token ids after prompt[]; else 0
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;   // prompt + output tokens per request
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;  // resident sessions rank 0 can hold (advisory)
  uint32_t name_len;      // bytes of model/engine name that follow
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,  // float logprob[n] follows the ids
  kTokTop = 2,       // TopLogprob top[n * n_top_logprobs] follows
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;  // TokensFlags
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,       // sampled a stop id (sent as the last token)
  kLength = 1,     // max_new_tokens reached
  kCancelled = 2,  // CANCEL
  kContext = 3,    // context window full
  kError = 4,      // rejected or failed; error text follows
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;             // DoneReason
  uint32_t prompt_tokens;
  uint32_t cached_tokens;      // prompt tokens whose state was reused
  uint32_t completion_tokens;  // ids sent in TOKENS for this request
  uint64_t queue_us;           // SUBMIT received -> prefill start
  uint64_t prefill_us;         // prefill start -> first token
  uint64_t decode_us;          // first token -> DONE
  uint32_t error_len;
  uint32_t reserved;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(offsetof(SubmitHeader, temperature) == 32);
static_assert(offsetof(SubmitHeader, n_prompt) == 64);
static_assert(sizeof(HelloEngine) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(VisionPrepareHeader) == 24);
static_assert(sizeof(VisionResultHeader) == 64);
static_assert(offsetof(VisionResultHeader, lease) == 24);
static_assert(offsetof(VisionResultHeader, digest) == 32);
static_assert(sizeof(VisionLookupHeader) == 16);
static_assert(sizeof(VisionLookupItem) == 36);
static_assert(offsetof(VisionLookupItem, digest) == 4);
static_assert(sizeof(VisionLookupResultHeader) == 16);
static_assert(sizeof(VisionSource) == 40);
static_assert(offsetof(VisionSource, digest) == 8);
static_assert(sizeof(VisionNeed) == 24);
static_assert(offsetof(VisionNeed, index) == 16);
static_assert(sizeof(VisionSupply) == 24);
static_assert(offsetof(VisionSupply, status) == 20);
static_assert(sizeof(DoneHeader) == 56);
static_assert(offsetof(DoneHeader, queue_us) == 24);

}  // namespace fe
