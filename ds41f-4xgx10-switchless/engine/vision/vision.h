// Native CUDA encoder for DeepSeek-V4.1-Flash's vision tower:
//   ViT (32 blocks, hidden 1024, 16 heads x 64, MLP inter 2816, 2D RoPE, full bidirectional
//   SDPA) -> final RMSNorm -> 3x3 aligner (9216 -> 5120 GELU -> 5120) -> span rows.
//
// The encoder owns all weights on the current CUDA device (loaded at init) and a reusable
// workspace.  Its output rows are the complete image span in the publisher's layout:
//   [image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
// with n_llm_h = ceil(n_vit_h / 3), n_llm_w = ceil(n_vit_w / 3); each row is bf16[5120].
// The learned delimiter vectors are loaded from image_start / image_newline / image_end.
//
// Weight source: either the mmap-backed dsw::VisionWeights container (vision_weights.h,
// produced by tools/vision/pack_native.py) or a generic named-tensor lookup.  Linear weights
// are bf16 [out][in] row-major as in the checkpoint; RMSNorm weights are f32 [1024].
// The loader accepts BF16 or F32 for every tensor and converts as needed (norm weights are
// widened to f32 exactly so the fp32 RMSNorm matches the reference).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dsw {
class VisionWeights;
}

namespace comm {
struct DevChannel;
}

namespace dsv {

constexpr int kDim = 1024;                    // vision_dim
constexpr int kHeads = 16;                    // vision_n_heads
constexpr int kHeadDim = 64;                  // vision_dim / vision_n_heads
constexpr int kRopeDim = 32;                  // head_dim / 2 (half-split 2D RoPE)
constexpr int kInterDim = 2816;               // vision_inter_dim
constexpr int kPatchSize = 14;                // vision_patch_size
constexpr int kPatchDim = 3 * kPatchSize * kPatchSize;  // 588
constexpr int kPatchPaddedDim = 640;          // 588 zero-padded to a multiple of 64 for dsk GEMM
constexpr int kDownsampleRatio = 3;           // vision_downsample_ratio
constexpr int kAlignerInDim = kDim * kDownsampleRatio * kDownsampleRatio;  // 9216
constexpr int kOutDim = 5120;                 // args.dim
constexpr int kDefaultLayers = 32;            // vision_n_layers
constexpr float kRopeTheta = 10000.0f;
constexpr float kRmsEps = 1e-6f;

enum class DType : int {
  BF16 = 0,
  F32 = 1,
};

// A tensor supplied by the caller.  data points to bf16/f32 elements; device=false means a
// host pointer (the loader copies it).  ndim==0 skips shape checking; otherwise ndim must be
// 1 or 2 and shape[0..ndim) must match the checkpoint shape.  1-D tensors use shape[0].
struct TensorView {
  const void* data = nullptr;
  DType dtype = DType::BF16;
  bool device = true;
  int ndim = 0;
  int64_t shape[2] = {0, 0};
};

// Called once for each required tensor name, e.g. "vision.blocks.0.attn.wqkv.weight",
// "aligner.w1.bias", "image_newline".  Return data==nullptr if the tensor is missing.
using TensorLookup = TensorView (*)(void* user, const char* name);

struct Config {
  int n_layers = kDefaultLayers;  // 32 for the served checkpoint; tests may use fewer
  int max_patches = 0;            // optional workspace preallocation hint (0: grow on demand)
  int max_aligner_rows = 0;       // reserve before the engine sizes the session pool
};

// Span geometry for a vit patch grid.  rows = n_llm_h * (n_llm_w + 1) + 2.
struct EncoderLayout {
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  int rows = 0;
};

class VisionEncoder {
 public:
  VisionEncoder();
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  // Loads all required checkpoint tensors (vision.*, aligner.*, image_start/newline/end)
  // into owned device buffers on the current CUDA device and validates their shapes.
  // Returns false and writes *err (when non-null) on failure.
  // init() is synchronous; host pointers returned by the lookup only need to stay valid
  // until it returns.
  bool init(const Config& cfg, TensorLookup lookup, void* user, std::string* err = nullptr);
  bool init(const Config& cfg, const std::function<TensorView(const char*)>& lookup, std::string* err = nullptr);
  // Convenience: read from the mmap'd native weights container (vision_weights.h).  The
  // container only needs to stay alive during init; the encoder keeps its own GPU copies.
  bool init(const Config& cfg, const dsw::VisionWeights& weights, std::string* err = nullptr);

  // Frees weights and workspace.  init() may be called again afterwards.
  void release();
  bool loaded() const;

  // Geometry of the output span for n_vit_h x n_vit_w patches (0s for non-positive input).
  static EncoderLayout layout(int n_vit_h, int n_vit_w);

  // patches: device bf16 [n_vit_h*n_vit_w][588], row-major patch grid (h outer, w inner);
  //          exactly what image_processor.load_image produces before .flatten(1).
  // rows:    device bf16 [layout.rows][5120], written with the complete span.
  // Work is enqueued asynchronously on `stream`; rows is ready once that stream is synced.
  // A serving worker may bound queue depth by synchronizing this stream only after
  // each group of queued_layers blocks. Leave at zero for asynchronous/graph use.
  // Returns false (and *err) only for invalid arguments / launch failures; workspace growth
  // synchronises the device once.  Keeps the workspace allocated for subsequent calls.
  bool encode_patches(const __nv_bfloat16* patches, int n_vit_h, int n_vit_w,
                      __nv_bfloat16* rows, cudaStream_t stream = nullptr, std::string* err = nullptr,
                      int queued_layers = 0);

  // One image, four contiguous query shards. All four ranks must enter on the same
  // grid with the same weights and exclusive access to the ring. Only rank 0 fills
  // patches (device allocation rounded up to 16 bytes); each rank gets all rows.
  // Like any collective, a launch failure is fatal to the participating group.
  bool encode_sp4(__nv_bfloat16* patches, int h, int w, __nv_bfloat16* rows,
                  const comm::DevChannel& ch, cudaStream_t stream, std::string* err = nullptr);

 private:
  bool encode_impl(const __nv_bfloat16* patches, int h, int w, __nv_bfloat16* rows,
                   cudaStream_t stream, std::string* err, int queued_layers, const comm::DevChannel* group);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dsv
