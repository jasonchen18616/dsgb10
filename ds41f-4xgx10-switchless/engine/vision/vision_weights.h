// Native vision-tower weight container loader (host-only, no CUDA and no torch).
//
// The packer (tools/vision/pack_native.py) writes a flat little-endian binary plus
// a line-oriented manifest.  load(manifest_path) mmaps the binary and parses the
// manifest; pointers in VisionWeight stay valid for the lifetime of VisionWeights
// (and across moves of VisionWeights).  The data file is resolved relative to
// the manifest when data_file is not absolute.
//
// Weight layout in the binary (little-endian):
//   * BF16: IEEE bfloat16 bit patterns exactly as in the checkpoint (2 bytes)
//   * F32 : IEEE binary32 (4 bytes), numerically promoted from checkpoint BF16
// RMSNorm weights are the only F32 tensors:
//   vision.norm.weight and vision.blocks.{0..31}.norm{1,2}.weight (65 tensors,
//   1024 elements each).  Every other tensor is BF16.
//
// rows/cols are a row-major 2-D view: cols = shape.back(), rows = numel / cols.
// Thus a 1-D [N] tensor is reported as {rows=1, cols=N}; the exact original
// dimensions are available in VisionWeight::shape.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsw {

enum class VisionDtype : uint8_t {
  BF16 = 0,
  F32 = 1,
};

const char* vision_dtype_name(VisionDtype dtype) noexcept;

// Expected inventory of DeepSeek-V4.1-Flash's native vision weights.
inline constexpr uint64_t kVisionTensorCount = 266;
inline constexpr uint64_t kVisionVisionTensorCount = 259;
inline constexpr uint64_t kVisionAlignerTensorCount = 4;
inline constexpr uint64_t kVisionDelimiterTensorCount = 3;
inline constexpr uint64_t kVisionNormTensorCount = 65;
inline constexpr uint64_t kVisionBf16TensorCount = 201;
inline constexpr uint64_t kVisionParameterCount = 485268480;
inline constexpr uint64_t kVisionSourceBf16Bytes = 970536960;
inline constexpr uint64_t kVisionBf16Bytes = 970403840;
inline constexpr uint64_t kVisionF32Bytes = 266240;
inline constexpr uint64_t kVisionTensorBytes = 970670080;

struct VisionWeight {
  const void* ptr = nullptr;       // first tensor byte inside the mmap
  uint64_t bytes = 0;              // tensor byte count, excluding alignment padding
  uint64_t rows = 0;               // row-major 2-D view: numel / cols
  uint64_t cols = 0;               // shape.back()
  uint64_t numel = 0;              // product(shape)
  VisionDtype dtype = VisionDtype::BF16;
  std::vector<uint64_t> shape;     // exact checkpoint shape

  uint32_t elem_bytes() const noexcept {
    return dtype == VisionDtype::F32 ? 4u : 2u;
  }
  bool is_bf16() const noexcept { return dtype == VisionDtype::BF16; }
  bool is_f32() const noexcept { return dtype == VisionDtype::F32; }
  template <class T>
  const T* as() const noexcept {
    return static_cast<const T*>(ptr);
  }
};

class VisionWeights {
 public:
  VisionWeights() noexcept;
  // Parses the manifest and mmaps its data file.  Throws std::runtime_error
  // with a "vision_weights: ..." message on malformed input or I/O failure.
  explicit VisionWeights(const std::string& manifest_path);
  ~VisionWeights();

  VisionWeights(VisionWeights&&) noexcept;
  VisionWeights& operator=(VisionWeights&&) noexcept;
  VisionWeights(const VisionWeights&) = delete;
  VisionWeights& operator=(const VisionWeights&) = delete;

  static VisionWeights load(const std::string& manifest_path);

  // nullptr when absent.  The returned pointer is valid until this object is
  // destroyed (the pointed-to VisionWeight itself is owned by the map).
  const VisionWeight* find(const std::string& name) const noexcept;
  // Throws std::out_of_range when the tensor name is not present.
  const VisionWeight& at(const std::string& name) const;
  const std::unordered_map<std::string, VisionWeight>& tensors() const noexcept;

  size_t size() const noexcept;
  bool empty() const noexcept;
  uint64_t data_bytes() const noexcept;      // mmap length / data file size
  uint64_t tensor_bytes() const noexcept;    // sum of tensor payload bytes
  uint64_t parameters() const noexcept;      // sum of elements
  uint64_t bf16_bytes() const noexcept;
  uint64_t f32_bytes() const noexcept;
  const void* data() const noexcept;         // start of the mmap, nullptr if empty
  const std::string& manifest_path() const noexcept;
  const std::string& data_path() const noexcept;
  const std::string& data_sha256() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dsw
