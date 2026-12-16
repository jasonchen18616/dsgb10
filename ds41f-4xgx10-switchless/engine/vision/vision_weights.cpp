#include "vision/vision_weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace dsw {
namespace {

constexpr const char* kManifestFormat = "dsvision-weights-v1";
constexpr uint64_t kMaxManifestBytes = 16u << 20;
constexpr size_t kMaxShapeRank = 8;

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("vision_weights: " + message);
}

[[noreturn]] void fail_line(size_t line_no, const std::string& message) {
  fail("manifest line " + std::to_string(line_no) + ": " + message);
}

std::string trim(std::string text) {
  size_t first = 0;
  while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) ++first;
  size_t last = text.size();
  while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) --last;
  return text.substr(first, last - first);
}

uint64_t parse_u64(const std::string& text, const char* what) {
  if (text.empty()) fail(std::string("empty ") + what);
  uint64_t value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') fail(std::string("invalid ") + what + " '" + text + "'");
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      fail(std::string("integer overflow in ") + what + " '" + text + "'");
    value = value * 10 + digit;
  }
  return value;
}

uint64_t checked_mul(uint64_t a, uint64_t b, const std::string& name) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
    fail("element count overflow for " + name);
  return a * b;
}

std::vector<uint64_t> parse_shape(const std::string& text, const std::string& name) {
  std::vector<uint64_t> shape;
  size_t begin = 0;
  while (true) {
    if (shape.size() == kMaxShapeRank) fail("shape rank exceeds limit for " + name);
    const size_t end = text.find('x', begin);
    const std::string part = end == std::string::npos ? text.substr(begin)
                                                      : text.substr(begin, end - begin);
    const uint64_t dim = parse_u64(part, "shape dimension");
    if (dim == 0) fail("zero-sized dimension in shape for " + name);
    shape.push_back(dim);
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return shape;
}

bool is_hex64(const std::string& text) {
  if (text.size() != 64) return false;
  for (char c : text) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_rmsnorm_weight(const std::string& name) {
  if (name == "vision.norm.weight") return true;
  const std::string prefix = "vision.blocks.";
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  const size_t dot = name.find('.', prefix.size());
  if (dot == std::string::npos || dot == prefix.size()) return false;
  for (size_t i = prefix.size(); i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
  }
  const std::string tail = name.substr(dot);
  return tail == ".norm1.weight" || tail == ".norm2.weight";
}

int delimiter_index(const std::string& name) {
  if (name == "image_start") return 0;
  if (name == "image_newline") return 1;
  if (name == "image_end") return 2;
  return -1;
}

struct RawTensor {
  std::string name;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  uint64_t rows = 0;
  uint64_t cols = 0;
  uint64_t numel = 0;
  VisionDtype dtype = VisionDtype::BF16;
  std::vector<uint64_t> shape;
};

struct ManifestHeader {
  std::string format;
  std::string data_file;
  std::string data_sha256;
  uint64_t data_bytes = 0;
  uint64_t alignment = 0;
  uint64_t tensors = 0;
  uint64_t parameters = 0;
  uint64_t tensor_bytes = 0;
  uint64_t bf16_tensors = 0;
  uint64_t bf16_bytes = 0;
  uint64_t f32_tensors = 0;
  uint64_t f32_bytes = 0;
  uint64_t source_tensors = 0;
  uint64_t source_bf16_bytes = 0;
};

constexpr const char* kHeaderKeys[] = {
    "format",       "data_file",       "data_bytes",    "data_sha256", "alignment",
    "tensors",      "parameters",      "tensor_bytes",  "bf16_tensors", "bf16_bytes",
    "f32_tensors",  "f32_bytes",       "source_tensors", "source_bf16_bytes",
};
constexpr size_t kHeaderKeyCount = sizeof(kHeaderKeys) / sizeof(kHeaderKeys[0]);
constexpr uint32_t kAllHeaderSeen = (uint32_t{1} << kHeaderKeyCount) - 1u;

int header_key_index(const std::string& key) {
  for (size_t i = 0; i < kHeaderKeyCount; ++i) {
    if (key == kHeaderKeys[i]) return static_cast<int>(i);
  }
  return -1;
}

void assign_header(ManifestHeader& header, const std::string& key, const std::string& value,
                   uint32_t& seen, size_t line_no) {
  const int index = header_key_index(key);
  if (index < 0) fail_line(line_no, "unknown manifest key '" + key + "'");
  const uint32_t bit = uint32_t{1} << index;
  if (seen & bit) fail_line(line_no, "duplicate manifest key '" + key + "'");
  seen |= bit;
  if (key == "format") {
    header.format = value;
  } else if (key == "data_file") {
    header.data_file = value;
  } else if (key == "data_sha256") {
    header.data_sha256 = value;
  } else {
    const uint64_t number = parse_u64(value, key.c_str());
    if (key == "data_bytes") header.data_bytes = number;
    else if (key == "alignment") header.alignment = number;
    else if (key == "tensors") header.tensors = number;
    else if (key == "parameters") header.parameters = number;
    else if (key == "tensor_bytes") header.tensor_bytes = number;
    else if (key == "bf16_tensors") header.bf16_tensors = number;
    else if (key == "bf16_bytes") header.bf16_bytes = number;
    else if (key == "f32_tensors") header.f32_tensors = number;
    else if (key == "f32_bytes") header.f32_bytes = number;
    else if (key == "source_tensors") header.source_tensors = number;
    else if (key == "source_bf16_bytes") header.source_bf16_bytes = number;
  }
}

void parse_manifest(const std::filesystem::path& path, ManifestHeader& header,
                    std::vector<RawTensor>& tensors) {
  std::error_code ec;
  const uintmax_t manifest_bytes = std::filesystem::file_size(path, ec);
  if (ec) fail("cannot stat manifest '" + path.string() + "': " + ec.message());
  if (manifest_bytes == 0 || manifest_bytes > kMaxManifestBytes)
    fail("manifest '" + path.string() + "' has invalid size " + std::to_string(manifest_bytes));

  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open manifest '" + path.string() + "'");

  std::string line;
  size_t line_no = 0;
  bool saw_weights = false;
  bool in_weights = false;
  uint32_t seen = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string text = trim(line);
    if (text.empty() || text[0] == '#') continue;
    if (text == "[weights]") {
      if (saw_weights) fail_line(line_no, "duplicate [weights] section");
      saw_weights = true;
      in_weights = true;
      continue;
    }
    if (!in_weights) {
      if (text.front() == '[') fail_line(line_no, "unexpected section '" + text + "'");
      const size_t split = text.find_first_of(" \t");
      if (split == std::string::npos) fail_line(line_no, "expected 'key value'");
      const std::string key = text.substr(0, split);
      const std::string value = trim(text.substr(split + 1));
      if (value.empty()) fail_line(line_no, "missing value for manifest key '" + key + "'");
      assign_header(header, key, value, seen, line_no);
      continue;
    }

    if (text.front() == '[') fail_line(line_no, "unexpected section '" + text + "'");
    std::istringstream row(text);
    std::string name, offset_s, bytes_s, dtype_s, rows_s, cols_s, shape_s, extra;
    if (!(row >> name >> offset_s >> bytes_s >> dtype_s >> rows_s >> cols_s >> shape_s) ||
        (row >> extra)) {
      fail_line(line_no, "expected: name offset bytes dtype rows cols shape");
    }
    if (tensors.size() >= 100000) fail("manifest has too many tensor rows");
    RawTensor t;
    t.name = name;
    t.offset = parse_u64(offset_s, "tensor offset");
    t.bytes = parse_u64(bytes_s, "tensor bytes");
    if (dtype_s == "BF16") {
      t.dtype = VisionDtype::BF16;
    } else if (dtype_s == "F32") {
      t.dtype = VisionDtype::F32;
    } else {
      fail_line(line_no, "unknown dtype '" + dtype_s + "' for " + name);
    }
    t.shape = parse_shape(shape_s, name);
    t.rows = parse_u64(rows_s, "tensor rows");
    t.cols = parse_u64(cols_s, "tensor cols");
    uint64_t numel = 1;
    for (uint64_t dim : t.shape) numel = checked_mul(numel, dim, name);
    t.numel = numel;
    if (t.cols == 0 || t.rows == 0) fail_line(line_no, "zero rows/cols for " + name);
    const uint64_t expected_cols = t.shape.back();
    const uint64_t expected_rows = t.numel / expected_cols;
    if (t.rows != expected_rows || t.cols != expected_cols)
      fail_line(line_no, "rows/cols do not match row-major shape for " + name);
    const uint64_t elem_bytes = t.dtype == VisionDtype::F32 ? 4u : 2u;
    const uint64_t expected_bytes = checked_mul(t.numel, elem_bytes, name);
    if (t.bytes != expected_bytes)
      fail_line(line_no, "bytes/numel/dtype mismatch for " + name);
    tensors.push_back(std::move(t));
  }
  if (in.bad()) fail("I/O error reading manifest '" + path.string() + "'");
  if (!saw_weights) fail("manifest has no [weights] section");
  for (size_t i = 0; i < kHeaderKeyCount; ++i) {
    if (!(seen & (uint32_t{1} << i))) fail(std::string("manifest is missing header key '") + kHeaderKeys[i] + "'");
  }
}

void validate_manifest(const ManifestHeader& h, const std::vector<RawTensor>& tensors) {
  if (h.format != kManifestFormat)
    fail("unsupported manifest format '" + h.format + "' (expected " + kManifestFormat + ")");
  if (h.data_file.empty()) fail("manifest data_file is empty");
  if (h.data_file.find('\0') != std::string::npos) fail("manifest data_file contains NUL");
  if (!is_hex64(h.data_sha256)) fail("manifest data_sha256 is not 64 lowercase hex digits");
  if (h.alignment == 0 || (h.alignment & (h.alignment - 1)) != 0)
    fail("manifest alignment is not a nonzero power of two");
  if (h.tensors != tensors.size()) fail("manifest tensor count does not match its tensor rows");
  if (h.tensors != kVisionTensorCount)
    fail("manifest tensors=" + std::to_string(h.tensors) + ", expected " + std::to_string(kVisionTensorCount));
  if (h.source_tensors != kVisionTensorCount)
    fail("manifest source_tensors=" + std::to_string(h.source_tensors) + ", expected " +
         std::to_string(kVisionTensorCount));

  std::unordered_set<std::string> names;
  names.reserve(tensors.size() * 2);
  uint64_t vision_count = 0, aligner_count = 0, delimiter_count = 0, norm_count = 0;
  uint64_t bf16_count = 0, f32_count = 0;
  uint64_t sum_numel = 0, sum_bytes = 0, sum_bf16 = 0, sum_f32 = 0, sum_source = 0;
  uint32_t delimiters_seen = 0;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  ranges.reserve(tensors.size());

  for (const RawTensor& t : tensors) {
    if (!names.insert(t.name).second) fail("duplicate tensor name '" + t.name + "'");
    if (t.name.rfind("vision.", 0) == 0) {
      ++vision_count;
    } else if (t.name.rfind("aligner.", 0) == 0) {
      ++aligner_count;
    } else {
      const int di = delimiter_index(t.name);
      if (di < 0) fail("unexpected tensor name '" + t.name + "'");
      const uint32_t bit = uint32_t{1} << di;
      if (delimiters_seen & bit) fail("duplicate delimiter tensor '" + t.name + "'");
      delimiters_seen |= bit;
      ++delimiter_count;
    }

    const bool norm = is_rmsnorm_weight(t.name);
    if (norm) {
      if (t.dtype != VisionDtype::F32) fail("RMSNorm weight '" + t.name + "' must be F32");
      if (t.shape.size() != 1 || t.shape[0] != 1024)
        fail("RMSNorm weight '" + t.name + "' has unexpected shape");
      ++norm_count;
      ++f32_count;
      sum_f32 += t.bytes;
      sum_source += t.bytes / 2;
    } else {
      if (t.dtype != VisionDtype::BF16) fail("non-RMSNorm weight '" + t.name + "' must be BF16");
      ++bf16_count;
      sum_bf16 += t.bytes;
      sum_source += t.bytes;
    }
    if (t.bytes == 0) fail("zero-byte tensor '" + t.name + "'");
    if (t.offset > h.data_bytes || t.bytes > h.data_bytes - t.offset)
      fail("tensor '" + t.name + "' extends past data_bytes");
    if (t.offset % h.alignment != 0) fail("tensor '" + t.name + "' is not aligned");
    sum_bytes += t.bytes;
    sum_numel += t.numel;
    ranges.emplace_back(t.offset, t.offset + t.bytes);
  }

  if (vision_count != kVisionVisionTensorCount || aligner_count != kVisionAlignerTensorCount ||
      delimiter_count != kVisionDelimiterTensorCount || delimiters_seen != 0x7u)
    fail("manifest does not contain 259 vision + 4 aligner + 3 delimiter tensors");
  if (norm_count != kVisionNormTensorCount || f32_count != kVisionNormTensorCount)
    fail("manifest does not contain 65 F32 RMSNorm tensors");
  if (bf16_count != kVisionBf16TensorCount)
    fail("manifest does not contain 201 BF16 tensors");
  if (sum_numel != h.parameters || sum_numel != kVisionParameterCount)
    fail("parameter count mismatch: rows=" + std::to_string(sum_numel) + ", header=" +
         std::to_string(h.parameters));
  if (sum_bytes != h.tensor_bytes || sum_bytes != kVisionTensorBytes)
    fail("tensor byte sum mismatch");
  if (sum_bf16 != h.bf16_bytes || sum_bf16 != kVisionBf16Bytes)
    fail("BF16 byte sum mismatch");
  if (sum_f32 != h.f32_bytes || sum_f32 != kVisionF32Bytes) fail("F32 byte sum mismatch");
  if (sum_source != h.source_bf16_bytes || sum_source != kVisionSourceBf16Bytes)
    fail("source BF16 byte sum mismatch");
  if (h.bf16_tensors != kVisionBf16TensorCount || h.f32_tensors != kVisionNormTensorCount)
    fail("manifest dtype tensor counts do not match expected inventory");
  if (h.data_bytes < sum_bytes) fail("data_bytes is smaller than the tensor payload");

  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) fail("tensor byte ranges overlap");
  }
}

}  // namespace

struct VisionWeights::Impl {
  int fd = -1;
  void* map = nullptr;
  size_t map_size = 0;
  std::unordered_map<std::string, VisionWeight> weights;
  std::string manifest_path;
  std::string data_path;
  std::string data_sha256;
  uint64_t data_bytes = 0;
  uint64_t tensor_bytes = 0;
  uint64_t parameters = 0;
  uint64_t bf16_bytes = 0;
  uint64_t f32_bytes = 0;

  ~Impl() {
    if (map != nullptr && map != MAP_FAILED) ::munmap(map, map_size);
    if (fd >= 0) ::close(fd);
  }
};

const char* vision_dtype_name(VisionDtype dtype) noexcept {
  switch (dtype) {
    case VisionDtype::BF16: return "BF16";
    case VisionDtype::F32: return "F32";
  }
  return "?";
}

VisionWeights::VisionWeights() noexcept = default;
VisionWeights::~VisionWeights() = default;
VisionWeights::VisionWeights(VisionWeights&&) noexcept = default;
VisionWeights& VisionWeights::operator=(VisionWeights&&) noexcept = default;

VisionWeights::VisionWeights(const std::string& manifest_path_arg) {
  auto impl = std::make_unique<Impl>();
  ManifestHeader header;
  std::vector<RawTensor> raw;
  parse_manifest(std::filesystem::path(manifest_path_arg), header, raw);
  validate_manifest(header, raw);

  std::error_code ec;
  std::filesystem::path manifest_abs = std::filesystem::absolute(std::filesystem::path(manifest_path_arg), ec);
  if (ec) fail("cannot resolve manifest path '" + manifest_path_arg + "': " + ec.message());
  manifest_abs = manifest_abs.lexically_normal();
  std::filesystem::path data_path(header.data_file);
  if (!data_path.is_absolute()) data_path = manifest_abs.parent_path() / data_path;
  data_path = data_path.lexically_normal();
  const std::string data_path_text = data_path.string();

  int flags = O_RDONLY;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  const int fd = ::open(data_path.c_str(), flags);
  if (fd < 0) fail("open '" + data_path_text + "': " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int error = errno;
    ::close(fd);
    fail("fstat '" + data_path_text + "': " + std::strerror(error));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    fail("data file '" + data_path_text + "' is not a regular file");
  }
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) != header.data_bytes) {
    const uint64_t actual = st.st_size < 0 ? 0 : static_cast<uint64_t>(st.st_size);
    ::close(fd);
    fail("data file '" + data_path_text + "' has " + std::to_string(actual) +
         " bytes, manifest says " + std::to_string(header.data_bytes));
  }
  if (header.data_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    ::close(fd);
    fail("data file is too large to mmap on this host");
  }
  void* map = ::mmap(nullptr, static_cast<size_t>(header.data_bytes), PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    const int error = errno;
    ::close(fd);
    fail("mmap '" + data_path_text + "': " + std::strerror(error));
  }
  impl->fd = fd;
  impl->map = map;
  impl->map_size = static_cast<size_t>(header.data_bytes);
  impl->weights.reserve(raw.size() * 2);
  for (const RawTensor& t : raw) {
    VisionWeight w;
    w.ptr = static_cast<const uint8_t*>(map) + t.offset;
    w.bytes = t.bytes;
    w.rows = t.rows;
    w.cols = t.cols;
    w.numel = t.numel;
    w.dtype = t.dtype;
    w.shape = t.shape;
    impl->weights.emplace(t.name, std::move(w));
  }
  impl->manifest_path = manifest_abs.string();
  impl->data_path = data_path_text;
  impl->data_sha256 = header.data_sha256;
  impl->data_bytes = header.data_bytes;
  impl->tensor_bytes = header.tensor_bytes;
  impl->parameters = header.parameters;
  impl->bf16_bytes = header.bf16_bytes;
  impl->f32_bytes = header.f32_bytes;
  impl_ = std::move(impl);
}

VisionWeights VisionWeights::load(const std::string& manifest_path) {
  return VisionWeights(manifest_path);
}

const VisionWeight* VisionWeights::find(const std::string& name) const noexcept {
  if (!impl_) return nullptr;
  const auto it = impl_->weights.find(name);
  return it == impl_->weights.end() ? nullptr : &it->second;
}

const VisionWeight& VisionWeights::at(const std::string& name) const {
  const VisionWeight* weight = find(name);
  if (weight == nullptr) throw std::out_of_range("vision_weights: no tensor named '" + name + "'");
  return *weight;
}

const std::unordered_map<std::string, VisionWeight>& VisionWeights::tensors() const noexcept {
  static const std::unordered_map<std::string, VisionWeight> empty_map;
  return impl_ ? impl_->weights : empty_map;
}

size_t VisionWeights::size() const noexcept {
  return impl_ ? impl_->weights.size() : 0;
}

bool VisionWeights::empty() const noexcept {
  return size() == 0;
}

uint64_t VisionWeights::data_bytes() const noexcept {
  return impl_ ? impl_->data_bytes : 0;
}

uint64_t VisionWeights::tensor_bytes() const noexcept {
  return impl_ ? impl_->tensor_bytes : 0;
}

uint64_t VisionWeights::parameters() const noexcept {
  return impl_ ? impl_->parameters : 0;
}

uint64_t VisionWeights::bf16_bytes() const noexcept {
  return impl_ ? impl_->bf16_bytes : 0;
}

uint64_t VisionWeights::f32_bytes() const noexcept {
  return impl_ ? impl_->f32_bytes : 0;
}

const void* VisionWeights::data() const noexcept {
  return impl_ ? impl_->map : nullptr;
}

const std::string& VisionWeights::manifest_path() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->manifest_path : empty;
}

const std::string& VisionWeights::data_path() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->data_path : empty;
}

const std::string& VisionWeights::data_sha256() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->data_sha256 : empty;
}

}  // namespace dsw
