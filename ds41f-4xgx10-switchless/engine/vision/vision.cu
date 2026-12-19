// Native CUDA encoder for the DeepSeek-V4.1 vision tower. See vision.h for the public API.
#include "vision.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "comm/collectives.h"
#include "kernels/dsk.h"
#include "vision/vision_weights.h"
#include "vision_kernels.cuh"

namespace dsv {
namespace {

// Rows per dsk GEMM call: the fp32 output scratch is kRowChunk * max(Nout) * 4 bytes. Chunking
// also lets small images use all SMs without a huge workspace; weights are re-read once per
// chunk only when the image has more than kRowChunk patches.
constexpr int kRowChunk = 2048;

bool set_error(std::string* err, const char* fmt, ...) {
  if (err) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    *err = buf;
  }
  return false;
}

bool cuda_ok(cudaError_t e, const char* what, std::string* err) {
  if (e == cudaSuccess) return true;
  return set_error(err, "vision: %s: %s", what, cudaGetErrorString(e));
}

size_t dtype_bytes(DType d) { return d == DType::F32 ? 4 : 2; }

// Copy a named tensor into an owned device buffer of target dtype, validating dtype/shape.
// `temps` collects staging allocations that must be freed after the init stream is synced.
bool upload_tensor(const TensorView& tv, const char* name, void* dst, DType target, int ndim,
                   int64_t d0, int64_t d1, cudaStream_t st, std::vector<void*>& temps,
                   std::string* err) {
  if (!tv.data) return set_error(err, "vision: missing tensor '%s'", name);
  if (tv.dtype != DType::BF16 && tv.dtype != DType::F32)
    return set_error(err, "vision: tensor '%s' has unsupported dtype %d", name, (int)tv.dtype);
  if (tv.ndim != 0) {
    if (tv.ndim != ndim) return set_error(err, "vision: tensor '%s' rank %d, expected %d", name, tv.ndim, ndim);
    if (tv.shape[0] != d0 || (ndim == 2 && tv.shape[1] != d1))
      return set_error(err, "vision: tensor '%s' has unexpected shape", name);
  }
  const size_t elems = (size_t)d0 * (size_t)(ndim == 2 ? d1 : 1);
  const size_t src_bytes = elems * dtype_bytes(tv.dtype);
  const size_t dst_bytes = elems * dtype_bytes(target);
  if (tv.dtype == target) {
    cudaError_t e;
    if (tv.device)
      e = cudaMemcpyAsync(dst, tv.data, dst_bytes, cudaMemcpyDeviceToDevice, st);
    else
      e = cudaMemcpyAsync(dst, tv.data, src_bytes, cudaMemcpyHostToDevice, st);
    return cuda_ok(e, name, err);
  }
  const void* dsrc = tv.data;
  if (!tv.device) {
    void* tmp = nullptr;
    cudaError_t e = cudaMalloc(&tmp, src_bytes);
    if (!cuda_ok(e, "cudaMalloc(staging)", err)) return false;
    temps.push_back(tmp);
    e = cudaMemcpyAsync(tmp, tv.data, src_bytes, cudaMemcpyHostToDevice, st);
    if (!cuda_ok(e, name, err)) return false;
    dsrc = tmp;
  }
  const unsigned blocks = (unsigned)std::min<size_t>((elems + 255) / 256, 4096);
  if (tv.dtype == DType::F32 && target == DType::BF16) {
    detail::k_cvt_f32_to_bf16<<<blocks, 256, 0, st>>>(
        static_cast<const float*>(dsrc), static_cast<__nv_bfloat16*>(dst), elems);
    return cuda_ok(cudaGetLastError(), name, err);
  }
  if (tv.dtype == DType::BF16 && target == DType::F32) {
    detail::k_cvt_bf16_to_f32<<<blocks, 256, 0, st>>>(
        static_cast<const __nv_bfloat16*>(dsrc), static_cast<float*>(dst), elems);
    return cuda_ok(cudaGetLastError(), name, err);
  }
  return set_error(err, "vision: internal dtype conversion error for '%s'", name);
}

struct FnLookupCtx {
  const std::function<TensorView(const char*)>* fn;
};

TensorView fn_lookup(void* user, const char* name) {
  return (*static_cast<FnLookupCtx*>(user)->fn)(name);
}

struct VisionWeightsCtx {
  const dsw::VisionWeights* weights;
};

TensorView vision_weights_lookup(void* user, const char* name) {
  const dsw::VisionWeights* w = static_cast<VisionWeightsCtx*>(user)->weights;
  const dsw::VisionWeight* t = w->find(name);
  if (!t || !t->ptr) return TensorView{};
  TensorView v;
  v.data = t->ptr;
  v.dtype = t->dtype == dsw::VisionDtype::F32 ? DType::F32 : DType::BF16;
  v.device = false;
  v.ndim = (int)t->shape.size();
  if (v.ndim > 2) v.ndim = 0;  // not expected for vision tensors; skip shape check
  for (int i = 0; i < v.ndim && i < 2; ++i) v.shape[i] = (int64_t)t->shape[(size_t)i];
  return v;
}

}  // namespace

struct VisionEncoder::Impl {
  struct BlockWeights {
    float* norm1 = nullptr;
    float* norm2 = nullptr;
    __nv_bfloat16* wqkv = nullptr;  // [3072][1024]
    __nv_bfloat16* bqkv = nullptr;  // [3072]
    __nv_bfloat16* wo = nullptr;    // [1024][1024]
    __nv_bfloat16* bo = nullptr;    // [1024]
    __nv_bfloat16* w1 = nullptr;    // [5632][1024]
    __nv_bfloat16* w2 = nullptr;    // [1024][2816]
  };

  bool loaded = false;
  int n_layers = 0;
  int max_patches_hint = 0;
  std::vector<void*> owned;
  std::vector<BlockWeights> blocks;

  __nv_bfloat16* patch_w = nullptr;  // [1024][640] zero padded from [1024][588]
  __nv_bfloat16* patch_b = nullptr;  // [1024]
  float* final_norm = nullptr;       // [1024]
  __nv_bfloat16* al_w1_w = nullptr;  // [5120][9216]
  __nv_bfloat16* al_w1_b = nullptr;  // [5120]
  __nv_bfloat16* al_w2_w = nullptr;  // [5120][5120]
  __nv_bfloat16* al_w2_b = nullptr;  // [5120]
  __nv_bfloat16* delim_start = nullptr;
  __nv_bfloat16* delim_newline = nullptr;
  __nv_bfloat16* delim_end = nullptr;
  float* inv_freq = nullptr;         // [16]
  float* yf = nullptr;               // fp32 GEMM scratch [kRowChunk][5632]

  // Forward workspace, reused across calls and grown on demand.
  __nv_bfloat16* x = nullptr;   // [ws_patches][1024] residual stream
  __nv_bfloat16* h = nullptr;   // [ws_patches][1024] normed / attention output
  __nv_bfloat16* qkv = nullptr; // [ws_patches][3072] (also padded patches / MLP hidden)
  __nv_bfloat16* a1 = nullptr;  // [ws_llm][9216] (also aligner GELU output)
  int ws_patches = 0;
  int ws_llm = 0;

  ~Impl() { release_all(); }

  template <class T>
  T* alloc_weight(size_t count, std::string* err) {
    void* p = nullptr;
    const size_t bytes = count * sizeof(T);
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
      set_error(err, "vision: cudaMalloc(%zu bytes) failed: %s", bytes, cudaGetErrorString(e));
      return nullptr;
    }
    owned.push_back(p);
    return static_cast<T*>(p);
  }

  void release_workspace() {
    if (x) cudaFree(x);
    if (h) cudaFree(h);
    if (qkv) cudaFree(qkv);
    if (a1) cudaFree(a1);
    x = h = qkv = a1 = nullptr;
    ws_patches = ws_llm = 0;
  }

  void release_all() {
    release_workspace();
    for (void* p : owned) cudaFree(p);
    owned.clear();
    blocks.clear();
    patch_w = patch_b = nullptr;
    final_norm = nullptr;
    al_w1_w = al_w1_b = al_w2_w = al_w2_b = nullptr;
    delim_start = delim_newline = delim_end = nullptr;
    inv_freq = nullptr;
    yf = nullptr;
    loaded = false;
    n_layers = 0;
  }

  bool ensure_workspace(int n_patches, int n_llm_rows, std::string* err) {
    if (n_patches > ws_patches) {
      int newcap = std::max(n_patches, std::max(max_patches_hint, ws_patches * 2));
      if (x || h || qkv) {
        if (!cuda_ok(cudaDeviceSynchronize(), "workspace grow sync", err)) return false;
        if (x) cudaFree(x);
        if (h) cudaFree(h);
        if (qkv) cudaFree(qkv);
        x = h = qkv = nullptr;
        ws_patches = 0;
      }
      void *px = nullptr, *ph = nullptr, *pq = nullptr;
      if (!cuda_ok(cudaMalloc(&px, (size_t)newcap * kDim * sizeof(__nv_bfloat16)), "workspace x", err)) {
        return false;
      }
      if (!cuda_ok(cudaMalloc(&ph, (size_t)newcap * kDim * sizeof(__nv_bfloat16)), "workspace h", err)) {
        cudaFree(px);
        return false;
      }
      if (!cuda_ok(cudaMalloc(&pq, (size_t)newcap * 3 * kDim * sizeof(__nv_bfloat16)), "workspace qkv", err)) {
        cudaFree(px);
        cudaFree(ph);
        return false;
      }
      x = static_cast<__nv_bfloat16*>(px);
      h = static_cast<__nv_bfloat16*>(ph);
      qkv = static_cast<__nv_bfloat16*>(pq);
      ws_patches = newcap;
    }
    if (n_llm_rows > ws_llm) {
      int newcap = std::max(n_llm_rows, std::max(1, ws_llm * 2));
      if (a1) {
        if (!cuda_ok(cudaDeviceSynchronize(), "workspace grow sync", err)) return false;
        cudaFree(a1);
        a1 = nullptr;
        ws_llm = 0;
      }
      void* pa = nullptr;
      const size_t bytes = (size_t)newcap * kAlignerInDim * sizeof(__nv_bfloat16);
      if (!cuda_ok(cudaMalloc(&pa, bytes), "workspace aligner", err)) return false;
      a1 = static_cast<__nv_bfloat16*>(pa);
      ws_llm = newcap;
    }
    return true;
  }

  bool load(const Config& cfg, TensorLookup lookup, void* user, std::string* err) {
    release_all();
    if (!lookup) return set_error(err, "vision: null tensor lookup");
    if (cfg.n_layers < 1 || cfg.n_layers > 128)
      return set_error(err, "vision: n_layers=%d out of range", cfg.n_layers);
    n_layers = cfg.n_layers;
    max_patches_hint = std::max(0, cfg.max_patches);
    const cudaStream_t st = nullptr;
    std::vector<void*> temps;
#define DSV_TRY(expr)                              \
  do {                                             \
    if (!(expr)) {                                 \
      cudaStreamSynchronize(st);                   \
      for (void* tp_ : temps) cudaFree(tp_);       \
      release_all();                               \
      return false;                                \
    }                                              \
  } while (0)

    inv_freq = alloc_weight<float>(kRopeDim / 2, err);
    DSV_TRY(inv_freq != nullptr);
    {
      float host_inv[kRopeDim / 2];
      for (int d = 0; d < kRopeDim / 2; ++d) {
        // vision.py: inv_freq = 1 / theta ** (arange(0, rope_dim, 2) / rope_dim), rope_dim = 32.
        const float expo = (float)(2 * d) / (float)kRopeDim;
        host_inv[d] = 1.0f / powf(kRopeTheta, expo);
      }
      DSV_TRY(cuda_ok(cudaMemcpy(inv_freq, host_inv, sizeof host_inv, cudaMemcpyHostToDevice),
                      "inv_freq upload", err));
    }

    patch_w = alloc_weight<__nv_bfloat16>((size_t)kDim * kPatchPaddedDim, err);
    patch_b = alloc_weight<__nv_bfloat16>((size_t)kDim, err);
    DSV_TRY(patch_w != nullptr && patch_b != nullptr);
    {
      __nv_bfloat16* tmpw = nullptr;
      DSV_TRY(cuda_ok(cudaMalloc(&tmpw, (size_t)kDim * kPatchDim * sizeof(__nv_bfloat16)),
                      "patch weight staging", err));
      temps.push_back(tmpw);
      const TensorView tv = lookup(user, "vision.patch_embed.proj.weight");
      DSV_TRY(upload_tensor(tv, "vision.patch_embed.proj.weight", tmpw, DType::BF16, 2, kDim, kPatchDim, st,
                            temps, err));
      detail::k_pad_patch_weight<<<256, 256, 0, st>>>(tmpw, patch_w);
      DSV_TRY(cuda_ok(cudaGetLastError(), "pad patch weight", err));
    }
    DSV_TRY(upload_tensor(lookup(user, "vision.patch_embed.proj.bias"), "vision.patch_embed.proj.bias", patch_b,
                          DType::BF16, 1, kDim, 0, st, temps, err));

    blocks.resize((size_t)n_layers);
    char name[128];
    for (int i = 0; i < n_layers; ++i) {
      BlockWeights& b = blocks[(size_t)i];
      b.norm1 = alloc_weight<float>(kDim, err);
      b.norm2 = alloc_weight<float>(kDim, err);
      b.wqkv = alloc_weight<__nv_bfloat16>((size_t)3 * kDim * kDim, err);
      b.bqkv = alloc_weight<__nv_bfloat16>((size_t)3 * kDim, err);
      b.wo = alloc_weight<__nv_bfloat16>((size_t)kDim * kDim, err);
      b.bo = alloc_weight<__nv_bfloat16>((size_t)kDim, err);
      b.w1 = alloc_weight<__nv_bfloat16>((size_t)2 * kInterDim * kDim, err);
      b.w2 = alloc_weight<__nv_bfloat16>((size_t)kDim * kInterDim, err);
      DSV_TRY(b.norm1 != nullptr && b.norm2 != nullptr && b.wqkv != nullptr && b.bqkv != nullptr &&
              b.wo != nullptr && b.bo != nullptr && b.w1 != nullptr && b.w2 != nullptr);

      std::snprintf(name, sizeof name, "vision.blocks.%d.norm1.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.norm1, DType::F32, 1, kDim, 0, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.norm2.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.norm2, DType::F32, 1, kDim, 0, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.attn.wqkv.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.wqkv, DType::BF16, 2, 3 * kDim, kDim, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.attn.wqkv.bias", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.bqkv, DType::BF16, 1, 3 * kDim, 0, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.attn.wo.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.wo, DType::BF16, 2, kDim, kDim, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.attn.wo.bias", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.bo, DType::BF16, 1, kDim, 0, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.mlp.w1.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.w1, DType::BF16, 2, 2 * kInterDim, kDim, st, temps, err));
      std::snprintf(name, sizeof name, "vision.blocks.%d.mlp.w2.weight", i);
      DSV_TRY(upload_tensor(lookup(user, name), name, b.w2, DType::BF16, 2, kDim, kInterDim, st, temps, err));
    }

    final_norm = alloc_weight<float>(kDim, err);
    al_w1_w = alloc_weight<__nv_bfloat16>((size_t)kOutDim * kAlignerInDim, err);
    al_w1_b = alloc_weight<__nv_bfloat16>((size_t)kOutDim, err);
    al_w2_w = alloc_weight<__nv_bfloat16>((size_t)kOutDim * kOutDim, err);
    al_w2_b = alloc_weight<__nv_bfloat16>((size_t)kOutDim, err);
    delim_start = alloc_weight<__nv_bfloat16>((size_t)kOutDim, err);
    delim_newline = alloc_weight<__nv_bfloat16>((size_t)kOutDim, err);
    delim_end = alloc_weight<__nv_bfloat16>((size_t)kOutDim, err);
    DSV_TRY(final_norm != nullptr && al_w1_w != nullptr && al_w1_b != nullptr && al_w2_w != nullptr &&
            al_w2_b != nullptr && delim_start != nullptr && delim_newline != nullptr && delim_end != nullptr);
    DSV_TRY(upload_tensor(lookup(user, "vision.norm.weight"), "vision.norm.weight", final_norm, DType::F32, 1,
                          kDim, 0, st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "aligner.w1.weight"), "aligner.w1.weight", al_w1_w, DType::BF16, 2, kOutDim,
                          kAlignerInDim, st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "aligner.w1.bias"), "aligner.w1.bias", al_w1_b, DType::BF16, 1, kOutDim, 0,
                          st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "aligner.w2.weight"), "aligner.w2.weight", al_w2_w, DType::BF16, 2, kOutDim,
                          kOutDim, st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "aligner.w2.bias"), "aligner.w2.bias", al_w2_b, DType::BF16, 1, kOutDim, 0,
                          st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "image_start"), "image_start", delim_start, DType::BF16, 1, kOutDim, 0, st,
                          temps, err));
    DSV_TRY(upload_tensor(lookup(user, "image_newline"), "image_newline", delim_newline, DType::BF16, 1, kOutDim, 0,
                          st, temps, err));
    DSV_TRY(upload_tensor(lookup(user, "image_end"), "image_end", delim_end, DType::BF16, 1, kOutDim, 0, st, temps,
                          err));

    yf = alloc_weight<float>((size_t)kRowChunk * 2 * kInterDim, err);
    DSV_TRY(yf != nullptr);
    DSV_TRY(cuda_ok(cudaStreamSynchronize(st), "vision init sync", err));
    DSV_TRY(cuda_ok(cudaGetLastError(), "vision init kernels", err));
    for (void* p : temps) cudaFree(p);
    temps.clear();
    loaded = true;
    if (max_patches_hint > 0 || cfg.max_aligner_rows > 0) {
      if (!ensure_workspace(max_patches_hint, cfg.max_aligner_rows, err)) {
        release_all();
        return false;
      }
    }
#undef DSV_TRY
    return true;
  }
};

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::release() { impl_.reset(); }

bool VisionEncoder::loaded() const { return impl_ && impl_->loaded; }

bool VisionEncoder::init(const Config& cfg, TensorLookup lookup, void* user, std::string* err) {
  if (!lookup) return set_error(err, "vision: null tensor lookup");
  auto p = std::make_unique<Impl>();
  if (!p->load(cfg, lookup, user, err)) return false;
  impl_ = std::move(p);
  return true;
}

bool VisionEncoder::init(const Config& cfg, const std::function<TensorView(const char*)>& lookup,
                         std::string* err) {
  if (!lookup) return set_error(err, "vision: empty tensor lookup");
  FnLookupCtx ctx{&lookup};
  return init(cfg, fn_lookup, &ctx, err);
}

bool VisionEncoder::init(const Config& cfg, const dsw::VisionWeights& weights, std::string* err) {
  VisionWeightsCtx ctx{&weights};
  return init(cfg, vision_weights_lookup, &ctx, err);
}

EncoderLayout VisionEncoder::layout(int n_vit_h, int n_vit_w) {
  EncoderLayout l;
  if (n_vit_h <= 0 || n_vit_w <= 0) return l;
  l.n_vit_h = n_vit_h;
  l.n_vit_w = n_vit_w;
  l.n_llm_h = (n_vit_h + kDownsampleRatio - 1) / kDownsampleRatio;
  l.n_llm_w = (n_vit_w + kDownsampleRatio - 1) / kDownsampleRatio;
  l.rows = l.n_llm_h * (l.n_llm_w + 1) + 2;
  return l;
}

bool VisionEncoder::encode_patches(const __nv_bfloat16* patches, int n_vit_h, int n_vit_w,
                                   __nv_bfloat16* rows, cudaStream_t stream, std::string* err, int queued_layers) {
  return encode_impl(patches, n_vit_h, n_vit_w, rows, stream, err, queued_layers, nullptr);
}

bool VisionEncoder::encode_sp4(__nv_bfloat16* patches, int h, int w, __nv_bfloat16* rows,
                               const comm::DevChannel& ch, cudaStream_t stream, std::string* err) {
  static_assert(comm::kRanks == 4);
  const int64_t count = int64_t(h) * w;
  if (!loaded() || !patches || !rows || h <= 0 || w <= 0 || count < 16 || count > 16384 ||
      ch.rank < 0 || ch.rank >= comm::kRanks || uintptr_t(patches) % 16)
    return set_error(err, "vision: invalid SP4 buffers, rank or grid (%dx%d)", h, w);
  const size_t bytes = size_t(count) * kPatchDim * sizeof(*patches);
  const size_t padded = (bytes + 15) & ~size_t(15);
  if (ch.rank == 0 && padded > bytes &&
      !cuda_ok(cudaMemsetAsync(reinterpret_cast<char*>(patches) + bytes, 0, padded - bytes, stream),
               "SP4 patch padding", err)) return false;
  comm::broadcast_from_zero(ch, patches, padded, stream);
  return encode_impl(patches, h, w, rows, stream, err, 0, &ch);
}

bool VisionEncoder::encode_impl(const __nv_bfloat16* patches, int n_vit_h, int n_vit_w,
                                __nv_bfloat16* rows, cudaStream_t stream, std::string* err, int queued_layers,
                                const comm::DevChannel* group) {
  if (!impl_ || !impl_->loaded) return set_error(err, "vision: encoder is not initialized");
  if (!patches || !rows) return set_error(err, "vision: null patches or rows pointer");
  if (n_vit_h <= 0 || n_vit_w <= 0) return set_error(err, "vision: invalid patch grid %dx%d", n_vit_h, n_vit_w);
  const EncoderLayout l = layout(n_vit_h, n_vit_w);
  const long long n64 = (long long)n_vit_h * (long long)n_vit_w;
  if (n64 > 0x7fffffffLL) return set_error(err, "vision: patch count overflow");
  const size_t total = size_t(n64);
  const size_t shard = group ? (total + 3) / 4 : total;
  const size_t first = group ? group->rank * shard : 0;
  const size_t N = std::min(shard, total - first);
  patches += first * kPatchDim;
  const size_t Mllm = (size_t)l.n_llm_h * (size_t)l.n_llm_w;
  if (!impl_->ensure_workspace(int(group ? 4 * shard : total), (int)Mllm, err)) return false;

  __nv_bfloat16* const X = impl_->x;
  __nv_bfloat16* const H = impl_->h;
  __nv_bfloat16* const QKV = impl_->qkv;
  __nv_bfloat16* const A1 = impl_->a1;
  float* const Y = impl_->yf;

  auto launch_error = [&](const char* what) { return cuda_ok(cudaGetLastError(), what, err); };

  // 1. Patch embedding: pad K 588 -> 640, run dsk bf16 GEMM, add bias and round to bf16.
  {
    const size_t vecs = N * (kPatchPaddedDim / 4);
    const int blocks = (int)std::min<size_t>((vecs + 255) / 256, 4096);
    detail::k_pad_patches<<<blocks, 256, 0, stream>>>(patches, QKV, (int)N);
    if (!launch_error("k_pad_patches")) return false;
  }
  for (size_t r0 = 0; r0 < N; r0 += kRowChunk) {
    const int mc = (int)std::min<size_t>(kRowChunk, N - r0);
    dsk::gemm_bf16_rows_p(QKV + r0 * kPatchPaddedDim, mc, kPatchPaddedDim,
                          reinterpret_cast<const uint16_t*>(impl_->patch_w), nullptr, kDim, kDim, Y, nullptr,
                          false, stream);
    const dim3 grid((kDim + 255) / 256, (unsigned)std::min(mc, 512));
    detail::k_bias_round_bf16<<<grid, 256, 0, stream>>>(Y, impl_->patch_b, X + r0 * kDim, mc, kDim);
    if (!launch_error("patch embed")) return false;
  }

  // 2. ViT blocks.
  for (int layer = 0; layer < impl_->n_layers; ++layer) {
    // Do not queue the entire 32-layer image ahead of time on a shared Spark. This
    // bounds the competing launch backlog without fencing the model or the ring.
    if (queued_layers > 0 && layer && layer % queued_layers == 0 &&
        !cuda_ok(cudaStreamSynchronize(stream), "vision queue yield", err)) return false;
    const auto& b = impl_->blocks[(size_t)layer];

    detail::k_rmsnorm_f32w<<<(unsigned)N, 256, 0, stream>>>(X, b.norm1, (int)N, kRmsEps, H);
    if (!launch_error("norm1")) return false;

    for (size_t r0 = 0; r0 < N; r0 += kRowChunk) {
      const int mc = (int)std::min<size_t>(kRowChunk, N - r0);
      dsk::gemm_bf16_rows_p(H + r0 * kDim, mc, kDim, reinterpret_cast<const uint16_t*>(b.wqkv), nullptr,
                            3 * kDim, 3 * kDim, Y, nullptr, false, stream);
      const dim3 grid((3 * kDim + 255) / 256, (unsigned)std::min(mc, 512));
      detail::k_bias_round_bf16<<<grid, 256, 0, stream>>>(Y, b.bqkv, QKV + r0 * (3 * kDim), mc, 3 * kDim);
      if (!launch_error("wqkv")) return false;
    }

    {
      const size_t work = N * (size_t)kHeads * kRopeDim;
      const int blocks = (int)std::min<size_t>((work + 255) / 256, 8192);
      detail::k_rope_qk<<<blocks, 256, 0, stream>>>(QKV, (int)N, n_vit_w, impl_->inv_freq, int(first));
      if (!launch_error("rope")) return false;
    }

    {
      const dim3 grid((unsigned)((N + detail::kAttnBM - 1) / detail::kAttnBM), (unsigned)kHeads);
      if (group) {
        // H is dead after projection. Reuse it for the send tile and place global
        // KV behind local QKV: (3 + 4*2) shard rows fit the existing 4*3 workspace.
        auto* kv = QKV + shard * 3 * kDim;
        detail::k_pack_kv<<<unsigned(shard), 256, 0, stream>>>(QKV, H, int(N));
        if (!launch_error("SP4 pack KV")) return false;
        comm::allgather(*group, H, kv, shard * 2 * kDim * sizeof(*H), stream);
        detail::k_flash_attn<true><<<grid, detail::kAttnThreads, 0, stream>>>(QKV, int(N), H, kv, int(total));
      } else {
        detail::k_flash_attn<false><<<grid, detail::kAttnThreads, 0, stream>>>(QKV, int(N), H, nullptr, int(N));
      }
      if (!launch_error("flash attention")) return false;
    }

    for (size_t r0 = 0; r0 < N; r0 += kRowChunk) {
      const int mc = (int)std::min<size_t>(kRowChunk, N - r0);
      dsk::gemm_bf16_rows_p(H + r0 * kDim, mc, kDim, reinterpret_cast<const uint16_t*>(b.wo), nullptr, kDim,
                            kDim, Y, nullptr, false, stream);
      const dim3 grid((kDim + 255) / 256, (unsigned)std::min(mc, 512));
      detail::k_add_residual_epilogue<true>
          <<<grid, 256, 0, stream>>>(Y, b.bo, X + r0 * kDim, mc, kDim);
      if (!launch_error("wo")) return false;
    }

    detail::k_rmsnorm_f32w<<<(unsigned)N, 256, 0, stream>>>(X, b.norm2, (int)N, kRmsEps, H);
    if (!launch_error("norm2")) return false;

    for (size_t r0 = 0; r0 < N; r0 += kRowChunk) {
      const int mc = (int)std::min<size_t>(kRowChunk, N - r0);
      dsk::gemm_bf16_rows_p(H + r0 * kDim, mc, kDim, reinterpret_cast<const uint16_t*>(b.w1), nullptr,
                            2 * kInterDim, 2 * kInterDim, Y, nullptr, false, stream);
      const dim3 grid((kInterDim + 255) / 256, (unsigned)std::min(mc, 512));
      detail::k_swiglu<<<grid, 256, 0, stream>>>(Y, QKV + r0 * kInterDim, mc);
      if (!launch_error("mlp w1")) return false;
    }

    for (size_t r0 = 0; r0 < N; r0 += kRowChunk) {
      const int mc = (int)std::min<size_t>(kRowChunk, N - r0);
      dsk::gemm_bf16_rows_p(QKV + r0 * kInterDim, mc, kInterDim,
                            reinterpret_cast<const uint16_t*>(b.w2), nullptr, kDim, kDim, Y, nullptr, false,
                            stream);
      const dim3 grid((kDim + 255) / 256, (unsigned)std::min(mc, 512));
      detail::k_add_residual_epilogue<false>
          <<<grid, 256, 0, stream>>>(Y, nullptr, X + r0 * kDim, mc, kDim);
      if (!launch_error("mlp w2")) return false;
    }
  }

  // 3. Final RMSNorm.
  detail::k_rmsnorm_f32w<<<(unsigned)N, 256, 0, stream>>>(X, impl_->final_norm, (int)N, kRmsEps, H);
  if (!launch_error("final norm")) return false;

  // Reassemble in raster order before grouping 3x3 neighborhoods (including
  // those across shard boundaries). The aligner ignores the final padding.
  if (group) {
    if (N < shard && !cuda_ok(cudaMemsetAsync(H + N * kDim, 0, (shard - N) * kDim * sizeof(*H), stream),
                              "SP4 final padding", err)) return false;
    comm::allgather(*group, H, X, shard * kDim * sizeof(*H), stream);
  }

  // 4. 3x3 aligner: unfold into [Mllm][9216], w1 + GELU, w2 into the mapped span rows.
  {
    const dim3 grid((kAlignerInDim + 255) / 256, (unsigned)std::min<size_t>(Mllm, 512));
    detail::k_aligner_gather<<<grid, 256, 0, stream>>>(group ? X : H, A1, n_vit_h, n_vit_w, l.n_llm_h, l.n_llm_w);
    if (!launch_error("aligner gather")) return false;
  }
  for (size_t r0 = 0; r0 < Mllm; r0 += kRowChunk) {
    const int mc = (int)std::min<size_t>(kRowChunk, Mllm - r0);
    dsk::gemm_bf16_rows_p(A1 + r0 * kAlignerInDim, mc, kAlignerInDim,
                          reinterpret_cast<const uint16_t*>(impl_->al_w1_w), nullptr, kOutDim, kOutDim, Y,
                          nullptr, false, stream);
    const dim3 grid((kOutDim + 255) / 256, (unsigned)std::min(mc, 512));
    detail::k_gelu_epilogue<<<grid, 256, 0, stream>>>(Y, impl_->al_w1_b, A1 + r0 * kOutDim, mc, kOutDim);
    if (!launch_error("aligner w1")) return false;
  }
  for (size_t r0 = 0; r0 < Mllm; r0 += kRowChunk) {
    const int mc = (int)std::min<size_t>(kRowChunk, Mllm - r0);
    dsk::gemm_bf16_rows_p(A1 + r0 * kOutDim, mc, kOutDim, reinterpret_cast<const uint16_t*>(impl_->al_w2_w),
                          nullptr, kOutDim, kOutDim, Y, nullptr, false, stream);
    const dim3 grid((kOutDim + 255) / 256, (unsigned)std::min(mc, 512));
    detail::k_aligner_out_epilogue<<<grid, 256, 0, stream>>>(
        Y, impl_->al_w2_b, rows, (int)r0, mc, l.n_llm_w);
    if (!launch_error("aligner w2")) return false;
  }
  {
    const dim3 grid(1, (unsigned)(l.n_llm_h + 2));
    detail::k_fill_delims<<<grid, 256, 0, stream>>>(rows, impl_->delim_start, impl_->delim_newline,
                                                    impl_->delim_end, l.n_llm_h, l.n_llm_w);
    if (!launch_error("fill delimiters")) return false;
  }
  return true;
}

}  // namespace dsv
