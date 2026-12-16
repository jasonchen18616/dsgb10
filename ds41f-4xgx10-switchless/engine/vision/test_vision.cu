// Optional self-contained test / golden checker for the native vision encoder.
//
//   test_vision selftest [--layers N] [--grid H W]
//       random small weights generated on the host, CPU reference vs CUDA encoder
//   test_vision golden <manifest> <patches.bin> <n_vit_h> <n_vit_w> <golden_rows.bin> [atol rtol]
//       patches: raw bf16 [n_vit_h*n_vit_w][588], golden rows: raw bf16 [rows][5120]
//   test_vision encode <manifest> <patches.bin> <n_vit_h> <n_vit_w> <out_rows.bin> [--iters N]
//       print timing and write the encoder's span rows as raw bf16
//
// All raw bf16 files are little-endian uint16 bit patterns (what numpy/int16 .tobytes gives).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "vision/vision.h"
#include "vision/vision_weights.h"

namespace {

float bf16_to_f32(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return (uint16_t)(u >> 16);
}

float bf16f(float x) { return bf16_to_f32(f32_to_bf16_bits(x)); }

bool arg_fail(const char* msg) {
  std::fprintf(stderr, "test_vision: %s\n", msg);
  return false;
}

struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  explicit Rng(uint64_t seed = 1) : s(seed ? seed : 1) {}
  uint32_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 2685821657736338717ull) >> 32);
  }
  float uni(float a, float b) {
    const float u = (float)(next() >> 8) * (1.0f / 16777216.0f);
    return a + (b - a) * u;
  }
};

struct CpuBlock {
  std::vector<float> norm1, norm2;
  std::vector<float> wqkv, bqkv, wo, bo, w1, w2;
};

struct CpuModel {
  int layers = 0;
  std::vector<CpuBlock> blocks;
  std::vector<float> patch_w, patch_b, final_norm;
  std::vector<float> al_w1_w, al_w1_b, al_w2_w, al_w2_b;
  std::vector<float> image_start, image_newline, image_end;
};

struct SynthStore {
  std::map<std::string, std::vector<uint8_t>> tensors;
  CpuModel cpu;
  Rng rng;

  void put_bf16(const std::string& name, int ndim, int64_t d0, int64_t d1, Rng& r, float amp,
                std::vector<float>& out) {
    const size_t n = (size_t)d0 * (size_t)(ndim == 2 ? d1 : 1);
    std::vector<uint8_t> buf(n * 2);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t h = f32_to_bf16_bits(r.uni(-amp, amp));
      out[i] = bf16_to_f32(h);
      std::memcpy(&buf[i * 2], &h, 2);
    }
    tensors.emplace(name, std::move(buf));
  }

  void put_norm(const std::string& name, Rng& r, std::vector<float>& out) {
    out.resize(dsv::kDim);
    std::vector<uint8_t> buf(dsv::kDim * 4);
    for (int i = 0; i < dsv::kDim; ++i) {
      const float v = 1.0f + r.uni(-0.1f, 0.1f);
      out[i] = v;
      std::memcpy(&buf[(size_t)i * 4], &v, 4);
    }
    tensors.emplace(name, std::move(buf));
  }
};

dsv::TensorView synth_lookup(void* user, const char* name) {
  auto* store = static_cast<SynthStore*>(user);
  auto it = store->tensors.find(name);
  if (it == store->tensors.end()) return dsv::TensorView{};
  dsv::TensorView v;
  v.data = it->second.data();
  v.device = false;
  const bool is_norm = std::strstr(name, ".norm1.weight") || std::strstr(name, ".norm2.weight") ||
                       std::strcmp(name, "vision.norm.weight") == 0;
  v.dtype = is_norm ? dsv::DType::F32 : dsv::DType::BF16;
  // Derive shapes from the tensor name.
  auto shape2 = [&](int64_t a, int64_t b) {
    v.ndim = 2;
    v.shape[0] = a;
    v.shape[1] = b;
  };
  auto shape1 = [&](int64_t a) {
    v.ndim = 1;
    v.shape[0] = a;
    v.shape[1] = 0;
  };
  std::string s(name);
  if (s == "vision.patch_embed.proj.weight") shape2(dsv::kDim, dsv::kPatchDim);
  else if (s == "vision.patch_embed.proj.bias") shape1(dsv::kDim);
  else if (s == "vision.norm.weight") shape1(dsv::kDim);
  else if (s == "aligner.w1.weight") shape2(dsv::kOutDim, dsv::kAlignerInDim);
  else if (s == "aligner.w1.bias") shape1(dsv::kOutDim);
  else if (s == "aligner.w2.weight") shape2(dsv::kOutDim, dsv::kOutDim);
  else if (s == "aligner.w2.bias") shape1(dsv::kOutDim);
  else if (s == "image_start" || s == "image_newline" || s == "image_end") shape1(dsv::kOutDim);
  else {
    // vision.blocks.<i>.<suffix>
    const size_t p = s.find("vision.blocks.");
    const size_t dot = s.find('.', p == std::string::npos ? 0 : p + 14);
    const std::string suffix = dot == std::string::npos ? "" : s.substr(dot + 1);
    if (suffix == "norm1.weight" || suffix == "norm2.weight") shape1(dsv::kDim);
    else if (suffix == "attn.wqkv.weight") shape2(3 * dsv::kDim, dsv::kDim);
    else if (suffix == "attn.wqkv.bias") shape1(3 * dsv::kDim);
    else if (suffix == "attn.wo.weight") shape2(dsv::kDim, dsv::kDim);
    else if (suffix == "attn.wo.bias") shape1(dsv::kDim);
    else if (suffix == "mlp.w1.weight") shape2(2 * dsv::kInterDim, dsv::kDim);
    else if (suffix == "mlp.w2.weight") shape2(dsv::kDim, dsv::kInterDim);
    else v.ndim = 0;
  }
  return v;
}

void synth_build(SynthStore& st, int layers, uint64_t seed) {
  st.rng = Rng(seed);
  CpuModel& c = st.cpu;
  c.layers = layers;
  st.put_bf16("vision.patch_embed.proj.weight", 2, dsv::kDim, dsv::kPatchDim, st.rng, 0.06f, c.patch_w);
  st.put_bf16("vision.patch_embed.proj.bias", 1, dsv::kDim, 0, st.rng, 0.02f, c.patch_b);
  c.blocks.resize((size_t)layers);
  for (int i = 0; i < layers; ++i) {
    CpuBlock& b = c.blocks[(size_t)i];
    const std::string p = "vision.blocks." + std::to_string(i) + ".";
    st.put_norm(p + "norm1.weight", st.rng, b.norm1);
    st.put_norm(p + "norm2.weight", st.rng, b.norm2);
    st.put_bf16(p + "attn.wqkv.weight", 2, 3 * dsv::kDim, dsv::kDim, st.rng, 0.05f, b.wqkv);
    st.put_bf16(p + "attn.wqkv.bias", 1, 3 * dsv::kDim, 0, st.rng, 0.02f, b.bqkv);
    st.put_bf16(p + "attn.wo.weight", 2, dsv::kDim, dsv::kDim, st.rng, 0.05f, b.wo);
    st.put_bf16(p + "attn.wo.bias", 1, dsv::kDim, 0, st.rng, 0.02f, b.bo);
    st.put_bf16(p + "mlp.w1.weight", 2, 2 * dsv::kInterDim, dsv::kDim, st.rng, 0.05f, b.w1);
    st.put_bf16(p + "mlp.w2.weight", 2, dsv::kDim, dsv::kInterDim, st.rng, 0.05f, b.w2);
  }
  st.put_norm("vision.norm.weight", st.rng, c.final_norm);
  st.put_bf16("aligner.w1.weight", 2, dsv::kOutDim, dsv::kAlignerInDim, st.rng, 0.02f, c.al_w1_w);
  st.put_bf16("aligner.w1.bias", 1, dsv::kOutDim, 0, st.rng, 0.02f, c.al_w1_b);
  st.put_bf16("aligner.w2.weight", 2, dsv::kOutDim, dsv::kOutDim, st.rng, 0.03f, c.al_w2_w);
  st.put_bf16("aligner.w2.bias", 1, dsv::kOutDim, 0, st.rng, 0.02f, c.al_w2_b);
  st.put_bf16("image_start", 1, dsv::kOutDim, 0, st.rng, 1.0f, c.image_start);
  st.put_bf16("image_newline", 1, dsv::kOutDim, 0, st.rng, 1.0f, c.image_newline);
  st.put_bf16("image_end", 1, dsv::kOutDim, 0, st.rng, 1.0f, c.image_end);
}

// ---------------------------------------------------------------------------------------------
// CPU reference

std::vector<float> cpu_linear(const std::vector<float>& x, int M, int K, const std::vector<float>& w,
                              int Nout, const std::vector<float>* bias) {
  std::vector<float> y((size_t)M * Nout);
  for (int r = 0; r < M; ++r) {
    const float* xr = &x[(size_t)r * K];
    float* yr = &y[(size_t)r * Nout];
    for (int n = 0; n < Nout; ++n) {
      const float* wr = &w[(size_t)n * K];
      float s = 0.f;
      for (int k = 0; k < K; ++k) s += xr[k] * wr[k];
      if (bias) s += (*bias)[(size_t)n];
      yr[n] = bf16f(s);
    }
  }
  return y;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& x, int M, const std::vector<float>& w) {
  std::vector<float> y((size_t)M * dsv::kDim);
  for (int r = 0; r < M; ++r) {
    const float* xr = &x[(size_t)r * dsv::kDim];
    float ss = 0.f;
    for (int j = 0; j < dsv::kDim; ++j) ss += xr[j] * xr[j];
    const float inv = 1.0f / std::sqrt(ss / (float)dsv::kDim + dsv::kRmsEps);
    for (int j = 0; j < dsv::kDim; ++j) y[(size_t)r * dsv::kDim + j] = bf16f(w[j] * (xr[j] * inv));
  }
  return y;
}

std::vector<float> cpu_forward(const CpuModel& m, const std::vector<float>& patches, int n_vit_h, int n_vit_w,
                               int& rows_out) {
  const int N = n_vit_h * n_vit_w;
  const dsv::EncoderLayout l = dsv::VisionEncoder::layout(n_vit_h, n_vit_w);
  rows_out = l.rows;
  std::vector<float> x = cpu_linear(patches, N, dsv::kPatchDim, m.patch_w, dsv::kDim, &m.patch_b);
  float inv_freq[16];
  for (int d = 0; d < 16; ++d) inv_freq[d] = 1.0f / powf(dsv::kRopeTheta, (float)(2 * d) / (float)dsv::kRopeDim);

  for (int layer = 0; layer < m.layers; ++layer) {
    const CpuBlock& b = m.blocks[(size_t)layer];
    std::vector<float> h = cpu_rmsnorm(x, N, b.norm1);
    std::vector<float> qkv = cpu_linear(h, N, dsv::kDim, b.wqkv, 3 * dsv::kDim, &b.bqkv);
    // RoPE on Q and K.
    for (int r = 0; r < N; ++r) {
      const int ph = r / n_vit_w, pw = r % n_vit_w;
      for (int hd = 0; hd < dsv::kHeads; ++hd) {
        for (int d = 0; d < 32; ++d) {
          const float coord = (float)(d < 16 ? ph : pw);
          const float ang = coord * inv_freq[d & 15];
          const float cs = cosf(ang), sn = sinf(ang);
          float* ptrs[2] = {&qkv[(size_t)r * (3 * dsv::kDim) + hd * 64 + d],
                            &qkv[(size_t)r * (3 * dsv::kDim) + dsv::kDim + hd * 64 + d]};
          for (float* p : ptrs) {
            const float x1 = p[0], x2 = p[32];
            p[0] = bf16f(x1 * cs - x2 * sn);
            p[32] = bf16f(x2 * cs + x1 * sn);
          }
        }
      }
    }
    std::vector<float> o((size_t)N * dsv::kDim, 0.f);
    for (int hd = 0; hd < dsv::kHeads; ++hd) {
      for (int r = 0; r < N; ++r) {
        std::vector<float> sc((size_t)N);
        float mx = -INFINITY;
        for (int c = 0; c < N; ++c) {
          float s = 0.f;
          for (int d = 0; d < 64; ++d)
            s += qkv[(size_t)r * (3 * dsv::kDim) + hd * 64 + d] *
                 qkv[(size_t)c * (3 * dsv::kDim) + dsv::kDim + hd * 64 + d];
          s *= 0.125f;
          sc[(size_t)c] = s;
          mx = std::max(mx, s);
        }
        float sum = 0.f;
        for (int c = 0; c < N; ++c) {
          sc[(size_t)c] = expf(sc[(size_t)c] - mx);
          sum += sc[(size_t)c];
        }
        for (int d = 0; d < 64; ++d) {
          float a = 0.f;
          for (int c = 0; c < N; ++c)
            a += (sc[(size_t)c] / sum) *
                 qkv[(size_t)c * (3 * dsv::kDim) + 2 * dsv::kDim + hd * 64 + d];
          o[(size_t)r * dsv::kDim + hd * 64 + d] = bf16f(a);
        }
      }
    }
    std::vector<float> att = cpu_linear(o, N, dsv::kDim, b.wo, dsv::kDim, &b.bo);
    for (size_t i = 0; i < x.size(); ++i) x[i] = bf16f(x[i] + att[i]);

    h = cpu_rmsnorm(x, N, b.norm2);
    std::vector<float> w1o = cpu_linear(h, N, dsv::kDim, b.w1, 2 * dsv::kInterDim, nullptr);
    std::vector<float> mid((size_t)N * dsv::kInterDim);
    for (int r = 0; r < N; ++r)
      for (int c = 0; c < dsv::kInterDim; ++c) {
        const float g = w1o[(size_t)r * (2 * dsv::kInterDim) + c];
        const float u = w1o[(size_t)r * (2 * dsv::kInterDim) + dsv::kInterDim + c];
        const float s = bf16f(g / (1.0f + expf(-g)));
        mid[(size_t)r * dsv::kInterDim + c] = bf16f(s * u);
      }
    std::vector<float> mlp = cpu_linear(mid, N, dsv::kInterDim, b.w2, dsv::kDim, nullptr);
    for (size_t i = 0; i < x.size(); ++i) x[i] = bf16f(x[i] + mlp[i]);
  }

  std::vector<float> h = cpu_rmsnorm(x, N, m.final_norm);
  const int Mllm = l.n_llm_h * l.n_llm_w;
  std::vector<float> g((size_t)Mllm * dsv::kAlignerInDim);
  for (int row = 0; row < Mllm; ++row) {
    const int oh = row / l.n_llm_w, ow = row % l.n_llm_w;
    for (int c = 0; c < dsv::kDim; ++c)
      for (int kp = 0; kp < 9; ++kp) {
        const int ih = oh * 3 + kp / 3, iw = ow * 3 + kp % 3;
        g[(size_t)row * dsv::kAlignerInDim + c * 9 + kp] =
            (ih < n_vit_h && iw < n_vit_w) ? h[((size_t)ih * n_vit_w + iw) * dsv::kDim + c] : 0.f;
      }
  }
  std::vector<float> a1 = cpu_linear(g, Mllm, dsv::kAlignerInDim, m.al_w1_w, dsv::kOutDim, &m.al_w1_b);
  std::vector<float> ag((size_t)Mllm * dsv::kOutDim);
  for (size_t i = 0; i < ag.size(); ++i) {
    const float v = a1[i];
    ag[i] = bf16f(0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)));
  }
  std::vector<float> feat = cpu_linear(ag, Mllm, dsv::kOutDim, m.al_w2_w, dsv::kOutDim, &m.al_w2_b);
  std::vector<float> rows((size_t)l.rows * dsv::kOutDim);
  for (int c = 0; c < dsv::kOutDim; ++c) {
    rows[c] = m.image_start[(size_t)c];
    rows[(size_t)(l.rows - 1) * dsv::kOutDim + c] = m.image_end[(size_t)c];
  }
  for (int oh = 0; oh < l.n_llm_h; ++oh) {
    for (int ow = 0; ow < l.n_llm_w; ++ow) {
      const int out_row = 1 + oh * (l.n_llm_w + 1) + ow;
      const int fi = oh * l.n_llm_w + ow;
      std::memcpy(&rows[(size_t)out_row * dsv::kOutDim], &feat[(size_t)fi * dsv::kOutDim],
                  dsv::kOutDim * sizeof(float));
    }
    const int nl_row = 1 + oh * (l.n_llm_w + 1) + l.n_llm_w;
    std::memcpy(&rows[(size_t)nl_row * dsv::kOutDim], m.image_newline.data(), dsv::kOutDim * sizeof(float));
  }
  return rows;
}

bool compare_rows(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol,
                  double* out_max_abs, double* out_rel_l2, size_t* out_bad) {
  if (got.size() != ref.size()) return false;
  double max_abs = 0.0, sum_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
    const double d = std::fabs(g - r);
    max_abs = std::max(max_abs, d);
    sum_abs += d;
    sum_sq += d * d;
    ref_sq += r * r;
    if (d > (double)atol + (double)rtol * std::fabs(r)) ++bad;
  }
  *out_max_abs = max_abs;
  *out_rel_l2 = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
  *out_bad = bad;
  const double mean_abs = got.empty() ? 0.0 : sum_abs / (double)got.size();
  std::printf("compare: n=%zu max_abs=%.6g mean_abs=%.6g rel_l2=%.6g bad=%zu (atol=%g rtol=%g)\n",
              got.size(), max_abs, mean_abs, *out_rel_l2, bad, (double)atol, (double)rtol);
  return true;
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n < 0) {
    std::fclose(f);
    err = "cannot size " + path;
    return false;
  }
  out.resize((size_t)n);
  if (n > 0 && std::fread(out.data(), 1, (size_t)n, f) != (size_t)n) {
    std::fclose(f);
    err = "short read " + path;
    return false;
  }
  std::fclose(f);
  return true;
}

std::vector<float> bytes_to_floats(const std::vector<uint8_t>& bytes) {
  std::vector<float> out(bytes.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    uint16_t h;
    std::memcpy(&h, &bytes[i * 2], 2);
    out[i] = bf16_to_f32(h);
  }
  return out;
}

bool run_encoder(dsv::VisionEncoder& enc, const std::vector<float>& patches_host, int n_vit_h, int n_vit_w,
                 std::vector<float>* rows_host, cudaStream_t stream, int iters, double* ms_per_call,
                 std::string& err) {
  const int N = n_vit_h * n_vit_w;
  const dsv::EncoderLayout l = dsv::VisionEncoder::layout(n_vit_h, n_vit_w);
  std::vector<uint16_t> ph((size_t)N * dsv::kPatchDim);
  for (size_t i = 0; i < ph.size(); ++i) ph[i] = f32_to_bf16_bits(patches_host[i]);
  __nv_bfloat16 *d_patches = nullptr, *d_rows = nullptr;
  if (cudaMalloc(&d_patches, ph.size() * 2) != cudaSuccess ||
      cudaMalloc(&d_rows, (size_t)l.rows * dsv::kOutDim * 2) != cudaSuccess) {
    err = "cudaMalloc failed";
    return false;
  }
  cudaError_t e = cudaMemcpy(d_patches, ph.data(), ph.size() * 2, cudaMemcpyHostToDevice);
  if (e != cudaSuccess) {
    err = cudaGetErrorString(e);
    return false;
  }
  std::string local_err;
  if (!enc.encode_patches(d_patches, n_vit_h, n_vit_w, d_rows, stream, &local_err)) {
    err = local_err;
    return false;
  }
  e = cudaStreamSynchronize(stream);
  if (e != cudaSuccess) {
    err = std::string("sync after warmup: ") + cudaGetErrorString(e);
    return false;
  }
  if (iters < 1) iters = 1;
  {
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
      if (!enc.encode_patches(d_patches, n_vit_h, n_vit_w, d_rows, stream, &local_err)) {
        err = local_err;
        return false;
      }
    }
    cudaEventRecord(ev1, stream);
    e = cudaEventSynchronize(ev1);
    if (e != cudaSuccess) {
      err = std::string("sync during timing: ") + cudaGetErrorString(e);
      return false;
    }
    float ms = 0.f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    *ms_per_call = (double)ms / iters;
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
  }
  if (rows_host) {
    std::vector<uint16_t> rh((size_t)l.rows * dsv::kOutDim);
    e = cudaMemcpy(rh.data(), d_rows, rh.size() * 2, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
      err = cudaGetErrorString(e);
      return false;
    }
    rows_host->resize(rh.size());
    for (size_t i = 0; i < rh.size(); ++i) (*rows_host)[i] = bf16_to_f32(rh[i]);
  }
  cudaFree(d_patches);
  cudaFree(d_rows);
  return true;
}

int cmd_selftest(int argc, char** argv) {
  int layers = 1, n_vit_h = 5, n_vit_w = 7;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--grid") == 0 && i + 2 < argc) {
      n_vit_h = std::atoi(argv[++i]);
      n_vit_w = std::atoi(argv[++i]);
    } else return arg_fail("selftest: unknown option");
  }
  if (layers < 1 || n_vit_h < 1 || n_vit_w < 1) return arg_fail("selftest: bad parameters");
  SynthStore st;
  synth_build(st, layers, 12345 + (uint64_t)layers);
  const int N = n_vit_h * n_vit_w;
  Rng rng(777);
  std::vector<float> patches((size_t)N * dsv::kPatchDim);
  for (float& v : patches) v = bf16f(rng.uni(-1.f, 1.f));

  dsv::VisionEncoder enc;
  dsv::Config cfg;
  cfg.n_layers = layers;
  std::string err;
  if (!enc.init(cfg, synth_lookup, &st, &err)) {
    std::fprintf(stderr, "selftest init failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> got;
  double ms = 0.0;
  if (!run_encoder(enc, patches, n_vit_h, n_vit_w, &got, nullptr, 1, &ms, err)) {
    std::fprintf(stderr, "selftest run failed: %s\n", err.c_str());
    return 1;
  }
  int rows = 0;
  std::vector<float> ref = cpu_forward(st.cpu, patches, n_vit_h, n_vit_w, rows);
  double max_abs = 0.0, rel_l2 = 0.0;
  size_t bad = 0;
  const bool ok = compare_rows(got, ref, 0.03f, 0.02f, &max_abs, &rel_l2, &bad);
  if (!ok) {
    std::fprintf(stderr, "selftest: row count mismatch (%zu vs %d*5120)\n", got.size(), rows);
    return 1;
  }
  std::printf("selftest layers=%d grid=%dx%d rows=%d: %s\n", layers, n_vit_h, n_vit_w, rows,
              (max_abs < 0.05 && rel_l2 < 0.02) ? "PASS" : "FAIL");
  return (max_abs < 0.05 && rel_l2 < 0.02) ? 0 : 1;
}

bool load_manifest(const std::string& manifest, dsw::VisionWeights& weights) {
  try {
    weights = dsw::VisionWeights::load(manifest);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_vision: %s\n", e.what());
    return false;
  }
  return true;
}

bool load_patches(const std::string& path, int n_vit_h, int n_vit_w, std::vector<float>& patches) {
  std::vector<uint8_t> bytes;
  std::string err;
  if (!read_file(path, bytes, err)) {
    std::fprintf(stderr, "test_vision: %s\n", err.c_str());
    return false;
  }
  const size_t want = (size_t)n_vit_h * n_vit_w * dsv::kPatchDim * 2;
  if (bytes.size() != want) {
    std::fprintf(stderr, "test_vision: patches file has %zu bytes, expected %zu\n", bytes.size(), want);
    return false;
  }
  patches = bytes_to_floats(bytes);
  return true;
}

int cmd_golden(int argc, char** argv) {
  if (argc < 7)
    return arg_fail("usage: golden <manifest> <patches.bin> <n_vit_h> <n_vit_w> <golden_rows.bin> [atol rtol]");
  const std::string manifest = argv[2], patches_path = argv[3], golden_path = argv[6];
  const int n_vit_h = std::atoi(argv[4]), n_vit_w = std::atoi(argv[5]);
  const float atol = argc > 7 ? (float)std::atof(argv[7]) : 0.05f;
  const float rtol = argc > 8 ? (float)std::atof(argv[8]) : 0.02f;
  dsw::VisionWeights weights;
  if (!load_manifest(manifest, weights)) return 1;
  std::vector<float> patches;
  if (!load_patches(patches_path, n_vit_h, n_vit_w, patches)) return 1;
  std::vector<uint8_t> golden_bytes;
  std::string err;
  if (!read_file(golden_path, golden_bytes, err)) {
    std::fprintf(stderr, "test_vision: %s\n", err.c_str());
    return 1;
  }
  const dsv::EncoderLayout l = dsv::VisionEncoder::layout(n_vit_h, n_vit_w);
  const size_t want = (size_t)l.rows * dsv::kOutDim * 2;
  if (golden_bytes.size() != want) {
    std::fprintf(stderr, "test_vision: golden file has %zu bytes, expected %zu (%d rows)\n", golden_bytes.size(),
                 want, l.rows);
    return 1;
  }
  const std::vector<float> golden = bytes_to_floats(golden_bytes);
  dsv::VisionEncoder enc;
  dsv::Config cfg;
  if (!enc.init(cfg, weights, &err)) {
    std::fprintf(stderr, "test_vision: init failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> got;
  double ms = 0.0;
  if (!run_encoder(enc, patches, n_vit_h, n_vit_w, &got, nullptr, 1, &ms, err)) {
    std::fprintf(stderr, "test_vision: encode failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("golden grid=%dx%d rows=%d patches=%d: %.2f ms\n", n_vit_h, n_vit_w, l.rows, n_vit_h * n_vit_w,
              ms);
  double max_abs = 0.0, rel_l2 = 0.0;
  size_t bad = 0;
  if (!compare_rows(got, golden, atol, rtol, &max_abs, &rel_l2, &bad)) {
    std::fprintf(stderr, "test_vision: compare size mismatch\n");
    return 1;
  }
  const bool pass = bad == 0;
  std::printf("golden: %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}

int cmd_encode(int argc, char** argv) {
  if (argc < 7)
    return arg_fail("usage: encode <manifest> <patches.bin> <n_vit_h> <n_vit_w> <out.bin> [--iters N]");
  const std::string manifest = argv[2], patches_path = argv[3], out_path = argv[6];
  const int n_vit_h = std::atoi(argv[4]), n_vit_w = std::atoi(argv[5]);
  int iters = 1;
  for (int i = 7; i < argc; ++i) {
    if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    else return arg_fail("encode: unknown option");
  }
  dsw::VisionWeights weights;
  if (!load_manifest(manifest, weights)) return 1;
  std::vector<float> patches;
  if (!load_patches(patches_path, n_vit_h, n_vit_w, patches)) return 1;
  dsv::VisionEncoder enc;
  dsv::Config cfg;
  std::string err;
  if (!enc.init(cfg, weights, &err)) {
    std::fprintf(stderr, "test_vision: init failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> got;
  double ms = 0.0;
  if (!run_encoder(enc, patches, n_vit_h, n_vit_w, &got, nullptr, iters, &ms, err)) {
    std::fprintf(stderr, "test_vision: encode failed: %s\n", err.c_str());
    return 1;
  }
  const dsv::EncoderLayout l = dsv::VisionEncoder::layout(n_vit_h, n_vit_w);
  std::printf("encode grid=%dx%d patches=%d rows=%d: %.2f ms/image (iters=%d)\n", n_vit_h, n_vit_w,
              n_vit_h * n_vit_w, l.rows, ms, iters);
  std::vector<uint16_t> out(got.size());
  for (size_t i = 0; i < got.size(); ++i) out[i] = f32_to_bf16_bits(got[i]);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "test_vision: cannot write %s\n", out_path.c_str());
    return 1;
  }
  std::fwrite(out.data(), 2, out.size(), f);
  std::fclose(f);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: test_vision selftest [--layers N] [--grid H W]\n"
                 "       test_vision golden <manifest> <patches.bin> <n_vit_h> <n_vit_w> <golden.bin> [atol rtol]\n"
                 "       test_vision encode <manifest> <patches.bin> <n_vit_h> <n_vit_w> <out.bin> [--iters N]\n");
    return 2;
  }
  if (std::strcmp(argv[1], "selftest") == 0) return cmd_selftest(argc, argv);
  if (std::strcmp(argv[1], "golden") == 0) return cmd_golden(argc, argv);
  if (std::strcmp(argv[1], "encode") == 0) return cmd_encode(argc, argv);
  return 2;
}
