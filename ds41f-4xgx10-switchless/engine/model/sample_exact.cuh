#pragma once
// Clean-room exact top-k / top-p sampling primitives for pico-dgx-ds4.
// Provides:
//   - ExactSum192: order-independent 192-bit fixed-point accumulator in units of 2^-149 for binary32
//     weights in [0, 1] (represents sums of up to 129,280 binary32 expf() values with 0 rounding error).
//   - SortKey64: descending logit + ascending global token ID sortable 64-bit key for 8-bit radix selection.
#include <cstdint>
#include <cmath>
#include <cstring>

namespace ops {

struct ExactSum192 {
  uint64_t w[3] = {0, 0, 0};  // little-endian 192-bit unsigned integer in units of 2^-149

  __host__ __device__ __forceinline__ void add_f32_unit(float x) {
    if (!(x > 0.f)) return;
    uint32_t bits;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    uint64_t mant;
    int shift;  // bit position in units of 2^-149 (subnormal min = 2^-149 -> shift = 0)
    if (exp == 0) {
      mant = frac;
      shift = 0;
    } else {
      mant = (1ull << 23) | frac;
      shift = (int)exp - 1;  // value = mant * 2^(exp - 127 - 23) = mant * 2^(exp - 150); * 2^149 = mant << (exp - 1)
    }
    if (shift < 0 || shift >= 192) return;
    const int idx = shift >> 6;
    const int off = shift & 63;
    const uint64_t lo = mant << off;
    const uint64_t hi = (off == 0) ? 0ull : (mant >> (64 - off));
    uint64_t c = 0;
    uint64_t s = w[idx] + lo;
    c = (s < w[idx]) ? 1ull : 0ull;
    w[idx] = s;
    if (idx + 1 < 3) {
      uint64_t s1 = w[idx + 1] + hi;
      uint64_t c1 = (s1 < w[idx + 1]) ? 1ull : 0ull;
      uint64_t s2 = s1 + c;
      c = c1 + ((s2 < s1) ? 1ull : 0ull);
      w[idx + 1] = s2;
    }
    if (idx + 2 < 3 && c) {
      w[idx + 2] += c;
    }
  }

  __host__ __device__ __forceinline__ void add(const ExactSum192& o) {
    uint64_t c = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      uint64_t s1 = w[i] + o.w[i];
      uint64_t c1 = (s1 < w[i]) ? 1ull : 0ull;
      uint64_t s2 = s1 + c;
      c = c1 + ((s2 < s1) ? 1ull : 0ull);
      w[i] = s2;
    }
  }

  __host__ __device__ __forceinline__ double to_double() const {
    // 2^-149 = ldexp(1.0, -149)
    return ldexp((double)w[0], -149) + ldexp((double)w[1], -85) + ldexp((double)w[2], -21);
  }
};

// Map IEEE-754 float to uint32_t preserving strict ascending order, then invert for descending order.
__host__ __device__ __forceinline__ uint32_t f32_to_desc_u32(float v) {
  uint32_t u;
#ifdef __CUDA_ARCH__
  u = __float_as_uint(v);
#else
  std::memcpy(&u, &v, sizeof(u));
#endif
  uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return ~asc;
}

// 64-bit sortable key: high 32 bits = descending logit, low 32 bits = ascending global token ID.
__host__ __device__ __forceinline__ uint64_t make_desc_key(float logit, uint32_t global_id) {
  return ((uint64_t)f32_to_desc_u32(logit) << 32) | (uint64_t)global_id;
}

}  // namespace ops
