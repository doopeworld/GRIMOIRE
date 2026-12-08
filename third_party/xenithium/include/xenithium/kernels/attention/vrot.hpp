// Xenithium · int8-v4h: the rotated V of the int8-v4 KV (GqaShape::v_rot, --kv int8-v4h).
// A V row (256 dims) is stored as H32 v / sqrt(32) per 32-dim block (the int4 scale groups): the normalized Sylvester
// Hadamard of order 32 spreads a block's outliers over its 32 dims before the int4 codes and the block's bf16 scale,
// so the int4 grid covers the block's rms instead of its largest value. H32 / sqrt(32) is orthonormal and its own
// inverse, so attention over rotated V gives the rotated output: o' = sum_t p_t H v_t = H o. The finish (o / l, before
// the elementwise output gate) applies the same transform once per output row and block, back to the original basis.
// K, the page bounds (dequantised K) and the trained selector (its own projections) are untouched.
// Every user runs the same butterflies in the same order (hb = 1, 2, 4, 8, 16: (a, b) -> (a + b, a - b), then one
// multiply by 1 / sqrt(32)), so the writer, the fa finish, its tail merge, the split merge and the host reference
// (vrot_ref) give the same fp32 bits.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {

inline constexpr int kVRotBlock = 32;                     // dims per rotated block (== kQsaV4Group)
inline constexpr float kVRotNorm = 0.17677669529663687f;  // 1 / sqrt(32)

// x <- H_N x (unnormalised) over N contiguous dims, stages HB = 1 .. N / 2 (2D views: R blocks of 2 HB, halves a | b)
template <int N, int HB = 1>
inline void vrot_fwht(sycl::ext::intel::esimd::simd<float, N> &x) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  if constexpr (HB < N) {
    constexpr int R = N / (2 * HB);
    auto v = x.template bit_cast_view<float, R, 2 * HB>();
    const esimd::simd<float, N / 2> a = v.template select<R, 1, HB, 1>(0, 0);
    const esimd::simd<float, N / 2> b = v.template select<R, 1, HB, 1>(0, HB);
    v.template select<R, 1, HB, 1>(0, 0) = a + b;
    v.template select<R, 1, HB, 1>(0, HB) = a - b;
    vrot_fwht<N, HB * 2>(x);
  }
}

// the host reference: n dims (a multiple of 32), every 32-dim block rotated in place (the device's order)
inline void vrot_ref(float *x, int n) {
  for (int b = 0; b < n; b += kVRotBlock) {
    float *v = x + b;
    for (int hb = 1; hb < kVRotBlock; hb <<= 1)
      for (int i = 0; i < kVRotBlock; ++i)
        if (!(i & hb)) {
          const float a = v[i], c = v[i + hb];
          v[i] = a + c;
          v[i + hb] = a - c;
        }
    for (int i = 0; i < kVRotBlock; ++i) v[i] *= kVRotNorm;
  }
}

// The gated finish of one 32-dim block of a rotated output row: o / l back in the original basis, rounded to bf16,
// times the bf16 sigmoid of the gate (gp: the block's fp32 gate values), stored as bf16 at op. The fa body's finish
// and its tail merge both end here; a new attention body over int8-v4h ends here too.
inline void vrot_finish_gated(sycl::ext::intel::esimd::simd<float, kVRotBlock> x, float l, const float *gp,
                              sycl::ext::oneapi::bfloat16 *op) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int N = kVRotBlock;
  x = x / l;
  vrot_fwht<N>(x);
  const esimd::simd<float, N> a = esimd::simd<bf16, N>(x * kVRotNorm);
  const esimd::simd<float, N> gt = esimd::simd<bf16, N>(esimd::block_load<float, N>(gp));
  const esimd::simd<float, N> sg = esimd::simd<bf16, N>(esimd::simd<float, N>(1.f) / (esimd::simd<float, N>(1.f) + esimd::exp(-gt)));
  esimd::block_store<bf16, N>(op, esimd::simd<bf16, N>(a * sg));
}

}  // namespace xenithium::kernels
