// Xenithium · the MoE kernels' bf16 widen of int4 codes on 32-bit lanes, from either stored order of a W4 block.
// The expert gate|up codes are stored in the s4 operand order (pack.hpp w4_blocks_to_s4: the W4A8 bodies load them as
// the s8 x s4 DPAS operand as they are), the down codes in pack_w4_gptq's nibble order. The W4A16 bodies widen both
// here; a bf16 call's 128 bytes are the same in both orders, only the byte of each (pair row, lane) moves.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"

namespace xenithium::kernels::w4 {

enum class CodeOrder {
  nibble,  // pack_w4_gptq: pair row p, lane l at byte p * 16 + l; nibbles q
  s4,      // w4_blocks_to_s4: at byte (p / 4) * 64 + l * 4 + p % 4 inside a bf16 call; nibbles q ^ 8
};

// Pair row p (0..7: k 2p, 2p + 1 of the call) of one bf16 call's 128 bytes, a byte per lane in 32-bit lanes.
template <CodeOrder kOrder>
inline esimd::simd<uint32_t, kW4Width> pair_row(esimd::simd<uint8_t, kCallBytes> bytes, int p) SYCL_ESIMD_FUNCTION {
  if constexpr (kOrder == CodeOrder::s4) return bytes.template select<kW4Width, 4>((p / 4) * 64 + p % 4);
  else return bytes.template select<kW4Width, 1>(p * kW4Width);
}

// widen: one DPAS call's 128 code bytes -> the bf16 VNNI B operand (256 values; dword i = pair row i / 16's lane i % 16:
// its low / high nibble, an adjacent k pair of one column). It is most of the W4A16 bodies' instructions, so it runs on
// 32-bit lanes with bfn instead of int -> float -> bf16 conversions and the strided moves of the odd halves, in 16-lane
// pieces (a whole call's 32-bit temporaries would hold 8 GRF each):
//  BIAS false: q - 8, exact. f32 bits 0x4B000000 | q are 2^23 + q, so minus 2^23 + 8 leaves q - 8 (the high nibble,
//              read as 16 q, takes one mad by 1/16). A small integer's bf16 bits are its f32 bits >> 16, so the two
//              halves join by shift and bfn. The same values as w4::call_codes, hence the same bits. The s4 order's
//              nibbles are q ^ 8: the nibble mask's bfn flips that bit back in the same instruction
//              (((u ^ z) & mask) | (z & ~mask), z = 2^23's bits | the flip).
//  BIAS true:  128 + q: the bf16 bits 0x4300 | q, a whole dword by or, shl and one bfn. The -8 leaves the operand: the
//              chain starts from -136 x the row's sum of A over the chain's k (MoeShape:w4_bias). The s4 order takes
//              one XOR more (both nibbles back to q).
template <bool BIAS, CodeOrder kOrder = CodeOrder::nibble>
inline esimd::simd<bf16, 2 * kCallBytes> widen_call(esimd::simd<uint8_t, kCallBytes> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  constexpr int N = kCallBytes;
  constexpr bool kS4 = kOrder == CodeOrder::s4;
  constexpr uint32_t kTwo23 = 0x4B000000u;  // f32 2^23: its mantissa holds a small integer exactly
  constexpr uint32_t kLoFlip = kS4 ? 0x08u : 0u, kHiFlip = kS4 ? 0x80u : 0u;
  esimd::simd<uint32_t, N> d;
#pragma unroll
  for (int p = 0; p < N / kW4Width; ++p) {
    esimd::simd<uint32_t, kW4Width> u = pair_row<kOrder>(bytes, p);
    if constexpr (!BIAS) {
      constexpr auto kMaskFlip = ((bfn_t::x ^ bfn_t::z) & bfn_t::y) | (bfn_t::z & ~bfn_t::y);
      esimd::simd<uint32_t, kW4Width> lb = esimd::bfn<kMaskFlip>(u, esimd::simd<uint32_t, kW4Width>(0x0Fu), esimd::simd<uint32_t, kW4Width>(kTwo23 | kLoFlip));
      esimd::simd<uint32_t, kW4Width> hb = esimd::bfn<kMaskFlip>(u, esimd::simd<uint32_t, kW4Width>(0xF0u), esimd::simd<uint32_t, kW4Width>(kTwo23 | kHiFlip));
      esimd::simd<float, kW4Width> lo = lb.template bit_cast_view<float>() - 8388616.f;  // 2^23 + 8
      esimd::simd<float, kW4Width> hi = hb.template bit_cast_view<float>() * 0.0625f - 524296.f;  // (2^23 + 16 q) / 16 - (2^19 + 8)
      const esimd::simd<uint32_t, kW4Width> lo16 = lo.template bit_cast_view<uint32_t>() >> 16;
      d.template select<kW4Width, 1>(p * kW4Width) =
          esimd::bfn<(bfn_t::x & bfn_t::z) | bfn_t::y>(hi.template bit_cast_view<uint32_t>().read(), lo16, esimd::simd<uint32_t, kW4Width>(0xFFFF0000u));
    } else {
      if constexpr (kS4) u ^= kW4S4Flip;
      // ((u | K) & M) | ((u << 12) & ~M): the low nibble at bits 0-3, the high one at 16-19, K = two bf16 128.0
      d.template select<kW4Width, 1>(p * kW4Width) = esimd::bfn<(bfn_t::x & bfn_t::z) | (bfn_t::y & ~bfn_t::z)>(
          esimd::simd<uint32_t, kW4Width>(u | 0x43004300u), esimd::simd<uint32_t, kW4Width>(u << 12), esimd::simd<uint32_t, kW4Width>(0xFFF0FF0Fu));
    }
  }
  return d.template bit_cast_view<bf16>();
}

// Call j's B operand of an s4-ordered block (q - 8 as bf16, VNNI): w4::call_codes' values.
inline esimd::simd<bf16, 2 * kCallBytes> s4_call_codes(esimd::simd<uint8_t, kW4BlockBytes> raw, int j) SYCL_ESIMD_FUNCTION {
  return widen_call<false, CodeOrder::s4>(raw.template select<kCallBytes, 1>(j * kCallBytes));
}

// w4::group_dot on an s4-ordered block: the same operands and DPAS order, hence the same bits.
template <int M>
inline esimd::simd<float, M * kW4Width> s4_group_dot(esimd::simd<uint8_t, kW4BlockBytes> raw, esimd::simd<bf16, M * kW4Group> a_group)
    SYCL_ESIMD_FUNCTION {
  esimd::simd<float, M * kW4Width> gsum(0.f);
#pragma unroll
  for (int j = 0; j < kCalls; ++j) {
    const esimd::simd<bf16, 2 * kCallBytes> b = s4_call_codes(raw, j);
    esimd::simd<bf16, M * kKPerCall> a_tile;
#pragma unroll
    for (int row = 0; row < M; ++row) a_tile.template select<kKPerCall, 1>(row * kKPerCall) = a_group.template select<kKPerCall, 1>(row * kW4Group + j * kKPerCall);
    gsum = xmx::dpas<8, M, float, float, bf16, bf16>(gsum, b, a_tile);
  }
  return gsum;
}

}  // namespace xenithium::kernels::w4
