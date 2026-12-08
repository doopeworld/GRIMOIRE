// Xenithium · host reference of the low-rank delta (kernels/gemm/lora.hpp lora_apply), plain loops in source order:
//   mid[r][j]  = bf16( sum_i A[j][i] x[r][i] )        fp32 sum, rounded to bf16 once (the kernel's one rounding point)
//   out[r][out_off + c] += scale * sum_j mid[r][j] B[c][j]
// The kernel's DPAS bodies sum the same products in tile order, so a gate compares within a small relative bound, not
// bit for bit; an all-zero A or B leaves out bit-identical on both.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

// a [rank][k], b [n][rank], x [m][k]: bf16 bits, row-major. out: fp32 [m][out_ld], out_off + n <= out_ld.
void lora_apply_ref(const uint16_t *a, const uint16_t *b, int rank, int k, int n, const uint16_t *x, int m, float scale, int out_off, int out_ld,
                    float *out);

}  // namespace xenithium::kernels
