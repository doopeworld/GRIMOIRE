// Xenithium · host reference of the low-rank delta (kernels/gemm/lora_ref.hpp).
#include "xenithium/kernels/gemm/lora_ref.hpp"

#include <cstddef>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

void lora_apply_ref(const uint16_t *a, const uint16_t *b, int rank, int k, int n, const uint16_t *x, int m, float scale, int out_off, int out_ld,
                    float *out) {
  std::vector<float> mid(static_cast<size_t>(rank));
  for (int r = 0; r < m; ++r) {
    for (int j = 0; j < rank; ++j) {
      float sum = 0;
      for (int i = 0; i < k; ++i) sum += bf16_value(a[static_cast<size_t>(j) * k + i]) * bf16_value(x[static_cast<size_t>(r) * k + i]);
      mid[static_cast<size_t>(j)] = bf16_value(bf16_bits(sum));
    }
    for (int c = 0; c < n; ++c) {
      float delta = 0;
      for (int j = 0; j < rank; ++j) delta += mid[static_cast<size_t>(j)] * bf16_value(b[static_cast<size_t>(c) * rank + j]);
      out[static_cast<size_t>(r) * out_ld + out_off + c] += scale * delta;
    }
  }
}

}  // namespace xenithium::kernels
