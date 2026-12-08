// GRIMOIRE build of the vendored Xenithium kernels: GRIMOIRE's oneDNN is built without the graph API, so Xenithium's
// oneDNN SDPA prompt attention (attention/gqa_sdpa.cpp, its opt-in gqa_attn_sdpa body) is left out; GRIMOIRE never
// selects that body.  A call would be a bug: it throws.
#include "xenithium/kernels/attention/gqa.hpp"
#include <stdexcept>
namespace xenithium::kernels {
void gqa_sdpa_exec(sycl::queue &, int, int, int, int, const sycl::half *, const sycl::half *, const sycl::half *, sycl::half *) {
  throw std::runtime_error("Xenithium gqa_sdpa (oneDNN graph) is not in GRIMOIRE's build");
}
}  // namespace xenithium::kernels
