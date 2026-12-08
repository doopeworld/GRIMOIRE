// Xenithium · where a LoRA adapter's targets land in the qwen35 runtime (host: no device, no file data read).
// The runtime's matrices are fused and split over the cards; a target's delta W = scale x B A follows its base matrix:
//
//   slot         base matrix (card c)                        A on card c            B on card c        delta lands in
//   q, k, v      rows of q|k|v [qkv_n / C][hidden]           whole [r][hidden]      its output rows    the fp32 q|k|v row, at
//                                                                                   [n / C][r]         the section's offset
//   gate, up     rows of gate|up [2 inter / C][hidden]       whole [r][hidden]      [inter / C][r]     the fp32 gate|up row
//   o, down      columns of o / down [hidden][in / C]        its input columns      whole [hidden][r]  the fp32 partial
//                                                            [r][in / C]
//
// The first two are split by output rows: the card computes its own rows' delta from the whole input. The last is
// split by input columns: each card's (x_c A_c^T) B^T goes into its partial before the two-card sum the layer already
// makes, and the sum of the cards' deltas is the whole delta (linear), so no card sends anything new.
// Supported: self_attn.{q,k,v,o}_proj on the full-attention layers and mlp.{gate,up,down}_proj on every dense MLP.
// Anything else (a Gated DeltaNet projection, a routed expert, a norm) is refused by name.
#pragma once

#include <cstddef>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/adapter.hpp"

namespace xenithium::arch::qwen35 {

enum class LoraSlot { q, k, v, o, gate, up, down };

// One target on one card (every card holds the same shapes; only the slice it reads differs).
struct LoraPlacement {
  int layer = 0;
  LoraSlot slot = LoraSlot::q;
  const model::TensorInfo *a = nullptr, *b = nullptr;  // the adapter's tensors (model::Adapter owns them)
  bool by_rows = true;  // split by output rows (q, k, v, gate, up); false: by input columns (o, down)
  int in = 0, out = 0;  // the base Linear's dimensions
  int k = 0, n = 0;     // a card's A columns and B rows
  int out_off = 0;      // the delta's first column in the card's target row
};

struct LoraPlan {
  int cards = 1;
  int rank = 0;    // the adapter's r
  int rank16 = 0;  // r rounded up to 16: the dense GEMM body takes columns in tiles of 16 (the pad rows / columns are 0)
  float scale = 1.f;
  std::vector<LoraPlacement> at;  // by layer, then slot

  int n_max() const;  // the widest delta on a card (sizes the scratch)
  // Per card: the packed A / B bytes, and the scratch for calls of up to m_max rows (mid fp32 + bf16, the delta).
  size_t weight_bytes() const;
  size_t scratch_bytes(int m_max) const;
  static int scratch_rows(int m_max);  // never under a decode step's largest row shape
};

// Throws std::runtime_error naming the tensor when a target is not one of the slots above, sits on a layer without
// that module, does not match the base Linear's shape, or its slice does not split over the cards in tiles of 16.
LoraPlan lora_plan(const Config &cfg, const model::Adapter &adapter, int cards);

}  // namespace xenithium::arch::qwen35
