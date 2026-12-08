// Xenithium · a PEFT LoRA adapter directory, read on the host: adapter_config.json + adapter_model.safetensors.
// Generic: it knows the PEFT file layout, not any model. An arch maps the targets onto its own matrices (its
// lora_plan) and refuses the ones it cannot place, by name; this class refuses what no arch here can run, naming the
// config key or the tensor.
//
// An adapted Linear W [out][in] gets delta W = scale x B A with A = <module>.lora_A.weight [rank][in] and
// B = <module>.lora_B.weight [out][rank], scale = lora_alpha / r. PEFT names a tensor after the base checkpoint's
// module with "base_model.model." in front: "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight".
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/model/checkpoint.hpp"

namespace xenithium::model {

// One adapted Linear of one decoder layer.
struct LoraTarget {
  int layer = 0;
  std::string module;  // the Linear's path inside its layer, as the base checkpoint names it: "self_attn.q_proj"
  const TensorInfo *a = nullptr;  // [rank][in], F32
  const TensorInfo *b = nullptr;  // [out][rank], F32
};

class Adapter {
 public:
  // Opens and validates `dir`. layers_prefix: the base checkpoint's name of its decoder layers
  // ("model.language_model.layers."). Throws std::runtime_error naming the key or tensor when the adapter is not a
  // plain LoRA (peft_type, DoRA, rsLoRA, bias, modules_to_save, per-module rank / alpha, fan_in_fan_out), a tensor is
  // not a lora_A / lora_B of a decoder layer's module, is not F32, or an A / B pair is incomplete or disagrees with r.
  static Adapter open(const std::string &dir, std::string_view layers_prefix);

  Adapter(Adapter &&) = default;
  Adapter &operator=(Adapter &&) = default;
  Adapter(const Adapter &) = delete;  // (the targets point into this object's tensor list)
  Adapter &operator=(const Adapter &) = delete;

  const std::string &dir() const { return ck_.dir(); }
  const std::string &name() const { return name_; }              // the directory's own name
  const std::string &base_model() const { return base_model_; }  // base_model_name_or_path ("" when absent)
  int rank() const { return rank_; }
  float scale() const { return scale_; }  // lora_alpha / r
  const std::vector<LoraTarget> &targets() const { return targets_; }  // by layer, then module name

  // A target tensor's values as bf16 bits, row-major (the file's F32 rounded to nearest even).
  std::vector<uint16_t> read_bf16(const TensorInfo &t) const;

 private:
  explicit Adapter(Checkpoint ck) : ck_(std::move(ck)) {}

  Checkpoint ck_;
  std::string name_, base_model_;
  int rank_ = 0;
  float scale_ = 1.f;
  std::vector<LoraTarget> targets_;
};

}  // namespace xenithium::model
