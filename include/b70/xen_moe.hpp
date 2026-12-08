// GRIMOIRE <-> Xenithium MoE (Qwen3.8-Flash-Next): the routed experts, the router and the shared expert run on
// Xenithium's own kernels (third_party/xenithium, Xenithium ab8e45b, Apache-2.0), from Xenithium's own W4A16
// AutoRound checkpoint, with its expert layout: every expert's intermediate split over the cards (MoeShape::tp),
// a per-card pointer table (hot experts in VRAM, cold ones in pinned host memory read in place), its card-to-card
// combine (MoeWire / MoeRowsWire through GRIMOIRE's PeerMailbox IPC inboxes).  Built into bin/libgrimoire_xen.so
// (tools/build_xen_kernels.sh); this header carries no Xenithium type.
//
// x and out are GRIMOIRE's fp32 rows; out is the whole MoE output (every card's sum), so no all-reduce follows.
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <string>

namespace b70::xen {

struct MoeSpec {
    int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
    int moe_layers = 0;            // MoE layers of the model, in order (GRIMOIRE's moe index)
    int cards = 1, card = 0;       // TP world / rank
    int rows_max = 8192;           // the most rows a prompt call hands in (moe_rows scratch and mailbox)
    size_t vram_budget = 0;        // bytes of this card's VRAM for hot expert blobs
    std::string ckpt;              // Xenithium's W4A16 checkpoint directory
    std::string prefix = "model.language_model.";
    std::string hits;              // optional GRIMOIRE_EXPERT_HITS file ([moe layer][expert] uint64): the hot set
    int threads = 8;               // host threads packing the experts
    // the expert exchange (Xenithium's defaults: 32 spares, a round every 4 decode steps, 16 a layer, decay 0.98)
    bool exchange = true;
    int exchange_spares = 32, exchange_period = 4, exchange_budget = 16;
    double exchange_decay = 0.98;
};

class Moe {
public:
    virtual ~Moe() = default;
    // the mailbox words this card's two inboxes need (decode, prompt); 0 = one card
    virtual size_t wire_words() const = 0;
    virtual size_t rows_wire_words() const = 0;
    // inboxes on this card and the peer's (imported), initialised here; error: device word(s)
    virtual bool set_wires(sycl::queue& q, uint32_t* inbox, uint32_t* peer, uint32_t* rows_inbox, uint32_t* rows_peer,
                           std::string& err) = 0;
    // read, pack and place one MoE layer (moe index l); call for l = 0, 1, ... in order
    virtual bool load_layer(sycl::queue& q, int l, std::string& err) = 0;
    // rows <= decode_rows(): moe_decode (one step); more: moe_rows (in pieces of rows_max)
    virtual int decode_rows() const = 0;
    virtual bool run(sycl::queue& q, int l, int rows, const float* x, float* out, std::string& err) = 0;
    virtual void print_summary() const = 0;
    virtual size_t vram_bytes() const = 0;
    virtual uint32_t error_word(sycl::queue& q) = 0;   // != 0: a mailbox wait timed out
    // Xenithium's expert exchange (arch/qwen38 model.cpp exchange_tick): call once per decode / verify step
    virtual void tick(sycl::queue& q) = 0;
    virtual void print_exchange() const = 0;
};

// nullptr + err on failure
Moe* create_moe(sycl::queue& q, const MoeSpec& spec, std::string& err);

}  // namespace b70::xen
