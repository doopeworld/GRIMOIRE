// GRIMOIRE <-> Xenithium MoE bridge (include/b70/xen_moe.hpp).  Everything numeric is Xenithium's: its checkpoint
// layout (arch/qwen38 experts.cpp pack_expert, ExpertLayout::of), its dense packing (load/dense_store.cpp: the router
// with the shared-expert gate appended as row E, bf16; the shared gate|up and down int8 per row, clips 1), its TP
// expert split (moe_tp_layout / moe_split_tp), its scratch sizes (arch/qwen38 model.cpp) and its kernels
// (moe_decode, moe_rows with the cold-expert staging at its default cap 128).  GRIMOIRE supplies the IPC mailboxes,
// the hot set (its hits file) and fp32 <-> bf16 at the edges.
#include "b70/xen_moe.hpp"

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/placement.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

namespace b70::xen {
namespace k = xenithium::kernels;
namespace xm = xenithium::model;
using bf16 = sycl::ext::oneapi::bfloat16;

class GrimXenToBf16;
class GrimXenToF32;

namespace {

// arch/qwen38 experts.cpp ExpertLayout::of
struct FullLayout {
    size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0, bytes = 0;
    static FullLayout of(int hidden, int inter) {
        FullLayout l;
        const size_t H = size_t(hidden), I = size_t(inter);
        l.gu_codes = 0;
        l.dn_codes = l.gu_codes + H * 2 * I / 2;
        l.gu_scales = l.dn_codes + I * H / 2;
        l.dn_scales = l.gu_scales + H / k::kW4Group * 2 * I * 2;
        l.bytes = l.dn_scales + I / k::kW4Group * H * 2;
        if (l.dn_codes % 4096 || l.gu_scales % 512) throw std::runtime_error("expert layout: sections not aligned for these dims");
        return l;
    }
    k::MoeBlobLayout blob() const { return k::MoeBlobLayout{gu_codes, dn_codes, gu_scales, dn_scales}; }
};

class Reader {
public:
    explicit Reader(const std::string& dir) : ck(xm::Checkpoint::open(dir, false)) {
        for (const auto& s : ck.shards()) {
            const int fd = ::open(s.path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("cannot open " + s.path);
            fds.push_back(fd);
        }
    }
    ~Reader() { for (int fd : fds) ::close(fd); }
    const xm::TensorInfo& at(const std::string& n) const { return ck.at(n); }
    void read(const xm::TensorInfo& t, void* dst) const {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t left = size_t(t.bytes); off_t off = off_t(t.offset);
        while (left) {
            const ssize_t r = ::pread(fds[t.shard], p, left, off);
            if (r <= 0) throw std::runtime_error("read failed: " + t.name);
            p += r; left -= size_t(r); off += r;
        }
    }
    std::vector<uint8_t> get(const std::string& n) const {
        const auto& t = at(n);
        std::vector<uint8_t> v(size_t(t.bytes));
        read(t, v.data());
        return v;
    }
private:
    xm::Checkpoint ck;
    std::vector<int> fds;
};

struct XUpd { const uint8_t* ptr; uint32_t idx; uint32_t flag; };

class MoeImpl final : public Moe {
public:
    MoeImpl(sycl::queue& q, const MoeSpec& sp) : spec(sp), rd(sp.ckpt) {
        shape = k::MoeShape{sp.hidden, sp.inter, sp.experts, sp.topk, sp.shared_inter, sp.cards, sp.card};
        shape.tp = true;
        full = FullLayout::of(sp.hidden, sp.inter);
        tp_lay = k::moe_tp_layout(sp.hidden, sp.inter, sp.cards, &tp_stride);
        const size_t per_layer = size_t(sp.experts) * tp_stride;
        nv = int(std::min<size_t>(size_t(sp.experts), sp.moe_layers ? sp.vram_budget / (per_layer / size_t(sp.experts) * size_t(sp.moe_layers)) : 0));
        hits.assign(size_t(sp.moe_layers) * sp.experts, 0);
        if (!sp.hits.empty())
            if (FILE* f = std::fopen(sp.hits.c_str(), "rb")) {
                if (std::fread(hits.data(), sizeof(uint64_t), hits.size(), f) != hits.size()) std::fill(hits.begin(), hits.end(), 0);
                std::fclose(f);
            }
        router_n = (sp.experts + 1 + 15) / 16 * 16;
        W.resize(size_t(sp.moe_layers));
        tab = dev<const uint8_t*>(q, size_t(sp.moe_layers) * sp.experts);
        cold = dev<uint8_t>(q, size_t(sp.moe_layers) * sp.experts);
        tab_h.assign(size_t(sp.moe_layers) * sp.experts, nullptr);
        cold_h.assign(size_t(sp.moe_layers) * sp.experts, 0);
        // decode scratch (arch/qwen38 model.cpp: R8 rows)
        const size_t R8 = size_t(k::kMoeRows), H = size_t(sp.hidden);
        sc.logits = dev<float>(q, R8 * size_t(router_n));
        sc.route = dev<k::MoeRoute>(q, size_t(sp.moe_layers));
        sc.h = dev<bf16>(q, k::moe_h_elems(shape));
        sc.partial = dev<float>(q, k::moe_partial_elems(shape));
        sc.xr = dev<bf16>(q, R8 * H);
        xb = dev<bf16>(q, size_t(std::max(sp.rows_max, int(R8))) * H);
        yb = dev<bf16>(q, size_t(std::max(sp.rows_max, int(R8))) * H);
        err_word = dev<uint32_t>(q, 16);
        // prompt scratch (model.cpp, W4A16: no xq / hq)
        const int R = sp.rows_max;
        const auto z = k::moe_rows_sizes(shape, R, router_n);
        mr.logits = dev<float>(q, z.logits);
        mr.ids = dev<int32_t>(q, z.ids);
        mr.topw = dev<float>(q, z.ids);
        mr.sg = dev<float>(q, z.sg);
        mr.slot = dev<int32_t>(q, z.ids);
        mr.row = dev<int32_t>(q, z.row);
        mr.seg = dev<int32_t>(q, z.seg);
        mr.seg_n = dev<int32_t>(q, 16);
        mr.blk = dev<int32_t>(q, z.blk);
        mr.blk_n = dev<int32_t>(q, 16);
        mr.h = dev<bf16>(q, z.h);
        mr.y = dev<bf16>(q, z.y);
        mr.sgu = dev<float>(q, z.sgu);
        mr.sh = dev<bf16>(q, z.sh);
        mr.sy = dev<float>(q, z.sy);
        mr.xr = dev<bf16>(q, z.xr);
        // pf_stage_alloc at Xenithium's default cap (prefill_cold_stage = 128)
        mr.stage_cap = 128;
        mr.stage_stride = tp_stride;
        mr.stage = dev<uint8_t>(q, tp_stride * size_t(mr.stage_cap));
        mr.tab2 = dev<const uint8_t*>(q, size_t(sp.experts));
        mr.stage_list = dev<int32_t>(q, size_t(mr.stage_cap + 1));
        // the exchange: every read of a decode step counted per (layer, expert) on this card (MoeScratch::hits)
        if (sp.exchange) {
            dhits = dev<uint32_t>(q, size_t(sp.moe_layers) * sp.experts);
            for (int i = 0; i < sp.exchange_spares; ++i) spare.push_back(dev<uint8_t>(q, tp_stride));
            upd = sycl::malloc_host<XUpd>(size_t(2) * sp.exchange_spares, q);
            if (!upd) throw std::runtime_error("pinned host allocation failed");
            cq = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), sycl::property::queue::in_order());
        }
        q.wait();
    }
    ~MoeImpl() override {}

    size_t wire_words() const override { return spec.cards > 1 ? k::moe_wire_words(shape) : 0; }
    size_t rows_wire_words() const override { return spec.cards > 1 ? k::moe_rows_wire_words(shape, spec.rows_max) : 0; }

    bool set_wires(sycl::queue& q, uint32_t* inbox, uint32_t* peer, uint32_t* rinbox, uint32_t* rpeer, std::string& err) override {
        if (spec.cards < 2) return true;
        if (!inbox || !peer || !rinbox || !rpeer) { err = "Xenithium MoE: no card-to-card mailbox"; return false; }
        wire.inbox = inbox; wire.peer_inbox = peer; wire.error = err_word;
        rwire.inbox = rinbox; rwire.peer_inbox = rpeer; rwire.error = err_word; rwire.rows_max = spec.rows_max;
        k::moe_wire_init(q, shape, inbox).wait();
        k::moe_rows_wire_init(q, shape, spec.rows_max, rinbox).wait();
        return true;
    }

    bool load_layer(sycl::queue& q, int l, std::string& err) override {
        try {
            load(q, l);
        } catch (const std::exception& e) {
            err = "Xenithium MoE layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        return true;
    }

    int decode_rows() const override { return k::kStepRows32; }

    bool run(sycl::queue& q, int l, int rows, const float* x, float* out, std::string& err) override {
        if (rows <= 0) return true;
        const int H = spec.hidden;
        k::MoeWeights w = W[size_t(l)];
        w.blobs = tab + size_t(l) * spec.experts;
        if (rows <= decode_rows()) {
            to_bf16(q, x, xb, size_t(rows) * H);
            k::MoeScratch s = sc;
            s.route = sc.route + l;
            if (dhits) s.hits = dhits + size_t(l) * spec.experts;
            k::moe_decode(q, shape, rows, xb, w, s, spec.cards > 1 ? &wire : nullptr, l & 1, yb);
            to_f32(q, yb, out, size_t(rows) * H);
            return true;
        }
        w.cold = cold + size_t(l) * spec.experts;
        for (int r0 = 0; r0 < rows; r0 += spec.rows_max) {
            const int m = std::min(spec.rows_max, rows - r0);
            to_bf16(q, x + size_t(r0) * H, xb, size_t(m) * H);
            k::moe_rows(q, shape, m, xb, w, mr, spec.cards > 1 ? &rwire : nullptr, rparity, yb, false);
            rparity ^= 1;
            to_f32(q, yb, out + size_t(r0) * H, size_t(m) * H);
        }
        (void)err;
        return true;
    }

    // arch/qwen38 model.cpp exchange_setup, on the first tick (every layer loaded); the hot set as loaded, the hits
    // file's counts as the prior
    void exchange_setup(sycl::queue& q) {
        x_ready = true;
        if (!spec.exchange || !dhits || nv >= spec.experts || spare.empty()) return;
        const int Lc = spec.moe_layers, E = spec.experts;
        std::vector<uint8_t> hot(size_t(Lc) * E);
        for (size_t i = 0; i < hot.size(); ++i) hot[i] = cold_h[i] ? 0 : 1;
        std::vector<double> prior(hits.begin(), hits.end());
        xenithium::model::PlacementOptions po;
        po.budget = spec.exchange_budget;
        po.max_swaps = int(spare.size());
        po.decay = spec.exchange_decay;
        bool any = false;
        for (double v : prior) if (v > 0) { any = true; break; }
        xpl = std::make_unique<xenithium::model::Placement>(Lc, E, std::move(hot), any ? &prior : nullptr, po);
        x_seen.assign(size_t(Lc) * E, 0u);
        q.memcpy(x_seen.data(), dhits, x_seen.size() * 4).wait();
        x_on = true;
    }
    void apply(sycl::queue& q, const XUpd* u, int n) {
        if (n <= 0) return;
        const uint8_t** t = tab;
        uint8_t* cf = cold;
        x_apply_ev = q.parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
            const XUpd x = u[i];
            t[x.idx] = x.ptr;
            cf[x.idx] = uint8_t(x.flag);
        });
    }
    bool copies_done() const {
        return x_copy_ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    }
    // arch/qwen38 model.cpp exchange_tick (one card's half; the cards count the same reads and decide alike, but
    // each card's table is its own, so nothing has to agree)
    void tick(sycl::queue& q) override {
        if (!x_ready) exchange_setup(q);
        if (!x_on) return;
        const auto t0 = std::chrono::steady_clock::now();
        ++x_step;
        const int E = spec.experts;
        const size_t S = tp_stride, spares = size_t(spec.exchange_spares);
        if (x_stage == 0) {
            if (x_step % std::max(1, spec.exchange_period) != 0) return;
            std::vector<uint32_t> now(x_seen.size());
            q.memcpy(now.data(), dhits, now.size() * 4).wait();
            std::vector<double> delta(now.size());
            for (size_t i = 0; i < now.size(); ++i) delta[i] = double(now[i] - x_seen[i]);   // uint32 wrap-safe
            xpl->add_counts(delta);
            x_seen = std::move(now);
            auto sw = xpl->round(nullptr);
            while (sw.size() > spare.size()) xpl->undo(sw.back()), sw.pop_back();
            if (!sw.empty()) {
                xr.clear();
                for (const auto& w : sw) {
                    XSwap x{w.layer, w.hot, w.cold, nullptr, nullptr, nullptr};
                    x.spare = spare.back();
                    spare.pop_back();
                    x.host = const_cast<uint8_t*>(tab_h[size_t(w.layer) * E + size_t(w.cold)]);
                    x.vram = const_cast<uint8_t*>(tab_h[size_t(w.layer) * E + size_t(w.hot)]);
                    x_copy_ev = cq->memcpy(x.spare, x.host, S, x_apply_ev);   // a spare is free once its old entry moved
                    xr.push_back(x);
                }
                x_stage = 1;
            }
        } else if (x_stage == 1) {
            if (!copies_done()) { ++x_deferred; return; }
            // the cold experts enter: their entries to the spares
            int m = 0;
            for (const XSwap& x : xr) {
                const size_t e = size_t(x.layer) * E + size_t(x.cold);
                upd[m++] = {x.spare, uint32_t(e), 0u};
                tab_h[e] = x.spare; cold_h[e] = 0;
            }
            apply(q, upd, m);
            // the hot experts leave: their blobs to the host slots the cold ones left (after the entries moved)
            for (const XSwap& x : xr) x_copy_ev = cq->memcpy(x.host, x.vram, S, x_apply_ev);
            x_stage = 2;
        } else {
            if (!copies_done()) { ++x_deferred; return; }
            // the hot experts' entries to their host slots, their VRAM slots to the spares
            XUpd* u = upd + spares;
            int m = 0;
            for (const XSwap& x : xr) {
                const size_t e = size_t(x.layer) * E + size_t(x.hot);
                u[m++] = {x.host, uint32_t(e), 1u};
                tab_h[e] = x.host; cold_h[e] = 1;
                spare.push_back(x.vram);
            }
            apply(q, u, m);
            ++x_rounds;
            if (x_rounds % 64 == 0) print_exchange();
            x_swaps += int64_t(xr.size());
            xr.clear();
            x_stage = 0;
        }
        x_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void print_exchange() const override {
        if (!x_on) { std::printf("  Xenithium expert exchange: off\n"); return; }
        std::printf("  Xenithium expert exchange: %lld experts moved in %lld rounds (%lld put off), %.1f ms of host time\n",
                    (long long)x_swaps, (long long)x_rounds, (long long)x_deferred, x_host_ms);
    }

    void print_summary() const override {
        const double gb = 1.0 / 1073741824.0;
        std::printf("  Xenithium MoE: %d layers, experts split over %d card(s) (%.2f MB a card), %d/layer in VRAM (%.1f GB), "
                    "%d/layer in pinned RAM (%.1f GB)%s\n",
                    spec.moe_layers, spec.cards, tp_stride / 1048576.0, nv, double(nv) * tp_stride * spec.moe_layers * gb,
                    spec.experts - nv, double(spec.experts - nv) * tp_stride * spec.moe_layers * gb,
                    spec.hits.empty() ? " (no hits file: the first experts are hot)" : "");
    }
    size_t vram_bytes() const override { return size_t(nv) * tp_stride * size_t(spec.moe_layers); }
    uint32_t error_word(sycl::queue& q) override {
        uint32_t v = 0;
        q.memcpy(&v, err_word, sizeof v).wait();
        return v;
    }

private:
    template <class T> T* dev(sycl::queue& q, size_t n) {
        n = std::max<size_t>(n, 1);
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("Xenithium MoE: device allocation failed");
        q.memset(p, 0, n * sizeof(T));
        return p;
    }
    static void to_bf16(sycl::queue& q, const float* s, bf16* d, size_t n) {
        q.parallel_for<GrimXenToBf16>(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = bf16(s[i]); });
    }
    static void to_f32(sycl::queue& q, const bf16* s, float* d, size_t n) {
        q.parallel_for<GrimXenToF32>(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = float(s[i]); });
    }
    std::string L(int layer, const std::string& rest) const {
        return spec.prefix + "layers." + std::to_string(layer) + ".mlp." + rest;
    }

    // Upload a packed dense matrix: bf16 (scale null) or int8 + per-row fp32 scales
    k::DenseWeights upload_dense(sycl::queue& q, const std::vector<uint16_t>& w, int n, int kk, bool i8) {
        const int np = (n + 15) / 16 * 16;
        std::vector<uint16_t> src(size_t(np) * kk, 0);
        std::memcpy(src.data(), w.data(), size_t(n) * kk * 2);
        k::DenseWeights d;
        d.n = np; d.k = kk;
        if (!i8) {
            std::vector<uint16_t> pk(k::dense_packed_elems(np, kk));
            k::pack_dense_bf16(src.data(), np, kk, pk.data());
            auto* p = dev<uint16_t>(q, pk.size());
            q.memcpy(p, pk.data(), pk.size() * 2).wait();
            d.w = p; d.kind = k::DenseKind::bf16;
        } else {
            std::vector<int8_t> codes(size_t(np) * kk, 0);
            std::vector<float> scl(size_t(np), 1.0f);
            k::quantize_i8_rows(src.data(), n, kk, codes.data(), scl.data(), 1);
            std::vector<int8_t> pk(k::dense_packed_elems(np, kk));
            k::pack_dense_i8(codes.data(), np, kk, pk.data());
            auto* p = dev<int8_t>(q, pk.size());
            auto* s = dev<float>(q, size_t(np));
            q.memcpy(p, pk.data(), pk.size()).wait();
            q.memcpy(s, scl.data(), scl.size() * 4).wait();
            d.w = p; d.scale = s; d.kind = k::DenseKind::i8;
        }
        return d;
    }
    static std::vector<uint16_t> as16(const std::vector<uint8_t>& b) {
        std::vector<uint16_t> v(b.size() / 2);
        std::memcpy(v.data(), b.data(), v.size() * 2);
        return v;
    }

    // arch/qwen38 experts.cpp pack_expert, then moe_split_tp to this card's blob
    void pack_one(int layer, int e, std::vector<uint8_t>& buf, std::vector<uint8_t>& fullb, uint8_t* out) const {
        const int H = spec.hidden, I = spec.inter;
        const std::string base = L(layer, "experts." + std::to_string(e) + ".");
        auto T = [&](const char* proj, const char* part) -> const xm::TensorInfo& {
            return rd.at(base + proj + "." + part);
        };
        auto get = [&](const xm::TensorInfo& t, size_t at) { rd.read(t, buf.data() + at); return buf.data() + at; };
        size_t at = 0;
        const uint8_t* ptr[9];
        const xm::TensorInfo* ti[9];
        int n = 0;
        for (const char* proj : {"gate_proj", "up_proj", "down_proj"})
            for (const char* part : {"qweight", "qzeros", "scales"}) {
                ti[n] = &T(proj, part);
                at = (at + 63) / 64 * 64 + ti[n]->bytes;
                ++n;
            }
        if (buf.size() < at + 64) buf.resize(at + 64);
        at = 0;
        for (int i = 0; i < 9; ++i) { at = (at + 63) / 64 * 64; ptr[i] = get(*ti[i], at); at += ti[i]->bytes; }
        for (int i : {1, 4, 7}) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(ptr[i]);
            for (size_t j = 0; j < ti[i]->bytes / 4; ++j)
                if (w[j] != k::kW4ZeroWord) throw std::runtime_error(ti[i]->name + ": qzeros not symmetric");
        }
        fullb.assign(full.bytes, 0);
        uint8_t* o = fullb.data();
        k::pack_w4_gptq_cat_s4(reinterpret_cast<const uint32_t*>(ptr[0]), reinterpret_cast<const uint32_t*>(ptr[3]), I, 2 * I, H,
                               o + full.gu_codes);
        k::pack_w4_gptq(reinterpret_cast<const uint32_t*>(ptr[6]), H, I, o + full.dn_codes);
        const size_t row = size_t(I) * 2;
        for (int g = 0; g < H / k::kW4Group; ++g) {
            std::memcpy(o + full.gu_scales + g * 2 * row, ptr[2] + g * row, row);
            std::memcpy(o + full.gu_scales + g * 2 * row + row, ptr[5] + g * row, row);
        }
        std::memcpy(o + full.dn_scales, ptr[8], ti[8]->bytes);
        std::memset(out, 0, tp_stride);
        k::moe_split_tp(full.blob(), H, I, spec.cards, spec.card, o, tp_lay, out);
    }

    void load(sycl::queue& q, int l) {
        const int H = spec.hidden, E = spec.experts, S = spec.shared_inter;
        // the layer's index in the checkpoint = GRIMOIRE's layer of moe index l (every Flash-Next layer is MoE)
        const int layer = l;
        // router | shared gate (bf16), shared gate | up and down (int8)
        {
            std::vector<uint16_t> r = as16(rd.get(L(layer, "gate.weight")));
            const std::vector<uint16_t> g = as16(rd.get(L(layer, "shared_expert_gate.weight")));
            if (int(r.size()) != E * H || int(g.size()) != H) throw std::runtime_error("router shape");
            r.insert(r.end(), g.begin(), g.end());
            k::MoeWeights& w = W[size_t(l)];
            w.router = k::streamed(upload_dense(q, r, E + 1, H, false));
            std::vector<uint16_t> gu = as16(rd.get(L(layer, "shared_expert.gate_proj.weight")));
            const std::vector<uint16_t> up = as16(rd.get(L(layer, "shared_expert.up_proj.weight")));
            gu.insert(gu.end(), up.begin(), up.end());
            w.shared_gu = upload_dense(q, gu, 2 * S, H, true);
            w.shared_down = upload_dense(q, as16(rd.get(L(layer, "shared_expert.down_proj.weight"))), H, S, true);
            w.blob = tp_lay;
            if (w.router.n != router_n) throw std::runtime_error("router padding");
        }
        // hot set: the nv most-hit experts (GRIMOIRE's hits file), else the first nv
        std::vector<int> order(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) order[size_t(e)] = e;
        const uint64_t* hl = hits.data() + size_t(l) * E;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hl[a] > hl[b]; });
        std::vector<int> slot(static_cast<size_t>(E), -1);
        std::vector<char> hot(static_cast<size_t>(E), 0);
        for (int i = 0; i < nv; ++i) hot[size_t(order[size_t(i)])] = 1;
        int hi = 0, ci = 0;
        for (int e = 0; e < E; ++e) slot[size_t(e)] = hot[size_t(e)] ? hi++ : ci++;
        uint8_t* vpool = nv ? dev<uint8_t>(q, size_t(nv) * tp_stride) : nullptr;
        uint8_t* hpool = nullptr;
        if (E - nv > 0) {
            hpool = sycl::malloc_host<uint8_t>(size_t(E - nv) * tp_stride, q);
            if (!hpool) throw std::runtime_error("pinned host allocation failed");
        }
        std::vector<uint8_t> stage(size_t(nv) * tp_stride);
        std::atomic<int> next{0};
        std::atomic<bool> bad{false};
        std::string why;
        std::mutex wm;
        auto work = [&] {
            std::vector<uint8_t> buf, fullb;
            for (;;) {
                const int e = next++;
                if (e >= E || bad) return;
                uint8_t* out = hot[size_t(e)] ? stage.data() + size_t(slot[size_t(e)]) * tp_stride
                                              : hpool + size_t(slot[size_t(e)]) * tp_stride;
                try { pack_one(layer, e, buf, fullb, out); }
                catch (const std::exception& ex) { std::lock_guard<std::mutex> g(wm); why = ex.what(); bad = true; return; }
            }
        };
        std::vector<std::thread> th;
        for (int t = 0; t < std::max(1, spec.threads); ++t) th.emplace_back(work);
        for (auto& t : th) t.join();
        if (bad) throw std::runtime_error(why);
        if (nv) q.memcpy(vpool, stage.data(), stage.size()).wait();
        for (int e = 0; e < E; ++e) {
            const size_t i = size_t(l) * E + size_t(e);
            tab_h[i] = hot[size_t(e)] ? vpool + size_t(slot[size_t(e)]) * tp_stride : hpool + size_t(slot[size_t(e)]) * tp_stride;
            cold_h[i] = hot[size_t(e)] ? 0 : 1;
        }
        q.memcpy(tab + size_t(l) * E, tab_h.data() + size_t(l) * E, size_t(E) * sizeof(const uint8_t*)).wait();
        q.memcpy(cold + size_t(l) * E, cold_h.data() + size_t(l) * E, size_t(E)).wait();
    }

    MoeSpec spec;
    Reader rd;
    k::MoeShape shape{};
    FullLayout full;
    k::MoeBlobLayout tp_lay{};
    size_t tp_stride = 0;
    int nv = 0, router_n = 0, rparity = 0;
    std::vector<uint64_t> hits;
    std::vector<k::MoeWeights> W;
    const uint8_t** tab = nullptr;
    uint8_t* cold = nullptr;
    std::vector<const uint8_t*> tab_h;
    std::vector<uint8_t> cold_h;
    k::MoeScratch sc{};
    k::MoeRowsScratch mr{};
    k::MoeWire wire{};
    k::MoeRowsWire rwire{};
    bf16* xb = nullptr;
    bf16* yb = nullptr;
    uint32_t* err_word = nullptr;
    // the exchange
    struct XSwap { int layer, hot, cold; uint8_t* spare; uint8_t* host; uint8_t* vram; };
    uint32_t* dhits = nullptr;
    std::vector<uint8_t*> spare;
    XUpd* upd = nullptr;
    std::unique_ptr<sycl::queue> cq;
    std::unique_ptr<xenithium::model::Placement> xpl;
    std::vector<uint32_t> x_seen;
    std::vector<XSwap> xr;
    sycl::event x_copy_ev, x_apply_ev;
    bool x_ready = false, x_on = false;
    int x_stage = 0;
    int64_t x_step = 0, x_rounds = 0, x_swaps = 0, x_deferred = 0;
    double x_host_ms = 0.0;
};

}  // namespace

Moe* create_moe(sycl::queue& q, const MoeSpec& spec, std::string& err) {
    try {
        return new MoeImpl(q, spec);
    } catch (const std::exception& e) {
        err = std::string("Xenithium MoE: ") + e.what();
        return nullptr;
    }
}

}  // namespace b70::xen
