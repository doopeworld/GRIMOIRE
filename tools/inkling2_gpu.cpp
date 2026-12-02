// SPDX-License-Identifier: GPL-3.0-or-later
// Native Inkling 2 Mini text inference on Intel GPUs (B70 / B60): one sequence, greedy.
// Op-by-op port of src/inkling2_text_ref.cpp (same BF16 rounding points).
//
//   inkling2_gpu MODEL_DIR check IDS_FILE CONTEXT NEW_TOKENS [REF_LAST_LOGITS_F32|-] [CHUNK]
//   inkling2_gpu MODEL_DIR bench IDS_FILE CONTEXT PP_LIST TG [CHUNK]
//
// One visit loop runs M rows: M = 1 is the decode step (recorded once as a SYCL graph and
// replayed), M > 1 a prompt chunk (Grimoire's XMX/oneDNN GEMM for the dense weights, experts
// grouped by rows through inkling2::launch_expert_ffn, a batched attention kernel).
// Weights stay in their checkpoint formats: BF16 dense, NVFP4 / MXFP8 experts.
#include "b70/inkling2.hpp"
#include "b70/formats.hpp"
#include "b70/weights.hpp"
#include "b70/imatrix.hpp"
#include "b70/json.hpp"
#include "kernels.hpp"
#include "inkling2_sycl.hpp"
#include "inkling2_expert_tile.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <deque>
#include <barrier>
#include <thread>
#include <random>
#include <functional>
#include <exception>
#include <climits>
#include <csignal>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace sycl_ext = sycl::ext::oneapi::experimental;
using bf16x = sycl::ext::oneapi::bfloat16;

template <int M> class InkGemv;
class InkMix; class InkRms; class InkGateCat; class InkGateBlend; class InkEmbed; class InkPost; class InkAtt1; class InkAtt2;
class InkAttB; class InkAtt3; class InkResid; class InkTopk; class InkMlpConv; class InkArg1; class InkArg2; class InkPos; class InkGu; class InkDown;
class InkQuantT; template <int> class InkGemvT8; class InkMail; class InkRMN; class InkPosP; class InkPPPack; class InkPPUnpack; class InkGateLow; class InkRouteTopk; class InkAddRoundH; class InkMixS; class InkBias; class InkBiasT; class InkPostR; class InkPostS; class InkMixQ; class InkPPPackA; class InkSegEpoch;
template <int> class InkMixNormPT; template <int> class InkMixT; template <int> class InkMixQT; class InkCombineV; class InkHist; class InkGather; class InkCombine; class InkDqNv; class InkDqMx; class InkActP; class InkOutB; class InkLowB; class InkGateBlendM; class InkMixNormP; class InkGateBlendN; class InkPPUnpack2; class InkAttT; class InkAddRound; class InkPartial;
template <int M> class InkGemvM;
template <int M> class InkGemvT;
template <int M> class InkGemvTM;
class InkAgAsm; class InkAgTo16; class InkAgFrom16; class InkCombineR; class InkDAttS; class InkDAttM; class InkTopK1; class InkTopK2; class InkDXB; class InkNormRoute; class InkCopyOut; class InkResidV; class InkMlpConvV; class InkSplitP; class InkAddRoundS; class InkFoldQ; class InkFinB; class InkPosV2; class InkRouteGrp; class InkArgC1; class InkArgC2; class InkGroupP; class InkGateBlend2; class InkRowQ; class InkGatherS; class InkGroup; class InkGuS; class InkDownS; class InkCombS; class InkCommit; class InkCommitU; class InkAgAsmV; class InkTopkG; class InkDenseXb; class InkEpEpoch; class InkEpEpochA; class InkEpPack; class InkEpUnpack; class InkF2CatM; class InkF2HNM; class InkF2KVM; class InkF2EdgeM; class InkCopy; class InkMixNorm; class InkKVCtx;
class InkKvWiden; class InkRoutePlan; class InkGatherD; class InkActPD; class InkDEmbed; class InkDNorm; class InkAddRes; class InkQKRope; class InkDAtt; class InkSilu; class InkRnnIn; class InkRnn; class InkFold; class InkArgM1; class InkArgMV; class InkHistV; class InkPosV;

struct InkAttnArgs {
    const float* A; int NA, oq, orel, osink, og;
    int H, groups, E;
    const uint16_t* table; const uint16_t *kc, *vc;
    int cap, K, win; float scale;
    float* aout; uint16_t* aoutb; int Q;
    const int* posd; int M;
    const uint16_t* bias;   // [M][H][E] bf16 = bf(sum_r rel[r] * table[r][d])
    int nsplit = 0, chunk = 0; float* part = nullptr;   // > 0: key-split partials (verify rows, M <= 8)
    // int8 KV cache (full-attention slots, key-split verify only): kc / vc hold int8 rows, ks / vs = fp32 scale per
    // (kv head, row) at [kv head][capS]
    const float *ks = nullptr, *vs = nullptr; int capS = 0;
    const float* vz = nullptr;   // k8v4: V is 4-bit (two a byte, low nibble first), value = (q - vz) * vs
    int Hb = 0;                  // bias rows' head stride (0 = H): ppm launches half the heads of a [M][H full][E] table
    // several users (key-split verify only): blk = the verify rows' block table (Engine::blk_); stab / nsl = this visit's
    // column of the per-user slot table (user u's slot at ((const InkSeqSlot*) stab)[u * nsl]); partials a block apart
    const int* blk = nullptr; const void* stab = nullptr; int nsl = 0;
};
sycl::event ink_attn_prompt(sycl::queue& q, const InkAttnArgs& g);
sycl::event ink_attn_esimd(sycl::queue& q, const InkAttnArgs& g);
sycl::event ink_dense_bf16(sycl::queue& q, const uint16_t* W, int N, int K, const uint16_t* x, float* y, int M);
sycl::event ink_dense_es(sycl::queue& q, const uint16_t* W, int N, int K, const uint16_t* x, float* y, int M);
sycl::event ink_seg_wait(sycl::queue& q, const uint32_t* flag, const uint32_t* epoch, uint32_t* err);
sycl::event ink_seg_send(sycl::queue& q, const float* src, float* dst, int n, const uint32_t* epoch, uint32_t* flag);
// mirrors of tools/inkling2_moe_gemm.cpp's argument structs (keep identical)
struct InkBJobs { const uint16_t* W[3]; const uint16_t* X[3]; float* Y[3]; int njobs, N, K, M; int64_t row_bytes; };
struct InkI8Seg { const int8_t* W; const float* S; int Kp; int64_t row_bytes; int M, N, e1, e2; const uint16_t* X[3]; float* Y[3]; };
sycl::event ink_bf16_smallm_jobs(sycl::queue& q, const InkBJobs& a);
sycl::event ink_i8_smallm_seg(sycl::queue& q, const InkI8Seg& a);
// INK_SEG_DEV=1: two-card decode segments wait on the device for the peer's partial (flag after data), all segments of
// a step submitted at once (no host meeting between them)
static bool seg_dev_on() { static const bool m = std::getenv("INK_SEG_DEV") && std::atoi(std::getenv("INK_SEG_DEV")) == 1; return m; }
// INK_DENSE_ES: 0 = oneDNN for full chunks, the joint_matrix GEMM (InkMoeG<2>) otherwise (old); 1 = the ESIMD GEMM
// for the rows oneDNN does not take (default); 2 = the ESIMD GEMM for every prompt GEMM
static int dense_es_mode() { static const int m = std::getenv("INK_DENSE_ES") ? std::atoi(std::getenv("INK_DENSE_ES")) : 1; return m; }
// INK_DENSE_PAD (rows, default 2432): a prompt GEMM of at least that many rows (but not a full chunk) runs oneDNN's
// full-chunk primitive on the padded row count (the rows past M are scratch nobody reads): MEASURED 12-01 one B70
// pass, oneDNN 4096 rows 93 ms against the ESIMD GEMM's ~0.0385 ms a row (break-even ~2,420 rows); 0 = off
static int dense_pad_rows() { static const int m = std::getenv("INK_DENSE_PAD") ? std::atoi(std::getenv("INK_DENSE_PAD")) : 2432; return m; }
struct InkXArgs {
    const uint8_t* codes; const uint8_t* scales;
    const float* amax; const float* den;
    const int* sel; int e0, en, topk;
    int N, K;
    const float* x; size_t ldx;
    float* out;
    int gate_up; float gcap, ucap;
    const uint32_t* lut;
};
sycl::event ink_xexp(sycl::queue& q, const InkXArgs& g);
struct InkEsArgs {
    const uint8_t* pay; const uint8_t* scl;
    const float* amax; const float* den;
    const int* sel; int e0, en, topk;
    const float* x; float* out;
    int H, I; float gcap, ucap;
    int own = -1;
    bool tiled = false;
};
bool ink_es_moe(sycl::queue& q, const InkEsArgs& gu, const InkEsArgs& dn);
struct InkI8Args {
    const int8_t* T; const float* sc; int N, K;
    const float *x0, *x1, *x2; float *y0, *y1, *y2; int end0, end1; int mode; float cap;
};
bool ink_es_gemv_i8(sycl::queue& q, const InkI8Args& a, int ks);
struct InkI8MArgs {
    const int8_t* T; const float* sc; int N, K, M;
    const float *x0, *x1, *x2; size_t ldx;
    float *y0, *y1, *y2; size_t ly0, ly1, ly2; int end0, end1; int mode; float cap;
};
bool ink_es_gemv_i8m(sycl::queue& q, const InkI8MArgs& a, int ks);
struct InkNvEsArgs {
    const uint8_t* pay; const uint8_t* scl; int Ne, K, rows_total;
    const uint16_t* A; float* out;
    const int* tiles; int T; const int* uinfo; const float* outer;
    const uint32_t* lut;
    uint16_t* act = nullptr; float gcap = 0.f, ucap = 0.f;
    int fmt = 0;
    bool tiled = false;
    const int* Tdev = nullptr;
    int dmode = 0;
    uint16_t* outb = nullptr;
    int rows_tile = 256;
    bool pfa = false;
    bool t16 = false;   // set in ink_moe_nv_esimd (INK_NVES_T16)
    bool nobar = false;   // set in ink_moe_nv_esimd (TIMING ONLY)
};
sycl::event ink_moe_nv_esimd(sycl::queue& q, const InkNvEsArgs& g);
// Expert tables (g_info_, several users: up to 512 (row, choice) pairs): [0] entries, [kGiE + u] expert of entry u,
// [kGiS + u] its first slot (kGiS + entries = all slots), [kGiR + q] row of slot q, [kGiP + pair] slot of a (row, choice)
// pair, [kGiU + q] entry of slot q.  Slots by expert in ascending order; an expert with more than 8 slots spans
// consecutive 8-slot entries (the small expert kernel takes <= 8 rows an entry).  Keep tools/inkling2_xexp.cpp equal.
constexpr int kGiE = 1, kGiS = 257, kGiR = 514, kGiP = 1026, kGiU = 1538, kGiN = 2050;
// the tables from one 128-work-item group (work-item = expert, E <= 128), NT <= 512 pairs; sl / start / ord: local
// memory of 512 / 128 / 128 ints.  At most 8 pairs an expert (<= 8 rows) gives the previous one-entry-an-expert tables.
// The expert tables of NT (row, choice) pairs from one 128-thread work-group (E <= 128): slots grouped by expert in
// pair order, entries of <= 8 slots.  Counts by local atomics, then each expert's thread walks the pairs in order
// (every thread reads the same pair: an SLM broadcast) -- the same tables as the pair-by-pair rank count.
static inline void ink_group_tables(const sycl::nd_item<1>& it, const int* selg, int* gi, int NT, int TK, int E,
                                    int* sl, int* start, int* ord, uint32_t* mask, int ES = 8) {
    // rows NT / TK <= 64, E <= 128, sub-groups of 16, any work-group size L >= 16 (selg == sl: pairs already in SLM).
    // An expert is chosen at most once a row, so its slots in pair order = its rows in order: one 64-bit row mask an
    // expert, and a pair's place among its expert's slots = the bits below its row (no walk over the pairs)
    auto g = it.get_group();
    auto sg = it.get_sub_group();
    const int e = int(it.get_local_id(0)), L = int(it.get_local_range(0));
    if (selg != sl) for (int t = e; t < NT; t += L) sl[t] = selg[t];
    for (int i = e; i < 256; i += L) mask[i] = 0u;
    sycl::group_barrier(g);
    for (int t = e; t < NT; t += L) {
        const int m = t / TK;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
            mask[2 * sl[t] + (m >> 5)]).fetch_or(1u << (m & 31));
    }
    sycl::group_barrier(g);
    if (sg.get_group_linear_id() == 0) {   // 16 lanes x 8 experts: slots, entries, their prefix sums
        const int l = int(sg.get_local_linear_id());
        int cs[8], ns[8], sc = 0, sn = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ex = 8 * l + j;
            const int c = ex < E ? int(sycl::popcount(mask[2 * ex]) + sycl::popcount(mask[2 * ex + 1])) : 0;
            cs[j] = c; ns[j] = (c + ES - 1) / ES; sc += c; sn += ns[j];
        }
        int pc = sycl::exclusive_scan_over_group(sg, sc, sycl::plus<int>());
        int pn = sycl::exclusive_scan_over_group(sg, sn, sycl::plus<int>());
        const int nd = sycl::reduce_over_group(sg, sn, sycl::plus<int>());
#pragma unroll
        for (int j = 0; j < 8; ++j) { start[8 * l + j] = pc; ord[8 * l + j] = pn; pc += cs[j]; pn += ns[j]; }
        if (l == 0) { gi[0] = nd; gi[kGiS + nd] = NT; }
    }
    sycl::group_barrier(g);
    for (int ex = e; ex < E; ex += L) {
        const int c = int(sycl::popcount(mask[2 * ex]) + sycl::popcount(mask[2 * ex + 1]));
        const int ne = (c + ES - 1) / ES, u = ord[ex], st = start[ex];
        for (int k = 0; k < ne; ++k) { gi[kGiE + u + k] = ex; gi[kGiS + u + k] = st + ES * k; }
    }
    for (int t = e; t < NT; t += L) {
        const int m = t / TK, ex = sl[t];
        const uint32_t lo = mask[2 * ex], hi = mask[2 * ex + 1];
        const int before = m < 32 ? int(sycl::popcount(lo & ((1u << m) - 1u)))
                                  : int(sycl::popcount(lo) + sycl::popcount(hi & ((1u << (m - 32)) - 1u)));
        const int qq = start[ex] + before;
        gi[kGiR + qq] = m;
        gi[kGiP + t] = qq;
        gi[kGiU + qq] = ord[ex] + before / ES;
    }
}

struct InkSmArgs {
    const uint8_t* pay; const uint8_t* scl; int Ne, K, rows_total;
    const uint16_t* A; int slots;
    void* out;
    const int* gi; int e0, en;
    const float* amax; const float* den;
    const uint32_t* lut;
    float gcap, ucap;
    int U;
    int alu = 1;
    int own = -1;
    int rb = 1;   // 2: entries of up to 16 slots (tools/inkling2_xexp.cpp keeps the same layout)
};
sycl::event ink_moe_small_esimd(sycl::queue& q, const InkSmArgs& g, int fmt, int epi);
sycl::event ink_moe_small_tiled_nvfp4(sycl::queue& q, const InkSmArgs& g, int epi);
struct InkGBArgs {
    const float* low; int ldlow;
    const uint16_t* gain[3]; const uint16_t* forget[3];
    float* pool; size_t RS; int cur[3], msg[3], out[3];
    int count, M, h;
};
sycl::event ink_gate_blend_esimd(sycl::queue& q, const InkGBArgs& g);
sycl::event ink_xexp_pack(sycl::queue& q, const uint8_t* pay, const uint8_t* scl, int E, int N, int K, uint8_t* codes, uint8_t* scales);
sycl::event ink_moe_grouped(sycl::queue& q, int fmt, const uint8_t* pay, const uint8_t* scl, size_t rb, size_t sb,
                            int N, int K, const uint16_t* A, float* out, const int* tiles, int T, const int* uinfo,
                            const float* outer, const std::vector<sycl::event>& deps);

namespace ink {

using b70::inkling2::Checkpoint;
using b70::inkling2::Config;
using b70::inkling2::ExpertMatrix;
using b70::inkling2::ExpertScratch;
using b70::inkling2::PackedFormat;
using b70::inkling2::Visit;

constexpr int kMaxBankRows = 16;
constexpr int kMixRows = 8;

inline float bfr(float x) { return b70::bf16_to_f32(b70::f32_to_bf16(x)); }
inline float bfw(uint16_t w) { return b70::bits_to_f32(uint32_t(w) << 16); }
inline uint16_t tobf(float x) { return b70::f32_to_bf16(x).bits; }
inline float sigm(float x) { return x >= 0.f ? 1.f / (1.f + sycl::exp(-x)) : sycl::exp(x) / (1.f + sycl::exp(x)); }
// Round-to-nearest-even to BF16 for finite values (no NaN branch).
inline float bfrf(float x) { uint32_t u = b70::f32_to_bits(x); u += 0x7FFFu + ((u >> 16) & 1u); return b70::bits_to_f32(u & 0xFFFF0000u); }

struct Dev {
    sycl::queue& q;
    std::vector<void*> ptrs;
    size_t bytes = 0, host_bytes = 0;
    explicit Dev(sycl::queue& q) : q(q) {}
    template <class T> T* alloc(size_t n) {
        T* p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
        if (!p) {
            char b[320];
            std::snprintf(b, sizeof(b), "device allocation failed (%.2f GiB more, %.2f GiB already on the card): lower INK_CTX, "
                          "or INK_CTX=max to take the largest context that fits; INK_HOST_EXPERTS=auto keeps experts in system RAM",
                          double(n * sizeof(T)) / 1073741824.0, double(bytes) / 1073741824.0);
            throw std::runtime_error(b);
        }
        ptrs.push_back(p);
        bytes += n * sizeof(T);
        return p;
    }
    // pinned system RAM the card reads over PCIe (INK_HOST_EXPERTS)
    template <class T> T* alloc_host(size_t n) {
        T* p = sycl::malloc_host<T>(std::max<size_t>(n, 1), q.get_context());
        if (!p) throw std::runtime_error("pinned host allocation failed (INK_HOST_EXPERTS: not enough free system RAM)");
        ptrs.push_back(p);
        host_bytes += n * sizeof(T);
        return p;
    }
    template <class T> T* zeros(size_t n) { T* p = alloc<T>(n); q.memset(p, 0, n * sizeof(T)); return p; }
    ~Dev() { q.wait(); for (auto* p : ptrs) sycl::free(p, q); }
};

// INK_I4=1: a dense weight in GRIMOIRE's INT4 format (b70::quantize Fmt::INT4: RTN, group 128, bf16 scales, uint8 zeros),
// K zero-padded to a multiple of 512 for its small-M ESIMD kernels
struct Q4 { uint8_t* pay = nullptr; uint16_t* sc = nullptr; uint8_t* z = nullptr; int64_t rb = 0; int rs = 0, N = 0, K = 0; };
struct Layer {
    bool sliding = true, loop = false;
    PackedFormat fgu{}, fdn{};
    uint16_t *Wp = nullptr, *Wo = nullptr, *Wr = nullptr, *WoF = nullptr;   // WoF: two cards, the full Wo (prompt rows)
    int koff = 0, kfull = 0;  // full-attention conv static weights: this card's channel offset and the full width
    uint16_t *WpT = nullptr, *WoT = nullptr, *WrT = nullptr, *cdownT[4]{};  // decode tiles [N/16][K/8][16][8]
    int8_t *WpQ = nullptr, *WoQ = nullptr;   // INK_I8=1: the same tiles as int8, one fp32 scale per row
    int8_t *WpR = nullptr, *WoR = nullptr;   // the same int8 values row-major, K padded to 512 (GRIMOIRE INT8 small-M, verify)
    int8_t* WoFR = nullptr; float* WoFS = nullptr;   // two cards: the full Wo in int8 (one card's quantization), several users' verify
    Q4 Wp4, Wo4;                               // INK_I4=1
    // two cards, pipeline prompt pass (ppm): this layer as one card runs it -- every head's projection rows (WpF,
    // one card's layout and sizes NAF / NBF / NCF) and the per-head weight arrays from their first head
    uint16_t* WpF = nullptr;
    int NAF = 0, NBF = 0, NCF = 0;
    const uint16_t *qsB = nullptr, *rsB = nullptr, *kwB = nullptr, *vwB = nullptr;
    float *WpS = nullptr, *WoS = nullptr;
    float* rbias = nullptr;
    uint16_t *nq = nullptr, *nk = nullptr, *nv = nullptr, *nm = nullptr;
    uint16_t *qs = nullptr, *rs = nullptr, *table = nullptr;
    int E = 0;
    uint16_t *kw = nullptr, *vw = nullptr, *aconv = nullptr, *mconv = nullptr;
    uint16_t *cdown[4]{}, *cgain[4]{}, *cforget[4]{};
    uint8_t *gu = nullptr, *gus = nullptr, *dn = nullptr, *dns = nullptr;
    bool tiled_experts = false;   // NVFP4 experts in 16-row x 128-K dword-major tiles (tools/inkling2_expert_tile.hpp)
    uint8_t *guX = nullptr, *gusX = nullptr, *dnX = nullptr, *dnsX = nullptr;   // INK_XEXP=1: DPAS decode layout
    float *gua = nullptr, *gud = nullptr, *dna = nullptr, *dnd = nullptr;
    const float *hgua = nullptr, *hgud = nullptr, *hdna = nullptr, *hdnd = nullptr;  // host copies (prompt path)
    float *aq = nullptr, *mq = nullptr;
    // projection segments: A (from xq) = [q | rel | sink (+pad) | gate], B (xk) = [k | kproj], C (xv) = [v | vproj]
    int NA = 0, NB = 0, NC = 0;
};
constexpr int kOQ = 0;

struct Slot {
    float *khist = nullptr, *vhist = nullptr, *ahist = nullptr, *mhist = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;   // kv8: int8 rows [cap][K] behind these pointers
    float *ks = nullptr, *vs = nullptr;      // kv8: fp32 scale per (kv head, row), [KVH][capS]
    int cap = 0, win = 0, capS = 0;
    bool kv8 = false;                        // INK_KV=int8 / k8v4: full-attention slots only (sliding rings stay bf16)
    bool v4 = false;                         // k8v4: V 4-bit asymmetric, [cap][K / 2] bytes; vz = its zero point
    uint16_t *kc2 = nullptr, *vc2 = nullptr; // ppm: the OTHER card's kv heads of this card's stage visits [cap][K]
    float* vz = nullptr;
};

// cat[k] != null (prompt rows, InkMix): also the row's RMS-normalized bf16 copy at cat[k] + m * 2 hidden (GateCat's
// arithmetic and reduction order: the message gates' GEMM input written by the mix that makes the row)
struct MixJob { int rows[kMixRows]; int n; const float* query; int out; uint16_t* cat[3] = {nullptr, nullptr, nullptr}; };
struct MixBatch { MixJob j[4]; int count; };
// prompt rows: [residual step] + depth mix of 1..3 queries over the same rows + each query's RMS norm, bf16 out
struct MNArgs {
    const float* query[3]{}; const uint16_t* nw[3]{}; uint16_t* nout[3]{}; int cnt = 0;
    int rows[kMixRows]{}; int n = 0;
    bool resid = false; const float* pz = nullptr; const float* hist = nullptr; const uint16_t* cw = nullptr; float cs = 0.f; int br = -1;
};
struct NormJob { int in; const uint16_t* w; int out; uint16_t* outb; int ldb = 0; };   // ldb: bf16 copy pitch (0 = hidden)
struct NormBatch { NormJob j[3]; int count; };
struct GateJob { int cur, msg, out; const uint16_t* gain; const uint16_t* forget; };
struct GateBatch { GateJob j[3]; int count; };

// Two-card exchange: pinned host slots, cross-queue events, one std::barrier per exchange (no host wait on the GPU).
// Two-card watchdog: every exchange stamps progress; no progress for 60 s -> print where each card is and exit.
static std::atomic<long long> g_tp_progress{0};
static std::atomic<int> g_tp_stage[2] = {};
static double g_tp_wait_ms[2][2] = {};
static constexpr uint32_t kEmpty = 0xFFFFFFFFu;   // never a computed fp32 (Intel NaNs are 0x7fc00000)   // per card: copy-out wait, thread meet
static long g_tp_n[2] = {};
static long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct TPX {
    static constexpr int NS = 8;
    float* hb[2][NS] = {};
    uint32_t* flg[2] = {};   // INK_SEG_DEV: card r's exchange flags (pinned in r's context; 16 words a segment), peer-written
    uint32_t* ferr[2] = {};  // INK_SEG_DEV: card r's wait timeouts
    float* ib[2][NS] = {};   // small exchanges: card r's IN slots (pinned in r's context); the peer's host thread fills them
    // device mailboxes (INK_DEVX=1, after Xenithium's comm/mailbox_esimd.hpp, adapted to pinned host memory because the
    // Tower has no P2P): box[r] = card r's inbox, [2 parities][kBoxWords] words, every word its own flag (kEmpty until
    // the peer's system-scope store lands). Each card's kernel stores into the peer's inbox and spins on its own.
    static constexpr size_t kBoxWords = 8 * 2304;
    uint32_t* box[2] = {};
    uint32_t* err = nullptr;   // [2] spin timeouts
    int mcount[2] = {0, 0};
    sycl::event d2h[2][NS], h2d[2][NS];
    std::barrier<> bar{2};
    // the two host threads' meeting point between decode segments, spinning (std::barrier may sleep and pay a wake-up
    // on each of the ~96 exchanges a step); INK_SPINBAR=0 = bar
    struct SpinBar {
        std::atomic<int> count{0}, phase{0};
        void arrive_and_wait() {
            const int ph = phase.load(std::memory_order_acquire);
            if (count.fetch_add(1, std::memory_order_acq_rel) == 1) {
                count.store(0, std::memory_order_relaxed);
                phase.fetch_add(1, std::memory_order_release);
            } else
                while (phase.load(std::memory_order_acquire) == ph) {}
        }
    } sbar;
    float bv[2][64] = {};   // final tokens: each card's best (value, index) per verify row (up to 64: several users)
    int bi[2][64] = {};
    float cv[2][64 * 32] = {};   // sampling: each card's top-32 (value, global id) per verify row (64: several users)
    int ci[2][64 * 32] = {};
    int counter[2] = {0, 0};
    int epR[2] = {0, 0};   // EP pair: each card's verify rows this step (the handshake before the pass)
    float* epin[2][4] = {};   // EP pair: card r's IN slots (pinned in r's context), 64 x (h + 64) floats each
};

enum Row { HID, RES, X0, X1, X2, XM, N0, N1, N2, NM, M0, M1, M2, M3, PRE, PREV, G0, G1, G2, GM, Z, YB, TAP0, TAP1, TAP2, TAP3, BANK0, NROWS = BANK0 + kMaxBankRows };

class Engine {
public:
    double sect_ms_[8] = {};
    // ---- pipeline parallel (two cards, each with the full weights): this engine runs visits [vbeg_, vend_)
    struct PPState { std::vector<int> bank, pre_bank, prev_bank; int next_bank = 0; bool taps = false; };   // taps: TAP0 / TAP1 cross too (ppm)
    int vbeg_ = 0, vend_ = -1;
    PPState pp_in_, pp_out_;
    void set_visits(int b, int e) { vbeg_ = b; vend_ = e; }
    int n_visits() const { return int(visits_.size()); }
    bool pp_first() const { return vbeg_ == 0; }
    bool pp_last() const { return vend_ < 0 || vend_ >= int(visits_.size()); }
    // rows that cross the split: HID, PRE, PREV, bank rows [BANK0, BANK0 + next_bank)
    static std::vector<int> pp_rows(int next_bank, bool taps = false) {
        std::vector<int> r{HID, PRE, PREV};
        for (int b = 0; b < next_bank; ++b) r.push_back(BANK0 + b);
        if (taps) { r.push_back(TAP0); r.push_back(TAP1); }
        return r;
    }
    // ppm, card 0: the crossing rows already final at the start of visit pa_vi_ (PRE, PREV and the bank rows made so
    // far = pp_rows indices [1, 3 + pa_nb_)) go to the host slot ppm_xhost_ on the copy queue while the rest of the chunk
    // runs (part A, event pa_ev_); pp_export then sends only HID and the later rows (part B).  INK_PPM_EARLY=0 = off.
    int pa_vi_ = -1, pa_nb_ = -1;
    uint16_t* ppm_xhost_ = nullptr;
    sycl::event pa_ev_;
    void pp_export_a(int M, int next_bank) {
        const int h = h_;
        uint16_t* st = ppstage_;
        sycl::event e;
        for (int k = 1; k < 3 + next_bank; ++k) {
            const float* src = row(k == 1 ? PRE : k == 2 ? PREV : BANK0 + (k - 3));
            uint16_t* d = st + size_t(k) * M * h;
            e = q_.parallel_for<InkPPPackA>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> i) { d[i[0]] = tobf(src[i[0]]); });
        }
        uint16_t* host = ppm_xhost_ + size_t(M) * h;
        const uint16_t* sa = st + size_t(M) * h;
        const size_t bytes = size_t(2 + next_bank) * M * h * 2;
        pa_ev_ = cq_->submit([&](sycl::handler& cgh) { cgh.depends_on(e); cgh.memcpy(host, sa, bytes); });
        pa_nb_ = next_bank;
    }
    // copy the crossing rows (bf16: every one is a copy of a bf16-rounded hidden state) into host[ rows ][M][h]
    void pp_export(uint16_t* host, int M) {
        const auto rows = pp_rows(pp_out_.next_bank, pp_out_.taps);
        uint16_t* st = ppstage_;
        const int h = h_;
        const size_t k0 = pa_nb_ >= 0 ? size_t(3 + pa_nb_) : 0;   // part A sent: HID, then rows [3 + pa_nb_, n)
        for (size_t k = 0; k < rows.size(); ++k) {
            if (k0 && k >= 1 && k < k0) continue;
            const float* src = row(rows[k]);
            uint16_t* d = st + k * size_t(M) * h;
            q_.parallel_for<InkPPPack>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> i) { d[i[0]] = tobf(src[i[0]]); });
        }
        if (!k0) { q_.memcpy(host, st, rows.size() * size_t(M) * h * 2).wait(); return; }
        q_.memcpy(host, st, size_t(M) * h * 2);
        if (rows.size() > k0) q_.memcpy(host + k0 * M * h, st + k0 * M * h, (rows.size() - k0) * size_t(M) * h * 2);
        q_.wait();
        pa_ev_.wait();
        pa_nb_ = -1;
    }
    void pp_import(const uint16_t* host, int M, const PPState& s) {
        pp_in_ = s;
        const auto rows = pp_rows(s.next_bank, s.taps);
        uint16_t* st = ppstage_;
        const int h = h_;
        q_.memcpy(st, host, rows.size() * size_t(M) * h * 2);
        for (size_t k = 0; k < rows.size(); ++k) {
            float* dst = row(rows[k]);
            const uint16_t* sv = st + k * size_t(M) * h;
            uint16_t* bdst = bankb_ && rows[k] >= BANK0 && rows[k] < BANK0 + kMaxBankRows ? bankb_ + size_t(rows[k] - BANK0) * rs_ : nullptr;
            q_.parallel_for<InkPPUnpack>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> i) { dst[i[0]] = bfw(sv[i[0]]); if (bdst) bdst[i[0]] = sv[i[0]]; });
        }
    }
    // one chunk / one token through this engine's visits; the last stage returns the next token, the others -1
    int pp_run(const int* ids, int M) {
        if (pos_ + M > limit_) throw std::runtime_error("context full");
        q_.memcpy(tok_, ids, size_t(M) * sizeof(int));
        if (M == 1 && use_graph) {
            if (!gexec_) {
                sycl_ext::command_graph<sycl_ext::graph_state::modifiable> g(q_.get_context(), q_.get_device());
                g.begin_recording(q_);
                run(1);
                g.end_recording(q_);
                gexec_ = std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(g.finalize());
            }
            q_.ext_oneapi_graph(*gexec_);
        } else run(M);
        pos_ += M;
        return pp_last() ? final_token() : -1;
    }
    uint16_t* ppstage_ = nullptr;
    uint16_t* ppstage2_ = nullptr;
    std::unique_ptr<sycl::queue> cq_;   // ppm, card 1: copy queue (the next chunk's rows arrive while a chunk runs)
    sycl::event unpack_ev_[2];
    void pp_alloc(int max_rows) {
        if (!ppstage_) ppstage_ = dev_.alloc<uint16_t>(size_t(max_rows) * mmax_ * h_);
        if (ppm_on_ && !ppstage2_) {
            ppstage2_ = dev_.alloc<uint16_t>(size_t(max_rows) * mmax_ * h_);
            cq_ = std::make_unique<sycl::queue>(q_.get_context(), q_.get_device(), sycl::property_list{sycl::property::queue::in_order()});
        }
    }
    // ppm, card 1: a chunk's crossing rows host -> stage buffer `buf` on the copy queue (after that buffer's last unpack)
    sycl::event pp_fetch(const uint16_t* host, int M, const PPState& s, int buf) {
        const auto rows = pp_rows(s.next_bank, s.taps);
        return pp_fetch_rows(host, M, 0, int(rows.size()), buf);
    }
    // rows [k0, k1) of a hand-over (part A / part B of ppm's early export)
    sycl::event pp_fetch_rows(const uint16_t* host, int M, int k0, int k1, int buf) {
        uint16_t* st = (buf ? ppstage2_ : ppstage_) + size_t(k0) * M * h_;
        const uint16_t* src = host + size_t(k0) * M * h_;
        const size_t bytes = size_t(k1 - k0) * M * h_ * 2;
        const sycl::event dep = unpack_ev_[buf];
        return cq_->submit([&](sycl::handler& cgh) { cgh.depends_on(dep); cgh.memcpy(st, src, bytes); });
    }
    // ... and into the pool rows on the compute queue once the copy is done (= pp_import's unpack)
    void pp_unpack(int M, const PPState& s, int buf, const std::vector<sycl::event>& fetched) {
        pp_in_ = s;
        const auto rows = pp_rows(s.next_bank, s.taps);
        const uint16_t* st = buf ? ppstage2_ : ppstage_;
        const int h = h_;
        sycl::event e;
        for (size_t k = 0; k < rows.size(); ++k) {
            float* dst = row(rows[k]);
            const uint16_t* sv = st + k * size_t(M) * h;
            uint16_t* bdst = bankb_ && rows[k] >= BANK0 && rows[k] < BANK0 + kMaxBankRows ? bankb_ + size_t(rows[k] - BANK0) * rs_ : nullptr;
            e = q_.submit([&](sycl::handler& cgh) {
                if (k == 0) for (const auto& fe : fetched) cgh.depends_on(fe);
                cgh.parallel_for<InkPPUnpack2>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> i) { dst[i[0]] = bfw(sv[i[0]]); if (bdst) bdst[i[0]] = sv[i[0]]; });
            });
        }
        unpack_ev_[buf] = e;
    }
    void sync_all() { q_.wait(); }
    int head_row();   // ppm's first token: the head of row(N0, 0), picked across cards
    // one pool row to / from host memory (ppm's first token: the last row's normed hidden, card 1 -> card 0)
    void copy_row_out(int r, int m, float* host) { q_.memcpy(host, row(r, m), size_t(h_) * sizeof(float)).wait(); }
    void copy_row_in(const float* host, int r, int m) { q_.memcpy(row(r, m), host, size_t(h_) * sizeof(float)).wait(); }
    // defer: load only the dense part; the caller (serve) plans the memory, then calls load_experts + alloc_context.
    // limit 0 with defer = "as long as fits" (the plan sets it; until then the model's maximum).
    Engine(sycl::queue& q, const std::string& dir, int limit, int chunk, int rank = 0, int world = 1, TPX* tpx = nullptr, bool defer = false)
        : q_(q), ck_(Checkpoint::open(dir)), c_(ck_.config), dev_(q), limit_(limit), mmax_(std::max(1, chunk)), rank_(rank), world_(world), tpx_(tpx) {
        if (defer && limit == 0) limit_ = c_.max_context;
        if (limit_ < 1 || limit_ > c_.max_context)
            throw std::invalid_argument("context " + std::to_string(limit) + " outside 1.." + std::to_string(c_.max_context) + " (this model's maximum)");
        visits_ = c_.visits();
        h_ = c_.hidden;
        rs_ = size_t(mmax_) * h_;
        load_dense();
        if (!defer) {   // test modes: INK_KV / INK_NO_EPREP / INK_HOST_EXPERTS=N as given, no plan
            std::vector<int> hl;
            if (const char* e = std::getenv("INK_HOST_EXPERTS"); e && std::atoi(e) > 0) {
                const auto o = host_order();
                hl.assign(o.begin(), o.begin() + std::min<size_t>(o.size(), size_t(std::atoi(e))));
            }
            load_experts(!std::getenv("INK_NO_EPREP"), hl);
            alloc_context(limit_, kv_mode(std::getenv("INK_KV") ? std::getenv("INK_KV") : ""));
            print_loaded();
        }
    }
    void load_experts(bool rep, const std::vector<int>& host_layers);
    // kvm: KV cache of the full-attention visits, 0 bf16, 1 int8 (K and V), 2 k8v4 (int8 K, 4-bit V: Wrapzii's K8/V4)
    void alloc_context(int limit, int kvm);
    size_t ctx_bytes(int limit, int kvm) const;
    static int kv_mode(const std::string& s) { return s == "int8" ? 1 : s == "k8v4" ? 2 : 0; }
    static const char* kv_name(int kvm) { return kvm == 2 ? "k8v4" : kvm == 1 ? "int8" : "bf16"; }
    size_t expert_layer_bytes(int i, bool rep) const;
    size_t expert_bytes_total(bool rep) const;
    std::vector<int> host_order() const;
    void print_loaded() const;
    size_t device_bytes() const { return dev_.bytes; }
    bool dspark_deferred() const { for (const auto& L : d_.L) if (L.cap < 0) return true; return false; }
    const Config& config() const { return c_; }
    void reset() { pos_ = 0; q_.memset(pos_d_, 0, sizeof(int)).wait(); }
    int step(int token, std::vector<float>* logits_out = nullptr);
    // start: ids [start, end) at positions pos_ .. (the ids before start already in the cache, e.g. by ppm)
    int prefill(const std::vector<int>& ids, std::vector<float>* logits_out = nullptr, size_t start = 0);
    // ---- ppm: the pipeline prompt pass of two cards (see load_ppm)
    void load_ppm(int S);
    bool ppm_on() const { return ppm_on_; }
    int ppm_split() const { return ppm_s_; }
    void ppm_stage(bool on) { if (on) set_visits(rank_ == 0 ? 0 : ppm_s_, rank_ == 0 ? ppm_s_ : -1); else set_visits(0, -1); }
    // taps: this chunk feeds the drafter (its last 2,048 positions) -- card 0 hands TAP0 / TAP1 over, card 1 makes TAP3
    // (output mix + norm) and commits the drafter's context
    void ppm_chunk(const int* ids, int M, bool taps = false) {
        q_.memcpy(tok_, ids, size_t(M) * sizeof(int)); ppm_run_ = true; ppm_taps_ = taps; run(M); ppm_run_ = false; ppm_taps_ = false;
        if (taps && pp_last() && f2_.ok) f2_commit(pos_, 0, M);
        pos_ += M;
    }
    // after ppm: the DFlash2 drafter's context rings (card 1 -> card 0) and the kv / history halves (both ways), through
    // host memory pinned for both cards (async copies, one wait)
    size_t f2_ctx_size() const;
    void f2_ctx_pack(uint8_t* out);
    void f2_ctx_unpack(const uint8_t* in, size_t n);
    size_t ppm_pack_size(int P) const;
    void ppm_pack(int P, uint8_t* out);
    void ppm_unpack(const uint8_t* in, size_t n, int P);
    void load_mtp(const std::string& path);
    std::vector<int> mtp_step(int t, const int* forced = nullptr);
    // several users (docs/inkling-batched-verify-plan.md): user 0 = the engine's own slots; add_users(n) gives users
    // 1..n-1 their own K/V caches, conv rings and drafter rings (after alloc_context and the drafter); use_user(u) makes u
    // the host-side state (prompts, the drafter); mtp_step_multi drafts for each user, verifies every user's rows in one
    // pass (greedy) and returns each user's accepted tokens.  rows_each: at most that many verify rows a user.
    void add_users(int n);
    void use_user(int u);
    int user() const { return user_; }
    int users() const { return int(uS_.size()); }
    int user_pos(int u) const { return uS_.empty() || u == user_ ? pos_ : upos_[size_t(u)]; }
    // ---- sampling (OpenAI server): temperature / top-k / top-p, exact speculative sampling on the verify rows
    static constexpr int KC = 32;   // candidates kept per row (top_k above 32 or off is clamped to 32)
    struct Samp { float temp = 0.f, top_p = 1.f; int top_k = 0; };
    struct Dist { int n = 0; int id[KC]; double p[KC]; };   // processed distribution over the kept candidates
    // several users: sps / rngs (optional, a user each) = its sampling (temperature 0 = greedy) and random stream
    std::vector<std::vector<int>> mtp_step_multi(const std::vector<int>& us, const std::vector<int>& ts, int rows_each,
                                                 const std::vector<Samp>* sps = nullptr, const std::vector<std::mt19937_64*>* rngs = nullptr);
    bool sample_drafts = !std::getenv("INK_GREEDY_DRAFTS");   // sampling requests: drafts drawn from the drafter's q (exact p/q test)
    std::vector<int> mtp_step_s(int t, const Samp& sp, std::mt19937_64& rng, const int* forced = nullptr, int nf = 0);
    int sample_last(const Samp& sp, std::mt19937_64& rng);   // after prefill: the next token drawn from the last row
    int pos() const { return pos_; }
    int last_rows() const { return last_rows_; }   // verify rows of the last mtp_step_s
    void set_rows_tau(int rows, double tau) { vrows_fix_ = std::max(2, std::min(8, rows)); dtau_ = tau; }
    int rows_fix() const { return vrows_fix_; }
    double tau() const { return dtau_; }
    int limit() const { return limit_; }
    bool use_graph = true;
    bool projb_ = false;   // the last expert down pass stored bf16 outputs (experts_combine reads them)
    int gpar_ = 0, gex_ = 0;   // two-card graph: mailbox count at capture, exchanges inside
    // two cards: a step recorded as a chain of graphs split at its exchanges (each segment ends with the copy-out of
    // its exchange; the next one starts with the add); replay = per segment one graph launch + the host exchange.
    // Keyed by M (1 decode, 8 verify).  INK_NO_SEG=1: kernels submitted one by one (old).
    struct SegStep {
        std::vector<std::unique_ptr<sycl_ext::command_graph<sycl_ext::graph_state::executable>>> g;
        std::vector<int> slot; std::vector<size_t> n;   // per exchange: slot index (from a multiple of NS), floats
    };
    SegStep seg_[65];   // two-card step graphs by verify rows (several users: up to 64), recorded on first use
    bool seg_rec_ = false;
    int seg_waits_ = 0;
    uint32_t* epoch_d_ = nullptr;   // INK_SEG_DEV: this card's step epoch (device), copied into the peer's flags
    std::unique_ptr<sycl_ext::command_graph<sycl_ext::graph_state::modifiable>> seg_cur_;
    SegStep* seg_dst_ = nullptr;
    bool seg_on_ = !std::getenv("INK_NO_SEG");
  public:
    void run_seg(int M);   // run(M) through the recorded chain (records it the first time)
  private:
    bool taps_on = false;

private:
    sycl::queue& q_;
    Checkpoint ck_;
    const Config& c_;
    Dev dev_;
    int limit_, mmax_, h_ = 0, pos_ = 0;
    int rank_ = 0, world_ = 1;
    TPX* tpx_ = nullptr;
    int e0_ = 0, en_ = 0, v0_ = 0, vrows_ = 0, vvalid_ = 0;
    // two cards: every expert on both cards (INK_NO_EPREP=1: half each); decode / verify split the USED experts by
    // parity at run time (slot / used-expert index), prompts keep the static halves [e0_, e0_ + en_)
    bool rep_ = false;
    int we0_ = 0, wen_ = 0, own_ = -1;
    float *peer_ = nullptr, *bestv_ = nullptr, *gate_g_ = nullptr, *gate_f_ = nullptr;
    uint16_t* lowb_ = nullptr;
    // pinned table (copied to tbl_d_ per visit): [0,128) used expert ids, [128,256) gate|up outer, [256,384) down outer,
    // [384,768) uinfo (local expert, first row, rows), [768, ...) grouped-GEMM tiles (u, row block)
    static constexpr size_t kTbl = 768 + 2 * 4096;
    float* elist_ = nullptr;
    uint16_t* bias_ = nullptr;
    uint32_t* xlut_ = nullptr;   // ink_xexp byte tables
    int* route_cnt_ = nullptr;    // fused router: finished work-groups (reset by the last)
    uint32_t* nvlut_ = nullptr;   // prompt ESIMD MoE: byte -> E2M1 bf16 pair (lo | hi << 16)
    uint32_t* nvlut16_ = nullptr; // verify ESIMD MoE: byte -> E2M1 fp16 pair
    float* tbl_d_ = nullptr;
    void allreduce(float* buf, size_t n);  // buf = bf(buf + peer's buf), both cards same bits
    int final_token(int m = 0);
    void argmax_logits(bool raw_logits);
    void final_tokens(int n, int* out);
    void argmax_rows_v(const float* lg, int ld, int V, int n, int* out, float* val, int base);
    size_t rs_ = 0;
    std::vector<Visit> visits_;
    std::vector<Layer> L_;
    std::vector<Slot> S_;
    uint16_t *embed_ = nullptr, *embed_norm_ = nullptr, *unembed_ = nullptr, *fnorm_ = nullptr;
    float *oquery_ = nullptr, *xq_ = nullptr, *xkv_ = nullptr;
    // bf16 copies of the bank rows (every bank row is a copy of a bf16-rounded hidden state): the prompt-row mixes
    // read these (half the bytes, the same values); INK_BANKB=0 = fp32 reads
    uint16_t* bankb_ = nullptr;   // INK_BANKB=1 (off: no gain measured)
    float *pool_ = nullptr, *projA_ = nullptr, *projB_ = nullptr, *projC_ = nullptr, *scores_ = nullptr, *aout_ = nullptr;
    float *att_stat_ = nullptr, *att_part_ = nullptr;
    float *xcat_ = nullptr, *low_ = nullptr, *rlog_ = nullptr, *wts_ = nullptr, *act_ = nullptr, *dbuf_ = nullptr, *logits_ = nullptr, *amx_v_ = nullptr;
    uint16_t *nb_ = nullptr, *nmb_ = nullptr, *aoutb_ = nullptr, *xcatb_ = nullptr, *inb_ = nullptr, *outb_ = nullptr;
    int *sel_ = nullptr, *tok_ = nullptr, *amx_i_ = nullptr, *next_ = nullptr, *pos_d_ = nullptr, *gather_ = nullptr, *pairpos_ = nullptr;
    ExpertScratch xs_{};
    int maxNA_ = 0, maxNB_ = 0, maxNAF_ = 0, maxNBF_ = 0;
    // ppm (pipeline prompt pass, two cards): card 0 runs visits [0, ppm_s_) of a prompt chunk with every head, card 1
    // the rest; the TP decode layout is restored by ppm_exchange.  ppm_on_: weights + staging are there.
    bool ppm_on_ = false, ppm_run_ = false, ppm_taps_ = false;
    int ppm_s_ = 0;
    std::unique_ptr<sycl_ext::command_graph<sycl_ext::graph_state::executable>> gexec_;

    float* row(int r, int m = 0) const { return pool_ + size_t(r) * rs_ + size_t(m) * h_; }
    const uint8_t* host(const std::string& n, size_t* nb = nullptr) const {
        const auto* t = ck_.file->find(n);
        if (!t) throw std::runtime_error("missing tensor " + n);
        if (nb) *nb = size_t(t->end - t->begin);
        return static_cast<const uint8_t*>(ck_.file->data(*t));
    }
    template <class T> T* up(const std::string& n) {
        size_t nb;
        const auto* p = host(n, &nb);
        T* d = dev_.alloc<T>(nb / sizeof(T));
        q_.memcpy(d, p, nb);
        return d;
    }
    void load_dense();
    void load_rest();
    std::chrono::steady_clock::time_point load_t0_{};
    bool ctx_ready_ = false;
    int kvm_ = 0;
    uint16_t *kvwk_ = nullptr, *kvwv_ = nullptr;   // kv8: bf16 copy of a full slot's rows for prompt rows [limit][K]
    std::vector<int> host_layers_;
    static int kv8_capS(int cap) { return (cap + 63) / 64 * 64 + 64; }
    bool ppm_mine(int vi) const { return rank_ == 0 ? vi < ppm_s_ : vi >= ppm_s_; }   // vi in this card's ppm stage   // scale rows: 16-key blocks read past the end stay inside
    size_t attpart_floats(int limit) const;
    void kv8_widen(const Slot& sl, int M);
    uint16_t* tiled(const uint16_t* src, int N, int K);
    void quant_tiled(const uint16_t* T, int N, int K, int8_t*& q, float*& sc);
    template <int MODE> void gemvt8(const int8_t* T, const float* sc, int N, int K, int KS, const float* x0, float* y0, int end0, const float* x1,
                                    float* y1, int end1, const float* x2, float* y2, float cap = 0.f);
    bool i8_ = std::getenv("INK_I8") && std::atoi(std::getenv("INK_I8")) == 1;
    bool i8v_ = i8_ && !std::getenv("INK_NO_I8V");   // verify (2..8 rows) dense projections: b70::launch_fp8_smallm on int8
    int8_t* unR_ = nullptr;
    int8_t* rowq(const int8_t* tiled, int N, int K, int Kp);
    float* projAll_ = nullptr;   // verify, sliding visits: [8][NA + NB + NC] from one INT8 launch
    float* attpart_ = nullptr; size_t attpart_n_ = 0;   // verify attention key-split partials
    float* dpart_ = nullptr;   // drafter full-attention key-split partials [64 slices][8 rows][24 heads][130]
    bool post_bias_done_ = false;   // this visit's bias table came from InkPost
    bool route_deferred_ = false;   // verify rows: experts_small does the router top-k (InkRouteGrp)
    int nr_in_ = -1;                // 2..8 rows: the MLP norm's input row when InkNormRoute does norm + router + top-k
    // two cards, decode / verify: the exchange's add is done by the next reader (InkResid / InkMlpConv) -- the peer's
    // partial (pinned host slot) is added as the row is read; set by allreduce, consumed (cleared) by the reader
    const float* peer_in_ = nullptr;
    bool fold_add_ = false;
    void split_proj(int NA, int NB, int NC, int M);
    bool i8_small(const int8_t* W, const float* S, int r0, int n, int Kp, const uint16_t* X, float* Y, int M);
    // INK_GSM=1: decode / verify dense projections through Grimoire's own small-M ESIMD kernels (libgrimoire_gemm:
    // launch_bf16_smallm, the Qwen / Ornith decode + verify path) on the row-major BF16 weights
    bool gsm_ = std::getenv("INK_GSM") && std::atoi(std::getenv("INK_GSM")) == 1;
    bool gsm_dense(const uint16_t* W, int N, int K, const uint16_t* X, float* Y, int M);
    bool gsmv_ = !std::getenv("INK_NO_GSMV");   // verify router + gate down-projections: b70::launch_bf16_smallm
    bool i4_ = std::getenv("INK_I4") && std::atoi(std::getenv("INK_I4")) == 1;
    bool want_logits_ = false, last_raw_ = false;   // last_raw_: the recorded / last run left raw INT4 logits   // a caller reads logits_: keep them softcapped (no raw INT4 logits)
    int i4parts_ = std::getenv("INK_I4_PARTS") ? std::atoi(std::getenv("INK_I4_PARTS")) : 7;
    int kp_ = 0;                      // padded hidden for the INT4 kernels
    uint16_t *xpad_ = nullptr, *xpadU_ = nullptr;   // padded bf16 inputs [3][8][kp_], [8][kp_]
    Q4 un4_;
    Q4 quant4(const uint16_t* src, int N, int K);
    // INK_IMATRIX=<gguf>: importance per input channel (llama.cpp imatrix) for the INT4 rounding; parts = row counts
    // with their GGUF tensor name ("" = none)
    Q4 quant4(const uint16_t* src, int N, int K, const std::vector<std::pair<int, std::string>>& parts);
    std::unique_ptr<b70::ImportanceMatrix> imx_;
    bool i4_gemv(const Q4& w, int r0, int n, const uint16_t* X, float* Y, int M);
    template <int MODE> void gemvt(const uint16_t* T, int N, int K, int KS, const float* x0, float* y0, int end0, const float* x1, float* y1, int end1,
                                   const float* x2, float* y2);
    // tiled, M <= 8 rows: x rows at ldx; segment outputs y0/y1/y2 with their own row pitch; rows >= nvalid not written
    template <int MODE> void gemvtm(const uint16_t* T, int N, int K, int KS, int M, const float* x0, const float* x1, const float* x2, size_t ldx,
                                    float* y0, size_t ld0, int end0, float* y1, size_t ld1, int end1, float* y2, size_t ld2, int nvalid,
                                    float cap = 0.f);
    uint16_t* unembedT_ = nullptr;
    uint16_t* unembedFullT_ = nullptr;
    int8_t* unembedQ_ = nullptr;
    float* unembedS_ = nullptr;   // two cards + MTP: the drafter's full-vocab copy (tiled)
    void run(int M);
    void dense(const uint16_t* W, int N, int K, const float* x, size_t ldx, const uint16_t* xb, float* y, size_t ldy, int M, bool round);
    template <int MODE> void gemv(const uint16_t* W, int rows, int K, const float* x0, float* y0, int end0, const float* x1, float* y1, int end1,
                                  const float* x2, float* y2, float cap = 0.f);
    void mix(const MixBatch& b, int M, int m0 = 0);
    template <int NR> void mix_t(const MixBatch& b, int M, int m0);
    void mix_norm_p(const MNArgs& A, int M);
    template <int NR> void mix_norm_p_t(const MNArgs& A, int M);
    void mix_small(const MixBatch& b, int M, int m0);
    void resid_mix_norm(const uint16_t* aconv, float* ahist, int br, const MixJob& J, const uint16_t* nw, int nout);
    void rms(const NormBatch& b, int M, int m0 = 0);
    void gates(const GateBatch& b, const Layer& Ly, const int* ctrl, int M, const uint16_t* const* nw = nullptr, uint16_t* const* nout = nullptr,
               bool cat_done = false);
    void experts_decode(const Layer& Ly);
    void experts_prompt(const Layer& Ly, int M);
    void experts_combine(int M, int mr0, int mr1);
    int* troute_ = nullptr;   // the device-built expert plan's tile count
    // two cards, prompt rows: all-gathers (bf16-exact payloads) instead of fp32 all-reduces
    bool tp_ag_ = !std::getenv("INK_TP_AR_PREFILL");
    bool xrow_ = false;                          // experts_prompt: only this card's rows [xr0_, xr1_), every expert
    int xr0_ = 0, xr1_ = 0;
    float* aoutF_ = nullptr; uint16_t *aoutFb_ = nullptr, *peer16_ = nullptr, *xg16_ = nullptr;
    void xchg_bytes(const void* src, size_t nmine, void* dst, size_t npeer);
    const void* seg_xchg(const void* src, size_t bytes);   // recording a two-card step: bytes out, the peer's in
    void dequant_used(PackedFormat f, int N, int K, const uint8_t* pay, const uint8_t* scl, size_t rb, size_t sb, int nu, int outer_at, uint16_t* dst, int u0 = 0);
    void hist_update(float* hist, const float* src, size_t ld, int n, int M);
    void hist_update_v(int slot, int kind, const float* src, size_t ld, int n, int M);
    // small-M (verify) path
    struct SlotPtrs { float* ring[4]; int n[4]; };
    bool verify_ = false, all_logits_ = false, mtp_ = false;
    float *vbuf_ = nullptr, *actS_ = nullptr, *dbufS_ = nullptr, *logitsM_ = nullptr;
    // several users (docs/inkling-batched-verify-plan.md): the verify kernels read each user's slots from a device table
    // and each row's block from blk_ (graphs bake host values, so nothing per user is a kernel argument)
public:
    static constexpr int kMaxSeq = 8, kMaxRows = 64;
    struct SeqSlot { uint16_t *kc = nullptr, *vc = nullptr; float *ks = nullptr, *vs = nullptr, *vz = nullptr;
                     float *khist = nullptr, *vhist = nullptr, *ahist = nullptr, *mhist = nullptr; };
private:
    SeqSlot* seqtab_ = nullptr;   // device [kMaxSeq][S_.size()]
    int* blk_ = nullptr;          // device: [0] blocks, [1 + 4 b ..] {user, first row, rows, first position}, [64 + r] block of row r
    int blk_h_[128] = {};         // host copy of the last blocks written
    int* blkp_[4] = {};           // pinned copies of the block tables (set_blocks), used in turn
    int blkpi_ = 0;
    int* tokh_ = nullptr;         // pinned verify-row tokens (mtp_step_multi)
    void set_blocks_one(int M, int p);   // one user's M verify rows at positions p..
    float *logitsR_ = nullptr, *amxm_v_ = nullptr; int* amxm_i_ = nullptr;
    float *tkv_ = nullptr, *tkpv_ = nullptr; int *tki_ = nullptr, *tkpi_ = nullptr;   // top-KC: final [8][KC], partial [8][64][KC]
    const float* vlog_ = nullptr; int vlog_ld_ = 0, vlog_n_ = 0, vlog_base_ = 0; float vlog_cap_ = 0.f;   // where the verify rows' logits are
    void topk_rows(const float* lg, int ld, int V, int n, int base, float cap, int kk = KC);   // kk best kept (rest -inf)
    const Samp* dsp_ = nullptr;         // set while mtp_step_s drafts: draft tokens sampled from q
    std::mt19937_64* drng_ = nullptr;
    Dist dq_[7];                        // q of each sampled draft
    Dist udq_[kMaxSeq * 7];             // several users: each sampled user's q (7 drafts a user)
    float scv_[kMaxRows * KC];          // several users: every verify row's top-KC (sampled users' acceptance)
    int sci_[kMaxRows * KC];
    int dtok_h_[8] = {};
    int dmax_ = 7, dn_ = 7;             // drafts asked for / produced by the last draft_block
    int last_rows_ = 8;
    // sampled drafts: stop drafting once the product of q(d) over the block falls below this (INK_DRAFT_TAU, 0 = off);
    // the verify then runs drafts + 1 rows (INK_VROWS = fixed rows 2..8)
    double dtau_ = std::getenv("INK_DRAFT_TAU") ? std::atof(std::getenv("INK_DRAFT_TAU")) : 0.25;   // MEASURED 11-24 (BetterBench, 2 cards): 0.15..0.5 flat at 123-125 tok/s vs 112 without
    int vrows_fix_ = std::getenv("INK_VROWS") ? std::max(2, std::min(8, std::atoi(std::getenv("INK_VROWS")))) : 8;
    void cands(int n, float* v, int* id);
  public:
    double mtp_ms_[3] = {0, 0, 0};   // INK_MTP_TIME: draft, verify, commit (host wall)
  private:   // INT8 verify unembed: raw logits, argmax partials
    void argmax_rows_cap(const float* lg, int ld, int V, int n, int* out, float* val, int base, float cap);
    uint16_t *xgS_ = nullptr, *actSb_ = nullptr;   // ESIMD verify experts: bf16 A rows in slot order, bf16 act
    SlotPtrs* slotptr_ = nullptr;
    int* g_info_ = nullptr;
    int* grpcnt_ = nullptr;      // verify rows: InkTopk's finished-row counter (the last row's work-group groups, then resets it)
    bool topk_grouped_ = false;  // this visit's InkTopk also built g_info_ (experts_small skips InkGroupP)
    template <int MODE> void gemvm(const uint16_t* W, int rows, int K, const float* x, size_t ldx, float* y, size_t ldy, int M, float cap = 0.f);
    void experts_small(const Layer& Ly, int M);
    void commit_verify(int p, int a);
    void commit_user(int u, int p, int a, int row0);   // commit_verify for user u's block (its rings, rows from row0)
    struct UBlock { int u, r0, M, p; };
    void set_blocks(const std::vector<UBlock>& bl);
    int user_ = 0;                                     // the active user
    bool full_drafts_ = false;                         // greedy drafts never cut short (several users: rows = 8 x users)
    bool cut_only_ = false;                            // with full_drafts_: the walk records where it would cut (dcut_)
    int dcut_ = 7;                                     // drafts before the cut (the last walk)
    double dconf_[7] = {};                             // the last walk's running confidence after each draft
    int ucut_[8] = {};
    uint16_t* dxb_ = nullptr; size_t dxbn_ = 0;   // dense(): bf16 rows of 9..31-row GEMM inputs
    // ---- EP pair (INK_EP): two one-card engines (every weight on each card) in one process, each verifying its own
    // users with every head; at each visit's MoE the cards swap their rows' MoE inputs (+ choices), each runs the
    // experts of one expert-id parity for both cards' rows, and they swap the partial sums back (row = bf(p0 + p1), the
    // two-card arithmetic).  Pinned host slots + device-side waits (no host in the step).  A card without rows this step
    // runs the expert half for the other card's rows (ep_assist).
    bool ep_ = false, ep_step_ = false, ep_moe_ = false;
    bool ep_use_ = true;     // this step exchanges with the peer (both cards' plans agree)
    int ep_mp_ = 0, ep_j_ = 0;
    float* epk_ = nullptr;   // this card's packed rows: [64][h + 64] (MoE input, 8 choices, 8 weights)
public:
    void ep_attach(int rank, TPX* x);
    int ep_handshake(int R);         // both cards: this step's rows out, the peer's rows back
    void ep_assist(int Mp);          // a card without rows: its expert half for the peer's Mp rows, every visit
    void ep_idle() { const int Rp = ep_handshake(0); if (Rp > 0 && Rp <= int(kMaxRows)) ep_assist(Rp); }   // a step without users
    void record_rows(const std::vector<int>& us, int R);
    bool ep() const { return ep_; }
    void set_ep_use(bool on) { ep_use_ = on; }
private:
    void experts_ep(const Layer& Ly, int M);
    // INK_SMALL_PROMPT_MOE=1 (opt-in): prompt chunks of 9..64 rows through the small-row expert kernels (experts_small,
    // the verify arithmetic) and the unfused glue (its fp32 MoE input).  MEASURED 12-02 one B70: a 27-token pass 89 ->
    // 70 ms; the short prompts' greedy texts change (prompt rows in the decode arithmetic), so not default
    static bool small_prompt_moe() {
        static const bool on = std::getenv("INK_SMALL_PROMPT_MOE") && std::atoi(std::getenv("INK_SMALL_PROMPT_MOE")) == 1;
        return on;
    }                                 // several users: each user's cut, confidences (f2_block_multi)
    double uconf_[8][7] = {};
    std::vector<std::vector<Slot>> uS_;                // each user's slots (host copies; S_ = the active user's)
    std::vector<int> upos_;
    std::vector<std::vector<uint16_t*>> uf2_;          // each user's drafter rings: kc, vc per drafter layer
    void argmax_rows(const float* lg, int V, int n, int* out);
    // DSpark drafter
    struct DLayer { uint16_t *Wqkv, *Wkvc, *Wo, *Wgu, *Wd, *nin, *npost, *qn, *kn, *knc, *dfn, *kc, *vc; bool sliding; int cap = 0;   // cap: K/V ring rows (sliding layers: 2048 >= window 1024 + 8)
                    int8_t *Q8[4] = {}; float* S8[4] = {}; int N8[4] = {}, K8[4] = {}, KP8[4] = {};   // INT8 qkv / o / gu / d (row-major, K padded)
                    int8_t* T8[4] = {}; };                                                          // the same, decode tiles
    struct Draft {
        std::shared_ptr<b70::SafeTensors> st;
        DLayer L[3];
        uint16_t *mask, *norm, *w1, *rnnW, *rnnB, *foldW, *mdfn;
        int8_t *foldQ = nullptr, *UR = nullptr; float *foldS = nullptr, *US = nullptr, *baseR = nullptr; uint16_t* finb = nullptr;   // INT8 drafter head
        uint16_t* xb8 = nullptr;   // INT8 drafter layers: bf16 padded input rows [8][<= 9216]
        float *alpha, *foldB;
        float *r, *x, *qkv, *att, *o, *gu, *act, *fin, *base, *state, *inp, *proj, *latent, *dlog, *frnn, *ctx, *kvc;
        uint16_t *ctxb, *bk, *bv;
        int* dtok;
    };
    Draft d_{};
    void dgemv8(const DLayer& L, int w, const float* x, float* y);   // drafter INT8 layer GEMV, 8 rows
    void mix_norm_taps(int alpha_row, const uint16_t* w, int m0, int rows, float* out, uint16_t* outb);
    void draft_commit(int p0, int m0, int rows);
    void draft_block(int t, int p);
    // DFlash2 drafter (tools/inkling2_df2.inc; INK_DFLASH2=<dir>): replaces the DSpark head when loaded
    struct F2W { int8_t* Q = nullptr; float* S = nullptr; int N = 0, K = 0, Kp = 0; Q4 q4; uint16_t* B = nullptr; };   // INT8 row-major, K padded to 512 (or INT4 / BF16)
    struct F2Layer {
        F2W qkv, o, gu, d, ca, cm;   // ca / cm: attention / MLP convolution kernel projections
        uint16_t *kvW = nullptr, *baseA = nullptr, *baseM = nullptr, *nin = nullptr, *npost = nullptr, *qn = nullptr, *kn = nullptr;
        uint16_t *kc = nullptr, *vc = nullptr;   // context K / V rings [cap][kv heads x 128]
    };
    struct F2 {
        bool ok = false;
        int L = 0, heads = 0, kvh = 0, inter = 0, win = 0, cap = 0, topk = 0, rank = 0, mask = 0;
        float eps = 1e-6f, theta = 1e4f, softcap = 30.f;
        std::vector<F2Layer> Ly;
        uint16_t *fcW = nullptr, *hnorm = nullptr, *norm = nullptr, *hpW = nullptr, *pred = nullptr, *succ = nullptr;
        float *maskE = nullptr, *r = nullptr, *x = nullptr, *xc = nullptr, *cp = nullptr, *qkv = nullptr, *att = nullptr, *o = nullptr;
        float *gu = nullptr, *act = nullptr, *fin = nullptr, *hp = nullptr, *sc = nullptr, *part = nullptr, *base = nullptr;
        uint16_t *xb = nullptr, *bk = nullptr, *bv = nullptr, *finb = nullptr;
        float *cat = nullptr, *ctx = nullptr, *ctxn = nullptr, *kv = nullptr;
        uint16_t *catb = nullptr, *ctxb = nullptr;
        int* cid = nullptr;
        float* cval = nullptr;
        float *hpU = nullptr, *scU = nullptr, *cvalU = nullptr;   // several users' pick (f2_pick_multi)
        int* cidU = nullptr;
    };
    static constexpr int kF2NS = 32;   // drafter attention: key slices per KV head
    F2 f2_{};
    std::shared_ptr<b70::SafeTensors> f2_st_;
    int f2h_id_[7 * 16] = {};
    float f2h_v_[7 * 16] = {}, f2h_sc_[7 * 16 * 16] = {};
    void load_df2(const std::string& dir);
    F2W f2_quant(const uint16_t* src, int N, int K);
    void f2_mm(const F2W& w, const float* x, int ldx, float* y, int M);
    void f2_embed(int tok, float* dst, int rows);
    void f2_block(int t, int p);
    void f2_layers(int U, const int* ts, const int* ps, const int* us);
    void f2_head(int U);
    void f2_pick(int t, int i);
    void f2_block_multi(int U, const int* ts, const int* ps, const int* us, int* out, int* dn,
                        const Samp* const* sps = nullptr, std::mt19937_64* const* rngs = nullptr, Dist* dqs = nullptr);
    void f2_commit(int p0, int m0, int rows);
    void f2_commit_multi(int n, const int* us, const int* p0s, const int* m0s, const int* rowss);
    void f2_walk(int t, const float* scb, const int* idb);
    // slots an expert entry of the small-M expert kernels holds: 16 past 8 verify rows (one weight read for an expert's
    // 9..16 rows) with INK_SM16=1, else 8
    static int sm_entry_slots(int M) {
        static const bool on = std::getenv("INK_SM16") && std::atoi(std::getenv("INK_SM16")) == 1;   // MEASURED 12-02 one B70 4 users: expert kernels 25.84 vs 25.67 ms a step (the repeat reads of an expert's second entry hit L2): opt-in
        return on && M > 8 ? 16 : 8;
    }
    void f2_pick_multi(int U, const int* ts, const Samp* const* sps, std::mt19937_64* const* rngs, int* out, int* dn, Dist* dqs);
    std::vector<int> f2m_id_; std::vector<float> f2m_v_, f2m_sc_;
  public:
    void load_drafter(const std::string& model_dir);   // INK_DFLASH2=<dir>: DFlash2, else the release's DSpark (mtp.safetensors)
    bool df2() const { return f2_.ok; }
};

// Loading runs in three parts so that a server can size the context to the card before taking its memory:
// load_dense (everything but the routed experts and the context-sized buffers), then (after the drafter, in the
// server) load_experts (on the card, replicated or split across two cards, or some layers in pinned system RAM) and
// alloc_context (KV caches and the buffers that grow with the context).  ctx_bytes() / expert_layer_bytes() say what
// the last two will take, exactly as they allocate it.
void Engine::load_dense() {
    const std::string root = "model.llm.";
    const int Q = c_.local.heads * c_.local.head_dim, K = c_.local.kv_heads * c_.local.head_dim;
    if (c_.full.heads * c_.full.head_dim != Q || c_.full.kv_heads * c_.full.head_dim != K || c_.full.head_dim != 128 || c_.local.head_dim != 128 ||
        c_.full.heads != c_.local.heads || c_.rel_dim != 16 || c_.conv != 4 || c_.top_k != 8 || c_.experts > 128 || h_ % 256 || c_.inter % 128)
        throw std::runtime_error("geometry outside this port (head_dim 128, d_rel 16, conv 4, top-8, <= 128 experts)");
    load_t0_ = std::chrono::steady_clock::now();
    en_ = c_.experts / world_; e0_ = rank_ * en_;
    vrows_ = c_.vocab / world_; v0_ = rank_ * vrows_; vvalid_ = std::max(0, std::min(vrows_, c_.output_vocab - v0_));
    if (c_.vocab % (16 * world_) || c_.experts % world_ || c_.local.kv_heads % world_) throw std::runtime_error("two-card split");
    embed_ = up<uint16_t>(root + "embed.weight");
    embed_norm_ = up<uint16_t>(root + "embed_norm.weight");
    {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(host(root + "unembed.weight")) + size_t(v0_) * h_;
        unembed_ = dev_.alloc<uint16_t>(size_t(vrows_) * h_);
        q_.memcpy(unembed_, src, size_t(vrows_) * h_ * 2).wait();
        unembedT_ = tiled(src, vrows_, h_);
        if (i8_) quant_tiled(unembedT_, vrows_, h_, unembedQ_, unembedS_);
        if (i8v_) unR_ = rowq(unembedQ_, vrows_, h_, (h_ + 511) / 512 * 512);
        if (i4_ && (i4parts_ & 4)) un4_ = quant4(src, vrows_, h_, {{vrows_, "output.weight"}});
    }
    fnorm_ = up<uint16_t>(root + "norm.weight");
    oquery_ = up<float>(root + "attn_res.output_query");
    xq_ = up<float>(root + "middle_cycle_cross_pass_queries");
    xkv_ = up<float>(root + "middle_cycle_cross_pass_kv_queries");
    L_.resize(c_.layers);
    std::vector<uint16_t> stage;
    for (int i = 0; i < c_.layers; ++i) {
        Layer& Ly = L_[i];
        const auto s = root + "layers." + std::to_string(i) + ".";
        const auto t = s + "attn.";
        Ly.sliding = c_.sliding[i];
        Ly.loop = i >= c_.loop_start && i < c_.loop_end;
        const auto& a = Ly.sliding ? c_.local : c_.full;
        const int H = a.heads / world_, KVH = a.kv_heads / world_, R = c_.rel_dim, D = a.head_dim;
        const int h0 = rank_ * H, kv0 = rank_ * KVH, Qr = H * D, Kr = KVH * D;
        struct Part { std::string name; int row0; int rows; int pad; };
        std::vector<Part> parts = {{t + "wq_du.weight", h0 * D, Qr, 0}, {t + "wr_du.weight", h0 * R, H * R, 0}, {t + "attn_sink_proj.weight", h0, H, 32 - H},
                                   {t + "gate_attn.weight", h0 * D, Qr, 0}, {t + "wk_dv.weight", kv0 * D, Kr, 0}};
        if (!Ly.sliding) parts.push_back({t + "k_sconv.weight_proj", kv0 * c_.conv, KVH * c_.conv, 0});
        parts.push_back({t + "wv_dv.weight", kv0 * D, Kr, 0});
        if (!Ly.sliding) parts.push_back({t + "v_sconv.weight_proj", kv0 * c_.conv, KVH * c_.conv, 0});
        Ly.NA = Qr + H * R + 32 + Qr;
        Ly.NB = Kr + (Ly.sliding ? 0 : KVH * c_.conv);
        Ly.NC = Ly.NB;
        if (H > 32 || Ly.NA % 16 || Ly.NB % 16) throw std::runtime_error("projection padding");
        stage.assign(size_t(Ly.NA + Ly.NB + Ly.NC) * h_, 0);
        int at = 0;
        for (auto& p : parts) {
            const auto* src = host(p.name);
            std::memcpy(stage.data() + size_t(at) * h_, src + size_t(p.row0) * h_ * 2, size_t(p.rows) * h_ * 2);
            at += p.rows + p.pad;
        }
        if (at != Ly.NA + Ly.NB + Ly.NC) throw std::runtime_error("projection layout");
        maxNA_ = std::max(maxNA_, Ly.NA); maxNB_ = std::max(maxNB_, Ly.NB);
        {   // one card's sizes (ppm)
            const int HF = a.heads, KVHF = a.kv_heads, QF = HF * D, KF = KVHF * D;
            Ly.NAF = QF + HF * R + 32 + QF; Ly.NBF = KF + (Ly.sliding ? 0 : KVHF * c_.conv); Ly.NCF = Ly.NBF;
            maxNAF_ = std::max(maxNAF_, Ly.NAF); maxNBF_ = std::max(maxNBF_, Ly.NBF);
        }
        Ly.Wp = dev_.alloc<uint16_t>(stage.size());
        q_.memcpy(Ly.Wp, stage.data(), stage.size() * 2).wait();
        Ly.WpT = tiled(stage.data(), Ly.NA + Ly.NB + Ly.NC, h_);
        if (i8_) quant_tiled(Ly.WpT, Ly.NA + Ly.NB + Ly.NC, h_, Ly.WpQ, Ly.WpS);
        if (i8v_) Ly.WpR = rowq(Ly.WpQ, Ly.NA + Ly.NB + Ly.NC, h_, (h_ + 511) / 512 * 512);
        if (i4_ && (i4parts_ & 1)) {
            const std::string b = "blk." + std::to_string(i) + ".";
            Ly.Wp4 = quant4(stage.data(), Ly.NA + Ly.NB + Ly.NC, h_, {{Ly.NA, b + "attn_q.weight"}, {Ly.NB, b + "attn_k.weight"}, {Ly.NC, b + "attn_v.weight"}});
        }
        if (world_ > 1 && tp_ag_) {   // the full Wo (bf16) for prompt rows (all-gathered head outputs)
            const size_t QF = size_t(a.heads) * D;
            Ly.WoF = dev_.alloc<uint16_t>(size_t(h_) * QF);
            q_.memcpy(Ly.WoF, host(t + "wo_ud.weight"), size_t(h_) * QF * 2).wait();
            if (i8v_ && QF % 512 == 0) {   // and in int8 (per row absmax / 127, round to nearest even: quant_tiled's rule)
                const uint16_t* src = reinterpret_cast<const uint16_t*>(host(t + "wo_ud.weight"));
                std::vector<int8_t> qv(size_t(h_) * QF);
                std::vector<float> sv(static_cast<size_t>(h_));
                for (int n = 0; n < h_; ++n) {
                    float mx = 0.f;
                    for (size_t k = 0; k < QF; ++k) mx = std::max(mx, std::fabs(bfw(src[size_t(n) * QF + k])));
                    const float sc = mx > 0.f ? mx / 127.f : 1.f;
                    sv[size_t(n)] = sc;
                    for (size_t k = 0; k < QF; ++k)
                        qv[size_t(n) * QF + k] = int8_t(std::min(127.f, std::max(-127.f, std::nearbyint(bfw(src[size_t(n) * QF + k]) / sc))));
                }
                Ly.WoFR = dev_.alloc<int8_t>(qv.size());
                Ly.WoFS = dev_.alloc<float>(sv.size());
                q_.memcpy(Ly.WoFR, qv.data(), qv.size());
                q_.memcpy(Ly.WoFS, sv.data(), sv.size() * sizeof(float)).wait();
            }
        }
        {   // this card's columns of the attention output projection
            const uint16_t* src = reinterpret_cast<const uint16_t*>(host(t + "wo_ud.weight"));
            std::vector<uint16_t> wo(size_t(h_) * Qr);
            for (int n = 0; n < h_; ++n) std::memcpy(wo.data() + size_t(n) * Qr, src + size_t(n) * Q + size_t(h0) * D, size_t(Qr) * 2);
            Ly.Wo = dev_.alloc<uint16_t>(wo.size());
            q_.memcpy(Ly.Wo, wo.data(), wo.size() * 2).wait();
            Ly.WoT = tiled(wo.data(), h_, Qr);
            if (i8_) quant_tiled(Ly.WoT, h_, Qr, Ly.WoQ, Ly.WoS);
            if (i8v_) Ly.WoR = rowq(Ly.WoQ, h_, Qr, (Qr + 511) / 512 * 512);
            if (i4_ && (i4parts_ & 2)) Ly.Wo4 = quant4(wo.data(), h_, Qr, {{h_, "blk." + std::to_string(i) + ".attn_output.weight"}});
        }
        Ly.Wr = up<uint16_t>(s + "mlp.gate.weight");
        Ly.WrT = tiled(reinterpret_cast<const uint16_t*>(host(s + "mlp.gate.weight")), c_.experts, h_);
        Ly.rbias = up<float>(s + "mlp.gate.bias");
        if (Ly.sliding) { Ly.nq = Ly.nk = Ly.nv = up<uint16_t>(s + "attn_norm.weight"); }
        else { Ly.nq = up<uint16_t>(s + "q_input_norm.weight"); Ly.nk = up<uint16_t>(s + "k_input_norm.weight"); Ly.nv = up<uint16_t>(s + "v_input_norm.weight"); }
        Ly.nm = up<uint16_t>(s + "mlp_norm.weight");
        Ly.qs = up<uint16_t>(t + "q_l2_clip.scale") + size_t(h0) * D;
        Ly.rs = up<uint16_t>(t + "rel_l2_clip.scale") + size_t(h0) * R;
        Ly.table = up<uint16_t>(t + "rel_logits_proj.proj");
        Ly.E = Ly.sliding ? c_.window : c_.rel_extent;
        Ly.kw = up<uint16_t>(t + (Ly.sliding ? "k_sconv.weight" : "k_sconv.static_w"));
        Ly.vw = up<uint16_t>(t + (Ly.sliding ? "v_sconv.weight" : "v_sconv.static_w"));
        if (Ly.sliding) { Ly.kw += size_t(kv0) * D * c_.conv; Ly.vw += size_t(kv0) * D * c_.conv; }
        Ly.koff = kv0 * D; Ly.kfull = a.kv_heads * D;
        Ly.qsB = Ly.qs - size_t(h0) * D; Ly.rsB = Ly.rs - size_t(h0) * R;
        Ly.kwB = Ly.sliding ? Ly.kw - size_t(kv0) * D * c_.conv : Ly.kw; Ly.vwB = Ly.sliding ? Ly.vw - size_t(kv0) * D * c_.conv : Ly.vw;
        Ly.aconv = up<uint16_t>(s + "attn_sconv.weight");
        Ly.mconv = up<uint16_t>(s + "mlp_sconv.weight");
        if (Ly.loop) {
            const char* names[4] = {"attn", "k", "v", "mlp"};
            for (int j = 0; j < 4; ++j) {
                const auto p = s + "controllers." + names[j] + ".";
                Ly.cdown[j] = up<uint16_t>(p + "down_weight");
                Ly.cdownT[j] = tiled(reinterpret_cast<const uint16_t*>(host(p + "down_weight")), c_.gate_rank, 2 * h_);
                Ly.cgain[j] = up<uint16_t>(p + "gain_weight");
                Ly.cforget[j] = up<uint16_t>(p + "forget_weight");
            }
        }
        Ly.fgu = ck_.layout[i].gate_up;
        Ly.fdn = ck_.layout[i].down;
        if (i) Ly.aq = up<float>(root + "attn_res.attn_queries." + std::to_string(i - 1));
        Ly.mq = up<float>(root + "attn_res.mlp_queries." + std::to_string(i));
        q_.wait();
    }
    S_.resize(c_.cache_slots());
    for (auto& v : visits_) {   // the conv histories (context-independent); the K / V caches come in alloc_context
        Slot& sl = S_[v.cache_slot];
        if (sl.khist) continue;
        sl.khist = dev_.zeros<float>(3 * size_t(K)); sl.vhist = dev_.zeros<float>(3 * size_t(K));
        sl.ahist = dev_.zeros<float>(3 * size_t(h_)); sl.mhist = dev_.zeros<float>(3 * size_t(h_));
    }
    load_rest();
}

// the routed experts of every layer: on the card (rep: every expert, else this card's half), or for the layers in
// `host` in pinned system RAM that the kernels read over PCIe (decode reads ~8 experts a visit from there)
void Engine::load_experts(bool rep, const std::vector<int>& host_layers) {
    rep_ = world_ > 1 && rep;
    we0_ = rep_ ? 0 : e0_; wen_ = rep_ ? c_.experts : en_; own_ = rep_ ? rank_ : -1;
    host_layers_ = host_layers;
    // NVFP4 experts in dword-major 16-row x 128-K tiles: every reader streams whole tiles (decode / verify / prompt).
    // MEASURED 11-27 (two B70, DFlash2, 262K): code 25.5 -> 23.6, chat 25.0 -> 23.2 ms a step, same tokens a step;
    // prompt 32K / 64K 5,577 / 5,023 -> 5,612 / 5,048 tok/s, same greedy tokens.  INK_EXPERT_TILES=0 = row-major.
    // Needs the Mini geometry and the default expert kernels (the debug paths INK_XEXP / INK_NO_SMES / INK_NO_NVES /
    // INK_EXP_ONEDNN read row-major): with one of them set the layout stays row-major.
    static const bool xexp = std::getenv("INK_XEXP") && std::atoi(std::getenv("INK_XEXP")) == 1;
    const char* tf = std::getenv("INK_EXPERT_TILES");
    const bool tile_experts = !(tf && std::strcmp(tf, "0") == 0) && h_ == 2304 && c_.inter == 1152 && !xexp &&
                              !std::getenv("INK_NO_SMES") && !std::getenv("INK_NO_NVES") && !std::getenv("INK_EXP_ONEDNN");
    std::vector<uint32_t> packed;
    for (int i = 0; i < c_.layers; ++i) {
        Layer& Ly = L_[i];
        const bool on_host = std::find(host_layers.begin(), host_layers.end(), i) != host_layers.end();
        const auto e = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
        Ly.tiled_experts = tile_experts && Ly.fgu == PackedFormat::NVFP4 && Ly.fdn == PackedFormat::NVFP4;
        {   // this card's experts [we0, we0 + wen)
            auto part = [&](const std::string& n, int rows, int K, int words_per_tile_row) {
                size_t nb;
                const uint8_t* src = host(n, &nb);
                const size_t per = nb / c_.experts, bytes = per * wen_;
                src += per * we0_;
                if (Ly.tiled_experts) {   // [rows][K] row-major -> tiles: 16 rows x 128 K, one dword per row in turn
                    const int words_per_row = (K / 128) * words_per_tile_row;
                    packed.resize(bytes / sizeof(uint32_t));
                    for (int r0 = 0; r0 < rows; r0 += 16)
                        for (int k = 0; k < K; k += 128) {
                            uint32_t* dst = packed.data() + ink::expert_tile_offset(r0, k, K, words_per_tile_row);
                            const int w0 = (k / 128) * words_per_tile_row;
                            for (int w = 0; w < words_per_tile_row; ++w)
                                for (int r = 0; r < 16; ++r)
                                    std::memcpy(dst + 16 * w + r, src + (size_t(r0 + r) * words_per_row + w0 + w) * sizeof(uint32_t), sizeof(uint32_t));
                        }
                    src = reinterpret_cast<const uint8_t*>(packed.data());
                }
                uint8_t* d;
                if (on_host) { d = dev_.alloc_host<uint8_t>(bytes); std::memcpy(d, src, bytes); }
                else {
                    d = dev_.alloc<uint8_t>(bytes);
                    q_.memcpy(d, src, bytes);
                    if (Ly.tiled_experts) q_.wait();   // the staging vector is reused by the next part
                }
                return d;
            };
            const int gu_rows = wen_ * 2 * c_.inter, dn_rows = wen_ * h_;
            Ly.gu = part(e + "w13_weight", gu_rows, h_, 16); Ly.gus = part(e + "w13_weight_scale", gu_rows, h_, 2);
            Ly.dn = part(e + "w2_weight", dn_rows, c_.inter, 16); Ly.dns = part(e + "w2_weight_scale", dn_rows, c_.inter, 2);
        }
        if (Ly.fgu == PackedFormat::NVFP4) {
            Ly.gua = up<float>(e + "w13_weight_amax"); Ly.gud = up<float>(e + "w13_weight_outer_scale_denominator");
            Ly.hgua = reinterpret_cast<const float*>(host(e + "w13_weight_amax"));
            Ly.hgud = reinterpret_cast<const float*>(host(e + "w13_weight_outer_scale_denominator"));
        }
        if (Ly.fdn == PackedFormat::NVFP4) {
            Ly.dna = up<float>(e + "w2_weight_amax"); Ly.dnd = up<float>(e + "w2_weight_outer_scale_denominator");
            Ly.hdna = reinterpret_cast<const float*>(host(e + "w2_weight_amax"));
            Ly.hdnd = reinterpret_cast<const float*>(host(e + "w2_weight_outer_scale_denominator"));
        }
        if (xexp && !xlut_) {
            // byte -> (lo nibble, hi nibble) bf16 pair of the 1x class {0.5,1,2,4} and of the 1.5x class {1,2,4} (x1.5 in q3)
            auto v = [](int n, int cls) -> uint32_t {
                const int mag = n & 7;
                const bool c3 = (mag & 1) && mag > 1;
                if (mag == 0 || c3 != (cls == 3)) return 0u;
                return uint32_t(0x3F00 + ((mag >> 1) << 7)) | ((n & 8) ? 0x8000u : 0u);
            };
            std::vector<uint32_t> L(512);
            for (int b = 0; b < 256; ++b) { L[b] = v(b & 15, 1) | (v(b >> 4, 1) << 16); L[256 + b] = v(b & 15, 3) | (v(b >> 4, 3) << 16); }
            xlut_ = dev_.alloc<uint32_t>(512);
            q_.memcpy(xlut_, L.data(), 512 * 4).wait();
        }
        if (xexp && Ly.fgu == PackedFormat::NVFP4 && Ly.fdn == PackedFormat::NVFP4) {
            const int I2 = 2 * c_.inter, hh = h_, II = c_.inter;
            if (rep_) throw std::runtime_error("INK_XEXP with replicated experts: not supported");
            Ly.guX = dev_.alloc<uint8_t>(size_t(en_) * I2 * hh / 2); Ly.gusX = dev_.alloc<uint8_t>(size_t(en_) * I2 * hh / 16);
            Ly.dnX = dev_.alloc<uint8_t>(size_t(en_) * hh * II / 2); Ly.dnsX = dev_.alloc<uint8_t>(size_t(en_) * hh * II / 16);
            ink_xexp_pack(q_, Ly.gu, Ly.gus, en_, I2, hh, Ly.guX, Ly.gusX);
            ink_xexp_pack(q_, Ly.dn, Ly.dns, en_, hh, II, Ly.dnX, Ly.dnsX);
        }
        q_.wait();
    }
}

// bytes of layer i's routed experts on one card: rep (or one card) = every expert, else this card's share
size_t Engine::expert_layer_bytes(int i, bool rep) const {
    const auto e = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
    const int n = (world_ == 1 || rep) ? c_.experts : c_.experts / world_;
    size_t b = 0;
    for (const char* t : {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}) {
        size_t nb;
        host(e + t, &nb);
        b += nb / c_.experts * n;
    }
    return b;
}
size_t Engine::expert_bytes_total(bool rep) const {
    size_t b = 0;
    for (int i = 0; i < c_.layers; ++i) b += expert_layer_bytes(i, rep);
    return b;
}
// The order in which INK_HOST_EXPERTS moves layers to system RAM: layers visited once (outside the loop) before the
// loop's (visited three times a token), larger layers first; decode reads the same share of a layer's bytes per visit.
std::vector<int> Engine::host_order() const {
    std::vector<int> o(c_.layers);
    for (int i = 0; i < c_.layers; ++i) o[i] = i;
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
        const bool la = a >= c_.loop_start && a < c_.loop_end, lb = b >= c_.loop_start && b < c_.loop_end;
        if (la != lb) return !la;
        return expert_layer_bytes(a, true) > expert_layer_bytes(b, true);
    });
    return o;
}

// Bytes alloc_context(limit, kv8) takes on this card (mirrors it line by line).
size_t Engine::ctx_bytes(int limit, int kvm) const {
    const size_t Kl = size_t(c_.local.kv_heads) * c_.local.head_dim / world_, KVHl = size_t(c_.local.kv_heads) / world_;
    size_t b = 0;
    std::vector<char> seen(S_.size(), 0);
    bool any8 = false;
    for (const auto& v : visits_) {
        if (seen[v.cache_slot]) continue;
        seen[v.cache_slot] = 1;
        const size_t cap = v.sliding ? std::min(limit, c_.window + mmax_) : limit;
        if (!v.sliding && kvm) { b += cap * Kl + (kvm == 2 ? cap * Kl / 2 : cap * Kl) + (kvm == 2 ? 3 : 2) * KVHl * kv8_capS(int(cap)) * 4; any8 = true; }
        else b += 2 * cap * Kl * 2;
        if (ppm_on_ && !kvm && ppm_mine(int(&v - visits_.data()))) b += 2 * cap * Kl * 2;   // ppm staging rows
    }
    const size_t nch = (size_t(limit) + 127) / 128, Hm = size_t(std::max(c_.local.heads, c_.full.heads));
    b += size_t(c_.local.heads) * limit * 4 + size_t(c_.local.heads) * nch * 2 * 4 + size_t(c_.local.heads) * nch * 128 * 4;
    b += attpart_floats(limit) * 4;
    b += size_t(mmax_) * Hm * std::max(c_.window, c_.rel_extent) * 2;                       // bias_
    b += 2 * size_t(mmax_) * h_ * 4 + size_t(mmax_) * c_.gate_rank * 2;                      // gate_g_ / gate_f_ / lowb_
    if (any8) b += 2 * size_t(limit) * Kl * 2;                                                 // prompt rows: bf16 widen copy
    for (const auto& L : d_.L) if (L.cap < 0) b += 2 * size_t(limit) * 1024 * 2;             // DSpark full layer (deferred)
    return b;
}
size_t Engine::attpart_floats(int limit) const {
    static const int nsmax = std::getenv("INK_ATT_NSMAX") ? std::max(8, std::atoi(std::getenv("INK_ATT_NSMAX"))) : 256;
    return size_t(std::min(nsmax, (limit + 15 + 32) / 32)) * std::max(c_.local.heads, c_.full.heads) * 8 * 130;
}

// The KV caches and every buffer sized by the context.  kv8: the full-attention visits keep int8 K / V (one fp32
// scale per kv head and row; ~half the bytes); prompt rows read them through a bf16 copy of the rows so far.
void Engine::alloc_context(int limit, int kvm) {
    if (ctx_ready_) throw std::runtime_error("alloc_context twice");
    if (limit < 1 || limit > c_.max_context) throw std::invalid_argument("bad context");
    limit_ = limit;
    kvm_ = kvm;
    const bool kv8 = kvm != 0;
    const size_t Kl = size_t(c_.local.kv_heads) * c_.local.head_dim / world_, KVHl = size_t(c_.local.kv_heads) / world_;
    for (auto& v : visits_) {
        Slot& sl = S_[v.cache_slot];
        if (sl.cap) continue;
        // A sliding ring must also hold the rows of a prompt chunk written before they are read.
        sl.win = v.sliding ? std::min(limit_, c_.window) : limit_;
        sl.cap = v.sliding ? std::min(limit_, c_.window + mmax_) : limit_;
        sl.kv8 = kv8 && !v.sliding;
        if (sl.kv8) {
            sl.capS = kv8_capS(sl.cap);
            sl.v4 = kvm == 2;
            sl.kc = reinterpret_cast<uint16_t*>(dev_.zeros<int8_t>(size_t(sl.cap) * Kl));
            sl.vc = reinterpret_cast<uint16_t*>(dev_.zeros<int8_t>(size_t(sl.cap) * (sl.v4 ? Kl / 2 : Kl)));
            sl.ks = dev_.zeros<float>(KVHl * sl.capS); sl.vs = dev_.zeros<float>(KVHl * sl.capS);
            if (sl.v4) sl.vz = dev_.zeros<float>(KVHl * sl.capS);
        } else {
            sl.kc = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl); sl.vc = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl);
            if (ppm_on_ && ppm_mine(int(&v - visits_.data()))) { sl.kc2 = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl); sl.vc2 = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl); }
        }
    }
    if (kvm) ppm_on_ = false;   // the pipeline prompt pass writes bf16 rows only
    scores_ = dev_.zeros<float>(size_t(c_.local.heads) * limit_);
    {
        const size_t nch = (size_t(limit_) + 127) / 128;
        att_stat_ = dev_.zeros<float>(size_t(c_.local.heads) * nch * 2);
        att_part_ = dev_.zeros<float>(size_t(c_.local.heads) * nch * 128);
    }
    // taken here instead of on first use, so the memory plan sees them
    attpart_n_ = attpart_floats(limit_);
    attpart_ = dev_.alloc<float>(attpart_n_);
    bias_ = dev_.alloc<uint16_t>(size_t(mmax_) * std::max(c_.local.heads, c_.full.heads) * std::max(c_.window, c_.rel_extent));
    gate_g_ = dev_.alloc<float>(size_t(mmax_) * h_); gate_f_ = dev_.alloc<float>(size_t(mmax_) * h_);
    lowb_ = dev_.alloc<uint16_t>(size_t(mmax_) * c_.gate_rank);
    if (kv8) { kvwk_ = dev_.alloc<uint16_t>(size_t(limit_) * Kl); kvwv_ = dev_.alloc<uint16_t>(size_t(limit_) * Kl); }
    for (auto& L : d_.L)   // DSpark: its full-attention layer's cache waited for the context
        if (L.cap < 0) { L.cap = limit_; L.kc = dev_.zeros<uint16_t>(size_t(L.cap) * 1024); L.vc = dev_.zeros<uint16_t>(size_t(L.cap) * 1024); }
    {   // user 0's row of the per-user slot table (the verify kernels read their caches and rings from it)
        std::vector<SeqSlot> t(size_t(kMaxSeq) * S_.size());
        for (size_t i = 0; i < S_.size(); ++i) {
            const Slot& sl = S_[i];
            t[i] = SeqSlot{sl.kc, sl.vc, sl.ks, sl.vs, sl.vz, sl.khist, sl.vhist, sl.ahist, sl.mhist};
        }
        seqtab_ = dev_.alloc<SeqSlot>(t.size());
        q_.memcpy(seqtab_, t.data(), t.size() * sizeof(SeqSlot));
    }
    q_.wait();
    ctx_ready_ = true;
}

void Engine::set_blocks_one(int M, int p) { set_blocks({UBlock{user_, 0, M, p}}); }

void Engine::set_blocks(const std::vector<UBlock>& bl) {
    if (bl.empty() || bl.size() > size_t(kMaxSeq)) throw std::runtime_error("set_blocks: 1..8 blocks");
    int b[128] = {};
    b[0] = int(bl.size());
    for (size_t i = 0; i < bl.size(); ++i) {
        const UBlock& B = bl[i];
        if (B.M < 1 || B.M > 8 || B.r0 < 0 || B.r0 + B.M > kMaxRows) throw std::runtime_error("set_blocks: rows");
        b[1 + 4 * i] = B.u; b[2 + 4 * i] = B.r0; b[3 + 4 * i] = B.M; b[4 + 4 * i] = B.p;
        for (int r = 0; r < B.M; ++r) b[64 + B.r0 + r] = int(i);
    }
    if (std::memcmp(b, blk_h_, sizeof(b)) == 0) return;
    std::memcpy(blk_h_, b, sizeof(b));
    // from pinned memory, four buffers in turn: a buffer is written again only four tables later, after the steps between
    // read its tokens back (final_tokens waits for the queue) -- no wait here
    if (!blkp_[0]) for (int j = 0; j < 4; ++j) { blkp_[j] = sycl::malloc_host<int>(128, q_.get_context()); if (!blkp_[j]) throw std::runtime_error("pinned blocks"); }
    blkpi_ = (blkpi_ + 1) & 3;
    std::memcpy(blkp_[blkpi_], b, sizeof(b));
    q_.memcpy(blk_, blkp_[blkpi_], sizeof(b));
}

void Engine::add_users(int n) {
    if (!ctx_ready_) throw std::runtime_error("add_users: after alloc_context");
    if (n < 1 || n > kMaxSeq) throw std::invalid_argument("add_users: 1..8 users");
    if (!uS_.empty()) throw std::runtime_error("add_users twice");
    if (n > 1 && !f2_.ok) throw std::runtime_error("several users: the DFlash2 drafter");
    uS_.assign(1, S_);
    upos_.assign(size_t(kMaxSeq), 0);
    upos_[0] = pos_;
    uf2_.assign(1, {});
    for (auto& L : f2_.Ly) { uf2_[0].push_back(L.kc); uf2_[0].push_back(L.vc); }
    if (n == 1) return;
    const size_t Kl = size_t(c_.local.kv_heads) * c_.local.head_dim / world_, KVHl = size_t(c_.local.kv_heads) / world_;
    const size_t Kh = size_t(c_.local.kv_heads) * c_.local.head_dim;   // conv ring width (load)
    const size_t nsl = S_.size();
    std::vector<SeqSlot> t(size_t(kMaxSeq) * nsl);
    q_.memcpy(t.data(), seqtab_, t.size() * sizeof(SeqSlot)).wait();
    const size_t KD = size_t(f2_.kvh) * 128;
    for (int u = 1; u < n; ++u) {
        std::vector<Slot> T = S_;   // the same geometry; the prompt staging rows (kc2 / vc2) are shared
        for (size_t i = 0; i < nsl; ++i) {
            Slot& sl = T[i];
            if (sl.khist) {
                sl.khist = dev_.zeros<float>(3 * Kh); sl.vhist = dev_.zeros<float>(3 * Kh);
                sl.ahist = dev_.zeros<float>(3 * size_t(h_)); sl.mhist = dev_.zeros<float>(3 * size_t(h_));
            }
            if (sl.cap) {
                if (sl.kv8) {
                    sl.kc = reinterpret_cast<uint16_t*>(dev_.zeros<int8_t>(size_t(sl.cap) * Kl));
                    sl.vc = reinterpret_cast<uint16_t*>(dev_.zeros<int8_t>(size_t(sl.cap) * (sl.v4 ? Kl / 2 : Kl)));
                    sl.ks = dev_.zeros<float>(KVHl * sl.capS); sl.vs = dev_.zeros<float>(KVHl * sl.capS);
                    if (sl.v4) sl.vz = dev_.zeros<float>(KVHl * sl.capS);
                } else {
                    sl.kc = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl); sl.vc = dev_.zeros<uint16_t>(size_t(sl.cap) * Kl);
                }
            }
            t[size_t(u) * nsl + i] = SeqSlot{sl.kc, sl.vc, sl.ks, sl.vs, sl.vz, sl.khist, sl.vhist, sl.ahist, sl.mhist};
        }
        uS_.push_back(T);
        std::vector<uint16_t*> f;
        for (size_t l = 0; l < f2_.Ly.size(); ++l) {
            f.push_back(dev_.zeros<uint16_t>(size_t(f2_.cap) * KD));
            f.push_back(dev_.zeros<uint16_t>(size_t(f2_.cap) * KD));
        }
        uf2_.push_back(f);
    }
    q_.memcpy(seqtab_, t.data(), t.size() * sizeof(SeqSlot));
    {   // the drafter's block rows for every user at once (f2_block_multi: 8 rows a user)
        F2& F = f2_;
        const size_t R8 = size_t(8) * n, H = size_t(h_);
        const int QD = F.heads * 128, QKV = QD + 2 * int(KD), I = F.inter, NG = h_ / 16;
        const int KPmax = std::max({(QD + 511) / 512 * 512, (I + 511) / 512 * 512, kp_});
        F.r = dev_.zeros<float>(R8 * H); F.x = dev_.zeros<float>(R8 * H); F.xc = dev_.zeros<float>(R8 * H);
        F.cp = dev_.zeros<float>(R8 * size_t(4 * NG)); F.qkv = dev_.zeros<float>(R8 * size_t(QKV)); F.att = dev_.zeros<float>(R8 * size_t(QD));
        F.o = dev_.zeros<float>(R8 * H); F.gu = dev_.zeros<float>(R8 * size_t(2 * I)); F.act = dev_.zeros<float>(R8 * size_t(I));
        F.fin = dev_.zeros<float>(R8 * H); F.base = dev_.zeros<float>(R8 * size_t(vrows_));
        F.xb = dev_.zeros<uint16_t>(R8 * size_t(KPmax)); F.bk = dev_.zeros<uint16_t>(R8 * KD); F.bv = dev_.zeros<uint16_t>(R8 * KD);
        F.finb = dev_.zeros<uint16_t>(R8 * size_t(kp_));
    }
    // the key-split attention's partials: one region a block (a block = one user's rows)
    attpart_n_ *= size_t(n);
    attpart_ = dev_.alloc<float>(attpart_n_);
    q_.wait();
    std::printf("users: %d (each its own K/V caches, conv rings and drafter rings; context %d tokens each)\n", n, limit_);
}

void Engine::use_user(int u) {
    if (uS_.empty()) { if (u != 0) throw std::runtime_error("use_user: add_users first"); return; }
    if (u < 0 || u >= int(uS_.size())) throw std::invalid_argument("use_user");
    if (u == user_) return;
    upos_[size_t(user_)] = pos_;
    S_ = uS_[u];
    pos_ = upos_[u];
    q_.fill(pos_d_, upos_[size_t(u)], 1);   // the value now (a pageable-memory copy could wait on the queue)
    for (size_t l = 0; l < f2_.Ly.size(); ++l) { f2_.Ly[l].kc = uf2_[u][2 * l]; f2_.Ly[l].vc = uf2_[u][2 * l + 1]; }
    user_ = u;
}

// ---- ppm: the pipeline prompt pass of two cards.  The TP engines read a prompt's chunks as a two-stage pipeline:
// card 0 runs visits [0, S) of every chunk with ALL heads (one card's arithmetic: one hand-over of the chunk's rows per
// chunk instead of ~96 exchanges), card 1 the rest.  Each card writes the kv heads it owns in the TP layout straight
// into its slots and the other card's heads into staging rows (kc2 / vc2); ppm_pack / ppm_unpack then hand those
// halves (and the convolution histories) to the card that owns them, so decode continues in the TP layout.
// MEASURED 11-30 (one B70 vs two, 16K): the TP prompt pass ran 3,419 tok/s on two cards against 3,578 on one -- the
// glue runs whole on both cards and every visit exchanges over PCIe.  Needs bf16 KV rows (INK_KV bf16) and the
// DFlash2 drafter (its context is the last 2,048 positions, read by the TP pass after the pipeline part).
void Engine::load_ppm(int S) {
    if (world_ != 2 || !tp_ag_) return;
    ppm_s_ = S;
    const std::string root = "model.llm.";
    std::vector<char> need(c_.layers, 0);
    for (int vi = 0; vi < n_visits(); ++vi) if (ppm_mine(vi)) need[visits_[vi].physical] = 1;
    std::vector<uint16_t> stage;
    for (int i = 0; i < c_.layers; ++i) {
        if (!need[i]) continue;
        Layer& Ly = L_[i];
        const auto t = root + "layers." + std::to_string(i) + ".attn.";
        const auto& a = Ly.sliding ? c_.local : c_.full;
        const int HF = a.heads, KVHF = a.kv_heads, R = c_.rel_dim, D = a.head_dim, QF = HF * D, KF = KVHF * D;
        struct Part { std::string name; int rows; int pad; };
        std::vector<Part> parts = {{t + "wq_du.weight", QF, 0}, {t + "wr_du.weight", HF * R, 0}, {t + "attn_sink_proj.weight", HF, 32 - HF},
                                   {t + "gate_attn.weight", QF, 0}, {t + "wk_dv.weight", KF, 0}};
        if (!Ly.sliding) parts.push_back({t + "k_sconv.weight_proj", KVHF * c_.conv, 0});
        parts.push_back({t + "wv_dv.weight", KF, 0});
        if (!Ly.sliding) parts.push_back({t + "v_sconv.weight_proj", KVHF * c_.conv, 0});
        stage.assign(size_t(Ly.NAF + Ly.NBF + Ly.NCF) * h_, 0);
        int at = 0;
        for (auto& p : parts) {
            std::memcpy(stage.data() + size_t(at) * h_, host(p.name), size_t(p.rows) * h_ * 2);
            at += p.rows + p.pad;
        }
        if (at != Ly.NAF + Ly.NBF + Ly.NCF) throw std::runtime_error("ppm projection layout");
        Ly.WpF = dev_.alloc<uint16_t>(stage.size());
        q_.memcpy(Ly.WpF, stage.data(), stage.size() * 2).wait();
    }
    ppm_on_ = true;
    // part A of card 0's hand-over: after the last visit before the split that writes PRE / PREV (its start)
    static const bool early = !(std::getenv("INK_PPM_EARLY") && std::atoi(std::getenv("INK_PPM_EARLY")) == 0);
    if (early && rank_ == 0)
        for (int vi = 0; vi < S; ++vi) if (visits_[vi].physical == c_.loop_start && (visits_[vi].pass == 0 || visits_[vi].has_message)) pa_vi_ = vi;
    pp_alloc(3 + kMaxBankRows + 2);   // + TAP0 / TAP1 (+ card 1's second stage buffer and copy queue)
}

// this card's stage visits: the other card's kv heads (staging rows) and the other half of the k / v convolution
// histories (one card's layout [3][K] after the pass), the attention / MLP convolution histories [3][h]
// the cache rows a hand-over moves: a full visit's [0, min(P, cap)); a window visit's last min(P, win) positions (all
// that later rows read), in ring order: one or two [ring index, count) runs
struct PpmSeg { size_t a, n; };
static int ppm_segs(const Slot& sl, bool sliding, int P, PpmSeg* sg) {
    if (!sliding) { sg[0] = {0, size_t(std::min(P, sl.cap))}; return 1; }
    const int n = std::min(P, sl.win), a = (P - n) % sl.cap;
    if (a + n <= sl.cap) { sg[0] = {size_t(a), size_t(n)}; return 1; }
    sg[0] = {size_t(a), size_t(sl.cap - a)};
    sg[1] = {0, size_t(n - (sl.cap - a))};
    return 2;
}

size_t Engine::ppm_pack_size(int P) const {
    const int Kh = c_.local.kv_heads * c_.local.head_dim / 2;
    size_t b = 0;
    for (int vi = 0; vi < int(visits_.size()); ++vi) {
        if (!ppm_mine(vi)) continue;
        PpmSeg sg[2];
        const int ns = ppm_segs(S_[visits_[vi].cache_slot], visits_[vi].sliding, P, sg);
        for (int k = 0; k < ns; ++k) b += 2 * sg[k].n * Kh * 2;
        b += 2 * 3 * size_t(Kh) * 4 + 2 * 3 * size_t(h_) * 4;
    }
    return b;
}

// this card's stage visits: the staging rows (the peer's kv heads), the peer's half of the k / v histories, the
// attention / MLP histories
void Engine::ppm_pack(int P, uint8_t* out) {
    const int K = c_.local.kv_heads * c_.local.head_dim, Kh = K / 2, kvo = rank_ * (c_.local.kv_heads / 2);
    const int okv = kvo == 0 ? c_.local.kv_heads / 2 : 0, D = c_.local.head_dim;
    size_t o = 0;
    q_.wait();
    for (int vi = 0; vi < n_visits(); ++vi) {
        if (!ppm_mine(vi)) continue;
        const Slot& sl = S_[visits_[vi].cache_slot];
        PpmSeg sg[2];
        const int ns = ppm_segs(sl, visits_[vi].sliding, P, sg);
        for (const uint16_t* src : {sl.kc2, sl.vc2})
            for (int k = 0; k < ns; ++k) { q_.memcpy(out + o, src + sg[k].a * Kh, sg[k].n * Kh * 2); o += sg[k].n * Kh * 2; }
        for (const float* hsrc : {sl.khist, sl.vhist})
            for (int e = 0; e < 3; ++e) { q_.memcpy(out + o, hsrc + size_t(e) * K + size_t(okv) * D, size_t(Kh) * 4); o += size_t(Kh) * 4; }
        q_.memcpy(out + o, sl.ahist, 3 * size_t(h_) * 4); o += 3 * size_t(h_) * 4;
        q_.memcpy(out + o, sl.mhist, 3 * size_t(h_) * 4); o += 3 * size_t(h_) * 4;
    }
    q_.wait();
}

// the peer's stage visits: its staging rows are this card's kv heads -> this card's TP slots; its history halves ->
// this card's TP layout [3][K / 2]; then this card's own stage visits: its k / v histories from one card's layout to
// the TP layout (its own heads), device copies in order (each source lies past the earlier destinations)
void Engine::ppm_unpack(const uint8_t* in, size_t n, int P) {
    const int K = c_.local.kv_heads * c_.local.head_dim, Kh = K / 2, kvo = rank_ * (c_.local.kv_heads / 2), D = c_.local.head_dim;
    size_t r = 0;
    for (int vi = 0; vi < n_visits(); ++vi) {
        if (ppm_mine(vi)) continue;
        const Slot& sl = S_[visits_[vi].cache_slot];
        PpmSeg sg[2];
        const int ns = ppm_segs(sl, visits_[vi].sliding, P, sg);
        size_t need = 2 * 3 * size_t(Kh) * 4 + 2 * 3 * size_t(h_) * 4;
        for (int k = 0; k < ns; ++k) need += 2 * sg[k].n * Kh * 2;
        if (r + need > n) throw std::runtime_error("ppm: short hand-over");
        for (uint16_t* dst : {sl.kc, sl.vc})
            for (int k = 0; k < ns; ++k) { q_.memcpy(dst + sg[k].a * Kh, in + r, sg[k].n * Kh * 2); r += sg[k].n * Kh * 2; }
        q_.memcpy(sl.khist, in + r, 3 * size_t(Kh) * 4); r += 3 * size_t(Kh) * 4;
        q_.memcpy(sl.vhist, in + r, 3 * size_t(Kh) * 4); r += 3 * size_t(Kh) * 4;
        q_.memcpy(sl.ahist, in + r, 3 * size_t(h_) * 4); r += 3 * size_t(h_) * 4;
        q_.memcpy(sl.mhist, in + r, 3 * size_t(h_) * 4); r += 3 * size_t(h_) * 4;
    }
    if (r != n) throw std::runtime_error("ppm: hand-over size");
    for (int vi = 0; vi < n_visits(); ++vi) {
        if (!ppm_mine(vi)) continue;
        const Slot& sl = S_[visits_[vi].cache_slot];
        for (float* hh : {sl.khist, sl.vhist})
            for (int e = 0; e < 3; ++e) {
                const size_t src = size_t(e) * K + size_t(kvo) * D, dst = size_t(e) * Kh;
                if (src != dst) q_.memcpy(hh + dst, hh + src, size_t(Kh) * 4);
            }
    }
    q_.wait();
}

size_t Engine::f2_ctx_size() const { return f2_.ok ? 2 * size_t(f2_.cap) * f2_.kvh * 128 * 2 * f2_.Ly.size() : 0; }
void Engine::f2_ctx_pack(uint8_t* out) {
    if (!f2_.ok) return;
    const size_t b = size_t(f2_.cap) * f2_.kvh * 128 * 2;
    size_t o = 0;
    q_.wait();
    for (const auto& L : f2_.Ly) { q_.memcpy(out + o, L.kc, b); q_.memcpy(out + o + b, L.vc, b); o += 2 * b; }
    q_.wait();
}
void Engine::f2_ctx_unpack(const uint8_t* in, size_t n) {
    if (!f2_.ok) return;
    const size_t b = size_t(f2_.cap) * f2_.kvh * 128 * 2;
    if (n != 2 * b * f2_.Ly.size()) throw std::runtime_error("ppm: drafter context size");
    size_t r = 0;
    for (const auto& L : f2_.Ly) { q_.memcpy(L.kc, in + r, b); q_.memcpy(L.vc, in + r + b, b); r += 2 * b; }
    q_.wait();
}

void Engine::print_loaded() const {
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0_).count();
    std::printf("loaded %d layers, %d visits, %.2f GiB on the device in %.1f s (prompt chunk %d rows, context %d, KV cache %s%s)\n",
                c_.layers, int(visits_.size()), dev_.bytes / 1073741824.0, s, mmax_, limit_, kv_name(kvm_),
                rep_ ? ", experts on both cards" : (world_ > 1 ? ", experts split" : ""));
    if (dev_.host_bytes)
        std::printf("experts of %zu layers in system RAM: %.2f GiB pinned (INK_HOST_EXPERTS)\n", host_layers_.size(), dev_.host_bytes / 1073741824.0);
}

void Engine::load_rest() {
    const int Q = c_.local.heads * c_.local.head_dim, K = c_.local.kv_heads * c_.local.head_dim;
    const size_t mm = size_t(mmax_), TK = size_t(c_.top_k);
    pool_ = dev_.zeros<float>(size_t(NROWS) * rs_);
    // MEASURED 12-01 one B70 4K: InkMix 82.8 -> 83.3, InkMixNormP 49.6 -> 50.0 ms (no gain: those kernels are latency
    // bound) for 302 MB of device memory: opt-in INK_BANKB=1
    if (std::getenv("INK_BANKB") && std::atoi(std::getenv("INK_BANKB")) == 1) bankb_ = dev_.zeros<uint16_t>(size_t(kMaxBankRows) * rs_);
    {   // two cards: room for one card's projection rows too (the pipeline prompt pass, ppm)
        const size_t na = std::max(maxNA_, world_ > 1 ? maxNAF_ : 0), nb = std::max(maxNB_, world_ > 1 ? maxNBF_ : 0);
        projA_ = dev_.zeros<float>(mm * na); projB_ = dev_.zeros<float>(mm * nb); projC_ = dev_.zeros<float>(mm * nb);
    }
    aout_ = dev_.zeros<float>(mm * Q); aoutb_ = dev_.zeros<uint16_t>(mm * Q);
    if (world_ > 1 && tp_ag_) { aoutF_ = dev_.zeros<float>(mm * Q); aoutFb_ = dev_.zeros<uint16_t>(mm * Q); peer16_ = dev_.zeros<uint16_t>(mm * std::max<size_t>(Q, h_)); xg16_ = dev_.zeros<uint16_t>(mm * h_); }
    xcat_ = dev_.zeros<float>(3 * mm * 2 * h_); xcatb_ = dev_.zeros<uint16_t>(3 * mm * 2 * h_);
    low_ = dev_.zeros<float>(3 * mm * c_.gate_rank);
    nb_ = dev_.zeros<uint16_t>(3 * mm * h_); nmb_ = dev_.zeros<uint16_t>(mm * h_);
    rlog_ = dev_.zeros<float>(mm * c_.experts);
    sel_ = dev_.zeros<int>(mm * TK); wts_ = dev_.zeros<float>(mm * TK);
    act_ = dev_.zeros<float>(TK * c_.inter);
    dbuf_ = dev_.zeros<float>(TK * h_);
    logits_ = dev_.zeros<float>(std::max(c_.output_vocab, c_.vocab));
    route_cnt_ = dev_.zeros<int>(16);
    {
        static const uint32_t mag[8] = {0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u};
        std::vector<uint32_t> L(256);
        for (int b = 0; b < 256; ++b) L[b] = (mag[b & 7] | ((b & 8) ? 0x8000u : 0u)) | ((mag[(b >> 4) & 7] | ((b & 0x80) ? 0x8000u : 0u)) << 16);
        nvlut_ = dev_.alloc<uint32_t>(256);
        q_.memcpy(nvlut_, L.data(), 256 * 4).wait();
        static const uint32_t mag16[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};   // 0 .5 1 1.5 2 3 4 6
        for (int b = 0; b < 256; ++b) L[b] = (mag16[b & 7] | ((b & 8) ? 0x8000u : 0u)) | ((mag16[(b >> 4) & 7] | ((b & 0x80) ? 0x8000u : 0u)) << 16);
        nvlut16_ = dev_.alloc<uint32_t>(256);
        q_.memcpy(nvlut16_, L.data(), 256 * 4).wait();
    }
    if (i4_ || i8v_) { kp_ = (h_ + 511) / 512 * 512; xpad_ = dev_.zeros<uint16_t>(size_t(3) * kMaxRows * kp_); xpadU_ = dev_.zeros<uint16_t>(size_t(kMaxRows) * kp_); }
    bestv_ = dev_.zeros<float>(kMaxRows);
    if (world_ > 1) {
        peer_ = dev_.zeros<float>(mm * h_);
        for (int k = 0; k < TPX::NS; ++k) {  // this card's outgoing slots, pinned in its own context
            tpx_->hb[rank_][k] = sycl::malloc_host<float>(mm * h_, q_.get_context());
            tpx_->ib[rank_][k] = sycl::malloc_host<float>(size_t(64) * h_, q_.get_context());
            if (k == 0 && seg_dev_on()) {
                tpx_->flg[rank_] = sycl::malloc_host<uint32_t>(size_t(256) * 16, q_.get_context());
                tpx_->ferr[rank_] = sycl::malloc_host<uint32_t>(16, q_.get_context());
                if (!tpx_->flg[rank_] || !tpx_->ferr[rank_]) throw std::runtime_error("pinned segment flags");
                std::memset(tpx_->flg[rank_], 0, size_t(256) * 16 * sizeof(uint32_t));
                std::memset(tpx_->ferr[rank_], 0, 16 * sizeof(uint32_t));
                epoch_d_ = dev_.zeros<uint32_t>(16);
            }
            if (!tpx_->hb[rank_][k] || !tpx_->ib[rank_][k]) throw std::runtime_error("pinned host exchange buffers");
        }
    }
    amx_v_ = dev_.zeros<float>(4096); amx_i_ = dev_.zeros<int>(4096);
    tok_ = dev_.zeros<int>(std::max<size_t>(mm, 8)); next_ = dev_.zeros<int>(kMaxRows); pos_d_ = dev_.zeros<int>(1);
    vbuf_ = dev_.zeros<float>(S_.size() * 4 * size_t(kMaxRows) * size_t(h_));
    blk_ = dev_.zeros<int>(128);
    actS_ = dev_.zeros<float>(512 * size_t(c_.inter)); dbufS_ = dev_.zeros<float>(512 * size_t(h_));   // 64 rows x top-8 slots
    xgS_ = dev_.zeros<uint16_t>(512 * size_t(h_)); actSb_ = dev_.zeros<uint16_t>(512 * size_t(c_.inter));
    logitsM_ = dev_.zeros<float>(8 * size_t(c_.output_vocab));
    if (i8v_) logitsR_ = dev_.zeros<float>(size_t(kMaxRows) * vrows_);
    if (i8v_) { int mx = 0; for (const auto& Ly : L_) mx = std::max(mx, Ly.NA + Ly.NB + Ly.NC); projAll_ = dev_.zeros<float>(size_t(kMaxRows) * mx); }
    amxm_v_ = dev_.zeros<float>(size_t(kMaxRows) * 64); amxm_i_ = dev_.zeros<int>(size_t(kMaxRows) * 64);
    tkv_ = dev_.zeros<float>(size_t(kMaxRows) * KC); tki_ = dev_.zeros<int>(size_t(kMaxRows) * KC);
    tkpv_ = dev_.zeros<float>(size_t(kMaxRows) * 64 * KC); tkpi_ = dev_.zeros<int>(size_t(kMaxRows) * 64 * KC);
    g_info_ = dev_.zeros<int>(4096);
    grpcnt_ = dev_.zeros<int>(16);
    {
        std::vector<SlotPtrs> sp(S_.size());
        for (size_t i = 0; i < S_.size(); ++i) {
            sp[i].ring[0] = S_[i].khist; sp[i].ring[1] = S_[i].vhist; sp[i].ring[2] = S_[i].ahist; sp[i].ring[3] = S_[i].mhist;
            sp[i].n[0] = K; sp[i].n[1] = K; sp[i].n[2] = h_; sp[i].n[3] = h_;
        }
        slotptr_ = dev_.alloc<SlotPtrs>(sp.size());
        q_.memcpy(slotptr_, sp.data(), sp.size() * sizeof(SlotPtrs)).wait();
    }
    if (mmax_ > 1) {
        inb_ = dev_.zeros<uint16_t>((mm * TK + 64) * h_);
        gather_ = dev_.zeros<int>(mm * TK); pairpos_ = dev_.zeros<int>(mm * TK);
        // expert scratch: row-major BF16 weights of one projection, fp32 GEMM rows, BF16 activations (+64 pad rows)
        const size_t R = mm * TK + 64;
        xs_ = ExpertScratch{dev_.alloc<uint32_t>(size_t(c_.inter) * h_), dev_.alloc<float>(R * std::max<size_t>(2 * c_.inter, h_)), dev_.alloc<bf16x>(R * c_.inter)};
        elist_ = sycl::malloc_host<float>(kTbl, q_.get_context());
        tbl_d_ = dev_.alloc<float>(kTbl);
        troute_ = dev_.zeros<int>(4);
    }
    q_.wait();
}

template <int MODE>
void Engine::gemv(const uint16_t* W, int rows, int K, const float* x0, float* y0, int end0, const float* x1, float* y1, int end1,
                  const float* x2, float* y2, float cap) {
    // Two rows per sub-group (segment ends are even, so both rows read the same input).
    const size_t pairs = (size_t(rows) + 1) / 2, groups = (pairs + 7) / 8;
    q_.parallel_for<InkGemv<MODE>>(sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const int r = 2 * (int(it.get_group(0)) * 8 + int(sg.get_group_linear_id()));
        if (r >= rows) return;
        const bool two = r + 1 < rows;
        const float* x = r < end0 ? x0 : (r < end1 ? x1 : x2);
        const uint16_t* w0 = W + size_t(r) * K;
        const uint16_t* w1 = two ? w0 + K : w0;
        const int l = int(sg.get_local_linear_id());
        float s0 = 0.f, s1 = 0.f;
        for (int k = l * 8; k < K; k += 128) {
            const sycl::vec<uint16_t, 8> u0 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w0 + k);
            const sycl::vec<uint16_t, 8> u1 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w1 + k);
            const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(x + k);
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(x + k + 4);
            s0 = sycl::fma(bfw(u0[0]), a[0], s0); s0 = sycl::fma(bfw(u0[1]), a[1], s0); s0 = sycl::fma(bfw(u0[2]), a[2], s0); s0 = sycl::fma(bfw(u0[3]), a[3], s0);
            s0 = sycl::fma(bfw(u0[4]), b[0], s0); s0 = sycl::fma(bfw(u0[5]), b[1], s0); s0 = sycl::fma(bfw(u0[6]), b[2], s0); s0 = sycl::fma(bfw(u0[7]), b[3], s0);
            s1 = sycl::fma(bfw(u1[0]), a[0], s1); s1 = sycl::fma(bfw(u1[1]), a[1], s1); s1 = sycl::fma(bfw(u1[2]), a[2], s1); s1 = sycl::fma(bfw(u1[3]), a[3], s1);
            s1 = sycl::fma(bfw(u1[4]), b[0], s1); s1 = sycl::fma(bfw(u1[5]), b[1], s1); s1 = sycl::fma(bfw(u1[6]), b[2], s1); s1 = sycl::fma(bfw(u1[7]), b[3], s1);
        }
        s0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
        s1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
        if (l < 2 && (l == 0 || two)) {
            const float s = l == 0 ? s0 : s1;
            const int rr = r + l;
            float* y = rr < end0 ? y0 + rr : (rr < end1 ? y1 + (rr - end0) : y2 + (rr - end1));
            if constexpr (MODE == 0) *y = bfr(s);
            else if constexpr (MODE == 1) *y = s;
            else { const float lin = bfr(s); *y = cap * sycl::tanh(lin / cap); }
        }
    });
}

uint16_t* Engine::tiled(const uint16_t* src, int N, int K) {
    if (N % 16 || K % 8) throw std::runtime_error("tiled: N % 16, K % 8");
    std::vector<uint16_t> T(size_t(N) * K);
    const size_t K8 = size_t(K) / 8;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) T[(((size_t(n) / 16) * K8 + k / 8) * 16 + n % 16) * 8 + k % 8] = src[size_t(n) * K + k];
    uint16_t* d = dev_.alloc<uint16_t>(T.size());
    q_.memcpy(d, T.data(), T.size() * 2).wait();
    return d;
}

Q4 Engine::quant4(const uint16_t* src, int N, int K) { return quant4(src, N, K, {{N, std::string()}}); }

Q4 Engine::quant4(const uint16_t* src, int N, int K, const std::vector<std::pair<int, std::string>>& parts) {
    const int Kp = (K + 511) / 512 * 512;
    if (!imx_ && std::getenv("INK_IMATRIX")) {
        imx_ = std::make_unique<b70::ImportanceMatrix>();
        std::string err;
        if (!imx_->load(std::getenv("INK_IMATRIX"), err)) throw std::runtime_error("INK_IMATRIX: " + err);
        std::printf("imatrix: %zu entries from %s\n", imx_->entries(), std::getenv("INK_IMATRIX"));
    }
    bool any = false;
    for (auto& p : parts) any = any || (imx_ && !p.second.empty() && imx_->find(p.second, K, false));
    if (any) {
        // each part quantized with its own importance (K padded with zero importance), rows concatenated
        std::vector<uint8_t> pay, sc, zz;
        int64_t rb = 0; int rs = 0; int r0 = 0;
        for (auto& p : parts) {
            std::vector<float> f(size_t(p.first) * Kp, 0.f), imp(Kp, 0.f);
            for (int n = 0; n < p.first; ++n)
                for (int k = 0; k < K; ++k) f[size_t(n) * Kp + k] = bfw(src[size_t(r0 + n) * K + k]);
            const float* iv = imx_ ? imx_->find(p.second, K) : nullptr;
            if (iv) std::copy(iv, iv + K, imp.begin());
            else std::fill(imp.begin(), imp.begin() + K, 1.f);
            const b70::PackedWeight pw = b70::quantize(f.data(), p.first, Kp, b70::Fmt::INT4, imp.data());
            rb = pw.row_bytes; rs = pw.row_scales;
            pay.insert(pay.end(), pw.payload.begin(), pw.payload.end());
            sc.insert(sc.end(), pw.scales_raw.begin(), pw.scales_raw.end());
            zz.insert(zz.end(), pw.zeros.begin(), pw.zeros.end());
            r0 += p.first;
        }
        if (r0 != N) throw std::runtime_error("quant4: parts do not cover the rows");
        Q4 w;
        w.N = N; w.K = Kp; w.rb = rb; w.rs = rs;
        w.pay = dev_.alloc<uint8_t>(pay.size()); w.sc = dev_.alloc<uint16_t>(sc.size() / 2); w.z = dev_.alloc<uint8_t>(std::max<size_t>(zz.size(), 1));
        q_.memcpy(w.pay, pay.data(), pay.size()); q_.memcpy(w.sc, sc.data(), sc.size());
        if (!zz.empty()) q_.memcpy(w.z, zz.data(), zz.size());
        q_.wait();
        return w;
    }
    std::vector<float> f(size_t(N) * Kp, 0.f);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) f[size_t(n) * Kp + k] = bfw(src[size_t(n) * K + k]);
    const b70::PackedWeight pw = b70::quantize(f.data(), N, Kp, b70::Fmt::INT4);
    Q4 w;
    w.N = N; w.K = Kp; w.rb = pw.row_bytes; w.rs = pw.row_scales;
    w.pay = dev_.alloc<uint8_t>(pw.payload.size());
    w.sc = dev_.alloc<uint16_t>(pw.scales_raw.size() / 2);
    w.z = dev_.alloc<uint8_t>(std::max<size_t>(pw.zeros.size(), 1));
    q_.memcpy(w.pay, pw.payload.data(), pw.payload.size());
    q_.memcpy(w.sc, pw.scales_raw.data(), pw.scales_raw.size());
    if (!pw.zeros.empty()) q_.memcpy(w.z, pw.zeros.data(), pw.zeros.size());
    q_.wait();
    return w;
}

// rows [r0, r0 + n) of an INT4 weight through GRIMOIRE's small-M ESIMD kernel (libgrimoire_gemm launch_int4_smallm_wide)
bool Engine::i4_gemv(const Q4& q4, int r0, int n, const uint16_t* X, float* Y, int M) {
    if (!q4.pay) return false;
    b70::QuantWeight w;
    w.fmt = b70::Fmt::INT4; w.N = n; w.K = q4.K; w.row_bytes = q4.rb; w.row_scales = q4.rs;
    w.payload = q4.pay + size_t(r0) * q4.rb;
    w.scales = q4.sc + size_t(r0) * q4.rs;
    w.zeros = q4.z + size_t(r0) * q4.rs;
    if (!b70::int4_smallm_wide_ok(w, M, X, Y)) {
        static bool told = false;
        if (!told) { told = true; std::printf("INK_I4: int4_smallm refused N=%d K=%d M=%d (falls back)\n", n, q4.K, M); }
        return false;
    }
    b70::launch_int4_smallm_wide(q_, w, reinterpret_cast<const bf16x*>(X), Y, M);
    return true;
}

// int8 tiles [N/16][K/8][16][8] -> row-major [N][Kp], zero padding past K (same values as the decode path)
int8_t* Engine::rowq(const int8_t* T, int N, int K, int Kp) {
    int8_t* d = dev_.alloc<int8_t>(size_t(N) * Kp);
    const size_t K8 = size_t(K) / 8;
    q_.parallel_for<InkRowQ>(sycl::range<1>(size_t(N) * Kp), [=](sycl::id<1> id) {
        const size_t r = id[0] / Kp, k = id[0] % Kp;
        d[id[0]] = k < size_t(K) ? T[(((r / 16) * K8 + k / 8) * 16 + r % 16) * 8 + k % 8] : int8_t(0);
    });
    q_.wait();
    return d;
}

void Engine::dgemv8(const DLayer& L, int w, const float* x, float* y) {
    const int K = L.K8[w], Kp = L.KP8[w];
    static const int i8m_d = std::getenv("INK_I8M") ? std::atoi(std::getenv("INK_I8M")) : 0;
    if (i8m_d > 0 && L.T8[w] &&
        ink_es_gemv_i8m(q_, InkI8MArgs{L.T8[w], L.S8[w], L.N8[w], K, 8, x, x, x, size_t(K), y, y, y, size_t(L.N8[w]), size_t(L.N8[w]),
                                       size_t(L.N8[w]), L.N8[w], L.N8[w], 1, 0.f}, i8m_d))
        return;
    uint16_t* xb = d_.xb8;
    q_.parallel_for<InkDXB>(sycl::range<1>(size_t(8) * Kp), [=](sycl::id<1> id) {
        const size_t m = id[0] / Kp, k = id[0] % Kp;
        xb[id[0]] = k < size_t(K) ? tobf(x[m * K + k]) : uint16_t(0);
    });
    if (!i8_small(L.Q8[w], L.S8[w], 0, L.N8[w], Kp, xb, y, 8)) throw std::runtime_error("drafter INT8 layer refused");
}

void Engine::split_proj(int NA, int NB, int NC, int M) {
    const float* src = projAll_;
    float *a = projA_, *b = projB_, *c = projC_;
    const int N = NA + NB + NC;
    q_.parallel_for<InkSplitP>(sycl::range<1>(size_t(M) * N), [=](sycl::id<1> id) {
        const int m = int(id[0] / N), r = int(id[0] % N);
        const float v = src[id[0]];
        if (r < NA) a[size_t(m) * NA + r] = v;
        else if (r < NA + NB) b[size_t(m) * NB + (r - NA)] = v;
        else c[size_t(m) * NC + (r - NA - NB)] = v;
    });
}

bool Engine::i8_small(const int8_t* W, const float* S, int r0, int n, int Kp, const uint16_t* X, float* Y, int M) {
    if (!W) return false;
    static const int abl = std::getenv("INK_ABL") ? std::atoi(std::getenv("INK_ABL")) : 0;
    if ((abl & 2) && verify_) return true;   // DEBUG ablation (wrong output): skip the verify rows' INT8 dense GEMVs
    if (M > 8) {   // several users' verify rows: one weight pass for up to 64 rows, launch_fp8_smallm's plan (same sums a row)
        if (M > kMaxRows || n % 16 || Kp % 512 || (reinterpret_cast<uintptr_t>(X) & 63) || (reinterpret_cast<uintptr_t>(Y) & 63)) return false;
        InkI8Seg sa{};
        sa.W = W + size_t(r0) * Kp; sa.S = S + r0; sa.Kp = Kp; sa.row_bytes = Kp; sa.M = M;
        sa.N = n; sa.e1 = n; sa.e2 = n;
        sa.X[0] = sa.X[1] = sa.X[2] = X; sa.Y[0] = sa.Y[1] = sa.Y[2] = Y;
        ink_i8_smallm_seg(q_, sa);
        return true;
    }
    b70::QuantWeight w;
    w.fmt = b70::Fmt::INT8; w.N = n; w.K = Kp; w.row_bytes = Kp; w.row_scales = 1;
    w.payload = reinterpret_cast<const uint8_t*>(W) + size_t(r0) * Kp;
    w.scales = S + r0;
    if (!b70::fp8_smallm_ok(w, M, X, Y)) {
        static bool told = false;
        if (!told) { told = true; std::printf("INK_I8V: fp8_smallm refused N=%d K=%d M=%d r0=%d (falls back)\n", n, Kp, M, r0); }
        return false;
    }
    b70::launch_fp8_smallm(q_, w, reinterpret_cast<const bf16x*>(X), Y, M);
    return true;
}

bool Engine::gsm_dense(const uint16_t* W, int N, int K, const uint16_t* X, float* Y, int M) {
    b70::QuantWeight w;
    w.fmt = b70::Fmt::BF16; w.N = N; w.K = K; w.payload = reinterpret_cast<const uint8_t*>(W); w.row_bytes = int64_t(K) * 2;
    if (!b70::bf16_smallm_ok(w, M, X, Y)) {
        static bool told = false;
        if (!told) { told = true; std::printf("INK_GSM: bf16_smallm refused N=%d K=%d M=%d (falls back)\n", N, K, M); }
        return false;
    }
    b70::launch_bf16_smallm(q_, w, reinterpret_cast<const bf16x*>(X), Y, M);
    return true;
}

// INK_I8=1 (opt-in; changes numerics): a tiled BF16 weight as int8 in the same tile order, scale = row absmax / 127,
// q = rne(w / scale).  Decode reads half the bytes of the BF16 tiles.
void Engine::quant_tiled(const uint16_t* T, int N, int K, int8_t*& qo, float*& so) {
    qo = dev_.alloc<int8_t>(size_t(N) * K);
    so = dev_.alloc<float>(N);
    int8_t* q = qo;
    float* sc = so;
    const size_t K8 = size_t(K) / 8;
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
        cgh.parallel_for<InkQuantT>(sycl::nd_range<1>(size_t(N) * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0);
            const int lid = int(it.get_local_id(0));
            auto at = [&](size_t k) { return (((r / 16) * K8 + k / 8) * 16 + r % 16) * 8 + k % 8; };
            float mx = 0.f;
            for (size_t k = lid; k < size_t(K); k += 256) mx = sycl::fmax(mx, sycl::fabs(bfw(T[at(k)])));
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            const float s = mx > 0.f ? mx / 127.f : 1.f;
            for (size_t k = lid; k < size_t(K); k += 256) q[at(k)] = int8_t(sycl::clamp(sycl::rint(bfw(T[at(k)]) / s), -127.f, 127.f));
            if (lid == 0) sc[r] = s;
        });
    });
    q_.wait();
}

template <int MODE>
void Engine::gemvt8(const int8_t* T, const float* sc, int N, int K, int KS, const float* x0, float* y0, int end0, const float* x1, float* y1,
                    int end1, const float* x2, float* y2, float cap) {
    const int tiles = N / 16, K8 = K / 8, per = K8 / KS;
    if (N % 16 || K8 % KS) throw std::runtime_error("gemvt8 geometry");
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(size_t(KS) * 16), cgh);
        cgh.parallel_for<InkGemvT8<MODE>>(sycl::nd_range<1>(size_t(tiles) * KS * 16, size_t(KS) * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int tile = int(it.get_group(0)), q = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int r0 = tile * 16;
            const float* x = r0 < end0 ? x0 : (r0 < end1 ? x1 : x2);
            const int8_t* w = T + size_t(tile) * K8 * 128 + lane * 8;
            float a0 = 0.f, a1 = 0.f;
            for (int ko = q * per; ko < (q + 1) * per; ++ko) {
                const sycl::vec<int8_t, 8> wv = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(w + size_t(ko) * 128);
                const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(x + ko * 8);
                const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(x + ko * 8 + 4);
                a0 = sycl::fma(float(wv[0]), a[0], a0); a1 = sycl::fma(float(wv[1]), a[1], a1);
                a0 = sycl::fma(float(wv[2]), a[2], a0); a1 = sycl::fma(float(wv[3]), a[3], a1);
                a0 = sycl::fma(float(wv[4]), b[0], a0); a1 = sycl::fma(float(wv[5]), b[1], a1);
                a0 = sycl::fma(float(wv[6]), b[2], a0); a1 = sycl::fma(float(wv[7]), b[3], a1);
            }
            float acc = a0 + a1;
            if (KS > 1) {
                red[q * 16 + lane] = acc;
                sycl::group_barrier(it.get_group());
                if (q == 0) { acc = 0.f; for (int t = 0; t < KS; ++t) acc += red[t * 16 + lane]; }
            }
            if (q == 0) {
                const int r = r0 + lane;
                acc *= sc[r];
                float* y = r < end0 ? y0 + r : (r < end1 ? y1 + (r - end0) : y2 + (r - end1));
                if constexpr (MODE == 0) *y = bfr(acc);
                else if constexpr (MODE == 1) *y = acc;
                else { const float lin = bfr(acc); *y = cap * sycl::tanh(lin / cap); }
            }
        });
    });
}

// Decode GEMV on the tiled layout (urakozz's lane-per-column idea): a sub-group owns 16 output
// columns, each lane one column; KS sub-groups split K and merge through SLM in a fixed order.
template <int MODE>
void Engine::gemvt(const uint16_t* T, int N, int K, int KS, const float* x0, float* y0, int end0, const float* x1, float* y1, int end1,
                   const float* x2, float* y2) {
    const int tiles = N / 16, K8 = K / 8, per = K8 / KS;
    if (N % 16 || K8 % KS) throw std::runtime_error("gemvt geometry");
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(size_t(KS) * 16), cgh);
        cgh.parallel_for<InkGemvT<MODE>>(sycl::nd_range<1>(size_t(tiles) * KS * 16, size_t(KS) * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int tile = int(it.get_group(0)), q = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int r0 = tile * 16;
            const float* x = r0 < end0 ? x0 : (r0 < end1 ? x1 : x2);
            const uint16_t* w = T + size_t(tile) * K8 * 128 + lane * 8;
            float a0 = 0.f, a1 = 0.f;
            for (int ko = q * per; ko < (q + 1) * per; ++ko) {
                const sycl::vec<uint16_t, 8> wv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w + size_t(ko) * 128);
                const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(x + ko * 8);
                const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(x + ko * 8 + 4);
                a0 = sycl::fma(bfw(wv[0]), a[0], a0); a1 = sycl::fma(bfw(wv[1]), a[1], a1);
                a0 = sycl::fma(bfw(wv[2]), a[2], a0); a1 = sycl::fma(bfw(wv[3]), a[3], a1);
                a0 = sycl::fma(bfw(wv[4]), b[0], a0); a1 = sycl::fma(bfw(wv[5]), b[1], a1);
                a0 = sycl::fma(bfw(wv[6]), b[2], a0); a1 = sycl::fma(bfw(wv[7]), b[3], a1);
            }
            float acc = a0 + a1;
            if (KS > 1) {
                red[q * 16 + lane] = acc;
                sycl::group_barrier(it.get_group());
                if (q == 0) { acc = 0.f; for (int t = 0; t < KS; ++t) acc += red[t * 16 + lane]; }
            }
            if (q == 0) {
                const int r = r0 + lane;
                float* y = r < end0 ? y0 + r : (r < end1 ? y1 + (r - end0) : y2 + (r - end1));
                if constexpr (MODE == 0) *y = bfr(acc);
                else *y = acc;
            }
        });
    });
}

template <int MODE>
void Engine::gemvtm(const uint16_t* T, int N, int K, int KS, int M, const float* x0, const float* x1, const float* x2, size_t ldx,
                    float* y0, size_t ld0, int end0, float* y1, size_t ld1, int end1, float* y2, size_t ld2, int nvalid, float cap) {
    const int tiles = N / 16, K8 = K / 8, per = K8 / KS;
    if (N % 16 || K8 % KS || M < 1 || M > 8) throw std::runtime_error("gemvtm geometry");
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(KS > 1 ? size_t(KS) * 16 * 8 : 1), cgh);
        cgh.parallel_for<InkGemvTM<MODE>>(sycl::nd_range<1>(size_t(tiles) * KS * 16, size_t(KS) * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int tile = int(it.get_group(0)), q = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int r0 = tile * 16;
            const float* x = r0 < end0 ? x0 : (r0 < end1 ? x1 : x2);
            const uint16_t* w = T + size_t(tile) * K8 * 128 + lane * 8;
            float acc[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = 0.f;
            for (int ko = q * per; ko < (q + 1) * per; ++ko) {
                const sycl::vec<uint16_t, 8> wv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w + size_t(ko) * 128);
                float wf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) wf[e] = bfw(wv[e]);
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (m < M) {
                        const float* xr = x + m * ldx + ko * 8;
                        const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(xr);
                        const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(xr + 4);
                        float s = acc[m];
                        s = sycl::fma(wf[0], a[0], s); s = sycl::fma(wf[1], a[1], s); s = sycl::fma(wf[2], a[2], s); s = sycl::fma(wf[3], a[3], s);
                        s = sycl::fma(wf[4], b[0], s); s = sycl::fma(wf[5], b[1], s); s = sycl::fma(wf[6], b[2], s); s = sycl::fma(wf[7], b[3], s);
                        acc[m] = s;
                    }
            }
            if (KS > 1) {
#pragma unroll
                for (int m = 0; m < 8; ++m) red[(q * 8 + m) * 16 + lane] = acc[m];
                sycl::group_barrier(it.get_group());
                if (q == 0)
#pragma unroll
                    for (int m = 0; m < 8; ++m) { float t = 0.f; for (int k = 0; k < KS; ++k) t += red[(k * 8 + m) * 16 + lane]; acc[m] = t; }
            }
            const int r = r0 + lane;
            if (q == 0 && r < nvalid) {
                float* y;
                size_t ld;
                if (r < end0) { y = y0 + r; ld = ld0; }
                else if (r < end1) { y = y1 + (r - end0); ld = ld1; }
                else { y = y2 + (r - end1); ld = ld2; }
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (m < M) {
                        if constexpr (MODE == 0) y[m * ld] = bfr(acc[m]);
                        else if constexpr (MODE == 1) y[m * ld] = acc[m];
                        else { const float lin = bfr(acc[m]); y[m * ld] = cap * sycl::tanh(lin / cap); }
                    }
            }
        });
    });
}

void Engine::dense(const uint16_t* W, int N, int K, const float* x, size_t ldx, const uint16_t* xb, float* y, size_t ldy, int M, bool round) {
    // full prompt chunks: oneDNN (faster; its per-M kernels are built once for M = chunk); any other row count:
    // the own BF16 GEMM, which needs no per-M setup (oneDNN cost ~450 ms on a new 512-row prompt)
    static const bool use_onednn = std::getenv("INK_DENSE_ONEDNN") != nullptr;
    if (M >= 32 && xb && !use_onednn && dense_pad_rows() > 0 && M >= dense_pad_rows() && M < mmax_ && dense_es_mode() != 2 &&
        ldy == size_t(N)) {
        b70::QuantWeight w;
        w.fmt = b70::Fmt::BF16; w.N = N; w.K = K; w.payload = reinterpret_cast<const uint8_t*>(W); w.row_bytes = int64_t(K) * 2;
        if (b70::gemm_fast_supported(w, mmax_)) { b70::launch_gemm_fast(q_, w, reinterpret_cast<const bf16x*>(xb), y, mmax_); return; }
    }
    if (M >= 32 && xb && !use_onednn && K % 32 == 0 && (M != mmax_ || dense_es_mode() == 2)) {
        if (ldy != size_t(N)) throw std::runtime_error("dense: output pitch must be N");
        if (dense_es_mode() >= 1) ink_dense_es(q_, W, N, K, xb, y, M);
        else ink_dense_bf16(q_, W, N, K, xb, y, M);
        return;
    }
    if (M >= 32 && xb) {
        b70::QuantWeight w;
        w.fmt = b70::Fmt::BF16; w.N = N; w.K = K; w.payload = reinterpret_cast<const uint8_t*>(W); w.row_bytes = int64_t(K) * 2;
        if (!b70::gemm_fast_supported(w, M) || ldy != size_t(N)) throw std::runtime_error("GEMM shape not supported");
        b70::launch_gemm_fast(q_, w, reinterpret_cast<const bf16x*>(xb), y, M);
        return;
    }
    // 9..31 rows (short prompts): the ESIMD GEMM of the 32-row path (weights read once) on a bf16 copy of x -- the norm
    // kernels write the bf16 GEMM input only from 32 rows.  MEASURED 12-02 one B70, a 27-token prompt pass: the 8-row
    // GEMVs below (every weight read ceil(M / 8) times, 1,152 launches) took 68 of 144 ms.  INK_DENSE_SMALL=0: old
    static const bool small_es = !(std::getenv("INK_DENSE_SMALL") && std::atoi(std::getenv("INK_DENSE_SMALL")) == 0);
    if (small_es && M > 8 && M < 32 && K % 32 == 0 && ldy == size_t(N) && dense_es_mode() >= 1 && !use_onednn) {
        if (!dxb_ || size_t(M) * K > dxbn_) {
            if (seg_rec_) throw std::runtime_error("dense: scratch during a recording");
            dxbn_ = 32 * std::max<size_t>(size_t(K), 8192);
            dxb_ = dev_.alloc<uint16_t>(dxbn_);
        }
        uint16_t* d = dxb_;
        const size_t lx = ldx;
        const int Kk = K;
        q_.parallel_for<InkDenseXb>(sycl::range<1>(size_t(M) * K), [=](sycl::id<1> i) {
            const size_t m = i[0] / size_t(Kk), k = i[0] % size_t(Kk);
            d[i[0]] = tobf(x[m * lx + k]);
        });
        ink_dense_es(q_, W, N, K, d, y, M);
        return;
    }
    if (M == 1) {
        if (round) gemv<0>(W, N, K, x, y, N, nullptr, nullptr, N, nullptr, nullptr);
        else gemv<1>(W, N, K, x, y, N, nullptr, nullptr, N, nullptr, nullptr);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int n = std::min(8, M - m0);
        if (round) gemvm<0>(W, N, K, x + m0 * ldx, ldx, y + m0 * ldy, ldy, n);
        else gemvm<1>(W, N, K, x + m0 * ldx, ldx, y + m0 * ldy, ldy, n);
    }
}

// M = 1: residual = sconv(z) (+ hidden, or a bank push of hidden), the MLP bank mix and, when nout >= 0, its norm --
// one work-group, three launches' work (InkResid + InkMixS + InkRms).  A thread writes RES / the bank row for its own
// elements and reads only those back, and every reduction runs in the separate kernels' order: same bits.
void Engine::resid_mix_norm(const uint16_t* aconv, float* ahist, int br, const MixJob& J, const uint16_t* nw, int nout) {
    float* pool = pool_;
    const int h = h_;
    const size_t RS = rs_;
    const float f = 1.f / std::sqrt(float(h));
    const int* posd = pos_d_;
    const int taps = c_.conv;
    const float cs = 1.f / std::sqrt(float(1 + c_.conv)), eps = c_.eps;
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(64 * 2 * kMixRows), cgh);
        sycl::local_accessor<float, 1> tot(sycl::range<1>(2 * kMixRows), cgh);
        cgh.parallel_for<InkRMN>(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = int(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int pos = *posd;
            // residual (InkResid, M = 1)
            for (int ch = lid; ch < h; ch += 1024) {
                const float* zr = pool + size_t(Z) * RS;
                const float x = bfr(zr[ch]);
                float sum = 0.f;
                for (int lag = 0; lag <= sycl::min(pos, taps - 1); ++lag) {
                    const float xl = lag == 0 ? x : ahist[size_t((pos - lag) % (taps - 1)) * h + ch];
                    sum += xl * bfw(aconv[ch * taps + taps - 1 - lag]);
                }
                const float out = bfr((x + sum) * cs);
                ahist[size_t(pos % (taps - 1)) * h + ch] = x;
                const float hid = pool[size_t(HID) * RS + ch];
                if (br >= 0) { pool[size_t(br) * RS + ch] = hid; pool[size_t(RES) * RS + ch] = out; }
                else pool[size_t(RES) * RS + ch] = out + hid;
            }
            // bank mix (InkMixS)
            const int n = J.n;
            float ss[kMixRows], qd[kMixRows];
#pragma unroll
            for (int r = 0; r < kMixRows; ++r) { ss[r] = 0.f; qd[r] = 0.f; }
            for (int i = lid; i < h; i += 1024) {
                const float qv = J.query[i];
#pragma unroll
                for (int r = 0; r < kMixRows; ++r)
                    if (r < n) { const float v = pool[size_t(J.rows[r]) * RS + i]; ss[r] = sycl::fma(v, v, ss[r]); qd[r] = sycl::fma(qv, v, qd[r]); }
            }
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) {
                    const float a = sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
                    const float c = sycl::reduce_over_group(sg, qd[r], sycl::plus<float>());
                    if (lane == 0) { red[sgid * 2 * kMixRows + r] = a; red[sgid * 2 * kMixRows + kMixRows + r] = c; }
                }
            sycl::group_barrier(it.get_group());
            if (lid < 2 * kMixRows) { float t = 0.f; for (int g = 0; g < 64; ++g) t += red[g * 2 * kMixRows + lid]; tot[lid] = t; }
            sycl::group_barrier(it.get_group());
            float inv[kMixRows], sc[kMixRows];
            float high = -INFINITY;
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) { inv[r] = 1.f / sycl::sqrt(tot[r] / float(h) + 1e-6f); sc[r] = tot[kMixRows + r] * inv[r] * f; high = sycl::fmax(high, sc[r]); }
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) { sc[r] = sycl::exp(sc[r] - high); sum += sc[r]; }
            float* out = pool + size_t(J.out) * RS;
            float o3[3];
            float nss = 0.f;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int i = lid + t * 1024;
                o3[t] = 0.f;
                if (i >= h) continue;
                float o = 0.f;
#pragma unroll
                for (int r = 0; r < kMixRows; ++r)
                    if (r < n) o += (pool[size_t(J.rows[r]) * RS + i] * inv[r]) * (sc[r] / sum);
                out[i] = o;
                o3[t] = o;
                nss += o * o;
            }
            if (nout < 0) return;
            // its norm (InkRms, M = 1: the same per-thread sum and group reduction)
            nss = sycl::reduce_over_group(it.get_group(), nss, sycl::plus<float>());
            const float rr = 1.f / sycl::sqrt(nss / float(h) + eps);
            float* y = pool + size_t(nout) * RS;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int i = lid + t * 1024;
                if (i < h) y[i] = bfr((o3[t] * rr) * bfw(nw[i]));
            }
        });
    });
}

void Engine::mix_small(const MixBatch& b, int M, int m0) {
    float* pool = pool_;
    const int h = h_;
    const size_t RS = rs_;
    const float f = 1.f / std::sqrt(float(h));
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(64 * 2 * kMixRows), cgh);
        sycl::local_accessor<float, 1> tot(sycl::range<1>(2 * kMixRows), cgh);
        cgh.parallel_for<InkMixS>(sycl::nd_range<1>(size_t(b.count) * M * 1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gi = int(it.get_group(0));
            const MixJob& J = b.j[gi / M];
            const size_t mo = size_t(m0 + gi % M) * h;
            const int lid = int(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int n = J.n;
            float ss[kMixRows], qd[kMixRows];
#pragma unroll
            for (int r = 0; r < kMixRows; ++r) { ss[r] = 0.f; qd[r] = 0.f; }
            for (int i = lid; i < h; i += 1024) {
                const float qv = J.query[i];
#pragma unroll
                for (int r = 0; r < kMixRows; ++r)
                    if (r < n) { const float v = pool[size_t(J.rows[r]) * RS + mo + i]; ss[r] = sycl::fma(v, v, ss[r]); qd[r] = sycl::fma(qv, v, qd[r]); }
            }
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) {
                    const float a = sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
                    const float c = sycl::reduce_over_group(sg, qd[r], sycl::plus<float>());
                    if (lane == 0) { red[sgid * 2 * kMixRows + r] = a; red[sgid * 2 * kMixRows + kMixRows + r] = c; }
                }
            sycl::group_barrier(it.get_group());
            if (lid < 2 * kMixRows) { float t = 0.f; for (int g = 0; g < 64; ++g) t += red[g * 2 * kMixRows + lid]; tot[lid] = t; }
            sycl::group_barrier(it.get_group());
            float inv[kMixRows], sc[kMixRows];
            float high = -INFINITY;
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) { inv[r] = 1.f / sycl::sqrt(tot[r] / float(h) + 1e-6f); sc[r] = tot[kMixRows + r] * inv[r] * f; high = sycl::fmax(high, sc[r]); }
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < kMixRows; ++r)
                if (r < n) { sc[r] = sycl::exp(sc[r] - high); sum += sc[r]; }
            float* out = pool + size_t(J.out) * RS + mo;
            for (int i = lid; i < h; i += 1024) {
                float o = 0.f;
#pragma unroll
                for (int r = 0; r < kMixRows; ++r)
                    if (r < n) o += (pool[size_t(J.rows[r]) * RS + mo + i] * inv[r]) * (sc[r] / sum);
                out[i] = o;
            }
        });
    });
}

void Engine::mix(const MixBatch& b, int M, int m0) {
    // decode / verify rows: the 1024-thread kernel (more work-groups' worth of threads for few rows)
    static const bool verify_reg_mix = std::getenv("INK_MIX_REGV") != nullptr;   // 2..8 rows on the register (one-pass) kernel
    bool has_cat = false;   // the gate inputs (J.cat) are written by mix_t only
    for (int jx = 0; jx < b.count; ++jx) if (b.j[jx].cat[0]) has_cat = true;
    // verify rows of several users (up to 64): the 1024-thread kernel too (a work-group a (job, row): the same sums)
    if ((M * b.count < 64 || (verify_ && M <= kMaxRows)) && !(verify_reg_mix && M >= 2) && !has_cat) { mix_small(b, M, m0); return; }
    static const bool r5 = !(std::getenv("INK_MIX5") && std::atoi(std::getenv("INK_MIX5")) == 0);
    int nmax = 0;
    for (int jx = 0; jx < b.count; ++jx) nmax = std::max(nmax, b.j[jx].n);
    if (r5 && nmax <= 5) mix_t<5>(b, M, m0);
    else mix_t<kMixRows>(b, M, m0);
}

template <int NR>
void Engine::mix_t(const MixBatch& b, int M, int m0) {
    // prompt rows: one 256-thread work-group per (job, row); each thread keeps its <= 9 elements of every bank row in registers
    // prompt rows: one 256-thread work-group per (job, row); each thread keeps its <= 9 elements of every bank row in registers
    float* pool = pool_;
    const int h = h_;
    const size_t RS = rs_;
    const float f = 1.f / std::sqrt(float(h)), eps = c_.eps;
    const uint16_t* bb = bankb_;
    bool useb = bb != nullptr;   // every job's rows but the last are bank rows: read their bf16 copies
    for (int jx = 0; jx < b.count; ++jx) for (int r = 0; r + 1 < b.j[jx].n; ++r) if (b.j[jx].rows[r] < BANK0) useb = false;
    constexpr int WG = 256, PT = 9;
    if (h > WG * PT) throw std::runtime_error("mix: hidden > 2304");
    // jobs over the same rows (the message mixes, a full visit's q / k / v mixes): one work-group a row for all of
    // them (the rows read once, one barrier round for every job's reductions); each job's sums as InkMix's.
    // INK_MIXQ=0 = a work-group per (job, row)
    bool same = b.count >= 2 && !useb;
    for (int jx = 1; jx < b.count && same; ++jx) {
        if (b.j[jx].n != b.j[0].n) same = false;
        for (int r = 0; r < b.j[0].n && same; ++r) if (b.j[jx].rows[r] != b.j[0].rows[r]) same = false;
    }
    static const bool mixq_on = !(std::getenv("INK_MIXQ") && std::atoi(std::getenv("INK_MIXQ")) == 0);
    if (mixq_on && same) {
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> redS(sycl::range<1>(16 * NR), cgh);
            sycl::local_accessor<float, 1> redQ(sycl::range<1>(4 * 16 * NR), cgh);
            sycl::local_accessor<float, 1> totS(sycl::range<1>(NR), cgh);
            sycl::local_accessor<float, 1> totQ(sycl::range<1>(4 * NR), cgh);
            cgh.parallel_for<InkMixQT<NR>>(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int gi = int(it.get_group(0)), cnt = b.count;
                const size_t mo = size_t(m0 + gi) * h;
                const int lid = int(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
                const MixJob& J0 = b.j[0];
                const int n = J0.n;
                float v[NR][PT], ss[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    ss[r] = 0.f;
#pragma unroll
                    for (int t = 0; t < PT; ++t) {
                        const int i = lid + t * WG;
                        v[r][t] = (r < n && i < h) ? pool[size_t(J0.rows[r]) * RS + mo + i] : 0.f;
                        ss[r] = sycl::fma(v[r][t], v[r][t], ss[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    if (r < n) {
                        const float a = sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
                        if (lane == 0) redS[sgid * NR + r] = a;
                    }
                for (int jx = 0; jx < cnt; ++jx) {
                    const float* query = b.j[jx].query;
                    float qd[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        qd[r] = 0.f;
#pragma unroll
                        for (int t = 0; t < PT; ++t) {
                            const int i = lid + t * WG;
                            const float qv = i < h ? query[i] : 0.f;
                            qd[r] = sycl::fma(qv, v[r][t], qd[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < NR; ++r)
                        if (r < n) {
                            const float c = sycl::reduce_over_group(sg, qd[r], sycl::plus<float>());
                            if (lane == 0) redQ[(jx * 16 + sgid) * NR + r] = c;
                        }
                }
                sycl::group_barrier(it.get_group());
                if (lid < NR) { float t = 0.f; for (int g = 0; g < 16; ++g) t += redS[g * NR + lid]; totS[lid] = t; }
                else if (lid < NR + cnt * NR) {
                    const int q = lid - NR, jx = q / NR, r = q % NR;
                    float t = 0.f;
                    for (int g = 0; g < 16; ++g) t += redQ[(jx * 16 + g) * NR + r];
                    totQ[jx * NR + r] = t;
                }
                sycl::group_barrier(it.get_group());
                float inv[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) if (r < n) inv[r] = 1.f / sycl::sqrt(totS[r] / float(h) + 1e-6f);
                for (int jx = 0; jx < cnt; ++jx) {
                    const MixJob& J = b.j[jx];
                    float sc[NR];
                    float high = -INFINITY;
#pragma unroll
                    for (int r = 0; r < NR; ++r)
                        if (r < n) { sc[r] = totQ[jx * NR + r] * inv[r] * f; high = sycl::fmax(high, sc[r]); }
                    float sum = 0.f;
#pragma unroll
                    for (int r = 0; r < NR; ++r)
                        if (r < n) { sc[r] = sycl::exp(sc[r] - high); sum += sc[r]; }
                    float* out = pool + size_t(J.out) * RS + mo;
                    float ov[PT];
#pragma unroll
                    for (int t = 0; t < PT; ++t) {
                        const int i = lid + t * WG;
                        ov[t] = 0.f;
                        if (i >= h) continue;
                        float o = 0.f;
#pragma unroll
                        for (int r = 0; r < NR; ++r)
                            if (r < n) o += (v[r][t] * inv[r]) * (sc[r] / sum);
                        out[i] = o;
                        ov[t] = o;
                    }
                    if (J.cat[0]) {   // uniform per work-group
                        float sq = 0.f;
#pragma unroll
                        for (int t = 0; t < PT; ++t) if (lid + t * WG < h) sq += ov[t] * ov[t];
                        sq = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
                        const float ir = 1.f / sycl::sqrt(sq / float(h) + eps);
                        const size_t co = size_t(m0 + gi) * 2 * h;
#pragma unroll
                        for (int t = 0; t < PT; ++t) {
                            const int i = lid + t * WG;
                            if (i >= h) continue;
                            const uint16_t bv = tobf(bfr(ov[t] * ir));
#pragma unroll
                            for (int k = 0; k < 3; ++k) if (J.cat[k]) J.cat[k][co + i] = bv;
                        }
                    }
                }
            });
        });
        return;
    }
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16 * 2 * NR), cgh);
        sycl::local_accessor<float, 1> tot(sycl::range<1>(2 * NR), cgh);
        cgh.parallel_for<InkMixT<NR>>(sycl::nd_range<1>(size_t(b.count) * M * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            // row-major over the jobs: the jobs of one row are neighbours, so the bank rows they share (q / k / v
            // mixes, the four message mixes) come from DRAM once and from the cache for the other jobs
            const int gi = int(it.get_group(0)), cnt = b.count;
            const MixJob& J = b.j[gi % cnt];
            const size_t mo = size_t(m0 + gi / cnt) * h;
            const int lid = int(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int n = J.n;
            float v[NR][PT], qv[PT];
#pragma unroll
            for (int t = 0; t < PT; ++t) { const int i = lid + t * WG; qv[t] = i < h ? J.query[i] : 0.f; }
            float ss[NR], qd[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ss[r] = 0.f; qd[r] = 0.f;
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int i = lid + t * WG;
                    v[r][t] = (r < n && i < h) ? (useb && r + 1 < n ? bfw(bb[size_t(J.rows[r] - BANK0) * RS + mo + i]) : pool[size_t(J.rows[r]) * RS + mo + i]) : 0.f;
                    ss[r] = sycl::fma(v[r][t], v[r][t], ss[r]);
                    qd[r] = sycl::fma(qv[t], v[r][t], qd[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r)
                if (r < n) {
                    const float a = sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
                    const float c = sycl::reduce_over_group(sg, qd[r], sycl::plus<float>());
                    if (lane == 0) { red[sgid * 2 * NR + r] = a; red[sgid * 2 * NR + NR + r] = c; }
                }
            sycl::group_barrier(it.get_group());
            if (lid < 2 * NR) { float t = 0.f; for (int g = 0; g < 16; ++g) t += red[g * 2 * NR + lid]; tot[lid] = t; }
            sycl::group_barrier(it.get_group());
            float inv[NR], sc[NR];
            float high = -INFINITY;
#pragma unroll
            for (int r = 0; r < NR; ++r)
                if (r < n) { inv[r] = 1.f / sycl::sqrt(tot[r] / float(h) + 1e-6f); sc[r] = tot[NR + r] * inv[r] * f; high = sycl::fmax(high, sc[r]); }
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < NR; ++r)
                if (r < n) { sc[r] = sycl::exp(sc[r] - high); sum += sc[r]; }
            float* out = pool + size_t(J.out) * RS + mo;
            float ov[PT];
#pragma unroll
            for (int t = 0; t < PT; ++t) {
                const int i = lid + t * WG;
                ov[t] = 0.f;
                if (i >= h) continue;
                float o = 0.f;
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    if (r < n) o += (v[r][t] * inv[r]) * (sc[r] / sum);
                out[i] = o;
                ov[t] = o;
            }
            if (J.cat[0]) {   // uniform per work-group
                float sq = 0.f;
#pragma unroll
                for (int t = 0; t < PT; ++t) if (lid + t * WG < h) sq += ov[t] * ov[t];
                sq = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
                const float ir = 1.f / sycl::sqrt(sq / float(h) + eps);
                const size_t co = size_t(m0 + gi / cnt) * 2 * h;
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int i = lid + t * WG;
                    if (i >= h) continue;
                    const uint16_t bv = tobf(bfr(ov[t] * ir));
#pragma unroll
                    for (int k = 0; k < 3; ++k) if (J.cat[k]) J.cat[k][co + i] = bv;
                }
            }
        });
    });
}

template <int NR>
void Engine::mix_norm_p_t(const MNArgs& A, int M) {
    // one 256-thread work-group a row; a thread owns elements lid + t * 256 in every step (residual, mix, norm), so it
    // reads back only what it wrote.  Residual = InkResid's arithmetic, mix = InkMix's (rows, fma order, reductions),
    // norm = InkRms's formula; outputs bf16 only (prompt rows: the GEMMs, router and expert gather read bf16)
    float* pool = pool_;
    const int h = h_;
    const size_t RS = rs_;
    const float f = 1.f / std::sqrt(float(h)), eps = c_.eps;
    const int* posd = pos_d_;
    uint16_t* bb = bankb_;
    // the mixed rows but the last (the partial: HID / RES / PREV) are bank rows: their bf16 copies
    bool useb = bb != nullptr;
    for (int r = 0; r + 1 < A.n; ++r) if (A.rows[r] < BANK0) useb = false;
    constexpr int WG = 256, PT = 9;
    if (h > WG * PT) throw std::runtime_error("mix_norm_p: hidden > 2304");
    q_.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16 * 2 * NR), cgh);
        sycl::local_accessor<float, 1> tot(sycl::range<1>(2 * NR), cgh);
        // 128 registers (spills ~43): MEASURED 12-01 grf_size<256> 50 -> 86 ms a 4K pass (half the threads)
        cgh.parallel_for<InkMixNormPT<NR>>(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int m = int(it.get_group(0));
            const size_t mo = size_t(m) * h;
            const int lid = int(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            if (A.resid) {
                const int pos = *posd + m;
                const float* zr = pool + size_t(Z) * RS;
                const float* pz = A.pz;
                const float* hist = A.hist;
                const uint16_t* w = A.cw;
                auto zat = [&](int mm, int ch) { return pz ? bfr(zr[size_t(mm) * h + ch] + pz[size_t(mm) * h + ch]) : zr[size_t(mm) * h + ch]; };
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int ch = lid + t * WG;
                    if (ch >= h) continue;
                    const float x = bfr(zat(m, ch));
                    float sum = 0.f;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) {
                        const float xl = lag == 0 ? x : (m - lag >= 0 ? bfr(zat(m - lag, ch)) : hist[size_t(((pos - lag) % 3 + 3) % 3) * h + ch]);
                        if (lag <= pos) sum += xl * bfw(w[ch * 4 + 3 - lag]);
                    }
                    const float out = bfr((x + sum) * A.cs);
                    const size_t o = mo + ch;
                    const float hid = pool[size_t(HID) * RS + o];
                    if (A.br >= 0) { pool[size_t(A.br) * RS + o] = hid; pool[size_t(RES) * RS + o] = out; if (bb) bb[size_t(A.br - BANK0) * RS + o] = tobf(hid); }
                    else pool[size_t(RES) * RS + o] = out + hid;
                }
            }
            const int n = A.n;
            float v[NR][PT];
            float ss[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ss[r] = 0.f;
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int i = lid + t * WG;
                    v[r][t] = (r < n && i < h) ? (useb && r + 1 < n ? bfw(bb[size_t(A.rows[r] - BANK0) * RS + mo + i]) : pool[size_t(A.rows[r]) * RS + mo + i]) : 0.f;
                    ss[r] = sycl::fma(v[r][t], v[r][t], ss[r]);
                }
            }
            for (int j = 0; j < A.cnt; ++j) {
                const float* query = j == 0 ? A.query[0] : (j == 1 ? A.query[1] : A.query[2]);
                const uint16_t* nw = j == 0 ? A.nw[0] : (j == 1 ? A.nw[1] : A.nw[2]);
                uint16_t* yo = j == 0 ? A.nout[0] : (j == 1 ? A.nout[1] : A.nout[2]);
                float qd[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    qd[r] = 0.f;
#pragma unroll
                    for (int t = 0; t < PT; ++t) {
                        const int i = lid + t * WG;
                        const float qv = i < h ? query[i] : 0.f;
                        qd[r] = sycl::fma(qv, v[r][t], qd[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    if (r < n) {
                        const float a = sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
                        const float c = sycl::reduce_over_group(sg, qd[r], sycl::plus<float>());
                        if (lane == 0) { red[sgid * 2 * NR + r] = a; red[sgid * 2 * NR + NR + r] = c; }
                    }
                sycl::group_barrier(it.get_group());
                if (lid < 2 * NR) { float t = 0.f; for (int g = 0; g < 16; ++g) t += red[g * 2 * NR + lid]; tot[lid] = t; }
                sycl::group_barrier(it.get_group());
                float inv[NR], sc[NR];
                float high = -INFINITY;
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    if (r < n) { inv[r] = 1.f / sycl::sqrt(tot[r] / float(h) + 1e-6f); sc[r] = tot[NR + r] * inv[r] * f; high = sycl::fmax(high, sc[r]); }
                float sum = 0.f;
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    if (r < n) { sc[r] = sycl::exp(sc[r] - high); sum += sc[r]; }
                float o[PT];
                float sn = 0.f;
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int i = lid + t * WG;
                    o[t] = 0.f;
                    if (i >= h) continue;
                    float a = 0.f;
#pragma unroll
                    for (int r = 0; r < NR; ++r)
                        if (r < n) a += (v[r][t] * inv[r]) * (sc[r] / sum);
                    o[t] = a;
                    sn += a * a;
                }
                sn = sycl::reduce_over_group(it.get_group(), sn, sycl::plus<float>());
                const float rr = 1.f / sycl::sqrt(sn / float(h) + eps);
#pragma unroll
                for (int t = 0; t < PT; ++t) {
                    const int i = lid + t * WG;
                    if (i < h) yo[mo + i] = tobf(bfr((o[t] * rr) * bfw(nw[i])));
                }
            }
        });
    });
}

// the mixes have at most 5 rows here (a bank of <= 4 + the partial row): the 5-row form keeps its row values in registers
// (the 8-row form spilled ~43 registers at 128); the same arithmetic and order
void Engine::mix_norm_p(const MNArgs& A, int M) {
    static const bool r5 = !(std::getenv("INK_MIX5") && std::atoi(std::getenv("INK_MIX5")) == 0);
    if (r5 && A.n <= 5) mix_norm_p_t<5>(A, M);
    else mix_norm_p_t<kMixRows>(A, M);
}

void Engine::rms(const NormBatch& b, int M, int m0) {
    float* pool = pool_;
    const int h = h_;
    const size_t RS = rs_;
    const float eps = c_.eps;
    const int WGN = M == 1 ? 1024 : 256;
    q_.parallel_for<InkRms>(sycl::nd_range<1>(size_t(b.count) * M * WGN, WGN), [=](sycl::nd_item<1> it) {
        const int gi = int(it.get_group(0));
        const NormJob& J = b.j[gi / M];
        const int m = m0 + gi % M;
        const int lid = int(it.get_local_id(0));
        const float* x = pool + size_t(J.in) * RS + size_t(m) * h;
        float ss = 0.f;
        for (int i = lid; i < h; i += WGN) ss += x[i] * x[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = 1.f / sycl::sqrt(ss / float(h) + eps);
        float* y = pool + size_t(J.out) * RS + size_t(m) * h;
        for (int i = lid; i < h; i += WGN) {
            const float v = bfr((x[i] * r) * bfw(J.w[i]));
            y[i] = v;
            if (J.outb) J.outb[size_t(m) * (J.ldb ? J.ldb : h) + i] = tobf(v);
        }
    });
}

// gate(cur, msg): low = dense([norm(cur), norm(msg)], down, rank); out = (1 - tanh(forget.low)) cur + tanh(gain.low) msg
void Engine::gates(const GateBatch& b, const Layer& Ly, const int* ctrl, int M, const uint16_t* const* nw, uint16_t* const* nout, bool cat_done) {
    float* pool = pool_;
    float* xcat = xcat_;
    uint16_t* xcatb = xcatb_;
    float* low = low_;
    const int h = h_, rank = c_.gate_rank, MM = mmax_;
    const size_t RS = rs_;
    const float eps = c_.eps;
    static const bool old_gates = std::getenv("INK_OLD_GATES") != nullptr;
    if (M == 1 && !old_gates && b.count <= 3) {
        // decode: low[j][r] = bf(cdown[r] . [bf(cur * ir), bf(msg * im)]) -- one 256-thread work-group per output row,
        // each recomputing the two norms exactly as InkGateCat (same per-thread order and group reduction): one
        // launch over rank x jobs work-groups instead of InkGateCat (one work-group a job) + a 4-work-group GEMV
        struct CD { const uint16_t* w[3]; } cd{};
        for (int j = 0; j < b.count; ++j) cd.w[j] = Ly.cdown[ctrl[j]];
        q_.parallel_for<InkGateLow>(sycl::nd_range<1>(size_t(b.count) * rank * 256, 256), [=](sycl::nd_item<1> it) {
            const int gi = int(it.get_group(0)), jb = gi / rank, r = gi % rank;
            const GateJob J = jb == 0 ? b.j[0] : (jb == 1 ? b.j[1] : b.j[2]);   // no dynamic index (it spilled 5.6 KB)
            const int lid = int(it.get_local_id(0));
            const float* cur = pool + size_t(J.cur) * RS;
            const float* msg = pool + size_t(J.msg) * RS;
            float sc = 0.f, sm = 0.f;
            for (int i = lid; i < h; i += 256) { sc += cur[i] * cur[i]; sm += msg[i] * msg[i]; }
            sc = sycl::reduce_over_group(it.get_group(), sc, sycl::plus<float>());
            sm = sycl::reduce_over_group(it.get_group(), sm, sycl::plus<float>());
            const float ir = 1.f / sycl::sqrt(sc / float(h) + eps), im = 1.f / sycl::sqrt(sm / float(h) + eps);
            const uint16_t* wr = (jb == 0 ? cd.w[0] : (jb == 1 ? cd.w[1] : cd.w[2])) + size_t(r) * 2 * h;
            float acc = 0.f;
            for (int i = lid; i < h; i += 256) acc += bfr(cur[i] * ir) * bfw(wr[i]) + bfr(msg[i] * im) * bfw(wr[h + i]);
            acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (lid == 0) low[size_t(jb) * MM * rank + r] = bfr(acc);
        });
    } else {
    const bool f32cat = M < 32;
    if (!cat_done) q_.parallel_for<InkGateCat>(sycl::nd_range<1>(size_t(b.count) * M * 256, 256), [=](sycl::nd_item<1> it) {
        const int gi = int(it.get_group(0)), jb = gi / M, m = gi % M;
        const GateJob& J = b.j[jb];
        const int lid = int(it.get_local_id(0));
        const float* cur = pool + size_t(J.cur) * RS + size_t(m) * h;
        const float* msg = pool + size_t(J.msg) * RS + size_t(m) * h;
        float sc = 0.f, sm = 0.f;
        for (int i = lid; i < h; i += 256) { sc += cur[i] * cur[i]; sm += msg[i] * msg[i]; }
        sc = sycl::reduce_over_group(it.get_group(), sc, sycl::plus<float>());
        sm = sycl::reduce_over_group(it.get_group(), sm, sycl::plus<float>());
        const float ir = 1.f / sycl::sqrt(sc / float(h) + eps), im = 1.f / sycl::sqrt(sm / float(h) + eps);
        const size_t o = (size_t(jb) * MM + m) * 2 * h;
        for (int i = lid; i < h; i += 256) {
            const float a = bfr(cur[i] * ir), c = bfr(msg[i] * im);
            if (f32cat) { xcat[o + i] = a; xcat[o + h + i] = c; }   // prompt rows (M >= 32): the GEMM reads only bf16
            xcatb[o + i] = tobf(a); xcatb[o + h + i] = tobf(c);
        }
    });
    // verify rows, two or three jobs: their GEMVs in one launch (each job the single launch's plan): INK_GATEJ=0 off
    static const bool gatej = !(std::getenv("INK_GATEJ") && std::atoi(std::getenv("INK_GATEJ")) == 0);
    bool jobs_done = false;
    if (gatej && gsmv_ && M >= 2 && ((M <= 8 && b.count >= 2) || (verify_ && M > 8 && M <= kMaxRows)) && b.count <= 3) {
        InkBJobs ja{};
        bool ok = true;
        for (int j = 0; j < b.count && ok; ++j) {
            b70::QuantWeight w;
            w.fmt = b70::Fmt::BF16; w.N = rank; w.K = 2 * h; w.payload = reinterpret_cast<const uint8_t*>(Ly.cdown[ctrl[j]]);
            w.row_bytes = int64_t(2 * h) * 2;
            ja.W[j] = Ly.cdown[ctrl[j]]; ja.X[j] = xcatb + size_t(j) * MM * 2 * h; ja.Y[j] = low + size_t(j) * MM * rank;
            ok = b70::bf16_smallm_ok(w, 1, ja.X[j], ja.Y[j]);   // format / alignment (its row limit is 16; the jobs kernel takes 64)
        }
        if (ok) {
            ja.njobs = b.count; ja.N = rank; ja.K = 2 * h; ja.M = M; ja.row_bytes = int64_t(2 * h) * 2;
            ink_bf16_smallm_jobs(q_, ja);
            jobs_done = true;
        }
    }
    for (int j = 0; j < b.count && !jobs_done; ++j)
        if (M == 1) gemvt<0>(Ly.cdownT[ctrl[j]], rank, 2 * h, 32, xcat + size_t(j) * MM * 2 * h, low + size_t(j) * MM * rank, rank, nullptr, nullptr, rank, nullptr, nullptr);
        else if (M <= 8 && gsmv_ && gsm_dense(Ly.cdown[ctrl[j]], rank, 2 * h, xcatb + size_t(j) * MM * 2 * h, low + size_t(j) * MM * rank, M)) {
        } else if (M <= 8) {
            const float* xj = xcat + size_t(j) * MM * 2 * h;
            gemvtm<0>(Ly.cdownT[ctrl[j]], rank, 2 * h, 32, M, xj, xj, xj, 2 * h, low + size_t(j) * MM * rank, rank, rank, nullptr, 0, rank, nullptr, 0, rank);
        }
        else dense(Ly.cdown[ctrl[j]], rank, 2 * h, xcat + size_t(j) * MM * 2 * h, 2 * h, xcatb + size_t(j) * MM * 2 * h, low + size_t(j) * MM * rank, rank, M, true);
    }
    if (M >= 32 && !verify_) {   // prompt rows (verify rows of several users keep the small-row kernels)
        // prompt rows: gain / forget as two GEMMs over the BF16-rounded low rows (K = rank), then an elementwise blend
        if (!gate_g_) { gate_g_ = dev_.alloc<float>(size_t(MM) * h); gate_f_ = dev_.alloc<float>(size_t(MM) * h); lowb_ = dev_.alloc<uint16_t>(size_t(MM) * rank); }
        float *G = gate_g_, *F = gate_f_;
        uint16_t* lb = lowb_;
        for (int j = 0; j < b.count; ++j) {
            const float* lw = low + size_t(j) * MM * rank;
            q_.parallel_for<InkLowB>(sycl::range<1>(size_t(M) * rank), [=](sycl::id<1> id) { lb[id[0]] = tobf(bfr(lw[id[0]])); });
            b70::QuantWeight wg, wf;
            wg.fmt = wf.fmt = b70::Fmt::BF16; wg.N = wf.N = h; wg.K = wf.K = rank; wg.row_bytes = wf.row_bytes = int64_t(rank) * 2;
            wg.payload = reinterpret_cast<const uint8_t*>(b.j[j].gain);
            wf.payload = reinterpret_cast<const uint8_t*>(b.j[j].forget);
            const bool padg = dense_pad_rows() > 0 && M >= dense_pad_rows() && M < mmax_ && dense_es_mode() != 2;
            if (padg) {   // the full-chunk primitive on the padded rows (see dense_pad_rows)
                b70::launch_gemm_fast(q_, wg, reinterpret_cast<const bf16x*>(lb), G, mmax_);
                b70::launch_gemm_fast(q_, wf, reinterpret_cast<const bf16x*>(lb), F, mmax_);
            } else if (rank % 32 == 0 && !std::getenv("INK_DENSE_ONEDNN") && (M != mmax_ || dense_es_mode() == 2)) {
                if (dense_es_mode() >= 1) {
                    ink_dense_es(q_, b.j[j].gain, h, rank, lb, G, M);
                    ink_dense_es(q_, b.j[j].forget, h, rank, lb, F, M);
                } else {
                    ink_dense_bf16(q_, b.j[j].gain, h, rank, lb, G, M);
                    ink_dense_bf16(q_, b.j[j].forget, h, rank, lb, F, M);
                }
            } else {
                b70::launch_gemm_fast(q_, wg, reinterpret_cast<const bf16x*>(lb), G, M);
                b70::launch_gemm_fast(q_, wf, reinterpret_cast<const bf16x*>(lb), F, M);
            }
            const GateJob J = b.j[j];
            if (nw && nout) {
                // the blend and the RMS norm that reads it, one work-group a row (the blended row stays in registers;
                // same blend and norm formulas as InkGateBlendM + InkRms, bf16 out)
                const uint16_t* wn = nw[j];
                uint16_t* yo = nout[j];
                if (h > 256 * 9) throw std::runtime_error("gates: hidden > 2304");
                q_.parallel_for<InkGateBlendN>(sycl::nd_range<1>(size_t(M) * 256, 256), [=](sycl::nd_item<1> it) {
                    const size_t mo = size_t(it.get_group(0)) * h;
                    const int lid = int(it.get_local_id(0));
                    float o[9];
                    float ss = 0.f;
#pragma unroll
                    for (int k = 0; k < 9; ++k) {
                        const int i = lid + k * 256;
                        o[k] = 0.f;
                        if (i < h) {
                            const size_t t = mo + i;
                            const float c = pool[size_t(J.cur) * RS + t], mm = pool[size_t(J.msg) * RS + t];
                            o[k] = (1.f - sycl::tanh(F[t])) * c + sycl::tanh(G[t]) * mm;
                            ss += o[k] * o[k];
                        }
                    }
                    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                    const float r = 1.f / sycl::sqrt(ss / float(h) + eps);
#pragma unroll
                    for (int k = 0; k < 9; ++k) {
                        const int i = lid + k * 256;
                        if (i < h) yo[mo + i] = tobf(bfr((o[k] * r) * bfw(wn[i])));
                    }
                });
                continue;
            }
            q_.parallel_for<InkGateBlendM>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> id) {
                const size_t t = id[0];
                const float c = pool[size_t(J.cur) * RS + t], mm = pool[size_t(J.msg) * RS + t];
                pool[size_t(J.out) * RS + t] = (1.f - sycl::tanh(F[t])) * c + sycl::tanh(G[t]) * mm;
            });
        }
        return;
    }
    static const bool blend2 = !std::getenv("INK_OLD_BLEND");
    static const bool blende = !std::getenv("INK_NO_BLENDE");   // ESIMD DPAS gate blend (GRIMOIRE small-M pattern)
    if (blend2 && blende && rank == 64 && M >= 2 && (M <= 8 || (verify_ && M <= kMaxRows)) && h % 32 == 0 && (RS * 4) % 64 == 0) {
        InkGBArgs ga{};
        ga.low = low; ga.ldlow = int(size_t(MM) * rank);
        for (int j = 0; j < b.count; ++j) { ga.gain[j] = b.j[j].gain; ga.forget[j] = b.j[j].forget; ga.cur[j] = b.j[j].cur; ga.msg[j] = b.j[j].msg; ga.out[j] = b.j[j].out; }
        ga.pool = pool; ga.RS = RS; ga.count = b.count; ga.M = M; ga.h = h;
        ink_gate_blend_esimd(q_, ga);
        return;
    }
    if (blend2 && rank == 64 && M >= 2 && M <= 8 && h % 128 == 0) {
        // one work-item = one output column of one job for all M rows: gain / forget rows read once (8 bf16 at a time),
        // the BF16-rounded low rows from SLM (the same value for the whole work-group: broadcast reads)
        const int count = b.count;
        const GateJob J0 = b.j[0], J1 = b.j[1], J2 = b.j[2];
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> ls(sycl::range<1>(3 * 8 * 64), cgh);
            cgh.parallel_for<InkGateBlend2>(sycl::nd_range<1>(size_t(count) * h, 128), [=](sycl::nd_item<1> it) {
                const int lid = int(it.get_local_id(0));
                const size_t g = it.get_global_id(0);
                const int jb = int(g / h), i = int(g % h);
                for (int t = lid; t < M * 64; t += 128) ls[(jb * 8 + t / 64) * 64 + t % 64] = bfr(low[(size_t(jb) * MM + t / 64) * 64 + t % 64]);
                sycl::group_barrier(it.get_group());
                const GateJob J = jb == 0 ? J0 : (jb == 1 ? J1 : J2);
                float ga[8], fa[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) { ga[m] = 0.f; fa[m] = 0.f; }
                const sycl::uint4* gr = reinterpret_cast<const sycl::uint4*>(J.gain + size_t(i) * 64);
                const sycl::uint4* fr = reinterpret_cast<const sycl::uint4*>(J.forget + size_t(i) * 64);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const sycl::uint4 gv = gr[c], fv = fr[c];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint32_t gw = gv[e >> 1], fw = fv[e >> 1];
                        const float gwe = bfw(uint16_t((e & 1) ? gw >> 16 : gw & 0xFFFFu)), fwe = bfw(uint16_t((e & 1) ? fw >> 16 : fw & 0xFFFFu));
#pragma unroll
                        for (int m = 0; m < 8; ++m)
                            if (m < M) { const float lv = ls[(jb * 8 + m) * 64 + c * 8 + e]; ga[m] += lv * gwe; fa[m] += lv * fwe; }
                    }
                }
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (m < M) {
                        const size_t o = size_t(m) * h + i;
                        const float cv = pool[size_t(J.cur) * RS + o], mv = pool[size_t(J.msg) * RS + o];
                        pool[size_t(J.out) * RS + o] = (1.f - sycl::tanh(fa[m])) * cv + sycl::tanh(ga[m]) * mv;
                    }
            });
        });
        return;
    }
    const size_t total = size_t(b.count) * M * h, groups = (total + 7) / 8;
    q_.parallel_for<InkGateBlend>(sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const size_t t = it.get_group(0) * 8 + sg.get_group_linear_id();
        if (t >= total) return;
        const int i = int(t % h), m = int((t / h) % M), jb = int(t / (size_t(h) * M));
        const GateJob J = jb == 0 ? b.j[0] : (jb == 1 ? b.j[1] : b.j[2]);   // no dynamic index (it spilled 2.4 KB)
        const int l = int(sg.get_local_linear_id());
        const float* lw = low + (size_t(jb) * MM + m) * rank;
        float gs = 0.f, fs = 0.f;
        for (int r = l; r < rank; r += 16) { const float lv = bfr(lw[r]); gs += lv * bfw(J.gain[size_t(i) * rank + r]); fs += lv * bfw(J.forget[size_t(i) * rank + r]); }
        gs = sycl::reduce_over_group(sg, gs, sycl::plus<float>());
        fs = sycl::reduce_over_group(sg, fs, sycl::plus<float>());
        if (l == 0) {
            const float c = pool[size_t(J.cur) * RS + size_t(m) * h + i], mm = pool[size_t(J.msg) * RS + size_t(m) * h + i];
            pool[size_t(J.out) * RS + size_t(m) * h + i] = (1.f - sycl::tanh(fs)) * c + sycl::tanh(gs) * mm;
        }
    });
}

// ---- routed experts, one decode row.  Same design as Grimoire's tiered NVFP4 MoE (the Ornith /
// Flash-Next fix): decode tables in SLM, one lookup + one FMA per weight, block sums scaled once.
// Inkling rounds every NVFP4 weight to BF16 after its outer scale: value(n) = bfr((e2m1(n)*sc)*outer).
// E2M1 magnitudes are 2^k (codes 1,2,4,6) or 1.5*2^k (codes 3,5,7) and every product before the
// outer multiply is exact, so value(n) = sign * 2^k * q with q1 = bfr(sc*outer) or
// q3 = bfr((1.5*sc)*outer): the same BF16 weights as the reference, summed in a different order.
// MXFP8 (E4M3 x E8M0) weights are exact in BF16 already (3 mantissa bits times a power of two).
inline void fill_tables(float* e4, float* wp, float* wt, int lid, int lsz) {
    for (int b = lid; b < 256; b += lsz) e4[b] = b70::e4m3_to_f32(uint8_t(b));
    if (lid < 16) {
        const int c = lid & 7;
        const float sgn = (lid & 8) ? -1.f : 1.f;
        const float mag = c == 0 ? 0.f : (c == 1 ? 0.5f : (c <= 3 ? 1.f : (c <= 5 ? 2.f : 4.f)));
        const bool t = c == 3 || c == 5 || c == 7;
        wp[2 * lid] = t ? 0.f : sgn * mag;
        wp[2 * lid + 1] = t ? sgn * mag : 0.f;
        wt[lid] = 0.f;
    }
}
inline void nv8(uint32_t w, const float* xr, const float* wp, const float* wt, float& A, float& B) {
    // wp and wt interleaved: wp[2n] = class-1 weight, wp[2n+1] = class-1.5 weight (one 8-byte SLM read)
    (void)wt;
    const sycl::float2* t2 = reinterpret_cast<const sycl::float2*>(wp);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t n = (w >> (4 * t)) & 15u;
        const sycl::float2 v = t2[n];
        A = sycl::fma(v[0], xr[t], A);
        B = sycl::fma(v[1], xr[t], B);
    }
}
// NVFP4 block table: value(code c) = bfr((e2m1(c)*sc)*outer) = {0, q1/2, q1, q3, 2q1, 2q3, 4q1, 4q3} (exact).
inline sycl::vec<float, 8> nv_tab(float sc, float outer) {
    const float q1 = bfrf(sc * outer), q3 = bfrf((1.5f * sc) * outer);
    return sycl::vec<float, 8>(0.f, 0.5f * q1, q1, q3, 2.f * q1, 2.f * q3, 4.f * q1, 4.f * q3);
}
inline float nvt8(uint32_t w, const float* xr, const sycl::vec<float, 8>& tv, float acc) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t n = (w >> (4 * t)) & 15u;
        const float v = tv[n & 7u];
        acc = sycl::fma((n & 8u) ? -v : v, xr[t], acc);
    }
    return acc;
}
// 16-entry code tables held in the sub-group's registers (lane j = code j), read by shuffle: no SLM traffic.
inline float tab_p(int lane) {
    const int c = lane & 7;
    const float sgn = (lane & 8) ? -1.f : 1.f;
    const float mag = c == 0 ? 0.f : (c == 1 ? 0.5f : (c <= 3 ? 1.f : (c <= 5 ? 2.f : 4.f)));
    return (c == 3 || c == 5 || c == 7) ? 0.f : sgn * mag;
}
inline float tab_t(int lane) {
    const int c = lane & 7;
    const float sgn = (lane & 8) ? -1.f : 1.f;
    const float mag = c <= 3 ? 1.f : (c <= 5 ? 2.f : 4.f);
    return (c == 3 || c == 5 || c == 7) ? sgn * mag : 0.f;
}
inline void nvs8(sycl::sub_group sg, uint32_t w, const float* xr, float tp, float tt, float& A, float& B) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t n = (w >> (4 * t)) & 15u;
        A = sycl::fma(sycl::select_from_group(sg, tp, n), xr[t], A);
        B = sycl::fma(sycl::select_from_group(sg, tt, n), xr[t], B);
    }
}
// Byte table: tb[b] = (class-1 lo, class-1.5 lo, class-1 hi, class-1.5 hi) for byte b (two E2M1 codes).
inline void fill_btab(sycl::float4* tb, const float* wp, int lid, int lsz) {
    for (int b = lid; b < 256; b += lsz) tb[b] = sycl::float4(wp[2 * (b & 15)], wp[2 * (b & 15) + 1], wp[2 * (b >> 4)], wp[2 * (b >> 4) + 1]);
}
inline void nvb8(uint32_t w, const float* xr, const sycl::float4* tb, float& A, float& B) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const sycl::float4 t = tb[(w >> (8 * j)) & 255u];
        A = sycl::fma(t[0], xr[2 * j], A); B = sycl::fma(t[1], xr[2 * j], B);
        A = sycl::fma(t[2], xr[2 * j + 1], A); B = sycl::fma(t[3], xr[2 * j + 1], B);
    }
}
inline float mx4(uint32_t w, const float* xr, const float* e4) {
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) a = sycl::fma(e4[(w >> (8 * t)) & 255u], xr[t], a);
    return a;
}
inline void load_x(const float* g, float* xr, int n) {
    for (int i = 0; i < n; i += 4) {
        const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(g + i);
        xr[i] = v[0]; xr[i + 1] = v[1]; xr[i + 2] = v[2]; xr[i + 3] = v[3];
    }
}

inline uint32_t tiled_nv_word(const uint8_t* payload, int row, int word, int width) {
    return reinterpret_cast<const uint32_t*>(payload)[ink::expert_tile_word_offset(row, word, width, 16)];
}

inline uint8_t tiled_nv_scale(const uint8_t* scales, int row, int block, int width) {
    const auto word = reinterpret_cast<const uint32_t*>(scales)[ink::expert_tile_word_offset(row, block / 4, width, 2)];
    return uint8_t(word >> (8 * (block % 4)));
}

void Engine::experts_decode(const Layer& Ly) {
    const int h = h_, I = c_.inter, TK = c_.top_k, e0 = e0_, en = en_, own = own_;
    // INK_ESMOE=1: GRIMOIRE's Ornith ESIMD decode MoE ported to NVFP4 (tools/inkling2_moe_gemm.cpp ink_es_moe)
    static const bool esmoe = std::getenv("INK_ESMOE") && std::atoi(std::getenv("INK_ESMOE")) == 1;
    if (esmoe && Ly.fgu == PackedFormat::NVFP4 && Ly.fdn == PackedFormat::NVFP4 &&
        ink_es_moe(q_, InkEsArgs{Ly.gu, Ly.gus, Ly.gua, Ly.gud, sel_, e0, en, TK, row(NM), act_, h, I, c_.gate_cap, c_.up_cap, own_, Ly.tiled_experts},
                   InkEsArgs{Ly.dn, Ly.dns, Ly.dna, Ly.dnd, sel_, e0, en, TK, act_, dbuf_, h, I, 0.f, 0.f, own_, Ly.tiled_experts}))
        return;
    if (Ly.guX) {   // DPAS decode (tools/inkling2_moe_gemm.cpp ink_xexp)
        ink_xexp(q_, InkXArgs{Ly.guX, Ly.gusX, Ly.gua, Ly.gud, sel_, e0, en, TK, 2 * I, h, row(NM), 0, act_, 1, c_.gate_cap, c_.up_cap, xlut_});
        ink_xexp(q_, InkXArgs{Ly.dnX, Ly.dnsX, Ly.dna, Ly.dnd, sel_, e0, en, TK, h, I, act_, size_t(I), dbuf_, 0, 0.f, 0.f, xlut_});
        return;
    }
    const float gcap = c_.gate_cap, ucap = c_.up_cap;
    const int* sel = sel_;
    float* act = act_;
    float* dbuf = dbuf_;
    const float* x = row(NM);
    const bool packed = Ly.tiled_experts;
    constexpr int R = 2, SGS = 8;
    {
        const bool NV = Ly.fgu == PackedFormat::NVFP4;
        const uint8_t *W = Ly.gu, *S = Ly.gus;
        const float *amax = Ly.gua, *den = Ly.gud;
        const size_t rb = NV ? h / 2 : h, sb = NV ? h / 16 : h / 32;
        const int wpb = I / (R * SGS);
        constexpr int steps = 9;
        if (h != 256 * steps) throw std::runtime_error("decode experts: hidden 2304 only");
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> e4s(256, cgh), wps(32, cgh), wts(16, cgh);
            sycl::local_accessor<sycl::float4, 1> tbs(256, cgh);
            cgh.parallel_for<InkGu>(sycl::nd_range<1>(size_t(TK) * wpb * SGS * 16, SGS * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = int(it.get_local_id(0));
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* wp = wps.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* wt = wts.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::float4* tb = tbs.template get_multi_ptr<sycl::access::decorated::no>().get();
                fill_tables(e4, wp, wt, lid, SGS * 16);
                sycl::group_barrier(it.get_group());
                fill_btab(tb, wp, lid, SGS * 16);
                sycl::group_barrier(it.get_group());
                auto sg = it.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int s = int(it.get_group(0)) / wpb;
                const int i0 = (int(it.get_group(0)) % wpb) * R * SGS + int(sg.get_group_linear_id()) * R;
                const int e = sel[s];
                if (own >= 0 ? (s & 1) != own : (e < e0 || e >= e0 + en)) return;
                const int el = own >= 0 ? e : e - e0;
                const float outer = NV ? amax[e] / den[0] : 1.f;
                float g[R], u[R];
#pragma unroll
                for (int r = 0; r < R; ++r) { g[r] = 0.f; u[r] = 0.f; }
#pragma unroll
                for (int k = 0; k < steps; ++k) {
                    const int blk = k * 16 + lane;
                    float xr[16];
                    load_x(x + size_t(blk) * 16, xr, 16);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const size_t gr = size_t(el) * 2 * I + 2 * size_t(i0 + r), ur = gr + 1;
                        if (NV) {
                            const sycl::uint2 pg = packed ? sycl::uint2(tiled_nv_word(W, int(gr), 2 * blk, h), tiled_nv_word(W, int(gr), 2 * blk + 1, h))
                                                         : *reinterpret_cast<const sycl::uint2*>(W + gr * rb + size_t(blk) * 8);
                            const sycl::uint2 pu = packed ? sycl::uint2(tiled_nv_word(W, int(ur), 2 * blk, h), tiled_nv_word(W, int(ur), 2 * blk + 1, h))
                                                         : *reinterpret_cast<const sycl::uint2*>(W + ur * rb + size_t(blk) * 8);
                            float ag = 0.f, bg = 0.f, au = 0.f, bu = 0.f;
                            nvb8(pg[0], xr, tb, ag, bg); nvb8(pg[1], xr + 8, tb, ag, bg);
                            nvb8(pu[0], xr, tb, au, bu); nvb8(pu[1], xr + 8, tb, au, bu);
                            const float sgc = e4[packed ? tiled_nv_scale(S, int(gr), blk, h) : S[gr * sb + blk]];
                            const float suc = e4[packed ? tiled_nv_scale(S, int(ur), blk, h) : S[ur * sb + blk]];
                            g[r] += bfrf(sgc * outer) * ag + bfrf((1.5f * sgc) * outer) * bg;
                            u[r] += bfrf(suc * outer) * au + bfrf((1.5f * suc) * outer) * bu;
                        } else {
                            const sycl::uint4 pg = *reinterpret_cast<const sycl::uint4*>(W + gr * rb + size_t(blk) * 16);
                            const sycl::uint4 pu = *reinterpret_cast<const sycl::uint4*>(W + ur * rb + size_t(blk) * 16);
                            const float ag = mx4(pg[0], xr, e4) + mx4(pg[1], xr + 4, e4) + mx4(pg[2], xr + 8, e4) + mx4(pg[3], xr + 12, e4);
                            const float au = mx4(pu[0], xr, e4) + mx4(pu[1], xr + 4, e4) + mx4(pu[2], xr + 8, e4) + mx4(pu[3], xr + 12, e4);
                            g[r] += ag * b70::e8m0_to_f32(S[gr * sb + blk / 2]);
                            u[r] += au * b70::e8m0_to_f32(S[ur * sb + blk / 2]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float gg = sycl::reduce_over_group(sg, g[r], sycl::plus<float>());
                    float uu = sycl::reduce_over_group(sg, u[r], sycl::plus<float>());
                    if (lane == 0) {
                        gg = bfrf(gg); uu = bfrf(uu);
                        const float sw = (gcap * sycl::tanh(gg / gcap)) * sigm(gg) * (ucap * sycl::tanh(uu / ucap));
                        act[size_t(s) * I + i0 + r] = bfrf(sw);
                    }
                }
            });
        });
    }
    {
        const bool NV = Ly.fdn == PackedFormat::NVFP4;
        const uint8_t *W = Ly.dn, *S = Ly.dns;
        const float *amax = Ly.dna, *den = Ly.dnd;
        const size_t rb = NV ? I / 2 : I, sb = NV ? I / 16 : I / 32;
        const int wpb = h / (R * SGS);
        constexpr int steps = 9;
        if (I != 128 * steps) throw std::runtime_error("decode experts: inter 1152 only");
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> e4s(256, cgh), wps(32, cgh), wts(16, cgh);
            sycl::local_accessor<sycl::float4, 1> tbs(256, cgh);
            cgh.parallel_for<InkDown>(sycl::nd_range<1>(size_t(TK) * wpb * SGS * 16, SGS * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = int(it.get_local_id(0));
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* wp = wps.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* wt = wts.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::float4* tb = tbs.template get_multi_ptr<sycl::access::decorated::no>().get();
                fill_tables(e4, wp, wt, lid, SGS * 16);
                sycl::group_barrier(it.get_group());
                fill_btab(tb, wp, lid, SGS * 16);
                sycl::group_barrier(it.get_group());
                auto sg = it.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int s = int(it.get_group(0)) / wpb;
                const int j0 = (int(it.get_group(0)) % wpb) * R * SGS + int(sg.get_group_linear_id()) * R;
                const int e = sel[s];
                if (own >= 0 ? (s & 1) != own : (e < e0 || e >= e0 + en)) {
                    if (lane == 0)
                        for (int r = 0; r < R; ++r) dbuf[size_t(s) * h + j0 + r] = 0.f;
                    return;
                }
                const int el = own >= 0 ? e : e - e0;
                const float outer = NV ? amax[e] / den[0] : 1.f;
                const float* a = act + size_t(s) * I;
                float d[R];
#pragma unroll
                for (int r = 0; r < R; ++r) d[r] = 0.f;
#pragma unroll
                for (int k = 0; k < steps; ++k) {
                    const int c = k * 16 + lane;
                    float xr[8];
                    load_x(a + size_t(c) * 8, xr, 8);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const size_t rw = size_t(el) * h + j0 + r;
                        if (NV) {
                            const uint32_t pw = packed ? tiled_nv_word(W, int(rw), c, I)
                                                       : *reinterpret_cast<const uint32_t*>(W + rw * rb + size_t(c) * 4);
                            float A = 0.f, B = 0.f;
                            nvb8(pw, xr, tb, A, B);
                            const float sc = e4[packed ? tiled_nv_scale(S, int(rw), c / 2, I) : S[rw * sb + c / 2]];
                            d[r] += bfrf(sc * outer) * A + bfrf((1.5f * sc) * outer) * B;
                        } else {
                            const sycl::uint2 pw = *reinterpret_cast<const sycl::uint2*>(W + rw * rb + size_t(c) * 8);
                            d[r] += (mx4(pw[0], xr, e4) + mx4(pw[1], xr + 4, e4)) * b70::e8m0_to_f32(S[rw * sb + c / 4]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dd = sycl::reduce_over_group(sg, d[r], sycl::plus<float>());
                    if (lane == 0) dbuf[size_t(s) * h + j0 + r] = bfrf(dd);
                }
            });
        });
    }
}

// Prompt rows: group (row, slot) pairs by expert, run each used expert once over its rows with the
// PR's exact launch_expert_ffn (BF16 VNNI expansion + XMX GEMM), then combine per row in slot order.
void Engine::experts_prompt(const Layer& Ly, int M) {
    const int h = h_, I = c_.inter, TK = c_.top_k, E = c_.experts;
    const int mr0 = xrow_ ? xr0_ : 0, mr1 = xrow_ ? xr1_ : M;   // two cards, prompt rows: this card's rows, every expert
    const int NP = (mr1 - mr0) * TK;                             // gathered (row, slot) pairs
    {
        // The expert plan on the device: counts, offsets, the used experts' table and the 256-row tiles are built by one
        // work-group from sel_, and the grouped kernels launch for the largest tile count (groups past the device's
        // count return).  The host plan below downloaded sel_ and waited on every visit (48 a prompt chunk): the card
        // sat idle while the host sorted the rows -- MEASURED 11-30, one B70, 4K prompt: ~270 ms of a 1,057 ms pass
        // outside any kernel.  Rows land in an expert's group in atomic order, not row order: every row's GEMM
        // output depends on its own A row only (the DPAS chain never meets another row), so the results are the same
        // bits.  INK_DEV_ROUTE=1 = this device plan (default: the host plan).
        static const bool host_route = !std::getenv("INK_DEV_ROUTE");   // MEASURED 11-30: no gain (3,904 -> 3,880 tok/s at 4K): opt-in
        static const bool grouped_d = !std::getenv("INK_EXP_ONEDNN"), nves_d = !std::getenv("INK_NO_NVES"), mxes_d = !std::getenv("INK_NO_MXES");
        static const bool fuse_act_d = !std::getenv("INK_NO_FUSEACT");
        const int fg = Ly.fgu == PackedFormat::NVFP4 ? 0 : 1, fd = Ly.fdn == PackedFormat::NVFP4 ? 0 : 1;
        const bool es_all = grouped_d && nves_d && (fg == 0 || mxes_d) && (fd == 0 || mxes_d);
        if (!host_route && es_all && E <= 128 && NP > 0) {
            const bool alle = xrow_ || ppm_run_;   // ppm: one card's MoE (every expert is here: replicated)
            const int ue0 = alle ? 0 : e0_, ue1 = alle ? E : e0_ + en_, we0 = we0_;
            const int* sel = sel_;
            int* gat = gather_;
            int* ppos = pairpos_;
            float* tbl = tbl_d_;
            int* Td = troute_;
            const float *gua = Ly.gua, *gud = Ly.gud, *dna = Ly.dna, *dnd = Ly.dnd;
            const bool gnv = fg == 0, dnv = fd == 0;
            // 512-row tiles (the ESIMD kernels' fast path, as the host plan's TH; INK_TILE_ROWS=256: 256)
            static const int tile_env_d = std::getenv("INK_TILE_ROWS") ? std::atoi(std::getenv("INK_TILE_ROWS")) : 512;
            const int TH = tile_env_d == 512 ? 512 : 256;
            q_.submit([&](sycl::handler& cgh) {
                sycl::local_accessor<int, 1> cnt(sycl::range<1>(128), cgh), fill(sycl::range<1>(128), cgh);
                cgh.parallel_for<InkRoutePlan>(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
                    const int lid = int(it.get_local_id(0));
                    using LA = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
                    if (lid < 128) cnt[lid] = 0;
                    sycl::group_barrier(it.get_group());
                    for (int i = lid; i < NP; i += 1024) LA(cnt[sel[size_t(mr0) * TK + i]]).fetch_add(1);
                    sycl::group_barrier(it.get_group());
                    if (lid == 0) {   // offsets over every expert; the used ones (this card's range) in id order, their tiles
                        int* ids = reinterpret_cast<int*>(tbl);
                        int* ui = ids + 384;
                        int* tl = ids + 768;
                        int o = 0, u = 0, T = 0;
                        for (int e = 0; e < 128; ++e) {
                            const int c = cnt[e];
                            fill[e] = o;
                            if (c && e >= ue0 && e < ue1) {
                                ids[u] = e;
                                tbl[128 + u] = gnv ? gua[e] / gud[0] : 1.f;
                                tbl[256 + u] = dnv ? dna[e] / dnd[0] : 1.f;
                                ui[3 * u] = e - we0; ui[3 * u + 1] = o; ui[3 * u + 2] = c;
                                for (int mb = 0; mb * TH < c; ++mb) { tl[2 * T] = u; tl[2 * T + 1] = mb; ++T; }
                                ++u;
                            }
                            o += c;
                        }
                        *Td = T;
                    }
                    sycl::group_barrier(it.get_group());
                    for (int i = lid; i < NP; i += 1024) {
                        const int m = mr0 + i / TK, sl = i % TK;
                        const int p = LA(fill[sel[size_t(m) * TK + sl]]).fetch_add(1);
                        gat[p] = m;
                        ppos[size_t(m) * TK + sl] = p;
                    }
                });
            });
            {
                const uint16_t* nmb = nmb_;
                uint16_t* inb = inb_;
                const int* g = gather_;
                const size_t total = size_t(NP) * h;
                q_.parallel_for<InkGatherD>(sycl::range<1>(total / 8), [=](sycl::id<1> id) {   // 8 bf16 (16 bytes) a work-item
                    const size_t t = id[0] * 8, p = t / h, ch = t % h;
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(inb + t) = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(nmb + size_t(g[p]) * h + ch);
                });
            }
            const int Tmax = std::min<int>(int(kTbl - 768) / 2, NP / TH + (ue1 - ue0));   // sum over experts of ceil(count / TH)
            float* proj = xs_.projection;
            uint16_t* act = reinterpret_cast<uint16_t*>(xs_.activation);
            const int* tiles_d = reinterpret_cast<const int*>(tbl_d_) + 768;
            const int* ui_d = reinterpret_cast<const int*>(tbl_d_) + 384;
            const float gcap = c_.gate_cap, ucap = c_.up_cap;
            InkNvEsArgs ga{Ly.gu, Ly.gus, 2 * I, h, wen_ * 2 * I, inb_, proj, tiles_d, Tmax, ui_d, tbl_d_ + 128, nvlut_,
                           fuse_act_d ? act : nullptr, fuse_act_d ? gcap : 0.f, fuse_act_d ? ucap : 0.f, fg, Ly.tiled_experts};
            static const int dmode = std::getenv("INK_NVES_DMODE") ? std::atoi(std::getenv("INK_NVES_DMODE")) : 0;
            ga.Tdev = troute_; ga.dmode = dmode; ga.rows_tile = TH;
            ink_moe_nv_esimd(q_, ga);
            if (!fuse_act_d) q_.parallel_for<InkActPD>(sycl::range<1>(size_t(NP) * I), [=](sycl::id<1> id) {
                const size_t i = id[0];
                const float g = bfr(proj[2 * i]), u = bfr(proj[2 * i + 1]);
                const float z = sycl::exp(-sycl::fabs(g));
                const float sig = (g >= 0.f ? 1.f : z) / (1.f + z);
                act[i] = tobf((gcap * sycl::tanh(g / gcap)) * sig * (ucap * sycl::tanh(u / ucap)));
            });
            InkNvEsArgs da{Ly.dn, Ly.dns, h, I, wen_ * h, act, proj, tiles_d, Tmax, ui_d, tbl_d_ + 256, nvlut_, nullptr, 0.f, 0.f, fd, Ly.tiled_experts};
            da.Tdev = troute_; da.dmode = dmode; da.rows_tile = TH;
            static const bool projb_on = !std::getenv("INK_PROJ_F32");
            da.outb = projb_on ? reinterpret_cast<uint16_t*>(proj) : nullptr; projb_ = projb_on;
            ink_moe_nv_esimd(q_, da);
            experts_combine(M, mr0, mr1);
            return;
        }
    }
    std::vector<int> hsel(size_t(M) * TK);
    q_.memcpy(hsel.data(), sel_, hsel.size() * sizeof(int)).wait();
    std::vector<int> count(E, 0), off(E + 1, 0), gat(size_t(M) * TK), ppos(size_t(M) * TK);
    for (int m = mr0; m < mr1; ++m) for (int s = 0; s < TK; ++s) count[hsel[size_t(m) * TK + s]]++;
    for (int e = 0; e < E; ++e) off[e + 1] = off[e] + count[e];
    std::vector<int> fill(off.begin(), off.end() - 1);
    for (int m = mr0; m < mr1; ++m)
        for (int s = 0; s < TK; ++s) { const int e = hsel[size_t(m) * TK + s]; const int p = fill[e]++; gat[p] = m; ppos[size_t(m) * TK + s] = p; }
    q_.memcpy(gather_, gat.data(), gat.size() * sizeof(int));
    q_.memcpy(pairpos_, ppos.data(), ppos.size() * sizeof(int));
    {
        const uint16_t* nmb = nmb_;
        uint16_t* inb = inb_;
        const int* g = gather_;
        const size_t total = size_t(NP) * h;
        q_.parallel_for<InkGather>(sycl::range<1>(total / 8), [=](sycl::id<1> id) {   // 8 bf16 (16 bytes) a work-item
            const size_t t = id[0] * 8, p = t / h, ch = t % h;
            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(inb + t) = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(nmb + size_t(g[p]) * h + ch);
        });
    }
    const size_t rbg = Ly.fgu == PackedFormat::NVFP4 ? h / 2 : h, sbg = Ly.fgu == PackedFormat::NVFP4 ? h / 16 : h / 32;
    const size_t rbd = Ly.fdn == PackedFormat::NVFP4 ? I / 2 : I, sbd = Ly.fdn == PackedFormat::NVFP4 ? I / 16 : I / 32;
    std::vector<int> used;
    const int ue0 = (xrow_ || ppm_run_) ? 0 : e0_, ue1 = (xrow_ || ppm_run_) ? E : e0_ + en_;
    for (int e = ue0; e < ue1; ++e) if (count[e]) used.push_back(e);
    int* ids = reinterpret_cast<int*>(elist_);   // the sel_ download above waited: no kernel still reads the list
    for (size_t u = 0; u < used.size(); ++u) {
        const int e = used[u];
        ids[u] = e;
        elist_[128 + u] = Ly.fgu == PackedFormat::NVFP4 ? Ly.hgua[e] / Ly.hgud[0] : 1.f;
        elist_[256 + u] = Ly.fdn == PackedFormat::NVFP4 ? Ly.hdna[e] / Ly.hdnd[0] : 1.f;
    }
    const int nu = int(used.size());
    if (nu) {
        uint16_t* wb = reinterpret_cast<uint16_t*>(xs_.weight_pairs);
        float* proj = xs_.projection;
        uint16_t* act = reinterpret_cast<uint16_t*>(xs_.activation);
        static const bool grouped = !std::getenv("INK_EXP_ONEDNN");
        const int fg = Ly.fgu == PackedFormat::NVFP4 ? 0 : 1, fd = Ly.fdn == PackedFormat::NVFP4 ? 0 : 1;
        static const bool nves = !std::getenv("INK_NO_NVES");   // GRIMOIRE's Ornith ESIMD prompt MoE, NVFP4 port
        static const bool fuse_act = !std::getenv("INK_NO_FUSEACT");   // softcapped SwiGLU in the gate_up epilogue
        const float gcap = c_.gate_cap, ucap = c_.up_cap;
        static const bool mxes = !std::getenv("INK_NO_MXES");   // the same ESIMD kernel for the MXFP8 layers
        bool act_done = false;
        const bool es_g = grouped && nves && (fg == 0 || mxes), es_d = grouped && nves && (fd == 0 || mxes);
        // 512-row tiles when both expert passes run the ESIMD kernel (INK_TILE_ROWS=256: the old 256-row tiles)
        static const int tile_env = std::getenv("INK_TILE_ROWS") ? std::atoi(std::getenv("INK_TILE_ROWS")) : 512;
        const int TH = es_g && es_d && tile_env == 512 ? 512 : 256;
        int T = 0;
        int* ui = ids + 384;
        int* tl = ids + 768;
        for (int u = 0; u < nu; ++u) {
            const int e = used[u];
            ui[3 * u] = e - we0_; ui[3 * u + 1] = off[e]; ui[3 * u + 2] = count[e];
            for (int mb = 0; mb * TH < count[e]; ++mb) { tl[2 * T] = u; tl[2 * T + 1] = mb; ++T; }
        }
        if (grouped) q_.memcpy(tbl_d_, elist_, (768 + 2 * size_t(T)) * sizeof(float));
        const int* tiles_d = reinterpret_cast<const int*>(tbl_d_) + 768;
        const int* ui_d = reinterpret_cast<const int*>(tbl_d_) + 384;
        if (es_g) {
            InkNvEsArgs ga{Ly.gu, Ly.gus, 2 * I, h, wen_ * 2 * I, inb_, proj, tiles_d, T, ui_d, tbl_d_ + 128, nvlut_,
                           fuse_act ? act : nullptr, fuse_act ? gcap : 0.f, fuse_act ? ucap : 0.f, fg, Ly.tiled_experts};
            ga.rows_tile = TH;
            ink_moe_nv_esimd(q_, ga);
            act_done = fuse_act;
        }
        else if (grouped)
            ink_moe_grouped(q_, fg, Ly.gu, Ly.gus, rbg, sbg, 2 * I, h, inb_, proj, tiles_d, T, ui_d, tbl_d_ + 128, {});
        else
            for (int u = 0; u < nu; ++u) {
                const int e = used[u];
                dequant_used(Ly.fgu, 2 * I, h, Ly.gu, Ly.gus, rbg, sbg, 1, 128, wb, u);
                b70::QuantWeight wg;
                wg.fmt = b70::Fmt::BF16; wg.N = 2 * I; wg.K = h; wg.row_bytes = int64_t(h) * 2; wg.payload = reinterpret_cast<const uint8_t*>(wb);
                b70::launch_gemm_fast(q_, wg, reinterpret_cast<const bf16x*>(inb_) + size_t(off[e]) * h, proj + size_t(off[e]) * 2 * I, (count[e] + 31) / 32 * 32);
            }
        if (!act_done) q_.parallel_for<InkActP>(sycl::range<1>(size_t(NP) * I), [=](sycl::id<1> id) {
            const size_t i = id[0];
            // same formula as inkling2::launch_expert_ffn: BF16-rounded linear outputs, softcaps, sigmoid of the raw gate
            const float g = bfr(proj[2 * i]), u = bfr(proj[2 * i + 1]);
            const float z = sycl::exp(-sycl::fabs(g));
            const float sig = (g >= 0.f ? 1.f : z) / (1.f + z);
            act[i] = tobf((gcap * sycl::tanh(g / gcap)) * sig * (ucap * sycl::tanh(u / ucap)));
        });
        static const bool projb_on = !std::getenv("INK_PROJ_F32");   // =1: expert outputs fp32 (old)
        projb_ = false;
        if (es_d) {
            InkNvEsArgs da{Ly.dn, Ly.dns, h, I, wen_ * h, act, proj, tiles_d, T, ui_d, tbl_d_ + 256, nvlut_, nullptr, 0.f, 0.f, fd, Ly.tiled_experts};
            if (projb_on) { da.outb = reinterpret_cast<uint16_t*>(proj); projb_ = true; }
            da.rows_tile = TH;
            ink_moe_nv_esimd(q_, da);
        } else if (grouped)
            ink_moe_grouped(q_, fd, Ly.dn, Ly.dns, rbd, sbd, h, I, act, proj, tiles_d, T, ui_d, tbl_d_ + 256, {});
        else
            for (int u = 0; u < nu; ++u) {
                const int e = used[u];
                dequant_used(Ly.fdn, h, I, Ly.dn, Ly.dns, rbd, sbd, 1, 256, wb, u);
                b70::QuantWeight wd;
                wd.fmt = b70::Fmt::BF16; wd.N = h; wd.K = I; wd.row_bytes = int64_t(I) * 2; wd.payload = reinterpret_cast<const uint8_t*>(wb);
                b70::launch_gemm_fast(q_, wd, reinterpret_cast<const bf16x*>(act) + size_t(off[e]) * I, proj + size_t(off[e]) * h, (count[e] + 31) / 32 * 32);
            }
    }
    experts_combine(M, mr0, mr1);
}

// the routed experts' weighted sum per row (fp32 outputs bf-rounded), from pairpos_ / wts_
void Engine::experts_combine(int M, int mr0, int mr1) {
    const int h = h_, TK = c_.top_k;
    {
        const float* outp = xs_.projection;   // fp32 expert outputs; bf-rounded here (was a separate bf16 pass)
        const uint16_t* outq = projb_ ? reinterpret_cast<const uint16_t*>(xs_.projection) : nullptr;   // or already bf16
        projb_ = false;
        const int* pp = pairpos_;
        const int* sl = sel_;
        const float* w = wts_;
        float* yb = row(YB);
        const size_t total = size_t(M) * h;
        const int e0 = ppm_run_ ? 0 : e0_, en = ppm_run_ ? c_.experts : en_;
        const bool tp = world_ > 1 && !ppm_run_;
        if (xrow_) {   // this card's rows, every expert, rounded (= one card's combine)
            const int r0 = mr0;
            q_.parallel_for<InkCombineR>(sycl::range<1>(size_t(mr1 - mr0) * h), [=](sycl::id<1> id) {
                const size_t t = id[0], m = r0 + t / h, ch = t % h;
                float acc = 0.f;
                for (int s = 0; s < TK; ++s) {
                    const size_t at = size_t(pp[m * TK + s]) * h + ch;
                    acc += w[m * TK + s] * (outq ? bfw(outq[at]) : bfr(outp[at]));
                }
                yb[m * h + ch] = bfr(acc);
            });
            return;
        }
        // bf16 expert outputs (prompt rows): 8 channels a work-item, 16-byte loads; each channel's sum in the same order
        if (outq && h % 8 == 0) {
            q_.parallel_for<InkCombineV>(sycl::range<1>(total / 8), [=](sycl::id<1> id) {
                const size_t t = id[0] * 8, m = t / h, ch = t % h;
                float acc[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[c] = 0.f;
                for (int s = 0; s < TK; ++s) {
                    const int e = sl[m * TK + s];
                    if (e >= e0 && e < e0 + en) {
                        const float ws = w[m * TK + s];
                        const sycl::vec<uint16_t, 8> v = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(outq + size_t(pp[m * TK + s]) * h + ch);
#pragma unroll
                        for (int c = 0; c < 8; ++c) acc[c] += ws * bfw(v[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) yb[t + c] = tp ? acc[c] : bfr(acc[c]);
            });
            return;
        }
        q_.parallel_for<InkCombine>(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t t = id[0], m = t / h, ch = t % h;
            float acc = 0.f;
            for (int s = 0; s < TK; ++s) {
                const int e = sl[m * TK + s];
                if (e >= e0 && e < e0 + en) {
                    const size_t at = size_t(pp[m * TK + s]) * h + ch;
                    acc += w[m * TK + s] * (outq ? bfw(outq[at]) : bfr(outp[at]));
                }
            }
            yb[t] = tp ? acc : bfr(acc);
        });
    }
}

// Every used expert's projection decoded in ONE launch: exact Inkling weights (bfr((e2m1*scale)*outer), as
// expert_bf16_pair), row-major BF16, coalesced reads; expert u goes to dst + u*N*K.  Then oneDNN's BF16 GEMM per
// expert (the dense prompt path).  GEMM rows are padded to a multiple of 32 so oneDNN builds few primitives; pad
// rows read the next expert's inputs and their outputs are overwritten by the next expert's GEMM (in order).
void Engine::dequant_used(PackedFormat f, int N, int K, const uint8_t* pay, const uint8_t* scl, size_t rb, size_t sb,
                          int nu, int outer_at, uint16_t* dst, int u0) {
    const int* ids = reinterpret_cast<const int*>(elist_) + u0;
    const float* outer = elist_ + outer_at + u0;
    const int e0 = we0_;
    if (f == PackedFormat::NVFP4) {
        const int KB = K / 16;
        q_.parallel_for<InkDqNv>(sycl::range<1>(size_t(nu) * N * KB), [=](sycl::id<1> id) {
            const size_t t = id[0], u = t / (size_t(N) * KB), r = t % (size_t(N) * KB), n = r / KB, kb = r % KB;
            const size_t el = size_t(ids[u] - e0);
            const float o = outer[u];
            const uint8_t* pw = pay + (el * N + n) * rb;
            const float sc = b70::e4m3_to_f32(scl[(el * N + n) * sb + kb]);
            const sycl::uint2 v = *reinterpret_cast<const sycl::uint2*>(pw + kb * 8);
            sycl::vec<uint16_t, 16> ov;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint32_t byte = ((b < 4 ? v[0] : v[1]) >> (8 * (b & 3))) & 0xFFu;
                ov[2 * b] = tobf((b70::e2m1_to_f32(uint8_t(byte & 15)) * sc) * o);
                ov[2 * b + 1] = tobf((b70::e2m1_to_f32(uint8_t(byte >> 4)) * sc) * o);
            }
            *reinterpret_cast<sycl::vec<uint16_t, 16>*>(dst + (u * N + n) * size_t(K) + kb * 16) = ov;
        });
    } else {
        const int KB = K / 32;
        q_.parallel_for<InkDqMx>(sycl::range<1>(size_t(nu) * N * KB * 2), [=](sycl::id<1> id) {
            const size_t t = id[0] / 2, half = id[0] % 2, u = t / (size_t(N) * KB), r = t % (size_t(N) * KB), n = r / KB, kb = r % KB;
            const size_t el = size_t(ids[u] - e0);
            const float sc = b70::e8m0_to_f32(scl[(el * N + n) * sb + kb]);
            const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(pay + (el * N + n) * rb + kb * 32 + half * 16);
            sycl::vec<uint16_t, 16> ov;
#pragma unroll
            for (int b = 0; b < 16; ++b) ov[b] = tobf(b70::e4m3_to_f32(uint8_t((v[b / 4] >> (8 * (b & 3))) & 0xFFu)) * sc);
            *reinterpret_cast<sycl::vec<uint16_t, 16>*>(dst + (u * N + n) * size_t(K) + kb * 32 + half * 16) = ov;
        });
    }
}

// int8 slot, rows other than one-row decode / key-split verify: rows [0, *posd + M) widened to bf16 (q * scale) into
// kvwk_ / kvwv_, which the bf16 attention kernels then read like a slot (full slots: cap = limit, no ring).
// A grid-stride loop with the row count read on the device: graph-safe, costs only the rows that exist.
void Engine::kv8_widen(const Slot& sl, int M) {
    const int K = c_.local.kv_heads * c_.local.head_dim / world_, lim = limit_, capS = sl.capS;
    const size_t per = size_t(K) / 16;
    const int8_t *kq = reinterpret_cast<const int8_t*>(sl.kc), *vq = reinterpret_cast<const int8_t*>(sl.vc);
    const float *ks = sl.ks, *vs = sl.vs, *vz = sl.v4 ? sl.vz : nullptr;
    uint16_t *wk = kvwk_, *wv = kvwv_;
    const int* posd = pos_d_;
    const size_t groups = std::min<size_t>(4096, std::max<size_t>(1, (size_t(lim) * per * 2 + 255) / 256));
    q_.parallel_for<InkKvWiden>(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const int n = sycl::min(*posd + M, lim);
        const size_t tot = size_t(n) * per;
        for (size_t t = it.get_global_id(0); t < 2 * tot; t += it.get_global_range(0)) {
            const bool isv = t >= tot;
            const size_t u = isv ? t - tot : t, r = u / per, c = (u % per) * 16;
            const float s = (isv ? vs : ks)[(c / 128) * capS + r];
            sycl::vec<uint16_t, 16> o;
            if (isv && vz) {   // k8v4: 16 values = 8 bytes
                const sycl::vec<uint8_t, 8> q = *reinterpret_cast<const sycl::vec<uint8_t, 8>*>(reinterpret_cast<const uint8_t*>(vq) + r * (K / 2) + c / 2);
                const float zz = vz[(c / 128) * capS + r];
#pragma unroll
                for (int e = 0; e < 8; ++e) { o[2 * e] = tobf((float(q[e] & 15u) - zz) * s); o[2 * e + 1] = tobf((float(q[e] >> 4) - zz) * s); }
            } else {
                const sycl::vec<int8_t, 16> q = *reinterpret_cast<const sycl::vec<int8_t, 16>*>((isv ? vq : kq) + r * K + c);
#pragma unroll
                for (int e = 0; e < 16; ++e) o[e] = tobf(float(q[e]) * s);
            }
            *reinterpret_cast<sycl::vec<uint16_t, 16>*>((isv ? wv : wk) + r * K + c) = o;
        }
    });
}

void Engine::hist_update(float* hist, const float* src, size_t ld, int n, int M) {
    const int* posd = pos_d_;
    const int lo = std::max(0, M - 3);
    q_.parallel_for<InkHist>(sycl::range<1>(size_t(M - lo) * n), [=](sycl::id<1> id) {
        const int m = lo + int(id[0] / n), ch = int(id[0] % n);
        hist[size_t((*posd + m) % 3) * n + ch] = bfr(src[size_t(m) * ld + ch]);
    });
}

void Engine::hist_update_v(int slot, int kind, const float* src, size_t ld, int n, int M) {
    float* vb = vbuf_ + (size_t(slot) * 4 + kind) * kMaxRows * size_t(h_);
    const int h = h_;
    q_.parallel_for<InkHistV>(sycl::range<1>(size_t(M) * n), [=](sycl::id<1> id) {
        const int m = int(id[0] / n), ch = int(id[0] % n);
        vb[size_t(m) * h + ch] = bfr(src[size_t(m) * ld + ch]);
    });
}

// Recording a two-card step (seg_rec_): this card's bytes into the peer's IN slot closes the segment; the next one
// starts with the peer's bytes in this card's IN slot (the replay meets the peer in between, as allreduce)
const void* Engine::seg_xchg(const void* src, size_t bytes) {
    TPX& x = *tpx_;
    const int me = rank_, peer = 1 - rank_;
    if (!seg_rec_ || bytes > size_t(64) * h_ * sizeof(float) || std::getenv("INK_SEG_HOSTCOPY")) throw std::runtime_error("seg_xchg");
    const int k = x.counter[me]++ % TPX::NS;
    const bool sdev = seg_dev_on() && x.flg[peer] && epoch_d_;
    const size_t jf = seg_dst_->g.size();
    if (sdev && jf >= 256) throw std::runtime_error("segment flags: too many exchanges");
    q_.memcpy(x.ib[peer][k], src, bytes);
    if (sdev) q_.memcpy(x.flg[peer] + jf * 16, epoch_d_, sizeof(uint32_t));
    seg_cur_->end_recording(q_);
    seg_dst_->g.push_back(std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(seg_cur_->finalize()));
    seg_dst_->slot.push_back(k);
    seg_dst_->n.push_back((bytes + 3) / 4);
    seg_cur_ = std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::modifiable>>(q_.get_context(), q_.get_device());
    seg_cur_->begin_recording(q_);
    if (sdev) { ink_seg_wait(q_, x.flg[me] + jf * 16, epoch_d_, x.ferr[me]); ++seg_waits_; }
    return x.ib[me][k];
}

void Engine::allreduce(float* buf, size_t n) {
    // Host-mediated: copy out, wait for our own copy, meet the other card's thread, copy its part in.
    // No event of one device is ever waited on by the other device's queue.
    TPX& x = *tpx_;
    const int me = rank_, peer = 1 - rank_;
    if (x.box[0] && n <= TPX::kBoxWords) {
        // device-side exchange: no host wait, so a whole decode step can be one graph
        const int par = x.mcount[me]++ & 1;
        uint32_t* to = x.box[peer] + size_t(par) * TPX::kBoxWords;
        uint32_t* own = x.box[me] + size_t(par) * TPX::kBoxWords;
        uint32_t* err = x.err + me;
        q_.parallel_for<InkMail>(sycl::range<1>(n), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const float v = buf[i];
            uint32_t w = sycl::bit_cast<uint32_t>(v);
            if (w == kEmpty) w = 0x7fc00000u;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(to[i]).store(w);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space> in(own[i]);
            uint32_t got = in.load();
            for (int it = 0; got == kEmpty && it < (1 << 20); ++it) got = in.load();
            if (got == kEmpty) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(*err).store(1u);
                got = 0x7fc00000u;
            }
            in.store(kEmpty);
            buf[i] = bfr(v + sycl::bit_cast<float>(got));
        });
        return;
    }
    if (seg_rec_ && n <= size_t(64) * h_) {
        // recording: the copy-out closes this segment; the add opens the next one (no host work now)
        const int k = x.counter[me]++ % TPX::NS;
        static const bool direct = !std::getenv("INK_SEG_HOSTCOPY");   // D2H straight into the peer's IN slot (MEASURED 26.2 -> 25.7 ms/step)
        float* mine = direct ? x.ib[peer][k] : x.hb[me][k];
        static const bool kcopy = std::getenv("INK_SEG_KCOPY") != nullptr;   // copy-out as a compute kernel (no copy-engine handoff)
        const bool sdev = seg_dev_on() && direct && x.flg[peer] && epoch_d_;
        const size_t jf = seg_dst_->g.size();   // this exchange's flag (the segment it closes)
        if (sdev && jf >= 256) throw std::runtime_error("segment flags: too many exchanges");
        // INK_SEG_SEND=0: device waits keep the copy-engine data + flag copies
        static const bool ksend = !(std::getenv("INK_SEG_SEND") && std::atoi(std::getenv("INK_SEG_SEND")) == 0);
        // INK_SEG_ABL (TIMING ONLY, wrong output; with INK_SEG_DEV=1): 1 no device waits, 2 no partial copy-out,
        // 4 the add reads a device buffer instead of the pinned IN slot (no PCIe read)
        static const int sabl = std::getenv("INK_SEG_ABL") ? std::atoi(std::getenv("INK_SEG_ABL")) : 0;
        if (sdev && (sabl & 2)) {
            q_.memcpy(x.flg[peer] + jf * 16, epoch_d_, sizeof(uint32_t));
        } else if (sdev && ksend && n % 64 == 0) {
            ink_seg_send(q_, buf, mine, int(n), epoch_d_, x.flg[peer] + jf * 16);
        } else {
            if (kcopy && n % 4 == 0) {
                const sycl::float4* src4 = reinterpret_cast<const sycl::float4*>(buf);
                sycl::float4* dst4 = reinterpret_cast<sycl::float4*>(mine);
                q_.parallel_for<InkCopyOut>(sycl::range<1>(n / 4), [=](sycl::id<1> i) { dst4[i[0]] = src4[i[0]]; });
            } else q_.memcpy(mine, buf, n * sizeof(float));
            if (sdev) q_.memcpy(x.flg[peer] + jf * 16, epoch_d_, sizeof(uint32_t));   // after the data (in-order queue)
        }
        seg_cur_->end_recording(q_);
        seg_dst_->g.push_back(std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(seg_cur_->finalize()));
        seg_dst_->slot.push_back(k);
        seg_dst_->n.push_back(n);
        seg_cur_ = std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::modifiable>>(q_.get_context(), q_.get_device());
        seg_cur_->begin_recording(q_);
        if (sdev && !(sabl & 1)) { ink_seg_wait(q_, x.flg[me] + jf * 16, epoch_d_, x.ferr[me]); ++seg_waits_; }
        const float* in = (sdev && (sabl & 4)) ? peer_ : x.ib[me][k];
        if (fold_add_) { peer_in_ = in; return; }
        q_.parallel_for<InkAddRoundS>(sycl::range<1>(n), [=](sycl::id<1> i) { buf[i[0]] = bfr(buf[i[0]] + in[i[0]]); });
        return;
    }
    if (seg_rec_) throw std::runtime_error("segment recording: large exchange");
    const int k = x.counter[me]++ % TPX::NS;
    float* mine = x.hb[me][k];
    const float* theirs = x.hb[peer][k];
    g_tp_stage[me] = 1;  // copying out
    const auto t0 = std::chrono::steady_clock::now();
    q_.memcpy(mine, buf, n * sizeof(float)).wait();
    const auto t1 = std::chrono::steady_clock::now();
    g_tp_wait_ms[me][0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++g_tp_n[me];
    if (n <= size_t(64) * h_) {
        // small (decode / verify): the host thread writes our part straight into the peer's pinned IN slot and the
        // add kernel reads its own IN slot over PCIe -- no copy-in command.  Slot k is reused NS exchanges later,
        // after this card's add kernel ran (its later copy-out waits behind it on the in-order queue).
        std::memcpy(x.ib[peer][k], mine, n * sizeof(float));
        g_tp_stage[me] = 2;
        x.bar.arrive_and_wait();
        g_tp_wait_ms[me][1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        g_tp_stage[me] = 3;
        g_tp_progress = now_ms();
        const float* in = x.ib[me][k];
        if (fold_add_) { peer_in_ = in; return; }
        q_.parallel_for<InkAddRoundH>(sycl::range<1>(n), [=](sycl::id<1> i) { buf[i[0]] = bfr(buf[i[0]] + in[i[0]]); });
        return;
    }
    g_tp_stage[me] = 2;  // waiting for the other card's thread
    x.bar.arrive_and_wait();
    g_tp_stage[me] = 3;
    g_tp_progress = now_ms();
    float* pr = peer_;
    q_.memcpy(pr, theirs, n * sizeof(float));
    q_.parallel_for<InkAddRound>(sycl::range<1>(n), [=](sycl::id<1> i) { buf[i[0]] = bfr(buf[i[0]] + pr[i[0]]); });
    // the peer must not overwrite our read slot before the copy-in ran: slots rotate over NS exchanges and every
    // exchange waits on its own copy-out, which runs after this card's earlier copy-in (in-order queue)
}

// Two cards, prompt rows: nmine bytes of this card's device data out, the peer's npeer bytes into dst (device).
// Host-mediated like allreduce()'s large path (copy out, wait, meet, copy in); slots rotate over NS exchanges.
void Engine::xchg_bytes(const void* src, size_t nmine, void* dst, size_t npeer) {
    TPX& x = *tpx_;
    const int me = rank_, peer = 1 - rank_;
    const int k = x.counter[me]++ % TPX::NS;
    void* mine = x.hb[me][k];
    const void* theirs = x.hb[peer][k];
    g_tp_stage[me] = 1;
    const auto t0 = std::chrono::steady_clock::now();
    q_.memcpy(mine, src, nmine).wait();
    const auto t1 = std::chrono::steady_clock::now();
    g_tp_wait_ms[me][0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++g_tp_n[me];
    g_tp_stage[me] = 2;
    x.bar.arrive_and_wait();
    g_tp_wait_ms[me][1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    g_tp_stage[me] = 3;
    g_tp_progress = now_ms();
    q_.memcpy(dst, theirs, npeer);
}

// Both cards hold the best (value, index) of their vocabulary half; the host picks (lowest index on ties).
// n rows' tokens: one card = next_; two cards = per row the better (value, lowest index on ties) of both halves
void Engine::final_tokens(int n, int* out) {
    if (world_ == 1) { q_.memcpy(out, next_, size_t(n) * sizeof(int)).wait(); return; }
    if (n > 64) throw std::runtime_error("final_tokens: 64 rows");
    float v[64]; int i[64];
    q_.memcpy(v, bestv_, size_t(n) * sizeof(float));
    q_.memcpy(i, next_, size_t(n) * sizeof(int)).wait();
    g_tp_stage[rank_] = 6;
    g_tp_progress = now_ms();
    TPX& x = *tpx_;
    for (int m = 0; m < n; ++m) { x.bv[rank_][m] = v[m]; x.bi[rank_][m] = i[m]; }
    x.bar.arrive_and_wait();
    for (int m = 0; m < n; ++m) {
        const float v0 = x.bv[0][m], v1 = x.bv[1][m];
        const int i0 = x.bi[0][m], i1 = x.bi[1][m];
        out[m] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    }
    x.bar.arrive_and_wait();
}

int Engine::final_token(int m) {
    float v; int i;
    if (world_ > 1) g_tp_stage[rank_] = 4;  // reading the token
    q_.memcpy(&v, bestv_ + m, sizeof(float));
    q_.memcpy(&i, next_ + m, sizeof(int)).wait();
    if (world_ == 1) return i;
    g_tp_stage[rank_] = 5;
    g_tp_progress = now_ms();
    TPX& x = *tpx_;
    x.bv[rank_][m] = v; x.bi[rank_][m] = i;
    x.bar.arrive_and_wait();
    const float v0 = x.bv[0][m], v1 = x.bv[1][m];
    const int i0 = x.bi[0][m], i1 = x.bi[1][m];
    x.bar.arrive_and_wait();
    return (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
}

// ---- EP pair
void Engine::ep_attach(int rank, TPX* x) {
    if (world_ != 1) throw std::runtime_error("ep_attach: one-card engines");
    ep_ = true; rank_ = rank; tpx_ = x;
    const size_t RSX = size_t(h_) + 64;
    for (int k = 0; k < 4; ++k) {
        x->epin[rank][k] = sycl::malloc_host<float>(size_t(64) * RSX, q_.get_context());
        if (!x->epin[rank][k]) throw std::runtime_error("EP: pinned slots");
        std::memset(x->epin[rank][k], 0, size_t(64) * RSX * sizeof(float));
    }
    x->flg[rank] = sycl::malloc_host<uint32_t>(size_t(256) * 16, q_.get_context());
    x->ferr[rank] = sycl::malloc_host<uint32_t>(16, q_.get_context());
    if (!x->flg[rank] || !x->ferr[rank]) throw std::runtime_error("EP: pinned flags");
    std::memset(x->flg[rank], 0, size_t(256) * 16 * sizeof(uint32_t));
    std::memset(x->ferr[rank], 0, 16 * sizeof(uint32_t));
    if (!epoch_d_) epoch_d_ = dev_.zeros<uint32_t>(16);
    epk_ = dev_.zeros<float>(size_t(64) * RSX);
    q_.wait();
}

int Engine::ep_handshake(int R) {
    TPX& x = *tpx_;
    if (x.ferr[rank_][0]) {
        std::printf("WARNING: EP exchange wait TIMED OUT on card %d (flag %u, wanted %u): output is not valid\n", rank_, x.ferr[rank_][1], x.ferr[rank_][2]);
        std::fflush(stdout);
    }
    x.epR[rank_] = R;
    x.sbar.arrive_and_wait();
    const int Rp = x.epR[1 - rank_];
    x.sbar.arrive_and_wait();
    return Rp;
}

// One visit's MoE, both cards' rows: [this card's M | the peer's Mp] (each card its own rows first: a row's sums do not
// depend on its place -- per-row expert arithmetic, slots summed by ascending expert id, experts split by id parity)
void Engine::experts_ep(const Layer& Ly, int M) {
    TPX& x = *tpx_;
    const int me = rank_, peer = 1 - rank_, h = h_, TK = c_.top_k;
    const int Mp = ep_mp_, Mg = M + Mp;
    if (Mg > int(kMaxRows) || TK != 8) throw std::runtime_error("EP: more than 64 rows or top-k != 8");
    const int RSX = h + 64;
    // 1. dispatch: this card's rows (fp32 MoE input, choices, weights) into the peer's slot, then the epoch into its flag
    {
        const int k = ep_j_ & 3;
        float* pk = epk_;
        const float* nm = row(NM);
        const int* sel = sel_;
        const float* wts = wts_;
        if (M > 0)
            q_.parallel_for<InkEpPack>(sycl::range<1>(size_t(M) * RSX), [=](sycl::id<1> id) {
                const size_t m = id[0] / RSX, c = id[0] % RSX;
                float v = 0.f;
                if (c < size_t(h)) v = nm[m * h + c];
                else if (c < size_t(h) + 8) v = sycl::bit_cast<float>(sel[m * 8 + (c - h)]);
                else if (c < size_t(h) + 16) v = wts[m * 8 + (c - h - 8)];
                pk[id[0]] = v;
            });
        ink_seg_send(q_, epk_, x.epin[peer][k], M * RSX, epoch_d_, x.flg[peer] + size_t(ep_j_) * 16);
        ink_seg_wait(q_, x.flg[me] + size_t(ep_j_) * 16, epoch_d_, x.ferr[me]);
        // the peer's rows after this card's: MoE input rows M.., choices, weights
        const float* in = x.epin[me][k];
        float* nmw = row(NM);
        int* selw = sel_;
        float* wtsw = wts_;
        if (Mp > 0)
            q_.parallel_for<InkEpUnpack>(sycl::range<1>(size_t(Mp) * (h + 16)), [=](sycl::id<1> id) {
                const size_t r = id[0] / (h + 16), c = id[0] % (h + 16);
                const float v = in[r * RSX + c];
                if (c < size_t(h)) nmw[(size_t(M) + r) * h + c] = v;
                else if (c < size_t(h) + 8) selw[(size_t(M) + r) * 8 + (c - h)] = sycl::bit_cast<int>(v);
                else wtsw[(size_t(M) + r) * 8 + (c - h - 8)] = v;
            });
        ++ep_j_;
    }
    // 2. this card's expert half (id parity = rank) for all Mg rows: unrounded partial sums in YB rows 0..Mg
    if (Mg > 0) {
        topk_grouped_ = false;   // the tables over Mg rows (InkGroupP)
        const int own0 = own_;
        own_ = me;
        ep_moe_ = true;
        experts_small(Ly, Mg);
        ep_moe_ = false;
        own_ = own0;
    }
    // 3. combine: the peer's rows' partials to the peer; this card's from the peer (added by the next kernel)
    {
        const int k = ep_j_ & 3;
        ink_seg_send(q_, row(YB) + size_t(M) * h, x.epin[peer][k], Mp * h, epoch_d_, x.flg[peer] + size_t(ep_j_) * 16);
        ink_seg_wait(q_, x.flg[me] + size_t(ep_j_) * 16, epoch_d_, x.ferr[me]);
        peer_in_ = M > 0 ? x.epin[me][k] : nullptr;
        ++ep_j_;
    }
}

void Engine::ep_assist(int Mp) {
    if (Mp <= 0) return;
    uint32_t* ep = epoch_d_;
    q_.single_task<InkEpEpochA>([=]() { ep[0] += 1u; });
    ep_j_ = 0;
    ep_mp_ = Mp;
    for (int vi = 0; vi < n_visits(); ++vi) {
        experts_ep(L_[visits_[size_t(vi)].physical], 0);
        peer_in_ = nullptr;
    }
    ep_mp_ = 0;
}

void Engine::run_seg(int M) {
    if (world_ == 1) {
        // one card: a verify pass of M rows recorded once as one graph and replayed (every per-user value is read on
        // the device: blk_ / seqtab_ / pos_d_), so ~1,300 launches a step do not wait on the host.  INK_GRAPH1=0: off
        static const bool g1 = !(std::getenv("INK_GRAPH1") && std::atoi(std::getenv("INK_GRAPH1")) == 0);
        if (!g1 || !seg_on_ || !use_graph || !verify_ || ep_step_ || M < 2 || M > int(kMaxRows)) { run(M); return; }
        SegStep& S = seg_[M];
        if (S.g.empty()) {
            q_.wait();
            sycl_ext::command_graph<sycl_ext::graph_state::modifiable> g(q_.get_context(), q_.get_device());
            g.begin_recording(q_);
            try { run(M); } catch (...) { g.end_recording(q_); throw; }
            g.end_recording(q_);
            S.g.push_back(std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(g.finalize()));
        }
        q_.ext_oneapi_graph(*S.g[0]);
        return;
    }
    if (!seg_on_ || M > (verify_ ? int(kMaxRows) : 8) || (tpx_ && tpx_->box[0])) { run(M); return; }
    TPX& x = *tpx_;
    const int me = rank_, peer = 1 - rank_;
    SegStep& S = seg_[M];
    auto align = [&] { x.counter[me] = (x.counter[me] + TPX::NS - 1) / TPX::NS * TPX::NS; };
    if (S.g.empty()) {
        align();
        const int c0 = x.counter[me];
        q_.wait();
        seg_dst_ = &S;
        seg_cur_ = std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::modifiable>>(q_.get_context(), q_.get_device());
        seg_cur_->begin_recording(q_);
        if (seg_dev_on() && x.flg[me] && epoch_d_) {
            uint32_t* ep = epoch_d_;
            q_.single_task<InkSegEpoch>([=]() { ep[0] += 1u; });
        }
        seg_rec_ = true;
        try { run(M); } catch (...) { seg_rec_ = false; seg_cur_->end_recording(q_); throw; }
        seg_rec_ = false;
        seg_cur_->end_recording(q_);
        S.g.push_back(std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(seg_cur_->finalize()));
        seg_cur_.reset();
        x.counter[me] = c0;   // recording exchanged nothing
        if (rank_ == 0 || seg_dev_on()) std::printf("two-card step M=%d recorded on card %d: %zu segments, %d device waits\n", M, rank_, S.g.size(), seg_waits_);
        seg_waits_ = 0;
        if (seg_dev_on() && x.flg[me] && epoch_d_) x.sbar.arrive_and_wait();   // both recorded before either waits on the device
    }
    align();
    const int c0 = x.counter[me];
    const size_t ns = S.g.size();
    static const bool nowait = std::getenv("INK_SEG_NOWAIT") != nullptr;   // TIMING ONLY: no exchange waits (wrong tokens)
    if (seg_dev_on() && x.flg[me] && epoch_d_) {   // the device waits: submit the whole step
        if (x.ferr[me][0]) {   // sticky (the waits stop waiting): say so loudly, every step
            std::printf("WARNING: two-card segment wait TIMED OUT on card %d (INK_SEG_DEV; flag %u, wanted %u): output is not valid\n",
                        me, x.ferr[me][1], x.ferr[me][2]);
            std::fflush(stdout);
        }
        for (size_t j = 0; j < ns; ++j) q_.ext_oneapi_graph(*S.g[j]);
        x.counter[me] = c0 + int(ns) - 1;
        g_tp_progress = now_ms();
        return;
    }
    for (size_t j = 0; j < ns; ++j) {
        sycl::event ev = q_.ext_oneapi_graph(*S.g[j]);
        if (j + 1 == ns) break;
        if (nowait) continue;
        const int k = S.slot[j];
        if ((c0 + int(j)) % TPX::NS != k) throw std::runtime_error("segment replay: slot order");
        g_tp_stage[me] = 1;
        const auto t0 = std::chrono::steady_clock::now();
        static const bool spin = std::getenv("INK_SEG_SPIN") != nullptr;   // poll the segment's event (MEASURED: no gain)
        if (spin) {
            while (ev.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {}
        } else ev.wait();
        const auto t1 = std::chrono::steady_clock::now();
        g_tp_wait_ms[me][0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++g_tp_n[me];
        static const bool direct = !std::getenv("INK_SEG_HOSTCOPY");
        if (!direct) std::memcpy(x.ib[peer][k], x.hb[me][k], S.n[j] * sizeof(float));
        g_tp_stage[me] = 2;
        static const bool spinbar = !(std::getenv("INK_SPINBAR") && std::atoi(std::getenv("INK_SPINBAR")) == 0);
        if (spinbar) x.sbar.arrive_and_wait();
        else x.bar.arrive_and_wait();
        g_tp_wait_ms[me][1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        g_tp_stage[me] = 3;
        g_tp_progress = now_ms();
    }
    x.counter[me] = c0 + int(ns) - 1;
}

int Engine::step(int token, std::vector<float>* logits_out) {
    want_logits_ = logits_out != nullptr;
    if (pos_ >= limit_) throw std::runtime_error("context full");
    q_.memcpy(tok_, &token, sizeof(int));
    const bool taps_saved = taps_on;
    taps_on = false;
    struct Restore { bool& f; bool v; ~Restore() { f = v; } } restore{taps_on, taps_saved};
    if (use_graph && !gexec_ && (world_ == 1 || (tpx_ && tpx_->box[0]))) {
        if (world_ > 1) gpar_ = tpx_->mcount[rank_];
        sycl_ext::command_graph<sycl_ext::graph_state::modifiable> g(q_.get_context(), q_.get_device());
        g.begin_recording(q_);
        run(1);
        g.end_recording(q_);
        gexec_ = std::make_unique<sycl_ext::command_graph<sycl_ext::graph_state::executable>>(g.finalize());
        if (world_ > 1) { gex_ = tpx_->mcount[rank_] - gpar_; tpx_->mcount[rank_] = gpar_; }   // recording ran nothing
    }
    // two cards: the graph's mailbox parities are baked from capture time; replay only on the same parity
    const bool replay = gexec_ && (world_ == 1 || ((tpx_->mcount[rank_] - gpar_) & 1) == 0);
    if (replay) {
        q_.ext_oneapi_graph(*gexec_);
        if (world_ > 1) tpx_->mcount[rank_] += gex_;
    } else if (world_ > 1 && !logits_out) run_seg(1);
    else run(1);
    if (logits_out) {
        logits_out->resize(c_.output_vocab);
        q_.memcpy(logits_out->data(), logits_, size_t(c_.output_vocab) * sizeof(float)).wait();
        if (last_raw_) for (float& v : *logits_out) v = c_.logit_cap * std::tanh(b70::bf16_to_f32(b70::f32_to_bf16(v)) / c_.logit_cap);
    }
    const int next = final_token();
    ++pos_;
    return next;
}

int Engine::prefill(const std::vector<int>& ids, std::vector<float>* logits_out, size_t start) {
    want_logits_ = logits_out != nullptr;
    if (pos_ + int(ids.size() - start) > limit_) throw std::runtime_error("context full");
    size_t at = start;
    while (at < ids.size()) {
        const int M = int(std::min<size_t>(size_t(mmax_), ids.size() - at));
        q_.memcpy(tok_, ids.data() + at, size_t(M) * sizeof(int));
        if (M == 1 && gexec_ && !mtp_) q_.ext_oneapi_graph(*gexec_);
        else run(M);
        if (mtp_) draft_commit(pos_, 0, M);
        pos_ += M;
        at += M;
        // a long prompt (hundreds of thousands of tokens) takes minutes: each finished chunk is progress for the
        // server's 120 s watchdog (two cards stamp at every exchange already)
        if (at < ids.size() && world_ == 1) { q_.wait(); g_tp_progress = now_ms(); }
    }
    if (logits_out) { logits_out->resize(c_.output_vocab); q_.memcpy(logits_out->data(), logits_, size_t(c_.output_vocab) * sizeof(float)); }
    return final_token();
}

// M rows at positions *pos_d .. *pos_d + M - 1; advances *pos_d by M.  M == 1 has no host value that
// depends on the position, so it is recorded once and replayed.
void Engine::run(int M) {
    const int vmax = verify_ ? int(kMaxRows) : 8;   // verify rows of several users: the paths that take up to 64 rows
    const int h = h_, MM = mmax_;
    // ppm: a pipeline-stage prompt chunk on a two-card engine -- every head, one card's arithmetic, no exchanges
    const bool ppm = ppm_run_ && M > 8;
    const int W = ppm ? 1 : world_;
    const int* posd = pos_d_;
    float* pool = pool_;
    const size_t RS = rs_;
    const float eps = c_.eps;
    if (pp_first()) {   // hidden = rms(embed[token], embed_norm)
        const uint16_t *Em = embed_, *w = embed_norm_;
        const int* tok = tok_;
        q_.parallel_for<InkEmbed>(sycl::nd_range<1>(size_t(M) * 256, 256), [=](sycl::nd_item<1> it) {
            const int m = int(it.get_group(0)), lid = int(it.get_local_id(0));
            const uint16_t* e = Em + size_t(tok[m]) * h;
            float ss = 0.f;
            for (int i = lid; i < h; i += 256) { const float v = bfw(e[i]); ss += v * v; }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = 1.f / sycl::sqrt(ss / float(h) + eps);
            for (int i = lid; i < h; i += 256) pool[size_t(HID) * RS + size_t(m) * h + i] = bfr((bfw(e[i]) * r) * bfw(w[i]));
        });
    }
    auto copy = [&](int from, int to) { q_.memcpy(row(to), row(from), size_t(M) * h * sizeof(float)); };
    std::vector<int> bank, pre_bank, prev_bank;
    int next_bank = 0;
    if (!pp_first()) { bank = pp_in_.bank; pre_bank = pp_in_.pre_bank; prev_bank = pp_in_.prev_bank; next_bank = pp_in_.next_bank; }
    const float conv_static = 1.f / std::sqrt(float(1 + c_.conv)), conv_dyn = 1.f / std::sqrt(float(1 + c_.conv * 2));
    auto job = [&](const std::vector<int>& b, int partial, const float* query, int out) {
        MixJob J{};
        if (b.size() + 1 > size_t(kMixRows)) throw std::runtime_error("bank too deep");
        for (size_t r = 0; r < b.size(); ++r) J.rows[r] = b[r];
        J.rows[b.size()] = partial;
        J.n = int(b.size()) + 1;
        J.query = query;
        J.out = out;
        return J;
    };
    int vi = -1;
    // INK_SECT=1: host-wall time per section of the prompt path (waits after each section; slows the run)
    static const bool sect_on = std::getenv("INK_SECT") != nullptr;
    auto sect_t = std::chrono::steady_clock::now();
    auto mark = [&](int k) {
        if (!sect_on || M == 1) return;
        q_.wait();
        const auto now = std::chrono::steady_clock::now();
        sect_ms_[k] += std::chrono::duration<double, std::milli>(now - sect_t).count();
        sect_t = now;
    };
    mark(7);
    if (ep_step_ && verify_) {   // EP pass: a new step epoch, exchange flags from 0
        uint32_t* ep = epoch_d_;
        q_.single_task<InkEpEpoch>([=]() { ep[0] += 1u; });
        ep_j_ = 0;
    }
    for (const auto& v : visits_) {
        ++vi;
        if (vi < vbeg_ || (vend_ >= 0 && vi >= vend_)) continue;
        static const int tapmode = std::getenv("INK_TAPMODE") ? std::atoi(std::getenv("INK_TAPMODE")) : 0;
        if (taps_on && tapmode != 2) {
            const int o = tapmode == 1 ? 1 : 0;
            if (vi == 5 + o || vi == 23 + o || vi == 41 + o) copy(HID, vi == 5 + o ? TAP0 : vi == 23 + o ? TAP1 : TAP2);
        }
        const int i = v.physical;
        const Layer& Ly = L_[i];
        const Slot& sl = S_[v.cache_slot];
        const auto& a = v.sliding ? c_.local : c_.full;
        const int H = a.heads / W, KVH = a.kv_heads / W, D = a.head_dim, K = KVH * D, R = c_.rel_dim, Q = H * D;
        if (i == c_.loop_start && v.pass == 0) { copy(HID, PRE); pre_bank = bank; }
        if (i == c_.loop_start && v.has_message) {
            copy(HID, PREV);
            prev_bank.assign(bank.begin() + pre_bank.size() + 1, bank.end());
            copy(PRE, HID);
            bank = pre_bank;
        }
        if (ppm_run_ && vi == pa_vi_ && ppm_xhost_) pp_export_a(M, next_bank);
        // prompt rows of a message visit: the mixes also write the attention gates' normalized bf16 inputs (GateCat's
        // work; same arithmetic and reductions); INK_NO_CATF=1 = GateCat (MEASURED 12-01: GateCat 25 ms a 4K pass)
        static const bool catf_on = !std::getenv("INK_NO_CATF") && !std::getenv("INK_NO_FUSE_GLUE");
        // INK_VCATF=1 (test): verify rows too -- their mixes then run on mix_t (the kernel that writes the gate inputs)
        static const bool vcatf_on = std::getenv("INK_VCATF") && std::atoi(std::getenv("INK_VCATF")) == 1;
        const bool catf = catf_on && v.has_message && ((M >= 64 && !verify_) || (vcatf_on && verify_ && gsmv_ && M >= 2 && M <= 8));
        if (v.has_message) {
            const size_t off = size_t(i - c_.loop_start) * 2 * h;
            MixBatch mb{};
            mb.j[0] = job(prev_bank, PREV, xq_ + off, M0);
            mb.j[1] = job(prev_bank, PREV, xkv_ + off, M1);
            mb.j[2] = job(prev_bank, PREV, xkv_ + off + h, M2);
            mb.j[3] = job(prev_bank, PREV, xq_ + off + h, M3);
            mb.count = 4;
            if (catf) for (int j = 0; j < 3; ++j) mb.j[j].cat[0] = xcatb_ + size_t(j) * MM * 2 * h + h;   // the gates' msg halves
            mix(mb, M);
        }
        int in[3] = {HID, HID, HID};
        static const bool fuse_glue = !std::getenv("INK_NO_FUSE_GLUE");   // prompt rows: glue chains in one kernel each
        static const int tapmode_a = std::getenv("INK_TAPMODE") ? std::atoi(std::getenv("INK_TAPMODE")) : 0;
        const bool fuse_a = fuse_glue && M >= 32 && !verify_ && i && !v.has_message && !(taps_on && tapmode_a == 2);
        bool normed = false;
        if (fuse_a) {
            const int nin = v.sliding ? 1 : 3;
            const MixJob J = job(bank, HID, Ly.aq, X0);
            MNArgs A{};
            for (int r = 0; r < J.n; ++r) A.rows[r] = J.rows[r];
            A.n = J.n;
            const uint16_t* w[3] = {Ly.nq, Ly.nk, Ly.nv};
            for (int j = 0; j < nin; ++j) { A.query[j] = Ly.aq + (v.sliding ? 0 : size_t(j) * h); A.nw[j] = w[j]; A.nout[j] = nb_ + size_t(j) * MM * h; }
            A.cnt = nin;
            mix_norm_p(A, M);
            normed = true;
        }
        if (i && !fuse_a) {
            MixBatch mb{};
            const int nin = v.sliding ? 1 : 3;
            for (int j = 0; j < nin; ++j) mb.j[j] = job(bank, HID, Ly.aq + (v.sliding ? 0 : size_t(j) * h), X0 + j);
            if (catf) {   // the gates' cur halves (a window visit's one mix is all three gates' cur)
                if (v.sliding) for (int k = 0; k < 3; ++k) mb.j[0].cat[k] = xcatb_ + size_t(k) * MM * 2 * h;
                else for (int j = 0; j < 3; ++j) mb.j[j].cat[0] = xcatb_ + size_t(j) * MM * 2 * h;
            }
            mb.count = nin;
            mix(mb, M);
            for (int j = 0; j < 3; ++j) in[j] = v.sliding ? X0 : X0 + j;
        }
        {
            static const int tapmode = std::getenv("INK_TAPMODE") ? std::atoi(std::getenv("INK_TAPMODE")) : 0;
            if (taps_on && tapmode == 2 && (vi == 5 || vi == 23 || vi == 41)) copy(in[0], vi == 5 ? TAP0 : vi == 23 ? TAP1 : TAP2);
        }
        if (v.has_message) {
            GateBatch gb{};
            int ctrl[3] = {0, 1, 2};
            for (int j = 0; j < 3; ++j) gb.j[j] = GateJob{in[j], M0 + j, G0 + j, Ly.cgain[j], Ly.cforget[j]};
            gb.count = 3;
            const bool fuse_g = fuse_glue && M >= 32 && !verify_;
            const uint16_t* gw[3] = {Ly.nq, Ly.nk, Ly.nv};
            uint16_t* go[3] = {nb_, nb_ + size_t(MM) * h, nb_ + 2 * size_t(MM) * h};
            gates(gb, Ly, ctrl, M, fuse_g ? gw : nullptr, fuse_g ? go : nullptr, catf);
            for (int j = 0; j < 3; ++j) in[j] = G0 + j;
            normed = fuse_g;
        }
        int nrm[3];
        bool same = false;
        if (normed) {   // the fused kernels wrote the bf16 GEMM inputs (nb_)
            same = v.sliding && !v.has_message;
            nrm[0] = N0; nrm[1] = same ? N0 : N1; nrm[2] = same ? N0 : N2;
        } else {
            NormBatch nb{};
            const bool gemm = M >= 32 || (gsm_ && M <= 8);
            const bool pad4 = (i4_ && M <= 8 && Ly.Wp4.pay) || (i8v_ && M >= 2 && M <= vmax && Ly.WpR);
            if (v.sliding && !v.has_message) {
                nb.j[0] = pad4 ? NormJob{in[0], Ly.nq, N0, xpad_, kp_} : NormJob{in[0], Ly.nq, N0, gemm ? nb_ : nullptr}; nb.count = 1;
                nrm[0] = nrm[1] = nrm[2] = N0;
                same = true;
            } else {
                const uint16_t* w[3] = {Ly.nq, Ly.nk, Ly.nv};
                for (int j = 0; j < 3; ++j)
                    nb.j[j] = pad4 ? NormJob{in[j], w[j], N0 + j, xpad_ + size_t(j) * kMaxRows * kp_, kp_} : NormJob{in[j], w[j], N0 + j, gemm ? nb_ + size_t(j) * MM * h : nullptr};
                nb.count = 3;
                nrm[0] = N0; nrm[1] = N1; nrm[2] = N2;
            }
            rms(nb, M);
        }
        const int NA = ppm ? Ly.NAF : Ly.NA, NB = ppm ? Ly.NBF : Ly.NB, NC = ppm ? Ly.NCF : Ly.NC;
        static const int i8m_ks = std::getenv("INK_I8M") ? std::atoi(std::getenv("INK_I8M")) : 0;   // MEASURED 11-24: 8-row FMA GEMV slower than b70::launch_fp8_smallm (33.5 -> 38.6 ms/step): opt-in
        if (i8m_ks > 0 && Ly.WpQ && M >= 2 && M <= 8 &&
            ink_es_gemv_i8m(q_, InkI8MArgs{Ly.WpQ, Ly.WpS, NA + NB + NC, h, M, row(nrm[0]), row(nrm[1]), row(nrm[2]), size_t(h), projA_, projB_, projC_,
                                           size_t(NA), size_t(NB), size_t(NC), NA, NA + NB, 0, 0.f}, i8m_ks)) {
        } else if (i8v_ && M >= 2 && M <= vmax && Ly.WpR && same && projAll_ && [&] {
                // one input for all three segments (sliding visits): one launch over NA + NB + NC rows, then the three
                // segments are views of the [M][NA + NB + NC] result
                return i8_small(Ly.WpR, Ly.WpS, 0, NA + NB + NC, kp_, xpad_, projAll_, M);
            }()) {
            split_proj(NA, NB, NC, M);
        } else if (i8v_ && M >= 2 && M <= vmax && Ly.WpR && [&] {
                const uint16_t* xs[3] = {xpad_, same ? xpad_ : xpad_ + size_t(kMaxRows) * kp_, same ? xpad_ : xpad_ + 2 * size_t(kMaxRows) * kp_};
                // one launch for the three segments (each its own input / output, the single launches' plan): INK_PROJ1=0 off
                static const bool proj1 = !(std::getenv("INK_PROJ1") && std::atoi(std::getenv("INK_PROJ1")) == 0);
                if (proj1 && (NA + NB + NC) / 16 < 1024 && kp_ < 12288) {
                    auto ok = [&](int r0, int n, const uint16_t* X, float* Y) {
                        b70::QuantWeight w;
                        w.fmt = b70::Fmt::INT8; w.N = n; w.K = kp_; w.row_bytes = kp_; w.row_scales = 1;
                        w.payload = reinterpret_cast<const uint8_t*>(Ly.WpR) + size_t(r0) * kp_;
                        w.scales = Ly.WpS + r0;
                        return b70::fp8_smallm_ok(w, M, X, Y);
                    };
                    if (ok(0, NA, xs[0], projA_) && ok(NA, NB, xs[1], projB_) && ok(NA + NB, NC, xs[2], projC_)) {
                        InkI8Seg sa{};
                        sa.W = Ly.WpR; sa.S = Ly.WpS; sa.Kp = kp_; sa.row_bytes = kp_; sa.M = M;
                        sa.N = NA + NB + NC; sa.e1 = NA; sa.e2 = NA + NB;
                        sa.X[0] = xs[0]; sa.X[1] = xs[1]; sa.X[2] = xs[2];
                        sa.Y[0] = projA_; sa.Y[1] = projB_; sa.Y[2] = projC_;
                        ink_i8_smallm_seg(q_, sa);
                        return true;
                    }
                }
                return i8_small(Ly.WpR, Ly.WpS, 0, NA, kp_, xs[0], projA_, M) && i8_small(Ly.WpR, Ly.WpS, NA, NB, kp_, xs[1], projB_, M) &&
                       i8_small(Ly.WpR, Ly.WpS, NA + NB, NC, kp_, xs[2], projC_, M);
            }()) {
        } else if (i4_ && M <= 8 && Ly.Wp4.pay && [&] {
                const uint16_t* xs[3] = {xpad_, same ? xpad_ : xpad_ + size_t(kMaxRows) * kp_, same ? xpad_ : xpad_ + 2 * size_t(kMaxRows) * kp_};
                return i4_gemv(Ly.Wp4, 0, NA, xs[0], projA_, M) && i4_gemv(Ly.Wp4, NA, NB, xs[1], projB_, M) && i4_gemv(Ly.Wp4, NA + NB, NC, xs[2], projC_, M);
            }()) {
        } else if (gsm_ && M <= 8 && [&] {
                const uint16_t* xs[3] = {nb_, same ? nb_ : nb_ + size_t(MM) * h, same ? nb_ : nb_ + 2 * size_t(MM) * h};
                return gsm_dense(Ly.Wp, NA, h, xs[0], projA_, M) && gsm_dense(Ly.Wp + size_t(NA) * h, NB, h, xs[1], projB_, M) &&
                       gsm_dense(Ly.Wp + size_t(NA + NB) * h, NC, h, xs[2], projC_, M);
            }()) {
        } else if (M == 1) {
            static const int ksp = std::getenv("INK_KS_WP") ? std::atoi(std::getenv("INK_KS_WP")) : 2;   // MEASURED 11-24: Wp+Wo 235 -> 204 ms (KS 4 -> 2)
            static const int esk = std::getenv("INK_ESI8") ? std::atoi(std::getenv("INK_ESI8")) : 8;   // MEASURED 11-24: KS 8 186.7 ms vs SIMT gemvt8 204   // ESIMD int8 GEMV, value = K split
            if (Ly.WpQ && esk > 0 && ink_es_gemv_i8(q_, InkI8Args{Ly.WpQ, Ly.WpS, NA + NB + NC, h, row(nrm[0]), row(nrm[1]), row(nrm[2]), projA_, projB_, projC_, NA, NA + NB, 0, 0.f}, esk)) {
            } else if (Ly.WpQ) gemvt8<0>(Ly.WpQ, Ly.WpS, NA + NB + NC, h, ksp, row(nrm[0]), projA_, NA, row(nrm[1]), projB_, NA + NB, row(nrm[2]), projC_);
            else gemvt<0>(Ly.WpT, NA + NB + NC, h, 2, row(nrm[0]), projA_, NA, row(nrm[1]), projB_, NA + NB, row(nrm[2]), projC_);
        } else {
            const uint16_t* xb[3] = {nb_, same ? nb_ : nb_ + size_t(MM) * h, same ? nb_ : nb_ + 2 * size_t(MM) * h};
            if (M <= 8)
                gemvtm<0>(Ly.WpT, NA + NB + NC, h, 2, M, row(nrm[0]), row(nrm[1]), row(nrm[2]), h, projA_, NA, NA, projB_, NB, NA + NB, projC_, NC,
                          NA + NB + NC);
            else {
                const uint16_t* WpX = ppm ? Ly.WpF : Ly.Wp;
                dense(WpX, NA, h, row(nrm[0]), h, xb[0], projA_, NA, M, true);
                dense(WpX + size_t(NA) * h, NB, h, row(nrm[1]), h, xb[1], projB_, NB, M, true);
                dense(WpX + size_t(NA + NB) * h, NC, h, row(nrm[2]), h, xb[2], projC_, NC, M, true);
            }
        }
        mark(0);
        const int oq = kOQ, orel = Q, osink = Q + H * R, og = Q + H * R + 32;
        {   // per (row, head): q/rel clip, k/v short conv + clip / value norm, cache append
            float *pA = projA_, *pB = projB_, *pC = projC_;
            const uint16_t *qs = ppm ? Ly.qsB : Ly.qs, *rsc = ppm ? Ly.rsB : Ly.rs, *kw = ppm ? Ly.kwB : Ly.kw, *vw = ppm ? Ly.vwB : Ly.vw;
            // ppm: kv heads [kvo, kvo + KVH / 2) are this card's (its TP slot), the others go to the staging rows
            const bool pw = ppm;
            const int kvo = rank_ * (KVH / 2), kvh2 = KVH / 2, Kh = K / 2;
            uint16_t *kc2 = sl.kc2, *vc2 = sl.vc2;
            float *kh0 = sl.khist, *vh0 = sl.vhist;
            uint16_t *kc0 = sl.kc, *vc0 = sl.vc;
            const int cap = sl.cap;
            const bool q8 = sl.kv8;   // int8 rows + one scale per (kv head, row): absmax / 127
            const bool v4 = sl.v4;    // k8v4: V 4-bit
            float *ksc0 = sl.ks, *vsc0 = sl.vs, *vzc0 = sl.vz;
            float *kh = kh0, *vh = vh0, *ksc = ksc0, *vsc = vsc0, *vzc = vzc0;   // the prompt-row kernels: the active user's
            uint16_t *kc = kc0, *vc = vc0;
            const int capS = sl.capS;
            const bool sliding = v.sliding;
            const float qk_clip = c_.qk_clip, rel_clip = c_.rel_clip, cscale = v.sliding ? conv_static : conv_dyn;
            const float alpha = c_.log_alpha, lfloor = float(c_.log_floor);
            const int taps = c_.conv, G = H + 2 * KVH, koff = ppm ? 0 : Ly.koff, kfull = Ly.kfull;
            // the rel-position bias table of the matrix-unit attention (rows >= 2), built here per (row, q head) from
            // the clipped rel values (was the InkBias launch): bias[m][j][e] = bf(sum_r rel[m][j][r] * table[r][e])
            static const bool post_bias = !std::getenv("INK_SEP_BIAS");
            const bool pb = post_bias && M >= 2 && D == 128 && !std::getenv("INK_ATT_SIMT") && !std::getenv("INK_NO_ATTES") && Ly.E % 1024 == 0;
            if (pb && !bias_) bias_ = dev_.alloc<uint16_t>(size_t(mmax_) * std::max(c_.local.heads, c_.full.heads) * std::max(c_.window, c_.rel_extent));
            // INK_BIAS_T (default 1): the table built by its own kernel after InkPost, 16 rows a work-group (the
            // table columns read once for 16 rows); 0 = inside InkPost, one row a work-group (MEASURED 12-01: InkPost
            // 91 ms a 4K pass, ~1.9 ms a visit for ~0.4 ms of work)
            static const bool bias_t = !(std::getenv("INK_BIAS_T") && std::atoi(std::getenv("INK_BIAS_T")) == 0);
            // verify rows (2..31): the table inside InkPost (one launch fewer a visit; the same sums)
            const bool use_bt = bias_t && M >= 32 && !verify_;
            uint16_t* bsp = pb && !use_bt ? bias_ : nullptr;
            post_bias_done_ = pb;
            const uint16_t* tbl = Ly.table;
            const int Eb = Ly.E;
            static const bool fold_hv = !std::getenv("INK_SEP_HISTV");   // verify ring inputs stored by the kernels that read them
            const bool hvf = fold_hv && M > 1 && verify_ && !std::getenv("INK_HV_NOK");
            float* vbK = hvf ? vbuf_ + (size_t(v.cache_slot) * 4 + 0) * kMaxRows * size_t(h) : nullptr;
            float* vbV = hvf ? vbuf_ + (size_t(v.cache_slot) * 4 + 1) * kMaxRows * size_t(h) : nullptr;
            // INK_POST_R (default 1): prompt rows, 8 rows of one head a work-group (InkPost's per-row arithmetic and
            // group reductions, so the same bits); the rows' loads are issued together and the convolution's earlier
            // rows come from registers.  MEASURED 12-01: InkPost 58 ms a 4K pass as one row a work-group (latency).
            static const bool post_r = !(std::getenv("INK_POST_R") && std::atoi(std::getenv("INK_POST_R")) == 0);
            constexpr int RP = 8;
            // INK_POST_S (default 1): one sub-group a (row, head), 8 values a lane, sub-group reductions (no work-group
            // barrier); the same arithmetic per value, the sums of squares / extrema reduced in another order
            static const bool post_s = !(std::getenv("INK_POST_S") && std::atoi(std::getenv("INK_POST_S")) == 0);
            if (post_s && post_r && M >= 32 && !bsp && !vbK && D == 128 && R == 16) q_.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<InkPostS>(sycl::nd_range<1>(size_t((M + 7) / 8) * G * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int ga = int(it.get_group(0)), grp = ga % G, m = (ga / G) * 8 + int(sg.get_group_linear_id());
                const int lane = int(sg.get_local_linear_id());
                if (m >= M) return;   // whole sub-group; no work-group barrier below
                const int pos = *posd + m;
                const float tau = sliding ? 1.f : 1.f + alpha * sycl::log(sycl::fmax(1.f, float(pos + 1) / lfloor));
                float* A = pA + size_t(m) * NA;
                if (grp < H) {
                    const int j = grp;
                    float p[8];
                    float ss = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int d = lane + 16 * k;
                        p[k] = bfr(A[oq + j * D + d]) * bfw(qs[j * D + d]);
                        ss += p[k] * p[k];
                    }
                    const float s = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                    const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(s) + 1e-6f));
#pragma unroll
                    for (int k = 0; k < 8; ++k) A[oq + j * D + lane + 16 * k] = bfr(bfr(p[k] * f) * tau);
                    const float r = bfr(A[orel + j * R + lane]) * bfw(rsc[j * R + lane]);
                    const float s2 = sycl::reduce_over_group(sg, r * r, sycl::plus<float>());
                    const float f2 = sycl::fmin(1.f, rel_clip / (sycl::sqrt(s2) + 1e-6f));
                    A[orel + j * R + lane] = bfr(bfr(r * f2) * tau);
                    return;
                }
                const bool isk = grp < H + KVH;
                const int kh_i = isk ? grp - H : grp - H - KVH;
                const float* hist = isk ? kh : vh;
                const uint16_t* w = isk ? kw : vw;
                const float* P = isk ? pB : pC;
                const int ld = isk ? NB : NC;
                const float* dyn = P + size_t(m) * ld + K;
                float z[8];
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ch = kh_i * D + lane + 16 * k;
                    const float x = bfr(P[size_t(m) * ld + ch]);
                    float sum = 0.f;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) {
                        const bool on = lag <= pos;
                        const float xl = lag == 0 ? x : (m - lag >= 0 ? bfr(P[size_t(m - lag) * ld + ch]) : hist[size_t(((pos - lag) % 3 + 3) % 3) * K + ch]);
                        const float wt = sliding ? bfw(w[ch * 4 + 3 - lag]) : bfw(w[lag * kfull + koff + ch]) + bfr(dyn[kh_i * 4 + lag]);
                        if (on) sum += xl * wt;
                    }
                    z[k] = bfr((x + sum) * cscale);
                    ss += z[k] * z[k];
                }
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                if (isk) {
                    const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(ss) + 1e-6f));
#pragma unroll
                    for (int k = 0; k < 8; ++k) z[k] = bfr(bfr(z[k] * f) * 1.f);
                } else {
                    const float f = 1.f / sycl::sqrt(ss / float(D) + eps);
#pragma unroll
                    for (int k = 0; k < 8; ++k) z[k] = bfr(z[k] * f);
                }
                if (q8 && v4 && !isk) {
                    float lo = z[0], hi = z[0];
#pragma unroll
                    for (int k = 1; k < 8; ++k) { lo = sycl::fmin(lo, z[k]); hi = sycl::fmax(hi, z[k]); }
                    lo = sycl::reduce_over_group(sg, lo, sycl::minimum<float>());
                    hi = sycl::reduce_over_group(sg, hi, sycl::maximum<float>());
                    const float sc = sycl::fmax((hi - lo) / 15.f, 1.0e-8f);
                    const float zp = sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(-lo / sc + 0.5f)));
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int ch = kh_i * D + lane + 16 * k;
                        const uint32_t qi = uint32_t(sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(z[k] / sc + zp + 0.5f))));
                        const uint32_t qn = sycl::select_from_group(sg, qi, uint32_t(lane) ^ 1u);
                        if ((lane & 1) == 0) reinterpret_cast<uint8_t*>(vc)[size_t(pos % cap) * (K / 2) + ch / 2] = uint8_t(qi | (qn << 4));
                    }
                    if (lane == 0) { vsc[size_t(kh_i) * capS + pos % cap] = sc; vzc[size_t(kh_i) * capS + pos % cap] = zp; }
                } else if (q8) {
                    float am = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) am = sycl::fmax(am, sycl::fabs(z[k]));
                    am = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
                    const float sc = am / 127.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int ch = kh_i * D + lane + 16 * k;
                        const float qv = am > 0.f ? sycl::rint(z[k] * (127.f / am)) : 0.f;
                        reinterpret_cast<int8_t*>(isk ? kc : vc)[size_t(pos % cap) * K + ch] = int8_t(sycl::clamp(qv, -127.f, 127.f));
                    }
                    if (lane == 0) (isk ? ksc : vsc)[size_t(kh_i) * capS + pos % cap] = sc;
                } else if (pw) {
                    const bool mine = kh_i >= kvo && kh_i < kvo + kvh2;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c2 = (mine ? kh_i - kvo : (kh_i < kvo ? kh_i : kh_i - kvh2)) * D + lane + 16 * k;
                        (mine ? (isk ? kc : vc) : (isk ? kc2 : vc2))[size_t(pos % cap) * Kh + c2] = tobf(z[k]);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) (isk ? kc : vc)[size_t(pos % cap) * K + kh_i * D + lane + 16 * k] = tobf(z[k]);
                }
            });
            });
            else if (post_r && M >= 32 && !bsp && !vbK) q_.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<InkPostR>(sycl::nd_range<1>(size_t((M + RP - 1) / RP) * G * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int ga = int(it.get_group(0)), mb = ga / G, grp = ga % G, d = int(it.get_local_id(0));
                auto g = it.get_group();
                const int m0 = mb * RP, nr = sycl::min(RP, M - m0);   // uniform
                const int pos0 = *posd;
                if (grp < H) {
                    const int j = grp;
                    const float qw = bfw(qs[j * D + d]);
                    float pv[RP];
#pragma unroll
                    for (int r = 0; r < RP; ++r) pv[r] = r < nr ? bfr(pA[size_t(m0 + r) * NA + oq + j * D + d]) * qw : 0.f;
                    auto sg = it.get_sub_group();
                    const bool sg0 = sg.get_group_linear_id() == 0;
                    const float rw = sg0 ? bfw(rsc[j * R + d]) : 0.f;
                    float rr[RP];
#pragma unroll
                    for (int r = 0; r < RP; ++r) rr[r] = sg0 && r < nr ? bfr(pA[size_t(m0 + r) * NA + orel + j * R + d]) * rw : 0.f;
#pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (r >= nr) break;
                        const int pos = pos0 + m0 + r;
                        const float tau = sliding ? 1.f : 1.f + alpha * sycl::log(sycl::fmax(1.f, float(pos + 1) / lfloor));
                        float* A = pA + size_t(m0 + r) * NA;
                        const float p = pv[r];
                        const float s = sycl::reduce_over_group(g, p * p, sycl::plus<float>());
                        const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(s) + 1e-6f));
                        A[oq + j * D + d] = bfr(bfr(p * f) * tau);
                        if (sg0) {
                            const float rv0 = rr[r];
                            const float s2 = sycl::reduce_over_group(sg, rv0 * rv0, sycl::plus<float>());
                            const float f2 = sycl::fmin(1.f, rel_clip / (sycl::sqrt(s2) + 1e-6f));
                            A[orel + j * R + d] = bfr(bfr(rv0 * f2) * tau);
                        }
                    }
                    return;
                }
                const bool isk = grp < H + KVH;
                const int kh_i = isk ? grp - H : grp - H - KVH;
                const int ch = kh_i * D + d;
                const float* hist = isk ? kh : vh;
                const uint16_t* w = isk ? kw : vw;
                const float* P = isk ? pB : pC;
                const int ld = isk ? NB : NC;
                float xr[RP + 3];   // rows m0 - 3 .. m0 + nr - 1 (the chunk's rows only; earlier ones come from hist)
#pragma unroll
                for (int i = 0; i < RP + 3; ++i) {
                    const int mm = m0 - 3 + i;
                    xr[i] = (mm >= 0 && mm < m0 + nr) ? bfr(P[size_t(mm) * ld + ch]) : 0.f;
                }
                float wst[4];
                if (sliding) {
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) wst[lag] = bfw(w[ch * 4 + 3 - lag]);
                } else {
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) wst[lag] = bfw(w[lag * kfull + koff + ch]);
                }
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    if (r >= nr) break;
                    const int m = m0 + r, pos = pos0 + m;
                    const float x = xr[r + 3];
                    const float* dyn = P + size_t(m) * ld + K;
                    float sum = 0.f;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) {
                        const bool on = lag <= pos;
                        const float xl = lag == 0 ? x : (m - lag >= 0 ? xr[r + 3 - lag] : hist[size_t(((pos - lag) % 3 + 3) % 3) * K + ch]);
                        const float wt = sliding ? wst[lag] : wst[lag] + bfr(dyn[kh_i * 4 + lag]);
                        if (on) sum += xl * wt;
                    }
                    float z = bfr((x + sum) * cscale);
                    const float ss = sycl::reduce_over_group(g, z * z, sycl::plus<float>());
                    if (isk) {
                        const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(ss) + 1e-6f));
                        z = bfr(bfr(z * f) * 1.f);
                    } else {
                        const float f = 1.f / sycl::sqrt(ss / float(D) + eps);
                        z = bfr(z * f);
                    }
                    if (q8 && v4 && !isk) {
                        const float lo = sycl::reduce_over_group(g, z, sycl::minimum<float>());
                        const float hi = sycl::reduce_over_group(g, z, sycl::maximum<float>());
                        const float sc = sycl::fmax((hi - lo) / 15.f, 1.0e-8f);
                        const float zp = sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(-lo / sc + 0.5f)));
                        const uint32_t qi = uint32_t(sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(z / sc + zp + 0.5f))));
                        auto sgv = it.get_sub_group();
                        const uint32_t qn = sycl::select_from_group(sgv, qi, sgv.get_local_linear_id() ^ 1u);
                        if ((d & 1) == 0) reinterpret_cast<uint8_t*>(vc)[size_t(pos % cap) * (K / 2) + ch / 2] = uint8_t(qi | (qn << 4));
                        if (d == 0) { vsc[size_t(kh_i) * capS + pos % cap] = sc; vzc[size_t(kh_i) * capS + pos % cap] = zp; }
                    } else if (q8) {
                        const float am = sycl::reduce_over_group(g, sycl::fabs(z), sycl::maximum<float>());
                        const float sc = am / 127.f;
                        const float qv = am > 0.f ? sycl::rint(z * (127.f / am)) : 0.f;
                        reinterpret_cast<int8_t*>(isk ? kc : vc)[size_t(pos % cap) * K + ch] = int8_t(sycl::clamp(qv, -127.f, 127.f));
                        if (d == 0) (isk ? ksc : vsc)[size_t(kh_i) * capS + pos % cap] = sc;
                    } else if (pw) {
                        const bool mine = kh_i >= kvo && kh_i < kvo + kvh2;
                        const int c2 = (mine ? kh_i - kvo : (kh_i < kvo ? kh_i : kh_i - kvh2)) * D + d;
                        (mine ? (isk ? kc : vc) : (isk ? kc2 : vc2))[size_t(pos % cap) * Kh + c2] = tobf(z);
                    } else
                        (isk ? kc : vc)[size_t(pos % cap) * K + ch] = tobf(z);
                }
            });
            });
            else q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> rls(sycl::range<1>(16), cgh);
            // verify rows: each row's user, position and row-in-block from the block table, that user's caches / rings
            const int* bk = verify_ && M <= kMaxRows && !pw ? blk_ : nullptr;
            const SeqSlot* stab = seqtab_ + v.cache_slot;
            const size_t nsl = S_.size();
            cgh.parallel_for<InkPost>(sycl::nd_range<1>(size_t(M) * G * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int ga = int(it.get_group(0)), m = ga / G, grp = ga % G, d = int(it.get_local_id(0));
                auto g = it.get_group();
                int pos = *posd + m, jr = m;   // jr: the row within its user's block (the conv's earlier rows)
                float *kh = kh0, *vh = vh0, *ksc = ksc0, *vsc = vsc0, *vzc = vzc0;
                uint16_t *kc = kc0, *vc = vc0;
                if (bk) {
                    const int* bb = bk + 1 + 4 * bk[64 + m];
                    jr = m - bb[1];
                    pos = bb[3] + jr;
                    const SeqSlot& U = stab[size_t(bb[0]) * nsl];
                    kh = U.khist; vh = U.vhist; kc = U.kc; vc = U.vc; ksc = U.ks; vsc = U.vs; vzc = U.vz;
                }
                const float tau = sliding ? 1.f : 1.f + alpha * sycl::log(sycl::fmax(1.f, float(pos + 1) / lfloor));
                float* A = pA + size_t(m) * NA;
                if (grp < H) {
                    const int j = grp;
                    const float p = bfr(A[oq + j * D + d]) * bfw(qs[j * D + d]);
                    const float s = sycl::reduce_over_group(g, p * p, sycl::plus<float>());
                    const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(s) + 1e-6f));
                    A[oq + j * D + d] = bfr(bfr(p * f) * tau);
                    auto sg = it.get_sub_group();
                    if (sg.get_group_linear_id() == 0) {
                        const float r = bfr(A[orel + j * R + d]) * bfw(rsc[j * R + d]);
                        const float s2 = sycl::reduce_over_group(sg, r * r, sycl::plus<float>());
                        const float f2 = sycl::fmin(1.f, rel_clip / (sycl::sqrt(s2) + 1e-6f));
                        const float rv = bfr(bfr(r * f2) * tau);
                        A[orel + j * R + d] = rv;
                        if (bsp) rls[d] = rv;
                    }
                    if (bsp) {   // uniform per work-group
                        sycl::group_barrier(g);
                        const int e0 = d * 8;
                        for (int eb = e0; eb < Eb; eb += 128 * 8) {
                            float b[8];
#pragma unroll
                            for (int e = 0; e < 8; ++e) b[e] = 0.f;
#pragma unroll
                            for (int r = 0; r < 16; ++r) {   // the reference's order: r = 0..15
                                const float rl = rls[r];
                                const sycl::vec<uint16_t, 8> tv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(tbl + size_t(r) * Eb + eb);
#pragma unroll
                                for (int e = 0; e < 8; ++e) b[e] += rl * bfw(tv[e]);
                            }
                            sycl::vec<uint16_t, 8> o;   // the table is stored distance-reversed (see InkAttnArgs::bias)
#pragma unroll
                            for (int e = 0; e < 8; ++e) o[7 - e] = tobf(b[e]);
                            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(bsp + (size_t(m) * H + j) * Eb + (Eb - 8 - eb)) = o;
                        }
                    }
                    return;
                }
                const bool isk = grp < H + KVH;
                const int kh_i = isk ? grp - H : grp - H - KVH;
                const int ch = kh_i * D + d;
                float* hist = isk ? kh : vh;
                const uint16_t* w = isk ? kw : vw;
                const float* P = isk ? pB : pC;
                const int ld = isk ? NB : NC;
                const float x = bfr(P[size_t(m) * ld + ch]);
                if (vbK) (isk ? vbK : vbV)[size_t(m) * h + ch] = x;
                const float* dyn = P + size_t(m) * ld + K;
                float sum = 0.f;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {   // taps == 4 (geometry check); loads not serialized by a variable bound
                    const bool on = lag <= pos;
                    const float xl = lag == 0 ? x : (jr - lag >= 0 ? bfr(P[size_t(m - lag) * ld + ch]) : hist[size_t(((pos - lag) % 3 + 3) % 3) * K + ch]);
                    const float wt = sliding ? bfw(w[ch * 4 + 3 - lag]) : bfw(w[lag * kfull + koff + ch]) + bfr(dyn[kh_i * 4 + lag]);
                    if (on) sum += xl * wt;
                }
                float z = bfr((x + sum) * cscale);
                if (M == 1) hist[size_t(pos % (taps - 1)) * K + ch] = x;
                const float ss = sycl::reduce_over_group(g, z * z, sycl::plus<float>());
                if (isk) {
                    const float f = sycl::fmin(1.f, qk_clip / (sycl::sqrt(ss) + 1e-6f));
                    z = bfr(bfr(z * f) * 1.f);
                } else {
                    const float f = 1.f / sycl::sqrt(ss / float(D) + eps);
                    z = bfr(z * f);
                }
                if (q8 && v4 && !isk) {   // k8v4 V (Wrapzii's K8/V4): asymmetric 4-bit, range / 15, integer zero point
                    const float lo = sycl::reduce_over_group(g, z, sycl::minimum<float>());
                    const float hi = sycl::reduce_over_group(g, z, sycl::maximum<float>());
                    const float sc = sycl::fmax((hi - lo) / 15.f, 1.0e-8f);
                    const float zp = sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(-lo / sc + 0.5f)));
                    const uint32_t qi = uint32_t(sycl::fmax(0.f, sycl::fmin(15.f, sycl::floor(z / sc + zp + 0.5f))));
                    auto sgv = it.get_sub_group();
                    const uint32_t qn = sycl::select_from_group(sgv, qi, sgv.get_local_linear_id() ^ 1u);
                    if ((d & 1) == 0) reinterpret_cast<uint8_t*>(vc)[size_t(pos % cap) * (K / 2) + ch / 2] = uint8_t(qi | (qn << 4));
                    if (d == 0) { vsc[size_t(kh_i) * capS + pos % cap] = sc; vzc[size_t(kh_i) * capS + pos % cap] = zp; }
                } else if (q8) {   // uniform per launch; the work-group is one head's 128 channels
                    const float am = sycl::reduce_over_group(g, sycl::fabs(z), sycl::maximum<float>());
                    const float sc = am / 127.f;
                    const float qv = am > 0.f ? sycl::rint(z * (127.f / am)) : 0.f;
                    reinterpret_cast<int8_t*>(isk ? kc : vc)[size_t(pos % cap) * K + ch] = int8_t(sycl::clamp(qv, -127.f, 127.f));
                    if (d == 0) (isk ? ksc : vsc)[size_t(kh_i) * capS + pos % cap] = sc;
                } else if (pw) {
                    const bool mine = kh_i >= kvo && kh_i < kvo + kvh2;
                    const int c2 = (mine ? kh_i - kvo : (kh_i < kvo ? kh_i : kh_i - kvh2)) * D + d;
                    (mine ? (isk ? kc : vc) : (isk ? kc2 : vc2))[size_t(pos % cap) * Kh + c2] = tobf(z);
                } else
                    (isk ? kc : vc)[size_t(pos % cap) * K + ch] = tobf(z);
            });
            });
            if (pb && use_bt) {
                // bias[m][j][e] = bf(sum_r rel[m][j][r] * table[r][e]), r = 0..15 (InkPost's order and arithmetic)
                const float* pAc = pA;
                uint16_t* bo = bias_;
                const int Hq = H, NAq = NA, orq = orel;
                constexpr int RBT = 16;
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> rl(sycl::range<1>(RBT * 16), cgh);
                    cgh.parallel_for<InkBiasT>(sycl::nd_range<1>(size_t((M + RBT - 1) / RBT) * Hq * 128, 128), [=](sycl::nd_item<1> it) {
                        const int g = int(it.get_group(0)), j = g % Hq, m0 = (g / Hq) * RBT, d = int(it.get_local_id(0));
                        for (int t = d; t < RBT * 16; t += 128) {
                            const int mm = m0 + t / 16;
                            rl[t] = mm < M ? pAc[size_t(mm) * NAq + orq + j * 16 + t % 16] : 0.f;
                        }
                        sycl::group_barrier(it.get_group());
                        // 4 columns a thread a pass (16 x 4 table values in registers; 8 spilled ~19 registers)
                        for (int eb = d * 4; eb < Eb; eb += 128 * 4) {
                            float tv[16][4];
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const sycl::vec<uint16_t, 4> t4 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(tbl + size_t(r) * Eb + eb);
#pragma unroll
                                for (int e = 0; e < 4; ++e) tv[r][e] = bfw(t4[e]);
                            }
                            for (int mi = 0; mi < RBT; ++mi) {
                                const int m = m0 + mi;
                                if (m >= M) break;
                                float b[4];
#pragma unroll
                                for (int e = 0; e < 4; ++e) b[e] = 0.f;
#pragma unroll
                                for (int r = 0; r < 16; ++r) {
                                    const float rv = rl[mi * 16 + r];
#pragma unroll
                                    for (int e = 0; e < 4; ++e) b[e] += rv * tv[r][e];
                                }
                                sycl::vec<uint16_t, 4> o;   // distance-reversed (see InkAttnArgs::bias)
#pragma unroll
                                for (int e = 0; e < 4; ++e) o[3 - e] = tobf(b[e]);
                                *reinterpret_cast<sycl::vec<uint16_t, 4>*>(bo + (size_t(m) * Hq + j) * Eb + (Eb - 4 - eb)) = o;
                            }
                        }
                    });
                });
            }
            if (M > 1 && verify_) { if (!hvf) { hist_update_v(v.cache_slot, 0, projB_, NB, K, M); hist_update_v(v.cache_slot, 1, projC_, NC, K, M); } }
            else if (M > 1) { hist_update(sl.khist, projB_, NB, K, M); hist_update(sl.vhist, projC_, NC, K, M); }
        }
        mark(1);
        {   // attention over the cached window
            const int cap = sl.cap, win = sl.win, E = Ly.E, groups = H / KVH;
            const float scale = 1.f / std::sqrt(float(D));
            const float* pA = projA_;
            const uint16_t *kc = sl.kc, *vc = sl.vc, *table = Ly.table;
            float* aout = aout_;
            uint16_t* aoutb = aoutb_;
            // int8 slot: one row and key-split verify rows read the int8 cache directly; any other path (prompt rows,
            // debug switches) reads a bf16 copy of the rows so far
            static const bool kv8_es = !std::getenv("INK_NO_ATTES") && !std::getenv("INK_NO_ATTSPLIT") && !std::getenv("INK_ATT_SIMT") &&
                                       !std::getenv("INK_OLD_ATTB") && !std::getenv("INK_ATT_CMP");
            const bool kv8_native = sl.kv8 && (M == 1 || (M <= vmax && kv8_es && D == 128));
            if (sl.kv8 && !kv8_native) { kv8_widen(sl, M); kc = kvwk_; vc = kvwv_; }
            const int8_t* k8 = kv8_native ? reinterpret_cast<const int8_t*>(kc) : nullptr;
            const int8_t* v8 = kv8_native ? reinterpret_cast<const int8_t*>(vc) : nullptr;
            const float *ks8 = sl.ks, *vs8 = sl.vs, *vz8 = sl.v4 ? sl.vz : nullptr;
            const int capS = sl.capS;
            if (M == 1) {
                // split-K decode attention: key blocks of 128 in parallel.  K1 scores + block max/sum,
                // K2 weights bf(exp(s - high) / sum) with the global max/sum + block partial P.V,
                // K3 sums the blocks in order and applies the output gate.
                float* scores = scores_;
                float* stat = att_stat_;
                float* part = att_part_;
                const int limit = limit_, NCH = (win + 127) / 128;
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> qsm(sycl::range<1>(144), cgh), red(sycl::range<1>(16), cgh);
                    cgh.parallel_for<InkAtt1>(sycl::nd_range<1>(size_t(H) * NCH * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        const int gi = int(it.get_group(0)), j = gi / NCH, c = gi % NCH, lid = int(it.get_local_id(0));
                        const int pos = *posd, count = sycl::min(pos + 1, win), first = pos + 1 - count;
                        if (c * 128 >= count) return;
                        auto sg = it.get_sub_group();
                        const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
                        qsm[lid] = pA[oq + j * D + lid];
                        if (lid < 16) qsm[128 + lid] = pA[orel + j * R + lid];
                        sycl::group_barrier(it.get_group());
                        const int ii = c * 128 + sgid * 16 + lane;
                        float s = -INFINITY;
                        if (ii < count) {
                            float dot = 0.f;
                            if (k8) {
                                const size_t rw = size_t((first + ii) % cap);
                                const int8_t* kr = k8 + rw * K + (j / groups) * D;
                                for (int d0 = 0; d0 < 128; d0 += 16) {
                                    const sycl::vec<int8_t, 16> kv = *reinterpret_cast<const sycl::vec<int8_t, 16>*>(kr + d0);
#pragma unroll
                                    for (int e = 0; e < 16; ++e) dot += qsm[d0 + e] * float(kv[e]);
                                }
                                dot *= ks8[size_t(j / groups) * capS + rw];
                            } else {
                                const uint16_t* kr = kc + size_t((first + ii) % cap) * K + (j / groups) * D;
                                for (int d0 = 0; d0 < 128; d0 += 8) {
                                    const sycl::vec<uint16_t, 8> kv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(kr + d0);
#pragma unroll
                                    for (int e = 0; e < 8; ++e) dot += qsm[d0 + e] * bfw(kv[e]);
                                }
                            }
                            const float qk = bfr(bfr(dot) * scale);
                            const int distance = pos - (first + ii);
                            float bias = 0.f;
                            if (distance < E)
                                for (int r = 0; r < 16; ++r) bias += qsm[128 + r] * bfw(table[size_t(r) * E + distance]);
                            s = bfr(qk + bfr(bias));
                            scores[size_t(j) * limit + ii] = s;
                        }
                        const float cmax = sycl::reduce_over_group(it.get_group(), s, sycl::maximum<float>());
                        const float csum = sycl::reduce_over_group(it.get_group(), ii < count ? sycl::exp(s - cmax) : 0.f, sycl::plus<float>());
                        if (lid == 0) { stat[(size_t(j) * NCH + c) * 2] = cmax; stat[(size_t(j) * NCH + c) * 2 + 1] = csum; }
                    });
                });
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> wl(sycl::range<1>(128), cgh), pv(sycl::range<1>(8 * 128), cgh);
                    cgh.parallel_for<InkAtt2>(sycl::nd_range<1>(size_t(H) * NCH * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        const int gi = int(it.get_group(0)), j = gi / NCH, c = gi % NCH, d = int(it.get_local_id(0));
                        const int pos = *posd, count = sycl::min(pos + 1, win), first = pos + 1 - count;
                        if (c * 128 >= count) return;
                        auto sg = it.get_sub_group();
                        const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
                        const int nch = (count + 127) / 128;
                        const float sink = bfr(pA[osink + j]);
                        float high = sink;
                        for (int x = 0; x < nch; ++x) high = sycl::fmax(high, stat[(size_t(j) * NCH + x) * 2]);
                        float sum = sycl::exp(sink - high);
                        for (int x = 0; x < nch; ++x) sum += stat[(size_t(j) * NCH + x) * 2 + 1] * sycl::exp(stat[(size_t(j) * NCH + x) * 2] - high);
                        const int ii = c * 128 + d;
                        wl[d] = ii < count ? bfr(sycl::exp(scores[size_t(j) * limit + ii] - high) / sum) : 0.f;
                        sycl::group_barrier(it.get_group());
                        const int hd = (j / groups) * D, nk = sycl::min(128, count - c * 128);
                        float acc[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
                        for (int kk = 0; kk < 16; ++kk) {
                            const int k = sgid * 16 + kk;
                            if (k < nk) {
                                const float w = wl[k];
                                const size_t rw = size_t((first + c * 128 + k) % cap);
                                if (v8 && vz8) {   // k8v4: 8 values = 4 bytes, low nibble first
                                    const sycl::vec<uint8_t, 4> vv = *reinterpret_cast<const sycl::vec<uint8_t, 4>*>(
                                        reinterpret_cast<const uint8_t*>(v8) + rw * (K / 2) + (hd + lane * 8) / 2);
                                    const float ws = w * vs8[size_t(hd / D) * capS + rw], zz = vz8[size_t(hd / D) * capS + rw];
#pragma unroll
                                    for (int e = 0; e < 4; ++e) {
                                        acc[2 * e] = sycl::fma(ws, float(vv[e] & 15u) - zz, acc[2 * e]);
                                        acc[2 * e + 1] = sycl::fma(ws, float(vv[e] >> 4) - zz, acc[2 * e + 1]);
                                    }
                                } else if (v8) {
                                    const sycl::vec<int8_t, 8> vv = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(v8 + rw * K + hd + lane * 8);
                                    const float ws = w * vs8[size_t(hd / D) * capS + rw];
#pragma unroll
                                    for (int e = 0; e < 8; ++e) acc[e] = sycl::fma(ws, float(vv[e]), acc[e]);
                                } else {
                                    const sycl::vec<uint16_t, 8> vv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(vc + rw * K + hd + lane * 8);
#pragma unroll
                                    for (int e = 0; e < 8; ++e) acc[e] = sycl::fma(w, bfw(vv[e]), acc[e]);
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
#pragma unroll
                        for (int e = 0; e < 8; ++e) pv[sgid * 128 + lane * 8 + e] = acc[e];
                        sycl::group_barrier(it.get_group());
                        float o = 0.f;
                        for (int t = 0; t < 8; ++t) o += pv[t * 128 + d];
                        part[(size_t(j) * NCH + c) * 128 + d] = o;
                    });
                });
                q_.parallel_for<InkAtt3>(sycl::nd_range<1>(size_t(H) * 128, 128), [=](sycl::nd_item<1> it) {
                    const int j = int(it.get_group(0)), d = int(it.get_local_id(0));
                    const int pos = *posd, count = sycl::min(pos + 1, win), nch = (count + 127) / 128;
                    float acc = 0.f;
                    for (int x = 0; x < nch; ++x) acc += part[(size_t(j) * NCH + x) * 128 + d];
                    const float ov = bfr(bfr(acc) * sigm(bfr(pA[og + j * D + d])));
                    aout[j * D + d] = ov;
                    aoutb[j * D + d] = tobf(ov);
                });
            } else if ((M >= 16 || (M >= 2 && D == 128 && (cap % 16 == 0 || !v.sliding) && !std::getenv("INK_OLD_ATTB") && !std::getenv("INK_NO_ATTES"))) &&
                       !std::getenv("INK_ATT_SIMT")) {
                // prompt rows and verify rows (2..15) on the matrix unit (tools/inkling2_moe_gemm.cpp); verify rows used
                // InkAttB (a sub-group per row and head walking every key: 175 us a visit at ~300 keys on two cards)
                if (!bias_) bias_ = dev_.alloc<uint16_t>(size_t(mmax_) * std::max(c_.local.heads, c_.full.heads) * std::max(c_.window, c_.rel_extent));
                uint16_t* bs = bias_;
                const int Hh = H;
                // bias[m][j][d] = bf(sum_r rel[m][j][r] * table[r][d]), the reference's summation order
                if (!post_bias_done_) q_.parallel_for<InkBias>(sycl::range<1>(size_t(M) * Hh * (E / 16)), [=](sycl::id<1> id) {
                    const size_t t = id[0], d0 = (t % (E / 16)) * 16, mj = t / (E / 16);
                    const int m = int(mj / Hh), j = int(mj % Hh);
                    float b[16];
#pragma unroll
                    for (int e = 0; e < 16; ++e) b[e] = 0.f;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {   // same order per output: r = 0..15
                        const float rl = pA[size_t(m) * NA + orel + j * 16 + r];
                        const sycl::vec<uint16_t, 16> tv = *reinterpret_cast<const sycl::vec<uint16_t, 16>*>(table + size_t(r) * E + d0);
#pragma unroll
                        for (int e = 0; e < 16; ++e) b[e] += rl * bfw(tv[e]);
                    }
                    sycl::vec<uint16_t, 16> o;   // distance-reversed (see InkAttnArgs::bias)
#pragma unroll
                    for (int e = 0; e < 16; ++e) o[15 - e] = tobf(b[e]);
                    *reinterpret_cast<sycl::vec<uint16_t, 16>*>(bs + mj * E + (E - 16 - d0)) = o;
                });
                static const bool att_es = !std::getenv("INK_NO_ATTES");   // ESIMD flash (GRIMOIRE flash_esimd design)
                static const bool att_cmp = std::getenv("INK_ATT_CMP") != nullptr;
                if (att_es && att_cmp && D == 128 && (cap % 16 == 0 || !v.sliding)) {   // debug: ESIMD vs the joint_matrix kernel on the same inputs
                    static int ncmp = 0;
                    float* o2 = sycl::malloc_device<float>(size_t(M) * Q, q_);
                    uint16_t* b2 = sycl::malloc_device<uint16_t>(size_t(M) * Q, q_);
                    ink_attn_prompt(q_, InkAttnArgs{pA, NA, oq, orel, osink, og, H, groups, E, table, kc, vc, cap, K, win, scale, o2, b2, Q, posd, M, bs});
                    ink_attn_esimd(q_, InkAttnArgs{pA, NA, oq, orel, osink, og, H, groups, E, table, kc, vc, cap, K, win, scale, aout, aoutb, Q, posd, M, bs});
                    q_.wait();
                    std::vector<float> h1(size_t(M) * Q), h2(size_t(M) * Q);
                    q_.memcpy(h1.data(), o2, h1.size() * 4).wait();
                    q_.memcpy(h2.data(), aout, h2.size() * 4).wait();
                    double md = 0, mx = 0; size_t nd = 0, worst = 0;
                    for (size_t k = 0; k < h1.size(); ++k) { const double d = std::fabs(double(h1[k]) - h2[k]); if (d > md) { md = d; worst = k; } if (d > 0) ++nd; mx = std::max(mx, double(std::fabs(h1[k]))); }
                    if (ncmp++ < 60) std::printf("attcmp visit %d sliding %d M %d: max|d| %.5f (max|ref| %.3f) at row %zu col %zu, %zu of %zu differ\n", vi, int(v.sliding), M, md, mx, worst / Q, worst % Q, nd, h1.size());
                    sycl::free(o2, q_); sycl::free(b2, q_);
                } else if (ppm) {   // each half of the kv heads from its rows: this card's slot, then the staging rows
                    const int kvh2 = KVH / 2, kvo = rank_ * kvh2, Kh = K / 2;
                    for (int half = 0; half < 2; ++half) {
                        const int ks = half == 0 ? kvo : (kvo == 0 ? kvh2 : 0), j0 = ks * groups;
                        InkAttnArgs ah{pA, NA, oq + j0 * D, orel + j0 * R, osink + j0, og + j0 * D, H / 2, groups, E, table,
                                       half == 0 ? kc : sl.kc2, half == 0 ? vc : sl.vc2, cap, Kh, win, scale, aout + size_t(j0) * D,
                                       aoutb + size_t(j0) * D, Q, posd, M, bs + size_t(j0) * E};
                        ah.Hb = H;
                        ink_attn_esimd(q_, ah);
                    }
                } else if (att_es && D == 128 && (cap % 16 == 0 || !v.sliding)) {
                    InkAttnArgs aa{pA, NA, oq, orel, osink, og, H, groups, E, table, kc, vc, cap, K, win, scale, aout, aoutb, Q, posd, M, bs};
                    if (k8) { aa.ks = ks8; aa.vs = vs8; aa.capS = capS; aa.vz = vz8; }   // int8 cache: the key-split kernel reads it
                    static const bool att_split = !std::getenv("INK_NO_ATTSPLIT");
                    if (att_split && M <= vmax) {   // verify rows: one thread per (head, 256-key slice), then a merge
                        // slices sized like GRIMOIRE's verify attention (~768 threads, >= 32 keys a slice): MEASURED 11-24
                        static const int chunk_env = std::getenv("INK_ATT_CHUNK") ? std::atoi(std::getenv("INK_ATT_CHUNK")) : 64;
                        // at most INK_ATT_NSMAX (256) slices: a long context widens each slice in the kernel instead of
                        // launching (and merging) limit / 64 slices on every step (262K context: 4,097 slices, 818 MB of partials)
                        static const int nsmax = std::getenv("INK_ATT_NSMAX") ? std::max(8, std::atoi(std::getenv("INK_ATT_NSMAX"))) : 256;
                        const int chunk = chunk_env == 32 ? 32 : (chunk_env / 64) * 64, nsplit = std::min(nsmax, (std::min(win, limit_) + 15 + chunk) / chunk);
                        if (!attpart_) {   // once, for the widest case (graph chains keep the pointer)
                            attpart_n_ = size_t(std::min(nsmax, (limit_ + 15 + 32) / 32)) * std::max(c_.local.heads, c_.full.heads) * 8 * 130;
                            attpart_ = dev_.alloc<float>(attpart_n_);
                        }
                        if (size_t(nsplit) * H * 8 * 130 > attpart_n_) throw std::runtime_error("attention partials");
                        aa.nsplit = nsplit; aa.chunk = chunk; aa.part = attpart_;
                        if (verify_ && M <= kMaxRows) {   // each block of rows: its user's caches (blk_ / seqtab_)
                            aa.blk = blk_; aa.stab = seqtab_ + v.cache_slot; aa.nsl = int(S_.size());
                        }
                    }
                    ink_attn_esimd(q_, aa);
                }
                else
                    ink_attn_prompt(q_, InkAttnArgs{pA, NA, oq, orel, osink, og, H, groups, E, table, kc, vc, cap, K, win, scale, aout, aoutb, Q, posd, M, bs});
            } else if (M >= 16) {
                // prompt rows: a work-group = 16 consecutive query rows of one head (one sub-group each); every 16-key
                // tile of K / V goes through SLM once for all 16 rows.  Same per-score arithmetic as the M <= 8 path.
                const int RB = 16, nb = (M + RB - 1) / RB;
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> qs(sycl::range<1>(RB * 144), cgh);
                    sycl::local_accessor<float, 1> kt(sycl::range<1>(16 * 132), cgh);
                    sycl::local_accessor<float, 1> vt(sycl::range<1>(16 * 128), cgh);
                    cgh.parallel_for<InkAttT>(sycl::nd_range<1>(size_t(nb) * H * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto g = it.get_group();
                        auto sg = it.get_sub_group();
                        const int lid = int(it.get_local_id(0)), r = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
                        const int b = int(it.get_group(0)) / H, j = int(it.get_group(0)) % H;
                        const int m = b * RB + r, mlast = sycl::min(M - 1, b * RB + RB - 1);
                        const bool live = m < M;
                        const int base = *posd;
                        const int pos = base + m;
                        const int count = sycl::min(pos + 1, win), first = pos + 1 - count;
                        const int pfirst = base + b * RB, lo = sycl::max(0, pfirst + 1 - sycl::min(pfirst + 1, win)), hi = base + mlast;
                        const float* A = pA + size_t(live ? m : 0) * NA;
#pragma unroll
                        for (int e = 0; e < 8; ++e) qs[r * 144 + lane * 8 + e] = live ? A[oq + j * D + lane * 8 + e] : 0.f;
                        qs[r * 144 + 128 + lane] = live ? A[orel + j * R + lane] : 0.f;
                        const int hd = (j / groups) * D;
                        float* ktp = kt.template get_multi_ptr<sycl::access::decorated::no>().get();
                        float* vtp = vt.template get_multi_ptr<sycl::access::decorated::no>().get();
                        auto load_tile = [&](float* t, const uint16_t* src, int k0, int pitch) {
                            // 16 keys x 128 dims, 256 threads x 8 elements
                            const int kk = lid / 16, d0 = (lid % 16) * 8, kp = k0 + kk;
                            if (kp <= hi) {
                                const sycl::vec<uint16_t, 8> v = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src + size_t(kp % cap) * K + hd + d0);
#pragma unroll
                                for (int e = 0; e < 8; ++e) t[kk * pitch + d0 + e] = bfw(v[e]);
                            }
                        };
                        auto score = [&](int kp) {
                            const int k = kp & 15;
                            float s = 0.f;
#pragma unroll 8
                            for (int d0 = 0; d0 < 128; ++d0) s += qs[r * 144 + d0] * kt[k * 132 + d0];
                            const float qk = bfr(bfr(s) * scale);
                            const int distance = pos - kp;
                            float bias = 0.f;
                            if (distance < E)
                                for (int rr = 0; rr < 16; ++rr) bias += qs[r * 144 + 128 + rr] * bfw(table[size_t(rr) * E + distance]);
                            return bfr(qk + bfr(bias));
                        };
                        float mx = -INFINITY, l = 0.f;
                        for (int k0 = lo; k0 <= hi; k0 += 16) {
                            sycl::group_barrier(g);
                            load_tile(ktp, kc, k0, 132);
                            sycl::group_barrier(g);
                            const int kp = k0 + lane;
                            if (live && kp >= first && kp <= pos) {
                                const float s = score(kp);
                                if (s > mx) { l = l * sycl::exp(mx - s) + 1.f; mx = s; } else l += sycl::exp(s - mx);
                            }
                        }
                        const float gm = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                        const float lsum = sycl::reduce_over_group(sg, mx == -INFINITY ? 0.f : l * sycl::exp(mx - gm), sycl::plus<float>());
                        const float sink = live ? bfr(A[osink + j]) : 0.f;
                        const float high = sycl::fmax(sink, gm);
                        const float sum = sycl::exp(sink - high) + lsum * sycl::exp(gm - high);
                        float acc[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
                        for (int k0 = lo; k0 <= hi; k0 += 16) {
                            sycl::group_barrier(g);
                            load_tile(ktp, kc, k0, 132);
                            load_tile(vtp, vc, k0, 128);
                            sycl::group_barrier(g);
                            const int kp = k0 + lane;
                            const float w = (live && kp >= first && kp <= pos) ? bfr(sycl::exp(score(kp) - high) / sum) : 0.f;
#pragma unroll
                            for (int kk = 0; kk < 16; ++kk) {
                                const float wk = sycl::select_from_group(sg, w, kk);
#pragma unroll
                                for (int e = 0; e < 8; ++e) acc[e] = sycl::fma(wk, vt[kk * 128 + lane * 8 + e], acc[e]);
                            }
                        }
                        if (live)
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int c = j * D + lane * 8 + e;
                                const float o = bfr(bfr(acc[e]) * sigm(bfr(A[og + c])));
                                aout[size_t(m) * Q + c] = o;
                                aoutb[size_t(m) * Q + c] = tobf(o);
                            }
                    });
                });
            } else {
                // one sub-group per (row, head): lane-per-key scores, two passes (max/sum, then weighted values)
                const size_t sgs = size_t(M) * H, ng = (sgs + 7) / 8;
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<float, 1> qsm(sycl::range<1>(8 * 144), cgh);
                    cgh.parallel_for<InkAttB>(sycl::nd_range<1>(ng * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        const int sgid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
                        const size_t t = it.get_group(0) * 8 + sgid;
                        if (t >= sgs) return;
                        const int m = int(t / H), j = int(t % H);
                        const int pos = *posd + m, count = sycl::min(pos + 1, win), first = pos + 1 - count;
                        const float* A = pA + size_t(m) * NA;
                        float* qq = qsm.template get_multi_ptr<sycl::access::decorated::no>().get() + sgid * 144;
#pragma unroll
                        for (int e = 0; e < 8; ++e) qq[lane * 8 + e] = A[oq + j * D + lane * 8 + e];
                        qq[128 + lane] = A[orel + j * R + lane];
                        sycl::group_barrier(sg);
                        const int hd = (j / groups) * D;
                        auto score = [&](int ii) {
                            const uint16_t* kr = kc + size_t((first + ii) % cap) * K + hd;
                            float s = 0.f;
                            for (int d0 = 0; d0 < 128; d0 += 8) {
                                const sycl::vec<uint16_t, 8> kv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(kr + d0);
#pragma unroll
                                for (int e = 0; e < 8; ++e) s += qq[d0 + e] * bfw(kv[e]);
                            }
                            const float qk = bfr(bfr(s) * scale);
                            const int distance = pos - (first + ii);
                            float bias = 0.f;
                            if (distance < E)
                                for (int r = 0; r < 16; ++r) bias += qq[128 + r] * bfw(table[size_t(r) * E + distance]);
                            return bfr(qk + bfr(bias));
                        };
                        float mx = -INFINITY, l = 0.f;
                        for (int ii = lane; ii < count; ii += 16) {
                            const float s = score(ii);
                            if (s > mx) { l = l * sycl::exp(mx - s) + 1.f; mx = s; } else l += sycl::exp(s - mx);
                        }
                        const float gm = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                        const float lsum = sycl::reduce_over_group(sg, mx == -INFINITY ? 0.f : l * sycl::exp(mx - gm), sycl::plus<float>());
                        const float sink = bfr(A[osink + j]);
                        const float high = sycl::fmax(sink, gm);
                        const float sum = sycl::exp(sink - high) + lsum * sycl::exp(gm - high);
                        float acc[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
                        for (int base = 0; base < count; base += 16) {
                            const int ii = base + lane;
                            const float w = ii < count ? bfr(sycl::exp(score(ii) - high) / sum) : 0.f;
                            const int nk = sycl::min(16, count - base);
                            for (int kk = 0; kk < nk; ++kk) {
                                const float wk = sycl::select_from_group(sg, w, kk);
                                const uint16_t* vr = vc + size_t((first + base + kk) % cap) * K + hd + lane * 8;
                                const sycl::vec<uint16_t, 8> vv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(vr);
#pragma unroll
                                for (int e = 0; e < 8; ++e) acc[e] += wk * bfw(vv[e]);
                            }
                        }
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int c = j * D + lane * 8 + e;
                            const float o = bfr(bfr(acc[e]) * sigm(bfr(A[og + c])));
                            aout[size_t(m) * Q + c] = o;
                            aoutb[size_t(m) * Q + c] = tobf(o);
                        }
                    });
                });
            }
        }
        mark(2);
        const bool ag_att = W > 1 && M > 8 && tp_ag_ && Ly.WoF && !verify_;
        // two cards, verify passes past 8 rows (several users): the heads' bf16 outputs are exchanged (exact: aout is
        // bf16-rounded; 2 bytes a head value instead of a 4-byte partial of every hidden value: 1/3 of the link bytes)
        // and both cards run the full Wo in bf16 (weights read once for all rows).  INK_AG_VERIFY=0: the partial sums
        static const bool ag_v_on = !(std::getenv("INK_AG_VERIFY") && std::atoi(std::getenv("INK_AG_VERIFY")) == 0);
        const bool ag_v = ag_v_on && W > 1 && M > 8 && verify_ && tp_ag_ && Ly.WoF && (seg_rec_ || !seg_on_);
        if (ppm) {   // every head's output here: the full Wo, one card's arithmetic
            dense(Ly.WoF, h, Q, aout_, size_t(Q), aoutb_, row(Z), h, M, false);
        } else if (ag_v) {
            const uint16_t* theirs;
            if (seg_rec_) theirs = static_cast<const uint16_t*>(seg_xchg(aoutb_, size_t(M) * Q * 2));
            else { xchg_bytes(aoutb_, size_t(M) * Q * 2, peer16_, size_t(M) * Q * 2); theirs = peer16_; }
            const uint16_t* mine = aoutb_;
            uint16_t* afb = aoutFb_;
            const int QL = Q, me = rank_;
            q_.parallel_for<InkAgAsmV>(sycl::range<1>(size_t(M) * 2 * Q), [=](sycl::id<1> id) {
                const size_t t = id[0], m = t / (2 * QL), c = t % (2 * QL);
                const int r = int(c / QL);
                afb[t] = r == me ? mine[m * QL + c % QL] : theirs[m * QL + c % QL];
            });
            // the full Wo in int8 (half the bytes of bf16; MEASURED 12-02: the bf16 GEMV ran 62 us a visit at ~230 GB/s)
            if (!(Ly.WoFR && i8_small(Ly.WoFR, Ly.WoFS, 0, h, 2 * Q, aoutFb_, row(Z), M))) {
                InkBJobs ja{};
                ja.W[0] = ja.W[1] = ja.W[2] = Ly.WoF; ja.X[0] = ja.X[1] = ja.X[2] = aoutFb_; ja.Y[0] = ja.Y[1] = ja.Y[2] = row(Z);
                ja.njobs = 1; ja.N = h; ja.K = 2 * Q; ja.M = M; ja.row_bytes = int64_t(2 * Q) * 2;
                ink_bf16_smallm_jobs(q_, ja);
            }
            peer_in_ = nullptr;
        } else if (ag_att) {
            // prompt rows: exchange the heads' bf16 outputs (exact: aout is bf16-rounded), both cards run the full Wo
            xchg_bytes(aoutb_, size_t(M) * Q * 2, peer16_, size_t(M) * Q * 2);
            const uint16_t *mine = aoutb_, *theirs = peer16_;
            float* af = aoutF_;
            uint16_t* afb = aoutFb_;
            const int QL = Q, me = rank_;
            q_.parallel_for<InkAgAsm>(sycl::range<1>(size_t(M) * 2 * Q), [=](sycl::id<1> id) {
                const size_t t = id[0], m = t / (2 * QL), c = t % (2 * QL);
                const int r = int(c / QL);
                const uint16_t v = r == me ? mine[m * QL + c % QL] : theirs[m * QL + c % QL];
                afb[t] = v;
                af[t] = bfw(v);
            });
            dense(Ly.WoF, h, 2 * Q, aoutF_, size_t(2 * Q), aoutFb_, row(Z), h, M, false);
        } else if (W > 1) {
            if (M == 1 && Ly.WoQ) gemvt8<1>(Ly.WoQ, Ly.WoS, h, Q, 8, aout_, row(Z), h, nullptr, nullptr, h, nullptr, nullptr);
            else if (M == 1) gemvt<1>(Ly.WoT, h, Q, 8, aout_, row(Z), h, nullptr, nullptr, h, nullptr, nullptr);
            else if (M <= 8 && i8m_ks > 0 && Ly.WoQ &&
                     ink_es_gemv_i8m(q_, InkI8MArgs{Ly.WoQ, Ly.WoS, h, Q, M, aout_, aout_, aout_, size_t(Q), row(Z), row(Z), row(Z), size_t(h), size_t(h), size_t(h), h, h, 1, 0.f}, i8m_ks)) {}
            else if (M <= vmax && i8v_ && i8_small(Ly.WoR, Ly.WoS, 0, h, Q, aoutb_, row(Z), M)) {}
            else if (M <= 8) gemvtm<1>(Ly.WoT, h, Q, 8, M, aout_, aout_, aout_, Q, row(Z), h, h, nullptr, 0, h, nullptr, 0, h);
            else dense(Ly.Wo, h, Q, aout_, Q, aoutb_, row(Z), h, M, false);
            static const bool fold_env = !std::getenv("INK_SEP_ADD");
            fold_add_ = fold_env && ((M == 1 && !std::getenv("INK_RMN")) || (M > 1 && M <= vmax && verify_ && !std::getenv("INK_OLD_RESIDV")));
            peer_in_ = nullptr;
            allreduce(row(Z), size_t(M) * h);
            fold_add_ = false;
        } else if (M == 1 && i4_ && i4_gemv(Ly.Wo4, 0, h, aoutb_, row(Z), 1)) {
        } else if (M == 1 && gsm_ && gsm_dense(Ly.Wo, h, Q, aoutb_, row(Z), 1)) {
        } else if (M == 1 && Ly.WoQ) {
            static const int kso = std::getenv("INK_KS_WO") ? std::atoi(std::getenv("INK_KS_WO")) : 8;
            static const int esko = std::getenv("INK_ESI8O") ? std::atoi(std::getenv("INK_ESI8O")) : 8;
            static const bool wo2 = std::getenv("INK_WO_TWICE") != nullptr;   // experiment: L2-hot second call
            if (wo2) ink_es_gemv_i8(q_, InkI8Args{Ly.WoQ, Ly.WoS, h, Q, aout_, aout_, aout_, row(Z), nullptr, nullptr, h, h, 0, 0.f}, esko);
            if (!(esko > 0 && ink_es_gemv_i8(q_, InkI8Args{Ly.WoQ, Ly.WoS, h, Q, aout_, aout_, aout_, row(Z), nullptr, nullptr, h, h, 0, 0.f}, esko)))
                gemvt8<0>(Ly.WoQ, Ly.WoS, h, Q, kso, aout_, row(Z), h, nullptr, nullptr, h, nullptr, nullptr);
        }
        else if (M == 1) gemvt<0>(Ly.WoT, h, Q, 8, aout_, row(Z), h, nullptr, nullptr, h, nullptr, nullptr);
        else if (M <= 8 && i8m_ks > 0 && Ly.WoQ &&
                 ink_es_gemv_i8m(q_, InkI8MArgs{Ly.WoQ, Ly.WoS, h, Q, M, aout_, aout_, aout_, size_t(Q), row(Z), row(Z), row(Z), size_t(h), size_t(h), size_t(h), h, h, 0, 0.f}, i8m_ks)) {}
        else if (M <= vmax && i8v_ && i8_small(Ly.WoR, Ly.WoS, 0, h, Q, aoutb_, row(Z), M)) {}
        else if (M <= 8) gemvtm<0>(Ly.WoT, h, Q, 8, M, aout_, aout_, aout_, Q, row(Z), h, h, nullptr, 0, h, nullptr, 0, h);
        else dense(Ly.Wo, h, Q, aout_, Q, aoutb_, row(Z), h, M, true);
        int bank_row = -1;
        if (v.block_boundary) {
            if (next_bank >= kMaxBankRows) throw std::runtime_error("bank rows exhausted");
            bank_row = BANK0 + next_bank++;
        }
        static const bool rmn_off = !std::getenv("INK_RMN");   // fused residual/mix/norm: opt-in (measured slower, not bit-identical)
        const bool fuse_m = fuse_glue && M >= 32 && !(small_prompt_moe() && M <= 64) && !v.has_message && !verify_ && c_.conv == 4;
        if (fuse_m) {
            // residual step + MLP mix + MLP norm in one kernel (bf16 out = the router's / experts' input)
            if (bank_row >= 0) bank.push_back(bank_row);
            const MixJob J = job(bank, RES, Ly.mq, XM);
            MNArgs A{};
            for (int r = 0; r < J.n; ++r) A.rows[r] = J.rows[r];
            A.n = J.n;
            A.query[0] = Ly.mq; A.nw[0] = Ly.nm; A.nout[0] = nmb_; A.cnt = 1;
            A.resid = true; A.pz = peer_in_; A.hist = sl.ahist; A.cw = Ly.aconv; A.cs = conv_static; A.br = bank_row;
            peer_in_ = nullptr;
            mix_norm_p(A, M);
            hist_update(sl.ahist, row(Z), h, h, M);
            nr_in_ = -1;
        } else if (M == 1 && !rmn_off && h <= 3072 && c_.conv >= 2) {
            // fused residual + MLP mix (+ norm when no message gate follows)
            if (bank_row >= 0) bank.push_back(bank_row);
            resid_mix_norm(Ly.aconv, sl.ahist, bank_row, job(bank, RES, Ly.mq, XM), Ly.nm, v.has_message ? -1 : NM);
            int xm = XM;
            if (v.has_message) {
                GateBatch gb{};
                int ctrl[1] = {3};
                gb.j[0] = GateJob{XM, M3, GM, Ly.cgain[3], Ly.cforget[3]};
                gb.count = 1;
                gates(gb, Ly, ctrl, M);
                xm = GM;
                NormBatch nb{}; nb.j[0] = NormJob{xm, Ly.nm, NM, nullptr}; nb.count = 1; rms(nb, M);
            }
        } else {
        {   // residual = sconv(z); bank push or + hidden
            const uint16_t* w = Ly.aconv;
            float* hist = sl.ahist;
            const int taps = c_.conv;
            const float cs = conv_static;
            const int br = bank_row;
            uint16_t* bbr = bankb_;
            static const bool fold_hv2 = !std::getenv("INK_SEP_HISTV");
            float* vbZ = fold_hv2 && M > 1 && verify_ && !std::getenv("INK_HV_NOZ") ? vbuf_ + (size_t(v.cache_slot) * 4 + 2) * kMaxRows * size_t(h) : nullptr;
            const float* pz = peer_in_;   // two cards: the peer's partial of row(Z), added here (exchange add folded)
            peer_in_ = nullptr;
            if (M > 1 && M <= vmax && verify_ && !std::getenv("INK_OLD_RESIDV")) {
                // verify rows: a work-item per channel walks the rows with the conv window in registers (each Z value
                // and peer partial read once; the same per-row arithmetic as InkResid)
                // a work-item per (channel, block): one user's rows (<= 8) with that user's ring (blk_ / seqtab_)
                const int* bk = blk_;
                const SeqSlot* stab = seqtab_ + v.cache_slot;
                const size_t nsl = S_.size();
                const int NBK = std::min((M + 1) / 2, int(kMaxSeq));
                q_.parallel_for<InkResidV>(sycl::range<1>(size_t(h) * NBK), [=](sycl::id<1> id) {
                    const int ch = int(id[0] % h), b = int(id[0] / h);
                    if (b >= bk[0]) return;
                    const int* bb = bk + 1 + 4 * b;
                    const int r0 = bb[1], nr = bb[2], pos0 = bb[3];
                    const float* hist = stab[size_t(bb[0]) * nsl].ahist;
                    const float* zr = pool + size_t(Z) * RS;
                    float win[3];   // inputs at lags 1, 2, 3 of the current row
#pragma unroll
                    for (int l = 1; l <= 3; ++l) win[l - 1] = hist[size_t(((pos0 - l) % 3 + 3) % 3) * h + ch];
                    const float w0 = bfw(w[ch * 4 + 3]), w1 = bfw(w[ch * 4 + 2]), w2 = bfw(w[ch * 4 + 1]), w3 = bfw(w[ch * 4 + 0]);
                    // the peer's partials (pinned host memory, over PCIe) all requested before the first is used:
                    // one round trip instead of M (the same values and arithmetic)
                    float zin[8];
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const size_t mm = size_t(r0 + jj);
                        if (jj < nr) zin[jj] = pz ? bfr(zr[mm * h + ch] + pz[mm * h + ch]) : zr[mm * h + ch];
                    }
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        if (jj >= nr) break;
                        const int m = r0 + jj;
                        const int pos = pos0 + jj;
                        const float zv = zin[jj];
                        const float x = bfr(zv);
                        if (vbZ) vbZ[size_t(m) * h + ch] = x;
                        float sum = 0.f;
                        if (0 <= pos) sum += x * w0;
                        if (1 <= pos) sum += win[0] * w1;
                        if (2 <= pos) sum += win[1] * w2;
                        if (3 <= pos) sum += win[2] * w3;
                        const float out = bfr((x + sum) * cs);
                        win[2] = win[1]; win[1] = win[0]; win[0] = x;
                        const size_t o = size_t(m) * h + ch;
                        const float hid = pool[size_t(HID) * RS + o];
                        if (br >= 0) { pool[size_t(br) * RS + o] = hid; pool[size_t(RES) * RS + o] = out; }
                        else pool[size_t(RES) * RS + o] = out + hid;
                    }
                });
            } else
            q_.parallel_for<InkResid>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> id) {
                const int m = int(id[0] / h), ch = int(id[0] % h);
                const int pos = *posd + m;
                const float* zr = pool + size_t(Z) * RS;
                auto zat = [&](int mm) { return pz ? bfr(zr[size_t(mm) * h + ch] + pz[size_t(mm) * h + ch]) : zr[size_t(mm) * h + ch]; };
                const float x = bfr(zat(m));
                if (vbZ) vbZ[size_t(m) * h + ch] = x;
                float sum = 0.f;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    const float xl = lag == 0 ? x : (m - lag >= 0 ? bfr(zat(m - lag)) : hist[size_t(((pos - lag) % 3 + 3) % 3) * h + ch]);
                    if (lag <= pos) sum += xl * bfw(w[ch * 4 + 3 - lag]);
                }
                const float out = bfr((x + sum) * cs);
                if (M == 1) hist[size_t(pos % (taps - 1)) * h + ch] = x;
                const size_t o = size_t(m) * h + ch;
                const float hid = pool[size_t(HID) * RS + o];
                if (br >= 0) { pool[size_t(br) * RS + o] = hid; pool[size_t(RES) * RS + o] = out; if (bbr) bbr[size_t(br - BANK0) * RS + o] = tobf(hid); }
                else pool[size_t(RES) * RS + o] = out + hid;
            });
            if (M > 1 && verify_) { if (!vbZ) hist_update_v(v.cache_slot, 2, row(Z), h, h, M); }
            else if (M > 1) hist_update(sl.ahist, row(Z), h, h, M);
        }
        if (bank_row >= 0) bank.push_back(bank_row);
        { MixBatch mb{}; mb.j[0] = job(bank, RES, Ly.mq, XM); mb.count = 1; mix(mb, M); }
        int xm = XM;
        bool mlp_normed = false;
        if (v.has_message) {
            GateBatch gb{};
            int ctrl[1] = {3};
            gb.j[0] = GateJob{XM, M3, GM, Ly.cgain[3], Ly.cforget[3]};
            gb.count = 1;
            const bool fuse_g = fuse_glue && M >= 32 && !(small_prompt_moe() && M <= 64) && !verify_;   // the small-row experts read row(NM)
            const uint16_t* gw[1] = {Ly.nm};
            uint16_t* go[1] = {nmb_};
            gates(gb, Ly, ctrl, M, fuse_g ? gw : nullptr, fuse_g ? go : nullptr);
            xm = GM;
            mlp_normed = fuse_g;
        }
        static const bool norm_route = std::getenv("INK_NORM_ROUTE") != nullptr;   // 2..8 rows: MLP norm + router + top-k in one launch (MEASURED 11-24: no gain, 1 card 33.4 -> 33.3, 2 cards 24.2 -> 24.4 ms/step; opt-in)
        nr_in_ = (norm_route && M >= 2 && M <= 8 && h == 2304 && c_.experts <= 128 && c_.top_k == 8) ? xm : -1;
        if (nr_in_ < 0 && !mlp_normed) { NormBatch nb{}; nb.j[0] = NormJob{xm, Ly.nm, NM, M >= 2 ? nmb_ : nullptr}; nb.count = 1; rms(nb, M); }
        }
        mark(3);
        // router: sigmoid scores, top-k by score + bias, weights = scale * score / sum, sorted by expert id
        static const bool old_route = std::getenv("INK_OLD_ROUTE") != nullptr;
        const bool fused_route = M == 1 && !old_route && c_.experts <= 128;
        if (fused_route) {
            // decode: one 256-thread work-group per expert computes its logit; the last work-group to finish (device
            // counter) does InkTopk's selection -- one launch instead of an 8-work-group GEMV + a top-k kernel
            const uint16_t* Wr = Ly.Wr;
            const float* x = row(NM);
            float* lg = rlog_;
            const float* bias = Ly.rbias;
            int* sel = sel_;
            float* wts = wts_;
            int* cnt = route_cnt_;
            const int En = c_.experts, TK = c_.top_k;
            const float rscale = c_.route_scale;
            q_.submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> key(sycl::range<1>(128), cgh), score(sycl::range<1>(128), cgh);
                sycl::local_accessor<int, 1> byrank(sycl::range<1>(16), cgh);
                sycl::local_accessor<float, 1> total(sycl::range<1>(1), cgh);
                sycl::local_accessor<int, 1> last(sycl::range<1>(1), cgh);
                cgh.parallel_for<InkRouteTopk>(sycl::nd_range<1>(size_t(En) * 256, 256), [=](sycl::nd_item<1> it) {
                    auto g = it.get_group();
                    const int ex = int(it.get_group(0)), lid = int(it.get_local_id(0));
                    const uint16_t* wr = Wr + size_t(ex) * h;
                    float acc = 0.f;
                    for (int i = lid; i < h; i += 256) acc += bfw(wr[i]) * x[i];
                    acc = sycl::reduce_over_group(g, acc, sycl::plus<float>());
                    if (lid == 0) {
                        lg[ex] = acc;
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> c(*cnt);
                        last[0] = c.fetch_add(1) == En - 1 ? 1 : 0;
                    }
                    sycl::group_barrier(g);
                    if (!last[0]) return;
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    const int e = lid;
                    if (e < En) {
                        const float lv = sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(lg[e]).load();
                        const float sc = sigm(lv); score[e] = sc; key[e] = sc + bias[e];
                    }
                    sycl::group_barrier(g);
                    int rank = 1 << 30;
                    if (e < En) {
                        rank = 0;
                        for (int f = 0; f < En; ++f) rank += (key[f] > key[e] || (key[f] == key[e] && f < e)) ? 1 : 0;
                        if (rank < TK) byrank[rank] = e;
                    }
                    sycl::group_barrier(g);
                    if (e == 0) { float s2 = 0.f; for (int r2 = 0; r2 < TK; ++r2) s2 += score[byrank[r2]]; total[0] = s2; *cnt = 0; }
                    sycl::group_barrier(g);
                    if (rank < TK) {
                        int at = 0;
                        for (int r2 = 0; r2 < TK; ++r2) at += byrank[r2] < e ? 1 : 0;
                        sel[at] = e;
                        wts[at] = rscale * (score[e] / (total[0] + 1e-20f));
                    }
                });
            });
        } else if (nr_in_ >= 0) {
            // one 256-thread work-group per row: RMS norm (InkRms's formula; NM and its bf16 copy written), the 128 router
            // logits from the normed row in SLM (two threads per expert, fp32), then InkTopk's rank rule and weights
            const int xin = nr_in_;
            float* pool = pool_;
            const size_t RS = rs_;
            const uint16_t* nw = Ly.nm;
            uint16_t* nb16 = nmb_;
            const uint16_t* Wr = Ly.Wr;
            const float* rb = Ly.rbias;
            int* sel = sel_;
            float* wts = wts_;
            const int En = c_.experts, TK = c_.top_k;
            const float rscale = c_.route_scale, eps = c_.eps;
            q_.submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> ys(sycl::range<1>(2304), cgh), part(sycl::range<1>(256), cgh), key(sycl::range<1>(128), cgh),
                    score(sycl::range<1>(128), cgh), total(sycl::range<1>(1), cgh);
                sycl::local_accessor<int, 1> byrank(sycl::range<1>(8), cgh);
                cgh.parallel_for<InkNormRoute>(sycl::nd_range<1>(size_t(M) * 256, 256), [=](sycl::nd_item<1> it) {
                    auto g = it.get_group();
                    const int m = int(it.get_group(0)), t = int(it.get_local_id(0));
                    const float* x = pool + size_t(xin) * RS + size_t(m) * 2304;
                    float xv[9], ss = 0.f;
#pragma unroll
                    for (int j = 0; j < 9; ++j) { xv[j] = x[t + 256 * j]; ss += xv[j] * xv[j]; }
                    ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
                    const float r = 1.f / sycl::sqrt(ss / 2304.f + eps);
                    float* y = pool + size_t(NM) * RS + size_t(m) * 2304;
#pragma unroll
                    for (int j = 0; j < 9; ++j) {
                        const int i = t + 256 * j;
                        const float v = bfr((xv[j] * r) * bfw(nw[i]));
                        y[i] = v;
                        nb16[size_t(m) * 2304 + i] = tobf(v);
                        ys[i] = v;
                    }
                    sycl::group_barrier(g);
                    {
                        const int e = t >> 1, hf = t & 1;
                        float acc = 0.f;
                        if (e < En) {
                            const uint16_t* wr = Wr + size_t(e) * 2304 + hf * 1152;
                            const float* yy = &ys[hf * 1152];
                            for (int k = 0; k < 1152; k += 8) {
                                const sycl::vec<uint16_t, 8> wv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(wr + k);
#pragma unroll
                                for (int q2 = 0; q2 < 8; ++q2) acc += bfw(wv[q2]) * yy[k + q2];
                            }
                        }
                        part[t] = acc;
                    }
                    sycl::group_barrier(g);
                    if (t < En) { const float sc = sigm(part[2 * t] + part[2 * t + 1]); score[t] = sc; key[t] = sc + rb[t]; }
                    sycl::group_barrier(g);
                    int rank = 1 << 30;
                    if (t < En) {
                        rank = 0;
                        const float ke = key[t];
                        for (int f = 0; f < En; ++f) { const float kf = key[f]; rank += (kf > ke || (kf == ke && f < t)) ? 1 : 0; }
                        if (rank < TK) byrank[rank] = t;
                    }
                    sycl::group_barrier(g);
                    if (t == 0) { float s2 = 0.f; for (int r2 = 0; r2 < TK; ++r2) s2 += score[byrank[r2]]; total[0] = s2; }
                    sycl::group_barrier(g);
                    if (rank < TK) {
                        int at = 0;
                        for (int r2 = 0; r2 < TK; ++r2) at += byrank[r2] < t ? 1 : 0;
                        sel[size_t(m) * TK + at] = t;
                        wts[size_t(m) * TK + at] = rscale * (score[t] / (total[0] + 1e-20f));
                    }
                });
            });
        } else if (M == 1) gemvt<1>(Ly.WrT, c_.experts, h, 32, row(NM), rlog_, c_.experts, nullptr, nullptr, c_.experts, nullptr, nullptr);
        else if (M <= 8 && gsmv_ && gsm_dense(Ly.Wr, c_.experts, h, nmb_, rlog_, M)) {}
        else if (verify_ && M <= kMaxRows && gsmv_ && [&] {
                InkBJobs ja{};
                ja.W[0] = ja.W[1] = ja.W[2] = Ly.Wr; ja.X[0] = ja.X[1] = ja.X[2] = nmb_; ja.Y[0] = ja.Y[1] = ja.Y[2] = rlog_;
                ja.njobs = 1; ja.N = c_.experts; ja.K = h; ja.M = M; ja.row_bytes = int64_t(h) * 2;
                b70::QuantWeight w;
                w.fmt = b70::Fmt::BF16; w.N = c_.experts; w.K = h; w.payload = reinterpret_cast<const uint8_t*>(Ly.Wr); w.row_bytes = int64_t(h) * 2;
                if (!b70::bf16_smallm_ok(w, 1, nmb_, rlog_)) return false;
                ink_bf16_smallm_jobs(q_, ja);
                return true;
            }()) {}
        else if (M <= 8) gemvtm<1>(Ly.WrT, c_.experts, h, 32, M, row(NM), row(NM), row(NM), h, rlog_, c_.experts, c_.experts, nullptr, 0, c_.experts, nullptr, 0, c_.experts);
        else dense(Ly.Wr, c_.experts, h, row(NM), h, nmb_, rlog_, c_.experts, M, false);
        {
            const float* lg = rlog_;
            const float* bias = Ly.rbias;
            int* sel = sel_;
            float* wts = wts_;
            const int En = c_.experts, TK = c_.top_k;
            const float rscale = c_.route_scale;
            static const bool fuse_rg = std::getenv("INK_ROUTEGRP") != nullptr;   // verify rows: top-k + grouping in one work-group (MEASURED 11-24: slower, 34.8 -> 36.9 ms/step; opt-in)
            route_deferred_ = !fused_route && fuse_rg && M >= 2 && M <= 8 && En <= 128 && M * TK <= 64 && nr_in_ < 0;
            topk_grouped_ = false;
            // verify rows (<= 64, 128 experts): ONE work-group -- a sub-group a row (top-k by rounds of the largest key,
            // lowest index on ties), then the expert tables from the selections in local memory (no device-scope
            // counter).  The same choices, weights and tables.  INK_TOPK_ONE=0: the work-group-a-row kernel below
            static const bool tone_on = !(std::getenv("INK_TOPK_ONE") && std::atoi(std::getenv("INK_TOPK_ONE")) == 0) &&
                                        !(std::getenv("INK_TOPK_GRP") && std::atoi(std::getenv("INK_TOPK_GRP")) == 0) &&
                                        !std::getenv("INK_OLD_GROUP") && !std::getenv("INK_OLD_TOPK");
            const bool tone = tone_on && !fused_route && !route_deferred_ && nr_in_ < 0 && M >= 2 && M <= vmax && En == 128 && TK == 8 && M * TK <= 512;
            if (tone) {
                const int ES = sm_entry_slots(M);
                const int L = std::min(1024, std::max(128, (16 * M + 127) / 128 * 128));
                int* gi = g_info_;
                static const int tabl0 = std::getenv("INK_TOPK_ABL") ? std::atoi(std::getenv("INK_TOPK_ABL")) : 0;
                const int tabl = tabl0;
                q_.submit([&](sycl::handler& cgh) {
                    sycl::local_accessor<int, 1> gstart(sycl::range<1>(128), cgh), gord(sycl::range<1>(128), cgh), gsl(sycl::range<1>(512), cgh);
                    sycl::local_accessor<uint32_t, 1> gmask(sycl::range<1>(256), cgh);
                    cgh.parallel_for<InkTopkG>(sycl::nd_range<1>(size_t(L), size_t(L)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_linear_id()), sgid = int(sg.get_group_linear_id()), nsg = L / 16;
                        int* sl = gsl.get_multi_ptr<sycl::access::decorated::no>().get();
                        for (int m = sgid; m < M && !(tabl & 2); m += nsg) {   // TIMING ONLY 2: no selection
                            float sc[8], ky[8];
                            bool tk[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int ex = lane + 16 * j;
                                sc[j] = sigm(lg[size_t(m) * En + ex]);
                                ky[j] = sc[j] + bias[ex];
                                tk[j] = false;
                            }
                            int idr[8];
                            float sr[8];
#pragma unroll
                            for (int r = 0; r < 8; ++r) {   // TK == 8: every index static (registers, no scratch)
                                float bk = -INFINITY;
                                int bi = 1 << 30;
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int ex = lane + 16 * j;
                                    if (!tk[j] && (ky[j] > bk || (ky[j] == bk && ex < bi))) { bk = ky[j]; bi = ex; }
                                }
                                const float gk = sycl::reduce_over_group(sg, bk, sycl::maximum<float>());
                                const int gidx = sycl::reduce_over_group(sg, bk == gk ? bi : (1 << 30), sycl::minimum<int>());
                                float mine = 0.f;
#pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    if (lane + 16 * j == gidx) { tk[j] = true; mine = sc[j]; }
                                idr[r] = gidx;
                                sr[r] = sycl::reduce_over_group(sg, mine, sycl::plus<float>());
                            }
                            float tot = 0.f;
#pragma unroll
                            for (int r = 0; r < 8; ++r) tot += sr[r];
                            float myv = 0.f;
                            int myi = 0;
#pragma unroll
                            for (int r = 0; r < 8; ++r) if (r == lane) { myi = idr[r]; myv = sr[r]; }
                            int at = 0;
#pragma unroll
                            for (int r = 0; r < 8; ++r) at += idr[r] < myi ? 1 : 0;
                            if (lane < 8) {
                                sel[size_t(m) * 8 + at] = myi;
                                wts[size_t(m) * 8 + at] = rscale * (myv / (tot + 1e-20f));
                                sl[m * 8 + at] = myi;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (tabl & 1) return;   // TIMING ONLY (INK_TOPK_ABL=1): no tables (stale tables, wrong output)
                        ink_group_tables(it, sl, gi, M * TK, TK, En, sl, gstart.get_multi_ptr<sycl::access::decorated::no>().get(),
                                         gord.get_multi_ptr<sycl::access::decorated::no>().get(), gmask.get_multi_ptr<sycl::access::decorated::no>().get(), ES);
                    });
                });
                topk_grouped_ = true;
            }
            if (!tone && !fused_route && !route_deferred_ && nr_in_ < 0) q_.submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> key(sycl::range<1>(128), cgh), score(sycl::range<1>(128), cgh);
                sycl::local_accessor<int, 1> byrank(sycl::range<1>(16), cgh);
                sycl::local_accessor<float, 1> total(sycl::range<1>(1), cgh);
                // verify rows: the last row's work-group to finish also builds the expert tables (InkGroupP's code on
                // the rows' selections, after a device-scope counter): one launch fewer.  INK_TOPK_GRP=0 = InkGroupP
                static const bool tgrp_on = !(std::getenv("INK_TOPK_GRP") && std::atoi(std::getenv("INK_TOPK_GRP")) == 0);
                static const bool old_group0 = std::getenv("INK_OLD_GROUP") != nullptr;
                const bool tgrp = tgrp_on && !old_group0 && M >= 2 && M <= vmax && En == 128 && M * TK <= 512 && grpcnt_;
                const int ES16 = sm_entry_slots(M);
                topk_grouped_ = tgrp;
                int* gi = g_info_;
                int* gcnt = grpcnt_;
                sycl::local_accessor<int, 1> gstart(sycl::range<1>(128), cgh), gord(sycl::range<1>(128), cgh), gsl(sycl::range<1>(512), cgh), glast(sycl::range<1>(1), cgh);
                sycl::local_accessor<uint32_t, 1> gmask(sycl::range<1>(256), cgh);
                // INK_OLD_TOPK=1: a work-group a row (rank by count over 128 keys); default for 128 experts: a sub-group a row,
                // top-k by k rounds of (largest key, lowest index) over the sub-group -- the same choices, order and sums
                static const bool sgk = !std::getenv("INK_OLD_TOPK");
                const bool sgrow = sgk && En == 128 && TK <= 8;
                const size_t nwg = sgrow ? (size_t(M) + 7) / 8 : size_t(M);
                cgh.parallel_for<InkTopk>(sycl::nd_range<1>(nwg * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto g = it.get_group();
                    if (sgrow) {
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_linear_id());
                        const int m = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
                        if (m < M) {
                            float sc[8], ky[8];
                            bool tk[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int ex = lane + 16 * j;
                                sc[j] = sigm(lg[size_t(m) * En + ex]);
                                ky[j] = sc[j] + bias[ex];
                                tk[j] = false;
                            }
                            int idr[8];
                            float sr[8];
                            for (int r = 0; r < TK; ++r) {
                                float bk = -INFINITY;
                                int bi = 1 << 30;
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int ex = lane + 16 * j;
                                    if (!tk[j] && (ky[j] > bk || (ky[j] == bk && ex < bi))) { bk = ky[j]; bi = ex; }
                                }
                                const float gk = sycl::reduce_over_group(sg, bk, sycl::maximum<float>());
                                const int gidx = sycl::reduce_over_group(sg, bk == gk ? bi : (1 << 30), sycl::minimum<int>());
                                float mine = 0.f;
#pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    if (lane + 16 * j == gidx) { tk[j] = true; mine = sc[j]; }
                                idr[r] = gidx;
                                sr[r] = sycl::reduce_over_group(sg, mine, sycl::plus<float>());
                            }
                            float tot = 0.f;
                            for (int r = 0; r < TK; ++r) tot += sr[r];
                            if (lane < TK) {
                                float myv = 0.f;
                                int myi = 0;
                                for (int r = 0; r < TK; ++r) if (r == lane) { myi = idr[r]; myv = sr[r]; }
                                int at = 0;
                                for (int r = 0; r < TK; ++r) at += idr[r] < myi ? 1 : 0;
                                sel[size_t(m) * TK + at] = myi;
                                wts[size_t(m) * TK + at] = rscale * (myv / (tot + 1e-20f));
                            }
                        }
                    } else {
                    const int m = int(it.get_group(0)), e = int(it.get_local_id(0));
                    if (e < En) { const float sc = sigm(lg[size_t(m) * En + e]); score[e] = sc; key[e] = sc + bias[e]; }
                    sycl::group_barrier(g);
                    int rank = 1 << 30;
                    if (e < En) {
                        rank = 0;
                        for (int f = 0; f < En; ++f) rank += (key[f] > key[e] || (key[f] == key[e] && f < e)) ? 1 : 0;
                        if (rank < TK) byrank[rank] = e;
                    }
                    sycl::group_barrier(g);
                    if (e == 0) { float s = 0.f; for (int r = 0; r < TK; ++r) s += score[byrank[r]]; total[0] = s; }
                    sycl::group_barrier(g);
                    if (rank < TK) {
                        int at = 0;
                        for (int r = 0; r < TK; ++r) at += byrank[r] < e ? 1 : 0;
                        sel[size_t(m) * TK + at] = e;
                        wts[size_t(m) * TK + at] = rscale * (score[e] / (total[0] + 1e-20f));
                    }
                    }
                    if (!tgrp) return;
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(g);
                    if (it.get_local_id(0) == 0) {
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> c(*gcnt);
                        const int nwgs = int(it.get_group_range(0));
                        const int done = c.fetch_add(1) + 1;
                        glast[0] = done == nwgs ? 1 : 0;
                        if (done == nwgs) c.store(0);
                    }
                    sycl::group_barrier(g);
                    if (!glast[0]) return;
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    // the expert tables (ink_group_tables: InkGroupP's code, up to 512 pairs)
                    ink_group_tables(it, sel, gi, M * TK, TK, En,
                                     gsl.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     gstart.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     gord.get_multi_ptr<sycl::access::decorated::no>().get(), gmask.get_multi_ptr<sycl::access::decorated::no>().get(), ES16);
                });
            });
        }
        mark(4);
        // MoE rows split between the cards only for long chunks: a card then reads nearly every expert (twice the
        // weight bytes of the expert split), which pays only when the fp32 partial exchange is the larger cost
        static const int ag_moe_min = std::getenv("INK_AG_MOE_MIN") ? std::atoi(std::getenv("INK_AG_MOE_MIN")) : 384;
        const bool ag_moe = W > 1 && M > 8 && M >= ag_moe_min && tp_ag_ && rep_;
        if (M == 1) experts_decode(Ly);
        else if (ep_step_ && verify_) experts_ep(Ly, M);   // EP pair: both cards' rows, this card's expert half
        else if (M <= vmax || (small_prompt_moe() && M <= 64)) experts_small(Ly, M);   // verify rows of several users: up to 64; short prompts
        else {
            if (ag_moe) { xrow_ = true; xr0_ = rank_ == 0 ? 0 : M / 2; xr1_ = rank_ == 0 ? M / 2 : M; }
            experts_prompt(Ly, M);
            xrow_ = false;
        }
        if (ag_moe) {
            // this card's rows (rounded, bf16-exact) out, the peer's rows in
            const int r0 = rank_ == 0 ? 0 : M / 2, r1 = rank_ == 0 ? M / 2 : M;
            const int p0 = rank_ == 0 ? M / 2 : 0, p1 = rank_ == 0 ? M : M / 2;
            float* yb = row(YB);
            uint16_t* x16 = xg16_;
            q_.parallel_for<InkAgTo16>(sycl::range<1>(size_t(r1 - r0) * h), [=](sycl::id<1> id) { x16[id[0]] = tobf(yb[size_t(r0) * h + id[0]]); });
            xchg_bytes(xg16_, size_t(r1 - r0) * h * 2, peer16_, size_t(p1 - p0) * h * 2);
            const uint16_t* in16 = peer16_;
            q_.parallel_for<InkAgFrom16>(sycl::range<1>(size_t(p1 - p0) * h), [=](sycl::id<1> id) { yb[size_t(p0) * h + id[0]] = bfw(in16[id[0]]); });
        } else if (W > 1) {
            if (M == 1) {   // this card's experts' weighted sum (others' slots hold zeros), unrounded
                const float* dbuf = dbuf_;
                const float* wts = wts_;
                float* yb = row(YB);
                const int TK = c_.top_k;
                q_.parallel_for<InkPartial>(sycl::range<1>(size_t(h)), [=](sycl::id<1> id) {
                    float acc = 0.f;
                    for (int s2 = 0; s2 < TK; ++s2) acc += wts[s2] * dbuf[size_t(s2) * h + id[0]];
                    yb[id[0]] = acc;
                });
            }
            static const bool fold_env2 = !std::getenv("INK_SEP_ADD");
            fold_add_ = fold_env2 && (M == 1 || (M > 1 && M <= vmax && verify_ && !std::getenv("INK_OLD_RESIDV")));
            peer_in_ = nullptr;
            allreduce(row(YB), size_t(M) * h);
            fold_add_ = false;
        }
        mark(5);
        {   // hidden = bf(residual + sconv(y)); y = bf(sum_s w_s d_s) in slot (= ascending expert) order
            const uint16_t* w = Ly.mconv;
            float* hist = sl.mhist;
            const float* dbuf = dbuf_;
            const float* wts = wts_;
            const int TK = c_.top_k, taps = c_.conv;
            const float cs = conv_static;
            const bool tp = W > 1;
            static const bool fold_hv3 = !std::getenv("INK_SEP_HISTV");
            float* vbY = fold_hv3 && M > 1 && verify_ && !std::getenv("INK_HV_NOY") ? vbuf_ + (size_t(v.cache_slot) * 4 + 3) * kMaxRows * size_t(h) : nullptr;
            const float* py = peer_in_;   // two cards: the peer's partial of row(YB), added here (exchange add folded)
            peer_in_ = nullptr;
            if (M > 1 && M <= vmax && verify_ && !std::getenv("INK_OLD_RESIDV")) {
                // verify rows: a work-item per channel walks the rows (each YB value and peer partial read once)
                // a work-item per (channel, block), as InkResidV
                const int* bk = blk_;
                const SeqSlot* stab = seqtab_ + v.cache_slot;
                const size_t nsl = S_.size();
                const int NBK = std::min((M + 1) / 2, int(kMaxSeq));
                q_.parallel_for<InkMlpConvV>(sycl::range<1>(size_t(h) * NBK), [=](sycl::id<1> id) {
                    const int ch = int(id[0] % h), b = int(id[0] / h);
                    if (b >= bk[0]) return;
                    const int* bb = bk + 1 + 4 * b;
                    const int r0 = bb[1], nr = bb[2], pos0 = bb[3];
                    const float* hist = stab[size_t(bb[0]) * nsl].mhist;
                    const float* yb = pool + size_t(YB) * RS;
                    float win[3];
#pragma unroll
                    for (int l = 1; l <= 3; ++l) win[l - 1] = hist[size_t(((pos0 - l) % 3 + 3) % 3) * h + ch];
                    const float w0 = bfw(w[ch * 4 + 3]), w1 = bfw(w[ch * 4 + 2]), w2 = bfw(w[ch * 4 + 1]), w3 = bfw(w[ch * 4 + 0]);
                    float yin[8];   // the peer's partials requested up front (see InkResidV)
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const size_t mm = size_t(r0 + jj);
                        if (jj < nr) yin[jj] = py ? bfr(yb[mm * h + ch] + py[mm * h + ch]) : yb[mm * h + ch];
                    }
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        if (jj >= nr) break;
                        const int m = r0 + jj;
                        const int pos = pos0 + jj;
                        const float x = yin[jj];
                        if (vbY) vbY[size_t(m) * h + ch] = bfr(x);
                        float sum = 0.f;
                        if (0 <= pos) sum += x * w0;
                        if (1 <= pos) sum += win[0] * w1;
                        if (2 <= pos) sum += win[1] * w2;
                        if (3 <= pos) sum += win[2] * w3;
                        const float y = bfr((x + sum) * cs);
                        win[2] = win[1]; win[1] = win[0]; win[0] = x;
                        const size_t o = size_t(m) * h + ch;
                        pool[size_t(HID) * RS + o] = bfr(pool[size_t(RES) * RS + o] + y);
                    }
                });
            } else
            q_.parallel_for<InkMlpConv>(sycl::range<1>(size_t(M) * h), [=](sycl::id<1> id) {
                const int m = int(id[0] / h), ch = int(id[0] % h);
                const int pos = *posd + m;
                const float* yb = pool + size_t(YB) * RS;
                float x;
                if (M == 1 && !tp) {
                    float acc = 0.f;
#pragma unroll
                    for (int s = 0; s < 8; ++s) acc += wts[s] * dbuf[size_t(s) * h + ch];   // top_k == 8 (geometry check)
                    x = bfr(acc);
                } else x = py ? bfr(yb[size_t(m) * h + ch] + py[size_t(m) * h + ch]) : yb[size_t(m) * h + ch];
                if (vbY) vbY[size_t(m) * h + ch] = bfr(x);
                float sum = 0.f;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    const float yl = m - lag >= 0 ? (py ? bfr(yb[size_t(m - lag) * h + ch] + py[size_t(m - lag) * h + ch]) : yb[size_t(m - lag) * h + ch]) : 0.f;
                    const float xl = lag == 0 ? x : (m - lag >= 0 ? yl : hist[size_t(((pos - lag) % 3 + 3) % 3) * h + ch]);
                    if (lag <= pos) sum += xl * bfw(w[ch * 4 + 3 - lag]);
                }
                const float y = bfr((x + sum) * cs);
                if (M == 1) hist[size_t(pos % (taps - 1)) * h + ch] = x;
                const size_t o = size_t(m) * h + ch;
                pool[size_t(HID) * RS + o] = bfr(pool[size_t(RES) * RS + o] + y);
            });
            if (M > 1 && verify_) { if (!vbY) hist_update_v(v.cache_slot, 3, row(YB), h, h, M); }
            else if (M > 1) hist_update(sl.mhist, row(YB), h, h, M);
        }
        mark(6);
    }
    if (ppm && pp_last() && ppm_taps_) {   // the drafter's TAP3: the output mix + norm of every row (no logits)
        MixBatch mb{};
        mb.j[0] = job(bank, HID, oquery_, X0); mb.count = 1;
        mix(mb, M, 0);
        NormBatch nb{}; nb.j[0] = NormJob{X0, fnorm_, N0, nullptr}; nb.count = 1;
        rms(nb, M, 0);
        copy(N0, TAP3);
    }
    if (!pp_last() || ppm) {   // a pipeline stage before the last (or a ppm chunk: no head): hand over the state, advance
        pp_out_ = PPState{bank, pre_bank, prev_bank, next_bank, ppm_taps_};
        int* pd = pos_d_;
        q_.single_task<InkPosP>([=]() { *pd += M; });
        return;
    }
    const bool allrows = all_logits_ || taps_on;
    {   // output mix, norm (all rows when the drafter needs the taps or a verify needs every row's logits)
        MixBatch mb{};
        mb.j[0] = job(bank, HID, oquery_, X0); mb.count = 1;
        mix(mb, allrows ? M : 1, allrows ? 0 : M - 1);
        const bool padU = (i4_ && un4_.pay && M <= 8 && !allrows) || (i8v_ && unR_ && M <= vmax && all_logits_);
        NormBatch nb{}; nb.j[0] = NormJob{X0, fnorm_, N0, padU ? xpadU_ : nullptr, kp_}; nb.count = 1;
        rms(nb, allrows ? M : 1, allrows ? 0 : M - 1);
        if (taps_on) copy(N0, TAP3);
    }
    const int V = c_.output_vocab;
    static const int i8m_un = std::getenv("INK_I8M") ? std::atoi(std::getenv("INK_I8M")) : 0;
    if (all_logits_ && logitsR_ && M <= vmax &&
        ((i8m_un > 0 && unembedQ_ &&
          ink_es_gemv_i8m(q_, InkI8MArgs{unembedQ_, unembedS_, vrows_, h, M, row(N0), row(N0), row(N0), size_t(h), logitsR_, logitsR_, logitsR_,
                                         size_t(vrows_), size_t(vrows_), size_t(vrows_), vrows_, vrows_, 1, 0.f}, i8m_un)) ||
         (i8v_ && unR_ && i8_small(unR_, unembedS_, 0, vrows_, kp_, xpadU_, logitsR_, M)))) {
        // INT8 unembed for the verify rows (b70::launch_fp8_smallm, raw), softcap + argmax in one pass
        vlog_ = logitsR_; vlog_ld_ = vrows_; vlog_n_ = world_ == 1 ? V : vvalid_; vlog_base_ = world_ == 1 ? 0 : v0_; vlog_cap_ = c_.logit_cap;
        if (world_ == 1) argmax_rows_cap(logitsR_, vrows_, V, M, next_, nullptr, 0, c_.logit_cap);
        else argmax_rows_cap(logitsR_, vrows_, vvalid_, M, next_, bestv_, v0_, c_.logit_cap);
        int* pd = pos_d_;
        q_.single_task<InkPosV2>([=]() { *pd += M; });
        return;
    }
    if (all_logits_) {
        vlog_ = logitsM_; vlog_ld_ = V; vlog_n_ = world_ == 1 ? V : vvalid_; vlog_base_ = world_ == 1 ? 0 : v0_; vlog_cap_ = 0.f;
        if (world_ == 1) {
            gemvtm<2>(unembedT_, c_.vocab, h, 1, M, row(N0), row(N0), row(N0), h, logitsM_, V, c_.vocab, nullptr, 0, c_.vocab, nullptr, 0, V, c_.logit_cap);
            argmax_rows(logitsM_, V, M, next_);
        } else {   // this card's vocabulary half; best (value, global index) per row, picked across cards on the host
            gemvtm<2>(unembedT_, vrows_, h, 1, M, row(N0), row(N0), row(N0), h, logitsM_, V, vrows_, nullptr, 0, vrows_, nullptr, 0, vvalid_, c_.logit_cap);
            argmax_rows_v(logitsM_, V, vvalid_, M, next_, bestv_, v0_);
        }
        int* pd = pos_d_;
        q_.single_task<InkPosV>([=]() { *pd += M; });
        return;
    }
    const int VL = vvalid_, vbase = v0_;
    const bool raw_logits = i4_ && un4_.pay && M <= 8 && !all_logits_ && !taps_on && !want_logits_ && i4_gemv(un4_, 0, vrows_, xpadU_ + size_t(M - 1) * kp_, logits_, 1);   // softcap in the argmax
    last_raw_ = raw_logits;
    if (raw_logits) {
    } else if (unembedQ_) gemvt8<2>(unembedQ_, unembedS_, vrows_, h, 2, row(N0, M - 1), logits_, vrows_, nullptr, nullptr, vrows_, nullptr, nullptr, c_.logit_cap);
    else gemv<2>(unembed_, VL, h, row(N0, M - 1), logits_, VL, nullptr, nullptr, VL, nullptr, nullptr, c_.logit_cap);
    argmax_logits(raw_logits);
    int* pd = pos_d_;
    q_.single_task<InkPos>([=]() { *pd += M; });
}

// the best (value, global index) of logits_ (this card's vocabulary rows) into bestv_ / next_[0]
void Engine::argmax_logits(bool raw_logits) {
    const int VL = vvalid_, vbase = v0_;
    {
        const float* lg = logits_;
        float* bv = amx_v_;
        int* bi = amx_i_;
        int* nx = next_;
        float* bestv = bestv_;
        const float rawcap = raw_logits ? c_.logit_cap : 0.f;   // raw INT4 logits: softcap here (same formula as gemv<2>)
        const int per = 256 * 16, G = (VL + per - 1) / per;
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> lv(sycl::range<1>(256), cgh);
            sycl::local_accessor<int, 1> li(sycl::range<1>(256), cgh);
            cgh.parallel_for<InkArg1>(sycl::nd_range<1>(size_t(G) * 256, 256), [=](sycl::nd_item<1> it) {
                const int lid = int(it.get_local_id(0)), base = int(it.get_group(0)) * per;
                float best = -INFINITY; int bidx = 0x7fffffff;
                for (int t = 0; t < 16; ++t) {
                    const int k = base + t * 256 + lid;
                    if (k >= VL) continue;
                    const float v = rawcap > 0.f ? rawcap * sycl::tanh(bfr(lg[k]) / rawcap) : lg[k];
                    if (v > best || (v == best && k < bidx)) { best = v; bidx = k; }
                }
                lv[lid] = best; li[lid] = bidx;
                for (int s = 128; s > 0; s >>= 1) {
                    sycl::group_barrier(it.get_group());
                    if (lid < s && (lv[lid + s] > lv[lid] || (lv[lid + s] == lv[lid] && li[lid + s] < li[lid]))) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
                }
                if (lid == 0) { bv[it.get_group(0)] = lv[0]; bi[it.get_group(0)] = li[0]; }
            });
        });
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> lv(sycl::range<1>(256), cgh);
            sycl::local_accessor<int, 1> li(sycl::range<1>(256), cgh);
            cgh.parallel_for<InkArg2>(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
                const int lid = int(it.get_local_id(0));
                float best = -INFINITY; int bidx = 0x7fffffff;
                for (int k = lid; k < G; k += 256) if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
                lv[lid] = best; li[lid] = bidx;
                for (int s = 128; s > 0; s >>= 1) {
                    sycl::group_barrier(it.get_group());
                    if (lid < s && (lv[lid + s] > lv[lid] || (lv[lid + s] == lv[lid] && li[lid + s] < li[lid]))) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
                }
                if (lid == 0) { *nx = li[0] + vbase; *bestv = lv[0]; }
            });
        });
    }
}

// ppm's first token: the vocabulary head of row(N0, 0) = the prompt's last row, output-mixed and normed (card 1's TAP3
// row of its last chunk, handed to card 0): this card's vocabulary rows, the pick across cards in final_token
int Engine::head_row() {
    const int h = h_, VL = vvalid_;
    last_raw_ = false;
    if (unembedQ_) gemvt8<2>(unembedQ_, unembedS_, vrows_, h, 2, row(N0, 0), logits_, vrows_, nullptr, nullptr, vrows_, nullptr, nullptr, c_.logit_cap);
    else gemv<2>(unembed_, VL, h, row(N0, 0), logits_, VL, nullptr, nullptr, VL, nullptr, nullptr, c_.logit_cap);
    argmax_logits(false);
    return final_token(0);
}

#include "inkling2_mtp.inc"
#include "inkling2_df2.inc"

std::vector<int> read_ids(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read IDs file");
    std::vector<int> ids;
    for (int v; in >> v;) ids.push_back(v);
    if (ids.empty()) throw std::runtime_error("empty IDs file");
    return ids;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}


// ---------------------------------------------------------------------------------------------------------------
// serve: inkling2_gpu MODEL serve SOCKET CTX CHUNK CARDS
// Line protocol on a Unix socket (one client at a time, requests run one after another):
//   GEN <id> <max_new> <temp> <top_p> <top_k> <seed> <n> <tok1> .. <tokn>
//   QUIT
// replies: TOK <id> <k> <t1> .. <tk>   (one line per decode step)
//          END <id> <stop|length> <prompt_n> <gen_n> <prefill_ms> <decode_ms> <steps>
//          ERR <id> <message>
// temp 0 = greedy (the exact argmax path); temp > 0 = temperature / top-k / top-p sampling with exact speculative
// sampling on the DSpark verify rows (a deterministic draft d is kept with probability p(d), else the token is drawn
// from p without d).  Two cards: both ranks run every request in lockstep with the same RNG seed.
struct ServeReq { std::string id; int max_new = 0; float temp = 0.f, top_p = 1.f; int top_k = 0; unsigned long long seed = 0; std::vector<int> ids; };

static bool is_stop_tok(int t) { return t == 200006 || t == 199999; }

static bool write_all(int fd, const std::string& m) {
    if (fd < 0) return false;
    static std::mutex wm;   // several users: the scheduler and the request reader write lines on one connection
    std::lock_guard<std::mutex> lk(wm);
    size_t at = 0;
    while (at < m.size()) {   // send, not write: a closed peer returns an error instead of SIGPIPE
        const ssize_t w = ::send(fd, m.data() + at, m.size() - at, MSG_NOSIGNAL);
        if (w <= 0) return false;
        at += size_t(w);
    }
    return true;
}

static std::atomic<bool> g_serve_busy{false};
// SIGTERM / SIGINT: the running request ends at a step boundary (both cards at the same step), then the server quits;
// no GPU work is ever cut off mid-submission (a container stop must never take a card off the bus)
static volatile std::sig_atomic_t g_term = 0;
static std::atomic<int> g_stop_step{INT_MAX};
static void on_term(int) { g_term = 1; }

// Memory plan (serve): after the dense weights and the drafter are on the card(s), measure what is left and pick the
// first setup, in order of quality / speed, that holds the asked context -- or with ctx_max the longest context (up to the
// model's 1,048,576).  Setups: KV cache bf16 / int8 (~half the bytes) / k8v4 (8-bit K + 4-bit V, Wrapzii's K8/V4:
// ~3/8; full-attention visits only); two cards: experts
// on both cards (faster) / split; INK_HOST_EXPERTS=auto|N: expert layers in pinned system RAM (slower).
// Forced by INK_KV=bf16|int8, INK_NO_EPREP=1 / INK_EPREP=1.  INK_VRAM_GB=x plans for an x GiB card (e.g. a 24 GB
// B60 on a B70), INK_VRAM_RESERVE_GB (0.5) is kept free for the driver, kernels and graphs.
// users > 1 (INK_USERS): ctx is each user's context; every user takes its own context buffers (counted as one engine's,
// a little more than they are) plus ~0.1 GiB (its drafter rows)
static void plan_memory(std::unique_ptr<Engine>* eng, int cards, const std::vector<sycl::device>& devs, bool ctx_max, int& ctx, int users = 1) {
    constexpr double GiB = 1073741824.0;
    const auto& cf = eng[0]->config();
    const int model_max = cf.max_context;
    if (!ctx_max && ctx > model_max)
        throw std::runtime_error("INK_CTX=" + std::to_string(ctx) + " is longer than this model's context (" + std::to_string(model_max) + ")");
    const char* kv_env = std::getenv("INK_KV");
    const std::string kvs = kv_env ? kv_env : "auto";
    if (kvs != "auto" && kvs != "bf16" && kvs != "int8" && kvs != "k8v4") throw std::runtime_error("INK_KV must be auto, bf16, int8 or k8v4");
    const bool no_rep = std::getenv("INK_NO_EPREP") != nullptr, only_rep = std::getenv("INK_EPREP") != nullptr;
    const char* he = std::getenv("INK_HOST_EXPERTS");
    const std::string hs = he ? he : "0";
    const bool host_auto = hs == "auto";
    const int host_fixed = host_auto ? 0 : std::max(0, std::min(cf.layers, std::atoi(hs.c_str())));
    // The budget counts the engine's own allocations.  The driver's free-memory figure is printed only: after loading
    // it reports ~2 GiB more in use than allocated (MEASURED 11-30, one B70: 9.68 vs 7.55 GiB; the runtime keeps the
    // loaders' freed scratch in its pools, which later allocations reuse).  Calibration (issue #25, one Arc Pro B60
    // reporting 23.9 GiB, INK_NO_I8V=1 + DSpark, chunk 1024): 23.68 GiB counted at a 32K bf16 cache served,
    // 24.78 GiB at 64K failed -> the default reserve is 0.2 GiB.
    const double reserve = (std::getenv("INK_VRAM_RESERVE_GB") ? std::max(0.0, std::atof(std::getenv("INK_VRAM_RESERVE_GB"))) : 0.2) * GiB;
    double budget[2] = {0, 0};
    for (int r = 0; r < cards; ++r) {
        const double tot = double(devs[r].get_info<sycl::info::device::global_mem_size>());
        double card = tot;
        if (const char* v = std::getenv("INK_VRAM_GB"); v && std::atof(v) > 0) card = std::atof(v) * GiB;
        const double used = double(eng[r]->device_bytes());
        std::string drv;
        if (devs[r].has(sycl::aspect::ext_intel_free_memory)) {
            try { drv = ", driver: " + std::to_string((tot - double(devs[r].get_info<sycl::ext::intel::info::device::free_memory>())) / GiB).substr(0, 5) + " GiB in use"; }
            catch (...) {}
        }
        budget[r] = card - used - reserve;
        std::printf("memory plan, card %d: %.2f GiB%s, dense weights + drafter %.2f GiB%s, reserve %.2f GiB -> %.2f GiB for experts + context\n",
                    r, card / GiB, card != tot ? " (INK_VRAM_GB)" : "", used / GiB, drv.c_str(), reserve / GiB, budget[r] / GiB);
    }
    struct Cfg { int kvm; bool rep; int nhost; };
    std::vector<Cfg> cand;
    const std::vector<int> kvo = kvs == "auto" ? std::vector<int>{0, 1, 2} : std::vector<int>{Engine::kv_mode(kvs)};
    std::vector<bool> repo;
    if (cards == 1) repo = {false};
    else if (no_rep) repo = {false};
    else if (only_rep) repo = {true};
    else repo = {true, false};
    for (int k : kvo) for (bool rp : repo) cand.push_back({k, rp, host_fixed});
    if (host_auto)   // the slowest setups last: the least kv / expert memory, then expert layers in system RAM one by one
        for (int n = 1; n <= cf.layers; ++n) cand.push_back({kvo.back(), repo.back(), n});
    const auto order = eng[0]->host_order();
    auto layers_of = [&](int n) { return std::vector<int>(order.begin(), order.begin() + n); };
    auto need = [&](int r, const Cfg& c, int len) {
        double b = double(eng[r]->ctx_bytes(len, c.kvm)) * users + 0.1 * GiB * (users - 1);
        const auto hl = layers_of(c.nhost);
        for (int i = 0; i < cf.layers; ++i)
            if (std::find(hl.begin(), hl.end(), i) == hl.end()) b += double(eng[r]->expert_layer_bytes(i, c.rep));
        return b;
    };
    auto fits = [&](const Cfg& c, int len) { for (int r = 0; r < cards; ++r) if (need(r, c, len) > budget[r]) return false; return true; };
    auto longest = [&](const Cfg& c) {   // multiple of 1024 (or the model's maximum); 0 = not even 1024
        if (fits(c, model_max)) return model_max;
        int lo = 0, hi = model_max / 1024;
        while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (fits(c, mid * 1024)) lo = mid; else hi = mid - 1; }
        return lo * 1024;
    };
    auto name = [&](const Cfg& c) {
        std::string s = std::string(Engine::kv_name(c.kvm)) + " KV cache";
        if (cards > 1) s += c.rep ? ", experts on both cards" : ", experts split over the cards";
        if (c.nhost) s += ", experts of " + std::to_string(c.nhost) + " layers in system RAM";
        return s;
    };
    int pick = -1;
    if (!ctx_max) {
        for (size_t i = 0; i < cand.size() && pick < 0; ++i) if (fits(cand[i], ctx)) pick = int(i);
    } else {
        int best = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            const int l = longest(cand[i]);
            if (l > best) { best = l; pick = int(i); }
            if (l == model_max) break;
        }
        if (pick >= 0 && best < 4096) pick = -1;
        if (pick >= 0) ctx = best;
    }
    if (pick < 0) {
        std::string msg = ctx_max ? "no setup holds even a 4096-token context" : "INK_CTX=" + std::to_string(ctx) + " does not fit";
        if (users > 1) msg += " for INK_USERS=" + std::to_string(users) + " (each user its own context)";
        msg += " (" + std::to_string(cards) + " card" + (cards > 1 ? "s" : "") + ", " + std::to_string(budget[0] / GiB).substr(0, 5) +
               " GiB left after the dense weights and the drafter). Longest context per setup:";
        for (const auto& c : cand) {
            if (c.nhost > 0 && c.nhost != host_fixed && c.nhost < cf.layers) continue;   // auto ladder: only its end
            msg += "\n  " + name(c) + ": " + std::to_string(longest(c));
        }
        msg += "\nSet INK_CTX to one of these, or INK_CTX=max";
        if (!host_auto) msg += "; INK_HOST_EXPERTS=auto keeps expert layers in system RAM (slower decode) to free the card";
        if (kvs == "bf16" || kvs == "int8") msg += "; INK_KV=auto also tries int8 and k8v4 (8-bit K, 4-bit V)";
        throw std::runtime_error(msg);
    }
    const Cfg c = cand[size_t(pick)];
    const auto hl = layers_of(c.nhost);
    if (c.nhost) {   // pinned system RAM for those layers, all cards together
        double hb = 0;
        for (int r = 0; r < cards; ++r) for (int i : hl) hb += double(eng[r]->expert_layer_bytes(i, c.rep));
        const double avail = double(sysconf(_SC_AVPHYS_PAGES)) * double(sysconf(_SC_PAGESIZE));
        if (avail > 0 && hb > 0.9 * avail)
            throw std::runtime_error("INK_HOST_EXPERTS: " + std::to_string(hb / GiB).substr(0, 5) + " GiB of experts in system RAM, only " +
                                     std::to_string(avail / GiB).substr(0, 5) + " GiB free");
    }
    for (const auto& s : cand) {   // what each setup could hold (the INK_HOST_EXPERTS=auto ladder: only its first rung)
        if (host_auto && s.nhost > 1) continue;
        std::printf("memory plan: %s -> longest context %d\n", name(s).c_str(), longest(s));
    }
    for (int r = 0; r < cards; ++r)
        std::printf("memory plan, card %d: experts %.2f GiB + context %.2f GiB of %.2f GiB\n", r,
                    (need(r, c, ctx) - double(eng[r]->ctx_bytes(ctx, c.kvm))) / GiB, double(eng[r]->ctx_bytes(ctx, c.kvm)) / GiB, budget[r] / GiB);
    if (users > 1) std::printf("memory plan: %d users, each its own context\n", users);
    std::printf("memory plan: context %d tokens, %s%s\n", ctx, name(c).c_str(),
                pick > 0 ? " (the faster setups above do not hold this context)" : "");
    std::vector<std::thread> th;
    std::exception_ptr ep[2];
    for (int r = 1; r < cards; ++r) th.emplace_back([&, r] { try { eng[r]->load_experts(c.rep, hl); eng[r]->alloc_context(ctx, c.kvm); } catch (...) { ep[r] = std::current_exception(); } });
    try { eng[0]->load_experts(c.rep, hl); eng[0]->alloc_context(ctx, c.kvm); } catch (...) { ep[0] = std::current_exception(); }
    for (auto& t : th) t.join();
    for (auto& e : ep) if (e) std::rethrow_exception(e);
    for (int r = 0; r < cards; ++r) eng[r]->print_loaded();
}

// ---- serve, EP pair (INK_EP=1 with two cards): one one-card engine a card (every weight on each card), the users
// spread over the cards (a new request goes to the card with fewer); a step = each card verifies its users while the
// experts of both cards' rows are split between the cards (Engine::experts_ep).  A card without users that step runs
// its expert half for the other's rows.  INK_USERS = users in all (up to 8 a card).
static int serve_ep(const std::string& model, const std::string& sock, bool ctx_max, int ctx, int chunk, const std::vector<sycl::device>& devs) {
    std::vector<sycl::queue> qs;
    std::vector<sycl::context> cx;
    for (int r = 0; r < 2; ++r) cx.emplace_back(devs[size_t(r)]);
    for (int r = 0; r < 2; ++r) qs.emplace_back(cx[size_t(r)], devs[size_t(r)], sycl::property_list{sycl::property::queue::in_order()});
    TPX tpx;
    std::unique_ptr<Engine> eng[2];
    auto on_ranks = [&](const std::function<void(int)>& f) {
        std::exception_ptr ep;
        std::thread t1([&] { try { f(1); } catch (...) { ep = std::current_exception(); } });
        f(0);
        t1.join();
        if (ep) std::rethrow_exception(ep);
    };
    const int users = std::getenv("INK_USERS") ? std::max(2, std::min(16, std::atoi(std::getenv("INK_USERS")))) : 8;
    const int upc = std::max(1, std::min(8, (users + 1) / 2));   // users a card
    const int urows = std::getenv("INK_USER_ROWS") ? std::max(1, std::min(8, std::atoi(std::getenv("INK_USER_ROWS")))) : 8;
    on_ranks([&](int r) { eng[r] = std::make_unique<Engine>(qs[size_t(r)], model, ctx, chunk, 0, 1, nullptr, true); eng[r]->load_drafter(model); });
    int ctxr[2] = {ctx, ctx};
    for (int r = 0; r < 2; ++r) {
        std::vector<sycl::device> d1{devs[size_t(r)]};
        plan_memory(&eng[r], 1, d1, ctx_max, ctxr[r], upc);
    }
    ctx = std::min(ctxr[0], ctxr[1]);
    on_ranks([&](int r) { eng[r]->add_users(upc); });
    // warm-up, each card alone (before the pair is attached): the one-card graphs, the rows buckets
    on_ranks([&](int r) {
        Engine& E = *eng[r];
        std::vector<int> p;
        for (int i = 0; i < 64; ++i) p.push_back(1000 + (i * 7919) % 50000);
        for (int k = 1; k <= upc; ++k) {
            std::vector<int> us, ts;
            for (int u = 0; u < k; ++u) { E.use_user(u); E.reset(); us.push_back(u); ts.push_back(E.prefill(p)); g_tp_progress = now_ms(); }
            for (int st = 0; st < 3; ++st) {
                const auto o = E.mtp_step_multi(us, ts, k > 1 ? urows : 8);
                for (size_t i = 0; i < us.size(); ++i) ts[i] = o[i].back();
                g_tp_progress = now_ms();
            }
        }
        for (int u = upc - 1; u >= 0; --u) { E.use_user(u); E.reset(); }
        E.sync_all();
    });
    on_ranks([&](int r) { eng[r]->ep_attach(r, &tpx); });
    {
        std::ofstream f(sock + ".ctx");
        f << ctx << "\n";
    }
    const int ls = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (ls < 0) throw std::runtime_error("socket");
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (sock.size() >= sizeof(a.sun_path)) throw std::runtime_error("socket path too long");
    std::strcpy(a.sun_path, sock.c_str());
    ::unlink(sock.c_str());
    if (::bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(ls, 4) != 0) throw std::runtime_error("bind/listen");
    ::chmod(sock.c_str(), 0666);
    std::printf("READY serve %s ctx %d chunk %d cards 2 users %d (EP pair: %d a card)\n", sock.c_str(), ctx, chunk, 2 * upc, upc);
    std::fflush(stdout);
    struct EUser {
        bool on = false, sampled = false;
        ServeReq R;
        int card = -1, lu = -1, t = 0, ngen = 0, steps = 0;
        Engine::Samp sp{};
        std::mt19937_64 rng;
        double pms = 0;
        std::chrono::steady_clock::time_point t1;
    };
    std::vector<EUser> mu(static_cast<size_t>(2 * upc));
    // 0 quit, 1 admit u (the other card meanwhile steps its users alone), 2 step; ep: the cards exchange this step (only
    // one card has users: the other runs its expert half for them)
    struct EPl { int kind = 0; int u = -1; bool ep = false; std::vector<int> cu[2]; std::vector<std::vector<int>> out[2]; };
    EPl plan;
    std::barrier<> go(2);
    int cur_fd = -1;
    auto local_step = [&](int r) {   // this card's users, no exchange
        Engine& E = *eng[r];
        std::vector<int> us, ts;
        std::vector<Engine::Samp> sps;
        std::vector<std::mt19937_64*> rgs;
        for (int u : plan.cu[r]) { EUser& U = mu[size_t(u)]; us.push_back(U.lu); ts.push_back(U.t); sps.push_back(U.sp); rgs.push_back(&U.rng); }
        plan.out[r].clear();
        if (us.empty()) return;
        E.set_ep_use(false);
        plan.out[r] = E.mtp_step_multi(us, ts, us.size() > 1 ? urows : 8, &sps, &rgs);
    };
    auto exec = [&](int r) {
        Engine& E = *eng[r];
        if (plan.kind == 1) {
            EUser& U = mu[size_t(plan.u)];
            if (U.card != r) { local_step(r); return; }
            E.use_user(U.lu);
            const auto t0 = std::chrono::steady_clock::now();
            E.reset();
            int t = E.prefill(U.R.ids);
            if (U.sampled) t = E.sample_last(U.sp, U.rng);
            U.t = t;
            write_all(cur_fd, "TOK " + U.R.id + " 1 " + std::to_string(t) + "\n");
            U.pms = ms_since(t0);
            U.t1 = std::chrono::steady_clock::now();
            U.ngen = 1;
            g_tp_progress = now_ms();
            return;
        }
        if (plan.kind == 2) {
            std::vector<int> us, ts;
            std::vector<Engine::Samp> sps;
            std::vector<std::mt19937_64*> rgs;
            for (int u : plan.cu[r]) { EUser& U = mu[size_t(u)]; us.push_back(U.lu); ts.push_back(U.t); sps.push_back(U.sp); rgs.push_back(&U.rng); }
            E.set_ep_use(plan.ep);
            if (us.empty()) { if (plan.ep) E.ep_idle(); plan.out[r].clear(); }
            else plan.out[r] = E.mtp_step_multi(us, ts, us.size() > 1 ? urows : 8, &sps, &rgs);
            g_tp_progress = now_ms();
        }
    };
    std::thread rank1([&] {
        try {
            for (;;) {
                go.arrive_and_wait();
                if (plan.kind == 0) break;
                exec(1);
                go.arrive_and_wait();
            }
        } catch (const std::exception& e) { std::printf("card 1: %s\n", e.what()); std::fflush(stdout); std::_Exit(4); }
    });
    auto run_plan = [&] {
        go.arrive_and_wait();
        exec(0);
        go.arrive_and_wait();
        g_tp_progress = now_ms();
    };
    auto finish = [&](EUser& U, const char* reason, int fd) {
        char b[256];
        std::snprintf(b, sizeof(b), " %s %zu %d %.1f %.1f %d\n", reason, U.R.ids.size(), U.ngen, U.pms, ms_since(U.t1), U.steps);
        write_all(fd, "END " + U.R.id + b);
        U.on = false;
    };
    auto take = [&](EUser& U, const std::vector<int>& got, int fd) {
        ++U.steps;
        std::string m;
        int n = 0;
        bool stop = false;
        for (int v : got) {
            if (U.ngen >= U.R.max_new) break;
            m += " " + std::to_string(v); ++n; ++U.ngen;
            if (is_stop_tok(v)) { stop = true; break; }
        }
        if (n) write_all(fd, "TOK " + U.R.id + " " + std::to_string(n) + m + "\n");
        if (!got.empty()) U.t = got.back();
        if (stop) finish(U, "stop", fd);
        else if (U.ngen >= U.R.max_new) finish(U, "length", fd);
    };
    bool quit = false;
    while (!quit) {
        if (g_term) break;
        const int fd = ::accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        cur_fd = fd;
        std::mutex qm;
        std::deque<ServeReq> pend;
        std::atomic<bool> closed{false}, want_quit{false};
        std::thread rd([&] {
            std::string buf;
            char tmp[65536];
            for (;;) {
                size_t nl;
                while ((nl = buf.find('\n')) == std::string::npos) {
                    const ssize_t n = ::read(fd, tmp, sizeof(tmp));
                    if (n <= 0) { closed = true; return; }
                    buf.append(tmp, size_t(n));
                }
                const std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                std::istringstream ss(line);
                std::string cmd;
                ss >> cmd;
                if (cmd == "QUIT") { want_quit = true; closed = true; return; }
                if (cmd != "GEN") continue;
                ServeReq R;
                int n = 0;
                ss >> R.id >> R.max_new >> R.temp >> R.top_p >> R.top_k >> R.seed >> n;
                R.ids.resize(size_t(std::max(0, n)));
                for (int i = 0; i < n; ++i) ss >> R.ids[size_t(i)];
                bool bad = !ss || n <= 0;
                for (int v : R.ids) if (v < 0 || v >= eng[0]->config().vocab) bad = true;
                if (bad) { write_all(fd, "ERR " + R.id + " bad request\n"); continue; }
                if (n + 8 + 1 > ctx) {
                    write_all(fd, "ERR " + R.id + " This model's maximum context length is " + std::to_string(ctx) + " tokens; the prompt has " + std::to_string(n) + "\n");
                    continue;
                }
                R.max_new = std::max(1, std::min(R.max_new, ctx - n - 8));
                std::lock_guard<std::mutex> lk(qm);
                pend.push_back(std::move(R));
            }
        });
        for (;;) {
            if (g_term) { quit = true; break; }
            if (closed) break;
            int live[2] = {0, 0}, fu = -1;
            bool anyon = false;
            for (int u = 0; u < 2 * upc; ++u) {
                if (mu[size_t(u)].on) { ++live[mu[size_t(u)].card]; anyon = true; }
                else if (fu < 0) fu = u;
            }
            ServeReq R;
            bool got_req = false;
            if (fu >= 0) {
                std::lock_guard<std::mutex> lk(qm);
                if (!pend.empty()) { R = std::move(pend.front()); pend.pop_front(); got_req = true; }
            }
            if (got_req) {   // the card with fewer users, the first free slot there
                const int c = live[1] < live[0] ? 1 : 0;
                bool used[8] = {};
                for (auto& U : mu) if (U.on && U.card == c) used[U.lu] = true;
                int lu = 0;
                while (lu < upc && used[lu]) ++lu;
                if (lu >= upc) { std::lock_guard<std::mutex> lk(qm); pend.push_front(std::move(R)); continue; }
                plan.cu[0].clear(); plan.cu[1].clear();   // the other card's users step meanwhile
                for (int u = 0; u < 2 * upc; ++u) {
                    EUser& V = mu[size_t(u)];
                    if (!V.on || V.card == c) continue;
                    if (eng[V.card]->user_pos(V.lu) + 8 > eng[V.card]->limit()) { finish(V, "length", fd); continue; }
                    plan.cu[V.card].push_back(u);
                }
                EUser& U = mu[size_t(fu)];
                U = EUser{};
                U.on = true; U.R = R; U.card = c; U.lu = lu; U.sampled = R.temp > 0.f;
                U.sp = Engine::Samp{R.temp, R.top_p, R.top_k};
                U.rng.seed(R.seed);
                g_serve_busy = true;
                plan.kind = 1; plan.u = fu; plan.ep = false;
                run_plan();
                for (int cc = 0; cc < 2; ++cc)
                    for (size_t i = 0; i < plan.cu[cc].size() && i < plan.out[cc].size(); ++i) take(mu[size_t(plan.cu[cc][i])], plan.out[cc][i], fd);
                if (is_stop_tok(U.t)) finish(U, "stop", fd);
                else if (U.ngen >= U.R.max_new) finish(U, "length", fd);
                continue;
            }
            if (!anyon) {
                g_serve_busy = false;
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                continue;
            }
            plan.kind = 2;
            plan.cu[0].clear(); plan.cu[1].clear();
            for (int u = 0; u < 2 * upc; ++u) {
                EUser& U = mu[size_t(u)];
                if (!U.on) continue;
                if (eng[U.card]->user_pos(U.lu) + 8 > eng[U.card]->limit()) { finish(U, "length", fd); continue; }
                plan.cu[U.card].push_back(u);
            }
            if (plan.cu[0].empty() && plan.cu[1].empty()) continue;
            // the exchange only when one card is without users (it then runs its expert half for the other's rows);
            // INK_EP_ALWAYS=1: every step
            static const bool ep_always = std::getenv("INK_EP_ALWAYS") && std::atoi(std::getenv("INK_EP_ALWAYS")) == 1;
            plan.ep = ep_always || plan.cu[0].empty() != plan.cu[1].empty();
            run_plan();
            for (int c = 0; c < 2; ++c)
                for (size_t i = 0; i < plan.cu[c].size(); ++i) take(mu[size_t(plan.cu[c][i])], plan.out[c][i], fd);
        }
        ::shutdown(fd, SHUT_RDWR);
        rd.join();
        ::close(fd);
        cur_fd = -1;
        for (auto& U : mu) U.on = false;
        if (want_quit) quit = true;
    }
    plan.kind = 0;
    go.arrive_and_wait();
    rank1.join();
    ::close(ls);
    ::unlink(sock.c_str());
    std::printf("serve: quit\n");
    return 0;
}

int serve_main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: inkling2_gpu MODEL serve SOCKET CTX|max [CHUNK] [CARDS]\n"); return 2; }
    const std::string model = argv[1], sock = argv[3];
    const std::string ctx_arg = argv[4];
    const bool ctx_max = ctx_arg == "max" || ctx_arg == "auto";
    int ctx = ctx_max ? 0 : std::atoi(argv[4]);
    if (!ctx_max && ctx < 1) throw std::runtime_error("serve: CTX must be a token count or max (got " + ctx_arg + ")");
    const int chunk = argc > 5 ? std::atoi(argv[5]) : 2048;
    const int cards = argc > 6 ? std::atoi(argv[6]) : 1;
    {   // from the start (loading, warm-up included); no SA_RESTART: a blocked accept / read returns EINTR and the loop sees g_term
        struct sigaction sa{};
        sa.sa_handler = on_term;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT, &sa, nullptr);
    }
    const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (int(devs.size()) != cards) throw std::runtime_error("serve: visible GPUs != CARDS");
    for (const auto& d : devs) std::printf("%s\n", d.get_info<sycl::info::device::name>().c_str());
    if (cards == 2 && std::getenv("INK_EP") && std::atoi(std::getenv("INK_EP")) == 1) return serve_ep(model, sock, ctx_max, ctx, chunk, devs);
    // engines
    std::vector<sycl::queue> qs;
    std::vector<sycl::context> cx;
    for (int r = 0; r < cards; ++r) cx.emplace_back(devs[r]);
    for (int r = 0; r < cards; ++r) qs.emplace_back(cx[r], devs[r], sycl::property_list{sycl::property::queue::in_order()});
    TPX tpx;
    std::unique_ptr<Engine> eng[2];
    auto on_ranks = [&](const std::function<void(int)>& f) {   // rank 1 in a thread, rank 0 here
        std::exception_ptr ep;
        std::thread t1;
        if (cards > 1) t1 = std::thread([&] { try { f(1); } catch (...) { ep = std::current_exception(); } });
        f(0);
        if (t1.joinable()) t1.join();
        if (ep) std::rethrow_exception(ep);
    };
    on_ranks([&](int r) { eng[r] = std::make_unique<Engine>(qs[r], model, ctx, chunk, r, cards, cards > 1 ? &tpx : nullptr, true); });
    on_ranks([&](int r) { eng[r]->load_drafter(model); });
    // two cards + DFlash2: the pipeline prompt pass (ppm, Engine::load_ppm); INK_PP_PREFILL=0 = the TP prompt pass.
    // Split: card 0 visits [0, S); MEASURED 11-24 (pipeline test mode): S = 25 of 48 was the fastest
    const bool ppm_want = cards == 2 && !(std::getenv("INK_PP_PREFILL") && std::string(std::getenv("INK_PP_PREFILL")) == "0") &&
                          eng[0]->df2() && eng[1]->df2();
    if (ppm_want) {
        const int S = std::getenv("INK_PP_SPLIT") ? std::atoi(std::getenv("INK_PP_SPLIT")) : eng[0]->n_visits() / 2 + 1;
        on_ranks([&](int r) { eng[r]->load_ppm(S); });
    }
    // INK_USERS=N (2..8): up to N requests decode together in one verify pass a step; INK_CTX is each user's context
    // (the memory plan counts N contexts; users 2..N are taken here, before the warm-up records graphs)
    const int users = std::getenv("INK_USERS") ? std::max(1, std::min(8, std::atoi(std::getenv("INK_USERS")))) : 1;
    // INK_USER_ROWS (2..8, default 8): verify rows a user when several step together (the drafts deeper than that are
    // not verified: fewer experts read a step); one user alone keeps its 8
    const int urows = std::getenv("INK_USER_ROWS") ? std::max(1, std::min(8, std::atoi(std::getenv("INK_USER_ROWS")))) : 8;
    plan_memory(eng, cards, devs, ctx_max, ctx, users);   // sets ctx; loads the experts and the context buffers
    if (users > 1) on_ranks([&](int r) { eng[r]->add_users(users); });
    if (cards > 1) for (int r = 0; r < 2; ++r) eng[r]->use_graph = false;
    const bool ppm = cards == 2 && eng[0]->ppm_on() && eng[1]->ppm_on();
    if (cards == 2) std::printf("prompt pass: %s\n", ppm ? "pipeline (card 0 / card 1 halves of the visits), then the TP layout" : "tensor parallel");
    // the pipeline's hand-over: two pinned host slots of a chunk's crossing rows, card 0 -> card 1
    struct PpmChan {
        std::mutex mu; std::condition_variable cv;
        uint16_t* slot[2] = {nullptr, nullptr};
        int ready[2] = {-1, -1}; bool busy[2] = {false, false};
        int readyA[2] = {-1, -1}, nbA[2] = {-1, -1};   // part A of chunk readyA (card 0's early export) is in the slot
        Engine::PPState st[2];
        uint8_t* xb[2] = {nullptr, nullptr}; size_t xcap[2] = {0, 0}, xn[2] = {0, 0}, f2n = 0;   // end hand-over
    } ppc;
    // host memory pinned for BOTH cards (USM host memory of one card's context is pageable to the other's)
    auto pin2 = [&](size_t bytes) {
        const size_t n = (bytes + 4095) / 4096 * 4096;
        void* p = std::aligned_alloc(4096, n);
        if (!p) throw std::runtime_error("ppm: host memory");
        for (int r = 0; r < cards; ++r) sycl::ext::oneapi::experimental::prepare_for_device_copy(p, n, qs[r]);
        return static_cast<uint8_t*>(p);
    };
    std::barrier<> ppm_bar(cards);
    if (ppm) {
        const size_t el = size_t(3 + 16 + 2) * chunk * eng[0]->config().hidden;   // crossing rows + TAP0 / TAP1
        for (int k = 0; k < 2; ++k) ppc.slot[k] = reinterpret_cast<uint16_t*>(pin2(el * sizeof(uint16_t)));
    }
    // the pipeline part of a prompt: ids [0, P) in chunks (the last one may be short), both cards' threads; the chunks
    // within the drafter's reach of the end (its 2,048-position context) carry the taps (card 1 commits the drafter);
    // then the kv halves and histories change cards and card 1's drafter context goes to card 0
    // ppm's first token (INK_PPM_HEAD, default 1, with the odd-chunk-first plan): every prompt id goes through the pipeline;
    // card 1's last chunk already output-mixes and norms every row (TAP3, the drafter's tap), so the first token is the
    // head of its last row: that row to card 0 (pinned host), both cards' vocabulary rows, the pick across cards.  The
    // kv / drafter-context hand-over (ppm_finish) then runs after the first token is sent, before the first decode step.
    int ppm_last_rows[2] = {0, 0};
    float* ppm_hrow = nullptr;   // one row, pinned for both cards
    auto ppm_finish = [&](int r, int P) {
        Engine& E = *eng[r];
        auto tic = [] { return std::chrono::steady_clock::now(); };
        const auto af = tic();
        {
            const size_t pn = E.ppm_pack_size(P), fn = r == 1 ? E.f2_ctx_size() : 0;
            if (pn + fn > ppc.xcap[r]) {   // grown on demand, kept for later prompts
                if (ppc.xb[r]) {
                    for (int c = 0; c < cards; ++c) sycl::ext::oneapi::experimental::release_from_device_copy(ppc.xb[r], qs[c]);
                    std::free(ppc.xb[r]);
                }
                ppc.xcap[r] = (pn + fn) + (pn + fn) / 4;
                ppc.xb[r] = pin2(ppc.xcap[r]);
            }
            E.ppm_pack(P, ppc.xb[r]);
            if (r == 1) E.f2_ctx_pack(ppc.xb[r] + pn);
            ppc.xn[r] = pn;
            if (r == 1) ppc.f2n = fn;
        }
        ppm_bar.arrive_and_wait();
        E.ppm_unpack(ppc.xb[1 - r], ppc.xn[1 - r], P);
        if (r == 0) E.f2_ctx_unpack(ppc.xb[1] + ppc.xn[1], ppc.f2n);
        ppm_bar.arrive_and_wait();
        return std::chrono::duration<double, std::milli>(tic() - af).count();
    };
    auto ppm_first_token = [&](int r) {
        Engine& E = *eng[r];
        const int h = E.config().hidden;
        if (!ppm_hrow) {   // both threads arrive here; card 0 allocates, the barrier publishes
            if (r == 0) ppm_hrow = reinterpret_cast<float*>(pin2(size_t(h) * sizeof(float)));
        }
        ppm_bar.arrive_and_wait();
        if (r == 1) E.copy_row_out(TAP3, ppm_last_rows[1] - 1, ppm_hrow);
        ppm_bar.arrive_and_wait();
        E.copy_row_in(ppm_hrow, N0, 0);
        return E.head_row();
    };
    auto ppm_prefill = [&](int r, const std::vector<int>& ids, int P, bool finish = true) {
        Engine& E = *eng[r];
        // a short first chunk starts card 1 sooner (it waits for card 0's first chunk); INK_PPM_FIRST rows (1024)
        // INK_PPM_EQUAL (default 1): n equal chunks.  The pipeline's time is about card 1's work (n chunks x the fixed
        // cost a + P x the row cost b) plus ONE chunk of the largest size (card 1 waits that long for card 0, whatever
        // the first chunk's size: a short first chunk only moves the wait to the next one).  n = max(the chunk count,
        // sqrt(P b / a)); MEASURED 12-01 a stage: a ~93 ms, b ~0.087 ms a row (b / a ~ 1 / 1070).
        // INK_PPM_EQUAL=0: the old plan (a short first chunk of INK_PPM_FIRST rows, then full chunks).
        static const bool equal = !(std::getenv("INK_PPM_EQUAL") && std::atoi(std::getenv("INK_PPM_EQUAL")) == 0);
        static const int first = std::getenv("INK_PPM_FIRST") ? std::atoi(std::getenv("INK_PPM_FIRST")) : 1024;
        std::vector<std::pair<int, int>> ch;
        int at = 0;
        if (equal) {
            // chunk sizes multiples of 256 rows but the last (MEASURED 12-01: 3,842-row chunks ran ~2x the per-chunk
            // growth of 4,096-row ones; a remainder path somewhere)
            const int n = std::max({1, (P + chunk - 1) / chunk, int(std::lround(std::sqrt(double(P) / 1070.0)))});
            const int c = std::min(chunk, (P / n + 255) / 256 * 256);
            // INK_PPM_ODDFIRST (default 1): the odd-sized chunk FIRST.  The time ends with "all of card 0's chunks +
            // card 1's last one": a full last chunk runs the oneDNN GEMMs (an odd one is ~25% slower a row) and the
            // smaller first chunk shortens card 1's wait (MEASURED 12-01 16K: [4096 x 3, 3617] -> [3617, 4096 x 3])
            static const bool odd_first = !(std::getenv("INK_PPM_ODDFIRST") && std::atoi(std::getenv("INK_PPM_ODDFIRST")) == 0);
            const int rest = P % c;
            if (odd_first && rest && P > c) {
                int first = rest, k0 = 0;
                if (rest < 1024) { first = (rest + c) / 2; k0 = 1; }   // a tiny remainder: two smaller first chunks
                ch.push_back({0, first}); at = first;
                if (k0) { ch.push_back({at, rest + c - first}); at += rest + c - first; }
                for (; at < P; at += c) ch.push_back({at, std::min(c, P - at)});
            } else {
                for (; at < P; at += c) ch.push_back({at, std::min(c, P - at)});
                if (ch.size() > 1 && ch.back().second <= 8) { ch[ch.size() - 2].second += ch.back().second; ch.pop_back(); }
            }
        } else {
            if (first > 8 && first < chunk && P > chunk) { ch.push_back({0, first}); at = first; }
            for (; at < P; at += chunk) ch.push_back({at, std::min(chunk, P - at)});
            if (ch.size() > 1 && ch.back().second <= 8) { ch[ch.size() - 2].second += ch.back().second; ch.pop_back(); }
        }
        const int reach = P - 2048;
        // INK_PPM_TIME=1: per card, host wall ms of compute (chunk + its sync), hand-over and waiting
        static const bool tm = std::getenv("INK_PPM_TIME") != nullptr;
        double t_run = 0, t_x = 0, t_wait = 0, t_fin = 0, t_ready0 = -1, t_got0 = -1;
        std::vector<double> t_ch;   // per chunk compute ms (INK_PPM_TIME)
        std::string t_ev;           // per chunk: card 0 "A/B ready" times, card 1 "start" times (ms from the loop start)
        auto tic = [] { return std::chrono::steady_clock::now(); };
        auto ms = [](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
        const auto t00 = tic();
        const long long t00ms = std::chrono::duration_cast<std::chrono::milliseconds>(t00.time_since_epoch()).count() % 100000;
        E.ppm_stage(true);
        if (r == 0) {
            for (size_t k = 0; k < ch.size(); ++k) {
                const int sidx = int(k % 2);
                const bool taps = ch[k].first + ch[k].second > reach;
                auto a = tic();
                // the slot (chunk k - 2's) must be free before the chunk starts: part A goes into it mid-chunk
                { std::unique_lock<std::mutex> l(ppc.mu); ppc.cv.wait(l, [&] { return !ppc.busy[sidx]; }); ppc.busy[sidx] = true; }
                t_wait += ms(a);
                E.ppm_xhost_ = ppc.slot[sidx];
                a = tic();
                E.ppm_chunk(ids.data() + ch[k].first, ch[k].second, taps);
                if (E.pa_nb_ >= 0) {   // part A: published once in host memory (card 1 fetches it while this chunk runs)
                    E.pa_ev_.wait();
                    if (tm) t_ev += " A" + std::to_string(int(ms(t00)));
                    { std::lock_guard<std::mutex> l(ppc.mu); ppc.readyA[sidx] = int(k); ppc.nbA[sidx] = E.pa_nb_; }
                    ppc.cv.notify_all();
                }
                if (tm) { E.sync_all(); t_ch.push_back(ms(a)); t_run += t_ch.back(); }
                a = tic();
                E.pp_export(ppc.slot[sidx], ch[k].second);
                t_x += ms(a);
                { std::lock_guard<std::mutex> l(ppc.mu); ppc.st[sidx] = E.pp_out_; ppc.ready[sidx] = int(k); }
                ppc.cv.notify_all();
                if (tm) t_ev += " B" + std::to_string(int(ms(t00)));
                g_tp_progress = now_ms();
            }
            E.ppm_xhost_ = nullptr;
        } else {
            // card 0 is usually a chunk ahead: chunk k + 1's rows are copied on the copy queue while chunk k runs; part
            // A (card 0's early export) as soon as it is in host memory, part B (the rest) when the chunk is done
            std::vector<sycl::event> fev[2];
            Engine::PPState sts[2];
            int fetched = -1, fetchedA = -1, nbAk[2] = {-1, -1};
            auto try_fetch = [&](size_t k, bool block) {
                const int sidx = int(k % 2);
                for (;;) {
                    bool doA = false, doB = false;
                    int nbA = -1;
                    {
                        std::unique_lock<std::mutex> l(ppc.mu);
                        auto avail = [&] { return (fetchedA < int(k) && ppc.readyA[sidx] == int(k)) || ppc.ready[sidx] == int(k); };
                        if (block) ppc.cv.wait(l, avail);
                        else if (!avail()) return;
                        if (fetchedA < int(k) && ppc.readyA[sidx] == int(k)) { doA = true; nbA = ppc.nbA[sidx]; }
                        if (ppc.ready[sidx] == int(k)) { doB = true; sts[sidx] = ppc.st[sidx]; }
                    }
                    if (doA) {
                        fev[sidx].clear();
                        fev[sidx].push_back(E.pp_fetch_rows(ppc.slot[sidx], ch[k].second, 1, 3 + nbA, sidx));
                        fetchedA = int(k); nbAk[sidx] = nbA;
                    }
                    if (doB) {
                        const int n = int(Engine::pp_rows(sts[sidx].next_bank, sts[sidx].taps).size());
                        if (fetchedA == int(k)) {
                            fev[sidx].push_back(E.pp_fetch_rows(ppc.slot[sidx], ch[k].second, 0, 1, sidx));
                            if (n > 3 + nbAk[sidx]) fev[sidx].push_back(E.pp_fetch_rows(ppc.slot[sidx], ch[k].second, 3 + nbAk[sidx], n, sidx));
                        } else {
                            fev[sidx].clear();
                            fev[sidx].push_back(E.pp_fetch(ppc.slot[sidx], ch[k].second, sts[sidx], sidx));
                        }
                        fetched = int(k);
                        return;
                    }
                    if (!block) return;   // part A issued; part B not done yet
                }
            };
            for (size_t k = 0; k < ch.size(); ++k) {
                const int sidx = int(k % 2);
                auto a = tic();
                if (fetched < int(k)) try_fetch(k, true);
                if (k == 0 && tm) t_ready0 = ms(t00);
                for (auto& fe : fev[sidx]) fe.wait();
                if (k == 0 && tm) t_got0 = ms(t00);
                t_wait += ms(a);
                { std::lock_guard<std::mutex> l(ppc.mu); ppc.ready[sidx] = -1; ppc.readyA[sidx] = -1; ppc.busy[sidx] = false; }
                ppc.cv.notify_all();
                a = tic();
                E.pp_unpack(ch[k].second, sts[sidx], sidx, fev[sidx]);
                if (k + 1 < ch.size()) try_fetch(k + 1, false);
                t_x += ms(a);
                a = tic();
                if (tm) t_ev += " S" + std::to_string(int(ms(t00)));
                E.ppm_chunk(ids.data() + ch[k].first, ch[k].second, sts[sidx].taps);
                if (k + 1 < ch.size() && fetched < int(k + 1)) try_fetch(k + 1, false);
                if (tm) { E.sync_all(); t_ch.push_back(ms(a)); t_run += t_ch.back(); }
                g_tp_progress = now_ms();
            }
        }
        E.ppm_stage(false);
        E.sync_all();
        const double t_loop = ms(t00);
        ppm_last_rows[r] = ch.back().second;
        if (finish) t_fin = ppm_finish(r, P);
        if (tm) {
            std::string cs;
            for (size_t k = 0; k < t_ch.size(); ++k) cs += (k ? " " : "") + std::to_string(ch[k].second) + ":" + std::to_string(int(t_ch[k]));
            std::printf("ppm card %d: %d ids, %zu chunks, start %lld, loop %.0f ms (compute %.0f, hand-over %.0f, wait %.0f; chunk 0 ready %.0f, fetched %.0f), kv hand-over %.0f ms; rows:ms %s; at%s\n",
                        r, P, ch.size(), t00ms, t_loop, t_run, t_x, t_wait, t_ready0, t_got0, t_fin, cs.c_str(), t_ev.c_str());
        }
        g_tp_progress = now_ms();
    };
    g_tp_progress = now_ms();
    std::thread([&] {   // a request that makes no progress for 120 s ends the process (idle waits do not count)
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (g_serve_busy && now_ms() - g_tp_progress.load() > 120000) {
                std::printf("WATCHDOG: request without progress for 120 s; card 0 stage %d, card 1 stage %d\n", g_tp_stage[0].load(), g_tp_stage[1].load());
                std::_Exit(3);
            }
        }
    }).detach();
    // one generation on rank r; rank 0 writes the replies to fd
    auto gen = [&](int r, const ServeReq& R, int fd) {
        Engine& E = *eng[r];
        const auto t0 = std::chrono::steady_clock::now();
        std::mt19937_64 rng(R.seed);
        Engine::Samp sp{R.temp, R.top_p, R.top_k};
        const bool sampled = R.temp > 0.f;
        E.reset();
        // ppm: every id but the last through the pipeline (a last short chunk of <= 8 rows goes to the TP pass with the
        // last id: the pipeline runs prompt rows only); the TP pass makes the first token's logits
        const int nids = int(R.ids.size());
        static const bool ppm_head = !(std::getenv("INK_PPM_HEAD") && std::atoi(std::getenv("INK_PPM_HEAD")) == 0) &&
                                     !(std::getenv("INK_PPM_ODDFIRST") && std::atoi(std::getenv("INK_PPM_ODDFIRST")) == 0) &&
                                     !(std::getenv("INK_PPM_EQUAL") && std::atoi(std::getenv("INK_PPM_EQUAL")) == 0);
        const bool head = ppm && nids > 2048 && ppm_head;
        int P = ppm && nids > 2048 ? (head ? nids : nids - 1) : 0;
        if (!head && P % chunk && P % chunk <= 8) P -= P % chunk;
        int t;
        double ppm_ms = 0;
        if (P > 0) {
            ppm_prefill(r, R.ids, P, !head);
            ppm_ms = ms_since(t0);
            t = head ? ppm_first_token(r) : E.prefill(R.ids, nullptr, size_t(P));
        } else t = E.prefill(R.ids);
        if (sampled) t = E.sample_last(sp, rng);
        const double pms = ms_since(t0);
        static const bool ppm_tm = std::getenv("INK_PPM_TIME") != nullptr;
        if (ppm_tm && r == 0) std::printf("request: %d ids, pipeline part %.1f ms, first token at %.1f ms\n", nids, ppm_ms, pms);
        g_tp_progress = now_ms();
        int ngen = 1, steps = 0;
        int hist[9] = {};   // decode steps by tokens produced (1..8)
        int rcnt[9] = {};   // decode steps by verify rows (2..8)
        double rms_[9] = {};   // host wall ms of those steps
        const char* reason = "length";
        auto emit = [&](const std::vector<int>& v) {
            if (r != 0 || v.empty()) return;
            std::string m = "TOK " + R.id + " " + std::to_string(v.size());
            for (int x : v) m += " " + std::to_string(x);
            m += "\n";
            write_all(fd, m);
        };
        emit({t});
        if (head) {   // the kv / drafter-context hand-over, after the first token went out
            const double fms = ppm_finish(r, P);
            if (ppm_tm && r == 0) std::printf("request: kv hand-over after the first token %.1f ms\n", fms);
        }
        const auto t1 = std::chrono::steady_clock::now();
        // COPY DRAFTS (2026-11-25): when the conversation's last INK_COPY_MIN tokens (opt-in, e.g. 8; default 0 = off) appeared before,
        // the up to 7 tokens that followed them are verified instead of the drafter's guesses, and the drafter is skipped
        // (edits and quotes repeat their context).  Both ranks hold the same history, so they pick the same drafts.
        // default 32 (MEASURED 12-01 two B70, urakozz's golden prompts continued: prose 322 -> 353 tok/s, code 234 -> 235;
        // at 4 / 8 / 16 code lost 3-6%: short matches displace better drafter guesses); 0 = off
        static const int copy_min = std::getenv("INK_COPY_MIN") ? std::atoi(std::getenv("INK_COPY_MIN")) : 32;
        std::vector<int> hv(R.ids.begin(), R.ids.end());
        hv.push_back(t);
        long copy_steps = 0, copy_kept = 0;
        auto lookup = [&](int* cp) -> int {
            const int n = int(hv.size());
            if (copy_min <= 0 || n < copy_min + 1) return 0;
            const int* tail = hv.data() + n - copy_min;
            const int lo = std::max(0, n - 65536);
            for (int j = n - copy_min - 1; j >= lo; --j) {     // the most recent earlier occurrence
                if (hv[size_t(j)] != tail[0] || !std::equal(tail, tail + copy_min, hv.data() + j)) continue;
                const int c = std::min(7, n - (j + copy_min));
                for (int k = 0; k < c; ++k) cp[k] = hv[size_t(j + copy_min + k)];
                return c;
            }
            return 0;
        };
        if (is_stop_tok(t)) reason = "stop";
        else for (int k = 0; ngen < R.max_new; ++k) {
            if (E.pos() + 8 > E.limit()) break;
            if (r == 0 && g_term && g_stop_step.load() == INT_MAX) g_stop_step = k + 1;   // rank 1 sees it before step k + 1
            if (k >= g_stop_step.load()) break;
            const auto ts0 = std::chrono::steady_clock::now();
            int cp[8];
            const int nc = lookup(cp);
            const bool use_copy = nc >= 2;
            if (use_copy && !sampled) for (int c = nc; c < 7; ++c) cp[c] = cp[nc - 1];
            const auto got = sampled ? E.mtp_step_s(t, sp, rng, use_copy ? cp : nullptr, nc)
                                     : E.mtp_step(t, use_copy ? cp : nullptr);
            if (use_copy) { ++copy_steps; copy_kept += long(got.size()) - 1; }
            hv.insert(hv.end(), got.begin(), got.end());
            const int vr = sampled ? E.last_rows() : 8;
            ++rcnt[vr];
            rms_[vr] += ms_since(ts0);
            ++steps;
            ++hist[std::min<size_t>(8, got.size())];
            g_tp_progress = now_ms();
            std::vector<int> em;
            bool stop = false;
            for (int v : got) {
                if (ngen >= R.max_new) break;
                em.push_back(v); ++ngen;
                if (is_stop_tok(v)) { stop = true; break; }
            }
            emit(em);
            if (stop) { reason = "stop"; break; }
            t = got.back();
        }
        if (r == 0) {
            char b[640];
            char b2[256];
            std::snprintf(b2, sizeof(b2), " %d,%d,%d,%d,%d,%d,%d %.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f", rcnt[2], rcnt[3], rcnt[4], rcnt[5], rcnt[6], rcnt[7], rcnt[8],
                          rms_[2], rms_[3], rms_[4], rms_[5], rms_[6], rms_[7], rms_[8]);
            std::snprintf(b, sizeof(b), " %s %zu %d %.1f %.1f %d %d,%d,%d,%d,%d,%d,%d,%d%s\n", reason, R.ids.size(), ngen, pms, ms_since(t1), steps,
                          hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8], b2);
            write_all(fd, "END " + R.id + b);
            if (copy_steps) std::fprintf(stderr, "copy drafts: %ld of %d steps, %.2f kept a step\n", copy_steps, steps,
                                         double(copy_kept) / double(copy_steps));
        }
    };
    // ---- several users (INK_USERS > 1): a request's prompt on its user (gen's prompt part), then the user's decode joins
    // the step of every live user; rank 0 plans, rank 1 runs the same plan
    auto admit_prompt = [&](int r, const ServeReq& R, int fd, std::mt19937_64& rng) -> int {
        Engine& E = *eng[r];
        Engine::Samp sp{R.temp, R.top_p, R.top_k};
        E.reset();
        const int nids = int(R.ids.size());
        static const bool ppm_head2 = !(std::getenv("INK_PPM_HEAD") && std::atoi(std::getenv("INK_PPM_HEAD")) == 0) &&
                                      !(std::getenv("INK_PPM_ODDFIRST") && std::atoi(std::getenv("INK_PPM_ODDFIRST")) == 0) &&
                                      !(std::getenv("INK_PPM_EQUAL") && std::atoi(std::getenv("INK_PPM_EQUAL")) == 0);
        const bool head = ppm && nids > 2048 && ppm_head2;
        int P = ppm && nids > 2048 ? (head ? nids : nids - 1) : 0;
        if (!head && P % chunk && P % chunk <= 8) P -= P % chunk;
        int t;
        if (P > 0) {
            ppm_prefill(r, R.ids, P, !head);
            t = head ? ppm_first_token(r) : E.prefill(R.ids, nullptr, size_t(P));
        } else t = E.prefill(R.ids);
        if (R.temp > 0.f) t = E.sample_last(sp, rng);
        if (r == 0 && fd >= 0) write_all(fd, "TOK " + R.id + " 1 " + std::to_string(t) + "\n");
        if (head) ppm_finish(r, P);
        g_tp_progress = now_ms();
        return t;
    };
    struct MPlan { int kind = 0; ServeReq R; int u = 0; std::vector<int> us, ts; };   // 0 quit, 1 admit, 2 greedy step, 3 sampled step
    MPlan plan;
    struct MUser {
        bool on = false, sampled = false;
        ServeReq R;
        int t = 0, ngen = 0, steps = 0;
        Engine::Samp sp{};
        std::mt19937_64 rng;
        double pms = 0;
        std::chrono::steady_clock::time_point t1;
    };
    std::vector<MUser> mu0(static_cast<size_t>(users)), mu1(static_cast<size_t>(users));   // each rank's users (rank 1: the sampling streams)
    auto mexec = [&](int r, std::vector<MUser>& mu, int fd) -> std::vector<std::vector<int>> {
        Engine& E = *eng[r];
        if (plan.kind == 1) {
            MUser& U = mu[size_t(plan.u)];
            U = MUser{};
            U.on = true; U.R = plan.R; U.sampled = plan.R.temp > 0.f;
            U.sp = Engine::Samp{plan.R.temp, plan.R.top_p, plan.R.top_k};
            U.rng.seed(plan.R.seed);
            E.use_user(plan.u);
            const auto t0 = std::chrono::steady_clock::now();
            U.t = admit_prompt(r, plan.R, fd, U.rng);
            U.pms = ms_since(t0);
            U.t1 = std::chrono::steady_clock::now();
            U.ngen = 1;
            return {};
        }
        if (plan.kind == 2) {
            std::vector<Engine::Samp> sps;
            std::vector<std::mt19937_64*> rgs;
            for (int u : plan.us) { sps.push_back(mu[size_t(u)].sp); rgs.push_back(&mu[size_t(u)].rng); }
            return E.mtp_step_multi(plan.us, plan.ts, plan.us.size() > 1 ? urows : 8, &sps, &rgs);
        }
        if (plan.kind == 3) {
            MUser& U = mu[size_t(plan.u)];
            E.use_user(plan.u);
            return {E.mtp_step_s(plan.ts[0], U.sp, U.rng, nullptr, 0)};
        }
        return {};
    };
    // warm-up (records the two-card segment graphs, loads the drafter)
    std::barrier<> go(cards);
    ServeReq shared;
    bool quit = false;
    auto warm = [&](int r) {
        g_tp_progress = now_ms();
        ServeReq w; w.id = "warm"; w.max_new = 40; w.temp = 0.7f; w.top_p = 0.95f; w.top_k = 20; w.seed = 1;
        for (int i = 0; i < 300; ++i) w.ids.push_back(1000 + (i * 7919) % 50000);
        g_serve_busy = true;
        gen(r, w, -1);
        w.temp = 0.f;
        gen(r, w, -1);
        {   // record every verify width once (two cards: one segment graph set per width)
            Engine& E = *eng[r];
            const int rf = E.rows_fix();
            const double tau = E.tau();
            w.temp = 0.7f; w.max_new = 12;
            for (int vr = 2; vr <= 8; ++vr) { E.set_rows_tau(vr, 0.0); gen(r, w, -1); }
            E.set_rows_tau(rf, tau);
        }
        if (users > 1) {   // several users: record the step graphs of 2..N users and of every rows bucket before serving
            Engine& E = *eng[r];
            std::vector<int> p(w.ids.begin(), w.ids.begin() + 64);
            for (int k = 2; k <= users; ++k) {
                std::vector<int> us, ts;
                for (int u = 0; u < k; ++u) { E.use_user(u); E.reset(); us.push_back(u); ts.push_back(E.prefill(p)); g_tp_progress = now_ms(); }
                E.mtp_step_multi(us, ts, urows);
                g_tp_progress = now_ms();
            }
            if (cards > 1) {   // the adaptive rows' totals (multiples of INK_MU_BUCKET_TP)
                static const int bk = std::getenv("INK_MU_BUCKET_TP") ? std::max(1, std::atoi(std::getenv("INK_MU_BUCKET_TP"))) : 4;
                std::vector<int> us;
                for (int u = 0; u < users; ++u) { E.use_user(u); E.reset(); us.push_back(u); E.prefill(p); g_tp_progress = now_ms(); }
                for (int R = bk; R <= 8 * users && R <= 64; R += bk) { E.record_rows(us, R); g_tp_progress = now_ms(); }
            }
            for (int u = users - 1; u >= 0; --u) { E.use_user(u); E.reset(); }
        }
        g_serve_busy = false;
    };
    std::thread rank1;
    if (cards > 1) {
        rank1 = std::thread([&] {
            try {
                warm(1);
                if (users > 1) {
                    for (;;) {
                        go.arrive_and_wait();   // a plan is in `plan`
                        if (plan.kind == 0) break;
                        mexec(1, mu1, -1);
                        go.arrive_and_wait();   // both done
                    }
                    return;
                }
                for (;;) {
                    go.arrive_and_wait();   // a request (or quit) is in `shared`
                    if (quit) break;
                    const ServeReq R = shared;
                    gen(1, R, -1);
                    go.arrive_and_wait();   // both done before rank 0 reads the next request
                }
            } catch (const std::exception& e) { std::printf("rank 1: %s\n", e.what()); std::_Exit(4); }
        });
    }
    warm(0);
    {   // the context the plan chose, for the HTTP front end (grimoire-inkling reads it before starting it)
        std::ofstream f(sock + ".ctx");
        f << ctx << "\n";
    }
    if (devs[0].has(sycl::aspect::ext_intel_free_memory)) {
        for (int r = 0; r < cards; ++r) {
            try {
                const double tot = double(devs[r].get_info<sycl::info::device::global_mem_size>()), fr = double(devs[r].get_info<sycl::ext::intel::info::device::free_memory>());
                std::printf("card %d after warm-up: %.2f GiB used of %.2f GiB\n", r, (tot - fr) / 1073741824.0, tot / 1073741824.0);
            } catch (...) {}
        }
    }
    // socket
    const int ls = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (ls < 0) throw std::runtime_error("socket");
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (sock.size() >= sizeof(a.sun_path)) throw std::runtime_error("socket path too long");
    std::strcpy(a.sun_path, sock.c_str());
    ::unlink(sock.c_str());
    if (::bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(ls, 4) != 0) throw std::runtime_error("bind/listen");
    ::chmod(sock.c_str(), 0666);
    std::printf("READY serve %s ctx %d chunk %d cards %d%s\n", sock.c_str(), ctx, chunk, cards,
                users > 1 ? (" users " + std::to_string(users)).c_str() : "");
    std::fflush(stdout);
    if (users > 1) {
        auto run_plan = [&](int fd) {
            if (cards > 1) go.arrive_and_wait();
            auto o = mexec(0, mu0, fd);
            if (cards > 1) go.arrive_and_wait();
            g_tp_progress = now_ms();
            return o;
        };
        auto finish = [&](MUser& U, const char* reason, int fd) {
            char b[256];
            std::snprintf(b, sizeof(b), " %s %zu %d %.1f %.1f %d\n", reason, U.R.ids.size(), U.ngen, U.pms, ms_since(U.t1), U.steps);
            write_all(fd, "END " + U.R.id + b);
            U.on = false;
        };
        // a user's new tokens: emitted up to its budget, stop token / budget / context end the request
        auto take = [&](int u, const std::vector<int>& got, int fd) {
            MUser& U = mu0[size_t(u)];
            ++U.steps;
            std::string m;
            int n = 0;
            bool stop = false;
            for (int v : got) {
                if (U.ngen >= U.R.max_new) break;
                m += " " + std::to_string(v); ++n; ++U.ngen;
                if (is_stop_tok(v)) { stop = true; break; }
            }
            if (n) write_all(fd, "TOK " + U.R.id + " " + std::to_string(n) + m + "\n");
            if (!got.empty()) U.t = got.back();
            if (stop) finish(U, "stop", fd);
            else if (U.ngen >= U.R.max_new) finish(U, "length", fd);
        };
        while (!quit) {
            if (g_term) break;
            const int fd = ::accept(ls, nullptr, nullptr);
            if (fd < 0) continue;
            std::mutex qm;
            std::deque<ServeReq> pend;
            std::atomic<bool> closed{false}, want_quit{false};
            std::thread rd([&] {   // requests in (the front end sends several on this connection); errors answered here
                std::string buf;
                char tmp[65536];
                for (;;) {
                    size_t nl;
                    while ((nl = buf.find('\n')) == std::string::npos) {
                        const ssize_t n = ::read(fd, tmp, sizeof(tmp));
                        if (n <= 0) { closed = true; return; }
                        buf.append(tmp, size_t(n));
                    }
                    const std::string line = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    std::istringstream ss(line);
                    std::string cmd;
                    ss >> cmd;
                    if (cmd == "QUIT") { want_quit = true; closed = true; return; }
                    if (cmd != "GEN") continue;
                    ServeReq R;
                    int n = 0;
                    ss >> R.id >> R.max_new >> R.temp >> R.top_p >> R.top_k >> R.seed >> n;
                    R.ids.resize(size_t(std::max(0, n)));
                    for (int i = 0; i < n; ++i) ss >> R.ids[size_t(i)];
                    bool bad = !ss || n <= 0;
                    for (int v : R.ids) if (v < 0 || v >= eng[0]->config().vocab) bad = true;
                    if (bad) { write_all(fd, "ERR " + R.id + " bad request\n"); continue; }
                    if (n + 8 + 1 > ctx) {
                        write_all(fd, "ERR " + R.id + " This model's maximum context length is " + std::to_string(ctx) + " tokens; the prompt has " + std::to_string(n) + "\n");
                        continue;
                    }
                    R.max_new = std::max(1, std::min(R.max_new, ctx - n - 8));
                    std::lock_guard<std::mutex> lk(qm);
                    pend.push_back(std::move(R));
                }
            });
            for (;;) {
                if (g_term) { quit = true; break; }
                if (closed) break;   // the front end went away: its requests end with it
                bool any = false;
                for (auto& U : mu0) any = any || U.on;
                ServeReq R;
                bool got_req = false;
                int fu = -1;
                for (int u = 0; u < users; ++u) if (!mu0[size_t(u)].on) { fu = u; break; }
                if (fu >= 0) {
                    std::lock_guard<std::mutex> lk(qm);
                    if (!pend.empty()) { R = std::move(pend.front()); pend.pop_front(); got_req = true; }
                }
                if (got_req) {   // the prompt; the others' decode waits for it
                    g_serve_busy = true;
                    plan = MPlan{1, R, fu, {}, {}};
                    run_plan(fd);
                    MUser& U = mu0[size_t(fu)];
                    if (is_stop_tok(U.t)) finish(U, "stop", fd);
                    else if (U.ngen >= U.R.max_new) finish(U, "length", fd);
                    continue;
                }
                if (!any) {
                    g_serve_busy = false;
                    if (closed) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                    continue;
                }
                std::vector<int> us, ts;
                for (int u = 0; u < users; ++u) {
                    MUser& U = mu0[size_t(u)];
                    if (!U.on) continue;
                    if (eng[0]->user_pos(u) + 8 > eng[0]->limit()) { finish(U, "length", fd); continue; }
                    us.push_back(u); ts.push_back(U.t);   // greedy and sampled users in one step
                }
                if (!us.empty()) {
                    plan = MPlan{2, ServeReq{}, 0, us, ts};
                    const auto o = run_plan(fd);
                    for (size_t i = 0; i < us.size(); ++i) take(us[i], o[i], fd);
                }

            }
            ::shutdown(fd, SHUT_RDWR);
            rd.join();
            ::close(fd);
            for (auto& U : mu0) U.on = false;
            if (want_quit) quit = true;
        }
        if (cards > 1) { plan = MPlan{}; go.arrive_and_wait(); rank1.join(); }
        ::close(ls);
        ::unlink(sock.c_str());
        std::printf("serve: quit\n");
        return 0;
    }
    while (!quit) {
        if (g_term) { quit = true; break; }
        const int fd = ::accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        std::string buf;
        char tmp[65536];
        for (;;) {
            size_t nl;
            while ((nl = buf.find('\n')) == std::string::npos) {
                const ssize_t n = ::read(fd, tmp, sizeof(tmp));
                if (n <= 0) break;
                buf.append(tmp, size_t(n));
            }
            if (g_term) { quit = true; break; }
            if (nl == std::string::npos) break;   // client gone
            const std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            std::istringstream ss(line);
            std::string cmd;
            ss >> cmd;
            if (cmd == "QUIT") { quit = true; break; }
            if (cmd != "GEN") { write_all(fd, "ERR - unknown command\n"); continue; }
            ServeReq R;
            int n = 0;
            ss >> R.id >> R.max_new >> R.temp >> R.top_p >> R.top_k >> R.seed >> n;
            R.ids.resize(size_t(std::max(0, n)));
            for (int i = 0; i < n; ++i) ss >> R.ids[size_t(i)];
            if (!ss || n <= 0) { write_all(fd, "ERR " + R.id + " bad request\n"); continue; }
            for (int v : R.ids) if (v < 0 || v >= eng[0]->config().vocab) { n = -1; break; }
            if (n < 0) { write_all(fd, "ERR " + R.id + " token id out of range\n"); continue; }
            if (n + 8 + 1 > ctx) {
                write_all(fd, "ERR " + R.id + " This model's maximum context length is " + std::to_string(ctx) + " tokens; the prompt has " + std::to_string(n) + "\n");
                continue;
            }
            R.max_new = std::max(1, std::min(R.max_new, ctx - n - 8));
            g_serve_busy = true;
            g_tp_progress = now_ms();
            if (cards > 1) { shared = R; go.arrive_and_wait(); }
            gen(0, R, fd);
            if (cards > 1) go.arrive_and_wait();
            g_serve_busy = false;
            if (g_term) { quit = true; break; }
        }
        ::close(fd);
    }
    if (cards > 1) { go.arrive_and_wait(); rank1.join(); }
    ::close(ls);
    ::unlink(sock.c_str());
    std::printf("serve: quit\n");
    return 0;
}

}  // namespace ink

int main(int argc, char** argv) try {
    using namespace ink;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 6) {
        std::fprintf(stderr, "usage: inkling2_gpu MODEL_DIR check IDS CONTEXT NEW_TOKENS [REF_LOGITS|-] [CHUNK]\n"
                             "       inkling2_gpu MODEL_DIR bench IDS CONTEXT PP_LIST TG [CHUNK]\n");
        return 2;
    }
    const std::string mode = argv[2];
    if (mode == "serve") return serve_main(argc, argv);
    const auto ids = read_ids(argv[3]);
    const int ctx = std::atoi(argv[4]);
    const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devs.size() != 1 && mode != "tp" && mode != "tpmtp" && mode != "tpmulti" && mode != "pp" && mode != "epmulti") throw std::runtime_error("expected exactly one visible GPU (set ONEAPI_DEVICE_SELECTOR)");
    sycl::queue q(devs[0], sycl::property_list{sycl::property::queue::in_order()});
    std::printf("%s\n", devs[0].get_info<sycl::info::device::name>().c_str());
    if (mode == "check") {
        const int gen = std::atoi(argv[5]);
        const int chunk = argc > 7 ? std::atoi(argv[7]) : 512;
        Engine eng(q, argv[1], ctx, chunk);
        if (const char* g = std::getenv("INK_GRAPH")) eng.use_graph = std::atoi(g) != 0;
        auto compare = [&](const std::vector<float>& logits, int next, const char* what) {
            if (argc < 7 || std::string(argv[6]) == "-") return;
            std::ifstream rf(argv[6], std::ios::binary);
            std::vector<float> ref(logits.size());
            if (!rf.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float))) throw std::runtime_error("cannot read reference logits");
            double maxd = 0, sumd = 0;
            int ra = 0;
            for (size_t k = 0; k < ref.size(); ++k) { const double d = std::fabs(double(ref[k]) - logits[k]); maxd = std::max(maxd, d); sumd += d; if (ref[k] > ref[ra]) ra = int(k); }
            std::printf("%s vs CPU reference: argmax ref %d gpu %d, max |dlogit| %.4f, mean %.5f\n", what, ra, next, maxd, sumd / ref.size());
        };
        // A: prompt token by token (decode graph), B: prompt as batched chunks
        std::vector<float> la, lb;
        int na = -1;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); ++i) na = eng.step(ids[i], i + 1 == ids.size() ? &la : nullptr);
        std::printf("A token-by-token: %zu tokens %.1f ms next=%d\n", ids.size(), ms_since(t0), na);
        compare(la, na, "A");
        std::vector<int> ga;
        for (int g = 0, nx = na; g < gen; ++g) { ga.push_back(nx); if (g + 1 < gen) nx = eng.step(nx); }
        eng.reset();
        t0 = std::chrono::steady_clock::now();
        const int nb = eng.prefill(ids, &lb);
        std::printf("B batched (chunk %d): %zu tokens %.1f ms next=%d\n", chunk, ids.size(), ms_since(t0), nb);
        compare(lb, nb, "B");
        double maxd = 0;
        for (size_t k = 0; k < la.size(); ++k) maxd = std::max(maxd, double(std::fabs(la[k] - lb[k])));
        std::printf("A vs B last-row logits max |d| %.4f\n", maxd);
        std::vector<int> gb;
        for (int g = 0, nx = nb; g < gen; ++g) { gb.push_back(nx); if (g + 1 < gen) nx = eng.step(nx); }
        int same = 0;
        while (same < gen && ga[same] == gb[same]) ++same;
        std::printf("greedy continuation: A and B agree on the first %d of %d tokens\nA=", same, gen);
        for (int g = 0; g < gen; ++g) std::printf(g ? ",%d" : "%d", ga[g]);
        std::printf("\nB=");
        for (int g = 0; g < gen; ++g) std::printf(g ? ",%d" : "%d", gb[g]);
        std::printf("\n");
        return 0;
    }
    if (mode == "bench") {
        std::vector<int> pps;
        {
            std::stringstream ss(argv[5]);
            std::string t;
            while (std::getline(ss, t, ',')) pps.push_back(std::atoi(t.c_str()));
        }
        const int tg = argc > 6 ? std::atoi(argv[6]) : 128;
        const int chunk = argc > 7 ? std::atoi(argv[7]) : 2048;
        Engine eng(q, argv[1], ctx, chunk);
        {   // warm-up: graph capture, GEMM kernels (one full chunk: oneDNN's kernels for M = chunk), expert path
            std::vector<int> w(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(std::min(chunk, 256))));
            int nx = eng.prefill(w);
            for (int i = 0; i < 4; ++i) nx = eng.step(nx);
            eng.reset();
            if (ids.size() >= size_t(chunk) && chunk + 8 <= ctx) {
                std::vector<int> fc(ids.begin(), ids.begin() + chunk);
                eng.prefill(fc);
                eng.reset();
            }
        }
        std::printf("| test | tokens | time (ms) | tok/s |\n|---|---|---|---|\n");
        for (int pp : pps) {
            if (size_t(pp) > ids.size() || pp + tg > ctx) { std::printf("| pp%d | skipped (ids %zu, ctx %d) |\n", pp, ids.size(), ctx); continue; }
            eng.reset();
            std::vector<int> p(ids.begin(), ids.begin() + pp);
            auto t0 = std::chrono::steady_clock::now();
            int nx = eng.prefill(p);
            const double pms = ms_since(t0);
            t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < tg; ++g) nx = eng.step(nx);
            const double tms = ms_since(t0);
            std::printf("| pp%d | %d | %.1f | %.1f |\n| tg%d @ %d | %d | %.1f | %.1f |\n", pp, pp, pms, 1000.0 * pp / pms, tg, pp, tg, tms, 1000.0 * tg / tms);
            if (std::getenv("INK_SECT")) {
                static const char* nm[8] = {"pre-attn mix/norm/Wp", "q/k/v prep", "attention", "Wo+residual+mix+norm", "router+gates", "experts", "post", "embed"};
                for (int k = 0; k < 8; ++k) { std::printf("  sect %-22s %8.1f ms\n", nm[k], eng.sect_ms_[k]); eng.sect_ms_[k] = 0; }
            }
            std::fflush(stdout);
        }
        return 0;
    }
    if (mode == "umulti") {
        // inkling2_gpu MODEL umulti IDS CTX PP N [ROWS] [USERS]: USERS (2) users on one card, prompts = the first PP,
        // PP * 2 / 3, PP / 2, ... tokens of IDS; greedy with DFlash2, at most ROWS (4) verify rows a user: each user
        // alone, then all users in one verify pass a step -- the token sequences must match
        const int pp = std::atoi(argv[5]);
        const int n = argc > 6 ? std::atoi(argv[6]) : 128;
        const int rows = argc > 7 ? std::atoi(argv[7]) : 4;
        const int nus = argc > 8 ? std::atoi(argv[8]) : 2;
        Engine eng(q, argv[1], ctx, 2048);
        eng.load_drafter(argv[1]);
        eng.add_users(nus);
        std::vector<std::vector<int>> prm(static_cast<size_t>(nus));
        for (int u = 0; u < nus; ++u) {
            const int len = std::max(16, pp * (3 - (u % 3)) / 3);
            prm[size_t(u)].assign(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(len)));
        }
        auto run = [&](bool together) {
            std::vector<std::vector<int>> got(static_cast<size_t>(nus));
            for (int u = 0; u < nus; ++u) { eng.use_user(u); eng.reset(); got[size_t(u)] = {eng.prefill(prm[size_t(u)])}; }
            eng.sync_all();
            int steps = 0;
            const auto t0 = std::chrono::steady_clock::now();
            if (together) {
                for (;;) {
                    std::vector<int> us, ts;
                    for (int u = 0; u < nus; ++u) if (int(got[size_t(u)].size()) < n) { us.push_back(u); ts.push_back(got[size_t(u)].back()); }
                    if (us.empty()) break;
                    const auto o = eng.mtp_step_multi(us, ts, rows);
                    for (size_t i = 0; i < us.size(); ++i) got[size_t(us[i])].insert(got[size_t(us[i])].end(), o[i].begin(), o[i].end());
                    ++steps;
                }
            } else {
                for (int u = 0; u < nus; ++u)
                    while (int(got[size_t(u)].size()) < n) {
                        const auto o = eng.mtp_step_multi({u}, {got[size_t(u)].back()}, rows)[0];
                        got[size_t(u)].insert(got[size_t(u)].end(), o.begin(), o.end());
                        ++steps;
                    }
            }
            eng.sync_all();
            const double ms = ms_since(t0);
            long toks = 0;
            for (auto& g : got) { g.resize(size_t(n)); toks += long(g.size()) - 1; }
            std::printf("%s: %d users, %d steps, %.1f ms -> %.1f tok/s in all\n", together ? "together" : "alone   ", nus, steps, ms, 1000.0 * double(toks) / ms);
            return got;
        };
        run(true);   // warm-up
        const auto solo = run(false);
        const auto tog = run(true);
        bool ok = true;
        for (int u = 0; u < nus; ++u) {
            int same = 0;
            while (same < n && solo[size_t(u)][size_t(same)] == tog[size_t(u)][size_t(same)]) ++same;
            std::printf("user %d (prompt %zu): %d of %d tokens the same alone and together\n", u, prm[size_t(u)].size(), same, n);
            if (same < n) ok = false;
        }
        std::printf(ok ? "MULTI_OK\n" : "MULTI_DIFFERENT\n");
        return ok ? 0 : 2;
    }
    if (mode == "epmulti") {
        // inkling2_gpu MODEL epmulti IDS CTX PP N [USERS]: the EP pair on two cards (every weight on each), USERS (4)
        // users, user u on card u % 2; prompts as umulti; greedy DFlash2.  Each user alone (the other card running its
        // expert half), then all users together -- the token sequences must match (expert-id parity split)
        if (devs.size() < 2) throw std::runtime_error("epmulti: two GPUs");
        const int pp = std::atoi(argv[5]);
        const int n = argc > 6 ? std::atoi(argv[6]) : 128;
        const int nus = argc > 7 ? std::atoi(argv[7]) : 4;
        sycl::queue q1(devs[1], sycl::property_list{sycl::property::queue::in_order()});
        TPX tpx;
        std::unique_ptr<Engine> eng[2];
        eng[0] = std::make_unique<Engine>(q, argv[1], ctx, 2048);
        eng[1] = std::make_unique<Engine>(q1, argv[1], ctx, 2048);
        for (int r = 0; r < 2; ++r) {
            eng[r]->load_drafter(argv[1]);
            const int nu_r = (nus + 1 - r) / 2;
            eng[r]->add_users(std::max(1, nu_r));
            eng[r]->ep_attach(r, &tpx);
        }
        std::vector<std::vector<int>> prm(static_cast<size_t>(nus));
        for (int u = 0; u < nus; ++u) {
            const int len = std::max(16, pp * (3 - (u % 3)) / 3);
            prm[size_t(u)].assign(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(len)));
        }
        struct EPlan { std::vector<int> us[2], ts[2]; bool quit = false; };
        EPlan plan;
        std::vector<std::vector<int>> outs[2];
        std::barrier<> go(3);
        auto worker = [&](int r) {
            try {
                for (;;) {
                    go.arrive_and_wait();
                    if (plan.quit) return;
                    if (plan.us[r].empty()) { eng[r]->ep_idle(); outs[r].clear(); }
                    else outs[r] = eng[r]->mtp_step_multi(plan.us[r], plan.ts[r], 8);
                    go.arrive_and_wait();
                }
            } catch (const std::exception& e) { std::printf("card %d: %s\n", r, e.what()); std::fflush(stdout); std::_Exit(4); }
        };
        std::thread w0(worker, 0), w1(worker, 1);
        auto run = [&](bool together) {
            std::vector<std::vector<int>> got(static_cast<size_t>(nus));
            for (int u = 0; u < nus; ++u) {
                Engine& E = *eng[u % 2];
                E.use_user(u / 2); E.reset();
                got[size_t(u)] = {E.prefill(prm[size_t(u)])};
            }
            for (auto& e : eng) e->sync_all();
            int steps = 0;
            const auto t0 = std::chrono::steady_clock::now();
            auto step = [&](const std::vector<int>& users) {
                for (int c = 0; c < 2; ++c) { plan.us[c].clear(); plan.ts[c].clear(); }
                for (int u : users) { plan.us[u % 2].push_back(u / 2); plan.ts[u % 2].push_back(got[size_t(u)].back()); }
                go.arrive_and_wait();   // the plan out
                go.arrive_and_wait();   // both cards done
                for (int c = 0; c < 2; ++c) {
                    size_t i = 0;
                    for (int u : users) if (u % 2 == c) { auto& o = outs[c][i++]; got[size_t(u)].insert(got[size_t(u)].end(), o.begin(), o.end()); }
                }
                ++steps;
            };
            if (together) {
                for (;;) {
                    std::vector<int> us;
                    for (int u = 0; u < nus; ++u) if (int(got[size_t(u)].size()) < n) us.push_back(u);
                    if (us.empty()) break;
                    step(us);
                }
            } else {
                for (int u = 0; u < nus; ++u)
                    while (int(got[size_t(u)].size()) < n) step({u});
            }
            for (auto& e : eng) e->sync_all();
            const double ms = ms_since(t0);
            long toks = 0;
            for (auto& g : got) { g.resize(size_t(n)); toks += long(g.size()) - 1; }
            std::printf("%s: %d users, %d steps, %.1f ms -> %.1f tok/s in all\n", together ? "together" : "alone   ", nus, steps, ms, 1000.0 * double(toks) / ms);
            std::fflush(stdout);
            return got;
        };
        run(true);   // warm-up
        const auto solo = run(false);
        const auto tog = run(true);
        plan.quit = true;
        go.arrive_and_wait();
        w0.join(); w1.join();
        bool ok = true;
        for (int u = 0; u < nus; ++u) {
            int same = 0;
            while (same < n && solo[size_t(u)][size_t(same)] == tog[size_t(u)][size_t(same)]) ++same;
            std::printf("user %d (card %d, prompt %zu): %d of %d tokens the same alone and together\n", u, u % 2, prm[size_t(u)].size(), same, n);
            if (same < n) ok = false;
        }
        for (int r = 0; r < 2; ++r) if (tpx.ferr[r] && tpx.ferr[r][0]) { std::printf("EP wait timeouts on card %d\n", r); ok = false; }
        std::printf(ok ? "EP_OK\n" : "EP_DIFFERENT\n");
        return ok ? 0 : 2;
    }
    if (mode == "mtp") {
        // inkling2_gpu MODEL mtp IDS CTX PP N [CHUNK]: plain greedy vs DSpark MTP after a PP-token prompt
        const int pp = std::atoi(argv[5]);
        const int n = argc > 6 ? std::atoi(argv[6]) : 128;
        const int chunk = argc > 7 ? std::atoi(argv[7]) : 2048;
        Engine eng(q, argv[1], ctx, chunk);
        eng.load_drafter(argv[1]);
        std::vector<int> p(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(pp)));
        // plain greedy (INK_MTP_ONLY=1: skipped, for profiles of the speculative steps alone)
        static const bool mtp_only = std::getenv("INK_MTP_ONLY") != nullptr;
        int nx = eng.prefill(p);
        std::vector<int> plain{nx};
        auto t0 = std::chrono::steady_clock::now();
        for (int g = 1; g < n && !mtp_only; ++g) { nx = eng.step(nx); plain.push_back(nx); }
        const double tp = ms_since(t0);
        // MTP
        eng.reset();
        nx = eng.prefill(p);
        std::vector<int> spec{nx};
        int steps = 0;
        t0 = std::chrono::steady_clock::now();
        while (int(spec.size()) < n) {
            const auto got = eng.mtp_step(spec.back());
            spec.insert(spec.end(), got.begin(), got.end());
            ++steps;
        }
        const double ts = ms_since(t0);
        spec.resize(n);
        if (mtp_only) {
            std::printf("MTP (DSpark block 8): %.1f tok/s, %d steps, %.2f tokens/step, %.1f ms/step\n", 1000.0 * (n - 1) / ts, steps,
                        double(n - 1) / steps, ts / steps);
            return 0;
        }
        int same = 0;
        while (same < n && plain[same] == spec[same]) ++same;
        std::printf("prompt %d tokens, %d new tokens\n", int(p.size()), n);
        std::printf("plain head:"); for (int g = 0; g < std::min(n, 20); ++g) std::printf(" %d", plain[g]);
        std::printf("\nmtp head:  "); for (int g = 0; g < std::min(n, 20); ++g) std::printf(" %d", spec[g]);
        std::printf("\n");
        std::printf("plain greedy: %.1f tok/s\n", 1000.0 * (n - 1) / tp);
        std::printf("MTP (DSpark block 8): %.1f tok/s, %d steps, %.2f tokens/step, %.1f ms/step\n", 1000.0 * (n - 1) / ts, steps,
                    double(n - 1) / steps, ts / steps);
        std::printf("MTP output equals plain greedy for the first %d of %d tokens\n", same, n);
        // verify / rollback alone: drafts forced to the plain continuation, then to wrong tokens
        for (int mode2 = 0; mode2 < 2; ++mode2) {
            eng.reset();
            nx = eng.prefill(p);
            std::vector<int> f{nx};
            int st2 = 0;
            while (int(f.size()) < n) {
                int dr[7];
                for (int k = 0; k < 7; ++k) {
                    const size_t at = f.size() + k;
                    dr[k] = mode2 == 0 ? (at < plain.size() ? plain[at] : 0) : 0;
                }
                const auto got = eng.mtp_step(f.back(), dr);
                f.insert(f.end(), got.begin(), got.end());
                ++st2;
            }
            f.resize(n);
            int sm = 0;
            while (sm < n && plain[sm] == f[sm]) ++sm;
            std::printf("forced %s drafts: %d steps, output equals plain for the first %d of %d tokens\n", mode2 == 0 ? "correct" : "wrong", st2, sm, n);
        }
        if (same < n) {
            std::printf("plain:"); for (int g = std::max(0, same - 3); g < std::min(n, same + 8); ++g) std::printf(" %d", plain[g]);
            std::printf("\nmtp:  "); for (int g = std::max(0, same - 3); g < std::min(n, same + 8); ++g) std::printf(" %d", spec[g]);
            std::printf("\n");
        }
        return 0;
    }
    if (mode == "pp") {
        // inkling2_gpu MODEL pp IDS CTX PP_LIST TG [CHUNK]: two cards as a two-stage pipeline (each holds the full
        // weights; card 0 runs the first half of the visits, card 1 the rest).  Prompt chunks overlap across the
        // cards; decoding passes each token through both stages.  First line: greedy check on the first prompt.
        std::vector<int> pps;
        { std::stringstream ss(argv[5]); std::string t; while (std::getline(ss, t, ',')) pps.push_back(std::atoi(t.c_str())); }
        const int tg = argc > 6 ? std::atoi(argv[6]) : 128;
        const int chunk = argc > 7 ? std::atoi(argv[7]) : 2048;
        if (devs.size() != 2) throw std::runtime_error("pp: expected two GPUs");
        sycl::context c0(devs[0]), c1(devs[1]);
        sycl::queue q0(c0, devs[0], sycl::property_list{sycl::property::queue::in_order()});
        sycl::queue q1(c1, devs[1], sycl::property_list{sycl::property::queue::in_order()});
        Engine E0(q0, argv[1], ctx, chunk), E1(q1, argv[1], ctx, chunk);
        // MEASURED 11-24 (image v1.10.11, chunk 4096): split 22 / 23 / 24 / 25 / 26 -> pp32768 4,960 / 5,089 / 5,436 /
        // 5,557 / 5,458 tok/s (stage 1 also runs the output head): one visit more on card 0
        const int S = std::getenv("INK_PP_SPLIT") ? std::atoi(std::getenv("INK_PP_SPLIT")) : E0.n_visits() / 2 + 1;
        E0.set_visits(0, S);
        E1.set_visits(S, -1);
        const int maxr = 3 + kMaxBankRows;
        E0.pp_alloc(maxr); E1.pp_alloc(maxr);
        const size_t slot_el = size_t(maxr) * chunk * 2304;
        uint16_t* slot[2] = {sycl::malloc_host<uint16_t>(slot_el, q0), sycl::malloc_host<uint16_t>(slot_el, q0)};
        if (!slot[0] || !slot[1]) throw std::runtime_error("pp: pinned slots");
        std::printf("pipeline: card 0 visits [0,%d), card 1 [%d,%d), chunk %d\n", S, S, E0.n_visits(), chunk);
        // one prompt through the pipeline, chunks overlapped (two host slots)
        auto prefill2 = [&](const std::vector<int>& p) -> int {
            const int n = int(p.size());
            std::vector<std::pair<int, int>> ch;
            for (int at = 0; at < n; at += chunk) ch.push_back({at, std::min(chunk, n - at)});
            std::mutex mu; std::condition_variable cv;
            int ready[2] = {-1, -1}; bool busy[2] = {false, false};
            Engine::PPState st[2];
            int out = -1;
            std::exception_ptr err;
            std::thread t1([&] {
                try {
                    for (size_t k = 0; k < ch.size(); ++k) {
                        const int sidx = int(k % 2);
                        { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return ready[sidx] == int(k); }); }
                        E1.pp_import(slot[sidx], ch[k].second, st[sidx]);
                        E1.sync_all();
                        { std::lock_guard<std::mutex> l(mu); ready[sidx] = -1; busy[sidx] = false; }
                        cv.notify_all();
                        out = E1.pp_run(p.data() + ch[k].first, ch[k].second);
                    }
                } catch (...) { err = std::current_exception(); std::lock_guard<std::mutex> l(mu); cv.notify_all(); }
            });
            for (size_t k = 0; k < ch.size(); ++k) {
                const int sidx = int(k % 2);
                E0.pp_run(p.data() + ch[k].first, ch[k].second);
                { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !busy[sidx] || err; }); }
                if (err) break;
                E0.pp_export(slot[sidx], ch[k].second);
                { std::lock_guard<std::mutex> l(mu); st[sidx] = E0.pp_out_; busy[sidx] = true; ready[sidx] = int(k); }
                cv.notify_all();
            }
            t1.join();
            if (err) std::rethrow_exception(err);
            return out;
        };
        auto step2 = [&](int tok) -> int {
            E0.pp_run(&tok, 1);
            E0.pp_export(slot[0], 1);
            E1.pp_import(slot[0], 1, E0.pp_out_);
            return E1.pp_run(&tok, 1);
        };
        auto reset2 = [&] { E0.reset(); E1.reset(); };
        {   // warm-up + greedy check (compare with a one-card run of the same prompt)
            std::vector<int> w(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 64));
            int nx = prefill2(w);
            std::printf("two-stage greedy after %zu prompt tokens:", w.size());
            std::printf(" %d", nx);
            for (int g = 1; g < 16; ++g) { nx = step2(nx); std::printf(" %d", nx); }
            std::printf("\n");
            reset2();
            if (ids.size() >= size_t(chunk) && chunk + 8 <= ctx) { std::vector<int> fc(ids.begin(), ids.begin() + chunk); prefill2(fc); reset2(); }
        }
        std::printf("| test | tokens | time (ms) | tok/s |\n|---|---|---|---|\n");
        for (int pp : pps) {
            if (size_t(pp) > ids.size() || pp + tg > ctx) continue;
            reset2();
            std::vector<int> p(ids.begin(), ids.begin() + pp);
            E0.sync_all(); E1.sync_all();
            auto t0 = std::chrono::steady_clock::now();
            int nx = prefill2(p);
            const double pms = ms_since(t0);
            t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < tg; ++g) nx = step2(nx);
            const double tms = ms_since(t0);
            std::printf("| pp%d | %d | %.1f | %.1f |\n| tg%d @ %d | %d | %.1f | %.1f |\n", pp, pp, pms, 1000.0 * pp / pms, tg, pp, tg, tms, 1000.0 * tg / tms);
        }
        sycl::free(slot[0], q0); sycl::free(slot[1], q0);
        return 0;
    }
    if (mode == "tp" || mode == "tpmtp" || mode == "tpmulti") {
        // tpmtp: inkling2_gpu MODEL tpmtp IDS CTX PP N [CHUNK]: two cards, plain greedy vs DSpark MTP
        // inkling2_gpu MODEL tp IDS CTX PP_LIST TG [CHUNK]: two cards (both visible), greedy check of the first prompt + bench
        std::vector<int> pps;
        { std::stringstream ss(argv[5]); std::string t; while (std::getline(ss, t, ',')) pps.push_back(std::atoi(t.c_str())); }
        const int tg = argc > 6 ? std::atoi(argv[6]) : 128;
        const int chunk = argc > 7 ? std::atoi(argv[7]) : 2048;
        if (devs.size() != 2) throw std::runtime_error("tp: expected two GPUs");
        // one context per card unless INK_TPCTX=shared: no object of one device is ever used by the other's queue
        const bool shared = std::getenv("INK_TPCTX") && std::string(std::getenv("INK_TPCTX")) == "shared";
        std::printf("two cards, %s contexts\n", shared ? "one shared" : "separate");
        sycl::context cs(devs), c0(devs[0]), c1(devs[1]);
        // INK_DEVX=1: device mailboxes in pinned host memory of the two-card context; each card's queue in its own SYCL
        // context over that same native Level Zero context (Xenithium rt/fabric.cpp), so both kernels can touch the boxes
        const bool devx = std::getenv("INK_DEVX") && std::atoi(std::getenv("INK_DEVX")) == 1;
        auto per_card = [&](int r) {
            if (!devx) return r == 0 ? c0 : c1;
            const auto nat = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(cs);
            return sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::context>{nat, {devs[r]}, sycl::ext::oneapi::level_zero::ownership::keep});
        };
        sycl::context k0 = per_card(0), k1 = per_card(1);
        sycl::queue q0(shared ? cs : k0, devs[0], sycl::property_list{sycl::property::queue::in_order()});
        sycl::queue q1(shared ? cs : k1, devs[1], sycl::property_list{sycl::property::queue::in_order()});
        TPX tpx;
        if (devx) {
            for (int r = 0; r < 2; ++r) {
                tpx.box[r] = sycl::malloc_host<uint32_t>(2 * TPX::kBoxWords, cs);
                if (!tpx.box[r]) throw std::runtime_error("mailbox");
                std::fill(tpx.box[r], tpx.box[r] + 2 * TPX::kBoxWords, kEmpty);
            }
            tpx.err = sycl::malloc_host<uint32_t>(2, cs);
            tpx.err[0] = tpx.err[1] = 0;
            std::printf("device mailboxes in pinned host memory (system atomics on host USM: %s / %s)\n",
                        devs[0].has(sycl::aspect::usm_atomic_host_allocations) ? "yes" : "no", devs[1].has(sycl::aspect::usm_atomic_host_allocations) ? "yes" : "no");
        }
        g_tp_progress = now_ms();
        std::thread([&] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (now_ms() - g_tp_progress.load() > 60000) {
                    std::printf("WATCHDOG: no progress for 60 s; card 0 stage %d, card 1 stage %d (1 copy-out wait, 2 thread meet, 4 token read)\n",
                                g_tp_stage[0].load(), g_tp_stage[1].load());
                    std::_Exit(3);
                }
            }
        }).detach();
        std::unique_ptr<Engine> eng[2];
        {   // rank 0 allocates the shared host slots: load it first
            eng[0] = std::make_unique<Engine>(q0, argv[1], ctx, chunk, 0, 2, &tpx);
            g_tp_progress = now_ms();
            eng[1] = std::make_unique<Engine>(q1, argv[1], ctx, chunk, 1, 2, &tpx);
            g_tp_progress = now_ms();
        }
        for (auto& e : eng) e->use_graph = false;
        const bool mtp_mode = mode == "tpmtp";
        auto work_mtp = [&](int r) {
            Engine& E = *eng[r];
            E.load_drafter(argv[1]);
            g_tp_progress = now_ms();
            const int n = tg;
            std::vector<int> p(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(pps[0])));
            {   // warm-up
                int nx = E.prefill(p);
                for (int i = 0; i < 4; ++i) nx = E.step(nx);
                E.reset();
                nx = E.prefill(p);
                for (int i = 0; i < 2; ++i) { const auto got = E.mtp_step(nx); nx = got.back(); }
                E.reset();
            }
            int nx = E.prefill(p);
            std::vector<int> plain{nx};
            E.sync_all();
            // INK_TP_PLAIN_N=k: only k plain tokens (profiles of the MTP phase)
            const int npl = std::getenv("INK_TP_PLAIN_N") ? std::max(2, std::min(n, std::atoi(std::getenv("INK_TP_PLAIN_N")))) : n;
            auto t0 = std::chrono::steady_clock::now();
            for (int g = 1; g < npl; ++g) { nx = E.step(nx); plain.push_back(nx); }
            const double tpl = ms_since(t0);
            E.reset();
            nx = E.prefill(p);
            std::vector<int> spec{nx};
            int steps = 0;
            E.sync_all();
            g_tp_n[r] = 0; g_tp_wait_ms[r][0] = g_tp_wait_ms[r][1] = 0;
            E.mtp_ms_[0] = E.mtp_ms_[1] = E.mtp_ms_[2] = 0;
            t0 = std::chrono::steady_clock::now();
            while (int(spec.size()) < n) {
                const auto got = E.mtp_step(spec.back());
                spec.insert(spec.end(), got.begin(), got.end());
                ++steps;
            }
            const double ts = ms_since(t0);
            E.sync_all();
            if (r == 0) for (int c = 0; c < 2; ++c) std::printf("  card %d MTP: %ld exchanges (%.1f / step), copy-out wait %.1f ms, thread meet %.1f ms; draft %.1f verify %.1f commit %.1f ms\n", c, g_tp_n[c],
                                                                double(g_tp_n[c]) / steps, g_tp_wait_ms[c][0], g_tp_wait_ms[c][1], eng[c]->mtp_ms_[0], eng[c]->mtp_ms_[1], eng[c]->mtp_ms_[2]);
            spec.resize(n);
            int same = 0;
            while (same < npl && plain[same] == spec[same]) ++same;
            if (r == 0) {
                std::printf("two cards, prompt %d tokens, %d new tokens\n", int(p.size()), n);
                std::printf("plain head:"); for (int g = 0; g < std::min(npl, 16); ++g) std::printf(" %d", plain[g]);
                std::printf("\nplain greedy: %.1f tok/s\n", 1000.0 * (npl - 1) / tpl);
                std::printf("MTP: %.1f tok/s, %d steps, %.2f tokens/step, %.1f ms/step\n", 1000.0 * (n - 1) / ts, steps, double(n - 1) / steps, ts / steps);
                std::printf("MTP output equals plain greedy for the first %d of %d tokens\n", same, n);
            }
        };
        // tpmulti: inkling2_gpu MODEL tpmulti IDS CTX PP N [CHUNK]: several users on two cards (INK_TM_USERS, 2; at most
        // INK_TM_ROWS verify rows a user, 8), prompts the first PP, PP * 2 / 3, PP / 3, ... tokens of IDS; each user alone,
        // then all users in one verify pass a step (both ranks the same sequence) -- the token sequences must match
        auto work_multi = [&](int r) {
            Engine& E = *eng[r];
            E.load_drafter(argv[1]);
            g_tp_progress = now_ms();
            const int nus = std::getenv("INK_TM_USERS") ? std::atoi(std::getenv("INK_TM_USERS")) : 2;
            const int rows = std::getenv("INK_TM_ROWS") ? std::atoi(std::getenv("INK_TM_ROWS")) : 8;
            const int n = tg;
            E.add_users(nus);
            std::vector<std::vector<int>> prm(static_cast<size_t>(nus));
            for (int u = 0; u < nus; ++u) {
                const int len = std::max(16, pps[0] * (3 - (u % 3)) / 3);
                prm[size_t(u)].assign(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), size_t(len)));
            }
            auto run = [&](bool together) {
                std::vector<std::vector<int>> got(static_cast<size_t>(nus));
                for (int u = 0; u < nus; ++u) { E.use_user(u); E.reset(); got[size_t(u)] = {E.prefill(prm[size_t(u)])}; g_tp_progress = now_ms(); }
                E.sync_all();
                int steps = 0;
                const auto t0 = std::chrono::steady_clock::now();
                if (together) {
                    for (;;) {
                        std::vector<int> us, ts;
                        for (int u = 0; u < nus; ++u) if (int(got[size_t(u)].size()) < n) { us.push_back(u); ts.push_back(got[size_t(u)].back()); }
                        if (us.empty()) break;
                        const auto o = E.mtp_step_multi(us, ts, rows);
                        for (size_t i = 0; i < us.size(); ++i) got[size_t(us[i])].insert(got[size_t(us[i])].end(), o[i].begin(), o[i].end());
                        ++steps;
                        g_tp_progress = now_ms();
                    }
                } else {
                    for (int u = 0; u < nus; ++u)
                        while (int(got[size_t(u)].size()) < n) {
                            const auto o = E.mtp_step_multi({u}, {got[size_t(u)].back()}, rows)[0];
                            got[size_t(u)].insert(got[size_t(u)].end(), o.begin(), o.end());
                            ++steps;
                            g_tp_progress = now_ms();
                        }
                }
                E.sync_all();
                const double ms = ms_since(t0);
                long toks = 0;
                for (auto& g : got) { g.resize(size_t(n)); toks += long(g.size()) - 1; }
                if (r == 0) std::printf("%s: %d users, %d steps, %.1f ms -> %.1f tok/s in all\n", together ? "together" : "alone   ", nus, steps, ms, 1000.0 * double(toks) / ms);
                return got;
            };
            run(true);   // warm-up
            const auto solo = run(false);
            const auto tog = run(true);
            if (r == 0) {
                bool ok = true;
                for (int u = 0; u < nus; ++u) {
                    int same = 0;
                    while (same < n && solo[size_t(u)][size_t(same)] == tog[size_t(u)][size_t(same)]) ++same;
                    std::printf("user %d (prompt %zu): %d of %d tokens the same alone and together\n", u, prm[size_t(u)].size(), same, n);
                    if (same < n) ok = false;
                }
                std::printf(ok ? "MULTI_OK\n" : "MULTI_DIFFERENT\n");
            }
        };
        auto work = [&](int r) {
            if (mtp_mode) { work_mtp(r); return; }
            if (mode == "tpmulti") { work_multi(r); return; }
            Engine& E = *eng[r];
            {   // warm-up + 5-token greedy check
                std::vector<int> five(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 5));
                int nx = E.prefill(five);
                std::vector<int> out{nx};
                for (int g = 1; g < 12; ++g) { nx = E.step(nx); out.push_back(nx); }
                if (r == 0) { std::printf("two-card greedy after 5 prompt tokens:"); for (int v : out) std::printf(" %d", v); std::printf("\n"); }
                if (r == 0 && tpx.err) std::printf("  mailbox spin timeouts after check: card 0 %u, card 1 %u\n", tpx.err[0], tpx.err[1]);
                E.reset();
            }
            if (r == 0) std::printf("| test | tokens | time (ms) | tok/s |\n|---|---|---|---|\n");
            for (int pp : pps) {
                if (size_t(pp) > ids.size() || pp + tg > ctx) continue;
                E.reset();
                std::vector<int> p(ids.begin(), ids.begin() + pp);
                auto t0 = std::chrono::steady_clock::now();
                int nx = E.prefill(p);
                const double pms = ms_since(t0);
                E.sync_all();
                g_tp_n[r] = 0; g_tp_wait_ms[r][0] = g_tp_wait_ms[r][1] = 0;
                t0 = std::chrono::steady_clock::now();
                for (int g = 0; g < tg; ++g) nx = E.step(nx);
                const double tms = ms_since(t0);
                if (r == 0) { std::printf("| pp%d | %d | %.1f | %.1f |\n| tg%d @ %d | %d | %.1f | %.1f |\n", pp, pp, pms, 1000.0 * pp / pms, tg, pp, tg, tms, 1000.0 * tg / tms); std::fflush(stdout); }
                if (r == 0) for (int c = 0; c < 2; ++c) std::printf("  card %d: %ld exchanges, copy-out wait %.1f ms, thread meet %.1f ms\n", c, g_tp_n[c], g_tp_wait_ms[c][0], g_tp_wait_ms[c][1]);
                if (r == 0 && tpx.err) std::printf("  mailbox spin timeouts: card 0 %u, card 1 %u\n", tpx.err[0], tpx.err[1]);
            }
        };
        std::thread t1(work, 1);
        work(0);
        t1.join();
        return 0;
    }
    throw std::invalid_argument("mode must be check, bench, mtp or tp");
} catch (const std::exception& e) {
    std::fprintf(stderr, "inkling2_gpu: %s\n", e.what());
    return 1;
}
