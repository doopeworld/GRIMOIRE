// SPDX-License-Identifier: GPL-3.0-or-later
// Inkling 2 Mini prompt experts: ONE grouped GEMM launch per projection for every expert of a layer visit.
// Adapted from Grimoire's gemm_mxfp4_fused_grouped (src/gemm_fast.cpp, joint_matrix path, EPI 0): each work-group
// owns a 256-row x 256-column tile of one expert; per 32-K step it decodes the 256 columns x 32 k of W it needs next
// into one half of a double-buffered SLM tile while its sub-groups run the matrix unit on the other half.
// Decode = Inkling's exact weights (as b70::inkling2::expert_bf16_pair): NVFP4 bf16((e2m1 * e4m3 scale) * outer),
// MXFP8 bf16(e4m3 * e8m0 scale).  Output fp32 rows at the expert's row offset, pitch N.
// Built as its own library with -cl-intel-256-GRF-per-thread -doubleGRF (gemm_fast.cpp's note: the flag is what
// makes this kernel shape fast).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include "b70/formats.hpp"
#include "inkling2_expert_tile.hpp"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace {
namespace matrix = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int SGS = 16, TM = 8, TN = 16, TKB = 16, MC1 = 32, NC1 = 64, KC1 = 32, MC2 = 256, NC2 = 256;

inline uint32_t tob(float x) { return uint32_t(b70::f32_to_bf16(x).bits); }

template <int F> class InkMoeG;

template <int F>
sycl::event run(sycl::queue& q, const uint8_t* pay, const uint8_t* scl, size_t rb, size_t sb, int N, int K,
                const bf16* A, float* out, const int* tiles, int T, const int* uinfo, const float* outer,
                const std::vector<sycl::event>& deps, int Md) {
    constexpr int SGM = MC2 / MC1, SGN = NC2 / NC1, WG = SGM * SGN * SGS;
    constexpr int KP = KC1 / 2, BT = KP * NC2;
    static_assert(WG == 2 * NC2, "decode: two work-items per column (16 k each)");
    const int nNB = (N + NC2 - 1) / NC2;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<uint32_t, 1> Bs(2 * BT, h);
        h.parallel_for<InkMoeG<F>>(sycl::nd_range<1>(size_t(T) * nNB * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
            namespace ix = sycl::ext::intel::experimental::matrix;
            auto sg = it.get_sub_group();
            const int lid = int(it.get_local_id(0)), L = int(it.get_group(0));
            const int t = L / nNB, nb = L % nNB;
            // F == 2: one dense BF16 weight, tiles implicit (row block t of Md rows)
            const int u = F == 2 ? 0 : tiles[2 * t], mb = F == 2 ? t : tiles[2 * t + 1];
            const int el = F == 2 ? 0 : uinfo[3 * u], M = F == 2 ? Md : uinfo[3 * u + 2];
            const int64_t rbase = F == 2 ? 0 : uinfo[3 * u + 1];
            const float o = F == 2 ? 1.f : outer[u];
            const int s = lid / SGS, sm = s / SGN, sn = s % SGN;
            const int m0 = mb * MC2 + sm * MC1;
            const bool active = m0 < M, full = m0 + MC1 <= M;
            const bf16* Ae = A + rbase * K;
            const int dn = lid % NC2, dh = lid / NC2;
            const bool wrow_ok = nb * NC2 + dn < N;
            const int64_t grow = int64_t(el) * N + (wrow_ok ? nb * NC2 + dn : 0);
            const uint8_t* prow = pay + grow * int64_t(rb);
            const uint8_t* srow = scl + grow * int64_t(sb);
            uint32_t* bs = Bs.template get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::uint4 pk{0, 0, 0, 0}, pk2{0, 0, 0, 0};
            uint8_t sbyte = 0;
            auto fetch = [&](int k) {
                const int kb = k + dh * 16;
                if constexpr (F == 2) {
                    const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(prow + size_t(kb) * 2);
                    pk = wrow_ok ? src[0] : sycl::uint4(0u);
                    pk2 = wrow_ok ? src[1] : sycl::uint4(0u);
                } else if constexpr (F == 0) {
                    const sycl::uint2 v = *reinterpret_cast<const sycl::uint2*>(prow + (kb >> 1));
                    pk[0] = v[0]; pk[1] = v[1];
                    sbyte = srow[kb >> 4];
                } else {
                    pk = *reinterpret_cast<const sycl::uint4*>(prow + kb);
                    sbyte = srow[kb >> 5];
                }
            };
            auto decode = [&](int buf) {
                uint32_t* d = bs + buf * BT + dh * (KP / 2) * NC2 + dn;
                if constexpr (F == 2) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) d[p * NC2] = p < 4 ? pk[p] : pk2[p - 4];
                } else if constexpr (F == 0) {
                    // bf((e2m1 * sc) * o) exactly: |e2m1| = 2^k * {1, 1.5} and both products are exact up to the
                    // final rounding, which a power of two does not change -> 2^k * bf(sc*o) or 2^k * bf(1.5sc*o)
                    const float sc = b70::e4m3_to_f32(sbyte);
                    const uint32_t q1 = tob(sc * o), q3 = tob((1.5f * sc) * o);
                    auto val = [&](uint32_t nib) {
                        const uint32_t mag = nib & 7u;
                        const uint32_t bq = (mag & 1u) && mag > 1u ? q3 : q1;
                        const int sh = mag == 1u ? -1 : int(mag >> 1) - 1;
                        const uint32_t v = (mag == 0u || bq == 0u) ? 0u : uint32_t(int(bq) + sh * 128);
                        return v | ((nib & 8u) << 12);
                    };
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t byte = (pk[p >> 2] >> (8 * (p & 3))) & 0xFFu;
                        d[p * NC2] = val(byte & 15u) | (val(byte >> 4) << 16);
                    }
                } else {
                    const float sc = b70::e8m0_to_f32(sbyte);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t w = pk[p >> 1] >> (16 * (p & 1));
                        d[p * NC2] = tob(b70::e4m3_to_f32(uint8_t(w & 0xFFu)) * sc) |
                                     (tob(b70::e4m3_to_f32(uint8_t((w >> 8) & 0xFFu)) * sc) << 16);
                    }
                }
            };
            auto pA = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Ae);
            auto pBs = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<bf16*>(bs));
            matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, TM, TN> acc[MC1 / TM][NC1 / TN];
#pragma unroll
            for (int m = 0; m < MC1 / TM; ++m)
#pragma unroll
                for (int n = 0; n < NC1 / TN; ++n) matrix::joint_matrix_fill(sg, acc[m][n], 0.0f);
            fetch(0);
            decode(0);
            sycl::group_barrier(it.get_group());
            for (int k = 0, step = 0; k < K; k += KC1, ++step) {
                const int cur = step & 1;
                const bool more = k + KC1 < K;
                if (more) fetch(k + KC1);
                if (active) {
                    matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, TM, TKB, matrix::layout::row_major> a[MC1 / TM][KC1 / TKB];
                    matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, TKB, TN, matrix::layout::ext_intel_packed> b[NC1 / TN][KC1 / TKB];
#pragma unroll
                    for (int kk = 0; kk < KC1 / TKB; ++kk) {
#pragma unroll
                        for (int m = 0; m < MC1 / TM; ++m) {
                            if (full)
                                matrix::joint_matrix_load(sg, a[m][kk], pA + size_t(m0 + m * TM) * K + k + kk * TKB, K);
                            else
                                ix::joint_matrix_load_checked(sg, a[m][kk], pA, size_t(K), size_t(M), size_t(K),
                                                              size_t(m0 + m * TM), size_t(k + kk * TKB));
                        }
#pragma unroll
                        for (int n = 0; n < NC1 / TN; ++n)
                            matrix::joint_matrix_load(sg, b[n][kk],
                                pBs + size_t(cur * BT + kk * (TKB / 2) * NC2 + sn * NC1 + n * TN) * 2, size_t(NC2) * 2);
                    }
#pragma unroll
                    for (int kk = 0; kk < KC1 / TKB; ++kk)
#pragma unroll
                        for (int m = 0; m < MC1 / TM; ++m)
#pragma unroll
                            for (int n = 0; n < NC1 / TN; ++n)
                                matrix::joint_matrix_mad(sg, acc[m][n], a[m][kk], b[n][kk], acc[m][n]);
                }
                if (more) decode(cur ^ 1);
                sycl::group_barrier(it.get_group());
            }
            if (!active) return;
            auto pC = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                out + rbase * N);
#pragma unroll
            for (int m = 0; m < MC1 / TM; ++m)
#pragma unroll
                for (int n = 0; n < NC1 / TN; ++n) {
                    const int col = nb * NC2 + sn * NC1 + n * TN;
                    if (F == 2 && col >= N) continue;
                    if (full && (F != 2 || col + TN <= N))
                        matrix::joint_matrix_store(sg, acc[m][n], pC + size_t(m0 + m * TM) * N + col, N, matrix::layout::row_major);
                    else
                        ix::joint_matrix_store_checked(sg, acc[m][n], pC, size_t(N), matrix::layout::row_major, size_t(M),
                                                       size_t(N), size_t(m0 + m * TM), size_t(col));
                }
        });
    });
}
} // namespace

// fmt 0 = NVFP4 (rb = K/2, sb = K/16), 1 = MXFP8 (rb = K, sb = K/32).  tiles: T pairs (u, row block of 256);
// uinfo: per used expert u (local expert index, first row, rows); outer: per u (NVFP4 outer, 1 for MXFP8).
// N % 256 == 0, K % 32 == 0.
sycl::event ink_moe_grouped(sycl::queue& q, int fmt, const uint8_t* pay, const uint8_t* scl, size_t rb, size_t sb,
                            int N, int K, const uint16_t* A, float* out, const int* tiles, int T, const int* uinfo,
                            const float* outer, const std::vector<sycl::event>& deps) {
    const bf16* a = reinterpret_cast<const bf16*>(A);
    return fmt == 0 ? run<0>(q, pay, scl, rb, sb, N, K, a, out, tiles, T, uinfo, outer, deps, 0)
                    : run<1>(q, pay, scl, rb, sb, N, K, a, out, tiles, T, uinfo, outer, deps, 0);
}

// Dense BF16 W [N][K] (any N, K % 32 == 0): y [M][N] fp32 = x [M][K] bf16 . W^T.  No per-M setup (oneDNN builds a
// primitive per new M), so every prompt length runs at once.
sycl::event ink_dense_bf16(sycl::queue& q, const uint16_t* W, int N, int K, const uint16_t* x, float* y, int M) {
    return run<2>(q, reinterpret_cast<const uint8_t*>(W), nullptr, size_t(K) * 2, 0, N, K, reinterpret_cast<const bf16*>(x), y,
                  nullptr, (M + MC2 - 1) / MC2, nullptr, nullptr, {}, M);
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt attention on the matrix unit.  Work-group = 64 query rows x one head, 8 sub-groups (8 rows each).
// Two passes over 64-key blocks, as the SIMT kernel: pass 1 = row max / sum, pass 2 = weights bf(exp(s-high)/sum)
// (bf16, so they feed DPAS exactly) times V.  Scores keep the reference rounding: qk = bf(bf(q.k) * scale),
// s = bf(qk + bf(bias)), bias = sum_r rel[r] * table[r][distance] for distance < E; sink in the softmax;
// out = bf(bf(acc) * sigmoid(bf(gate))).  Only the fp32 summation order of q.k and P.V differs.
// ---------------------------------------------------------------------------------------------------------------
// Engine::SeqSlot (tools/inkling2_gpu.cpp): one user's view of a cache slot -- keep identical
struct InkSeqSlot { uint16_t *kc, *vc; float *ks, *vs, *vz; float *khist, *vhist, *ahist, *mhist; };
struct InkAttnArgs {
    const float* A; int NA, oq, orel, osink, og;
    int H, groups, E;
    const uint16_t* table; const uint16_t *kc, *vc;
    int cap, K, win; float scale;
    float* aout; uint16_t* aoutb; int Q;
    const int* posd; int M;
    const uint16_t* bias;   // [M][H][E] bf16 = bf(sum_r rel[r] * table[r][d]), distance-REVERSED: d at E - 1 - d (a row's
                            // keys in order read ascending; distances outside [0, E) fall outside the surface: 0)
    int nsplit = 0, chunk = 0; float* part = nullptr;   // > 0: key-split partials (verify rows, M <= 8)
    // int8 KV cache (full-attention slots, key-split verify only): kc / vc hold int8 rows, ks / vs = fp32 scale per
    // (kv head, row) at [kv head][capS]
    const float *ks = nullptr, *vs = nullptr; int capS = 0;
    const float* vz = nullptr;   // k8v4: V is 4-bit (two a byte, low nibble first), value = (q - vz) * vs
    int Hb = 0;                  // bias rows' head stride (0 = H)
    // several users (key-split verify only): blk = the verify rows' block table (Engine::blk_); stab / nsl = this visit's
    // column of the per-user slot table (user u's slot at ((const InkSeqSlot*) stab)[u * nsl]); partials a block apart
    const int* blk = nullptr; const void* stab = nullptr; int nsl = 0;
};

namespace {
class InkAttD;
inline float bfr_(float x) { return b70::bf16_to_f32(b70::f32_to_bf16(x)); }
inline float bfw_(uint16_t w) { return b70::bits_to_f32(uint32_t(w) << 16); }
inline float sigm_(float x) { return x >= 0.f ? 1.f / (1.f + sycl::exp(-x)) : sycl::exp(x) / (1.f + sycl::exp(x)); }
}

sycl::event ink_attn_prompt(sycl::queue& q, const InkAttnArgs& g) {
    // 16 sub-groups x 8 query rows = 128 rows of one head per work-group.  SLM: K block packed (16 KB), V block
    // packed (16 KB), each sub-group's 8 x 64 bf16 weights (16 KB); Q goes through K+V once into registers.
    // Scores stay in the DPAS accumulators: element r of a work-item = row r, column = lane (8 x 16 fp32 tile).
    constexpr int NSG = 16, BM = NSG * TM, BN = 64, D = 128, WGS = NSG * SGS;
    constexpr int OFF_V = 16384, OFF_P = 32768, SLM = 65536;   // P region: per sub-group 8 x 64 fp32 scores, then bf16 weights
    const int nb = (g.M + BM - 1) / BM;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(SLM), h);
        const InkAttnArgs a = g;
        h.parallel_for<InkAttD>(sycl::nd_range<1>(size_t(nb) * a.H * WGS, WGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
            namespace ix = sycl::ext::intel::experimental::matrix;
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            const int lid = int(it.get_local_id(0)), sm = int(sg.get_group_linear_id());
            const int b = int(it.get_group(0)) / a.H, j = int(it.get_group(0)) % a.H;
            uint8_t* base8 = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* Ks = reinterpret_cast<uint16_t*>(base8);
            uint16_t* Vs = reinterpret_cast<uint16_t*>(base8 + OFF_V);
            uint16_t* Ps = reinterpret_cast<uint16_t*>(base8 + OFF_P + sm * TM * BN * 4);
            float* Sf = reinterpret_cast<float*>(base8 + OFF_P + sm * TM * BN * 4);
            const int base = *a.posd;
            const int mf = b * BM, ml = sycl::min(a.M - 1, mf + BM - 1);
            const int posf = base + mf;
            const int lo = sycl::max(0, posf + 1 - sycl::min(posf + 1, a.win)), hi = base + ml;
            const int hd = (j / a.groups) * D;
            const int m0 = mf + sm * TM;                      // this sub-group's first row
            auto pQ = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<bf16*>(base8));
            auto pK = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<bf16*>(Ks));
            auto pV = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<bf16*>(Vs));
            auto pP = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<bf16*>(Ps));
            auto pSf = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(Sf);
            const int lane = int(sg.get_local_linear_id());
            {   // Q block (bf16-valued floats) -> SLM [128][128] bf16 (all 32 KB) -> registers
                uint16_t* Qs = reinterpret_cast<uint16_t*>(base8);
                const int r = lid / 2, h2 = lid % 2, m = mf + r;
                const float* src = a.A + size_t(m) * a.NA + a.oq + j * D + h2 * 64;
                for (int d = 0; d < 64; ++d) Qs[r * D + h2 * 64 + d] = m < a.M ? b70::f32_to_bf16(src[d]).bits : uint16_t(0);
            }
            sycl::group_barrier(grp);
            matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, TM, TKB, matrix::layout::row_major> qa[D / TKB];
#pragma unroll
            for (int kk = 0; kk < D / TKB; ++kk) matrix::joint_matrix_load(sg, qa[kk], pQ + sm * TM * D + kk * TKB, D);
            // next block's K / V fetched into registers while the current block computes, stored to SLM after
            sycl::uint4 kr[4], va[2], vb[2];
            const int kk_ld = (sm & 3) * 16 + lane, q4_ld = sm >> 2;
            auto fetch_kv = [&](int k0, bool with_v) {
                const int kp = k0 + kk_ld;
                const bool ok = kp <= hi;
                const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(a.kc + size_t(ok ? kp % a.cap : 0) * a.K + hd + q4_ld * 32);
#pragma unroll
                for (int v = 0; v < 4; ++v) kr[v] = ok ? src[v] : sycl::uint4(0u);
                if (with_v)
#pragma unroll
                    for (int t2 = 0; t2 < 2; ++t2) {
                        const int kp2 = sm * 2 + t2, d0 = lane * 8, ka = k0 + 2 * kp2, kb = ka + 1;
                        va[t2] = ka <= hi ? *reinterpret_cast<const sycl::uint4*>(a.vc + size_t(ka % a.cap) * a.K + hd + d0) : sycl::uint4(0u);
                        vb[t2] = kb <= hi ? *reinterpret_cast<const sycl::uint4*>(a.vc + size_t(kb % a.cap) * a.K + hd + d0) : sycl::uint4(0u);
                    }
            };
            auto store_kv = [&](bool with_v) {
                uint32_t* Kw = reinterpret_cast<uint32_t*>(Ks);
#pragma unroll
                for (int v = 0; v < 4; ++v)
#pragma unroll
                    for (int i = 0; i < 4; ++i) Kw[(q4_ld * 16 + v * 4 + i) * BN + kk_ld] = kr[v][i];
                if (with_v) {
                    uint32_t* Vw = reinterpret_cast<uint32_t*>(Vs);
#pragma unroll
                    for (int t2 = 0; t2 < 2; ++t2) {
                        const int kp2 = sm * 2 + t2, d0 = lane * 8;
                        sycl::uint4 w0, w1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t lo2 = (va[t2][i] & 0xFFFFu) | (vb[t2][i] << 16), hi2 = (va[t2][i] >> 16) | (vb[t2][i] & 0xFFFF0000u);
                            if (i < 2) { w0[2 * i] = lo2; w0[2 * i + 1] = hi2; } else { w1[2 * (i - 2)] = lo2; w1[2 * (i - 2) + 1] = hi2; }
                        }
                        sycl::uint4* dst = reinterpret_cast<sycl::uint4*>(Vw + kp2 * D + d0);
                        dst[0] = w0;
                        dst[1] = w1;
                    }
                }
            };
            matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, TM, TN> s[BN / TN];
            auto qk = [&]() {
#pragma unroll
                for (int n = 0; n < BN / TN; ++n) {
                    matrix::joint_matrix_fill(sg, s[n], 0.0f);
#pragma unroll
                    for (int kk = 0; kk < D / TKB; ++kk) {
                        matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, TKB, TN, matrix::layout::ext_intel_packed> kb;
                        matrix::joint_matrix_load(sg, kb, pK + ((kk * TKB / 2) * BN + n * TN) * 2, BN * 2);
                        matrix::joint_matrix_mad(sg, s[n], qa[kk], kb, s[n]);
                    }
                }
            };
            // score of row m (absolute), key kp, raw dot x
            auto score = [&](float x, float bias) { return bfr_(bfr_(bfr_(x) * a.scale) + bias); };
            // all 32 bias values of this lane for a key block, loaded up front (independent loads, clamped index)
            float bv[TM][4];
            auto load_bias = [&](int k0) {
                // whole block at distance >= E for every row of this sub-group: no bias (full layers, old keys)
                if (base + m0 - (k0 + BN - 1) >= a.E) {
#pragma unroll
                    for (int r = 0; r < TM; ++r)
#pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4) bv[r][c4] = 0.f;
                    return;
                }
#pragma unroll
                for (int r = 0; r < TM; ++r) {
                    const int m = sycl::min(m0 + r, a.M - 1);
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const int distance = base + m - (k0 + c4 * 16 + lane);
                        const int dc = sycl::clamp(distance, 0, a.E - 1);
                        const float v = bfw_(a.bias[(size_t(m) * (a.Hb ? a.Hb : a.H) + j) * a.E + (a.E - 1 - dc)]);
                        bv[r][c4] = distance < a.E ? v : 0.f;
                    }
                }
            };
            // single pass, online softmax (flash attention): running max m and sum l per row, the output rescaled only
            // when a row's max grows; weights p = bf16(exp(s - m)) feed the matrix unit; sink and 1 / sum at the end
            float m_[TM], l_[TM];
#pragma unroll
            for (int r = 0; r < TM; ++r) { m_[r] = -INFINITY; l_[r] = 0.f; }
            const bool any = m0 < a.M;
            matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, TM, TN> o[D / TN];
#pragma unroll
            for (int n = 0; n < D / TN; ++n) matrix::joint_matrix_fill(sg, o[n], 0.0f);
            auto pick = [](const float (&v)[TM], int r) { float x = v[0];
#pragma unroll
                for (int k = 1; k < TM; ++k) if (r == k) x = v[k];
                return x; };
            fetch_kv(lo, true);
            for (int k0 = lo; k0 <= hi; k0 += BN) {
                sycl::group_barrier(grp);
                store_kv(true);
                sycl::group_barrier(grp);
                if (k0 + BN <= hi) fetch_kv(k0 + BN, true);
                if (!any) continue;
                qk();
#pragma unroll
                for (int n = 0; n < BN / TN; ++n) matrix::joint_matrix_store(sg, s[n], pSf + n * TN, BN, matrix::layout::row_major);
                load_bias(k0);
                sycl::group_barrier(sg);
                float alpha[TM];
                bool grew = false;
#pragma unroll
                for (int r = 0; r < TM; ++r) {
                    const int m = m0 + r, pos = base + m;
                    const int first = pos + 1 - sycl::min(pos + 1, a.win);
                    float sc4[4], bm = -INFINITY;
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const int col = c4 * 16 + lane, kp = k0 + col;
                        const bool ok = m < a.M && kp >= first && kp <= pos;
                        sc4[c4] = ok ? score(Sf[r * BN + col], bv[r][c4]) : -INFINITY;
                        bm = sycl::fmax(bm, sc4[c4]);
                    }
                    bm = sycl::reduce_over_group(sg, bm, sycl::maximum<float>());
                    const float mn = sycl::fmax(m_[r], bm);
                    alpha[r] = (m_[r] == -INFINITY) ? 0.f : sycl::exp(m_[r] - mn);
                    grew = grew || (mn > m_[r] && m_[r] != -INFINITY);
                    float ps = 0.f, pw[4];
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        pw[c4] = sc4[c4] == -INFINITY ? 0.f : bfr_(sycl::exp(sc4[c4] - mn));
                        ps += pw[c4];
                    }
                    ps = sycl::reduce_over_group(sg, ps, sycl::plus<float>());
                    // the weights' row r overlaps score rows <= r only, all read already (rows go in order)
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) Ps[r * BN + c4 * 16 + lane] = b70::f32_to_bf16(pw[c4]).bits;
                    l_[r] = l_[r] * alpha[r] + ps;
                    m_[r] = mn;
                }
                if (grew) {
#pragma unroll
                    for (int n = 0; n < D / TN; ++n)
                        ix::joint_matrix_apply(sg, o[n], [&](float& x, size_t r, size_t) { x *= pick(alpha, int(r)); });
                }
                sycl::group_barrier(sg);
#pragma unroll
                for (int kk = 0; kk < BN / TKB; ++kk) {
                    matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, TM, TKB, matrix::layout::row_major> pa;
                    matrix::joint_matrix_load(sg, pa, pP + kk * TKB, BN);
#pragma unroll
                    for (int n = 0; n < D / TN; ++n) {
                        matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, TKB, TN, matrix::layout::ext_intel_packed> vb;
                        matrix::joint_matrix_load(sg, vb, pV + ((kk * TKB / 2) * D + n * TN) * 2, D * 2);
                        matrix::joint_matrix_mad(sg, o[n], pa, vb, o[n]);
                    }
                }
            }
            if (!any) return;
            // the sink joins the softmax: out = o * exp(m - mf) / (l * exp(m - mf) + exp(sink - mf))
            float fin[TM];
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                const int m = m0 + r;
                const float sink = m < a.M ? bfr_(a.A[size_t(m) * a.NA + a.osink + j]) : 0.f;
                const float mf = sycl::fmax(m_[r], sink);
                const float em = m_[r] == -INFINITY ? 0.f : sycl::exp(m_[r] - mf);
                fin[r] = em / (l_[r] * em + sycl::exp(sink - mf));
            }
#pragma unroll
            for (int n = 0; n < D / TN; ++n)
                ix::joint_matrix_apply(sg, o[n], [&](float& x, size_t r, size_t c) {
                    const int m = m0 + int(r), col = n * TN + int(c);
                    if (m < a.M) {
                        const float ov = bfr_(bfr_(x * pick(fin, int(r))) * sigm_(bfr_(a.A[size_t(m) * a.NA + a.og + j * D + col])));
                        a.aout[size_t(m) * a.Q + j * D + col] = ov;
                        a.aoutb[size_t(m) * a.Q + j * D + col] = b70::f32_to_bf16(ov).bits;
                    }
                });
        });
    });
}

// Repack one projection of every expert (NVFP4 row-major [n][k/2] + scales [n][k/16]) into the xexp layout.
sycl::event ink_xexp_pack(sycl::queue& q, const uint8_t* pay, const uint8_t* scl, int E, int N, int K, uint8_t* codes, uint8_t* scales) {
    const int T = N / 16, G = K / 128;
    q.parallel_for(sycl::range<1>(size_t(E) * N * (K / 2)), [=](sycl::id<1> id) {
        const size_t i = id[0], per = size_t(N) * (K / 2), e = i / per, r = i % per;
        const size_t blk = r / 1024, within = r % 1024, gi = blk / T, t = blk % T;
        const size_t kh = within / 16, lane = within % 16;          // kh = kg / 2
        const size_t n = t * 16 + lane, kb = gi * 64 + kh;          // byte column in the row
        codes[i] = pay[e * per + n * (K / 2) + kb];
    });
    return q.parallel_for(sycl::range<1>(size_t(E) * N * (K / 16)), [=](sycl::id<1> id) {
        const size_t i = id[0], per = size_t(N) * (K / 16), e = i / per, r = i % per;
        const size_t blk = r / 128, within = r % 128, gi = blk / T, t = blk % T;
        const size_t c = within / 16, lane = within % 16;
        const size_t n = t * 16 + lane, kb = gi * 8 + c;
        scales[i] = scl[e * per + n * (K / 16) + kb];
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Decode experts = GRIMOIRE's Ornith ESIMD decode MoE (src/moe_kernels.cpp moe_gu_esimd / moe_dn_esimd, the
// llm-scaler shape, MEASURED there 266/248 -> 477/484 GB/s) on Inkling's NVFP4 rows as stored (no repack):
// a thread streams whole rows with contiguous 64-byte block loads, keeps its activation slice in registers split
// even / odd K (= low / high nibble), decodes E2M1 in the ALU (nibble bits -> fp16 = value x 2^-14, the 2^14 folded
// into the scale), no tables, no barrier in the loop.  NVFP4 scale = E4M3 per 16 values x outer (amax / den);
// weights are not rounded to bf16 one by one (vLLM-style dequant), the sums are.
// ---------------------------------------------------------------------------------------------------------------
namespace {
namespace es2 = sycl::ext::intel::esimd;
template <int N>
SYCL_ESIMD_FUNCTION inline void nv_e2m1_split(es2::simd<uint8_t, N> b, es2::simd<float, N>& lo, es2::simd<float, N>& hi) {
    es2::simd<uint16_t, N> u = b;
    es2::simd<uint16_t, N> l = ((u & 0x7) << 9) | ((u & 0x8) << 12);
    es2::simd<uint16_t, N> hb = ((u & 0x70) << 5) | ((u & 0x80) << 8);
    es2::simd<sycl::half, N> lh = l.template bit_cast_view<sycl::half>();
    es2::simd<sycl::half, N> hh = hb.template bit_cast_view<sycl::half>();
    lo = lh;
    hi = hh;
}
template <int N>
SYCL_ESIMD_FUNCTION inline es2::simd<float, N> nv_e4m3(es2::simd<uint8_t, N> sb) {
    es2::simd<uint32_t, N> b = sb;
    const es2::simd<uint32_t, N> e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
    es2::simd<uint32_t, N> bits = s | ((e + 120u) << 23) | (m << 20);
    es2::simd<float, N> v = bits.template bit_cast_view<float>().read();
    es2::simd<float, N> sub = es2::simd<float, N>(m) * (1.f / 512.f);
    sub.merge(-sub, s != 0u);
    v.merge(sub, e == 0u);
    return v;
}
// one 128-value step of one NVFP4 row: acc[8] += sum over the 8 scale blocks (16 values each)
template <int KP>
SYCL_ESIMD_FUNCTION inline void nv4_row_step(const uint8_t* prow, const uint8_t* srow, int st, es2::simd<float, KP / 2>& xe,
                                            es2::simd<float, KP / 2>& xo, float so, es2::simd<float, 8>& acc) {
    es2::simd<uint8_t, 64> pb = es2::block_load<uint8_t, 64>(prow + st * 64);
    es2::simd<uint8_t, 8> sb = es2::block_load<uint8_t, 8>(srow + st * 8, es2::properties{es2::alignment<4>});
    es2::simd<float, 64> wl, wh;
    nv_e2m1_split<64>(pb, wl, wh);
    es2::simd<float, 8> sc = nv_e4m3(sb) * so;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        es2::simd<float, 8> part = wl.template select<8, 1>(8 * b) * xe.template select<8, 1>(st * 64 + 8 * b) +
                                   wh.template select<8, 1>(8 * b) * xo.template select<8, 1>(st * 64 + 8 * b);
        acc += part * float(sc[b]);
    }
}
inline float es_bfr(float x) SYCL_ESIMD_FUNCTION {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return sycl::bit_cast<float>(u);
}
inline float es_th(float v) SYCL_ESIMD_FUNCTION { const float t = sycl::exp(-2.f * (v < 0.f ? -v : v)); const float r = (1.f - t) / (1.f + t); return v < 0.f ? -r : r; }
template <int R, int KS, int H> class InkEsGU;
template <int R, int I> class InkEsDN;
template <bool GateUp> class InkEsTiledGemv;
}

struct InkEsArgs {
    const uint8_t* pay; const uint8_t* scl;     // NVFP4 rows as stored: [local expert][rows][K/2], [..][rows][K/16]
    const float* amax; const float* den;
    const int* sel; int e0, en, topk;
    const float* x; float* out;                 // gate_up: x [H] -> act [slot][I];  down: act [slot][I] -> dbuf [slot][H]
    int H, I; float gcap, ucap;
    int own = -1;                               // >= 0: every expert is on this card; slot s is this card's iff s % 2 == own
    bool tiled = false;
};

// gate_up + Inkling's softcapped SwiGLU.  Work-group = KS threads splitting H; a thread owns R (gate, up) row pairs
// (checkpoint rows 2i, 2i+1) of one slot.  act = bf(gcap*tanh(g/gcap) * sigmoid(g) * ucap*tanh(u/ucap)), g,u = bf(sum).
template <int R, int KS, int H>
static sycl::event es_gu(sycl::queue& q, const InkEsArgs& a) {
    constexpr int KP = H / KS;
    static_assert(KP % 128 == 0, "K slice: whole 128-value steps");
    const int rg = a.I / R, nwg = a.topk * rg;
    return q.submit([&](sycl::handler& cgh) {
        const InkEsArgs g = a;
        cgh.parallel_for<InkEsGU<R, KS, H>>(sycl::nd_range<1>(size_t(nwg) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es2::slm_init<KS * R * 2 * 4>();
            const int t = int(it.get_local_id(0)), wg = int(it.get_group(0));
            const int slot = wg / rg, i0 = (wg % rg) * R, kb = t * KP;
            const int e = g.sel[slot];
            if (g.own >= 0 ? (slot & 1) != g.own : (e < g.e0 || e >= g.e0 + g.en)) return;   // uniform per work-group
            const int64_t el = g.own >= 0 ? e : e - g.e0, rb = H / 2, rs = H / 16;
            const float so = g.amax[e] / g.den[0] * 16384.f;
            es2::simd<float, KP> xs = es2::block_load<float, KP>(g.x + kb);
            es2::simd<float, KP / 2> xe = xs.template select<KP / 2, 2>(0);
            es2::simd<float, KP / 2> xo = xs.template select<KP / 2, 2>(1);
            es2::simd<float, 8> ga[R], ua[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { ga[r] = 0.f; ua[r] = 0.f; }
#pragma unroll
            for (int st = 0; st < KP / 128; ++st)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int64_t gr = el * 2 * g.I + 2 * (i0 + r), ur = gr + 1;
                    nv4_row_step<KP>(g.pay + gr * rb + kb / 2, g.scl + gr * rs + kb / 16, st, xe, xo, so, ga[r]);
                    nv4_row_step<KP>(g.pay + ur * rb + kb / 2, g.scl + ur * rs + kb / 16, st, xe, xo, so, ua[r]);
                }
            es2::simd<float, 2 * R> red;
#pragma unroll
            for (int r = 0; r < R; ++r) { red[2 * r] = es2::reduce<float>(ga[r], std::plus<>()); red[2 * r + 1] = es2::reduce<float>(ua[r], std::plus<>()); }
            if constexpr (KS > 1) {
                es2::slm_block_store<float, 2 * R>(t * 2 * R * 4, red);
                es2::barrier();
                if (t != 0) return;
                red = 0.f;
#pragma unroll
                for (int j = 0; j < KS; ++j) red += es2::slm_block_load<float, 2 * R>(j * 2 * R * 4);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float gg = es_bfr(red[2 * r]), uu = es_bfr(red[2 * r + 1]);
                const float sg = gg >= 0.f ? 1.f / (1.f + sycl::exp(-gg)) : sycl::exp(gg) / (1.f + sycl::exp(gg));
                g.out[int64_t(slot) * g.I + i0 + r] = es_bfr((g.gcap * es_th(gg / g.gcap)) * sg * (g.ucap * es_th(uu / g.ucap)));
            }
        });
    });
}

// down: one thread per (slot, R output rows) over the whole reduction (I); the slot's activation in registers.
// dbuf[slot][row] = bf(sum); slots this card does not own write zeros (two-card partial sums).
template <int R, int I>
static sycl::event es_dn(sycl::queue& q, const InkEsArgs& a) {
    static_assert(I % 128 == 0, "");
    const int S = a.topk;
    return q.submit([&](sycl::handler& cgh) {
        const InkEsArgs g = a;
        cgh.parallel_for<InkEsDN<R, I>>(sycl::nd_range<1>(size_t(g.H / R) * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int s = int(it.get_local_id(0)), o0 = int(it.get_group(0)) * R;
            const int e = g.sel[s];
            float* y = g.out + int64_t(s) * g.H + o0;
            if (g.own >= 0 ? (s & 1) != g.own : (e < g.e0 || e >= g.e0 + g.en)) {
#pragma unroll
                for (int r = 0; r < R; ++r) y[r] = 0.f;
                return;
            }
            const int64_t el = g.own >= 0 ? e : e - g.e0, rb = I / 2, rs = I / 16;
            const float so = g.amax[e] / g.den[0] * 16384.f;
            es2::simd<float, I> hs = es2::block_load<float, I>(g.x + int64_t(s) * I);
            es2::simd<float, I / 2> he = hs.template select<I / 2, 2>(0);
            es2::simd<float, I / 2> ho = hs.template select<I / 2, 2>(1);
            es2::simd<float, 8> acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
            for (int st = 0; st < I / 128; ++st)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int64_t row = el * g.H + o0 + r;
                    nv4_row_step<I>(g.pay + row * rb, g.scl + row * rs, st, he, ho, so, acc[r]);
                }
#pragma unroll
            for (int r = 0; r < R; ++r) y[r] = es_bfr(es2::reduce<float>(acc[r], std::plus<>()));
        });
    });
}

// One thread streams the dword-major tiles for 16 output rows. The eight
// accumulators follow the same even/odd pairs and scale-block order as nv4_row_step.
template <bool GateUp>
static sycl::event es_tiled_gemv(sycl::queue& q, const InkEsArgs& args) {
    const int tiles = (GateUp ? 2 * args.I : args.H) / 16;
    return q.parallel_for<InkEsTiledGemv<GateUp>>(sycl::range<1>(size_t(args.topk) * tiles),
                                                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
        const int slot = int(id[0]) / tiles, tile = int(id[0]) % tiles;
        const int expert = args.sel[slot];
        const bool owns = args.own >= 0 ? (slot & 1) == args.own : expert >= args.e0 && expert < args.e0 + args.en;
        float* y = args.out + (GateUp ? size_t(slot) * args.I + tile * 8 : size_t(slot) * args.H + tile * 16);
        if (!owns) {
            if constexpr (!GateUp) es2::block_store<float, 16>(y, es2::simd<float, 16>(0.f));
            return;
        }
        const int local = args.own >= 0 ? expert : expert - args.e0;
        const int row = (local * tiles + tile) * 16;
        const int width = GateUp ? args.H : args.I;
        const float* x = args.x + (GateUp ? 0 : size_t(slot) * width);
        const float outer = (args.amax[expert] / args.den[0]) * 16384.f;
        const auto* pay = reinterpret_cast<const uint32_t*>(args.pay) + ink::expert_tile_offset(row, 0, width, 16);
        const auto* scl = reinterpret_cast<const uint32_t*>(args.scl) + ink::expert_tile_offset(row, 0, width, 2);
        es2::simd<float, 128> acc = 0.f;
        for (int k = 0; k < width; k += 128) {
            es2::simd<uint32_t, 256> weights;
            weights.template select<128, 1>(0) = es2::block_load<uint32_t, 128>(pay);
            weights.template select<128, 1>(128) = es2::block_load<uint32_t, 128>(pay + 128);
            auto scales = es2::block_load<uint32_t, 32>(scl);
            auto xs = es2::block_load<float, 128>(x + k);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const es2::simd<uint32_t, 16> words = scales.template select<16, 1>((b / 4) * 16);
                const es2::simd<float, 16> scale = nv_e4m3(es2::simd<uint8_t, 16>(words >> (8 * (b % 4)))) * outer;
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const es2::simd<uint32_t, 16> weight = weights.template select<16, 1>((2 * b + w) * 16);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        es2::simd<float, 16> lo, hi;
                        nv_e2m1_split(es2::simd<uint8_t, 16>(weight >> (j * 8)), lo, hi);
                        const int i = b * 16 + w * 8 + j * 2;
                        const es2::simd<float, 16> part = lo * float(xs[i]) + hi * float(xs[i + 1]);
                        auto dst = acc.template select<16, 1>((w * 4 + j) * 16);
                        dst = es2::simd<float, 16>(dst) + part * scale;
                    }
                }
            }
            pay += 256;
            scl += 32;
        }
        es2::simd<float, 64> half = acc.template select<64, 1>(0) + acc.template select<64, 1>(64);
        es2::simd<float, 32> quarter = half.template select<32, 1>(0) + half.template select<32, 1>(32);
        es2::simd<float, 16> sums = quarter.template select<16, 1>(0) + quarter.template select<16, 1>(16);
        if constexpr (GateUp) {
            es2::simd<float, 8> result;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float gate = es_bfr(sums[2 * r]), up = es_bfr(sums[2 * r + 1]);
                const float sig = gate >= 0.f ? 1.f / (1.f + sycl::exp(-gate)) : sycl::exp(gate) / (1.f + sycl::exp(gate));
                result[r] = es_bfr((args.gcap * es_th(gate / args.gcap)) * sig * (args.ucap * es_th(up / args.ucap)));
            }
            es2::block_store<float, 8>(y, result);
        } else {
#pragma unroll
            for (int r = 0; r < 16; ++r) sums[r] = es_bfr(sums[r]);
            es2::block_store<float, 16>(y, sums);
        }
    });
}

// Inkling 2 Mini shapes: H 2304 (18 steps of 128 -> KS 9, two steps a thread, as Ornith's KS 8 at H 2048), I 1152.
bool ink_es_moe(sycl::queue& q, const InkEsArgs& gu, const InkEsArgs& dn) {
    if (gu.H != 2304 || gu.I != 1152) return false;
    if (gu.tiled) {
        es_tiled_gemv<true>(q, gu);
        es_tiled_gemv<false>(q, dn);
        return true;
    }
    // INK_ES_GU = <R><KS> (row pairs a thread, threads splitting H): 29 (Ornith-like, default), 26, 23, 13, 43, 16, 46
    static const int cfg = std::getenv("INK_ES_GU") ? std::atoi(std::getenv("INK_ES_GU")) : 11;   // MEASURED 11-24 (us): 11 57.4, 12 59.4, 13 61.5, 29 80.1
    switch (cfg) {
        case 26: es_gu<2, 6, 2304>(q, gu); break;
        case 23: es_gu<2, 3, 2304>(q, gu); break;
        case 13: es_gu<1, 3, 2304>(q, gu); break;
        case 43: es_gu<4, 3, 2304>(q, gu); break;
        case 16: es_gu<1, 6, 2304>(q, gu); break;
        case 46: es_gu<4, 6, 2304>(q, gu); break;
        case 19: es_gu<1, 9, 2304>(q, gu); break;
        case 12: es_gu<1, 2, 2304>(q, gu); break;
        case 11: es_gu<1, 1, 2304>(q, gu); break;
        case 22: es_gu<2, 2, 2304>(q, gu); break;
        default: es_gu<2, 9, 2304>(q, gu); break;
    }
    // INK_ES_DN = R output rows a thread: 2 (default), 1, 4
    static const int rdn = std::getenv("INK_ES_DN") ? std::atoi(std::getenv("INK_ES_DN")) : 2;
    if (rdn == 1) es_dn<1, 1152>(q, dn);
    else if (rdn == 4) es_dn<4, 1152>(q, dn);
    else es_dn<2, 1152>(q, dn);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Decode int8 GEMV on the tiled layout [N/16][K/8][16 rows][8 k] (the engine's gemvt8 tiles), ESIMD: a thread owns a
// 16-row tile and a K part and streams it in 512-byte block loads (16 rows x 32 k); x in registers; KS parts summed in
// SLM in part order; y = acc * row scale (mode 0: bf-rounded, 1: raw, 2: bf + softcap).  Rows go to three outputs by
// segment (r < end0 -> y0, < end1 -> y1, else y2), as gemvt8.
// ---------------------------------------------------------------------------------------------------------------
struct InkI8Args {
    const int8_t* T; const float* sc; int N, K;
    const float *x0, *x1, *x2; float *y0, *y1, *y2; int end0, end1; int mode; float cap;
};
namespace { template <int KS> class InkEsI8; }
template <int KS>
static sycl::event es_gemv_i8(sycl::queue& q, const InkI8Args& a) {
    const int tiles = a.N / 16;
    return q.submit([&](sycl::handler& cgh) {
        const InkI8Args g = a;
        cgh.parallel_for<InkEsI8<KS>>(sycl::nd_range<1>(size_t(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es2::slm_init<KS * 16 * 4>();
            const int part = int(it.get_local_id(0)), tile = int(it.get_group(0)), r0 = tile * 16;
            const float* x = r0 < g.end0 ? g.x0 : (r0 < g.end1 ? g.x1 : g.x2);
            const int K32 = g.K / 32, c0 = part * K32 / KS, c1 = (part + 1) * K32 / KS;
            const int8_t* base = g.T + size_t(tile) * (g.K / 8) * 128;
            es2::simd<float, 16> acc = 0.f;
            for (int c = c0; c < c1; ++c) {
                es2::simd<int8_t, 512> w = es2::block_load<int8_t, 512>(base + size_t(c) * 512);   // 4 x [16 rows][8 k]
                es2::simd<float, 32> xv = es2::block_load<float, 32>(x + c * 32);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        es2::simd<float, 16> wk = w.template select<16, 8>(q4 * 128 + k);
                        acc += wk * float(xv[q4 * 8 + k]);
                    }
                }
            }
            if constexpr (KS > 1) {
                es2::slm_block_store<float, 16>(uint32_t(part * 64), acc);
                es2::barrier();
                if (part != 0) return;
                acc = 0.f;
#pragma unroll
                for (int p = 0; p < KS; ++p) acc += es2::slm_block_load<float, 16>(uint32_t(p * 64));
            }
            es2::simd<float, 16> s = es2::block_load<float, 16>(g.sc + r0);
            acc *= s;
            float* y = r0 < g.end0 ? g.y0 + r0 : (r0 < g.end1 ? g.y1 + (r0 - g.end0) : g.y2 + (r0 - g.end1));
            if (g.mode == 1) { es2::block_store<float, 16>(y, acc); return; }
#pragma unroll
            for (int l = 0; l < 16; ++l) {
                float v = es_bfr(acc[l]);
                if (g.mode == 2) { v = g.cap * es_th(v / g.cap); }
                acc[l] = v;
            }
            es2::block_store<float, 16>(y, acc);
        });
    });
}

// The same for M <= 8 rows (verify / drafter): the weights read once, one 16-row accumulator per input row;
// inputs x_seg + m * ldx, outputs y_seg + m * ldy_seg (per segment), mode as es_gemv_i8.
struct InkI8MArgs {
    const int8_t* T; const float* sc; int N, K, M;
    const float *x0, *x1, *x2; size_t ldx;
    float *y0, *y1, *y2; size_t ly0, ly1, ly2; int end0, end1; int mode; float cap;
};
namespace { template <int KS> class InkEsI8M; }
template <int KS>
static sycl::event es_gemv_i8m(sycl::queue& q, const InkI8MArgs& a) {
    const int tiles = a.N / 16;
    return q.submit([&](sycl::handler& cgh) {
        const InkI8MArgs g = a;
        cgh.parallel_for<InkEsI8M<KS>>(sycl::nd_range<1>(size_t(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es2::slm_init<KS * 8 * 16 * 4>();
            const int part = int(it.get_local_id(0)), tile = int(it.get_group(0)), r0 = tile * 16;
            const float* x = r0 < g.end0 ? g.x0 : (r0 < g.end1 ? g.x1 : g.x2);
            const int K32 = g.K / 32, c0 = part * K32 / KS, c1 = (part + 1) * K32 / KS;
            const int8_t* base = g.T + size_t(tile) * (g.K / 8) * 128;
            const int M = g.M;
            es2::simd<float, 8 * 16> acc = 0.f;
            for (int c = c0; c < c1; ++c) {
                es2::simd<int8_t, 512> w = es2::block_load<int8_t, 512>(base + size_t(c) * 512);   // 4 x [16 rows][8 k]
                es2::simd<float, 8 * 32> xv;
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (m < M) xv.template select<32, 1>(m * 32) = es2::block_load<float, 32>(x + size_t(m) * g.ldx + c * 32);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const es2::simd<float, 16> wk = w.template select<16, 8>(q4 * 128 + k);
#pragma unroll
                        for (int m = 0; m < 8; ++m)
                            if (m < M) acc.template select<16, 1>(m * 16) += wk * float(xv[m * 32 + q4 * 8 + k]);
                    }
            }
            if constexpr (KS > 1) {
                es2::slm_block_store<float, 128>(uint32_t(part * 512), acc);
                es2::barrier();
                if (part != 0) return;
                acc = 0.f;
#pragma unroll
                for (int p = 0; p < KS; ++p) acc += es2::slm_block_load<float, 128>(uint32_t(p * 512));
            }
            const es2::simd<float, 16> s = es2::block_load<float, 16>(g.sc + r0);
            float* y; size_t ly;
            if (r0 < g.end0) { y = g.y0 + r0; ly = g.ly0; }
            else if (r0 < g.end1) { y = g.y1 + (r0 - g.end0); ly = g.ly1; }
            else { y = g.y2 + (r0 - g.end1); ly = g.ly2; }
#pragma unroll
            for (int m = 0; m < 8; ++m)
                if (m < M) {
                    es2::simd<float, 16> v = acc.template select<16, 1>(m * 16);
                    v *= s;
                    if (g.mode != 1)
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            float t = es_bfr(v[l]);
                            if (g.mode == 2) t = g.cap * es_th(t / g.cap);
                            v[l] = t;
                        }
                    es2::block_store<float, 16>(y + size_t(m) * ly, v);
                }
        });
    });
}
bool ink_es_gemv_i8m(sycl::queue& q, const InkI8MArgs& a, int ks) {
    if (a.N % 16 || a.K % 32 || a.M < 1 || a.M > 8) return false;
    if (a.end0 % 16 || a.end1 % 16) return false;
    switch (ks) {
        case 2: es_gemv_i8m<2>(q, a); break;
        case 4: es_gemv_i8m<4>(q, a); break;
        case 16: es_gemv_i8m<16>(q, a); break;
        default: es_gemv_i8m<8>(q, a); break;
    }
    return true;
}

bool ink_es_gemv_i8(sycl::queue& q, const InkI8Args& a, int ks) {
    if (a.N % 16 || a.K % 32) return false;
    if (a.end0 % 16 || a.end1 % 16) return false;   // a tile must not straddle two outputs
    switch (ks) {
        case 1: es_gemv_i8<1>(q, a); break;
        case 2: es_gemv_i8<2>(q, a); break;
        case 4: es_gemv_i8<4>(q, a); break;
        case 8: es_gemv_i8<8>(q, a); break;
        case 16: es_gemv_i8<16>(q, a); break;
        default: es_gemv_i8<4>(q, a); break;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt experts = GRIMOIRE's Ornith ESIMD grouped MoE (src/gemm_fast.cpp moe_mxfp4_esimd, EPI 0; MEASURED there
// 52-68 TFLOP/s vs ~25 for the joint_matrix kernel) ported to NVFP4: per 128-K step the work-group decodes its B tiles
// ONCE into SLM (double-buffered, DPAS tile order), 8 m-threads x 2 n-threads each own 32 rows x 32 columns, two DPAS
// per 32 K from 1 KB SLM block loads.  Decode: byte -> E2M1 bf16 pair through the 1 KB table, x the E4M3 scale of its
// 16-K half (exact), x outer, RNE to bf16 = Inkling's exact weight bf16((e2m1*sc)*outer).  out fp32 [rows][Ne].
// ---------------------------------------------------------------------------------------------------------------
namespace { template <int F, int EPI, bool Tiled, int TN, int RBH, bool SPB, int ILV> class InkMoeNvEs; }
struct InkNvEsArgs {
    const uint8_t* pay; const uint8_t* scl; int Ne, K, rows_total;   // rows_total = local experts x Ne
    const uint16_t* A; float* out;
    const int* tiles; int T; const int* uinfo; const float* outer;
    const uint32_t* lut;                                            // [256] byte -> lo | hi << 16 (E2M1 bf16)
    uint16_t* act = nullptr; float gcap = 0.f, ucap = 0.f;          // act != null: fused softcapped SwiGLU epilogue
    int fmt = 0;                                                    // 0 NVFP4 (E4M3 / 16 x outer), 1 MXFP8 (E4M3 x E8M0 / 32)
    bool tiled = false;
    const int* Tdev = nullptr;   // != null: the tile count on the device (T = launch bound; groups past it return)
    int dmode = 0;               // NVFP4 decode: 0 exact bf16((e2m1 sc) outer); 1 bf16(e2m1 sc) (exact) and outer on the sum
                                 // (urakozz's form; not the reference's rounding); 2 TIMING ONLY: no decode (wrong output)
    uint16_t* outb = nullptr;    // EPI 0: != null -> outputs stored as bf16 (RNE) here instead of fp32 in `out` (the
                                 // combine rounds every expert output to bf16 first: same values, half the bytes)
    int rows_tile = 256;         // rows of a tile (the tiles list's row blocks): 256, or 512 = each thread 64 rows (two
                                 // 32-row halves share one decoded weight tile: half the decode work a row, same sums)
    bool pfa = false;            // prefetch the next 128-K step's A rows into L1 (INK_NVES_PFA, set in ink_moe_nv_esimd)
    bool t16 = false;            // ILV kernels: tiles of <= 128 rows run 16 rows a thread (INK_NVES_T16, set in ink_moe_nv_esimd)
    bool nobar = false;          // TIMING ONLY (INK_NVES_NOBAR): no barrier between the ILV steps (wrong output)
};
// TN = n-threads a work-group (each 32 columns): a tile's A rows are read from L2 once per work-group, so a wider
// work-group (TN 4: 128 columns, 32 threads) halves the A traffic of TN 2 (64 columns, 16 threads).
// SPB: three decoded-B buffers and a split barrier a step (decode of the next step beside the other threads' DPAS)
// ILV bit 0: the next step's decode split in four, each quarter inside one 32-K block of this step's DPAS (one basic
// block: the compiler overlaps the SLM table reads and the conversions with the DPAS); bit 1: the next 32 K's A rows
// prefetched into L1 a 32-K block ahead (urakozz's PF_A).  Same decoded words, same DPAS chains.
template <int F, int EPI, bool Tiled = false, int TN = 2, int RBH = 1, bool SPB = false, int ILV = 0>
static sycl::event ink_moe_nv_es_impl(sycl::queue& q, const InkNvEsArgs& g) {
    static_assert(!Tiled || F == 0);
    constexpr int MC2E = 256 * RBH, MT = 32 * RBH, TMT = MC2E / MT, TNT = TN, TPW = TMT * TNT;
    constexpr int NRB = 4 * RBH;                // 8-row blocks a thread
    constexpr int CG = 2 * TNT;                 // 16-column groups per work-group
    constexpr int STEP = 4 * CG * 2 * 512;      // bytes of decoded B per 128 K
    constexpr int NC = 4 * CG / TPW;            // (32-K block, group) pairs a thread decodes
    static_assert(NC * TPW == 4 * CG, "decode pairs must split evenly");
    const int nG = g.Ne / (32 * TNT);
    return q.submit([&](sycl::handler& h) {
        const InkNvEsArgs a = g;
        h.parallel_for<InkMoeNvEs<F, EPI, Tiled, TN, RBH, SPB, ILV>>(sycl::nd_range<1>(size_t(a.T) * nG * TPW, TPW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bfx = sycl::ext::oneapi::bfloat16;
            constexpr auto PFH = sycl::ext::oneapi::experimental::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
            // ILV bit 4: three decoded buffers and a split barrier (signal after the next step's last decode quarter)
            constexpr bool SPL = (ILV & 16) != 0;
            es::slm_init<1024 + ((SPB || SPL) ? 3 : 2) * STEP>();
            const int lid = int(it.get_local_id(0));
            const int grp = int(it.get_group(0));
            const int t = grp / nG, ng = grp % nG;
            if (a.Tdev && t >= *a.Tdev) return;   // the device-built plan has fewer tiles than the bound (whole group)
            const int u = a.tiles[2 * t], mb = a.tiles[2 * t + 1];
            const int el = a.uinfo[3 * u], M = a.uinfo[3 * u + 2];
            const int64_t rbase = a.uinfo[3 * u + 1];
            const float o = a.outer[u];
            if (lid < 8) es::slm_block_store<uint32_t, 32>(lid * 128, es::block_load<uint32_t, 32>(a.lut + lid * 32));
            const int ti = lid / TNT, tj = lid % TNT;
            // a 512-row tile holding <= 256 rows (most experts of a 4K chunk): 32 rows a thread, so all 8 m-threads run
            // DPAS instead of half of them (the same rows' sums, computed by another thread)
            // and <= 128 rows (a 1-2K chunk's experts; INK_NVES_T16, default on): 16 rows a thread (two 8-row blocks)
            const int trows = M - mb * MC2E;
            const bool t16 = RBH == 2 && ILV != 0 && a.t16 && trows <= 128;
            const bool t32 = RBH == 2 && trows <= 256;
            const int mtr = t16 ? 16 : (t32 ? 32 : MT), nrbmax = mtr / 8;
            const int m0 = mb * MC2E + ti * mtr;
            const bool active = m0 < M;
            const int nrb0 = (M - m0 + 7) / 8, nrb = nrb0 < nrbmax ? nrb0 : nrbmax;
            const bfx* Ae = reinterpret_cast<const bfx*>(a.A) + size_t(rbase) * a.K;
            const unsigned AW = unsigned(a.K) * 2 - 1, AH = unsigned(M) - 1;
            const uint32_t* payw = reinterpret_cast<const uint32_t*>(a.pay);
            const unsigned PW = unsigned(F == 0 ? a.K / 2 : a.K) - 1, PH = unsigned(a.rows_total) - 1, PP = PW;
            const uint32_t* sclw = reinterpret_cast<const uint32_t*>(a.scl);
            const unsigned SB = unsigned(a.K) / (F == 0 ? 16 : 32);   // scale bytes a row
            const es::simd<uint32_t, 16> iv(0, 1);
            es::barrier();
            es::simd<float, NRB * 2 * 128> acc = 0.0f;
            const int nsteps = a.K / 128;
            constexpr int TWN = F == 0 ? 64 : 128, SWN = F == 0 ? 32 : 16;
            es::simd<uint32_t, TWN * NC> tw;   // payload [4 | 8 dwords][16 rows] a pair
            es::simd<uint32_t, SWN * NC> sw;   // scale dwords: NVFP4 [2][16 rows] (8 x 16-K blocks), MXFP8 [16 rows] (4 x 32-K)
            auto fetch = [&](int st) SYCL_ESIMD_FUNCTION {
                const int k1 = st * 128;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = lid + i * TPW, mxc = c / CG, cg = c % CG;
                    const int nbc = ng * TNT + (cg >> 1);
                    const int rh = el * a.Ne + nbc * 32 + (cg & 1) * 16;
                    if constexpr (Tiled) {
                        const auto* tile = payw + ink::expert_tile_offset(rh, k1, a.K, 16);
                        const auto* scales = sclw + ink::expert_tile_offset(rh, k1, a.K, 2);
                        tw.template select<64, 1>(64 * i) = es::block_load<uint32_t, 64>(tile + 64 * mxc);
                        sw.template select<32, 1>(32 * i) = es::block_load<uint32_t, 32>(scales);
                        // step st + 2's words into L1 now: with the decode interleaved into the DPAS (ILV 1) a step's
                        // words are loaded right before their decode, so the load would otherwise wait for DRAM
                        if (st + 2 < nsteps) {
                            es::prefetch<uint32_t, 64>(payw + ink::expert_tile_offset(rh, k1 + 256, a.K, 16) + 64 * mxc, 0, PFH);
                            es::prefetch<uint32_t, 32>(sclw + ink::expert_tile_offset(rh, k1 + 256, a.K, 2), 0, PFH);
                        }
                    } else if constexpr (F == 0) {
                        tw.template select<64, 1>(64 * i) = es::load_2d<uint32_t, 4, 16, 1, true, false>(payw, PW, PH, PP, (k1 + 32 * mxc) / 8, rh);
                        const es::simd<uint32_t, 16> so = (iv + unsigned(rh)) * SB + unsigned(k1 / 16);
                        sw.template select<16, 1>(32 * i) = es::gather<uint32_t, 16>(sclw, so);
                        sw.template select<16, 1>(32 * i + 16) = es::gather<uint32_t, 16>(sclw, so + 4u);
                        if (mxc == 0 && st + 2 < nsteps) es::prefetch_2d<uint32_t, 16, 16>(payw, PW, PH, PP, (st + 2) * 16, rh, PFH);
                    } else {
                        tw.template select<128, 1>(128 * i) = es::load_2d<uint32_t, 8, 16, 1, true, false>(payw, PW, PH, PP, (k1 + 32 * mxc) / 4, rh);
                        const es::simd<uint32_t, 16> so = (iv + unsigned(rh)) * SB + unsigned(k1 / 32);
                        sw.template select<16, 1>(16 * i) = es::gather<uint32_t, 16>(sclw, so);
                        if (mxc < 2 && st + 2 < nsteps) es::prefetch_2d<uint32_t, 16, 16>(payw, PW, PH, PP, (st + 2) * 32 + mxc * 16, rh, PFH);
                    }
                }
            };
            // TIMING ONLY (wrong output): 2 no decode, 4 no DPAS, 5 zero A instead of its loads
            const bool dm1 = F == 0 && a.dmode == 1, dskip = a.dmode == 2, nodp = a.dmode == 4, noa = a.dmode == 5;
            const bool hwcvt = a.dmode != 3;   // INK_NVES_DMODE=3: the bit-formula rounding (old)
            const bool pfa = a.pfa;   // prefetch the next step's A rows
            // the decode's rounding mode is a compile-time constant (DMc): a run-time branch per 32 values split the
            // decode into 16 basic blocks and serialized its SLM table reads
            auto decode_t = [&](int st, auto DMc) SYCL_ESIMD_FUNCTION {
                constexpr int DM = decltype(DMc)::value;   // 0 hardware RNE (exact), 1 urakozz's form, 3 bit formula
                const unsigned base = 1024u + unsigned(SPB ? st % 3 : st & 1) * STEP;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int cidx = lid + i * TPW, mxc = cidx / CG, cg = cidx % CG;
                    es::simd<uint32_t, 256> vb;
                    if constexpr (F == 1) {
                        // E4M3 byte -> fp16 bits (value x 2^-8, exact incl. subnormals), x 2^(x - 127 + 8), RNE to bf16 (exact)
                        const es::simd<uint32_t, 16> xb = (es::simd<uint32_t, 16>(sw.template select<16, 1>(16 * i)) >> (8 * mxc)) & 0xFFu;
                        es::simd<uint32_t, 16> sbits = (xb + 8u) << 23;
                        const es::simd<float, 16> s16 = sbits.template bit_cast_view<float>().read();
#pragma unroll
                        for (int dw = 0; dw < 8; ++dw) {
                            const es::simd<uint32_t, 16> wx = tw.template select<16, 1>(128 * i + dw * 16);
#pragma unroll
                            for (int hf = 0; hf < 2; ++hf) {
                                const es::simd<uint32_t, 16> w = hf ? es::simd<uint32_t, 16>(wx >> 16) : wx;
                                es::simd<uint32_t, 16> hp = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
                                es::simd<float, 32> f = es::simd<float, 32>(hp.template bit_cast_view<sycl::half>().read());
                                f.template select<16, 2>(0) = es::simd<float, 16>(f.template select<16, 2>(0)) * s16;
                                f.template select<16, 2>(1) = es::simd<float, 16>(f.template select<16, 2>(1)) * s16;
                                es::simd<bfx, 32> bb(f);
                                vb.template select<16, 1>((2 * dw + hf) * 16) = bb.template bit_cast_view<uint32_t>().read();
                            }
                        }
                    } else
#pragma unroll
                    for (int hk = 0; hk < 2; ++hk) {
                        const int sbyte = 2 * mxc + hk;   // 16-K block within the 128-K step
                        es::simd<uint32_t, 16> ev = (es::simd<uint32_t, 16>(sw.template select<16, 1>(32 * i + 16 * (sbyte >> 2))) >> (8 * (sbyte & 3))) & 0xFFu;
                        // E4M3 -> fp32 (normal and subnormal; NaN code not produced by the checkpoint)
                        const es::simd<uint32_t, 16> ee = (ev >> 3) & 15u, mm = ev & 7u;
                        es::simd<uint32_t, 16> nb = ((ee + 120u) << 23) | (mm << 20);
                        es::simd<float, 16> s16 = nb.template bit_cast_view<float>().read();
                        es::simd<float, 16> sub = es::simd<float, 16>(mm) * (1.f / 512.f);
                        s16.merge(sub, ee == 0u);
#pragma unroll
                        for (int kp = 0; kp < 8; ++kp) {
                            const int dw = 2 * hk + (kp >> 2);
                            es::simd<uint32_t, 16> wx = tw.template select<16, 1>(64 * i + dw * 16);
                            const int j = kp & 3;
                            es::simd<uint32_t, 16> addr = j == 0 ? ((wx << 2) & 0x3FCu) : ((wx >> (8 * j - 2)) & 0x3FCu);
                            es::simd<uint32_t, 16> p = es::slm_gather<uint32_t, 16>(addr);
                            es::simd<uint32_t, 16> lo = p << 16, hi = p & 0xFFFF0000u;
                            if constexpr (DM == 1) {   // E2M1 x E4M3 has <= 6 significant bits: exact in bf16, truncation is the value
                                es::simd<float, 16> lof = lo.template bit_cast_view<float>().read() * s16;
                                es::simd<float, 16> hif = hi.template bit_cast_view<float>().read() * s16;
                                const es::simd<uint32_t, 16> lu = lof.template bit_cast_view<uint32_t>().read() >> 16;
                                const es::simd<uint32_t, 16> hu = hif.template bit_cast_view<uint32_t>().read() & 0xFFFF0000u;
                                vb.template select<16, 1>((hk * 8 + kp) * 16) = hu | lu;
                            } else if constexpr (DM == 0) {
                                // the hardware's fp32 -> bf16 conversion (round to nearest even = the bit formula below
                                // for these finite values), lo / hi interleaved = the word's low / high half
                                es::simd<float, 32> f;
                                f.template select<16, 2>(0) = (lo.template bit_cast_view<float>().read() * s16) * o;
                                f.template select<16, 2>(1) = (hi.template bit_cast_view<float>().read() * s16) * o;
                                es::simd<bfx, 32> bb(f);
                                vb.template select<16, 1>((hk * 8 + kp) * 16) = bb.template bit_cast_view<uint32_t>().read();
                            } else {
                                es::simd<float, 16> lof = (lo.template bit_cast_view<float>().read() * s16) * o;
                                es::simd<float, 16> hif = (hi.template bit_cast_view<float>().read() * s16) * o;
                                es::simd<uint32_t, 16> lu = lof.template bit_cast_view<uint32_t>().read();
                                es::simd<uint32_t, 16> hu = hif.template bit_cast_view<uint32_t>().read();
                                lu = (lu + 0x7FFFu + ((lu >> 16) & 1u)) >> 16;
                                hu = (hu + 0x7FFFu + ((hu >> 16) & 1u)) & 0xFFFF0000u;
                                vb.template select<16, 1>((hk * 8 + kp) * 16) = hu | lu;
                            }
                        }
                    }
                    es::slm_block_store<uint32_t, 256>(base + unsigned((mxc * CG + cg) * 2) * 512u, vb);
                }
            };
            auto decode = [&](int st) SYCL_ESIMD_FUNCTION {
                if (dskip) return;
                if (F == 1 || (hwcvt && !dm1)) decode_t(st, std::integral_constant<int, 0>{});
                else if (dm1) decode_t(st, std::integral_constant<int, 1>{});
                else decode_t(st, std::integral_constant<int, 3>{});
            };
            // one 128-K step's DPAS of this thread's rows from decoded buffer `buf`
            auto dpas_step = [&](int s, int buf) SYCL_ESIMD_FUNCTION {
                const unsigned base = 1024u + unsigned(buf) * STEP;
                if (pfa && s + 1 < a.K / 128) {   // the next step's A rows into L1 (urakozz's PF_A): 64-byte x 32-row blocks
#pragma unroll
                    for (int hb = 0; hb < RBH; ++hb) {
                        if (hb > 0 && nrb <= 4 * hb) continue;
#pragma unroll
                        for (int kq = 0; kq < 4; ++kq)
                            es::prefetch_2d<bfx, 32, 32, 1>(Ae, AW, AH, AW, (s + 1) * 128 + 32 * kq, m0 + 32 * hb, PFH);
                    }
                }
                // B of both 16-column groups read from SLM once per 32 K (was once per 32-row half), and no branch
                // between DPAS: a 32-row half runs all four 8-row blocks (rows past the expert read zeros from the
                // clamped A surface and are never stored).  Each accumulator keeps its chain: same sums, same bits.
#pragma unroll 1
                for (int mx = 0; mx < 4; ++mx) {
                    const int kk = s * 128 + 32 * mx;
                    if constexpr ((ILV & 2) != 0)
#pragma unroll
                        for (int hb = 0; hb < RBH; ++hb) es::prefetch_2d<bfx, 32, 32, 1>(Ae, AW, AH, AW, kk + 32, m0 + 32 * hb, PFH);
                    es::simd<uint32_t, 512> vb;
                    vb.template select<256, 1>(0) = es::slm_block_load<uint32_t, 256>(base + unsigned((mx * CG + tj * 2) * 2) * 512u);
                    vb.template select<256, 1>(256) = es::slm_block_load<uint32_t, 256>(base + unsigned((mx * CG + tj * 2 + 1) * 2) * 512u);
#pragma unroll
                    for (int hb = 0; hb < RBH; ++hb) {
                        if (hb > 0 && nrb <= 4 * hb) continue;   // no rows in this 32-row half
                        // TIMING ONLY INK_NVES_DMODE=5: rows outside the surface (zeros, no branch here)
                        es::simd<bfx, 1024> av = es::load_2d<bfx, 16, 32, 2>(Ae, AW, AH, AW, kk, m0 + 32 * hb + (noa ? (1 << 22) : 0));
                        // k16 half outer: 8 independent DPAS in a row; each accumulator still takes half 0 then half 1
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                const es::simd<bfx, 256> bk = vb.template select<128, 1>(256 * hh + 128 * kh).template bit_cast_view<bfx>().read();
#pragma unroll
                                for (int rb = 0; rb < 4; ++rb) {
                                    const int ab = ((4 * hb + rb) * 2 + hh) * 128;
                                    const es::simd<bfx, 128> ak = av.template select<128, 1>(512 * kh + rb * 128);
                                    acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                        es::simd<float, 128>(acc.template select<128, 1>(ab)), bk, ak);
                                }
                            }
                    }
                }
            };
            // quarter q of decode(st) (exact hardware rounding, the DM 0 form; MXFP8 its only form): F 0 = 16-K block
            // q >> 1, code pairs (q & 1) 4 .. + 3; F 1 = dwords 2q, 2q + 1.  Words 64 q .. 64 q + 63 of the pair's image.
            auto decode_part = [&](int st, auto Qc) SYCL_ESIMD_FUNCTION {
                constexpr int qp = decltype(Qc)::value;
                const unsigned base = 1024u + unsigned(SPL ? st % 3 : st & 1) * STEP;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int cidx = lid + i * TPW, mxc = cidx / CG, cg = cidx % CG;
                    es::simd<uint32_t, 64> vq;
                    if constexpr (F == 1) {
                        const es::simd<uint32_t, 16> xb = (es::simd<uint32_t, 16>(sw.template select<16, 1>(16 * i)) >> (8 * mxc)) & 0xFFu;
                        es::simd<uint32_t, 16> sbits = (xb + 8u) << 23;
                        const es::simd<float, 16> s16 = sbits.template bit_cast_view<float>().read();
#pragma unroll
                        for (int d2 = 0; d2 < 2; ++d2) {
                            const es::simd<uint32_t, 16> wx = tw.template select<16, 1>(128 * i + (2 * qp + d2) * 16);
#pragma unroll
                            for (int hf = 0; hf < 2; ++hf) {
                                const es::simd<uint32_t, 16> w = hf ? es::simd<uint32_t, 16>(wx >> 16) : wx;
                                es::simd<uint32_t, 16> hp = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
                                es::simd<float, 32> f = es::simd<float, 32>(hp.template bit_cast_view<sycl::half>().read());
                                f.template select<16, 2>(0) = es::simd<float, 16>(f.template select<16, 2>(0)) * s16;
                                f.template select<16, 2>(1) = es::simd<float, 16>(f.template select<16, 2>(1)) * s16;
                                es::simd<bfx, 32> bb(f);
                                vq.template select<16, 1>((2 * d2 + hf) * 16) = bb.template bit_cast_view<uint32_t>().read();
                            }
                        }
                    } else {
                        constexpr int hk = qp >> 1, kp0 = (qp & 1) * 4;
                        const int sbyte = 2 * mxc + hk;
                        es::simd<uint32_t, 16> ev = (es::simd<uint32_t, 16>(sw.template select<16, 1>(32 * i + 16 * (sbyte >> 2))) >> (8 * (sbyte & 3))) & 0xFFu;
                        const es::simd<uint32_t, 16> ee = (ev >> 3) & 15u, mm = ev & 7u;
                        es::simd<uint32_t, 16> nb = ((ee + 120u) << 23) | (mm << 20);
                        es::simd<float, 16> s16 = nb.template bit_cast_view<float>().read();
                        es::simd<float, 16> sub = es::simd<float, 16>(mm) * (1.f / 512.f);
                        s16.merge(sub, ee == 0u);
                        if constexpr ((ILV & 4) != 0) {
                            // no table: a code byte's two E2M1 nibbles placed as fp16 bits (s.ee.m -> sign 15, ee.m at
                            // bits 11..9: = E2M1 x 2^-14 exactly, the e = 0 code an fp16 subnormal), the hardware's fp16 ->
                            // fp32 conversion, x (scale x 2^14) = E2M1 x scale exactly, x outer, RNE to bf16 = the table path
                            es::simd<float, 32> s32;
                            s32.template select<16, 2>(0) = s16 * 16384.f;
                            s32.template select<16, 2>(1) = s16 * 16384.f;
#pragma unroll
                            for (int k4 = 0; k4 < 4; ++k4) {
                                const int kp = kp0 + k4, dw = 2 * hk + (kp >> 2), j = kp & 3;
                                const es::simd<uint32_t, 16> wx = tw.template select<16, 1>(64 * i + dw * 16);
                                const es::simd<uint32_t, 16> t = j == 0 ? wx : es::simd<uint32_t, 16>(wx >> (8 * j));
                                es::simd<uint32_t, 16> hp = ((t & 0x7u) << 9) | ((t & 0x8u) << 12) | ((t & 0x70u) << 21) | ((t & 0x80u) << 24);
                                es::simd<float, 32> f = es::simd<float, 32>(hp.template bit_cast_view<sycl::half>().read());
                                f = (f * s32) * o;
                                es::simd<bfx, 32> bb(f);
                                vq.template select<16, 1>(k4 * 16) = bb.template bit_cast_view<uint32_t>().read();
                            }
                        } else
#pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int kp = kp0 + k4, dw = 2 * hk + (kp >> 2), j = kp & 3;
                            es::simd<uint32_t, 16> wx = tw.template select<16, 1>(64 * i + dw * 16);
                            es::simd<uint32_t, 16> addr = j == 0 ? ((wx << 2) & 0x3FCu) : ((wx >> (8 * j - 2)) & 0x3FCu);
                            es::simd<uint32_t, 16> p = es::slm_gather<uint32_t, 16>(addr);
                            es::simd<uint32_t, 16> lo = p << 16, hi = p & 0xFFFF0000u;
                            es::simd<float, 32> f;
                            f.template select<16, 2>(0) = (lo.template bit_cast_view<float>().read() * s16) * o;
                            f.template select<16, 2>(1) = (hi.template bit_cast_view<float>().read() * s16) * o;
                            es::simd<bfx, 32> bb(f);
                            vq.template select<16, 1>(k4 * 16) = bb.template bit_cast_view<uint32_t>().read();
                        }
                    }
                    es::slm_block_store<uint32_t, 64>(base + unsigned((mxc * CG + cg) * 2) * 512u + 256u * qp, vq);
                }
            };
            // dpas_step with decode(s + 1) interleaved (DECc true) -- the 32-K blocks unrolled so each quarter is static
            auto dpas_il = [&](int s, int buf, auto DECc) SYCL_ESIMD_FUNCTION {
                constexpr bool DEC = decltype(DECc)::value;
                const unsigned base = 1024u + unsigned(buf) * STEP;
                auto mxb = [&](auto MXc) SYCL_ESIMD_FUNCTION {
                    constexpr int mx = decltype(MXc)::value;
                    const int kk = s * 128 + 32 * mx;
                    if constexpr ((ILV & 2) != 0)
#pragma unroll
                        for (int hb = 0; hb < RBH; ++hb) es::prefetch_2d<bfx, 32, 32, 1>(Ae, AW, AH, AW, kk + 32, m0 + 32 * hb, PFH);
                    es::simd<uint32_t, 512> vb;
                    vb.template select<256, 1>(0) = es::slm_block_load<uint32_t, 256>(base + unsigned((mx * CG + tj * 2) * 2) * 512u);
                    vb.template select<256, 1>(256) = es::slm_block_load<uint32_t, 256>(base + unsigned((mx * CG + tj * 2 + 1) * 2) * 512u);
                    auto half = [&](int hb, es::simd<bfx, 1024>& av, auto NRc) SYCL_ESIMD_FUNCTION {
                        constexpr int NR = decltype(NRc)::value;   // 8-row blocks: 4 (32-row half) or 2 (16-row thread)
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                const es::simd<bfx, 256> bk = vb.template select<128, 1>(256 * hh + 128 * kh).template bit_cast_view<bfx>().read();
#pragma unroll
                                for (int rb = 0; rb < NR; ++rb) {
                                    const int ab = ((4 * hb + rb) * 2 + hh) * 128;
                                    const es::simd<bfx, 128> ak = av.template select<128, 1>(512 * kh + rb * 128);
                                    acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                        es::simd<float, 128>(acc.template select<128, 1>(ab)), bk, ak);
                                }
                            }
                    };
                    // SPL: after the step's last decode quarter (mx 3) the thread's writes are fenced and it signals
                    auto sig = [&]() SYCL_ESIMD_FUNCTION {
                        if constexpr (SPL && DEC && mx == 3) {
                            namespace esx = sycl::ext::intel::experimental::esimd;
                            es::fence<es::memory_kind::local>();
                            esx::split_barrier<esx::split_barrier_action::signal>();
                        }
                    };
                    if (t16) {   // whole blocks per mode: the decode quarter shares a basic block with the DPAS
                        es::simd<bfx, 1024> av = es::load_2d<bfx, 16, 32, 2>(Ae, AW, AH, AW, kk, m0);
                        if constexpr (DEC) decode_part(s + 1, MXc);
                        sig();
                        half(0, av, std::integral_constant<int, 2>{});
                    } else {
                        {
                            es::simd<bfx, 1024> av = es::load_2d<bfx, 16, 32, 2>(Ae, AW, AH, AW, kk, m0);
                            if constexpr (DEC) decode_part(s + 1, MXc);
                            sig();
                            half(0, av, std::integral_constant<int, 4>{});
                        }
#pragma unroll
                        for (int hb = 1; hb < RBH; ++hb)
                            if (nrb > 4 * hb) {
                                es::simd<bfx, 1024> av = es::load_2d<bfx, 16, 32, 2>(Ae, AW, AH, AW, kk, m0 + 32 * hb);
                                half(hb, av, std::integral_constant<int, 4>{});
                            }
                    }
                };
                mxb(std::integral_constant<int, 0>{});
                mxb(std::integral_constant<int, 1>{});
                mxb(std::integral_constant<int, 2>{});
                mxb(std::integral_constant<int, 3>{});
            };
            auto decode_all = [&](int st) SYCL_ESIMD_FUNCTION {
                if constexpr ((ILV & 4) != 0) {
                    decode_part(st, std::integral_constant<int, 0>{}); decode_part(st, std::integral_constant<int, 1>{});
                    decode_part(st, std::integral_constant<int, 2>{}); decode_part(st, std::integral_constant<int, 3>{});
                } else decode(st);
            };
            fetch(0);
            decode_all(0);
            if (nsteps > 1) fetch(1);
            es::barrier();
            if constexpr (SPB) {
                // three decoded buffers and a split barrier (urakozz's pf_moe_q4gemm MS > 1 scheme): decode step s + 1,
                // signal, DPAS step s, wait -- a thread's DPAS runs beside the others' decode.  Buffer (s + 1) % 3 was
                // last read by step s - 2's DPAS, which every thread finished before signalling at s - 1 (seen by the
                // wait at s - 1); step s's buffer was written before every thread's signal at s - 1.
                namespace esx = sycl::ext::intel::experimental::esimd;
                for (int s = 0; s < nsteps; ++s) {
                    if (s + 1 < nsteps) {
                        decode(s + 1);
                        if (s + 2 < nsteps) fetch(s + 2);
                    }
                    // the decoded buffer's SLM stores visible before the signal (urakozz's arrive carries
                    // CLK_LOCAL_MEM_FENCE; without it the 11-30 run changed the 58K answer)
                    es::fence<es::memory_kind::local>();
                    esx::split_barrier<esx::split_barrier_action::signal>();
                    if (active && !nodp) dpas_step(s, s % 3);
                    esx::split_barrier<esx::split_barrier_action::wait>();
                }
            } else if constexpr ((ILV & 1) != 0) {   // the dispatcher picks it for the exact decode (DM 0) only
                if constexpr (SPL) {
                    // buffer (s + 1) % 3 is written in step s after every thread signalled step s - 1 (which followed its
                    // DPAS of step s - 1, the buffer's last reader: (s + 1) % 3 == (s - 2) % 3); step s + 1's DPAS reads it
                    // after the wait of step s (every thread signalled after its last write)
                    namespace esx = sycl::ext::intel::experimental::esimd;
                    for (int s = 0; s < nsteps; ++s) {
                        const bool more = s + 1 < nsteps;
                        if (active) {
                            if (more) dpas_il(s, s % 3, std::true_type{});
                            else dpas_il(s, s % 3, std::false_type{});
                        } else if (more) {
                            decode_all(s + 1);
                            es::fence<es::memory_kind::local>();
                            esx::split_barrier<esx::split_barrier_action::signal>();
                        }
                        if (s + 2 < nsteps) fetch(s + 2);
                        if (more) esx::split_barrier<esx::split_barrier_action::wait>();
                    }
                } else
                for (int s = 0; s < nsteps; ++s) {
                    if (active) {
                        if (s + 1 < nsteps) dpas_il(s, s & 1, std::true_type{});
                        else dpas_il(s, s & 1, std::false_type{});
                    } else if (s + 1 < nsteps) decode_all(s + 1);
                    if (s + 2 < nsteps) fetch(s + 2);
                    if (!a.nobar) es::barrier();   // TIMING ONLY a.nobar (INK_NVES_NOBAR): wrong output
                }
            } else {
                for (int s = 0; s < nsteps; ++s) {
                    if (active && !nodp) dpas_step(s, s & 1);
                    if (s + 1 < nsteps) {
                        decode(s + 1);
                        if (s + 2 < nsteps) fetch(s + 2);
                    }
                    es::barrier();
                }
            }
            if (!active) return;
            if (dm1) acc *= o;   // the expert's outer scale on the fp32 sum
            const int nb = ng * TNT + tj;
            if constexpr (EPI == 1) {
                // columns 2i / 2i+1 = gate_i / up_i: act_i = bf((gc tanh(g/gc)) sigmoid(g) (uc tanh(u/uc))), g u = bf(.)
                constexpr float L2E = 1.4426950408889634f;
                uint16_t* Hb = a.act + size_t(rbase) * (a.Ne / 2);
                const unsigned HW = unsigned(a.Ne / 2) * 2 - 1;
                const float gc = a.gcap, uc = a.ucap;
                auto th = [](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION {
                    const es::simd<float, 64> t = es::exp2(es::abs(x) * (-2.0f * 1.4426950408889634f));
                    es::simd<float, 64> r = (1.0f - t) / (1.0f + t);
                    r.merge(-r, x < 0.0f);
                    return r;
                };
#pragma unroll
                for (int rb = 0; rb < NRB; ++rb) {
                    if (rb >= nrb) break;   // rows past the expert, or (32-row threads) the next thread's
                    es::simd<uint16_t, 128> ov;
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        es::simd<float, 128> v = acc.template select<128, 1>((rb * 2 + hh) * 128);
                        es::simd<float, 64> gv = v.template select<64, 2>(0), uv = v.template select<64, 2>(1);
                        gv = es::simd<float, 64>(es::simd<bfx, 64>(gv));
                        uv = es::simd<float, 64>(es::simd<bfx, 64>(uv));
                        const es::simd<float, 64> z = es::exp2(es::abs(gv) * -L2E);
                        es::simd<float, 64> num = 1.0f;
                        num.merge(z, gv < 0.0f);
                        const es::simd<float, 64> r = (gc * th(gv / gc)) * (num / (1.0f + z)) * (uc * th(uv / uc));
                        es::simd<bfx, 64> rb16(r);
                        es::simd<uint16_t, 64> rbits = rb16.template bit_cast_view<uint16_t>().read();
#pragma unroll
                        for (int r8 = 0; r8 < 8; ++r8) ov.template select<8, 1>(r8 * 16 + hh * 8) = rbits.template select<8, 1>(r8 * 8);
                    }
                    es::store_2d<uint16_t, 16, 8>(Hb, HW, AH, HW, nb * 16, m0 + 8 * rb, ov);
                }
            } else if (a.outb) {
                uint16_t* Ob = a.outb + size_t(rbase) * a.Ne;
                const unsigned OW = unsigned(a.Ne) * 2 - 1;
#pragma unroll
                for (int rb = 0; rb < NRB; ++rb)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        if (rb >= nrb) break;
                        es::simd<float, 128> v = acc.template select<128, 1>((rb * 2 + hh) * 128);
                        es::simd<uint32_t, 128> u = v.template bit_cast_view<uint32_t>().read();
                        u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;   // RNE to bf16 (finite values) = the combine's bfr
                        es::store_2d<uint16_t, 16, 8>(Ob, OW, AH, OW, nb * 32 + 16 * hh, m0 + 8 * rb, es::simd<uint16_t, 128>(u));
                    }
            } else {
                float* Oe = a.out + size_t(rbase) * a.Ne;
                const unsigned OW = unsigned(a.Ne) * 4 - 1;
#pragma unroll
                for (int rb = 0; rb < NRB; ++rb)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        if (rb < nrb) es::store_2d<float, 16, 8>(Oe, OW, AH, OW, nb * 32 + 16 * hh, m0 + 8 * rb,
                                                   es::simd<float, 128>(acc.template select<128, 1>((rb * 2 + hh) * 128)));
            }
        });
    });
}
sycl::event ink_moe_nv_esimd(sycl::queue& q, const InkNvEsArgs& g0) {
    static const int pfa_env = std::getenv("INK_NVES_PFA") ? std::atoi(std::getenv("INK_NVES_PFA")) : 0;   // MEASURED 11-30: slower (4,178 -> 3,978 at 4K)
    InkNvEsArgs g = g0;
    g.pfa = pfa_env == 1;
    static const int dm_env = std::getenv("INK_NVES_DMODE") ? std::atoi(std::getenv("INK_NVES_DMODE")) : 0;
    static const bool t16_env = !(std::getenv("INK_NVES_T16") && std::atoi(std::getenv("INK_NVES_T16")) == 0);
    g.t16 = t16_env;
    static const bool nobar_env = std::getenv("INK_NVES_NOBAR") != nullptr;
    g.nobar = nobar_env;
    if (dm_env) g.dmode = dm_env;   // study only: 1 urakozz's rounding, 3 bit formula, 2 / 4 / 5 timing (wrong output)
    // INK_NVES_TN = n-threads a work-group, 2 (64 columns) or 4 (128 columns); Ne must split into 32 x TN columns
    static const int tn_env = std::getenv("INK_NVES_TN") ? std::atoi(std::getenv("INK_NVES_TN")) : 2;
    const bool wide = tn_env == 4 && g.Ne % 128 == 0 && g.rows_tile == 256;   // the 256-row kernels read 256-row tiles only
    if (wide) {
        if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true, 4>(q, g) : ink_moe_nv_es_impl<0, 0, true, 4>(q, g);
        if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1, false, 4>(q, g) : ink_moe_nv_es_impl<1, 0, false, 4>(q, g);
        return g.act ? ink_moe_nv_es_impl<0, 1, false, 4>(q, g) : ink_moe_nv_es_impl<0, 0, false, 4>(q, g);
    }
    // 512-row tiles, 128 columns a work-group: opt-in INK_NVES_TN=4 (MEASURED 11-30 one B70: 4,176 -> 4,122 tok/s at 4K, no
    // gain; an earlier "+10%" was the 256-row kernel reading 512-row tiles = half the rows skipped, fixed above)
    static const int tn512 = std::getenv("INK_NVES_TN") ? std::atoi(std::getenv("INK_NVES_TN")) : 2;
    if (g.rows_tile == 512 && tn512 == 4 && g.Ne % 128 == 0) {   // 512 rows x 128 columns a work-group (32 threads)
        if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true, 4, 2>(q, g) : ink_moe_nv_es_impl<0, 0, true, 4, 2>(q, g);
        if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1, false, 4, 2>(q, g) : ink_moe_nv_es_impl<1, 0, false, 4, 2>(q, g);
        return g.act ? ink_moe_nv_es_impl<0, 1, false, 4, 2>(q, g) : ink_moe_nv_es_impl<0, 0, false, 4, 2>(q, g);
    }
    // INK_NVES_SB=1: split-barrier pipeline -- MEASURED 11-30: +1% one B70 and the 58K document answer CHANGED (the sums
    // should be the same bits: a buffer hazard somewhere), so opt-in for study only
    static const bool sb = std::getenv("INK_NVES_SB") && std::atoi(std::getenv("INK_NVES_SB")) == 1;
    if (g.rows_tile == 512 && sb) {
        if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true, 2, 2, true>(q, g) : ink_moe_nv_es_impl<0, 0, true, 2, 2, true>(q, g);
        if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1, false, 2, 2, true>(q, g) : ink_moe_nv_es_impl<1, 0, false, 2, 2, true>(q, g);
        return g.act ? ink_moe_nv_es_impl<0, 1, false, 2, 2, true>(q, g) : ink_moe_nv_es_impl<0, 0, false, 2, 2, true>(q, g);
    }
    // INK_NVES_IL: 1 decode interleaved into the DPAS blocks, 2 A prefetch a 32-K block ahead, 3 both (exact decode only)
    // MEASURED 12-01 one B70 4K: IL 1 905 -> 882 ms a pass; 2 and 3 slower (the A prefetch costs); 5 = 1 + the table-free
    // NVFP4 decode: 864 -> 847 (default)
    // 21 = 5 + three decoded buffers and a split barrier (signal after the next step's last decode quarter): MEASURED
    // 12-01 one B70 4K 744.9 -> 735.3 ms (default); without any barrier (timing only, INK_NVES_NOBAR) 729
    static const int il_env = std::getenv("INK_NVES_IL") ? std::atoi(std::getenv("INK_NVES_IL")) : 21;
    if (g.rows_tile == 512 && g.dmode == 0 && ((il_env >= 1 && il_env <= 3) || il_env == 5 || il_env == 21)) {
#define INK_IL_CASE(V)                                                                                                      \
        if (il_env == V) {                                                                                                  \
            if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true, 2, 2, false, V>(q, g) : ink_moe_nv_es_impl<0, 0, true, 2, 2, false, V>(q, g); \
            if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1, false, 2, 2, false, V>(q, g) : ink_moe_nv_es_impl<1, 0, false, 2, 2, false, V>(q, g); \
            return g.act ? ink_moe_nv_es_impl<0, 1, false, 2, 2, false, V>(q, g) : ink_moe_nv_es_impl<0, 0, false, 2, 2, false, V>(q, g); \
        }
        INK_IL_CASE(1) INK_IL_CASE(2) INK_IL_CASE(3) INK_IL_CASE(5) INK_IL_CASE(21)
#undef INK_IL_CASE
    }
    if (g.rows_tile == 512) {   // 512-row tiles: each thread 64 rows (two 32-row halves on one decoded weight tile)
        if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true, 2, 2>(q, g) : ink_moe_nv_es_impl<0, 0, true, 2, 2>(q, g);
        if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1, false, 2, 2>(q, g) : ink_moe_nv_es_impl<1, 0, false, 2, 2>(q, g);
        return g.act ? ink_moe_nv_es_impl<0, 1, false, 2, 2>(q, g) : ink_moe_nv_es_impl<0, 0, false, 2, 2>(q, g);
    }
    if (g.tiled) return g.act ? ink_moe_nv_es_impl<0, 1, true>(q, g) : ink_moe_nv_es_impl<0, 0, true>(q, g);
    if (g.fmt == 1) return g.act ? ink_moe_nv_es_impl<1, 1>(q, g) : ink_moe_nv_es_impl<1, 0>(q, g);
    return g.act ? ink_moe_nv_es_impl<0, 1>(q, g) : ink_moe_nv_es_impl<0, 0>(q, g);
}

// ---------------------------------------------------------------------------------------------------------------
// Two-card decode segments without the host in between (INK_SEG_DEV=1): the next segment's first kernel waits until the
// peer's flag for this exchange shows this step's epoch.  The peer copies its partial into our pinned IN slot, then its
// epoch into our flag, on its in-order queue (the flag lands after the data).  The flag is read past the caches (host
// memory over PCIe).  A bounded spin: on a timeout the error word is set and the segment goes on (no hang).
// ---------------------------------------------------------------------------------------------------------------
struct InkBJobs { const uint16_t* W[3]; const uint16_t* X[3]; float* Y[3]; int njobs, N, K, M; int64_t row_bytes; };
struct InkI8Seg { const int8_t* W; const float* S; int Kp; int64_t row_bytes; int M, N, e1, e2; const uint16_t* X[3]; float* Y[3]; };
namespace { class InkSegWait; }
sycl::event ink_seg_wait(sycl::queue& q, const uint32_t* flag, const uint32_t* epoch, uint32_t* err) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<InkSegWait>(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            constexpr auto UC = sycl::ext::oneapi::experimental::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                                            es::cache_hint_L2<es::cache_hint::uncached>};
            const es::simd<uint32_t, 4> e = es::block_load<uint32_t, 4>(epoch);
            const uint32_t want = e[0];
            // a timeout is sticky: every later wait returns at once (wrong output, but never a hung card)
            const es::simd<uint32_t, 4> bad = es::block_load<uint32_t, 4>(err, UC);
            if (bad[0] != 0u) return;
            uint32_t last = 0;
            // the GPU may keep host lines in its caches: drop clean lines before every look, and once more after the
            // flag is seen (the peer's partial, written before the flag, is then read fresh by the next kernels)
            for (int it = 0; it < (1 << 20); ++it) {
                es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
                const es::simd<uint32_t, 4> v = es::block_load<uint32_t, 4>(flag, UC);
                last = v[0];
                if (int(last - want) >= 0) {
                    es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
                    return;
                }
            }
            es::simd<uint32_t, 4> r(1u);   // {1, the flag's last value, the wanted epoch, 0}
            r[1] = last;
            r[2] = want;
            r[3] = 0u;
            es::block_store<uint32_t, 4>(err, r);
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Fewer decode launches, the same sums.  (1) ink_bf16_smallm_jobs: GRIMOIRE's bf16_smallm_impl<1> (src/gemm_fast.cpp)
// over up to three jobs of one shape (the gates' low rows: one weight / input / output per job) in one launch -- each
// job's tiles run exactly the single launch's plan (KS, kc, TPT from N and K).  (2) ink_i8_smallm_seg: fp8_smallm_impl
// <1, true> (src/int4_smallm.hpp) over the three attention projection segments of one INT8 weight, each segment with
// its own input and output -- a 16-row tile never crosses a segment, and the caller checks the single launches' plan
// (< 1024 tiles, K < 12288) so KS / kc are theirs.
// ---------------------------------------------------------------------------------------------------------------
namespace { template <int RBN> class InkBf16Jobs; template <int RBN, int TMAX> class InkI8SegK; }
template <int RBN>
static sycl::event ink_bf16_jobs_impl(sycl::queue& q, const InkBJobs& a, int KS, int kc, int TPT) {
    constexpr int CT = 16;
    constexpr int TMAX = RBN <= 2 ? 32 : 16;   // threads a work-group the reduction's local memory holds
    const int N = a.N, K = a.K, M = a.M;
    const int tiles = N / CT;
    const int groups = (tiles + TPT - 1) / TPT;
    const unsigned PW = unsigned(K) * 2 - 1, PH = unsigned(N) - 1, PP = unsigned(a.row_bytes) - 1;
    const unsigned XW = unsigned(K) * 2 - 1, XH = unsigned(M) - 1;
    const unsigned YW = unsigned(N) * 4 - 1;
    const InkBJobs A = a;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<InkBf16Jobs<RBN>>(sycl::nd_range<1>(size_t(groups) * A.njobs * TPT * KS, size_t(TPT) * KS),
                                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bf = sycl::ext::oneapi::bfloat16;
            es::slm_init<TMAX * RBN * 128 * 4>();
            const int g = int(it.get_group(0)), job = g / groups, gl = g % groups;
            const uint32_t* payw = reinterpret_cast<const uint32_t*>(job == 0 ? A.W[0] : (job == 1 ? A.W[1] : A.W[2]));
            const bf* X = reinterpret_cast<const bf*>(job == 0 ? A.X[0] : (job == 1 ? A.X[1] : A.X[2]));
            float* Y = job == 0 ? A.Y[0] : (job == 1 ? A.Y[1] : A.Y[2]);
            const int lid = int(it.get_local_id(0));
            const int tw = lid / KS, ks = lid % KS;
            const int tile = gl * TPT + tw;
            const bool live = tile < tiles;
            const int n0 = (live ? tile : 0) * CT;
            const int kb = ks * kc;
            const int ke = kb + kc < K ? kb + kc : K;
            constexpr auto PFH = sycl::ext::oneapi::experimental::properties{
                es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
            es::simd<float, RBN * 128> acc = 0.0f;
            if (live) {
                for (int k = kb; k < ke; k += 32) {
                    if (k + 64 < ke)
                        es::prefetch_2d<uint32_t, 16, CT>(payw, PW, PH, PP, (k + 64) / 2, n0, PFH);
                    es::simd<uint32_t, 128> b0 = es::load_2d<uint32_t, 8, CT, 1, true, false>(payw, PW, PH, PP, k / 2, n0);
                    es::simd<uint32_t, 128> b1 = es::load_2d<uint32_t, 8, CT, 1, true, false>(payw, PW, PH, PP, k / 2 + 8, n0);
#pragma unroll
                    for (int rb = 0; rb < RBN; ++rb) {
                        es::simd<bf, 128> a0 = es::load_2d<bf, 16, 8>(X, XW, XH, XW, k, rb * 8);
                        es::simd<bf, 128> a1 = es::load_2d<bf, 16, 8>(X, XW, XH, XW, k + 16, rb * 8);
                        es::simd<float, 128> c = acc.template select<128, 1>(rb * 128);
                        c = xmx::dpas<8, 8, float, float, bf, bf>(c, b0.template bit_cast_view<bf>().read(), a0);
                        c = xmx::dpas<8, 8, float, float, bf, bf>(c, b1.template bit_cast_view<bf>().read(), a1);
                        acc.template select<128, 1>(rb * 128) = c;
                    }
                }
            }
            if (KS > 1) {   // the split-K partials through local memory, 128 floats a block op
#pragma unroll
                for (int rb = 0; rb < RBN; ++rb)
                    es::slm_block_store<float, 128>((lid * RBN + rb) * 128 * 4, es::simd<float, 128>(acc.template select<128, 1>(rb * 128)));
                es::barrier();
                if (ks != 0 || !live) return;
                for (int i = 1; i < KS; ++i)
#pragma unroll
                    for (int rb = 0; rb < RBN; ++rb)
                        acc.template select<128, 1>(rb * 128) += es::slm_block_load<float, 128>(((tw * KS + i) * RBN + rb) * 128 * 4);
            } else if (!live) {
                return;
            }
#pragma unroll
            for (int rb = 0; rb < RBN; ++rb)
                es::store_2d<float, 16, 8>(Y, YW, XH, YW, n0, rb * 8, es::simd<float, 128>(acc.template select<128, 1>(rb * 128)));
        });
    });
}

sycl::event ink_bf16_smallm_jobs(sycl::queue& q, const InkBJobs& a) {
    const int N = a.N, K = a.K;
    const int tiles = N / 16;
    int KS = 1;   // bf16_smallm_impl's plan (src/gemm_fast.cpp): the same sums a row for any row count
    while (KS < 16 && tiles * KS < 4096 && K / (KS * 2) >= 64) KS *= 2;
    int kc = (K + KS - 1) / KS;
    kc = (kc + 31) / 32 * 32;
    KS = (K + kc - 1) / kc;
    int TPT = 1;
    while (TPT * KS < 8 && TPT * 2 * KS <= 32) TPT *= 2;
    const int RBN = (a.M + 7) / 8;
    if (RBN > 2 && TPT * KS > 16) {   // a wide reduction: 16-row launches (each the same plan)
        sycl::event ev;
        for (int r0 = 0; r0 < a.M; r0 += 16) {
            InkBJobs b = a;
            b.M = std::min(16, a.M - r0);
            for (int j = 0; j < 3; ++j) { b.X[j] = a.X[j] + size_t(r0) * K; b.Y[j] = a.Y[j] + size_t(r0) * N; }
            ev = b.M > 8 ? ink_bf16_jobs_impl<2>(q, b, KS, kc, TPT) : ink_bf16_jobs_impl<1>(q, b, KS, kc, TPT);
        }
        return ev;
    }
    switch (RBN) {
        case 1: return ink_bf16_jobs_impl<1>(q, a, KS, kc, TPT);
        case 2: return ink_bf16_jobs_impl<2>(q, a, KS, kc, TPT);
        case 3: case 4: return ink_bf16_jobs_impl<4>(q, a, KS, kc, TPT);
        case 5: case 6: case 7: case 8: return ink_bf16_jobs_impl<8>(q, a, KS, kc, TPT);
        default: throw std::runtime_error("ink_bf16_smallm_jobs: 1..64 rows");
    }
}

// RBN row blocks of 8 (rows M <= 8 RBN): every weight tile decoded once for all rows; each row block runs the
// single-block plan (KS, kc, TPT from N and K only), so a row's sums do not depend on RBN or on the other rows
template <int RBN, int TMAX = 12>   // TMAX: threads a work-group whose split-K partials local memory holds
static sycl::event ink_i8_rows_impl(sycl::queue& q, const InkI8Seg& a, int KS, int kc, int TPT) {
    constexpr int CT = 16;
    const int N = a.N, K = a.Kp, tiles = N / CT;
    const int groups = (tiles + TPT - 1) / TPT;
    const unsigned PW = unsigned(K) - 1, PH = unsigned(N) - 1, PP = unsigned(a.row_bytes) - 1;
    const unsigned XW = unsigned(K) * 2 - 1, XH = unsigned(a.M) - 1;
    const InkI8Seg A = a;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<InkI8SegK<RBN, TMAX>>(sycl::nd_range<1>(size_t(groups) * TPT * KS, size_t(TPT) * KS),
                                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bf = sycl::ext::oneapi::bfloat16;
            es::slm_init<TMAX * RBN * 128 * 4>();   // the split-K partials: threads x RBN blocks
            const uint32_t* payw = reinterpret_cast<const uint32_t*>(A.W);
            const int lid = int(it.get_local_id(0));
            const int tw = lid / KS, ks = lid % KS;
            const int tile = int(it.get_group(0)) * TPT + tw;
            const bool live = tile < tiles;
            const int n0 = (live ? tile : 0) * CT;
            const int sg = n0 < A.e1 ? 0 : (n0 < A.e2 ? 1 : 2);
            const bf* X = reinterpret_cast<const bf*>(sg == 0 ? A.X[0] : (sg == 1 ? A.X[1] : A.X[2]));
            const int kb = ks * kc;
            const int ke = kb + kc < K ? kb + kc : K;
            constexpr auto PFH = sycl::ext::oneapi::experimental::properties{
                es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
            es::simd<float, RBN * 128> acc = 0.0f;
            if (live) {
                for (int k = kb; k < ke; k += 128) {
                    if (k + 128 < ke) {
                        es::prefetch_2d<uint32_t, 16, CT>(payw, PW, PH, PP, (k + 128) / 4, n0, PFH);
                        es::prefetch_2d<uint32_t, 16, CT>(payw, PW, PH, PP, (k + 128) / 4 + 16, n0, PFH);
                    }
                    es::simd<uint32_t, 8 * CT> tq[4];
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4) tq[s4] = es::load_2d<uint32_t, 8, CT, 1, true, false>(payw, PW, PH, PP, k / 4 + 8 * s4, n0);
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4) {
                        const int kk = k + 32 * s4;
                        es::simd<uint32_t, 128> vb[2];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const es::simd<uint32_t, 16> wv = tq[s4].template select<16, 1>(j * CT);
#pragma unroll
                            for (int qb = 0; qb < 2; ++qb) {
                                es::simd<uint32_t, 16> u0 = wv << (24 - 16 * qb);
                                es::simd<uint32_t, 16> u1 = wv << (16 - 16 * qb);
                                es::simd<float, 16> f0 = es::simd<int32_t, 16>(u0.template bit_cast_view<int32_t>().read() >> 24);
                                es::simd<float, 16> f1 = es::simd<int32_t, 16>(u1.template bit_cast_view<int32_t>().read() >> 24);
                                const es::simd<uint32_t, 16> pk = (f0.template bit_cast_view<uint32_t>().read() >> 16) |
                                                                  (f1.template bit_cast_view<uint32_t>().read() & 0xFFFF0000u);
                                const int kp = 2 * j + qb;
                                vb[kp >> 3].template select<16, 1>((kp & 7) * 16) = pk;
                            }
                        }
#pragma unroll
                        for (int rb = 0; rb < RBN; ++rb) {
                            const es::simd<bf, 128> a0 = es::load_2d<bf, 16, 8>(X, XW, XH, XW, kk, rb * 8);
                            const es::simd<bf, 128> a1 = es::load_2d<bf, 16, 8>(X, XW, XH, XW, kk + 16, rb * 8);
                            es::simd<float, 128> c = acc.template select<128, 1>(rb * 128);
                            c = xmx::dpas<8, 8, float, float, bf, bf>(c, vb[0].template bit_cast_view<bf>().read(), a0);
                            c = xmx::dpas<8, 8, float, float, bf, bf>(c, vb[1].template bit_cast_view<bf>().read(), a1);
                            acc.template select<128, 1>(rb * 128) = c;
                        }
                    }
                }
            }
            if (KS > 1) {   // the split-K partials through local memory, 128 floats a block op
#pragma unroll
                for (int rb = 0; rb < RBN; ++rb)
                    es::slm_block_store<float, 128>((lid * RBN + rb) * 128 * 4, es::simd<float, 128>(acc.template select<128, 1>(rb * 128)));
                es::barrier();
                if (ks != 0 || !live) return;
                for (int i = 1; i < KS; ++i)
#pragma unroll
                    for (int rb = 0; rb < RBN; ++rb)
                        acc.template select<128, 1>(rb * 128) += es::slm_block_load<float, 128>(((tw * KS + i) * RBN + rb) * 128 * 4);
            } else if (!live) {
                return;
            }
            const int s0 = sg == 0 ? 0 : (sg == 1 ? A.e1 : A.e2);
            const int ns = sg == 0 ? A.e1 : (sg == 1 ? A.e2 - A.e1 : A.N - A.e2);
            float* Y = sg == 0 ? A.Y[0] : (sg == 1 ? A.Y[1] : A.Y[2]);
            const unsigned YW = unsigned(ns) * 4 - 1;
            const es::simd<float, 16> sc = es::block_load<float, 16>(A.S + n0);
#pragma unroll
            for (int rb = 0; rb < RBN; ++rb) {
#pragma unroll
                for (int r = 0; r < 8; ++r) acc.template select<16, 1>(rb * 128 + 16 * r) *= sc;
                es::store_2d<float, 16, 8>(Y, YW, XH, YW, n0 - s0, rb * 8, es::simd<float, 128>(acc.template select<128, 1>(rb * 128)));
            }
        });
    });
}

sycl::event ink_i8_smallm_seg(sycl::queue& q, const InkI8Seg& a) {
    const int K = a.Kp, tiles = a.N / 16;
    int KS = tiles >= 1024 || K >= 12288 ? 4 : std::min(32, std::max(1, K / 256));   // launch_fp8_smallm's plan
    int kc = (K + KS - 1) / KS;
    kc = (kc + 127) / 128 * 128;
    KS = (K + kc - 1) / kc;
    int TPT = 1;
    while (TPT * KS < 8 && TPT * 2 * KS <= 32) TPT *= 2;
    const int RBN = (a.M + 7) / 8;
    if (TPT * KS > 12) {   // a long K: 16-row launches, 32 threads' local memory (each the same plan, the same sums a row)
        sycl::event ev;
        const int ns[3] = {a.e1, a.e2 - a.e1, a.N - a.e2};
        for (int r0 = 0; r0 < a.M; r0 += 16) {
            InkI8Seg b = a;
            b.M = std::min(16, a.M - r0);
            for (int sg = 0; sg < 3; ++sg) { b.X[sg] = a.X[sg] + size_t(r0) * K; b.Y[sg] = a.Y[sg] + size_t(r0) * ns[sg]; }
            ev = b.M > 8 ? ink_i8_rows_impl<2, 32>(q, b, KS, kc, TPT) : ink_i8_rows_impl<1, 32>(q, b, KS, kc, TPT);
        }
        return ev;
    }
    switch (RBN) {
        case 1: return ink_i8_rows_impl<1>(q, a, KS, kc, TPT);
        case 2: return ink_i8_rows_impl<2>(q, a, KS, kc, TPT);
        case 3: case 4: return ink_i8_rows_impl<4>(q, a, KS, kc, TPT);
        case 5: case 6: case 7: case 8: return ink_i8_rows_impl<8>(q, a, KS, kc, TPT);
        default: throw std::runtime_error("ink_i8_smallm_seg: 1..64 rows");
    }
}

// INK_SEG_DEV send: this card's partial straight into the peer's pinned IN slot by uncached stores (no copy-engine
// hand-over), a system fence, then the step epoch into the peer's flag.  One work-group; n a multiple of 64.
namespace { class InkSegSend; }
sycl::event ink_seg_send(sycl::queue& q, const float* src, float* dst, int n, const uint32_t* epoch, uint32_t* flag) {
    constexpr int T = 32;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<InkSegSend>(sycl::nd_range<1>(T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            constexpr auto ST = sycl::ext::oneapi::experimental::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                                            es::cache_hint_L2<es::cache_hint::uncached>};
            const int t = int(it.get_local_id(0));
            const int nb = n / 64;
            for (int b = t; b < nb; b += T) {
                const es::simd<float, 64> v = es::block_load<float, 64>(src + size_t(b) * 64);
                es::block_store<float, 64>(dst + size_t(b) * 64, v, ST);
            }
            es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
            es::barrier();
            if (t == 0) {
                const es::simd<uint32_t, 4> e = es::block_load<uint32_t, 4>(epoch);
                es::block_store<uint32_t, 4>(flag, e, ST);
                es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Dense BF16 GEMM, ESIMD: y [M][N] fp32 = x [M][K] bf16 . W^T, W [N][K] bf16 (any M, N; K % 32 == 0).  A thread owns
// 32 rows x 64 columns (16 DPAS accumulators); A comes in 32 x 32 2-D block loads, W in transposed 2-D block loads
// (8 dwords = 16 k of 16 rows -> the DPAS B register image), both from L1 / L2 (no SLM, no barrier), the next
// 128 K prefetched into L1.  Sums run k ascending 16 at a time.  Work-group 4 x 4 threads = 128 x 256.  Unlike oneDNN
// it needs no per-M setup, so a prompt's odd last chunk runs as fast as a full one.
// ---------------------------------------------------------------------------------------------------------------
namespace { class InkDenseEs; }
sycl::event ink_dense_es(sycl::queue& q, const uint16_t* W, int N, int K, const uint16_t* x, float* y, int M) {
    constexpr int MT = 32, NT = 64, WM = 4, WN = 4, TPW = WM * WN;
    static const bool plainb_env = std::getenv("INK_DENSE_PLAINB") != nullptr;   // TIMING ONLY: untransposed B loads (wrong output)
    const bool plainb = plainb_env;
    const int gm = (M + MT * WM - 1) / (MT * WM), gn = (N + NT * WN - 1) / (NT * WN);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for<InkDenseEs>(sycl::nd_range<1>(size_t(gm) * gn * TPW, TPW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bfx = sycl::ext::oneapi::bfloat16;
            constexpr auto PFH = sycl::ext::oneapi::experimental::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
            const int lid = int(it.get_local_id(0)), grp = int(it.get_group(0));
            const int bm = grp / gn, bn = grp % gn, ti = lid / WN, tj = lid % WN;
            const int m0 = (bm * WM + ti) * MT, n0 = (bn * WN + tj) * NT;
            if (m0 >= M || n0 >= N) return;
            const bfx* A = reinterpret_cast<const bfx*>(x);
            const uint32_t* B = reinterpret_cast<const uint32_t*>(W);
            const unsigned AW = unsigned(K) * 2 - 1, AH = unsigned(M) - 1, BH = unsigned(N) - 1;
            es::simd<float, MT * NT> acc = 0.0f;   // [rb 4][nb 4][8 rows][16 columns]
            for (int k = 0; k < K; k += 32) {
                if (k + 128 < K) {
                    es::prefetch_2d<bfx, 32, 32, 1>(A, AW, AH, AW, k + 128, m0, PFH);
                    es::prefetch_2d<uint32_t, 16, 32, 1>(B, AW, BH, AW, (k + 128) / 2, n0, PFH);
                    es::prefetch_2d<uint32_t, 16, 32, 1>(B, AW, BH, AW, (k + 128) / 2, n0 + 32, PFH);
                }
                es::simd<bfx, 1024> av = es::load_2d<bfx, 16, 32, 2>(A, AW, AH, AW, k, m0);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    es::simd<uint32_t, 512> bv;
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb)
                        if (plainb) bv.template select<128, 1>(128 * nb) = es::load_2d<uint32_t, 16, 8, 1, false, false>(B, AW, BH, AW, (k + 16 * kh) / 2, n0 + 16 * nb);   // TIMING ONLY
                        else bv.template select<128, 1>(128 * nb) = es::load_2d<uint32_t, 8, 16, 1, true, false>(B, AW, BH, AW, (k + 16 * kh) / 2, n0 + 16 * nb);
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        const es::simd<bfx, 256> bk = bv.template select<128, 1>(128 * nb).template bit_cast_view<bfx>().read();
#pragma unroll
                        for (int rb = 0; rb < 4; ++rb) {
                            const es::simd<bfx, 128> ak = av.template select<128, 1>(512 * kh + 128 * rb);
                            const int ab = (rb * 4 + nb) * 128;
                            acc.template select<128, 1>(ab) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                es::simd<float, 128>(acc.template select<128, 1>(ab)), bk, ak);
                        }
                    }
                }
            }
            const unsigned YW = unsigned(N) * 4 - 1;
#pragma unroll
            for (int rb = 0; rb < 4; ++rb)
#pragma unroll
                for (int nb = 0; nb < 4; ++nb)
                    es::store_2d<float, 16, 8>(y, YW, AH, YW, n0 + 16 * nb, m0 + 8 * rb, es::simd<float, 128>(acc.template select<128, 1>((rb * 4 + nb) * 128)));
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt attention, ESIMD flash (the design of GRIMOIRE's flash_esimd, src/gemm_fast.cpp): one hardware thread owns
// 8 query rows of one head; Q (8 x 128 bf16) stays in registers, K^T / V tiles come straight from the [cap][K] bf16
// cache with 2-D block loads (K transposed, V VNNI-transformed; no SLM, no barrier), scores and probabilities stay in
// registers (DPAS 8 x 16 accumulators), O (8 x 128 fp32) is rescaled per row (online softmax, exp2).  Inkling's score
// = bf(bf(bf(q.k) * scale) + bias[distance]) with the precomputed bf16 bias (InkBias), the sink joins the softmax at
// the end, output = bf(bf(o / sum) * sigmoid(bf(gate))) as ink_attn_prompt.  TPW threads = TPW row tiles of one head.
// ---------------------------------------------------------------------------------------------------------------
namespace { inline int imin_(int x, int y) { return x < y ? x : y; } }
namespace { template <int BK, int TPW, bool SPLIT, bool SHARE_KV, bool KV8, bool V4> class InkAttE; class InkAttMerge; }
// KV8: the int8 KV cache (INK_KV=int8 full-attention slots) read directly; key-split verify rows only.  K tiles are
// loaded as int8 dwords (transposed: 4 dims of one key a dword), V tiles row-major; both are converted to bf16 in
// registers into the same DPAS layouts as the bf16 cache.  q.k is scaled by the key's scale before the reference
// rounding; the value scale is folded into the bf16 weight of each key (the row sums use the unscaled weights).
// V4 (with KV8): k8v4, V 4-bit asymmetric (Wrapzii's K8/V4): nibbles unpacked, minus the key's zero point, to bf16.
template <int BK, int TPW, bool SPLIT = false, bool SHARE_KV = false, bool KV8 = false, bool V4 = false>
static sycl::event ink_attn_es_impl(sycl::queue& q, const InkAttnArgs& g) {
    static_assert(!SHARE_KV || !SPLIT);
    static_assert(!KV8 || (SPLIT && !SHARE_KV));
    static_assert(!V4 || KV8);
    constexpr int RB = 8, D = 128, DT = D / 16, NB = BK / 16;
    const int tiles = (g.M + RB - 1) / RB, nrb = (tiles + TPW - 1) / TPW;
    return q.submit([&](sycl::handler& h) {
        const InkAttnArgs a0 = g;
        // several users (split mode with a block table): one thread set a block; the blocks a step can have (unused exit)
        const int nblk = (SPLIT && g.blk) ? std::min((g.M + 1) / 2, 8) : 1;   // <= 8 users
        const size_t nthr = SPLIT ? size_t(g.H) * g.nsplit * nblk : size_t(nrb) * g.H * TPW;
        h.parallel_for<InkAttE<BK, TPW, SPLIT, SHARE_KV, KV8, V4>>(sycl::nd_range<1>(nthr, SPLIT ? 1 : TPW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bfx = sycl::ext::oneapi::bfloat16;
            constexpr float NINF = -std::numeric_limits<float>::infinity();
            constexpr float LOG2E = 1.4426950408889634f;
            const int gi0 = int(it.get_group(0)), lt = int(it.get_local_id(0));
            InkAttnArgs a = a0;
            int gi = gi0;
            if constexpr (SPLIT) {
                if (a0.blk) {   // the block's rows (surfaces offset to its first row), positions, user's caches, partials
                    const int per = a0.H * a0.nsplit, bi = gi0 / per;
                    gi = gi0 % per;
                    if (bi >= a0.blk[0]) return;
                    const int* bb = a0.blk + 1 + 4 * bi;
                    const int r0b = bb[1];
                    a.M = bb[2];
                    a.posd = bb + 3;
                    a.A = a0.A + size_t(r0b) * a0.NA;
                    a.aout = a0.aout + size_t(r0b) * a0.Q;
                    a.aoutb = a0.aoutb + size_t(r0b) * a0.Q;
                    if (a0.bias) a.bias = a0.bias + size_t(r0b) * (a0.Hb ? a0.Hb : a0.H) * a0.E;
                    a.part = a0.part + size_t(bi) * a0.nsplit * a0.H * 8 * 130;
                    const InkSeqSlot& U = static_cast<const InkSeqSlot*>(a0.stab)[size_t(bb[0]) * a0.nsl];
                    a.kc = U.kc; a.vc = U.vc; a.ks = U.ks; a.vs = U.vs; a.vz = U.vz;
                }
            }
            const int rb = SPLIT ? 0 : nrb - 1 - gi / a.H, j = gi % a.H;   // heaviest row blocks first
            const int sp = SPLIT ? gi / a.H : 0;                        // key slice (split mode: one thread each)
            const int r0 = SPLIT ? 0 : (rb * TPW + lt) * RB;
            // SHARE_KV: a thread past the rows stays for the work-group's loads and barriers (no compute, no store)
            const bool live = r0 < a.M;
            if (!SHARE_KV && !live) return;
            const int base = *a.posd;
            const int rl = imin_(a.M - 1, r0 + RB - 1);
            const int p0 = base + r0, pl = base + rl;
            const int first0 = p0 + 1 - imin_(p0 + 1, a.win);
            const int firstl = pl + 1 - imin_(pl + 1, a.win);
            const int klo0 = first0 & ~15, khi = pl;
            // split mode: a.nsplit slices of at least a.chunk keys; a longer live span widens every slice (multiple of BK)
            int sch = a.chunk;
            if constexpr (SPLIT) {
                const int need = (khi - klo0 + a.nsplit) / a.nsplit;
                if (need > sch) sch = (need + BK - 1) / BK * BK;
            }
            const int klo = SPLIT ? klo0 + sp * sch : klo0;
            const int kend = SPLIT ? imin_(khi, klo + sch - 1) : khi;   // blocks never cross a slice (sch % BK == 0)
            const int hd = (j / a.groups) * D;
            const unsigned AW = unsigned(a.NA) * 4 - 1, AH = unsigned(a.M) - 1;
            es::simd<bfx, RB * D> qv;                                    // [dt][8 rows][16]
#pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                qv.template select<128, 1>(dt * 128) = es::simd<bfx, 128>(es::load_2d<float, 16, 8>(a.A, AW, AH, AW, a.oq + j * D + dt * 16, r0));
            const uint32_t* kw = reinterpret_cast<const uint32_t*>(a.kc);
            const uint16_t* vw = a.vc;
            const unsigned KB = unsigned(a.K) * 2 - 1;
            const unsigned KB8 = unsigned(a.K) - 1;                      // KV8: one byte a channel
            const uint8_t* vw8 = reinterpret_cast<const uint8_t*>(a.vc);
            const float* ksh = KV8 ? a.ks + size_t(j / a.groups) * a.capS : nullptr;   // this kv head's scales
            const float* vsh = KV8 ? a.vs + size_t(j / a.groups) * a.capS : nullptr;
            const float* vzh = V4 ? a.vz + size_t(j / a.groups) * a.capS : nullptr;
            const unsigned KB4 = unsigned(a.K) / 2 - 1;                  // V4: half a byte a channel
            es::simd<float, RB * D> o = 0.0f;                            // [dt][8][16]
            es::simd<float, RB> mrow = NINF, lrow = 0.0f;
            const es::simd<int, 16> col(0, 1);
            constexpr unsigned shared_k_bytes = BK * D * sizeof(uint16_t);
            // SHARE_KV: the work-group walks the union of its rows' key ranges (a window visit: from its first row's
            // window start), staging each 64-key block's K / V once; a thread computes the blocks its rows reach
            const int wg_last = imin_(a.M - 1, (rb + 1) * TPW * RB - 1);
            const int group_end = SHARE_KV ? base + wg_last : kend;
            const int wp0 = base + rb * TPW * RB;
            const int wg_klo = (wp0 + 1 - imin_(wp0 + 1, a.win)) & ~15;
            if constexpr (SHARE_KV) es::slm_init<2 * shared_k_bytes>();
            for (int s0 = SHARE_KV ? wg_klo : klo; s0 <= group_end; s0 += BK) {
                if constexpr (SHARE_KV) {
                    // Each query tile in this full-attention group reads the
                    // same keys and values. Stage the DPAS-ready tiles once.
                    for (int tile = lt; tile < NB * DT; tile += TPW) {
                        const int kc0 = s0 + (tile / DT) * 16;
                        if (kc0 > group_end) continue;
                        const int krow = kc0 % a.cap;   // window visits: a ring of cap rows (cap % 16 == 0: no tile wraps)
                        const unsigned hgt = unsigned(kc0 + 15 <= group_end ? a.cap : krow + (group_end - kc0) + 1) - 1;
                        const int dt = tile % DT;
                        const auto key = es::load_2d<uint32_t, 8, 16, 1, true, false>(
                            kw, KB, hgt, KB, (hd + dt * 16) / 2, krow);
                        es::slm_block_store<uint32_t, 128>(unsigned(tile) * 512u, key);
                    }
                    for (int tile = lt; tile < NB * (DT / 2); tile += TPW) {
                        const int kc0 = s0 + (tile / (DT / 2)) * 16;
                        if (kc0 > group_end) continue;
                        const int krow = kc0 % a.cap;
                        const unsigned hgt = unsigned(kc0 + 15 <= group_end ? a.cap : krow + (group_end - kc0) + 1) - 1;
                        const int dt = (tile % (DT / 2)) * 2;
                        auto value = es::load_2d<uint16_t, 16, 16, 2, false, true>(
                            vw, KB, hgt, KB, hd + dt * 16, krow);
                        es::slm_block_store<uint32_t, 256>(shared_k_bytes + unsigned(tile) * 1024u,
                            value.template bit_cast_view<uint32_t>().read());
                    }
                    es::barrier();
                }
                if (live && s0 <= kend && s0 + BK - 1 >= klo) {
                    es::simd<float, NB * RB * 16> sc = 0.0f;                 // [b][8][16]
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const int kc0 = s0 + b * 16;
                        if (kc0 <= khi) {
                            const int row = kc0 % a.cap;
                            const unsigned hgt = unsigned(kc0 + 15 <= khi ? a.cap : row + (khi - kc0) + 1) - 1;   // rows past khi read as 0
#pragma unroll
                            for (int dt = 0; dt < DT; ++dt) {
                                es::simd<bfx, 256> kb;
                                if constexpr (KV8) {
                                    // [4 dwords][16 keys], dword w = dims 4w..4w+3 of one key -> the bf16 VNNI tile:
                                    // element ((k / 2) * 16 + key) * 2 + k % 2 (k = dim) = byte (w * 16 + key) * 4 + b
                                    es::simd<uint32_t, 64> kr = es::load_2d<uint32_t, 4, 16, 1, true, false>(
                                        kw, KB8, hgt, KB8, (hd + dt * 16) / 4, row);
                                    es::simd<int8_t, 256> ki = kr.template bit_cast_view<int8_t>();
                                    es::simd<float, 256> kf(ki);
                                    auto km = kf.template bit_cast_view<float, 64, 4>();
                                    es::simd<float, 256> bt;
#pragma unroll
                                    for (int w = 0; w < 4; ++w)
#pragma unroll
                                        for (int hh = 0; hh < 2; ++hh)
                                            bt.template select<32, 1>((2 * w + hh) * 32) = km.template select<16, 1, 2, 1>(w * 16, 2 * hh).read();
                                    kb = es::simd<bfx, 256>(bt);
                                } else {
                                    es::simd<uint32_t, 128> kt;
                                    if constexpr (SHARE_KV)
                                        kt = es::slm_block_load<uint32_t, 128>(unsigned(b * DT + dt) * 512u);
                                    else
                                        kt = es::load_2d<uint32_t, 8, 16, 1, true, false>(
                                            kw, KB, hgt, KB, (hd + dt * 16) / 2, row);
                                    kb = kt.template bit_cast_view<bfx>();
                                }
                                sc.template select<128, 1>(b * 128) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                    es::simd<float, 128>(sc.template select<128, 1>(b * 128)), kb,
                                    es::simd<bfx, 128>(qv.template select<128, 1>(dt * 128)));
                            }
                        }
                    }
                    const bool nobias = p0 - (s0 + BK - 1) >= a.E;
                    const bool needmask = (s0 + BK - 1 > p0) || (s0 < firstl) || (r0 + RB > a.M);
                    es::simd<float, NB * 16> kscl = 0.0f, vscl = 0.0f, zscl = 0.0f;   // KV8: per-key scales (V4: zero points) of this block
                    if constexpr (KV8) {
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            const int kc0 = s0 + b * 16;
                            if (kc0 <= khi) {
                                kscl.template select<16, 1>(b * 16) = es::block_load<float, 16>(ksh + kc0 % a.cap);
                                vscl.template select<16, 1>(b * 16) = es::block_load<float, 16>(vsh + kc0 % a.cap);
                                if constexpr (V4) zscl.template select<16, 1>(b * 16) = es::block_load<float, 16>(vzh + kc0 % a.cap);
                            }
                        }
                    }
                    // the bias of rows r0..r0+7 and keys kc0..kc0+15: in the distance-reversed table row r's keys sit at
                    // columns x0 - r .. x0 - r + 15 (x0 = E - 1 - p0 + kc0): ONE 8 x 32 block holds every row's window;
                    // columns outside [0, E) (distances out of range) read 0.  A 2-D block's start column must be even
                    // (dword) for 16-bit data: the block starts at the even column xs <= x0 - 7 and row r's window at
                    // 7 - r + DL (DL = x0 - 7 - xs, the same for the whole tile: p0's parity, kc0 % 16 == 0)
                    const int Hx = a.Hb ? a.Hb : a.H;
                    const unsigned BW = unsigned(a.E) * 2 - 1, BP = unsigned(Hx) * unsigned(a.E) * 2 - 1, BHt = unsigned(a.M) - 1;
                    const int x07 = a.E - 1 - p0 - 7, dl = x07 & 1;
                    auto score_post = [&](auto DLc) SYCL_ESIMD_FUNCTION {
                        constexpr int DL = decltype(DLc)::value;
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            const int kc0 = s0 + b * 16;
                            es::simd<uint16_t, 256> bblk;
                            if (!nobias) bblk = es::load_2d<uint16_t, 32, 8, 1>(a.bias + size_t(j) * a.E, BW, BHt, BP, x07 + kc0 - DL, r0);
#pragma unroll
                            for (int r = 0; r < RB; ++r) {
                                es::simd<float, 16> v = sc.template select<16, 1>((b * RB + r) * 16);
                                if constexpr (KV8) v = v * es::simd<float, 16>(kscl.template select<16, 1>(b * 16));
                                v = es::simd<float, 16>(es::simd<bfx, 16>(v));
                                v = es::simd<float, 16>(es::simd<bfx, 16>(v * a.scale));
                                const int m = imin_(r0 + r, a.M - 1), pos = base + m;
                                if (!nobias) {
                                    es::simd<uint32_t, 16> bu = es::simd<uint32_t, 16>(es::simd<uint16_t, 16>(bblk.template select<16, 1>(r * 32 + 7 - r + DL))) << 16;
                                    es::simd<float, 16> bf = bu.template bit_cast_view<float>().read();
                                    v = es::simd<float, 16>(es::simd<bfx, 16>(v + bf));
                                }
                                if (needmask) {
                                    if (r0 + r >= a.M) v = NINF;
                                    else {
                                        const int first = pos + 1 - imin_(pos + 1, a.win);
                                        const es::simd<int, 16> kp = col + kc0;
                                        v.merge(es::simd<float, 16>(NINF), (kp > pos) | (kp < first));
                                    }
                                }
                                sc.template select<16, 1>((b * RB + r) * 16) = v;
                            }
                        }
                    };
                    if (dl) score_post(std::integral_constant<int, 1>{});
                    else score_post(std::integral_constant<int, 0>{});
                    es::simd<float, RB> bm;
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        es::simd<float, 16> v = sc.template select<16, 1>(r * 16);
#pragma unroll
                        for (int b = 1; b < NB; ++b) v = es::max(v, es::simd<float, 16>(sc.template select<16, 1>((b * RB + r) * 16)));
                        bm[r] = es::hmax<float>(v);
                    }
                    es::simd<float, RB> mn = es::max(mrow, bm), ms = mn;
                    ms.merge(es::simd<float, RB>(0.0f), mn == NINF);
                    es::simd<float, RB> corr = es::exp2((mrow - ms) * LOG2E), rs;
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        const float msr = ms[r];
                        es::simd<float, 16> sum = 0.0f;
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            es::simd<float, 16> p = es::exp2((es::simd<float, 16>(sc.template select<16, 1>((b * RB + r) * 16)) - msr) * LOG2E);
                            p = es::simd<float, 16>(es::simd<bfx, 16>(p));   // the weight the matrix unit sees
                            sc.template select<16, 1>((b * RB + r) * 16) = p;
                            sum += p;
                        }
                        rs[r] = es::reduce<float>(sum, std::plus<>());
                    }
                    lrow = lrow * corr + rs;
                    mrow = mn;
                    float cr[RB];
#pragma unroll
                    for (int r = 0; r < RB; ++r) cr[r] = corr[r];
#pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
#pragma unroll
                        for (int r = 0; r < RB; ++r) o.template select<16, 1>((dt * RB + r) * 16) *= cr[r];
                    es::simd<bfx, NB * RB * 16> pb;
                    if constexpr (KV8) {   // the value scale folded into each key's weight
#pragma unroll
                        for (int b = 0; b < NB; ++b)
#pragma unroll
                            for (int r = 0; r < RB; ++r)
                                pb.template select<16, 1>((b * RB + r) * 16) = es::simd<bfx, 16>(
                                    es::simd<float, 16>(sc.template select<16, 1>((b * RB + r) * 16)) * es::simd<float, 16>(vscl.template select<16, 1>(b * 16)));
                    } else pb = sc;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const int kc0 = s0 + b * 16;
                        if (kc0 <= khi) {
                            const int row = kc0 % a.cap;
                            const unsigned hgt = unsigned(kc0 + 15 <= khi ? a.cap : row + (khi - kc0) + 1) - 1;
                            if constexpr (KV8) {
#pragma unroll
                                for (int dt = 0; dt < DT; ++dt) {
                                    // [16 keys][16 dims] int8 -> VNNI bf16: element ((key / 2) * 16 + dim) * 2 + key % 2
                                    es::simd<float, 256> vf;
                                    if constexpr (V4) {   // [16 keys][8 bytes] -> [16 keys][16 dims] (q - zero)
                                        es::simd<uint8_t, 128> vr = es::load_2d<uint8_t, 8, 16, 1, false, false>(
                                            vw8, KB4, hgt, KB4, (hd + dt * 16) / 2, row);
                                        es::simd<uint8_t, 256> nib;
                                        nib.template select<128, 2>(0) = es::simd<uint8_t, 128>(vr & uint8_t(15));
                                        nib.template select<128, 2>(1) = es::simd<uint8_t, 128>(vr >> 4);
                                        vf = es::simd<float, 256>(nib);
                                        auto vz2 = vf.template bit_cast_view<float, 16, 16>();
#pragma unroll
                                        for (int k = 0; k < 16; ++k) {
                                            auto rv = vz2.template select<1, 1, 16, 1>(k, 0);
                                            rv = es::simd<float, 16>(rv.read()) - float(zscl[b * 16 + k]);
                                        }
                                    } else {
                                        es::simd<uint8_t, 256> vr = es::load_2d<uint8_t, 16, 16, 1, false, false>(
                                            vw8, KB8, hgt, KB8, hd + dt * 16, row);
                                        es::simd<int8_t, 256> vi = vr.template bit_cast_view<int8_t>();
                                        vf = es::simd<float, 256>(vi);
                                    }
                                    auto vm = vf.template bit_cast_view<float, 16, 16>();
                                    es::simd<float, 256> bt;
                                    auto bm = bt.template bit_cast_view<float, 128, 2>();
#pragma unroll
                                    for (int e = 0; e < 2; ++e)
                                        bm.template select<128, 1, 1, 1>(0, e) = vm.template select<8, 2, 16, 1>(e, 0).read();
                                    o.template select<128, 1>(dt * 128) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                        es::simd<float, 128>(o.template select<128, 1>(dt * 128)), es::simd<bfx, 256>(bt),
                                        es::simd<bfx, 128>(pb.template select<128, 1>(b * 128)));
                                }
                                continue;
                            }
#pragma unroll
                            for (int dt = 0; dt < DT; dt += 2) {
                                es::simd<uint16_t, 512> vv;
                                if constexpr (SHARE_KV) {
                                    auto value = es::slm_block_load<uint32_t, 256>(
                                        shared_k_bytes + unsigned(b * DT / 2 + dt / 2) * 1024u);
                                    vv = value.template bit_cast_view<uint16_t>().read();
                                } else {
                                    vv = es::load_2d<uint16_t, 16, 16, 2, false, true>(
                                        vw, KB, hgt, KB, hd + dt * 16, row);
                                }
#pragma unroll
                                for (int u = 0; u < 2; ++u)
                                    o.template select<128, 1>((dt + u) * 128) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                        es::simd<float, 128>(o.template select<128, 1>((dt + u) * 128)),
                                        es::simd<bfx, 256>(vv.template select<256, 1>(u * 256).template bit_cast_view<bfx>()),
                                        es::simd<bfx, 128>(pb.template select<128, 1>(b * 128)));
                            }
                        }
                    }
                }
                if constexpr (SHARE_KV) es::barrier();
            }
            if constexpr (SPLIT) {   // partials: o [8][128] (fp32, unnormalized), then m and l per row
                float* po = a.part + (size_t(sp) * a.H + j) * RB * D;
                float* pml = a.part + size_t(a.nsplit) * a.H * RB * D + (size_t(sp) * a.H + j) * RB * 2;
#pragma unroll
                for (int r = 0; r < RB; ++r)
#pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
                        es::block_store<float, 16>(po + r * D + dt * 16, es::simd<float, 16>(o.template select<16, 1>((dt * RB + r) * 16)));
                es::simd<float, 16> ml;
                ml.template select<8, 2>(0) = mrow;
                ml.template select<8, 2>(1) = lrow;
                es::block_store<float, 16>(pml, ml);
                return;
            }
            if (!live) return;   // SHARE_KV: past every barrier
            // sink (log2 units) joins the softmax; then the output gate
            const es::simd<int, RB> ri(0, 1);
            const es::simd<int, RB> mr = es::min(ri + r0, es::simd<int, RB>(a.M - 1));
            const es::simd<uint32_t, RB> soff = (es::simd<uint32_t, RB>(mr) * unsigned(a.NA) + unsigned(a.osink + j)) * 4u;
            es::simd<float, RB> sk = es::gather<float, RB>(a.A, soff);
            sk = es::simd<float, RB>(es::simd<bfx, RB>(sk));
            const es::simd<float, RB> mf = es::max(mrow, sk);
            const es::simd<float, RB> em = es::exp2((mrow - mf) * LOG2E);
            const es::simd<float, RB> fin = em / (lrow * em + es::exp2((sk - mf) * LOG2E));
            float fr[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) fr[r] = fin[r];
            const unsigned OW = unsigned(a.Q) * 4 - 1, OB = unsigned(a.Q) * 2 - 1;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                es::simd<float, 128> gt = es::load_2d<float, 16, 8>(a.A, AW, AH, AW, a.og + j * D + dt * 16, r0);
                gt = es::simd<float, 128>(es::simd<bfx, 128>(gt));
                const es::simd<float, 128> sg = 1.0f / (1.0f + es::exp2(gt * -LOG2E));
                es::simd<float, 128> ov = o.template select<128, 1>(dt * 128);
#pragma unroll
                for (int r = 0; r < RB; ++r) ov.template select<16, 1>(r * 16) = ov.template select<16, 1>(r * 16) * fr[r];
                ov = es::simd<float, 128>(es::simd<bfx, 128>(ov));
                ov = es::simd<float, 128>(es::simd<bfx, 128>(ov * sg));
                es::store_2d<float, 16, 8>(a.aout, OW, AH, OW, j * D + dt * 16, r0, ov);
                es::simd<bfx, 128> ob(ov);
                es::store_2d<uint16_t, 16, 8>(a.aoutb, OB, AH, OB, j * D + dt * 16, r0, ob.template bit_cast_view<uint16_t>().read());
            }
        });
    });
}
// split mode: merge the key-slice partials, add the sink, apply the output gate (the unsplit kernel's epilogue)
static sycl::event ink_attn_merge(sycl::queue& q, const InkAttnArgs& a) {
    return q.parallel_for<InkAttMerge>(sycl::range<1>(size_t(a.M) * a.H * 128), [=](sycl::id<1> id) {
        constexpr float L2E = 1.4426950408889634f;
        const int d = int(id[0] % 128), j = int((id[0] / 128) % a.H), r = int(id[0] / (128 * size_t(a.H)));
        // several users: the row's block = its own partials region, row within the block, the block's positions
        int rr = r, Mb = a.M, base = *a.posd;
        const float* prt = a.part;
        if (a.blk) {
            const int b = a.blk[64 + r];
            const int* bb = a.blk + 1 + 4 * b;
            rr = r - bb[1]; Mb = bb[2]; base = bb[3];
            prt = a.part + size_t(b) * a.nsplit * a.H * 8 * 130;
        }
        const float* pml = prt + size_t(a.nsplit) * a.H * 8 * 128;
        // the key slices past the last key are empty (m = -inf, skipped below): stop at the last live one -- the
        // split kernel's own slice plan (ink_attn_es_impl SPLIT: rows 0..M-1, slices of sch keys from klo0)
        const int khi = base + Mb - 1;
        const int klo0 = (base + 1 - sycl::min(base + 1, a.win)) & ~15;
        const int BK = a.chunk % 64 == 0 ? 64 : 32;
        int sch = a.chunk;
        const int need = (khi - klo0 + a.nsplit) / a.nsplit;
        if (need > sch) sch = (need + BK - 1) / BK * BK;
        const int nl = sycl::min(a.nsplit, (khi - klo0) / sch + 1);
        float mx = -INFINITY;
        for (int s = 0; s < nl; ++s) mx = sycl::fmax(mx, pml[((size_t(s) * a.H + j) * 8 + rr) * 2]);
        float l = 0.f, o = 0.f;
        for (int s = 0; s < nl; ++s) {
            const float ms = pml[((size_t(s) * a.H + j) * 8 + rr) * 2];
            if (ms == -INFINITY) continue;
            const float w = sycl::exp2((ms - mx) * L2E);
            l += pml[((size_t(s) * a.H + j) * 8 + rr) * 2 + 1] * w;
            o += prt[((size_t(s) * a.H + j) * 8 + rr) * 128 + d] * w;
        }
        const float sk = bfr_(a.A[size_t(r) * a.NA + a.osink + j]);
        const float mf = sycl::fmax(mx, sk);
        const float em = sycl::exp2((mx - mf) * L2E);
        const float fin = em / (l * em + sycl::exp2((sk - mf) * L2E));
        const float gt = bfr_(a.A[size_t(r) * a.NA + a.og + j * 128 + d]);
        const float sg = 1.0f / (1.0f + sycl::exp2(gt * -L2E));
        const float ov = bfr_(bfr_(o * fin) * sg);
        a.aout[size_t(r) * a.Q + j * 128 + d] = ov;
        a.aoutb[size_t(r) * a.Q + j * 128 + d] = b70::f32_to_bf16(ov).bits;
    });
}
sycl::event ink_attn_esimd(sycl::queue& q, const InkAttnArgs& g) {
    if (g.ks) {   // int8 KV cache: the key-split verify kernel only (prompt rows read a bf16 copy, see the engine)
        if (!(g.nsplit > 0 && (g.M <= 8 || g.blk))) throw std::runtime_error("int8 KV attention: key-split rows (M <= 8, or blocks) only");
        if (g.vz) {
            if (g.chunk % 64 == 0) ink_attn_es_impl<64, 8, true, false, true, true>(q, g);
            else ink_attn_es_impl<32, 8, true, false, true, true>(q, g);
        } else if (g.chunk % 64 == 0) ink_attn_es_impl<64, 8, true, false, true>(q, g);
        else ink_attn_es_impl<32, 8, true, false, true>(q, g);
        return ink_attn_merge(q, g);
    }
    if (g.nsplit > 0 && (g.M <= 8 || g.blk)) {   // blocks: each <= 8 rows of one user
        if (g.chunk % 64 == 0) ink_attn_es_impl<64, 8, true>(q, g);
        else ink_attn_es_impl<32, 8, true>(q, g);
        return ink_attn_merge(q, g);
    }
    static const int tpw = [] { const char* e = std::getenv("INK_ATT_TPW"); return e ? std::atoi(e) : 8; }();
    static const int bk = [] { const char* e = std::getenv("INK_ATT_BK"); return e ? std::atoi(e) : 64; }();
    static const bool share_kv = [] {
        // default ON since 11-30 (v1.10.17 measured +3-7% on long prompts, all 12 served replies the same); =0 = off
        const char* e = std::getenv("INK_ATT_SHARE_KV");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    // Every work-item must stay in the same barrier loop. Full attention
    // starts at key zero and the row count must fill whole work-groups.
    // INK_ATT_SHARE_SW=1: window visits too (their ring caches, cap % 16 == 0), and any row count (threads past the
    // rows stay for the barriers).  MEASURED 12-01 one B70 4K: 60.8 + 19.0 -> 77.3 ms (attention is not load bound)
    // and the window rows' 64-key blocks start elsewhere (other sums): opt-in
    static const bool share_sw = std::getenv("INK_ATT_SHARE_SW") && std::atoi(std::getenv("INK_ATT_SHARE_SW")) == 1;
    if (share_kv && bk == 64 && g.M >= 128 && (share_sw ? (g.win == g.cap || g.cap % 16 == 0) : (g.win == g.cap && g.M % 128 == 0)))
        return ink_attn_es_impl<64, 16, false, true>(q, g);
    if (bk == 32) return tpw == 16 ? ink_attn_es_impl<32, 16>(q, g) : ink_attn_es_impl<32, 8>(q, g);
    return tpw == 16 ? ink_attn_es_impl<64, 16>(q, g) : ink_attn_es_impl<64, 8>(q, g);
}

