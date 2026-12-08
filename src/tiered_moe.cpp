// GRIMOIRE
// Copyright (C) 2026 Ian Ernst
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// =====================================================================
//  tiered_moe.cpp -- NVFP4 routed-expert GEMVs that read each expert
//  through a pointer table (VRAM block or pinned host block).
//
//  Same shape as moe_kernels.cpp: two launches per layer, routing read
//  from device memory, activation staged once per work-group in SLM.
//  What differs is only where a row lives: eptr[e] + offset instead of
//  base + e * stride, so an expert can sit in VRAM or in host RAM.
//
//  NVFP4 row decode, per lane per step: 16 payload bytes = 32 elements =
//  two 16-wide blocks, each with its own E4M3 scale.  The element sum of
//  a block is formed first and scaled once (the scale is exact in bf16/f32,
//  so this is the same value as scaling every element), and the
//  projection's F32 scale is applied once per row at the end.
// =====================================================================
#include "kernels.hpp"
#include "b70/formats.hpp"
#include "b70/tiered_moe.hpp"

#include <cstdlib>

namespace b70 {
namespace {

inline float silu_t(float v) { return v / (1.0f + sycl::exp(-v)); }

// 32 elements of one NVFP4 row against 32 activations.  pv holds bytes
// 0..15 of the chunk (low nibble = even element); s2 the two block scales.
inline float nv_dot32(const sycl::uint4& pv, uint32_t s2, const float* xs,
                      const float* e2, const float* e4) {
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int d = 0; d < 2; ++d)
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            a0 = sycl::fma(e2[(pv[d] >> (4 * b)) & 15u], xs[d * 8 + b], a0);
    #pragma unroll
    for (int d = 2; d < 4; ++d)
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            a1 = sycl::fma(e2[(pv[d] >> (4 * b)) & 15u], xs[d * 8 + b], a1);
    return a0 * e4[s2 & 0xFFu] + a1 * e4[(s2 >> 8) & 0xFFu];
}

inline uint32_t load_s2(const uint8_t* p) {       // 2-byte aligned
    return uint32_t(*reinterpret_cast<const uint16_t*>(p));
}

// GX (10-28): a lane's 32 activations straight from global memory (L1) as eight float4, into
// registers, for nv_dot32.  The SLM copy is read with lanes 32 floats (128 bytes) apart, which
// puts all 16 lanes of every read on the same SLM bank.  Same values, same operations.
inline void load_x32(const float* g, float* xr) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(g + 4 * i);
        xr[4 * i] = v[0]; xr[4 * i + 1] = v[1]; xr[4 * i + 2] = v[2]; xr[4 * i + 3] = v[3];
    }
}

// ---------------------------------------------------------------------
// gate + up.  One sub-group owns R (gate row, up row) pairs of one
// (token, slot); a work-group is WG_SUBGROUPS sub-groups of one token.
// ---------------------------------------------------------------------
// LEAN (10-28): a work-group's rows all lie in one slot when rows_per_wg divides I (Flash-Next:
// 16 | 640).  A slot routed to no expert of this table (-1: another rank's, or a RAM-resident
// one the CPU computes) writes its zeros and leaves before it stages the activation and builds
// the decode tables -- ~55% of the work-groups in a two-card decode step.  Same arithmetic for
// every row that is computed.
// the route filter of TieredMoeView::tier_mode (1: VRAM experts only, 2: this rank's experts only)
static inline int tmoe_eff(int e, const uint8_t* tr, int tmode) {
    if (e < 0 || tmode == 0) return e;
    const uint8_t t = tr[e];
    return (tmode == 1 ? t == 0 : t != 2) ? e : -1;
}

template <int R, bool LEAN, bool GX = false>
sycl::event tmoe_gate_up_r(sycl::queue& q, const TieredMoeView& v,
                           const int32_t* d_expert, const float* x, float* h,
                           int M, const std::vector<sycl::event>& deps,
                           const int32_t* perm = nullptr) {
    const NvExpertLayout L = v.lay;
    const int H = L.H, I = L.I, K = v.top_k;
    const int rows_per_wg = WG_SUBGROUPS * R;
    const int gpt = (K * I + rows_per_wg - 1) / rows_per_wg;
    const size_t n_groups = size_t(M) * gpt;
    const uint8_t* const* eptr = v.eptr;
    const uint8_t* const tr = v.tier; const int tmode = tr ? v.tier_mode : 0;
    const bool one_slot = LEAN && I % rows_per_wg == 0;
    // perm (12-08, verify rows): the routes sorted by expert, launched tile-major -- every route of one expert
    // reads the same weight rows in adjacent work-groups, so the repeats come from cache, not VRAM.  The same
    // work-groups, the same arithmetic, only their order.
    const bool srt = perm && one_slot;
    const int ntile = one_slot ? I / rows_per_wg : 1, MK = M * K;
    return q.submit([&](sycl::handler& hc) {
        hc.depends_on(deps);
        sycl::local_accessor<float, 1> slmx(GX ? size_t(1) : size_t(H), hc);
        sycl::local_accessor<float, 1> e4s(256, hc);
        sycl::local_accessor<float, 1> e2s(16, hc);
        hc.parallel_for(
            sycl::nd_range<1>(n_groups * WG_SUBGROUPS * SG_SIZE, size_t(WG_SUBGROUPS) * SG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int lid = int(it.get_local_id(0));
                const int lsz = WG_SUBGROUPS * SG_SIZE;
                const int g0 = int(it.get_group(0));
                const int pr = srt ? perm[g0 % MK] : 0;
                const int token = srt ? pr / K : g0 / gpt;
                const int lg    = srt ? (pr % K) * ntile + g0 / MK : g0 % gpt;
                if (one_slot) {
                    const int wrow = lg * rows_per_wg;
                    if (wrow < K * I && tmoe_eff(d_expert[int64_t(token) * K + wrow / I], tr, tmode) < 0) {
                        if (lid < rows_per_wg && wrow + lid < K * I)
                            h[int64_t(token) * K * I + wrow + lid] = 0.0f;
                        return;
                    }
                }
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* e2 = e2s.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int b = lid; b < 256; b += lsz) e4[b] = e4m3_to_f32(uint8_t(b));
                if (lid < 16) e2[lid] = e2m1_to_f32(uint8_t(lid));
                const float* xt = x + int64_t(token) * H;
                if (!GX) for (int c = lid; c < H; c += lsz) slmx[c] = xt[c];
                sycl::group_barrier(it.get_group());
                const float* xs = slmx.template get_multi_ptr<sycl::access::decorated::no>().get();

                const auto sg   = it.get_sub_group();
                const int  lane = int(sg.get_local_id()[0]);
                const int  row0 = lg * rows_per_wg + int(sg.get_group_id()[0]) * R;

                const uint8_t* gp[R]; const uint8_t* up[R];
                const uint8_t* gs[R]; const uint8_t* us[R];
                float ga[R], ua[R], sgf[R], suf[R];
                bool  on[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    ga[r] = 0.0f; ua[r] = 0.0f; sgf[r] = 0.0f; suf[r] = 0.0f;
                    const int sr = row0 + r;
                    on[r] = sr < K * I;
                    gp[r] = up[r] = gs[r] = us[r] = nullptr;
                    if (!on[r]) continue;
                    const int slot = sr / I, i = sr % I;
                    const int e = tmoe_eff(d_expert[int64_t(token) * K + slot], tr, tmode);
                    if (e < 0) { on[r] = false; continue; }
                    const uint8_t* blk = eptr[e];
                    gp[r] = blk + L.gu_p + size_t(i) * (H / 2);
                    up[r] = blk + L.gu_p + size_t(I + i) * (H / 2);
                    gs[r] = blk + L.gu_s + size_t(i) * (H / 16);
                    us[r] = blk + L.gu_s + size_t(I + i) * (H / 16);
                    const float* g3 = reinterpret_cast<const float*>(blk + L.gsc);
                    sgf[r] = g3[0]; suf[r] = g3[1];
                }
                for (int k0 = lane * 32; k0 < H; k0 += SG_SIZE * 32) {
                    float xr[32];
                    if (GX) load_x32(xt + k0, xr);
                    const float* xk = GX ? xr : xs + k0;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (!on[r]) continue;
                        const sycl::uint4 pg = *reinterpret_cast<const sycl::uint4*>(gp[r] + k0 / 2);
                        const sycl::uint4 pu = *reinterpret_cast<const sycl::uint4*>(up[r] + k0 / 2);
                        ga[r] += nv_dot32(pg, load_s2(gs[r] + k0 / 16), xk, e2, e4);
                        ua[r] += nv_dot32(pu, load_s2(us[r] + k0 / 16), xk, e2, e4);
                    }
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float g = sycl::reduce_over_group(sg, ga[r], sycl::plus<float>());
                    const float u = sycl::reduce_over_group(sg, ua[r], sycl::plus<float>());
                    const int sr = row0 + r;
                    if (lane == 0 && sr < K * I)
                        h[int64_t(token) * K * I + sr] = on[r] ? silu_t(g * sgf[r]) * (u * suf[r]) : 0.0f;
                }
            });
    });
}

// ---------------------------------------------------------------------
// down + router-weighted sum over the k slots.  One sub-group owns R
// output rows of one token and walks all k experts.
// ---------------------------------------------------------------------
// LEAN (10-28): only the slots this table computes (expert >= 0, weight != 0 -- the ones the
// loop below reads) are staged, not all K * I values, and a work-group with none writes its
// zeros and leaves.  Used with R = 4: half the work-groups, so half the staging again.  Each
// row's arithmetic is unchanged.
template <int R, bool LEAN, bool GX = false>
sycl::event tmoe_down_r(sycl::queue& q, const TieredMoeView& v,
                        const int32_t* d_expert, const float* d_weight,
                        const float* h, float* y, int M,
                        const std::vector<sycl::event>& deps, bool tile_major = false) {
    const NvExpertLayout L = v.lay;
    const int H = L.H, I = L.I, K = v.top_k;
    const int rows_per_wg = WG_SUBGROUPS * R;
    const int gpt = (H + rows_per_wg - 1) / rows_per_wg;
    // tile_major (12-08, verify rows): every row's work-group for one output tile side by side, so the rows
    // that share an expert read its weight rows from cache.  The same work, only the order.
    const size_t n_groups = size_t(M) * gpt;
    const uint8_t* const* eptr = v.eptr;
    const uint8_t* const tr = v.tier; const int tmode = tr ? v.tier_mode : 0;
    return q.submit([&](sycl::handler& hc) {
        hc.depends_on(deps);
        sycl::local_accessor<float, 1> slmh(GX ? size_t(1) : size_t(K) * I, hc);
        sycl::local_accessor<float, 1> e4s(256, hc);
        sycl::local_accessor<float, 1> e2s(16, hc);
        hc.parallel_for(
            sycl::nd_range<1>(n_groups * WG_SUBGROUPS * SG_SIZE, size_t(WG_SUBGROUPS) * SG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int lid = int(it.get_local_id(0));
                const int lsz = WG_SUBGROUPS * SG_SIZE;
                const int token = tile_major ? int(it.get_group(0)) % M : int(it.get_group(0)) / gpt;
                const int lg    = tile_major ? int(it.get_group(0)) / M : int(it.get_group(0)) % gpt;
                const float* ht = h + int64_t(token) * K * I;
                uint32_t act = 0;                  // LEAN: the slots the loop below reads
                if (LEAN) {
                    for (int s = 0; s < K; ++s) {
                        const int64_t rt = int64_t(token) * K + s;
                        if (tmoe_eff(d_expert[rt], tr, tmode) >= 0 && d_weight[rt] != 0.0f) act |= 1u << s;
                    }
                    if (!act) {
                        const int o = lg * rows_per_wg + lid;
                        if (lid < rows_per_wg && o < H) y[int64_t(token) * H + o] = 0.0f;
                        return;
                    }
                }
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* e2 = e2s.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int b = lid; b < 256; b += lsz) e4[b] = e4m3_to_f32(uint8_t(b));
                if (lid < 16) e2[lid] = e2m1_to_f32(uint8_t(lid));
                if (GX) {
                } else if (LEAN) {
                    for (int c = lid; c < K * I; c += lsz)
                        if ((act >> (c / I)) & 1u) slmh[c] = ht[c];
                } else
                for (int c = lid; c < K * I; c += lsz) slmh[c] = ht[c];
                sycl::group_barrier(it.get_group());
                const float* hs = slmh.template get_multi_ptr<sycl::access::decorated::no>().get();

                const auto sg   = it.get_sub_group();
                const int  lane = int(sg.get_local_id()[0]);
                const int  o0   = lg * rows_per_wg + int(sg.get_group_id()[0]) * R;
                float total[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) total[r] = 0.0f;
                for (int slot = 0; slot < K; ++slot) {
                    const int64_t route = int64_t(token) * K + slot;
                    const int   e  = tmoe_eff(d_expert[route], tr, tmode);
                    const float rw = d_weight[route];
                    if (e < 0 || rw == 0.0f) continue;
                    const uint8_t* blk = eptr[e];
                    const float sd = reinterpret_cast<const float*>(blk + L.gsc)[2];
                    float acc[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                    for (int k0 = lane * 32; k0 < I; k0 += SG_SIZE * 32) {
                        float hr[32];
                        if (GX) load_x32(ht + slot * I + k0, hr);
                        const float* hk = GX ? hr : hs + slot * I + k0;
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int o = o0 + r;
                            if (o >= H) continue;
                            const sycl::uint4 pv = *reinterpret_cast<const sycl::uint4*>(
                                blk + L.dn_p + size_t(o) * (I / 2) + k0 / 2);
                            acc[r] += nv_dot32(pv, load_s2(blk + L.dn_s + size_t(o) * (I / 16) + k0 / 16),
                                               hk, e2, e4);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) total[r] = sycl::fma(rw * sd, acc[r], total[r]);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int o = o0 + r;
                    const float t = sycl::reduce_over_group(sg, total[r], sycl::plus<float>());
                    if (lane == 0 && o < H) y[int64_t(token) * H + o] = t;
                }
            });
    });
}

// ---- 12-08: the verify rows' experts read ONCE (Xenithium moe_decode: one work-group per routed expert, every row
// that routes to it).  tab: [M*K] the owner entry's expert (the first (row, slot) of each expert, -1 otherwise), then
// [M*K][MRX] each row's slot of that expert (-1 none), written by gate_up's tile-0 work-groups for down to read.
// gate_up: h[row][slot][i] bit for bit as tmoe_gate_up_r (the same nv_dot32 per row and lane order).  down: each
// row's experts summed in owner order (not slot order): fp32 rounding differs from tmoe_down_r.
template <int MRX>
sycl::event tmoe_gate_up_rows(sycl::queue& q, const TieredMoeView& v, const int32_t* d_expert, const float* x,
                              float* h, int M, int32_t* tab, const std::vector<sycl::event>& deps) {
    const NvExpertLayout L = v.lay;
    const int H = L.H, I = L.I, K = v.top_k, MK = M * K;
    constexpr int RS = 2;                                // intermediate rows (gate + up) a sub-group: one x load, 4 rows
    constexpr int RPW = WG_SUBGROUPS * RS;
    const int gpt = (I + RPW - 1) / RPW;
    const uint8_t* const* eptr = v.eptr;
    const uint8_t* const tr = v.tier; const int tmode = tr ? v.tier_mode : 0;
    // the owner table, once (12-08 g20: every gate_up work-group searching the routes itself cost ~6 ms a step)
    q.submit([&](sycl::handler& hc) {
        hc.depends_on(deps);
        hc.parallel_for(sycl::range<1>(size_t(MK)), [=](sycl::id<1> jid) {
            const int j = int(jid[0]);
            const int e = tmoe_eff(d_expert[j], tr, tmode);
            bool owner = e >= 0;
            for (int jj = 0; jj < j && owner; ++jj)
                if (d_expert[jj] == d_expert[j]) owner = false;
            tab[j] = owner ? e : -1;
            for (int m = 0; m < MRX; ++m) {
                int k = -1;
                if (owner && m < M)
                    for (int kk = 0; kk < K; ++kk)
                        if (d_expert[m * K + kk] == d_expert[j]) { k = kk; break; }
                tab[MK + j * MRX + m] = k;
            }
        });
    });
    return q.submit([&](sycl::handler& hc) {
        sycl::local_accessor<float, 1> e4s(256, hc);
        sycl::local_accessor<float, 1> e2s(16, hc);
        hc.parallel_for(
            sycl::nd_range<1>(size_t(MK) * gpt * WG_SUBGROUPS * SG_SIZE, size_t(WG_SUBGROUPS) * SG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int lid = int(it.get_local_id(0));
                const int lsz = WG_SUBGROUPS * SG_SIZE;
                const int g0 = int(it.get_group(0));
                const int j = g0 / gpt, lg = g0 % gpt;
                const int e = tab[j];
                if (e < 0) return;                       // uniform over the work-group
                int km[MRX];
                #pragma unroll
                for (int m = 0; m < MRX; ++m) km[m] = tab[MK + j * MRX + m];
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* e2 = e2s.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int b = lid; b < 256; b += lsz) e4[b] = e4m3_to_f32(uint8_t(b));
                if (lid < 16) e2[lid] = e2m1_to_f32(uint8_t(lid));
                sycl::group_barrier(it.get_group());
                const auto sg = it.get_sub_group();
                const int lane = int(sg.get_local_id()[0]);
                const int i0 = lg * RPW + int(sg.get_group_id()[0]) * RS;
                if (i0 >= I) return;                     // uniform over the sub-group (no barrier after)
                const uint8_t* blk = eptr[e];
                const float* g3 = reinterpret_cast<const float*>(blk + L.gsc);
                const uint8_t* gp[RS]; const uint8_t* up[RS]; const uint8_t* gs[RS]; const uint8_t* us[RS];
                #pragma unroll
                for (int r = 0; r < RS; ++r) {
                    const int i = sycl::min(i0 + r, I - 1);
                    gp[r] = blk + L.gu_p + size_t(i) * (H / 2);
                    up[r] = blk + L.gu_p + size_t(I + i) * (H / 2);
                    gs[r] = blk + L.gu_s + size_t(i) * (H / 16);
                    us[r] = blk + L.gu_s + size_t(I + i) * (H / 16);
                }
                float ga[MRX][RS], ua[MRX][RS];
                #pragma unroll
                for (int m = 0; m < MRX; ++m)
                    #pragma unroll
                    for (int r = 0; r < RS; ++r) { ga[m][r] = 0.0f; ua[m][r] = 0.0f; }
                for (int k0 = lane * 32; k0 < H; k0 += SG_SIZE * 32) {
                    sycl::uint4 pg[RS], pu[RS]; uint32_t sg2[RS], su2[RS];
                    #pragma unroll
                    for (int r = 0; r < RS; ++r) {
                        pg[r] = *reinterpret_cast<const sycl::uint4*>(gp[r] + k0 / 2);
                        pu[r] = *reinterpret_cast<const sycl::uint4*>(up[r] + k0 / 2);
                        sg2[r] = load_s2(gs[r] + k0 / 16); su2[r] = load_s2(us[r] + k0 / 16);
                    }
                    #pragma unroll
                    for (int m = 0; m < MRX; ++m) {
                        if (km[m] < 0) continue;
                        float xr[32];
                        load_x32(x + int64_t(m) * H + k0, xr);
                        #pragma unroll
                        for (int r = 0; r < RS; ++r) {
                            ga[m][r] += nv_dot32(pg[r], sg2[r], xr, e2, e4);
                            ua[m][r] += nv_dot32(pu[r], su2[r], xr, e2, e4);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MRX; ++m) {
                    if (km[m] < 0) continue;
                    #pragma unroll
                    for (int r = 0; r < RS; ++r) {
                        const float g = sycl::reduce_over_group(sg, ga[m][r], sycl::plus<float>());
                        const float u = sycl::reduce_over_group(sg, ua[m][r], sycl::plus<float>());
                        if (lane == 0 && i0 + r < I) h[(int64_t(m) * K + km[m]) * I + i0 + r] = silu_t(g * g3[0]) * (u * g3[1]);
                    }
                }
            });
    });
}

// down: work-group (output tile, split sp) sums the owner entries j = sp, sp + S, ... into part[sp][m][o]; a second
// kernel adds the S partials in split order (deterministic).  One work-group a tile walking every expert was 1.5x
// SLOWER than the per-row kernels (12-08 g18-rows: 11.4 vs 7.5 ms a step at M=5): too few groups, a long serial loop.
template <int R, int MRX, int S>
sycl::event tmoe_down_rows(sycl::queue& q, const TieredMoeView& v, const float* d_weight, const float* h, float* y,
                           int M, const int32_t* tab, float* part, const std::vector<sycl::event>& deps) {
    const NvExpertLayout L = v.lay;
    const int H = L.H, I = L.I, K = v.top_k, MK = M * K;
    const int rows_per_wg = WG_SUBGROUPS * R;
    const int gpt = (H + rows_per_wg - 1) / rows_per_wg;
    const uint8_t* const* eptr = v.eptr;
    q.submit([&](sycl::handler& hc) {
        hc.depends_on(deps);
        sycl::local_accessor<float, 1> e4s(256, hc);
        sycl::local_accessor<float, 1> e2s(16, hc);
        hc.parallel_for(
            sycl::nd_range<1>(size_t(gpt) * S * WG_SUBGROUPS * SG_SIZE, size_t(WG_SUBGROUPS) * SG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int lid = int(it.get_local_id(0));
                const int lsz = WG_SUBGROUPS * SG_SIZE;
                const int sp = int(it.get_group(0)) % S, tile = int(it.get_group(0)) / S;
                float* e4 = e4s.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* e2 = e2s.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int b = lid; b < 256; b += lsz) e4[b] = e4m3_to_f32(uint8_t(b));
                if (lid < 16) e2[lid] = e2m1_to_f32(uint8_t(lid));
                sycl::group_barrier(it.get_group());
                const auto sg = it.get_sub_group();
                const int lane = int(sg.get_local_id()[0]);
                const int o0 = tile * rows_per_wg + int(sg.get_group_id()[0]) * R;
                float total[MRX][R];
                #pragma unroll
                for (int m = 0; m < MRX; ++m)
                    #pragma unroll
                    for (int r = 0; r < R; ++r) total[m][r] = 0.0f;
                for (int j = sp; j < MK; j += S) {
                    const int e = tab[j];
                    if (e < 0) continue;
                    int km[MRX]; float sc[MRX];
                    const uint8_t* blk = eptr[e];
                    const float sd = reinterpret_cast<const float*>(blk + L.gsc)[2];
                    #pragma unroll
                    for (int m = 0; m < MRX; ++m) {
                        km[m] = m < M ? tab[MK + j * MRX + m] : -1;
                        const float rw = km[m] >= 0 ? d_weight[m * K + km[m]] : 0.0f;
                        if (rw == 0.0f) km[m] = -1;
                        sc[m] = rw * sd;
                    }
                    for (int k0 = lane * 32; k0 < I; k0 += SG_SIZE * 32) {
                        sycl::uint4 pv[R]; uint32_t s2[R];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int o = sycl::min(o0 + r, H - 1);
                            pv[r] = *reinterpret_cast<const sycl::uint4*>(blk + L.dn_p + size_t(o) * (I / 2) + k0 / 2);
                            s2[r] = load_s2(blk + L.dn_s + size_t(o) * (I / 16) + k0 / 16);
                        }
                        #pragma unroll
                        for (int m = 0; m < MRX; ++m) {
                            if (km[m] < 0) continue;
                            float hr[32];
                            load_x32(h + (int64_t(m) * K + km[m]) * I + k0, hr);
                            #pragma unroll
                            for (int r = 0; r < R; ++r)
                                total[m][r] = sycl::fma(sc[m], nv_dot32(pv[r], s2[r], hr, e2, e4), total[m][r]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MRX; ++m) {
                    if (m >= M) continue;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int o = o0 + r;
                        const float t = sycl::reduce_over_group(sg, total[m][r], sycl::plus<float>());
                        if (lane == 0 && o < H) part[(int64_t(sp) * M + m) * H + o] = t;
                    }
                }
            });
    });
    const size_t n = size_t(M) * H;
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        float t = 0.0f;
        #pragma unroll
        for (int k = 0; k < S; ++k) t += part[int64_t(k) * n + i];
        y[i] = t;
    });
}

} // namespace

// GRIMOIRE_TMOE_ROWS=1 (12-08, default OFF): verify rows (2..8) read each routed expert once.  MEASURED two B70s TP,
// Flash-Next DFlash2 served bench, M=5 VRAM-expert time a step: per-row kernels 7.3 ms; these 11.4 (one group a tile),
// 10.9 (8 splits), 10.2 (owner prep kernel), 8.9 (2 / 4 rows a sub-group).  Scalar fp32 math re-reads the activations
// once per weight row; Xenithium's version is DPAS on bf16 rows.
bool tmoe_rows_ok(const TieredMoeView& v, int M) {
    static const bool on = [] { const char* e = std::getenv("GRIMOIRE_TMOE_ROWS"); return e && *e == '1'; }();
    return on && M >= 2 && M <= 8 && v.lay.H % 32 == 0 && v.lay.I % 32 == 0 && v.top_k <= 32;
}
sycl::event launch_tmoe_rows_gate_up(sycl::queue& q, const TieredMoeView& v, const int32_t* d_expert,
                                     const float* x, float* h, int M, int32_t* tab,
                                     const std::vector<sycl::event>& deps) {
    return tmoe_gate_up_rows<8>(q, v, d_expert, x, h, M, tab, deps);
}
sycl::event launch_tmoe_rows_down(sycl::queue& q, const TieredMoeView& v, const float* d_weight, const float* h,
                                  float* y, int M, const int32_t* tab, float* part, const std::vector<sycl::event>& deps) {
    return tmoe_down_rows<4, 8, 8>(q, v, d_weight, h, y, M, tab, part, deps);
}

// GRIMOIRE_TMOE_LEAN=0: the kernels as they were before 10-28 (every slot staged and walked).
// GRIMOIRE_TMOE_GX=0: lean, but the activations still read from the SLM copy.
static bool tmoe_lean() {
    static const bool on = [] { const char* e = std::getenv("GRIMOIRE_TMOE_LEAN"); return !(e && *e == '0'); }();
    return on;
}
static bool tmoe_gx() {
    static const bool on = [] { const char* e = std::getenv("GRIMOIRE_TMOE_GX"); return !(e && *e == '0'); }();
    return on;
}

sycl::event launch_tmoe_gate_up(sycl::queue& q, const TieredMoeView& v,
                                const int32_t* d_expert, const float* x, float* h,
                                int M, const std::vector<sycl::event>& deps, const int32_t* perm) {
    if (tmoe_lean() && tmoe_gx() && v.lay.H % 32 == 0)
        return tmoe_gate_up_r<2, true, true>(q, v, d_expert, x, h, M, deps, perm);
    if (tmoe_lean()) return tmoe_gate_up_r<2, true>(q, v, d_expert, x, h, M, deps, perm);
    return tmoe_gate_up_r<2, false>(q, v, d_expert, x, h, M, deps);
}

sycl::event launch_tmoe_down(sycl::queue& q, const TieredMoeView& v,
                             const int32_t* d_expert, const float* d_weight,
                             const float* h, float* y, int M,
                             const std::vector<sycl::event>& deps, bool tile_major) {
    if (tmoe_lean() && tmoe_gx() && v.top_k <= 32 && v.lay.I % 32 == 0)
        return tmoe_down_r<4, true, true>(q, v, d_expert, d_weight, h, y, M, deps, tile_major);
    if (tmoe_lean() && v.top_k <= 32) return tmoe_down_r<4, true>(q, v, d_expert, d_weight, h, y, M, deps, tile_major);
    return tmoe_down_r<2, false>(q, v, d_expert, d_weight, h, y, M, deps, tile_major);
}

} // namespace b70
