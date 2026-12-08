// SPDX-License-Identifier: GPL-3.0-or-later
// Flash-Next prompt experts: ONE grouped GEMM launch per projection for a list of tiered NVFP4 experts (12-07).
// Port of tools/inkling2_moe_gemm.cpp's ink_moe_nv_es_impl (Inkling 2 prompt experts, 1,000 -> 8,000 tok/s): the same
// ESIMD kernel (8 m-threads x 2 n-threads, B decoded once a 128-K step into SLM, DPAS, decode interleaved into the DPAS,
// split barrier), plus (a) a weight / scale base pointer per expert (tiered blocks live anywhere: VRAM pool or ring
// slot), (b) gate rows x outer, up rows x outer2 (Flash-Next's two global scales), (c) the plain SwiGLU epilogue with
// gate rows [0, I) and up rows [I, 2I) of a block (b70::NvExpertLayout).  Built as its own library with
// -cl-intel-256-GRF-per-thread -doubleGRF (like libink_moe.so).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include "b70/fn_moe_nv.hpp"

#include <cstdint>
#include <limits>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace ink {
constexpr std::size_t expert_tile_offset(int row, int k, int width, int words_per_row) {
    return (std::size_t(row / 16) * (width / 128) + k / 128) * (16 * words_per_row);
}
}  // namespace ink

namespace { template <int F, int EPI, bool Tiled, int TN, int RBH, bool SPB, int ILV> class FnMoeNvEs; }

// TN = n-threads a work-group (each 32 columns): a tile's A rows are read from L2 once per work-group, so a wider
// work-group (TN 4: 128 columns, 32 threads) halves the A traffic of TN 2 (64 columns, 16 threads).
// SPB: three decoded-B buffers and a split barrier a step (decode of the next step beside the other threads' DPAS)
// ILV bit 0: the next step's decode split in four, each quarter inside one 32-K block of this step's DPAS (one basic
// block: the compiler overlaps the SLM table reads and the conversions with the DPAS); bit 1: the next 32 K's A rows
// prefetched into L1 a 32-K block ahead (urakozz's PF_A).  Same decoded words, same DPAS chains.
template <int F, int EPI, bool Tiled = false, int TN = 2, int RBH = 1, bool SPB = false, int ILV = 0>
static sycl::event fn_moe_nv_es_impl(sycl::queue& q, const b70::FnNvArgs& g, const std::vector<sycl::event>& deps) {
    static_assert(!Tiled || F == 0);
    constexpr int MC2E = 256 * RBH, MT = 32 * RBH, TMT = MC2E / MT, TNT = TN, TPW = TMT * TNT;
    constexpr int NRB = 4 * RBH;                // 8-row blocks a thread
    constexpr int CG = 2 * TNT;                 // 16-column groups per work-group
    constexpr int STEP = 4 * CG * 2 * 512;      // bytes of decoded B per 128 K
    constexpr int NC = 4 * CG / TPW;            // (32-K block, group) pairs a thread decodes
    static_assert(NC * TPW == 4 * CG, "decode pairs must split evenly");
    const int nG = g.Ne / (32 * TNT);
    return q.submit([&](sycl::handler& h) {
        const b70::FnNvArgs a = g;
        h.depends_on(deps);
        h.parallel_for<FnMoeNvEs<F, EPI, Tiled, TN, RBH, SPB, ILV>>(sycl::nd_range<1>(size_t(a.T) * nG * TPW, TPW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
            const float o = a.outer[u], o2 = a.outer2 ? a.outer2[u] : o;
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
            const uint32_t* payw = reinterpret_cast<const uint32_t*>(a.upay ? reinterpret_cast<const uint8_t*>(a.upay[u]) : a.pay);
            const unsigned PW = unsigned(F == 0 ? a.K / 2 : a.K) - 1, PH = unsigned(a.rows_total) - 1, PP = PW;
            const uint32_t* sclw = reinterpret_cast<const uint32_t*>(a.uscl ? reinterpret_cast<const uint8_t*>(a.uscl[u]) : a.scl);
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
                    // Flash-Next (fnact): a thread's two 16-column groups = 16 gate rows and the matching 16 up rows
                    const int rh = a.fnact ? ((cg & 1) ? a.Ne / 2 : 0) + nbc * 16 : el * a.Ne + nbc * 32 + (cg & 1) * 16;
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
                    const float oo = (a.fnact && (cg & 1)) ? o2 : o;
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
                                f.template select<16, 2>(0) = (lo.template bit_cast_view<float>().read() * s16) * oo;
                                f.template select<16, 2>(1) = (hi.template bit_cast_view<float>().read() * s16) * oo;
                                es::simd<bfx, 32> bb(f);
                                vb.template select<16, 1>((hk * 8 + kp) * 16) = bb.template bit_cast_view<uint32_t>().read();
                            } else {
                                es::simd<float, 16> lof = (lo.template bit_cast_view<float>().read() * s16) * oo;
                                es::simd<float, 16> hif = (hi.template bit_cast_view<float>().read() * s16) * oo;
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
                    const float oo = (a.fnact && (cg & 1)) ? o2 : o;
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
                                f = (f * s32) * oo;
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
                            f.template select<16, 2>(0) = (lo.template bit_cast_view<float>().read() * s16) * oo;
                            f.template select<16, 2>(1) = (hi.template bit_cast_view<float>().read() * s16) * oo;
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
                if (a.fnact) {
                    // h = silu(g) * u (g, u = the sums with the outer scales in the weights), RNE to bf16, [rows][Ne / 2]
                    uint32_t* He = reinterpret_cast<uint32_t*>(a.act + size_t(rbase) * (a.Ne / 2));
                    const unsigned HW2 = unsigned(a.Ne / 2) * 2 - 1;
#pragma unroll
                    for (int rb = 0; rb < NRB; ++rb) {
                        if (rb >= nrb) break;
                        const es::simd<float, 128> gt = acc.template select<128, 1>((rb * 2 + 0) * 128);
                        const es::simd<float, 128> up = acc.template select<128, 1>((rb * 2 + 1) * 128);
                        const es::simd<float, 128> hv = gt * es::inv(1.0f + es::exp2(gt * -1.4426950408889634f)) * up;
                        es::simd<bfx, 128> hb(hv);
                        es::store_2d<uint32_t, 8, 8>(He, HW2, AH, HW2, nb * 8, m0 + 8 * rb,
                                                     es::simd<uint32_t, 64>(hb.template bit_cast_view<uint32_t>().read()));
                    }
                    return;
                }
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

namespace b70 {
const uint32_t* fn_e2m1_pair_lut(sycl::queue& q) {
    static uint32_t* lut = nullptr;
    if (!lut) {
        static const uint32_t mag[8] = {0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u};
        std::vector<uint32_t> h(256);
        for (int b = 0; b < 256; ++b)
            h[size_t(b)] = (mag[b & 7] | ((b & 8) ? 0x8000u : 0u)) | ((mag[(b >> 4) & 7] | ((b & 0x80) ? 0x8000u : 0u)) << 16);
        lut = sycl::malloc_device<uint32_t>(256, q);
        q.memcpy(lut, h.data(), 1024).wait();
    }
    return lut;
}

bool fn_moe_nv_supported(int Ne, int K) { return Ne % 64 == 0 && K % 128 == 0; }

// 512-row tiles, decode interleaved into the DPAS with the table-free NVFP4 decode and a split barrier (Inkling's
// default, ILV 21); exact decode bf16((e2m1 x e4m3) x outer).
sycl::event fn_moe_nv_grouped(sycl::queue& q, const FnNvArgs& g0, const std::vector<sycl::event>& deps) {
    FnNvArgs g = g0;
    g.rows_tile = 512; g.dmode = 0; g.t16 = true; g.pfa = false; g.nobar = false; g.tiled = false; g.fmt = 0;
    if (!fn_moe_nv_supported(g.Ne, g.K)) throw std::runtime_error("fn_moe_nv_grouped: Ne % 64 / K % 128");
    return g.act ? fn_moe_nv_es_impl<0, 1, false, 2, 2, false, 21>(q, g, deps)
                 : fn_moe_nv_es_impl<0, 0, false, 2, 2, false, 21>(q, g, deps);
}
}  // namespace b70

// ---------------------------------------------------------------------------------------------------------------
// Flash-Next QSA prompt attention over each row's OWN selection (12-07; Xenithium's qsa attn design: one work-group
// per (row, kv head), the kv head's G query heads as the DPAS rows, the row's selected blocks + its tail as the keys).
// Grimoire's masked flash kernel (launch_flash_prefill_qsa) walks every key of a tile of rows and masks: at 32K it
// costs what dense attention costs (2.96 s of 4.6 s).  Here a row reads its 513 blocks (2,052 keys) only.
// Cache: FP8 E4M3, K dim-major [kv head][dim][position], V key-major [kv head][position][dim] (Grimoire's default,
// kv_kmajor off).  4 threads a work-group, each 64 of the 256 dims: Q.K partials summed in SLM in thread order (every
// thread then holds the same scores and runs the same online softmax), P.V on its own dims.  E4M3 -> fp16 bits =
// value x 2^-8 exactly -> bf16 exactly; the 2^8 is folded into the score scale and the output.
// ---------------------------------------------------------------------------------------------------------------
namespace { template <int G> class FnQsaPromptK; }
namespace {
inline float fn_hmax32(sycl::ext::intel::esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<float, 16> a = v.template select<16, 1>(0), a2 = v.template select<16, 1>(16);
    a.merge(a2, a2 > a);
    es::simd<float, 8> b = a.template select<8, 1>(0), b2 = a.template select<8, 1>(8);
    b.merge(b2, b2 > b);
    es::simd<float, 4> c = b.template select<4, 1>(0), c2 = b.template select<4, 1>(4);
    c.merge(c2, c2 > c);
    const float x0 = c[0] > c[1] ? float(c[0]) : float(c[1]);
    const float x1 = c[2] > c[3] ? float(c[2]) : float(c[3]);
    return x0 > x1 ? x0 : x1;
}
inline float fn_hsum32(sycl::ext::intel::esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<float, 16> a = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    es::simd<float, 8> b = a.template select<8, 1>(0) + a.template select<8, 1>(8);
    es::simd<float, 4> c = b.template select<4, 1>(0) + b.template select<4, 1>(4);
    es::simd<float, 2> d = c.template select<2, 1>(0) + c.template select<2, 1>(2);
    return float(d[0]) + float(d[1]);
}
// 16 E4M3 bytes -> 16 bf16 bit patterns of value x 2^-8 (exact)
inline sycl::ext::intel::esimd::simd<uint16_t, 16> fn_e4m3_bf(sycl::ext::intel::esimd::simd<uint8_t, 16> b) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    using bfx = sycl::ext::oneapi::bfloat16;
    es::simd<uint16_t, 16> u = b;
    es::simd<uint16_t, 16> hp = ((u & 0x7Fu) << 7) | ((u & 0x80u) << 8);
    es::simd<float, 16> f = hp.template bit_cast_view<sycl::half>().read();
    es::simd<bfx, 16> bb(f);
    return bb.template bit_cast_view<uint16_t>().read();
}

template <int G>
sycl::event fn_qsa_prompt_impl(sycl::queue& q, const float* qv, const uint8_t* kc, const uint8_t* vc, float* out,
                               int rows, int start, int QH, int KVH, int seq_cap, float scale, const int32_t* bsel,
                               int BTK, const std::vector<sycl::event>& deps) {
    static_assert(G <= 16 && G > 8, "two 8-row DPAS blocks of heads");
    constexpr int HD = 256, NT = 4, DT = HD / NT;
    const float s2 = scale * 256.0f * 1.4426950408889634f;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for<FnQsaPromptK<G>>(sycl::nd_range<1>(size_t(rows) * KVH * NT, NT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace es = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bfx = sycl::ext::oneapi::bfloat16;
            constexpr float NINF = -std::numeric_limits<float>::infinity();
            es::slm_init<NT * 2048>();
            const int t = int(it.get_local_id(0));
            const int g = int(it.get_group(0));
            const int r = g / KVH, kvh = g % KVH;
            const int seq = start + r + 1, tailb = seq >> 2, ntail = seq - (tailb << 2);
            const int D0 = t * DT;
            // Q -> A operands [mb][ks][8 heads][16 dims] (bf16), padded heads 0
            es::simd<bfx, 2 * 4 * 128> aq = bfx(0.0f);
#pragma unroll
            for (int i = 0; i < G; ++i) {
                es::simd<float, 64> qf = es::block_load<float, 64>(qv + (size_t(r) * QH + size_t(kvh) * G + i) * HD + D0);
                es::simd<bfx, 64> qb(qf);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks)
                    aq.template select<16, 1>(((i >> 3) * 4 + ks) * 128 + (i & 7) * 16) = qb.template select<16, 1>(16 * ks);
            }
            es::simd<float, 2 * 4 * 128> o = 0.0f;      // [mb][db][8][16]
            es::simd<float, 16> m = NINF, l = 0.0f;
            const uint32_t* kw = reinterpret_cast<const uint32_t*>(kc + size_t(kvh) * HD * seq_cap);
            const uint8_t* vh = vc + size_t(kvh) * seq_cap * HD;
            const int32_t* lst = bsel + size_t(r) * BTK;
            const int nch = (BTK + 1 + 7) / 8;
            es::simd<int32_t, 8> j8(0, 1);
            for (int c = 0; c < nch; ++c) {
                es::simd<int32_t, 8> bl = -1;
                if (8 * c + 8 <= BTK) bl = es::block_load<int32_t, 8>(lst + 8 * c);
                es::simd<int32_t, 8> jv = j8 + 8 * c;
                bl.merge(es::simd<int32_t, 8>(tailb), jv == BTK);
                // a slot is live: a complete block below the tail, or the tail with tokens
                es::simd<int32_t, 8> ok = 0;
                ok.merge(es::simd<int32_t, 8>(1), (bl >= 0) & (bl < tailb) & (jv < BTK));
                if (ntail > 0) ok.merge(es::simd<int32_t, 8>(2), jv == BTK);
                es::simd<int32_t, 8> bs = 0;
                bs.merge(bl, ok > 0);
                // the 32 tokens' mask (0 / -inf), the same for every head
                es::simd<float, 32> mk = NINF;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int okj = ok[jj];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (okj == 1 || (okj == 2 && i < ntail)) mk[4 * jj + i] = 0.0f;
                }
                // S = Q K^T over this thread's 64 dims: [mb][nb][8][16]
                es::simd<float, 4 * 128> s = 0.0f;
                es::simd<uint32_t, 8> bo = es::simd<uint32_t, 8>(bs) * 4u;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    es::simd<uint32_t, 2 * 128> bk;      // [nb][kp][16 tokens]
#pragma unroll
                    for (int kp = 0; kp < 8; ++kp) {
                        const uint32_t d = uint32_t(D0 + 16 * ks + 2 * kp);
                        es::simd<uint32_t, 16> offs;
                        offs.template select<8, 1>(0) = bo + d * uint32_t(seq_cap);
                        offs.template select<8, 1>(8) = bo + (d + 1u) * uint32_t(seq_cap);
                        es::simd<uint32_t, 16> gw = es::gather<uint32_t, 16>(kw, offs);
#pragma unroll
                        for (int nb = 0; nb < 2; ++nb) {
                            es::simd<uint32_t, 4> lo4 = gw.template select<4, 1>(4 * nb);
                            es::simd<uint32_t, 4> hi4 = gw.template select<4, 1>(8 + 4 * nb);
                            es::simd<uint16_t, 16> lb = fn_e4m3_bf(lo4.template bit_cast_view<uint8_t>().read());
                            es::simd<uint16_t, 16> hb = fn_e4m3_bf(hi4.template bit_cast_view<uint8_t>().read());
                            bk.template select<16, 1>(nb * 128 + kp * 16) =
                                es::simd<uint32_t, 16>(lb) | (es::simd<uint32_t, 16>(hb) << 16);
                        }
                    }
#pragma unroll
                    for (int mb = 0; mb < 2; ++mb)
#pragma unroll
                        for (int nb = 0; nb < 2; ++nb) {
                            es::simd<bfx, 256> bkb = bk.template select<128, 1>(nb * 128).template bit_cast_view<bfx>().read();
                            es::simd<bfx, 128> ak = aq.template select<128, 1>((mb * 4 + ks) * 128);
                            s.template select<128, 1>((mb * 2 + nb) * 128) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                es::simd<float, 128>(s.template select<128, 1>((mb * 2 + nb) * 128)), bkb, ak);
                        }
                }
                // the four threads' partials, summed in thread order
                es::slm_block_store<float, 256>(unsigned(t) * 2048u, es::simd<float, 256>(s.template select<256, 1>(0)));
                es::slm_block_store<float, 256>(unsigned(t) * 2048u + 1024u, es::simd<float, 256>(s.template select<256, 1>(256)));
                es::barrier();
                es::simd<float, 4 * 128> sf;
                sf.template select<256, 1>(0) = es::slm_block_load<float, 256>(0u);
                sf.template select<256, 1>(256) = es::slm_block_load<float, 256>(1024u);
#pragma unroll
                for (int tt = 1; tt < NT; ++tt) {
                    sf.template select<256, 1>(0) += es::slm_block_load<float, 256>(unsigned(tt) * 2048u);
                    sf.template select<256, 1>(256) += es::slm_block_load<float, 256>(unsigned(tt) * 2048u + 1024u);
                }
                es::barrier();
                // online softmax per head (rows >= G: unused)
                es::simd<bfx, 2 * 2 * 128> pa = bfx(0.0f);   // [mb][kt][8][16 tokens]
                es::simd<float, 16> corr = 1.0f;
#pragma unroll
                for (int hh = 0; hh < G; ++hh) {
                    const int mb = hh >> 3, rr = hh & 7;
                    es::simd<float, 32> row;
                    row.template select<16, 1>(0) = sf.template select<16, 1>((mb * 2 + 0) * 128 + rr * 16);
                    row.template select<16, 1>(16) = sf.template select<16, 1>((mb * 2 + 1) * 128 + rr * 16);
                    row = row * s2 + mk;
                    const float cm = fn_hmax32(row);
                    const float mo = m[hh];
                    const float mn = mo > cm ? mo : cm;
                    const float ms = mn == NINF ? 0.0f : mn;
                    const float cr = mo == NINF ? 0.0f : float(es::exp2(es::simd<float, 1>(mo - ms))[0]);
                    es::simd<float, 32> p = es::exp2(row - ms);
                    l[hh] = float(l[hh]) * cr + fn_hsum32(p);
                    m[hh] = mn;
                    corr[hh] = cr;
                    es::simd<bfx, 32> pb(p);
                    pa.template select<16, 1>((mb * 2 + 0) * 128 + rr * 16) = pb.template select<16, 1>(0);
                    pa.template select<16, 1>((mb * 2 + 1) * 128 + rr * 16) = pb.template select<16, 1>(16);
                }
#pragma unroll
                for (int hh = 0; hh < G; ++hh) {
                    const int mb = hh >> 3, rr = hh & 7;
                    const float cr = corr[hh];
#pragma unroll
                    for (int db = 0; db < 4; ++db)
                        o.template select<16, 1>(((mb * 4 + db) * 8 + rr) * 16) *= cr;
                }
                // O += P V over this thread's dims
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    es::simd<uint32_t, 4 * 128> bv;      // [db][tp][16 dims]
#pragma unroll
                    for (int tp = 0; tp < 8; ++tp) {
                        const int tk = 16 * kt + 2 * tp, jj = tk >> 2, i0 = tk & 3;
                        const size_t pos = size_t(bs[jj]) * 4 + size_t(i0);
                        es::simd<uint32_t, 16> v0 = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(vh + pos * HD + D0));
                        es::simd<uint32_t, 16> v1 = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(vh + (pos + 1) * HD + D0));
                        es::simd<uint8_t, 64> b0 = v0.template bit_cast_view<uint8_t>().read();
                        es::simd<uint8_t, 64> b1 = v1.template bit_cast_view<uint8_t>().read();
#pragma unroll
                        for (int db = 0; db < 4; ++db) {
                            es::simd<uint16_t, 16> x0 = fn_e4m3_bf(b0.template select<16, 1>(16 * db));
                            es::simd<uint16_t, 16> x1 = fn_e4m3_bf(b1.template select<16, 1>(16 * db));
                            bv.template select<16, 1>(db * 128 + tp * 16) = es::simd<uint32_t, 16>(x0) | (es::simd<uint32_t, 16>(x1) << 16);
                        }
                    }
#pragma unroll
                    for (int mb = 0; mb < 2; ++mb)
#pragma unroll
                        for (int db = 0; db < 4; ++db) {
                            es::simd<bfx, 256> bvb = bv.template select<128, 1>(db * 128).template bit_cast_view<bfx>().read();
                            es::simd<bfx, 128> pk = pa.template select<128, 1>((mb * 2 + kt) * 128);
                            o.template select<128, 1>((mb * 4 + db) * 128) = xmx::dpas<8, 8, float, float, bfx, bfx>(
                                es::simd<float, 128>(o.template select<128, 1>((mb * 4 + db) * 128)), bvb, pk);
                        }
                }
            }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                const int mb = hh >> 3, rr = hh & 7;
                const float lv = l[hh];
                const float inv = lv > 0.0f ? 256.0f / lv : 0.0f;
                float* orow = out + (size_t(r) * QH + size_t(kvh) * G + hh) * HD + D0;
#pragma unroll
                for (int db = 0; db < 4; ++db)
                    es::block_store<float, 16>(orow + 16 * db, es::simd<float, 16>(o.template select<16, 1>(((mb * 4 + db) * 8 + rr) * 16)) * inv);
            }
        });
    });
}
}  // namespace

namespace b70 {
bool fn_qsa_prompt_ok(int head_dim, int num_heads, int num_kv_heads, int qrat, int seq_cap, int btk) {
    return head_dim == 256 && qrat == 4 && num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
           num_heads / num_kv_heads == 12 && seq_cap % 4 == 0 && btk % 8 == 0;
}
sycl::event fn_qsa_prompt(sycl::queue& q, const float* qv, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
                          int rows, int start_pos, int num_heads, int num_kv_heads, int seq_cap, float scale,
                          const int32_t* bsel, int btk, const std::vector<sycl::event>& deps) {
    return fn_qsa_prompt_impl<12>(q, qv, k_cache, v_cache, out, rows, start_pos, num_heads, num_kv_heads, seq_cap,
                                  scale, bsel, btk, deps);
}
}  // namespace b70
