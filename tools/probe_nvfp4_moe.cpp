// SPDX-License-Identifier: GPL-3.0-or-later
// probe_nvfp4_moe (2026-12-07): how fast is the prompt pass's per-expert NVFP4 FFN (launch_nvfp4_expert_ffn,
// libgrimoire_gemm.so) at Flash-Next's shape (H 2560, I 640)?  A layer of a 32K-row prompt on one TP rank runs
// ~256 experts of ~640 rows each; this times NE experts of M rows back to back (in-order queue, one wait) and
// prints ms and effective TFLOP/s (2 * M * (2I*H + H*I) a expert).  Weights: NB distinct VRAM blocks of random
// E2M1 nibbles with E4M3 scales of 1.0 (byte 0x38), so the numbers are finite.  No model load.
// Build: icpx -fsycl -O2 -I include tools/probe_nvfp4_moe.cpp -Lbin -lgrimoire_gemm -Wl,-rpath,'$ORIGIN' -o bin/probe_nvfp4_moe
// Safety: a tiny first rep (1 expert, 16 rows); every later rep is skipped once the run passes 60 s.
#include <sycl/sycl.hpp>
#include "b70/tiered_moe.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;

int main(int argc, char** argv) {
    const int H = 2560, I = 640, NB = 16;
    const int NE = argc > 1 ? std::atoi(argv[1]) : 128;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const b70::NvExpertLayout L = b70::NvExpertLayout::make(H, I);
    std::vector<uint8_t> hb(L.bytes);
    std::mt19937 rng(7);
    for (size_t i = 0; i < L.bytes; ++i) hb[i] = uint8_t(rng());
    for (size_t i = L.gu_s; i < L.dn_p; ++i) hb[i] = 0x38;          // E4M3 1.0
    for (size_t i = L.dn_s; i < L.gsc; ++i) hb[i] = 0x38;
    std::vector<uint8_t*> blk(NB);
    for (int b = 0; b < NB; ++b) {
        blk[size_t(b)] = sycl::malloc_device<uint8_t>(L.bytes, q);
        q.memcpy(blk[size_t(b)], hb.data(), L.bytes);
    }
    const int MMAX = 2048;
    std::vector<bf16> ha(size_t(MMAX) * H);
    for (auto& v : ha) v = bf16(float(int(rng() % 2001) - 1000) * 1e-3f);
    bf16* A = sycl::malloc_device<bf16>(size_t(MMAX) * H, q);
    bf16* hbuf = sycl::malloc_device<bf16>(size_t(MMAX) * I, q);
    float* out = sycl::malloc_device<float>(size_t(MMAX) * H, q);
    bf16* scratch = sycl::malloc_device<bf16>(size_t(2) * I * H, q);
    q.memcpy(A, ha.data(), ha.size() * sizeof(bf16)).wait();
    const auto t_start = std::chrono::steady_clock::now();
    auto run = [&](int ne, int M) {
        if (std::chrono::steady_clock::now() - t_start > std::chrono::seconds(60)) {
            std::printf("  skipped M=%d (60 s budget)\n", M);
            return;
        }
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < ne; ++e)
            b70::launch_nvfp4_expert_ffn(q, blk[size_t(e % NB)], L, 1.f, 1.f, 1.f, A, hbuf, out, M, scratch, {},
                                         nullptr);
        q.wait();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double flop = 2.0 * double(M) * (2.0 * I * H + double(H) * I) * ne;
        std::printf("  %4d experts x %5d rows: %8.2f ms  (%.3f ms an expert, %.1f TFLOP/s)\n", ne, M, ms, ms / ne,
                    flop / ms * 1e-9);
    };
    run(1, 16);                     // tiny first rep (JIT-free AOT, but first touch)
    for (int M : {16, 64, 256, 640, 1280, 2048}) { run(4, M); run(NE, M); }
    std::vector<float> ho(16);
    q.memcpy(ho.data(), out, 16 * sizeof(float)).wait();
    std::printf("out[0..3] %g %g %g %g\nPROBE_DONE\n", ho[0], ho[1], ho[2], ho[3]);
    return 0;
}
