// SPDX-License-Identifier: GPL-3.0-or-later
// Flash-Next prompt experts as one grouped ESIMD GEMM per projection (src/fn_moe_nv.cpp, libgrimoire_fnmoe.so).
#ifndef B70_FN_MOE_NV_HPP
#define B70_FN_MOE_NV_HPP

#include <sycl/sycl.hpp>
#include <cstdint>
#include <vector>

namespace b70 {

// The tile list and the per-unit tables are device memory.  A unit = one expert's rows of the launch:
//   uinfo[3u] = {0, first row of A / out (rows of this launch's A), rows}; tiles[2t] = {unit, 512-row block}.
//   upay[u] / uscl[u] = the expert's payload [Ne][K / 2] and E4M3 scales [Ne][K / 16] (b70::NvExpertLayout parts).
//   outer[u] multiplies rows [0, Ne / 2) when fnact, every row otherwise; outer2[u] rows [Ne / 2, Ne) when fnact.
// act != null (gate_up, fnact): h = bf16(silu(gate) * up) [rows][Ne / 2] at act; else fp32 out [rows][Ne].
struct FnNvArgs {
    const uint8_t* pay = nullptr; const uint8_t* scl = nullptr; int Ne = 0, K = 0, rows_total = 0;
    const uint16_t* A = nullptr; float* out = nullptr;
    const int* tiles = nullptr; int T = 0; const int* uinfo = nullptr; const float* outer = nullptr;
    const uint32_t* lut = nullptr;
    uint16_t* act = nullptr; float gcap = 0.f, ucap = 0.f;
    int fmt = 0;
    bool tiled = false;
    const int* Tdev = nullptr;
    int dmode = 0;
    uint16_t* outb = nullptr;
    int rows_tile = 512;
    bool pfa = false, t16 = true, nobar = false;
    // Flash-Next
    const uint64_t* upay = nullptr; const uint64_t* uscl = nullptr; const float* outer2 = nullptr;
    bool fnact = false;
};

const uint32_t* fn_e2m1_pair_lut(sycl::queue& q);
bool fn_moe_nv_supported(int Ne, int K);
sycl::event fn_moe_nv_grouped(sycl::queue& q, const FnNvArgs& a, const std::vector<sycl::event>& deps);
// QSA prompt rows over their own selection (bsel [rows][btk] block ids, -1 none; plus the row's tail block)
bool fn_qsa_prompt_ok(int head_dim, int num_heads, int num_kv_heads, int qrat, int seq_cap, int btk);
sycl::event fn_qsa_prompt(sycl::queue& q, const float* qv, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
                          int rows, int start_pos, int num_heads, int num_kv_heads, int seq_cap, float scale,
                          const int32_t* bsel, int btk, const std::vector<sycl::event>& deps);

}  // namespace b70
#endif
