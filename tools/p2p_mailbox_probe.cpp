// SPDX-License-Identifier: GPL-3.0-or-later
// p2p_mailbox_probe -- two processes (one per B70, both cards visible), a device-side two-rank all-reduce:
// every work-group writes its slice of this rank's bf16 partial straight into the PEER's VRAM inbox (a
// Level Zero IPC import of the peer's allocation), raises a per-work-group flag there, spins (time-bounded)
// on its own flag, then adds the peer's slice from its own VRAM.  No host step between the two cards.
//
// The question it answers (2026-12-07): what one small all-reduce costs this way on the Tower's P2P kernel,
// against Grimoire's host path (BAR small all-reduce, 37-55 us a call measured 12-03, ~96 calls a token).
//
//   rank 1:  ZE_AFFINITY_MASK=0,1 ./p2p_mailbox_probe 1 /tmp/mbx.sock &
//   rank 0:  ZE_AFFINITY_MASK=0,1 ./p2p_mailbox_probe 0 /tmp/mbx.sock
// Every result is checked (rank r's partial = (r + 1) * pattern, the sum = 3 * pattern, rounded as bf16).
#include "b70/ipc_socket.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <level_zero/ze_api.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
using clk = std::chrono::steady_clock;
constexpr int H = 2560;            // Flash-Next hidden
constexpr int MAXROWS = 64;
constexpr size_t SLOT_ELEMS = size_t(MAXROWS) * H;           // words a slot (fp32 capacity)
constexpr size_t DATA_BYTES = size_t(2) * SLOT_ELEMS * 4;   // two parity slots
constexpr size_t INBOX_BYTES = (DATA_BYTES + 65535) / 65536 * 65536;

inline uint16_t to_bf16(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float from_bf16(uint16_t b) { return sycl::bit_cast<float>(uint32_t(b) << 16); }

int connect_or_listen(int rank, const char* path) {
    int s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{}; a.sun_family = AF_UNIX; std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path);
    if (rank == 1) {
        ::unlink(path);
        if (::bind(s, (sockaddr*)&a, sizeof a) || ::listen(s, 1)) return -1;
        int c = ::accept(s, nullptr, nullptr); ::close(s); return c;
    }
    for (int i = 0; i < 600; ++i) {
        if (::connect(s, (sockaddr*)&a, sizeof a) == 0) return s;
        usleep(100000);
    }
    return -1;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { std::fprintf(stderr, "usage: %s RANK SOCKET [iters]\n", argv[0]); return 2; }
    const int rank = std::atoi(argv[1]);
    const int iters = argc > 3 ? std::atoi(argv[3]) : 2000;
    std::vector<sycl::device> gpus;
    for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_info<sycl::info::device::name>().find("B70") != std::string::npos) gpus.push_back(d);
    if (gpus.size() < 2) { std::printf("rank %d: %zu B70 visible -- both cards must be visible\n", rank, gpus.size()); return 1; }
    sycl::device dev = gpus[size_t(rank)];
    sycl::queue q(dev, sycl::property::queue::in_order{});
    auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
    ze_device_properties_t dp{}; dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES; zeDeviceGetProperties(zdev, &dp);
    std::printf("rank %d: %s, context devices %zu\n", rank, dev.get_info<sycl::info::device::name>().c_str(),
                q.get_context().get_devices().size());

    // own inbox: the peer writes into it, this rank reads it
    void* inbox = nullptr;
    ze_device_mem_alloc_desc_t md{}; md.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    if (zeMemAllocDevice(zctx, &md, INBOX_BYTES, 65536, zdev, &inbox) != ZE_RESULT_SUCCESS) { std::printf("alloc failed\n"); return 1; }
    q.memset(inbox, 0xFF, INBOX_BYTES).wait();   // every word empty
    ze_ipc_mem_handle_t own_h{};
    if (zeMemGetIpcHandle(zctx, inbox, &own_h) != ZE_RESULT_SUCCESS) { std::printf("ipc get failed\n"); return 1; }
    const int sock = connect_or_listen(rank, argv[2]);
    if (sock < 0) { std::printf("socket failed\n"); return 1; }
    int export_fd = -1; std::memcpy(&export_fd, &own_h, sizeof export_fd);
    ze_ipc_mem_handle_t peer_h{}; int got_fd = -1;
    auto snd = [&] { return b70::ipc::send_fd(sock, export_fd) && b70::ipc::write_all(sock, &own_h, sizeof own_h); };
    auto rcv = [&] { return b70::ipc::recv_fd(sock, got_fd) && b70::ipc::read_all(sock, &peer_h, sizeof peer_h); };
    if (!(rank == 0 ? snd() && rcv() : rcv() && snd())) { std::printf("handle exchange failed\n"); return 1; }
    std::memcpy(&peer_h, &got_fd, sizeof got_fd);
    void* peer = nullptr;
    ze_result_t r = zeMemOpenIpcHandle(zctx, zdev, peer_h, 0, &peer);
    if (r != ZE_RESULT_SUCCESS) { std::printf("ipc open failed 0x%x\n", unsigned(r)); return 1; }
    r = zeContextMakeMemoryResident(zctx, zdev, peer, INBOX_BYTES);
    std::printf("rank %d: peer inbox imported, resident 0x%x\n", rank, unsigned(r));
    if (r != ZE_RESULT_SUCCESS) return 1;

    float* part = sycl::malloc_device<float>(SLOT_ELEMS, q);
    float* out = sycl::malloc_device<float>(SLOT_ELEMS, q);
    uint32_t* err = sycl::malloc_shared<uint32_t>(4, q);
    std::memset(err, 0, 16);
    uint16_t* own_data = static_cast<uint16_t*>(inbox);
    uint16_t* peer_data = static_cast<uint16_t*>(peer);
    uint32_t seq = 0;

    auto fill = [&](int rows, uint32_t it) {
        const size_t n = size_t(rows) * H; const float sc = float(rank + 1);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            part[i] = sc * (float((i * 2654435761u + it * 97u) % 1009u) * 0.0078125f - 3.9f);
        });
    };
    // one exchange of rows x H, Xenithium's word-flag protocol (every 32-bit word of a slot is its own flag,
    // 0xFFFFFFFF = empty): an ESIMD thread stores 128 words of its own partial (B16: 256 values as bf16 pairs,
    // else 128 fp32) uncached into the peer's inbox slot [parity], spins (uncached loads, rdtsc-bounded) on its own
    // slot until no word is empty, empties it, and writes out = own (as the wire rounds it) + peer, in fp32.
    // A slot is SLOT_ELEMS words whatever the format, so consecutive calls never share words.
    bool b16 = true;
    auto allreduce = [&](int rows) {
        ++seq;
        const uint32_t par = seq & 1u;
        const size_t n = size_t(rows) * H;             // multiple of 256 (H = 2560)
        const int per = b16 ? 256 : 128;
        const int nthr = int(n / size_t(per));
        uint32_t* pslot = reinterpret_cast<uint32_t*>(peer_data) + size_t(par) * SLOT_ELEMS;
        uint32_t* oslot = reinterpret_cast<uint32_t*>(own_data) + size_t(par) * SLOT_ELEMS;
        float* pp = part; float* po = out; uint32_t* pe = err;
        auto body = [=](auto B16tag, int t) SYCL_ESIMD_FUNCTION {
            namespace es = sycl::ext::intel::esimd;
            constexpr bool B16 = decltype(B16tag)::value;
            constexpr int V = B16 ? 256 : 128;
            constexpr auto UC = es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                               es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<128>};
            const uint32_t nanw = B16 ? 0x7fc07fc0u : 0x7fc00000u;
            es::simd<float, V> mine = es::block_load<float, V>(pp + size_t(t) * V);
            es::simd<uint32_t, 128> words;
            if constexpr (B16) {
                es::simd<sycl::ext::oneapi::bfloat16, V> mb = mine;
                mine = mb;                                 // own value as the wire rounds it
                words = mb.template bit_cast_view<uint32_t>().read();
            } else {
                words = mine.template bit_cast_view<uint32_t>().read();
            }
            words.merge(es::simd<uint32_t, 128>(nanw), words == 0xFFFFFFFFu);
            es::block_store<uint32_t, 128>(pslot + size_t(t) * 128, words, UC);
            es::simd<uint32_t, 128> got = es::block_load<uint32_t, 128>(oslot + size_t(t) * 128, UC);
            bool ok = !(got == 0xFFFFFFFFu).any();
            if (!ok) {
                const uint64_t t0 = es::rdtsc();
                while (!ok) {
                    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
                    got = es::block_load<uint32_t, 128>(oslot + size_t(t) * 128, UC);
                    ok = !(got == 0xFFFFFFFFu).any();
                    if (!ok && es::rdtsc() - t0 > 2800000000ull) break;   // >= 1 s: the peer is gone
                }
            }
            if (!ok) { pe[0] = 1u; got = nanw; }
            es::block_store<uint32_t, 128>(oslot + size_t(t) * 128, es::simd<uint32_t, 128>(0xFFFFFFFFu), UC);
            if constexpr (B16) {
                es::simd<sycl::ext::oneapi::bfloat16, V> pb = got.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read();
                es::block_store<float, V>(po + size_t(t) * V, mine + es::simd<float, V>(pb));
            } else {
                es::simd<float, V> pf = got.template bit_cast_view<float>().read();
                es::block_store<float, V>(po + size_t(t) * V, mine + pf);
            }
        };
        if (b16)
            q.parallel_for<class MbxB16>(sycl::nd_range<1>(size_t(nthr), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                body(std::true_type{}, int(it.get_global_id(0)));
            });
        else
            q.parallel_for<class MbxF32>(sycl::nd_range<1>(size_t(nthr), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                body(std::false_type{}, int(it.get_global_id(0)));
            });
    };
    auto check = [&](int rows, uint32_t it) -> double {
        const size_t n = size_t(rows) * H;
        std::vector<float> h(n);
        q.memcpy(h.data(), out, n * 4).wait();
        double worst = 0;
        for (size_t i = 0; i < n; ++i) {
            const float b = float((i * 2654435761u + it * 97u) % 1009u) * 0.0078125f - 3.9f;
            const float a0 = b16 ? from_bf16(to_bf16(1.0f * b)) : 1.0f * b, a1 = b16 ? from_bf16(to_bf16(2.0f * b)) : 2.0f * b;
            worst = std::max(worst, double(std::fabs(h[i] - (a0 + a1))));
        }
        return worst;
    };
    char go = 'g', peer_go = 0;
    auto barrier = [&] { return b70::ipc::exchange(sock, rank == 0, go, peer_go); };

    for (int mode = 0; mode < 2; ++mode) { b16 = mode == 0;
    for (int rows : {1, 4, 8, 16, 64}) {
        // correctness, a few exchanges with checks
        double worst = 0;
        for (uint32_t t = 0; t < 8; ++t) {
            fill(rows, t); q.wait(); barrier();
            allreduce(rows); q.wait();
            worst = std::max(worst, check(rows, t));
        }
        // isolated: host waits after every exchange (as a host-driven all-reduce)
        barrier();
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) { allreduce(rows); q.wait(); }
        const double iso = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
        // chained: 96 exchanges queued back to back with a small kernel between (one decode token's shape)
        barrier();
        t0 = clk::now();
        const int reps = std::max(1, iters / 96);
        for (int rep = 0; rep < reps; ++rep) {
            for (int i = 0; i < 96; ++i) { fill(rows, uint32_t(i)); allreduce(rows); }
            q.wait();
        }
        const double chain = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / (reps * 96.0);
        // the fill alone, chained, to subtract
        barrier();
        t0 = clk::now();
        for (int rep = 0; rep < reps; ++rep) { for (int i = 0; i < 96; ++i) fill(rows, uint32_t(i)); q.wait(); }
        const double fill_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / (reps * 96.0);
        std::printf("rank %d %s rows %2d (%6zu B a side): max|err| %.3g | isolated %.1f us | chained %.1f us (fill alone %.1f) | timeouts %u\n",
                    rank, b16 ? "bf16" : "fp32", rows, size_t(rows) * H * (b16 ? 2 : 4), worst, iso, chain, fill_us, err[0]);
        if (err[0]) return 3;
    }
    }
    barrier();
    zeMemCloseIpcHandle(zctx, peer);
    zeMemPutIpcHandle(zctx, own_h);
    zeMemFree(zctx, inbox);
    std::printf("rank %d: PROBE_DONE\n", rank);
    return 0;
}
