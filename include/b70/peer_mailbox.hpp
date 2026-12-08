// SPDX-License-Identifier: GPL-3.0-or-later
// PeerMailbox (2026-12-07): the two-rank small all-reduce done by the cards themselves.
//
// Each rank owns an inbox in its own VRAM and imports the peer's (Level Zero IPC, the same handshake as
// PeerCopy).  One kernel per all-reduce: every ESIMD thread stores 128 words of its partial uncached into the
// peer's inbox slot, spins (uncached loads, rdtsc-bounded) on its own slot until no word holds the empty
// pattern, empties it and writes own + peer back in place.  Every 32-bit word is its own flag (Xenithium's
// mailbox, Apache-2.0, src/kernels/comm/mailbox_esimd.hpp), so there is no flag to order against the data.
// Two slots alternate by call parity; a slot holds max_elems words whatever the format, so consecutive calls
// never share words (the peer may still be reading call s while this rank writes call s + 1).
//
// The host never waits: the all-reduce is one more kernel in the queue.  Bits: b16 = own rounded to bf16 +
// peer's bf16, in fp32 (the BAR path's peer16 sum); fp32 = (own + add) + peer's (own + add) -- fp32 a + b ==
// b + a, so both ranks hold the same bits, the same as the host path's rank-order sum.
//
// Needs the P2P kernel and both cards visible in each process (GRIMOIRE_MULTI_SEE_ALL=1): with one card per
// process the import is never resident (PeerCopy, 2026-11-13).  GRIMOIRE_TP_MAILBOX=1 (or auto) turns it on
// when both ranks can, =required fails the load otherwise.  A timed-out wait (the peer gone, > ~1 s) sets an
// error word; the next exchange() reports it and the mailbox stays off for good (the two ranks are out of step).
#pragma once
#include "b70/ipc_socket.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <type_traits>

namespace b70 {
class GrimMbxKB16;
class GrimMbxKF32;

class PeerMailbox {
    struct Api {
        void* library = nullptr;
        decltype(&zeDeviceGetProperties) properties = nullptr;
        decltype(&zeMemAllocDevice) alloc = nullptr;
        decltype(&zeMemFree) free = nullptr;
        decltype(&zeContextMakeMemoryResident) resident = nullptr;
        decltype(&zeMemGetIpcHandle) get = nullptr;
        decltype(&zeMemPutIpcHandle) put = nullptr;
        decltype(&zeMemOpenIpcHandle) open = nullptr;
        decltype(&zeMemCloseIpcHandle) close = nullptr;
        void load() {
            if (library) return;
            library = ::dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!library) return;
#define B70_MBX_SYMBOL(member, symbol) member = reinterpret_cast<decltype(member)>(::dlsym(library, #symbol))
            B70_MBX_SYMBOL(properties, zeDeviceGetProperties);
            B70_MBX_SYMBOL(alloc, zeMemAllocDevice); B70_MBX_SYMBOL(free, zeMemFree);
            B70_MBX_SYMBOL(resident, zeContextMakeMemoryResident);
            B70_MBX_SYMBOL(get, zeMemGetIpcHandle); B70_MBX_SYMBOL(put, zeMemPutIpcHandle);
            B70_MBX_SYMBOL(open, zeMemOpenIpcHandle); B70_MBX_SYMBOL(close, zeMemCloseIpcHandle);
#undef B70_MBX_SYMBOL
        }
        bool ready() const { return properties && alloc && free && resident && get && put && open && close; }
        ~Api() { if (library) ::dlclose(library); }
    } api;
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    ze_ipc_mem_handle_t exported{};
    bool exported_live = false;
    void* inbox = nullptr;           // own VRAM: the peer writes, this rank reads
    void* peer = nullptr;            // the peer's inbox, imported
    uint32_t* err = nullptr;         // host USM: a kernel's timed-out wait
    sycl::context err_ctx;
    bool have_err_ctx = false;
    size_t slot_words = 0;
    uint64_t seq = 0;
    bool enabled = false, broken = false;
    struct Hello { uint64_t magic = 0x4752494d4d425831ULL; uint64_t words = 0; uint32_t mode = 0, available = 0; ze_device_uuid_t uuid{}; };
public:
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    PeerMailbox() = default;
    PeerMailbox(const PeerMailbox&) = delete;
    PeerMailbox& operator=(const PeerMailbox&) = delete;
    ~PeerMailbox() { reset(); }
    bool active() const { return enabled && !broken; }
    size_t capacity() const { return slot_words; }
    // the shapes one kernel serves: 256 values a thread (bf16 pairs) or 128 (fp32)
    bool fits(size_t elems, bool b16) const { return active() && elems && elems <= slot_words && elems % (b16 ? 256 : 128) == 0; }
    uint64_t calls() const { return seq; }
    // the raw inboxes (b70/xen_moe.hpp hands them to Xenithium's own wire protocol): this rank's, the peer's
    uint32_t* inbox_words() const { return active() ? static_cast<uint32_t*>(inbox) : nullptr; }
    uint32_t* peer_words() const { return active() ? static_cast<uint32_t*>(peer) : nullptr; }
    // unset / 0 off; 1 / auto when both ranks can; required: fail the load otherwise
    static int requested_mode() {
        const char* e = std::getenv("GRIMOIRE_TP_MAILBOX");
        if (!e || !*e || std::string(e) == "0") return 0;
        if (std::string(e) == "1" || std::string(e) == "auto") return 1;
        if (std::string(e) == "required") return 2;
        return -1;
    }
    void reset() {
        if (peer && api.close) api.close(context, peer);
        if (exported_live && api.put) api.put(context, exported);
        if (inbox && api.free) api.free(context, inbox);
        if (err && have_err_ctx) sycl::free(err, err_ctx);
        peer = nullptr; inbox = nullptr; err = nullptr; exported_live = false; enabled = false; seq = 0;
    }
    // Both ranks call it at the same point with the same socket; every decision is exchanged before either
    // falls back.  false = a protocol error or a required mailbox that is unavailable.
    bool setup(sycl::queue& q, int fd, bool first, size_t max_elems, std::string& reason, bool allowed = true) {
        reset(); broken = false;
        Hello own{}, other{};
        const int mode = allowed ? requested_mode() : 0; own.mode = mode < 0 ? 3u : uint32_t(mode);
        own.words = (max_elems + 255) / 256 * 256;
        try {
            if (mode > 0) api.load();
            if (mode > 0 && api.ready() && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
                device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
                ze_device_properties_t p{}; p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                if (api.properties(device, &p) == ZE_RESULT_SUCCESS && p.vendorId == 0x8086) { own.uuid = p.uuid; own.available = 1; }
            }
        } catch (const std::exception&) { own.available = 0; }
        if (!ipc::exchange(fd, first, own, other) || other.magic != own.magic) { reason = "mailbox hello failed"; return false; }
        const bool required = own.mode == 2 || other.mode == 2;
        if (own.mode == 3 || other.mode > 2) { reason = "GRIMOIRE_TP_MAILBOX must be 0, 1 (auto) or required"; return false; }
        auto unavailable = [&](const char* why) { reason = why; reset(); return !required; };
        if (!own.mode || !other.mode) return unavailable("off on one or both ranks");
        if (!own.available || !other.available) return unavailable("Level Zero IPC API unavailable");
        if (std::memcmp(&own.uuid, &other.uuid, sizeof own.uuid) == 0) return unavailable("both ranks on the same GPU");
        slot_words = size_t(std::min(own.words, other.words));
        const size_t bytes = (2 * slot_words * sizeof(uint32_t) + 65535) / 65536 * 65536;
        uint32_t ok = 0, peer_ok = 0;
        ze_device_mem_alloc_desc_t md{}; md.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        if (api.alloc(context, &md, bytes, 65536, device, &inbox) == ZE_RESULT_SUCCESS &&
            api.get(context, inbox, &exported) == ZE_RESULT_SUCCESS) {
            exported_live = true;
            ok = api.resident(context, device, inbox, bytes) == ZE_RESULT_SUCCESS;
            if (ok) { q.memset(inbox, 0xFF, bytes).wait(); }   // every word empty
        }
        if (!ipc::exchange(fd, first, ok, peer_ok)) { reason = "mailbox export agreement failed"; return false; }
        if (!ok || !peer_ok) return unavailable("device allocation export unavailable");
        ze_ipc_mem_handle_t peer_handle{}; int export_fd = -1, received_fd = -1;
        std::memcpy(&export_fd, &exported, sizeof export_fd);
        auto send_handle = [&] { return export_fd >= 0 && ipc::send_fd(fd, export_fd) && ipc::write_all(fd, &exported, sizeof exported); };
        auto recv_handle = [&] { return ipc::recv_fd(fd, received_fd) && ipc::read_all(fd, &peer_handle, sizeof peer_handle); };
        const bool handles_ok = first ? send_handle() && recv_handle() : recv_handle() && send_handle();
        if (!handles_ok) { if (received_fd >= 0) ::close(received_fd); reason = "mailbox handle exchange failed"; return false; }
        std::memcpy(&peer_handle, &received_fd, sizeof received_fd);
        ok = api.open(context, device, peer_handle, 0, &peer) == ZE_RESULT_SUCCESS;   // flags 0: see PeerCopy
        ::close(received_fd);
        bool not_resident = false;
        if (ok && api.resident(context, device, peer, bytes) != ZE_RESULT_SUCCESS) { ok = false; not_resident = true; }
        if (ok) {
            err_ctx = q.get_context(); have_err_ctx = true;
            err = sycl::malloc_host<uint32_t>(16, q);
            ok = err != nullptr;
            if (ok) std::memset(err, 0, 16 * sizeof(uint32_t));
        }
        if (!ipc::exchange(fd, first, ok, peer_ok)) { reason = "mailbox import agreement failed"; return false; }
        if (!ok || !peer_ok)
            return unavailable(not_resident ? "peer inbox not resident here (each rank must see both cards: GRIMOIRE_MULTI_SEE_ALL=1)"
                                            : "peer IPC import unsupported by driver/topology");
        enabled = true;
        reason = "card-to-card mailbox";
        return true;
    }
    // Queue one all-reduce of elems values in place (fits() first).  add: optional values added to this rank's
    // partial before it is sent (fp32 only; device or host USM).  false = an earlier exchange timed out.
    bool exchange(sycl::queue& q, float* data, size_t elems, bool b16, const float* add = nullptr) {
        if (!active()) return false;
        if (err[0]) {
            std::fprintf(stderr, "TP mailbox: a wait for the peer timed out (call %llu or earlier) -- the ranks are "
                                 "out of step\n", (unsigned long long)seq);
            broken = true;
            return false;
        }
        ++seq;
        const size_t par = size_t(seq & 1u);
        uint32_t* const ps = static_cast<uint32_t*>(peer) + par * slot_words;
        uint32_t* const os = static_cast<uint32_t*>(inbox) + par * slot_words;
        uint32_t* const pe = err;
        float* const d = data;
        if (b16) {
            q.parallel_for<GrimMbxKB16>(sycl::nd_range<1>(elems / 256, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                body<true>(int(it.get_global_id(0)), d, nullptr, ps, os, pe);
            });
        } else {
            const float* const a = add;
            q.parallel_for<GrimMbxKF32>(sycl::nd_range<1>(elems / 128, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                body<false>(int(it.get_global_id(0)), d, a, ps, os, pe);
            });
        }
        return true;
    }
private:
    template <bool B16>
    static void body(int t, float* d, const float* add, uint32_t* ps, uint32_t* os, uint32_t* pe) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        constexpr int V = B16 ? 256 : 128;
        constexpr auto UC = es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                           es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<128>};
        constexpr uint32_t nanw = B16 ? 0x7fc07fc0u : 0x7fc00000u;   // quiet NaN(s): never the empty pattern
        float* const row = d + size_t(t) * V;
        es::simd<float, V> mine = es::block_load<float, V>(row);
        es::simd<uint32_t, 128> words;
        if constexpr (B16) {
            es::simd<sycl::ext::oneapi::bfloat16, V> mb = mine;
            mine = mb;                                                 // own value as the wire rounds it
            words = mb.template bit_cast_view<uint32_t>().read();
        } else {
            if (add) mine += es::block_load<float, V>(add + size_t(t) * V);
            words = mine.template bit_cast_view<uint32_t>().read();
        }
        words.merge(es::simd<uint32_t, 128>(nanw), words == kEmpty);
        es::block_store<uint32_t, 128>(ps + size_t(t) * 128, words, UC);
        es::simd<uint32_t, 128> got = es::block_load<uint32_t, 128>(os + size_t(t) * 128, UC);
        bool ok = !(got == kEmpty).any();
        if (!ok) {
            const uint64_t t0 = es::rdtsc();
            while (!ok) {
                es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
                got = es::block_load<uint32_t, 128>(os + size_t(t) * 128, UC);
                ok = !(got == kEmpty).any();
                if (!ok && es::rdtsc() - t0 > 2800000000ull) break;   // >= ~1 s: the peer is gone
            }
        }
        if (!ok) { pe[0] = 1u; got = nanw; }
        es::block_store<uint32_t, 128>(os + size_t(t) * 128, es::simd<uint32_t, 128>(kEmpty), UC);
        if constexpr (B16) {
            es::simd<sycl::ext::oneapi::bfloat16, V> pb = got.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read();
            es::block_store<float, V>(row, mine + es::simd<float, V>(pb));
        } else {
            es::simd<float, V> pf = got.template bit_cast_view<float>().read();
            es::block_store<float, V>(row, mine + pf);
        }
    }
};
} // namespace b70
