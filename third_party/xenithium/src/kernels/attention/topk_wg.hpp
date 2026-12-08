// Xenithium · the select kernels' exact top-k of one work-group, shared by qsa.cpp's select and the dense
// GQA's page selection (gqa_sel.cpp). Private to src/kernels.
#pragma once

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::topk {

inline constexpr int kSelItems = 1024;  // select work-group

// ---- select: exact top-k of up to N keys in one work-group of 1024 items (SIMT).
// Radix select from the highest bit where the keys differ, 8 bits per pass (histogram in SLM),
// then an ordered compaction (contiguous index ranges per item + group scans): ties go to the
// lowest index and the output is ascending.
// Two histogram buffers (the next pass's is cleared while sub-group 0 scans this one), so
// two barriers per pass; and an early stop: when the digit's bin holds exactly the
// keys still needed, every key >= the bin's floor is taken (K of them) and no tie is left to break,
// so T = floor - 1, need = 0 select the same set as the full descent.
struct SelSlm {
  uint32_t *hist;  // 2 x 256
  int32_t *sh;     // 2 x 4
};

// A radix pass's digit: sub-group 0 scans the bins H[0 .. dmask] from the top (lane j: a run of bins) to the bin where
// the running count reaches `need`; S[0] = that digit, S[1] = the keys in the bins above it, S[2] = whether the bin
// ends exactly at `need`.
inline void digit_from_top(const sycl::sub_group &sg, const uint32_t *H, uint32_t dmask, int need, int32_t *S) {
  const int SG = static_cast<int>(sg.get_local_linear_range()), ln = static_cast<int>(sg.get_local_linear_id());
  const int nb = static_cast<int>(dmask) + 1, run = (nb + SG - 1) / SG;
  int part = 0;
  for (int j = 0; j < run; ++j) {
    const int dg = static_cast<int>(dmask) - (ln * run + j);
    part += dg >= 0 ? static_cast<int>(H[dg]) : 0;
  }
  const int cum = sycl::inclusive_scan_over_group(sg, part, sycl::plus<int>());
  if (cum >= need && cum - part < need) {
    int c = cum - part;
    for (int j = 0; j < run; ++j) {
      const int dg = static_cast<int>(dmask) - (ln * run + j);
      const int h = dg >= 0 ? static_cast<int>(H[dg]) : 0;
      if (c + h >= need) {
        S[0] = dg;
        S[1] = c;
        S[2] = c + h == need;
        break;
      }
      c += h;
    }
  }
}

// kWide: the compaction scans the (keys == T, keys > T) counts separately instead of packed in 16-bit halves, for
// callers whose work-group may count more than 32,767 keys equal to T (rows past 32,767 keys with heavy ties).
template <bool kWide = false, class Valid, class Key, class Id>
void topk_wg(sycl::nd_item<1> it, const SelSlm &m, int N, Valid valid, Key key, Id id, int K, int32_t *out, int32_t *out_n) {
  const auto grp = it.get_group();
  const int li = static_cast<int>(it.get_local_id(0)), L = kSelItems;
  int nv = 0;
  uint32_t kmax = 0, kmin = 0xFFFFFFFFu;
  for (int i = li; i < N; i += L)
    if (valid(i)) {
      ++nv;
      const uint32_t k = key(i);
      kmax = k > kmax ? k : kmax;
      kmin = k < kmin ? k : kmin;
    }
  nv = sycl::reduce_over_group(grp, nv, sycl::plus<int>());
  bool all = nv <= K;
  uint32_t T = 0;
  int need = 0;
  if (!all) {
    kmax = sycl::reduce_over_group(grp, kmax, sycl::maximum<uint32_t>());
    kmin = sycl::reduce_over_group(grp, kmin, sycl::minimum<uint32_t>());
    const uint32_t diff = kmax ^ kmin;
    need = K;
    if (diff == 0) {
      T = kmax;
    } else {
      int left = 32 - sycl::clz(diff);  // bits below and including the highest differing bit
      uint32_t prefix = left == 32 ? 0u : (kmax >> left) << left;
      for (int i = li; i < 512; i += L) m.hist[i] = 0;
      sycl::group_barrier(grp);
      int buf = 0;
      bool stop = false;
      while (left > 0) {
        const int wdt = left < 8 ? left : 8, shift = left - wdt;
        const uint32_t dmask = (1u << wdt) - 1u;
        const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
        uint32_t *H = m.hist + buf * 256, *Hn = m.hist + (buf ^ 1) * 256;
        int32_t *S = m.sh + buf * 4;
        for (int i = li; i < N; i += L)
          if (valid(i)) {
            const uint32_t k = key(i);
            if ((k & himask) == prefix)
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                  H[(k >> shift) & dmask])
                  .fetch_add(1u);
          }
        sycl::group_barrier(grp);
        {
          // the digit (sub-group 0); the other items clear the next pass's buffer (sub-groups are <= 32 items)
          const auto sg = it.get_sub_group();
          if (sg.get_group_linear_id() == 0) {
            digit_from_top(sg, H, dmask, need, S);
          } else {
            for (int i = li - 32; i >= 0 && i < 256; i += L - 32) Hn[i] = 0;
          }
        }
        sycl::group_barrier(grp);
        need -= S[1];
        prefix |= static_cast<uint32_t>(S[0]) << shift;
        left = shift;
        stop = S[2] != 0;
        buf ^= 1;
        if (stop) break;
      }
      if (stop && left > 0) {
        T = prefix - 1u;  // prefix > 0: a zero floor would take every key, more than K
        need = 0;
      } else {
        T = prefix;
      }
    }
  }
  // ordered compaction: taken before an item = gt_before + min(eq_before, need), from one scan of (keys == T, keys > T)
  // packed in 16-bit halves (counts per group <= 32,768) or, kWide, two scans.
  const int per = (N + L - 1) / L, i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
  int ceq = 0, cgt = 0;
  for (int i = i0; i < i1; ++i) {
    if (!valid(i)) continue;
    if (all) {
      ++cgt;
      continue;
    }
    const uint32_t k = key(i);
    cgt += k > T;
    ceq += k == T;
  }
  int eq_before = 0, gt_before = 0;
  if constexpr (kWide) {
    eq_before = sycl::exclusive_scan_over_group(grp, ceq, sycl::plus<int>());
    gt_before = sycl::exclusive_scan_over_group(grp, cgt, sycl::plus<int>());
  } else {
    const int packed = sycl::exclusive_scan_over_group(grp, (ceq << 16) | cgt, sycl::plus<int>());
    eq_before = packed >> 16, gt_before = packed & 0xFFFF;
  }
  int o = gt_before + (eq_before < need ? eq_before : need);
  {
    int e = eq_before;
    for (int i = i0; i < i1; ++i) {
      if (!valid(i)) continue;
      bool take = all;
      if (!all) {
        const uint32_t k = key(i);
        take = k > T || (k == T && e++ < need);
      }
      if (take) out[o++] = id(i);
    }
  }
  if (li == 0) *out_n = all ? nv : K;
}

// ---- a lower bound of the K-th largest key: per item one value v (the item's largest key), and the floor of the
// histogram bin (8 bits below the highest bit where the work-group's largest and smallest v differ) that holds the
// K-th largest v (K <= kSelItems). At least K values, so K keys, are >= the floor. Uses m.hist[256 .. 511] and m.sh[4 ..
// 6]; every item returns the same floor.
inline uint32_t kth_floor(sycl::nd_item<1> it, const SelSlm &m, uint32_t v, int K) {
  const auto grp = it.get_group();
  const int li = static_cast<int>(it.get_local_id(0)), L = kSelItems;
  const uint32_t hi = sycl::reduce_over_group(grp, v, sycl::maximum<uint32_t>());
  const uint32_t lo = sycl::reduce_over_group(grp, v, sycl::minimum<uint32_t>());
  if (hi == lo) return hi;
  const int left = 32 - sycl::clz(hi ^ lo), wdt = left < 8 ? left : 8, shift = left - wdt;
  const uint32_t dmask = (1u << wdt) - 1u, prefix = left == 32 ? 0u : (hi >> left) << left;
  uint32_t *H = m.hist + 256;
  for (int i = li; i < 256; i += L) H[i] = 0;
  sycl::group_barrier(grp);
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(H[(v >> shift) & dmask])
      .fetch_add(1u);
  sycl::group_barrier(grp);
  const auto sg = it.get_sub_group();
  if (sg.get_group_linear_id() == 0) digit_from_top(sg, H, dmask, K, m.sh + 4);
  sycl::group_barrier(grp);
  return prefix | (static_cast<uint32_t>(m.sh[4]) << shift);
}

// ---- select over a row far longer than the work-group: exact top-k of N keys (all valid), the same output as
// topk_wg over the whole row. topk_wg's first radix pass sends almost every key's histogram atomic to one bin (a row's
// keys share their top bits, and its min is often 0), so the radix runs on candidates instead:
//   1. a provable floor: kth_floor of the items' largest keys (strided reads) - every key of the exact top-K, ties
//      included, is >= it;
//   2. the keys >= the floor to SLM in index order: each sub-group counts its contiguous segment (coalesced reads), one
//      group scan gives the segments' offsets, then the writes by sub-group scans;
//   3. topk_wg on the candidates: the same set (the K-th largest key and all its ties are candidates), ties to the
//      lowest index, ascending.
// Rows of fewer keys than items take topk_wg directly; more candidates than c.cap (heavy ties) fall back to topk_wg over
// the whole row restricted to the keys >= the floor.
struct SelCand {
  uint32_t *key = nullptr;  // [cap] the candidates' keys, index order
  int32_t *idx = nullptr;   // [cap] their indices in the row
  int cap = 0;
};
template <class Key, class Id>
void topk_long_wg(sycl::nd_item<1> it, const SelSlm &m, const SelCand &c, int N, Key key, Id id, int K, int32_t *out, int32_t *out_n) {
  const int li = static_cast<int>(it.get_local_id(0)), L = kSelItems;
  auto every = [](int) { return true; };
  if (N < L) {  // an item without a key: no floor from the items' maxima
    topk_wg(it, m, N, every, key, id, K, out, out_n);
    return;
  }
  uint32_t vmax = 0;
  for (int i = li; i < N; i += L) {
    const uint32_t k = key(i);
    vmax = k > vmax ? k : vmax;
  }
  const uint32_t kfloor = kth_floor(it, m, vmax, K);
  const auto grp = it.get_group();
  const auto sg = it.get_sub_group();
  const int nsg = static_cast<int>(sg.get_group_linear_range()), sgs = static_cast<int>(sg.get_local_linear_range());
  const int ln = static_cast<int>(sg.get_local_linear_id());
  const int seg = (N + nsg - 1) / nsg, s0 = std::min(N, static_cast<int>(sg.get_group_linear_id()) * seg), s1 = std::min(N, s0 + seg);
  int cnt = 0;
  for (int i = s0 + ln; i < s1; i += sgs) cnt += key(i) >= kfloor;
  cnt = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
  const int lead = ln == 0 ? cnt : 0;  // one count per sub-group
  int at = sycl::group_broadcast(sg, sycl::exclusive_scan_over_group(grp, lead, sycl::plus<int>()), 0);
  const int nc = sycl::reduce_over_group(grp, lead, sycl::plus<int>());
  if (nc > c.cap) {
    topk_wg<true>(it, m, N, [&](int i) { return key(i) >= kfloor; }, key, id, K, out, out_n);
    return;
  }
  for (int b = s0; b < s1; b += sgs) {
    const int i = b + ln;
    const uint32_t k = i < s1 ? key(i) : 0u;
    const int take = i < s1 && k >= kfloor ? 1 : 0;
    const int o = at + sycl::exclusive_scan_over_group(sg, take, sycl::plus<int>());
    if (take) {
      c.key[o] = k;
      c.idx[o] = i;
    }
    at += sycl::reduce_over_group(sg, take, sycl::plus<int>());
  }
  sycl::group_barrier(grp);
  topk_wg(it, m, nc, every, [&](int j) { return c.key[j]; }, [&](int j) { return id(c.idx[j]); }, K, out, out_n);
}

}  // namespace xenithium::kernels::topk
