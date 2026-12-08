#!/bin/bash
# Build the vendored Xenithium kernels (third_party/xenithium = Xenithium ab8e45b src/kernels + src/rt + include,
# Apache-2.0: see its LICENSE / NOTICE) the way its src/kernels/CMakeLists.txt does, with GRIMOIRE's compiler:
#   bin/libgrimoire_xen_xl.so  its XL sources, AOT bmg, -doubleGRF (xenithium_kernels_xl)
#   bin/libgrimoire_xen.so     its SOURCES + rt + pack + REF, AOT bmg, 128 GRF (xenithium_kernels + _rt + _pack)
# The encoder family (vision) is left out.  oneDNN = GRIMOIRE's third_party/onednn (DNNL=... to override).
# Usage: tools/build_xen_kernels.sh [repo root]
set -e
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
R=${1:-$(cd "$(dirname "$0")/.." && pwd)}
T=$R/third_party/xenithium
K=$T/src/kernels
DNNL=${DNNL:-$R/third_party/onednn}
O=$R/build-xen
mkdir -p "$O" "$R/bin"
INC="-I$T/include -I$K -I$R/include -I$DNNL/include -I$DNNL/include/oneapi/dnnl"
FL="-fsycl -fsycl-targets=spir64_gen -std=c++20 -O2 -fPIC -Wall -Wextra -Wno-unused-parameter $INC"
HOST="icpx -std=c++20 -O2 -fPIC -fp-model=precise $INC"
SRC="gemm/int8_gemm gemm/w4a16_gemm gemm/dense gemm/pf_dense gemm/mlp gemm/w4kn_rows gemm/lora
     attention/gqa attention/gqa_sel attention/qsa attention/kv_copy
     linear_attention/gdn linear_attention/gdn_rows linear_attention/gdn_core8
     moe/moe moe/moe_rows moe/moe_aff
     residual/rmsnorm residual/hc residual/hc_fused
     embed/embed_aff embed/ple
     head/head head/logprob
     drafter/mtp drafter/dflash drafter/dspine
     comm/wire"
XL="gemm/w4a16_rows gemm/onednn_pf
    attention/gqa_rows attention/gqa_staged attention/gqa_fa attention/gqa_seg
    linear_attention/gdn_scan linear_attention/gdn_core16
    moe/moe_rows_gu moe/moe_aff_rows"
REF="gemm/lora_ref attention/qsa_ref moe/moe_cpu embed/ple_ref"
J=${XEN_JOBS:-12}
run() {   # name cmd...: at most J at once
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do sleep 1; done
    local n=$1; shift
    ( nice -n 19 "$@" > "$O/$n.log" 2>&1 || { echo "FAILED $n"; touch "$O/$n.failed"; } ) &
}
rm -f "$O"/*.failed "$O"/*.o
for s in $SRC; do n=k_${s//\//_}; run $n icpx $FL -c "$K/$s.cpp" -o "$O/$n.o"; done
for s in $XL;  do n=x_${s//\//_}; run $n icpx $FL -c "$K/$s.cpp" -o "$O/$n.o"; done
for s in $REF; do n=h_${s//\//_}; run $n $HOST -c "$K/$s.cpp" -o "$O/$n.o"; done
n=h_pack; run $n $HOST -c "$K/pack.cpp" -o "$O/$n.o"
run h_util_cards $HOST -c "$T/src/util/cards.cpp" -o "$O/h_util_cards.o"
run k_xen_stubs icpx $FL -c "$R/src/xen/xen_stubs.cpp" -o "$O/k_xen_stubs.o"
run k_xen_moe icpx $FL -c "$R/src/xen/xen_moe.cpp" -o "$O/k_xen_moe.o"
run h_model_checkpoint $HOST -c "$T/src/model/checkpoint.cpp" -o "$O/h_model_checkpoint.o"
run h_util_json $HOST -c "$T/src/util/json.cpp" -o "$O/h_util_json.o"
run h_model_placement $HOST -c "$T/src/model/placement.cpp" -o "$O/h_model_placement.o"
for f in "$T"/src/rt/*.cpp; do n=r_$(basename "${f%.cpp}"); run $n icpx $FL -c "$f" -o "$O/$n.o"; done
wait
if ls "$O"/*.failed >/dev/null 2>&1; then
    for f in "$O"/*.failed; do n=$(basename "${f%.failed}"); echo "== $n"; grep -m6 "error" "$O/$n.log"; done
    echo XEN_COMPILE_FAILED; exit 1
fi
LINK="-fsycl -fsycl-targets=spir64_gen -fsycl-max-parallel-link-jobs=8 -shared -fPIC"
nice -n 19 icpx $LINK -Xsycl-target-backend=spir64_gen "-device bmg -options -doubleGRF" "$O"/x_*.o \
    -o "$R/bin/libgrimoire_xen_xl.so" -L"$DNNL/lib" -ldnnl -L${ZELIB:-/usr/lib/x86_64-linux-gnu} -lze_loader -Wl,-rpath,'$ORIGIN' > "$O/link_xl.log" 2>&1 \
    || { grep -m20 "error\|undefined" "$O/link_xl.log"; echo XEN_LINK_FAILED; exit 1; }
nice -n 19 icpx $LINK -Xsycl-target-backend=spir64_gen "-device bmg" "$O"/k_*.o "$O"/h_*.o "$O"/r_*.o \
    -o "$R/bin/libgrimoire_xen.so" -L"$R/bin" -lgrimoire_xen_xl -L"$DNNL/lib" -ldnnl -L${ZELIB:-/usr/lib/x86_64-linux-gnu} -lze_loader -lpthread \
    -Wl,-rpath,'$ORIGIN' -Wl,--no-undefined > "$O/link.log" 2>&1 \
    || { grep -m20 "error\|undefined" "$O/link.log"; echo XEN_LINK_FAILED; exit 1; }
echo XEN_BUILD_OK
