#!/bin/bash
# G31 (B70) + G21 (B60 / B580) builds of the Inkling binaries that change: inkling2_gpu, libink_moe.so, libink_xexp.so
# (libgrimoire_gemm.so / libink_gd.so are unchanged since v1.10.17's image and stay as they are in it)
set -eo pipefail
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
cd /work/src
test ! -e /dev/dri
mkdir -p /work/rel
T=intel_gpu_bmg_g31,intel_gpu_bmg_g21
F="-fsycl -fsycl-targets=$T -O3 -std=c++20 -fno-fast-math -ffp-contract=off -Wno-deprecated-declarations -I include -I src"
date -Iseconds
[ -e /work/rel/libink_moe.so ] || icpx $F -Xsycl-target-backend=intel_gpu_bmg_g31 "-options \"-cl-intel-256-GRF-per-thread -doubleGRF\"" \
     -Xsycl-target-backend=intel_gpu_bmg_g21 "-options \"-cl-intel-256-GRF-per-thread -doubleGRF\"" \
     -fPIC -shared tools/inkling2_moe_gemm.cpp -o /work/rel/libink_moe.so
echo REL_MOE_OK
[ -e /work/rel/libink_xexp.so ] || icpx $F -fPIC -shared tools/inkling2_xexp.cpp -o /work/rel/libink_xexp.so
echo REL_XEXP_OK
cp -a bin/libgrimoire_gemm.so bin/libink_gd.so bin/libdnnl.so* /work/rel/
icpx $F tools/inkling2_gpu.cpp src/inkling2_checkpoint.cpp src/safetensors.cpp src/quantize.cpp \
  -L /work/rel -lgrimoire_gemm -link_moe -link_xexp -link_gd '-Wl,-rpath,$ORIGIN' -o /work/rel/inkling2_gpu
rm -f /work/rel/libgrimoire_gemm.so /work/rel/libink_gd.so /work/rel/libdnnl.so*
echo REL_BUILD_OK
date -Iseconds
