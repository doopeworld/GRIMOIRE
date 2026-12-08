#!/bin/bash
# Xenithium's whole build (PIC) -> /g/bin/libgrimoire_xen.so (+ its libxenithium_kernels_xl.so), in its own toolchain
set -e
source /opt/xenithium/scripts/oneapi-env.sh >/dev/null 2>&1 || true
cd /opt/xenithium/build
O=/g/build-xeneng; mkdir -p $O
CF="-O3 -DNDEBUG -std=c++20 -fPIC -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen -device_bmg -Wall -Wextra -Wno-unused-parameter -I/opt/xenithium/include"
CF=${CF/-device_bmg/}
DEV=(-Xsycl-target-backend=spir64_gen "-device bmg")
[ -s $O/main.o ] || icpx $CF "${DEV[@]}" -Dmain=xen_server_main -I/opt/xenithium/tools/server -c /opt/xenithium/tools/server/main.cpp -o $O/main.o &
icpx $CF "${DEV[@]}" -I/opt/xenithium/tools/server -c /opt/xenithium/tools/server/options.cpp -o $O/options.o &
BR=$(find tools -name "build_rev.cpp" | head -1); [ -n "$BR" ] || BR=$(find . -name "build_rev.cpp" | head -1)
[ -s $O/build_rev.o ] || icpx $CF "${DEV[@]}" -c $BR -o $O/build_rev.o &
icpx $CF "${DEV[@]}" -I/g/include -c /g/src/xen/xen_engine.cpp -o $O/xen_engine.o &
[ -s $O/xen_moe.o ] || icpx $CF "${DEV[@]}" -I/g/include -c /g/src/xen/xen_moe.cpp -o $O/xen_moe.o &
wait
ls $O/*.o | wc -l
icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=16 -shared -fPIC \
  $O/main.o $O/options.o $O/build_rev.o $O/xen_engine.o $O/xen_moe.o \
  src/libxenithium_gpu_engine.a src/libxenithium_arch.a src/libxenithium_model.a src/kernels/libxenithium_kernels.a src/libxenithium_rt.a \
  src/kernels/libxenithium_pack.a libxenithium_kernels_xl.so /opt/intel/oneapi/dnnl/2026.1/lib/libdnnl.so src/libxenithium_serve.a \
  src/libxenithium_text.a src/libxenithium_util.a -lze_loader -ldl -lpthread -Wl,-rpath,'$ORIGIN' -o /g/bin/libgrimoire_xen.so.new \
  > /g/build-xeneng/link.log 2>&1 || grep -E "error|undefined" /g/build-xeneng/link.log | sort -u | head -20
[ -s /g/bin/libgrimoire_xen.so.new ] || { echo XLINK_FAILED; exit 1; }
mv /g/bin/libgrimoire_xen.so.new /g/bin/libgrimoire_xen.so
cp -a libxenithium_kernels_xl.so /g/bin/
nm -D /g/bin/libgrimoire_xen.so | grep -c "grimoire_xen_engine_main\|create_moe" || true
echo XLINK_OK
