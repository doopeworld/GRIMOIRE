#!/bin/bash
set -euo pipefail
root=/mnt/storage/isos/grimoire-runs/qwen4-single-opt-1211
cd "$root"
name=grimoire-dual28
test ! -f /tmp/USER_HOLD_B70
for node in /dev/dri/by-path/pci-0000:03:00.0-render /dev/dri/by-path/pci-0000:07:00.0-render; do
  if fuser "$node"; then echo 'B70 in use' >&2; exit 1; fi
done
cleanup() {
 if docker inspect "$name" >/dev/null 2>&1; then
   docker logs -f "$name" > "$root/$tag-server.log" 2>&1 &
   logpid=$!
   docker stop -t 300 "$name" >/dev/null || true
   wait "$logpid" || true
   for attempt in {1..100}; do
     if ! docker inspect "$name" >/dev/null 2>&1; then break; fi
     sleep 0.1
   done
 fi
}
trap cleanup EXIT
versions=("$@")
if [ "${#versions[@]}" = 0 ]; then versions=(v1.10.27 v1.10.28 v1.10.28 v1.10.27); fi
session=0
for version in "${versions[@]}"; do
 session=$((session+1))
 tag="repeat-$version-s$session"
 docker run --rm -d --init --name "$name" --stop-timeout 300 --network host --shm-size=128m  --mount type=bind,src=/dev/dri/by-path/pci-0000:03:00.0-render,dst=/dev/dri/renderD128  --mount type=bind,src=/dev/dri/by-path/pci-0000:07:00.0-render,dst=/dev/dri/renderD129  --device-cgroup-rule='c 226:* rwm'  -v /mnt/models:/mnt/models:ro -v /mnt/storage/Models:/mnt/storage/Models:ro  -v /mnt/models/qwen4-w8a16-xen:/models/qwen4-w8a16-xen:ro  -v /mnt/models/Qwen4-35B-A3B-DFlash2-incoai:/models/Qwen4-35B-A3B-DFlash2-incoai:ro  -e GRIMOIRE_QWEN4=1 -e GRIMOIRE_QWEN4_WEIGHTS=w8a16 -e GRIMOIRE_QWEN4_MODE=split  -e GRIMOIRE_QWEN4_PLE_RAM=0 -e XEN_PLE_DIR=/models/qwen4-w8a16-xen  -e UR_L0_USM_RESIDENT=0x001 -e ZE_AFFINITY_MASK=0,1  -e XEN_PREFIX_CACHE=0  "grimoire-b70:$version" server --host 127.0.0.1 --port 8018 > "$root/$tag.cid"
 docker logs -f "$name" > "$root/$tag-start.log" 2>&1 &
 BENCH_CONTAINER="$name" python3 -u dual-warm.py "$tag-warm" > "$tag-warm-client.log" 2>&1
 for n in 1 2 3; do
  case "$n" in
    1) cases=(json64k code prose) ;;
    2) cases=(prose json64k code) ;;
    3) cases=(code prose json64k) ;;
  esac
  for workload in "${cases[@]}"; do
   TEST_CASE="$workload" BENCH_CONTAINER="$name" python3 -u dual-repeat-client.py "$tag-$workload-r$n" > "$tag-$workload-r$n-client.log" 2>&1
   cat "$tag-$workload-r$n-client.log"
  done
 done
 cleanup
done
