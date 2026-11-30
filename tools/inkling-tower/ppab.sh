#!/bin/bash
# ppab.sh TAG CARDS MODE PPLIST [ENV...]: prompt speed in engine test mode (bench = one card, tp = two cards), book ids
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
TAG=$1; CARDS=$2; MODE=$3; PPL=$4; shift 4; envs=""; for kv in "$@"; do envs="$envs -e $kv"; done
docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; exit 1; }
D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render); D1=$(readlink -f /dev/dri/by-path/pci-0000:07:00.0-render)
dev="--device $D0:/dev/dri/renderD128"; sel=level_zero:0
[ "$CARDS" = 2 ] && dev="$dev --device $D1:/dev/dri/renderD129" && sel=level_zero:0,1
b=$(dmesg | grep -c '0000:0[37]')
docker run --rm --init --name ppab-$TAG --network none $dev -v $X:/work -v /mnt/storage/Models/Inkling-2-Mini:/inkling:ro \
  -e ONEAPI_DEVICE_SELECTOR=$sel -e UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 -e INK_I8=1 -e INK_ESMOE=1 $envs \
  --entrypoint /bin/bash grimoire-b70:v1.10.20 -c "cd /work/src && ./bin/inkling2_gpu /inkling $MODE /work/book65536.txt 70000 $PPL 16 4096" > logs/ppab-$TAG.log 2>&1
echo "== $TAG $(grep -E 'greedy' logs/ppab-$TAG.log | head -1 | cut -c1-120)"; grep -E "^\| pp" logs/ppab-$TAG.log; echo "new kernel lines $(( $(dmesg | grep -c '0000:0[37]') - b ))"
