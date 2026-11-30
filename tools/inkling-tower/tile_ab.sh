#!/bin/bash
# tile_ab.sh: INK_EXPERT_TILES 0 vs default (1), engine test modes (no server), one container at a time
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; exit 1; }
D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render); D1=$(readlink -f /dev/dri/by-path/pci-0000:07:00.0-render)
run() {   # NAME CARDS ENV... -- ARGS
  local name=$1 cards=$2; shift 2; local envs=""
  while [ "$1" != "--" ]; do envs="$envs -e $1"; shift; done; shift
  local dev="--device $D0:/dev/dri/renderD128" sel=level_zero:0
  [ "$cards" = 2 ] && dev="$dev --device $D1:/dev/dri/renderD129" && sel=level_zero:0,1
  b=$(dmesg | grep -c '0000:0[37]')
  docker run --rm --init --name tab-$name --network none $dev -v $X:/work -v /mnt/storage/Models/Inkling-2-Mini-Uncensored:/inkling:ro \
    -v /mnt/storage/Models/Inkling-2-Mini-DFlash2:/df2:ro -e ONEAPI_DEVICE_SELECTOR=$sel -e UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 \
    -e INK_DFLASH2=/df2 -e INK_I8=1 -e INK_ESMOE=1 -e INK_MTP_TIME=1 $envs --entrypoint /bin/bash grimoire-b70:v1.10.19 \
    -c "cd /work/src && ./bin/inkling2_gpu /inkling $*" > logs/tab-$name.log 2>&1
  echo "== $name: $(grep -E '^MTP:' logs/tab-$name.log) | $(grep -E 'plain greedy' logs/tab-$name.log) | new kernel lines $(( $(dmesg | grep -c '0000:0[37]') - b ))"
}
for p in code2 chat1; do
  for t in 0 1; do run 2c-$p-t$t 2 INK_EXPERT_TILES=$t INK_TP_PLAIN_N=16 -- tpmtp /work/$p.txt 262144 64 384 4096; done
done
for t in 0 1; do run 1c-code2-t$t 1 INK_EXPERT_TILES=$t -- mtp /work/code2.txt 4096 64 384 2048; done
