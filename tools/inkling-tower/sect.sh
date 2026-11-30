#!/bin/bash
# sect.sh: prompt-pass section times (INK_SECT=1), one B70 (bench) and two B70 (tp), 16K prompt of the book ids
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
cp /mnt/storage/isos/grimoire-runs/ink-rel-1129/book65536.txt . 2>/dev/null
docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; exit 1; }
D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render); D1=$(readlink -f /dev/dri/by-path/pci-0000:07:00.0-render)
run() { local name=$1 cards=$2; shift 2
  local dev="--device $D0:/dev/dri/renderD128" sel=level_zero:0
  [ "$cards" = 2 ] && dev="$dev --device $D1:/dev/dri/renderD129" && sel=level_zero:0,1
  docker run --rm --init --name sect-$name --network none $dev -v $X:/work -v /mnt/storage/Models/Inkling-2-Mini:/inkling:ro \
    -e ONEAPI_DEVICE_SELECTOR=$sel -e UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 -e INK_I8=1 -e INK_ESMOE=1 -e INK_SECT=1 \
    --entrypoint /bin/bash grimoire-b70:v1.10.20 -c "cd /work/src && ./bin/inkling2_gpu /inkling $*" > logs/sect-$name.log 2>&1
  echo "== $name"; grep -vE "^\[|^$" logs/sect-$name.log | tail -40
}
run 1c 1 bench /work/book65536.txt 20000 16384 1 4096
run 2c 2 tp /work/book65536.txt 20000 16384 1 4096
