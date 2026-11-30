#!/bin/bash
# prof.sh TAG CHUNK PPLIST [ENV...]: unitrace kernel table of one-card prompt passes (bench mode, book ids)
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
TAG=$1; CH=$2; PPL=$3; shift 3; envs=""; for kv in "$@"; do envs="$envs -e $kv"; done
docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; exit 1; }
D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render)
docker run --rm --init --name prof-$TAG --network none --device $D0:/dev/dri/renderD128 -v $X:/work -v /mnt/storage/Models/Inkling-2-Mini:/inkling:ro \
  -v /mnt/storage/isos/grimoire-runs/prof-1119/bin:/prof:ro -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -e UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 \
  -e INK_I8=1 -e INK_ESMOE=1 $envs --entrypoint /bin/bash grimoire-b70:v1.10.20 \
  -c "cd /work/src && /prof/unitrace -d ./bin/inkling2_gpu /inkling bench /work/book65536.txt 20000 $PPL 1 $CH" > logs/prof-$TAG.log 2>&1
grep -E "^\| pp" logs/prof-$TAG.log
bash /mnt/storage/isos/grimoire-runs/ink-1123/profsum.sh logs/prof-$TAG.log 30
