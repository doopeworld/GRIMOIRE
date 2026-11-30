#!/bin/bash
# ura.sh start NAME CARDS PORT [b70-serve args...]  -- urakozz/intel-arc-inference-server:1.2.4, Inkling-2-Mini (same files as GRIMOIRE)
# ura.sh stop NAME
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130
cmd=$1; NAME=$2
if [ "$cmd" = start ]; then
  CARDS=$3; PORT=$4; shift 4
  docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; docker ps; exit 1; }
  D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render); DEV="--device $D0:/dev/dri/renderD128"
  if [ "$CARDS" = 2 ]; then D1=$(readlink -f /dev/dri/by-path/pci-0000:07:00.0-render); DEV="$DEV --device $D1:/dev/dri/renderD129"; fi
  dmesg | grep -c "0000:0[37]" > $X/logs/$NAME.dmesg0
  docker run -d --name $NAME --init --stop-timeout 120 $DEV -p 127.0.0.1:$PORT:8000 \
    -v /mnt/storage/Models:/models:ro -v /mnt/storage/Models/hf-urakozz:/root/.cache/huggingface \
    urakozz/intel-arc-inference-server:1.2.4 /models/Inkling-2-Mini "$@" > /dev/null || exit 1
  t=0
  until [ "$(curl -s -o /dev/null -w '%{http_code}' -m 2 http://127.0.0.1:$PORT/health)" = 200 ]; do
    sleep 3; t=$((t+3))
    if [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != true ]; then
      echo "EXITED after ${t}s:"; docker logs $NAME > $X/logs/$NAME.log 2>&1; tail -30 $X/logs/$NAME.log; docker rm $NAME > /dev/null; exit 1
    fi
    [ $t -ge 1200 ] && { echo "not ready after 20 min (left running)"; exit 2; }
  done
  echo "ready after ${t}s"; docker logs $NAME 2>&1 | grep -viE "^\s*$" | head -40
elif [ "$cmd" = stop ]; then
  docker stop -t 120 $NAME > /dev/null; docker logs $NAME > $X/logs/$NAME.log 2>&1; echo "exit $(docker inspect -f '{{.State.ExitCode}}' $NAME)"
  docker rm $NAME > /dev/null
  echo "new 03/07 kernel lines: $(( $(dmesg | grep -c '0000:0[37]') - $(cat $X/logs/$NAME.dmesg0) ))"
  for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "renderD1[23]" && echo "GPU HELD BY $(basename $p) $(cat $p/comm 2>/dev/null)"; done; true
fi
