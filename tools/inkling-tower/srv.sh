#!/bin/bash
# srv.sh start NAME CARDS PORT [ENV=VAL ...]   -- grimoire-b70:v1.10.17 + this branch's Inkling bins (ink-ctx-1130/inkdir)
# srv.sh stop NAME                              -- docker stop (engine quits at a step boundary), logs saved, container removed
# 1 card = gpu0 03:00.0, 2 cards = 03:00.0 + 07:00.0.  Never the B580.
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130
cmd=$1; NAME=$2
if [ "$cmd" = start ]; then
  CARDS=$3; PORT=$4; shift 4
  docker ps --format '{{.Names}}' | grep -q . && { echo "OTHER CONTAINERS RUNNING"; docker ps; exit 1; }
  D0=$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render); DEV="--device $D0:/dev/dri/renderD128"
  if [ "$CARDS" = 2 ]; then D1=$(readlink -f /dev/dri/by-path/pci-0000:07:00.0-render); DEV="$DEV --device $D1:/dev/dri/renderD129"; fi
  ENVS=""; for kv in "$@"; do ENVS="$ENVS -e $kv"; done
  # IMAGE=<tag>: that image as built; default: v1.10.17 + this branch's dev bins and launcher
  if [ -n "${IMAGE:-}" ]; then IMG=$IMAGE; MOUNTS=""
  else IMG=grimoire-b70:v1.10.17; MOUNTS="-v $X/inkdir:/grimoire/inkling:ro -v $X/src/tools/grimoire_inkling.sh:/usr/local/bin/grimoire-inkling:ro"; fi
  dmesg | grep -c "0000:0[37]" > $X/logs/$NAME.dmesg0
  docker run -d --name $NAME --stop-timeout 120 $DEV -p 127.0.0.1:$PORT:6911 \
    -v /mnt/storage/Models:/models:ro $MOUNTS \
    -e INK_MODEL=/models/Inkling-2-Mini-Uncensored -e INK_CARDS=$CARDS $ENVS --entrypoint grimoire-inkling $IMG > /dev/null || exit 1
  t=0
  until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null; do
    sleep 3; t=$((t+3))
    if [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != true ]; then
      echo "EXITED after ${t}s:"; docker logs $NAME > $X/logs/$NAME.log 2>&1; cat $X/logs/$NAME.log | grep -v "^\[" | tail -30
      docker rm $NAME > /dev/null; exit 1
    fi
    [ $t -ge 900 ] && { echo "not ready after 15 min (left running)"; exit 2; }
  done
  echo "ready after ${t}s"; docker logs $NAME 2>&1 | grep -E "memory plan|loaded|after warm-up|READY|system RAM|found at" 
elif [ "$cmd" = stop ]; then
  docker stop -t 120 $NAME > /dev/null; docker logs $NAME > $X/logs/$NAME.log 2>&1; echo "exit $(docker inspect -f '{{.State.ExitCode}}' $NAME)"
  docker rm $NAME > /dev/null; tail -3 $X/logs/$NAME.log
  echo "new 03/07 kernel lines: $(( $(dmesg | grep -c '0000:0[37]') - $(cat $X/logs/$NAME.dmesg0) ))"
  for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "renderD1[23]" && echo "GPU HELD BY $(basename $p) $(cat $p/comm 2>/dev/null)"; done
fi
