#!/bin/bash
# deep2.sh TAG CARDS FILLER ENV... : like deep.sh, full output kept in logs/TAG.ask, budget 2500 tokens
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
TAG=$1; CARDS=$2; F=$3; shift 3
./srv.sh start $TAG $CARDS 6937 "$@" 2>&1 | grep -E "ready|EXITED|memory plan: context" || exit 1
python3 ask.py 6937 --filler $F --key 64029 --pos 0.5 --max 2500 "What is the pass key? Give it, then write a 200-word story about a robot who finds it." --dump logs/$TAG.full > logs/$TAG.ask 2>&1
grep -c 64029 logs/$TAG.ask | sed 's/^/lines with the key: /'; grep -E "^ANSWER" logs/$TAG.ask | cut -c1-200; grep usage logs/$TAG.ask
./srv.sh stop $TAG | grep -E "^exit|kernel lines|HELD"
