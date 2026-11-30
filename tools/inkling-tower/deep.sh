#!/bin/bash
# deep.sh TAG CARDS FILLER ENV... : start, pass key at 50% of a long filler prompt + a ~300-token story (decode at depth), stop
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
TAG=$1; CARDS=$2; F=$3; shift 3
./srv.sh start $TAG $CARDS 6937 "$@" 2>&1 | grep -E "ready|EXITED|memory plan: context|loaded 24|longest" || exit 1
python3 ask.py 6937 --filler $F --key 64029 --pos 0.5 --max 900 "What is the pass key? Give it, then write a 200-word story about a robot who finds it." | grep -E "^ANSWER|usage"
./srv.sh stop $TAG | grep -E "^exit|kernel lines|HELD"
