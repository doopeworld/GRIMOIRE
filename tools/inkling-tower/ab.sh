#!/bin/bash
# ab.sh TAG CARDS ENV... : start, two questions on doc.txt, a passkey, stop
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
TAG=$1; CARDS=$2; shift 2
./srv.sh start $TAG $CARDS 6931 "$@" 2>&1 | grep -v "mtp fuse" || exit 1
python3 ask.py 6931 --file doc.txt --max 700 "Using only the text above: what BetterBench score did Inkling 2 Mini reach on two Arc Pro B70 cards with the DFlash2 drafter in v1.10.14, and what was the score before it?"
python3 ask.py 6931 --file doc.txt --max 500 "Using only the text above, summarize hard-won rules 1 to 5 in one short sentence each."
./srv.sh stop $TAG
