#!/bin/bash
# pp_test.sh PORT LABEL : prompt reading at ~4K / 16K / 32K / 64K tokens of real text, unique first line each, 2 tokens out
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
for c in 15000 62000 125000 250000; do
  python3 ask.py $1 --file corpus.txt --chars $c --tag "$2-$c-$RANDOM" --max 2 "Summarize the text above in one sentence." 2>&1 | grep -E "usage|HTTP" | sed "s/^/$2 chars=$c /"
done
