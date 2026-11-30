#!/bin/bash
# bb_ab.sh: per arm (INK_EXPERT_TILES 0 / 1): server on both B70s at Ian's settings, greedy answers saved, BetterBench quick
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
B=/mnt/storage/isos/grimoire-runs/bench-1022; V=/mnt/storage/isos/grimoire-runs/ink-1123/venv/bin/python
cp src/bin/inkling2_gpu src/bin/libink_moe.so src/bin/libink_xexp.so inkdir/
for t in 0 1; do
  ./srv.sh start bb-t$t 2 6911 INK_CTX=262144 INK_DRAFT_TAU=0.25 INK_EXPERT_TILES=$t 2>&1 | grep -E "ready|EXITED|memory plan: context" || exit 1
  python3 ask.py 6911 --max 700 "Write a Python function that merges two sorted lists into one sorted list without using sort(). Code only." --dump logs/bbt$t-a.txt | tail -1
  python3 ask.py 6911 --file doc.txt --max 600 "Using only the text above, summarize hard-won rules 1 to 5 in one short sentence each." --dump logs/bbt$t-b.txt | tail -1
  (cd $B/betterbench1109 && PYTHONPATH=. taskset -c 14,15 $V -u -m betterbench.cli run --endpoint http://127.0.0.1:6911/v1 --model inkling-2-mini \
     --config $B/betterbench-vllm1111.json --max-model-len 32768 --name ink-tiles$t --out $X/logs/bb-tiles$t.json --no-update-check --quick --decode \
     > $X/logs/bb-tiles$t.out 2>&1 < /dev/null)
  grep -hE "^\*\*Combined|^\| (chat|code|file_edit|json|math|prose|reasoning|summarization) " logs/bb-tiles$t.out | sed "s/^/t$t /"
  ./srv.sh stop bb-t$t | grep -E "^exit|kernel lines|HELD"
done
for f in a b; do cmp -s logs/bbt0-$f.txt logs/bbt1-$f.txt && echo "answer $f: IDENTICAL" || echo "answer $f: DIFFERENT"; done
