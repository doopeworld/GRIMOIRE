#!/bin/bash
# xtest.sh "ENVSET1" ...: one server per env set; the extra code prompts, his two golden prompts
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
for E in "$@"; do
  d0=$(dmesg | grep -ciE 'reset|hang|wedged')
  echo "== $E"
  ./srv.sh start xb 2 6940 INK_MODEL=/models/Inkling-2-Mini INK_CTX=262144 $E > logs/xb.start 2>&1
  grep -E 'EXITED' logs/xb.start && { docker rm -f xb >/dev/null 2>&1; continue; }
  timeout 600 python3 xbench.py 6940 xp/code1.txt xp/code2.txt xp/code3.txt xp/code4.txt xp/code5.txt gold_code.txt
  timeout 300 python3 xbench.py 6940 xp/prose1.txt gold_prose.txt
  ./srv.sh stop xb | grep -E 'HELD'
  echo "dmesg reset/hang lines: $d0 -> $(dmesg | grep -ciE 'reset|hang|wedged')"
done
