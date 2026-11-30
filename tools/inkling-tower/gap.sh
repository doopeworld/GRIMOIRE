#!/bin/bash
# gap.sh [configs...]: GRIMOIRE v1.10.20 vs urakozz 1.2.4, Inkling-2-Mini (same files), llama-benchy + unique-text prompts
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X
BK=/mnt/storage/isos/grimoire-runs/bench-1003/book
(cd $BK && exec 8>&- 9>&- > /dev/null 2>&1 < /dev/null; nohup setsid python3 -m http.server 8999 --bind 127.0.0.1 > $X/logs/book.log 2>&1 &); sleep 2
benchy() {  # PORT NAME TAG
  timeout 2400 uvx llama-benchy@0.4.0 --base-url http://127.0.0.1:$1/v1 --model $2 --tokenizer /mnt/storage/Models/Inkling-2-Mini \
    --book-url http://127.0.0.1:8999/1661-0.txt --pp 4096 16384 32768 65536 --tg 128 --depth 0 --runs 2 --format md \
    --save-result logs/gap-$3.benchy.md > logs/gap-$3.benchy.out 2>&1
  grep -E "^\| " logs/gap-$3.benchy.md | sed "s/^/$3 /"
}
for cfg in "$@"; do
  case $cfg in
    g1) IMAGE=grimoire-b70:v1.10.20 ./srv.sh start gap-g1 1 6940 INK_MODEL=/models/Inkling-2-Mini INK_CTX=131072 2>&1 | grep -E "ready|EXITED|memory plan: context"; P=6940; N=inkling-2-mini ;;
    g2) IMAGE=grimoire-b70:v1.10.20 ./srv.sh start gap-g2 2 6940 INK_MODEL=/models/Inkling-2-Mini INK_CTX=262144 2>&1 | grep -E "ready|EXITED|memory plan: context"; P=6940; N=inkling-2-mini ;;
    u1) ./ura.sh start gap-u1 1 6941 2>&1 | grep -iE "ready|EXITED|parallel|context|max-len|spec|draft|refus|error" | head -12; P=6941; N=Inkling-2-Mini ;;
    u2) ./ura.sh start gap-u2 2 6941 2>&1 | grep -iE "ready|EXITED|parallel|context|max-len|spec|draft|refus|error|peer" | head -12; P=6941; N=Inkling-2-Mini ;;
    u2pp) ./ura.sh start gap-u2pp 2 6941 --parallel pp 2>&1 | grep -iE "ready|EXITED|parallel|context|max-len|spec|draft|refus|error|peer" | head -12; P=6941; N=Inkling-2-Mini ;;
  esac
  if curl -s -m 3 -o /dev/null http://127.0.0.1:$P/v1/models; then
    benchy $P $N $cfg
    ./pp_test.sh $P $cfg
  else echo "$cfg: server not up"; fi
  case $cfg in g*) ./srv.sh stop gap-$cfg | grep -E "^exit|kernel lines|HELD" ;; u*) ./ura.sh stop gap-$cfg | grep -E "^exit|kernel lines|HELD" ;; esac
done
pkill -f "http.server 8999"
echo GAP_DONE
