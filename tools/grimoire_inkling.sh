#!/bin/bash
# GRIMOIRE Inkling 2 Mini server (OpenAI API) inside the grimoire-b70 image: the engine (one or two cards) + the HTTP
# front end.  Run with --entrypoint grimoire-inkling.
#   INK_MODEL   model directory (default /model)                     PORT / HOST   (default 6911 / 0.0.0.0)
#   INK_CARDS   1 or 2 (default: the number of visible GPUs)         INK_NAME      model name in the API (inkling-2-mini)
#   INK_CHUNK   prompt rows per pass (default 4096)
#   INK_CTX     context tokens (default 32768), or max = the longest that fits (the model allows 1,048,576).
#               At start the engine measures the card(s) and takes the fastest setup that holds INK_CTX, or stops
#               with the longest context each setup can hold:
#   INK_KV      auto (default): bf16 KV cache, int8 when bf16 does not fit, k8v4 when int8 does not fit (the 8
#               full-attention visits keep 32 KiB a token in bf16 on one card, ~16 KiB in int8, ~12 KiB in k8v4 =
#               8-bit K + 4-bit V, Wrapzii's K8/V4); bf16 / int8 / k8v4 force one
#   INK_HOST_EXPERTS  auto: if the context still does not fit, keep expert layers in pinned system RAM (read
#               over PCIe: slower decode); N: that many layers there.  Default 0 (everything on the card)
#   INK_VRAM_GB plan for a card of that many GiB (default: what the card reports); INK_VRAM_RESERVE_GB (0.5) left free
#   INK_DFLASH2 the DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2, ~1.3x faster decode than the built-in DSpark
#               head): used automatically when it sits next to the model (<models>/Inkling-2-Mini-DFlash2) or in
#               <model>/dflash2; INK_DFLASH2=<dir> names it, INK_DFLASH2=0 keeps DSpark
#   INK_*       engine switches (see the engine source), e.g. INK_DRAFT_TAU (0.25), INK_NO_EPREP=1 (two cards with
#               half the experts each; the memory plan picks it by itself when every expert on both does not fit)
#   INK_USERS   N (2..8): up to N requests decode at the same time (each user its own caches; INK_CTX is then EACH
#               user's context).  Two cards: one two-card engine, every user's rows in one verify pass a step, every
#               expert kept on both cards (INK_EPREP=1; the KV cache goes int8 first).  MEASURED 12-02, 8 chat answers of
#               256 tokens: 1 / 2 / 4 / 8 users 245 / 240 / 290 / 410 tok/s (one request at a time: 240 / 196 / 168 /
#               170).  INK_REPLICA=1 with INK_USERS: one engine a card, half the users each: 175 / 304 / 355 / 497 (more
#               at 8 users, one card's speed for a lone user).  INK_EP=1: one engine a card sharing the experts (opt-in)
#   INK_REPLICA 1 with two cards: one single-card engine on each card instead of one two-card engine; each request
#               takes the first free engine, so two users run at the same time (one user: one-card speed; context:
#               what one card holds).  Default 0
# docker stop: the front end exits, the engine ends the running request at a decode-step boundary and quits (give the
# container --stop-timeout 60 so a long prompt can finish its pass).
set -u
MODEL=${INK_MODEL:-/model}
CTX=${INK_CTX:-32768}
CHUNK=${INK_CHUNK:-4096}
PORT=${PORT:-6911}
HOST=${HOST:-0.0.0.0}
NAME=${INK_NAME:-inkling-2-mini}
if [ -z "${INK_CARDS:-}" ]; then
  INK_CARDS=$(ls /dev/dri/renderD* 2>/dev/null | wc -l)
  [ "$INK_CARDS" -gt 2 ] && INK_CARDS=2
fi
[ "$INK_CARDS" -ge 1 ] || { echo "grimoire-inkling: no GPU visible (map /dev/dri/renderD*)"; exit 1; }
export INK_I8=${INK_I8:-1} INK_ESMOE=${INK_ESMOE:-1} UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
export ZES_ENABLE_SYSMAN=${ZES_ENABLE_SYSMAN:-1}   # lets the engine read the cards' free memory for its plan
if [ -z "${ONEAPI_DEVICE_SELECTOR:-}" ]; then
  if [ "$INK_CARDS" = 2 ]; then export ONEAPI_DEVICE_SELECTOR=level_zero:0,1; else export ONEAPI_DEVICE_SELECTOR=level_zero:0; fi
fi
D=/grimoire/inkling
# INK_USERS on two cards: one two-card engine with every expert on both cards (one user keeps the two-card speed);
# INK_REPLICA=1: one engine a card with half the users each
if [ "${INK_USERS:-1}" -gt 1 ] && [ "$INK_CARDS" = 2 ] && [ "${INK_REPLICA:-0}" = 1 ]; then
  INK_USERS_ALL=$INK_USERS
  export INK_USERS=$(( (INK_USERS + 1) / 2 ))
  echo "grimoire-inkling: $INK_USERS_ALL users = one engine a card with $INK_USERS each"
elif [ "${INK_USERS:-1}" -gt 1 ] && [ "$INK_CARDS" = 2 ] && [ "${INK_EP:-0}" != 1 ]; then
  export INK_EPREP=${INK_EPREP:-1}
fi
SOCKS=""
EPIDS=""
if [ "${INK_REPLICA:-0}" = 1 ] && [ "$INK_CARDS" = 2 ]; then
  # one single-card engine a card: the two devices of ONEAPI_DEVICE_SELECTOR when it lists them (level_zero:A,B),
  # else the first two level_zero devices
  sel=${ONEAPI_DEVICE_SELECTOR#level_zero:}
  [[ "$sel" =~ ^[0-9]+,[0-9]+$ ]] || sel=0,1
  # opt-in: each engine's host threads on its own CPU cores (INK_REPLICA_CPUS="A;B", taskset lists).  MEASURED 12-01
  # (285H, P-cores 0-2 / 3-5): no change -- two engines already run at their solo speed side by side
  cpus=("" "")
  if [ -n "${INK_REPLICA_CPUS:-}" ]; then
    cpus=("${INK_REPLICA_CPUS%%;*}" "${INK_REPLICA_CPUS##*;}")
  fi
  i=0
  for c in ${sel//,/ }; do
    S=/tmp/inkling-engine-$c.sock
    rm -f "$S" "$S.ctx"
    pin=()
    if [ -n "${cpus[$i]}" ] && command -v taskset >/dev/null && taskset -c "${cpus[$i]}" true 2>/dev/null; then
      pin=(taskset -c "${cpus[$i]}")
      echo "grimoire-inkling: engine on level_zero:$c pinned to CPUs ${cpus[$i]}"
    fi
    i=$((i + 1))
    ONEAPI_DEVICE_SELECTOR=level_zero:$c "${pin[@]}" "$D/inkling2_gpu" "$MODEL" serve "$S" "$CTX" "$CHUNK" 1 &
    EPIDS="$EPIDS $!"
    SOCKS="$SOCKS${SOCKS:+,}$S"
  done
  echo "grimoire-inkling: replica mode, one engine on each of level_zero:$sel"
else
  S=/tmp/inkling-engine.sock
  rm -f "$S" "$S.ctx"
  "$D/inkling2_gpu" "$MODEL" serve "$S" "$CTX" "$CHUNK" "$INK_CARDS" &
  EPIDS=$!
  SOCKS=$S
fi
FPID=""
stop() {
  [ -n "$FPID" ] && kill -TERM "$FPID" 2>/dev/null
  kill -TERM $EPIDS 2>/dev/null
  wait $EPIDS
  exit 0
}
trap stop TERM INT
# each engine creates its socket after loading and warming up, and writes the context its memory plan chose
# (INK_CTX=max, or the asked one): the front end takes the smallest
CTX0=$CTX
CTX=""
for S in ${SOCKS//,/ }; do
  while [ ! -S "$S" ]; do
    for p in $EPIDS; do
      kill -0 "$p" 2>/dev/null || { kill -TERM $EPIDS 2>/dev/null; wait $EPIDS; echo "grimoire-inkling: engine exited during start"; exit 1; }
    done
    sleep 1
  done
  c=$CTX0
  [ -s "$S.ctx" ] && c=$(cat "$S.ctx")
  if [ -z "$CTX" ] || [ "$c" -lt "$CTX" ]; then CTX=$c; fi
done
MUX=""   # INK_USERS > 1: each engine serves up to that many requests at once (the front end sends them all on one connection;
         # with INK_REPLICA a request goes to the engine with the fewest)
if [ "${INK_USERS:-1}" -gt 1 ]; then MUX="--mux --mux-users ${INK_USERS}"; fi
python3 -u "$D/inkling2_server.py" --model-dir "$MODEL" --sock "$SOCKS" --ctx "$CTX" --port "$PORT" --host "$HOST" --name "$NAME" $MUX &
FPID=$!
wait -n $EPIDS "$FPID"
st=$?
kill -TERM "$FPID" $EPIDS 2>/dev/null
wait $EPIDS
exit $st
