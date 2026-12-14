#!/bin/bash
# docker-entrypoint.sh -- dispatches to bin/grimoire-server or bin/grimoire,
# and ALWAYS wraps the real work in `timeout --signal=TERM --kill-after=60`
# so a `docker stop` gets a graceful TERM with time to drain GPU work
# before anything resorts to SIGKILL. A B70 that gets SIGKILLed mid-
# submission can fall off the PCI bus and need a power cycle -- this is
# not a hypothetical, it is this project's most repeated failure mode.
#
# That protects against a SLOW stop. It does NOT replace --init: without
# it, THIS script is PID 1, gets the kernel's default (do-nothing) signal
# disposition for most signals, and never reaps the binary's children --
# so `docker stop` still has no clean way to ask the workload to finish.
# Pass --init on `docker run` every time. The warning below fires if you
# forget.
set -u

if [ "$$" -eq 1 ]; then
    echo "WARNING: no --init on this container (docker-entrypoint.sh is PID 1)." >&2
    echo "         docker stop can only SIGKILL from here -- GPU work in flight" >&2
    echo "         may wedge the card. Re-run with 'docker run --init ...'." >&2
fi

TIMEOUT_SECS="${GRIMOIRE_TIMEOUT_SECS:-0}"   # 0 = no limit (a server should not have one)
run() {
    if [ "$TIMEOUT_SECS" -gt 0 ]; then
        exec timeout --signal=TERM --kill-after=60 "$TIMEOUT_SECS" "$@"
    else
        exec "$@"
    fi
}

# GRIMOIRE_XEN_ENGINE=1 (v1.10.24): Qwen3.8-Flash-Next on Xenithium's engine (src/xen/xen_engine.cpp).  It runs from
# Xenithium's folder (its presets, .cache/experts) with GRIMOIRE's option file unless one is given.
if [ "${GRIMOIRE_XEN_ENGINE:-0}" = 1 ]; then
    export GRIMOIRE_XEN_ARGS_FILE="${GRIMOIRE_XEN_ARGS_FILE:-/grimoire/xen/xen-args.txt}"
    cd /opt/xenithium || exit 2
fi

# Qwen4 on Xenithium b088533 with GRIMOIRE's group-64 changes and DFlash2.
# GRIMOIRE_QWEN4_WEIGHTS=w8a16 selects the GPTQ INT8 checkpoint in split or tp2 mode.
# GRIMOIRE_QWEN4_WEIGHTS=w4a16 (default) offers split, tp2, or one.
# GRIMOIRE_QWEN4_SETTINGS overrides the preset. Extra args are passed on.
if [ "${GRIMOIRE_QWEN4:-0}" = 1 ]; then
    # The default binary supports g64 and W8A16. Swift uses native g128.
    case "${GRIMOIRE_QWEN4_GROUP:-64}" in
        64) ;;
        128)
            export LD_LIBRARY_PATH=/opt/grimoire-swift128:${LD_LIBRARY_PATH:-}
            # v1.10.30: the g128 engine reads the whole PLE n-gram table into host RAM at start (~19 GiB).
            # From the drive the first 64K prompt ran 6,712 tok/s instead of 10,252.
            # XEN_PLE_RAM=0 reads it from the drive as before (hosts with too little RAM).
            export XEN_PLE_RAM=${XEN_PLE_RAM:-1}
            ;;
        *) echo "GRIMOIRE_QWEN4_GROUP must be 64 or 128" >&2; exit 2 ;;
    esac
    if [ "${GRIMOIRE_QWEN4_MODE:-split}" = one ]; then
        set -a
        . /grimoire/xen/qwen4/one-b70-1213.env
        set +a
    fi
    cd /opt/xenithium-qwen4 || exit 2
    export PATH=/opt/xenithium-qwen4/build:$PATH LD_LIBRARY_PATH=/opt/xenithium-qwen4/build:$LD_LIBRARY_PATH
    export ZE_FLAT_DEVICE_HIERARCHY=${ZE_FLAT_DEVICE_HIERARCHY:-FLAT} ZE_ENABLE_PCI_ID_DEVICE_ORDER=${ZE_ENABLE_PCI_ID_DEVICE_ORDER:-1} \
           XEN_PLE_RESIDENT=${XEN_PLE_RESIDENT:-1} SYCL_CACHE_PERSISTENT=${SYCL_CACHE_PERSISTENT:-0}
    weights=${GRIMOIRE_QWEN4_WEIGHTS:-w4a16}
    case "$weights" in
        w4a16) mode=${GRIMOIRE_QWEN4_MODE:-split} ;;
        w8a16)
            mode=${GRIMOIRE_QWEN4_MODE:-split}
            case "$mode" in
                split|tp2) ;;
                *) echo "qwen4: the W8A16 preset supports split or tp2" >&2; exit 2 ;;
            esac ;;
        *) echo "GRIMOIRE_QWEN4_WEIGHTS=$weights: w4a16 | w8a16" >&2; exit 2 ;;
    esac
    case "$mode" in
        split) set_file=qwen4-split.env; tp="--tp 1 --card 0" ;;
        one)   set_file=qwen4-one.env;   tp="--tp 1 --card 0" ;;
        tp2)   set_file=qwen4-tp2.env;   tp="--tp 2"; export XEN_MAILBOX_HOST=${XEN_MAILBOX_HOST:-1} ;;
        *) echo "GRIMOIRE_QWEN4_MODE=$mode: split | tp2 | one" >&2; exit 2 ;;
    esac
    if [ "$weights" = w8a16 ]; then
        case "$mode" in
            split)
                set_file=qwen4-w8a16-split.env
                export XEN_PIPE_SHARD_WEIGHTS=1 XEN_PIPE_SPLIT=${XEN_PIPE_SPLIT:-20} XEN_PIPE_FRONT=${XEN_PIPE_FRONT:-1}
                ;;
            tp2) set_file=qwen4-w8a16.env ;;
        esac
    fi
    settings="${GRIMOIRE_QWEN4_SETTINGS:-/grimoire/xen/qwen4/$set_file}"
    # The PLE n-gram table is read in place a few rows per token: from a disk that costs ~35% of the decode speed.
    # Unless XEN_PLE_DIR is given, copy the model's ple-int8-*.safetensors (~21 GB) into /dev/shm/ple-xen once
    # (run the container with --shm-size=24g, or mount a host RAM folder at /dev/shm/ple-xen).
    if [ -z "${XEN_PLE_DIR:-}" ] && [ "${GRIMOIRE_QWEN4_PLE_RAM:-1}" = 1 ]; then
        model=$(sed -n 's/^XEN_MODEL=//p' "$settings" | tail -1); model=${XEN_MODEL:-$model}
        need=$(du -sLk "$model"/ple-int8-*.safetensors 2>/dev/null | awk '{s+=$1} END {print s+0}')
        have=$(du -sLk /dev/shm/ple-xen/ple-int8-*.safetensors 2>/dev/null | awk '{s+=$1} END {print s+0}')
        free=$(df -k --output=avail /dev/shm | tail -1)
        if [ "$need" -gt 0 ] && [ "$have" = "$need" ]; then
            export XEN_PLE_DIR=/dev/shm/ple-xen
        elif [ "$need" -gt 0 ] && [ "$free" -gt $((need + 1048576)) ]; then
            echo "qwen4: copying the PLE table ($((need / 1048576)) GiB) into /dev/shm/ple-xen"
            mkdir -p /dev/shm/ple-xen && cp -L "$model"/ple-int8-*.safetensors /dev/shm/ple-xen/ && export XEN_PLE_DIR=/dev/shm/ple-xen
        elif [ "$need" -gt 0 ]; then
            echo "qwen4: WARNING /dev/shm has $((free / 1048576)) GiB free, the PLE table needs $((need / 1048576)): it is read from disk (slower decode); use --shm-size=24g" >&2
        fi
    fi
    [ "${1:-server}" = server ] && shift
    # shellcheck disable=SC2086
    engine=/opt/xenithium-qwen4/build/xenithium-server
    if [ "${GRIMOIRE_QWEN4_GROUP:-64}" = 128 ]; then
        engine=/opt/grimoire-swift128/xenithium-server
        export LD_LIBRARY_PATH=/opt/grimoire-swift128:$LD_LIBRARY_PATH
    fi
    exec "$engine" --settings "$settings" $tp "$@"
fi

case "${1:-server}" in
    server)
        shift
        run /grimoire/bin/grimoire-server "$@"
        ;;
    generate|cli)
        shift
        run /grimoire/bin/grimoire "$@"
        ;;
    multi)
        # Several GPUs in one container: one grimoire-server rank per card.
        #   multi [PP|TP] <grimoire-server args...>
        # PP (default) gives each rank a block of layers (GRIMOIRE_PP_SPLIT =
        # layers on rank 0 with two ranks, or GRIMOIRE_PP_LAYERS=a,b,...); TP
        # gives every rank a slice of every weight.  GRIMOIRE_MULTI_GPUS ranks
        # (default 2): pass exactly that many render nodes with --device and
        # ZE_AFFINITY_MASK=0,1[,2,...].  Only rank 0 binds the HTTP port; the
        # others follow it.  The same launcher as tools/serve_pp2_worker.sh,
        # inside the image so an Unraid template can run it.
        shift
        mode=PP
        case "${1:-}" in PP|TP) mode=$1; shift ;; esac
        n="${GRIMOIRE_MULTI_GPUS:-2}"
        if [ "$mode" = TP ]; then
            export GRIMOIRE_TP_WORLD_SIZE="$n"
            export GRIMOIRE_TP_SOCKET="${GRIMOIRE_TP_SOCKET:-/tmp/grimoire-tp-serve.sock}"
            sock="$GRIMOIRE_TP_SOCKET"
        else
            export GRIMOIRE_PP_WORLD_SIZE="$n"
            export GRIMOIRE_PP_SOCKET="${GRIMOIRE_PP_SOCKET:-/tmp/grimoire-pp-serve.sock}"
            sock="$GRIMOIRE_PP_SOCKET"
        fi
        rm -f "${sock}"* 2>/dev/null || true
        # One card per process: rank r sees ONLY the r-th device of
        # GRIMOIRE_MULTI_DEVICES (default: the container's ZE_AFFINITY_MASK,
        # e.g. 0,1).  The B70 inference cookbook found that two-card workers
        # which can each see both cards are not equivalent to one mask per
        # worker (host memory ~11 GB vs < 1 GB per process, and a dual-B70
        # host that crashed without the per-worker masks).  GRIMOIRE_DEVICES
        # then maps every rank to index 0, the one card its process sees.
        IFS=',' read -r -a devs <<< "${GRIMOIRE_MULTI_DEVICES:-${ZE_AFFINITY_MASK:-}}"
        if [ "${#devs[@]}" -lt "$n" ]; then
            echo "multi: $n ranks need $n devices in GRIMOIRE_MULTI_DEVICES or ZE_AFFINITY_MASK" \
                 "(got '${GRIMOIRE_MULTI_DEVICES:-${ZE_AFFINITY_MASK:-}}')" >&2
            exit 2
        fi
        zeros=$(printf '0,%.0s' $(seq 1 "$n")); zeros=${zeros%,}
        pids=()
        # Later ranks listen and earlier ones connect, so start from the back.
        # Process substitution keeps $! the server's PID (not the log
        # prefixer's) -- see tools/serve_pp2_worker.sh.
        # GRIMOIRE_MULTI_SEE_ALL=1: every rank sees every card and rank r uses card r.  Needed for
        # GRIMOIRE_P2P: a Level Zero IPC import of the other card's VRAM only becomes resident when that
        # card is enumerated in the importing process (MEASURED 2026-11-13 on a P2PDMA kernel).
        for ((r = n - 1; r >= 0; --r)); do
            if [ "${GRIMOIRE_MULTI_SEE_ALL:-0}" = 1 ]; then
                rmask=$(IFS=,; echo "${devs[*]}"); rdev=$(seq -s, 0 $((n - 1)))
            else
                rmask=${devs[r]}; rdev=$zeros
            fi
            env "GRIMOIRE_${mode}_RANK=$r" "ZE_AFFINITY_MASK=$rmask" "GRIMOIRE_DEVICES=$rdev" \
                /grimoire/bin/grimoire-server "$@" > >(sed -u "s/^/[rank$r] /") 2>&1 &
            pids[r]=$!
        done
        # docker stop reaches this script (tini forwards to it), not the
        # servers: hand the TERM on and keep waiting so GPU work can drain.
        trap 'kill -TERM "${pids[@]}" 2>/dev/null' TERM INT
        reap() { local st=0; wait "$1"; st=$?
                 while kill -0 "$1" 2>/dev/null; do wait "$1"; st=$?; done; return "$st"; }
        reap "${pids[0]}"; st=$?
        kill -TERM "${pids[@]}" 2>/dev/null || true
        for ((r = 1; r < n; ++r)); do reap "${pids[r]}" || true; done
        echo "front end (rank 0) exited $st"
        exit "$st"
        ;;
    /grimoire/bin/*|bin/*)
        run "$@"
        ;;
    *)
        echo "usage: docker run ... <image> {server|multi|generate} [args...]" >&2
        echo "  server   -> bin/grimoire-server (OpenAI-compatible HTTP), e.g.:" >&2
        echo "              server --model /models/K2-Horizon-MoVA-36B-A4B --proj mxfp4 --ctx 8192 --port 8000" >&2
        echo "  multi    -> one server rank per GPU (pipeline parallel; 'multi TP' = tensor parallel), e.g.:" >&2
        echo "              multi --model /models/Ornith-1.5-35B-A3B-FP8 --proj fp8 --ctx 32000 --port 8000" >&2
        echo "  generate -> bin/grimoire (one-shot CLI), e.g.:" >&2
        echo "              generate -m /models/K2-Horizon-MoVA-36B-A4B --proj mxfp4 --ctx 8192 -p \"...\" -n 256" >&2
        exit 2
        ;;
esac
