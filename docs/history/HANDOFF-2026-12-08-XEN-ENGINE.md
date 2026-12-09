# HANDOFF 2026-12-08 evening — Flash-Next on Xenithium's engine inside GRIMOIRE

Branch `perf/tp-mailbox-1207` (GitHub), last commit before this file: ea9506c. Paused by Ian ("continue tomorrow").
No containers running. zfs_arc_max restored to 20615843020.

## State

`GRIMOIRE_XEN_ENGINE=1`: grimoire-server hands Qwen3.8-Flash-Next to Xenithium ab8e45b's whole engine (its server,
batch engine, qwen38 model on both cards in one process, its kernels), linked into bin/libgrimoire_xen.so.

- src/xen/xen_engine.cpp: maps --model/--host/--port, GRIMOIRE_XEN_MOE (Xenithium W4A16 checkpoint),
  GRIMOIRE_DFLASH_MODEL, GRIMOIRE_MULTI_GPUS onto its options; GRIMOIRE_XEN_ARGS_FILE adds the rest
  (tools/xen/xen-args.txt = Xenithium start-server.sh SERVE_DRY_RUN set, with --prefill-wire bf16).
- tools/grimoire_server.cpp: dispatch at the top of main.
- tools/xen/patches: changes to Xenithium's source
  - 0001-host-wire.patch (default ON, GRIMOIRE_XEN_HOST_WIRE=0 = off): two-card prompt split sums through pinned host
    memory instead of peer copies (~2.4 GB/s between the Tower's root ports).
  - 0002-host-mailbox.patch (opt-in GRIMOIRE_XEN_HOST_MAILBOX=1): every mailbox in host memory; gain inside noise.

  - 0003-ple-ram.patch (12-09): GRIMOIRE's PLE-in-RAM (grimoire.cpp ple_ram_start) in Xenithium's RowReader: at the
    first gather the whole table is copied into memory when MemAvailable leaves 4 GB (GRIMOIRE_XEN_PLE_RAM=0 = off),
    then rows are memcpy. GRIMOIRE_XEN_PLE_DIR = table from another checkpoint. The served checkpoint's table is BF16
    (102 GB, does not fit); Xenithium's own bake makes int8 rows (52.5 GB, rel. error 0.66%, the format its baked
    checkpoints ship): `xenithium-bake ple --src /mnt/models/xen-qwen38-w4a16 --out /mnt/models/xen-qwen38-ple-int8`
    (3.5 min). Script fn-compare-1207/run79.sh.

## Build (Tower, /mnt/storage/isos/grimoire-runs/xen-port-1208)

- xsrc = Xenithium source (copy of fn-compare-1207/xen-src) with patches 0001 + 0002 applied; *.orig = originals.
- Image xen-deps:ab8e45b = Xenithium Dockerfile `--target deps`.
- Libraries: `cmake --build build` in xen-deps (configured with -DCMAKE_POSITION_INDEPENDENT_CODE=ON).
- tools/xen/xlink.sh (mounted as /xlink.sh, xsrc at /opt/xenithium, tree25 at /g) -> tree25/bin/libgrimoire_xen.so
  + libxenithium_kernels_xl.so.
- grimoire-server: build25.sh (grimoire-dev) in tree25.
- RUNTIME: run grimoire-server inside image xenithium:ab8e45b (its driver + oneDNN 2026.1):
  `--entrypoint bash xenithium:ab8e45b -c 'source /opt/xenithium/scripts/oneapi-env.sh; cd /opt/xenithium; exec /grimoire/bin/grimoire-server ...'`
  (grimoire-b70:v1.10.23 runtime was ~3% slower). Script: fn-compare-1207/run76.sh.

## Results (two B70s, 10 prompts code/prose tok/s + llama-benchy pp32768, prompt = 32768 / e2e_ttft)

| engine | prompt 32K | code | prose |
|---|---:|---:|---:|
| GRIMOIRE own engine (morning) | ~2,050 | 115.3 | 74.3 |
| Xenithium ab8e45b (clean, profiler off) | ~1,646 | 179.1 | 122.7 |
| GRIMOIRE_XEN_ENGINE + bf16 prompt wire + host wire (run76) | **~2,274** | **182.7** | **125.3** |
| + host mailbox (run77, opt-in) | 2,310 | 188.6 | 124.5 |
| 12-09 run76 config again, cold cache, table on disk (run78) | 1,983 | 173.6 | 113.7 |
| + PLE int8 table in RAM (run79) | 2,327 | 186.5 | 119.3 |
| Xenithium clean, same day (run80) | 1,528 | 173.2 | 115.9 |

4 users at once (served_bench --concurrency 4, same 10 prompts, 12-09): GRIMOIRE (run81) 226.7 tok/s total
(code 74.6 / prose 48.6 a user), Xenithium (run82) 223.7 (71.9 / 48.4): +1.3%, inside noise.

Notes: llama-benchy's own pp_throughput is broken for these servers (millions tok/s): use e2e_ttft.
The old Xenithium figure 150.9 / 105.4 had XEN_DEC_PROFILE=1 on: invalid.
--prefill-chunk 8192 tried: prompt +4%, generation -20%: dropped.

## Next steps (in order)

1. DONE 12-09 (0003): PLE table in RAM. Same day vs Xenithium (run80): ahead on all three.
2. Compare the remaining results with Xenithium: several users (c4 / c8), one card, long context.
3. Release v1.10.24: image on Xenithium's runtime, AOT bmg (check G21 too), Xenithium W4A16 checkpoint documented,
   validation, upload.
