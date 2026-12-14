# v1.10.30 on one B70, 14 December 2026

One Arc Pro B70 (Tower, 03:00.0), Swift Qwen4-35B-A3B W4A16 g128 (`-xen-g128` repack), incoai DFlash 2 drafter,
1,048,576-token context, every expert in VRAM. Prompt speed = prompt tokens / the engine's prefill seconds (no cached
tokens). Writing speed = (tokens - 1) / time after the first token, temperature 0, seed 42.
Xenithium = upstream v0.2.0 (58d83c2), its documented one-card Qwen4 launch (`docs/qwen4-35b-a3b.md`, "One card"),
Wrapzii Abliterated W4A16 checkpoint, RadixArk DFlash 2 drafter, `--hot 10240`.

## What changed in v1.10.30

1. **PLE table in RAM** (`grimoire-ple-ram-v1.10.30.patch`, setting `XEN_PLE_RAM`). The g128 engine
   reads the n-gram table (~19 GiB) into host RAM at start (23 s). Before, every prompt read its rows from the drive;
   until the page cache held them the prompt ran much slower. Default on for `GRIMOIRE_QWEN4_GROUP=128`;
   `XEN_PLE_RAM=0` restores the old behaviour. Needs ~20 GiB free host RAM.
2. **One-card preset (`qwen4-one.env`)**: 4 request slots (was 1) and the v1.10.27 drafting settings back
   (adaptive depth 1, draft cut 0.02, draft trees 7). v1.10.28 had turned them off after measuring only a prompt made
   of one document repeated four times, where the drafter is right 93% of the time; on ordinary text it is right
   20-45% of the time and the fixed chain is slower.

Prompt kernels, chunk size (16,384) and the engine library are unchanged from v1.10.29.

v1.10.30 columns: the release image itself, started with the setup page's command (tag v1.10.30), page cache dropped
first. Its code answer is byte-identical to v1.10.29's.

## Prompt speed, first request after a cold start (page cache dropped)

| Prompt (ordinary text: source files and docs, nothing repeated) | v1.10.29 | v1.10.30 |
|---|---:|---:|
| 64K, first after start | 6,712 | 10,290 |
| 64K, again | 10,252 | 10,250 |
| 32K | 10,269 | 10,317 |
| 8K | 10,461 | 10,648 |
| 2K | 9,957 | 10,062 |

The engine logged `row reader: slow gather, 41103 rows in 783.5 ms` on v1.10.29's first prompt (drive reads).
Xenithium v0.2.0, same card, 64K ordinary text: 10,307.

## Writing speed

| | v1.10.29 | v1.10.30 | Xenithium v0.2.0 |
|---|---:|---:|---:|
| Code, 3 tasks (mean) | 290 | 320 | 283 |
| Prose, 3 tasks (mean) | 193 | 242 | 233 |
| After a 64K ordinary prompt | 214 | 242 | 202 |
| The repeated-document 64K prompt (v1.10.28 benchmark) | 558 | 548-561 | 533 |
| 4 requests at once, total | 255 | 533 | 497 |

Tasks: LRU cache in Python, IPv4 parser in C, CSV sums in Rust; lighthouse story, vaccines explained, library essay;
512 tokens each. Different checkpoints and drafters on the two engines (each engine's own documented setup), so
the writing comparison is engine + drafter + checkpoint, not engine alone.

## Notes

- The v1.10.28/29 headline (10,646 prompt / 544 writing) is real for its prompt; the writing number is only reachable
  on text the drafter predicts almost perfectly. Ordinary chat writes 190-350 tokens/s on one B70.
- A user report from an Arc Pro B65 (xenithium-bench) shows both engines at ~6,500 prompt tokens/s at 2K-32K:
  that is the card, not the engine.
- Scripts and logs on the Tower: `/mnt/storage/isos/grimoire-runs/verify29-1214` (`run-v29-cold.sh`,
  `run-fix.sh`, `run-fix3.sh`, `run-xen.sh`, `client.py`, `client2.py`, `conc.py`).
