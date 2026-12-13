# Single B70 Swift benchmark, 13 December 2026

## Outcome

GPU 1 reached **10646.49 PP and 543.58 TG**. Prompt processing rose 17.37% from the Swift reference. The median is 353.51 tokens/s short of 11,000. Reaching that rate requires saving another 197.8 ms. The last attention experiment was left out.

| Swift g128 build | Physical B70 | Median PP (tokens/s) | Median TG (tokens/s) | Median prompt time (s) |
|---|---|---:|---:|---:|
| Reference | GPU 1, 07:00.0 | 9,070.84 | 542.43 | 7.22491 |
| 16K batch | GPU 1, 07:00.0 | 10,603.84 | 542.23 | 6.18040 |
| 16K batch with revised recurrence | GPU 1, 07:00.0 | 10,646.49 | 543.58 | 6.15565 |
| Final attention experiment | GPU 1, 07:00.0 | 10638.25 | 542.62 | 6.16041 |
| Reference | GPU 0, 03:00.0 | 9,095.16 | 545.57 | 7.20559 |
| 16K batch | GPU 0, 03:00.0 | 10,612.96 | 544.02 | 6.17509 |

Each row represents three uncached runs after a separate warm-up. Each run uses one physical GPU. Only the first 16K build was compared on both cards. The reference uses the same Swift g128 engine with the single-card optimization switches off and 4,096-token batches. The optimized runs use 16,384-token batches. No change was deployed to a running service, pushed to a registry or tested in dual-GPU mode.

## Reproduce on the tower

The selected build is `solve16-server` with `solve16-xl.so`. The foreground launcher binds to loopback port 8018. It defaults to GPU 1. Set `PP_GPU=0` for GPU 0. The benchmark and the foreground launcher use the same port, so run them separately. Each launcher uses Docker auto-removal.

```bash
cd /mnt/storage/isos/grimoire-runs/qwen4-single-opt-1211
sha256sum -c swift-verified.sha256
bash swift-serve.sh
```

To rerun the controlled comparison on GPU 1 after closing the server, run `bash swift-recheck.sh 1` in that directory. To verify the saved data without loading the model, run `python3 swift-verify.py solve161-candidate swift1-base 1`. The original tower g64 model has a separate `bash recheck.sh 1` script and the earlier stagewin binary. Keep g64 and g128 libraries paired with their matching servers.

## Measurement and accuracy

- A fixed document repeated to fill the prompt, followed by the same structured output request. Seed 42, temperature 0, 65,536 prompt tokens computed, zero cached tokens, 512 generated tokens. PP divides 65,536 by the engine's prefill time. TG divides 511 by the elapsed time after the first streamed token.
- All retained Swift results match the reference's generated text, tokens and reported top-five log probabilities byte for byte. The eight short responses and 5,525 prompt scores match too. These checks do not establish identical accuracy for every task.
- The model is [ultimaterex Swift AutoRound](https://huggingface.co/ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound) revision `63661ce3046e3d1286b36c8a838341e7ec9dfd00`. The original download is in `/mnt/models/Swift-Qwen4-35B-A3B-W4A16-AutoRound`. The `-xen-g128` directory contains the repacked copy. The converter checks packed codes and FP16 scales after transposition. It shares Swift's own FP8 PLE files with the download, so keep both folders. It uses the tower tokenizer with matching tiktoken data.
- The engine preserves the existing Grimoire preset's W4A8 expert prefill, W8A8 row-scaled dense path, W8A16 mixer, int8-v4 KV and DFlash 2 drafter with block size 8. The checkpoint name refers to W4A16. The benchmark uses Grimoire's mixed arithmetic, with the same settings on both sides. The native Swift MTP tensors are excluded. The server reported all 10,240 experts resident, CPU expert path off, prefix reuse off and one slot with 1,048,576 tokens. The runtime image is `grimoire-b70:qwen4-g64-one-opt-20261211` with matching g128 server and library bind mounts.
- An independent comparison of Swift and the tower's original g64 model found 7/8 correct numerical answers each, with 7,531 versus 9,633 total generated tokens including thinking. Swift saved 21.82% on these eight tasks. Only one Swift answer and two g64 answers followed the strict format. This small sample cannot establish equal reasoning ability or a general halving of token use.

## Source and checks

Apply `grimoire-pp.patch` to Grimoire commit `83a0b32f38dae0d7acedec249f9b5e9bb795615c`. The worktree is also present in `engine`. The patch includes the attribution and license files under `third_party/qsa-union`. The Basalt reference is revision `fe453b14cd47ce410ec99e8673fdda1df33e7793`. This comparison measures two configurations of Grimoire. The Reddit screenshot shows a cached request on different hardware and cannot establish uncached 64K performance on this card.

| Basalt source | Grimoire adaptation |
|---|---|
| qsa_prompt_attn_body.inc and qsa_select.cu | Adjacent queries, early value gathers, 32-row scoring tiles and exact register selection |
| prefill/combine.cpp and kernels_body.inc | Defer expert summation into the residual mixer, preserve expert order and BF16 rounding, mix adjacent rows |
| prefill/moe_fused_iq.cu | Share weights across pairs of routed row blocks |
| prefill/layout.cpp | Reuse one scratch allocation across sequential stages and keep smaller internal windows for the mixer and recurrence |
| gdn_prompt.cu and prefill/gdn.cpp | Pipeline four packets, fuse interior convolutions, use 32 state workers, skip solved panels in the triangular solve and exchange 64 output rows together |

Earlier kernel checks passed 28 selected attention, 418 head and 284 recurrence tests. The settings audit had 80 passes and two existing failures involving direct environment reads and uncatalogued pipeline variables. Those suites predate the final recurrence change. The final change was checked against the original FP32 state and BF16 output in isolation and against the full Swift reference above. The foreground script was syntax-checked. The measured runs used the equivalent benchmark launcher.
