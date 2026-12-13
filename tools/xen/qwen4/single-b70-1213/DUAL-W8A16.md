# Dual B70 W8A16 remeasurement

The expanded comparison does not establish a consistent generation-speed regression in v1.10.28. The earlier recommendation to retain v1.10.27 for dual-GPU W8A16 is withdrawn. v1.10.28 supports the existing single- and dual-card modes in one image. These measurements concern the tower's W8A16 layer-split configuration.

## Expanded results

Each image was measured in two independent server sessions, ordered A-B-B-A. Each session had a 64K warm-up, then three repeats of each workload, with the workload order rotated. This gives six requests per image per workload and 36 measured requests in total. All generations used temperature zero, seed 42, 512 output tokens and ignore_eos=true. Prefix reuse was disabled. Both physical B70s were used with the same W8A16 g64 model, existing split preset, DFlash, model-mounted PLE table and 1,048,576-token capacity.

| Workload | Prompt tokens | v1.10.27 median TG | v1.10.28 median TG | Change |
|---|---:|---:|---:|---:|
| Structured answer | 65,536 | 362.52 | 389.12 | +7.34% |
| C++ continuation | 3,783 | 341.48 | 341.38 | -0.03% |
| Architecture explanation | 6,474 | 223.22 | 222.16 | -0.48% |

The 64K result varied across sessions alongside the number of draft steps. The full observed ranges were 356.7-391.5 TG for v1.10.27 and 355.4-393.7 TG for v1.10.28. The +7.34% median does not establish a reliable speed improvement either. The first code and prose requests could be slower than later repetitions. Considering only repetitions two and three also leaves code essentially tied and prose within about 0.6%.

## Original stopping settings

A separate reverse-order comparison repeated the original 64K workload with its original stopping settings, including ignore_eos=false. Each image had a fresh warm-up and three measured requests. This adds six new requests, for 42 new measurements overall.

| Image | Median PP | Median TG | Draft counts |
|---|---:|---:|---|
| v1.10.27 | 12,906.82 | 356.09 | 75, 76, 75 |
| v1.10.28 | 12,988.39 | 357.54 | 75, 76, 75 |

The new image is +0.63% in PP and +0.41% in TG in this original-settings repeat. The earlier three-run comparison gave 387.24 versus 357.02 TG and led to a premature claim of a general 7.80% loss. That conclusion is superseded by this expanded comparison. Only two independent sessions per image were used for the broader workloads. These results cannot guarantee performance on every prompt or model.

## Outputs and accuracy

All 42 new measured requests matched their corresponding reference text and reported top-five probabilities. Within each workload the outputs matched across versions and repetitions. The six original-settings requests also matched the original comparison's reference. This demonstrates equality on these tested inputs. Accuracy loss relative to a trusted BF16 checkpoint remains unmeasured.

No engine code, image or production service was changed during this remeasurement. Test containers were automatically removed. The scripts and structured summary are included alongside this document. Raw responses remain in the benchmark directory on the tower. The fixed-length workloads and original-stopping comparison are reported separately.
