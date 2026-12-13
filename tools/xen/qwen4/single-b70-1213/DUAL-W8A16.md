# Dual B70 W8A16 comparison

The new v1.10.28 image gives no useful overall gain for this workload. Keep v1.10.27 for dual-GPU W8A16. The single-GPU Swift result is a separate measurement.

| Image | Median prompt tokens/s | Median generated tokens/s |
|---|---:|---:|
| v1.10.27 | 12,975.87 | 387.24 |
| v1.10.28 | 13,025.22 | 357.02 |

Prompt speed increased 0.38%. Generation speed decreased 7.80%. Each image ran three times after a separate warm-up, using the same 65,536-token uncached prompt and 512-token greedy answer, the original tower W8A16 g64 model, both physical B70s, the existing layer-split preset, DFlash and 1,048,576-token capacity. The PLE table was read from the model mount in both cases. No production container was changed.

All six generated answers and reported top-five probabilities matched byte for byte. Draft acceptance and draft counts differed, which contributes to the generation performance difference. This is a comparison between released engine versions. It does not measure task accuracy loss relative to the BF16 checkpoint.

## Accuracy evidence

The amount of accuracy loss relative to a trusted BF16 reference is unknown. The checks in this release compare quantized Grimoire configurations. Their matching outputs do not establish equivalence to BF16. The eight small reasoning tasks are insufficient to estimate a general accuracy percentage. Greedy decoding describes token selection. BF16 and FP32 describe numerical formats and calculations. These are independent choices.

The reproducible benchmark launcher and raw throughput summary are included alongside this document. It uses existing tower paths and automatically removes its test containers.
