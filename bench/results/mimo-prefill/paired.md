# Paired FP32 scaling for global prefill

The [previous pass](direct.md) reduced expert projection time. At 2,486 queries and 171,168 positions, 66 paged calls still took 185.06 ms in the separate CUPTI profile. That includes 39 sliding calls and 27 global slices. This pass targets only the dense global prefill loop.

Use [PTX FP32x2 FMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-fma) to apply the softmax scale and the row offset to two independent scores at once. Only SM103 uses the pair instruction. The row maximum, exponentiation, sum, BF16 conversion, paged indices, partitions and merge stay the same. All other targets keep the scalar expression. Bulk page gathers, modified normalization references and packing the exponentiation into inline assembly failed the speed or equality tests.

Both tables show `0f685f0` → candidate. Each entry is the median of 17 warm interleaved CUDA-event timings per seed and implementation on one B300. Calls reverse order every sample. [All samples](paired.jsonl) include the three-row FP32 attention reference checks per shape and the count of output elements with mismatching bits. A separate CUPTI trace and CUDA graph checks excluded profiling overhead from the timed samples.

All 49 attention tests passed. All 22 operator comparisons matched the previous output bits for every element. The worst sampled head relative L2 versus the FP32 reference stayed under 0.30%. The three profiled shapes had unchanged scratch and matched after graph capture. The 255-query control takes the unchanged path. At 256 and 672 queries the small differences are inconclusive. The 928-query, 163,840-position target cleared the 3% time-reduction gate in both seeds.

## One dense attention call

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved | Pairs faster out of 34 |
|---:|---:|---:|---:|---:|---:|
| 928 | 163,840 | 7.2800 → 7.0562 | 7.2872 → 7.0662 | 3.07% / 3.03% | 34 |
| 945 | 32,499 | 1.5793 → 1.5389 | 1.5786 → 1.5393 | 2.56% / 2.49% | 34 |
| 947 | 64,760 | 2.9804 → 2.9010 | 3.0158 → 2.9404 | 2.67% / 2.50% | 34 |
| 1,061 | 40,715 | 2.1073 → 2.0508 | 2.1290 → 2.0716 | 2.68% / 2.69% | 34 |
| 1,686 | 133,429 | 10.7766 → 10.4485 | 10.7897 → 10.4562 | 3.04% / 3.09% | 34 |
| 2,486 | 171,168 | 20.1763 → 19.3983 | 20.2497 → 19.4640 | 3.86% / 3.88% | 34 |
| 672 | 4,291 | 0.2387 → 0.2375 | 0.2463 → 0.2450 | 0.48% / 0.55% | 23 |
| 1,025 | 32,768 | 1.6319 → 1.5886 | 1.6333 → 1.5930 | 2.65% / 2.47% | 34 |
| 4,096 | 65,535 | 12.5441 → 12.1736 | 12.8276 → 12.4240 | 2.95% / 3.15% | 34 |
| 256 | 16,385 | 0.3069 → 0.3057 | 0.3110 → 0.3042 | 0.39% / 2.21% | 21 |
| 255 | 65,535 | 3.7645 → 3.7613 | 3.7648 → 3.7635 | 0.09% / 0.03% | 18 |

## Selected 48-layer calls

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved | Pairs faster out of 34 |
|---:|---:|---:|---:|---:|---:|
| 945 | 32,499 | 63.201 → 63.138 | 63.538 → 63.205 | 0.10% / 0.52% | 32 |
| 928 | 163,840 | 115.501 → 113.427 | 116.236 → 114.601 | 1.80% / 1.41% | 34 |
| 1,686 | 133,429 | 157.518 → 155.121 | 159.282 → 156.815 | 1.52% / 1.55% | 34 |
| 2,486 | 171,168 | 269.638 → 265.730 | 271.329 → 266.834 | 1.45% / 1.66% | 34 |
| 947 | 64,760 | 77.196 → 76.440 | 77.076 → 76.435 | 0.98% / 0.83% | 33 |
| 1,061 | 40,715 | 71.652 → 71.041 | 71.893 → 71.380 | 0.85% / 0.71% | 33 |
| 672 | 4,291 | 47.353 → 47.429 | 47.712 → 47.692 | -0.16% / 0.04% | 19 |

- 5 Hz shape mix, seed 831: 63.96 → 63.85 ms (0.18% time saved).
- 5 Hz shape mix, seed 1729: 64.29 → 63.94 ms (0.54% time saved).
- 4 Hz shape mix, seed 831: 98.06 → 96.91 ms (1.17% time saved).
- 4 Hz shape mix, seed 1729: 98.32 → 97.22 ms (1.11% time saved).

These are frequency-weighted estimates over representative inputs, with the same buckets and omissions as the [three-revision replay](direct.md). The measured chain includes expert calls, attention and KV preparation, not the rest of the model. Small changes in the combined timing need to be read against the spread in the raw samples.

## Reproduce

Run these commands from the checkout with this report. Each process starts cold and warms up before timing.

```bash
export PYTHONPATH="$PWD/python:$PWD/scripts"
python -m pytest -q tests/kernels/test_mimo_global.py
D=$(mktemp -d)
git show 0f685f0:python/trio_engine/kernels/mimo_attention.py > "$D/original.py"
cp bench/results/mimo-prefill/paired.py "$D"
(cd "$D" && python paired.py)
(cd "$D" && python paired.py --chain)
```
