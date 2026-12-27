# Reusing routed inputs across expert projections

## What ran

This repeats the [same 48-layer operator sequence](README.md) with one change to grouped experts and the [paired FP32 score scale](paired.md). It times 48 KV updates, 39 sliding and 9 global attention calls and 47 grouped layers. Inputs for each layer are fixed. The replay excludes the rest of the model and does not feed outputs into subsequent layers. No serving path changed.

Each triplet uses the same B300 and inputs with BF16 activations and MXFP4 expert weights.

1. **Original** combines native attention from `5205b37`, experts from `627a1de` and the staging sequence in `original()`.
2. **Previous** means `0f685f0`, including [direct E2M1 conversion](direct.md).
3. **Current** adds the paired score scale and the shared input loads below. The expert-only table isolates just the latter.

After warmup, each seed uses 17 CUDA-event intervals per implementation, alternating previous → current → original and original → current → previous. Separate CUPTI passes collect profiles. The [raw measurements](shared.jsonl) include every sample, per-layer routing counts, numerical errors and trace summaries.

## Why share the input

At 945 queries, the previous 141 projections took 45.67 ms and 48 paged kernels took 14.89 ms in the [previous CUPTI trace](direct.md). Gate and up used the same 4,096-channel input for each routed token. One kernel can load an input tile once and update two independent FP32 accumulators. The two packed weight streams stay separate. The gate output can be activated in place because this kernel owns both outputs. This preserves both BF16 roundings and the existing PyTorch activation.

Use this path only on SM103 when direct conversion is available, the existing 128-wide K tile is selected, and both projections support bulk transfers with matching shapes and strides. This covers 672–2,048 queries for the release layout. The wider row tile for longer inputs regressed in screening, so it keeps separate projections. Tests include offset imports and an independently allocated up projection. Other configurations keep their previous path.

In screening at 945 queries, combining gate and up took 1.026 / 1.025 ms versus 1.090 / 1.093 ms. Using the gate output in place took 1.025 / 1.024 ms. Limiting registers to 112 gained less than another 1% and introduced spills, so we kept the compiler default. Computing SiLU inside the projection was slower than activating the results separately.

## Selected operations over 48 layers

Timings show original / previous / current. Ratios use the full precision samples.

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved vs previous | Speedup vs original |
|---:|:---|---:|---:|---:|---:|
| 945 | 32,499 | 178.64 / 63.07 / 58.85 | 178.01 / 62.91 / 58.81 | 6.70% / 6.51% | 3.04× / 3.03× |
| 928 | 163,840 | 320.66 / 115.46 / 110.53 | 323.32 / 115.65 / 111.09 | 4.27% / 3.95% | 2.90× / 2.91× |
| 1,686 | 133,429 | 370.44 / 158.24 / 152.24 | 373.21 / 159.10 / 152.69 | 3.79% / 4.03% | 2.43× / 2.44× |
| 2,486 | 171,168 | 675.09 / 271.43 / 267.21 | 677.83 / 272.23 / 267.16 | 1.56% / 1.86% | 2.53× / 2.54× |
| 947 | 64,760 | 217.84 / 76.49 / 72.09 | 212.27 / 76.06 / 71.57 | 5.75% / 5.90% | 3.02× / 2.97× |
| 1,061 | 40,715 | 212.09 / 70.89 / 66.27 | 212.17 / 70.92 / 65.95 | 6.52% / 7.01% | 3.20× / 3.22× |
| 672 | 4,291 | 118.06 / 47.21 / 44.14 | 115.80 / 47.51 / 44.39 | 6.50% / 6.56% | 2.67× / 2.61× |

### Trace-weighted estimates

Weight the per-shape medians by request counts, then divide the totals. These estimates use representative shapes for the buckets with at least 889 queries. They are neither trace replays nor sums of separate graph and eager timings.

- 5 Hz, 78/81 requests represented by 945 × 71, 1061 × 7. Seed 831 gives 181.64 / 63.78 / 59.51 ms, saving 6.68% over previous and reaching 3.05× over original. Seed 1729 gives 181.07 / 63.63 / 59.45 ms, saving 6.56% over previous and reaching 3.05× over original.

- 4 Hz, 197/205 requests represented by 947 × 157, 1686 × 32, 2486 × 8. Seed 831 gives 261.20 / 97.69 / 93.03 ms, saving 4.76% over previous and reaching 2.81× over original. Seed 1729 gives 257.32 / 97.51 / 92.69 ms, saving 4.95% over previous and reaching 2.78× over original.

### Timing spread

Full min–max range across both seeds and 34 warm samples per implementation, in ms.

| Queries | Original | Previous | Current |
|---:|---:|---:|---:|
| 945 | 177.47–179.54 | 62.36–63.12 | 57.47–58.94 |
| 928 | 319.40–324.82 | 115.44–115.78 | 108.24–111.67 |
| 1,686 | 368.18–374.86 | 156.64–160.84 | 147.56–153.60 |
| 2,486 | 673.85–678.58 | 270.82–273.18 | 262.53–267.84 |
| 947 | 211.25–218.63 | 75.91–76.70 | 69.96–72.19 |
| 1,061 | 210.89–213.34 | 70.41–71.09 | 63.83–66.52 |
| 672 | 115.51–118.97 | 46.71–47.54 | 43.52–44.43 |

## One grouped expert layer

From selected routes through the mixed output, in the same original / previous / current order. Rows 671 and 2,049–4,097 do not share input loads. Compare these controls to gauge noise.

| Queries | Routing | Seed 831, ms | Seed 1729, ms | Time saved vs previous | Speedup vs original |
|---:|:---|---:|---:|---:|---:|
| 928 | regular | 3.007 / 1.074 / 1.031 | 3.077 / 1.087 / 1.038 | 4.04% / 4.46% | 2.92× / 2.96× |
| 928 | skew | 3.338 / 1.225 / 1.182 | 3.377 / 1.227 / 1.189 | 3.46% / 3.11% | 2.82× / 2.84× |
| 672 | regular | 2.404 / 1.008 / 0.967 | 2.513 / 1.029 / 0.986 | 3.99% / 4.16% | 2.49× / 2.55× |
| 1,739 | regular | 3.119 / 1.298 / 1.240 | 3.197 / 1.302 / 1.240 | 4.52% / 4.80% | 2.52× / 2.58× |
| 2,486 | regular | 4.995 / 1.822 / 1.839 | 5.159 / 1.837 / 1.856 | -0.93% / -0.99% | 2.72× / 2.78× |
| 4,096 | regular | 6.660 / 2.572 / 2.595 | 6.629 / 2.541 / 2.551 | -0.87% / -0.42% | 2.57× / 2.60× |
| 945 | regular | 3.037 / 1.087 / 1.036 | 3.100 / 1.086 / 1.035 | 4.65% / 4.70% | 2.93× / 2.99× |
| 945 | skew | 3.431 / 1.243 / 1.193 | 3.424 / 1.234 / 1.187 | 3.98% / 3.87% | 2.87× / 2.89× |
| 1,686 | regular | 3.138 / 1.284 / 1.225 | 3.116 / 1.273 / 1.211 | 4.62% / 4.85% | 2.56× / 2.57× |
| 1,888 | regular | 3.544 / 1.424 / 1.360 | 3.624 / 1.443 / 1.379 | 4.51% / 4.43% | 2.61× / 2.63× |
| 1,920 | regular | 3.611 / 1.440 / 1.378 | 3.646 / 1.457 / 1.385 | 4.31% / 4.91% | 2.62× / 2.63× |
| 1,984 | regular | 3.887 / 1.545 / 1.483 | 3.804 / 1.521 / 1.442 | 4.02% / 5.20% | 2.62× / 2.64× |
| 2,048 | regular | 4.129 / 1.624 / 1.555 | 4.064 / 1.614 / 1.533 | 4.23% / 5.05% | 2.65× / 2.65× |
| 2,049 | regular | 4.050 / 1.717 / 1.740 | 4.085 / 1.725 / 1.739 | -1.34% / -0.83% | 2.33× / 2.35× |
| 2,486 | skew | 4.435 / 2.078 / 2.099 | 4.442 / 2.070 / 2.099 | -1.02% / -1.41% | 2.11× / 2.12× |
| 1,061 | regular | 3.598 / 1.127 / 1.079 | 3.549 / 1.122 / 1.066 | 4.23% / 5.03% | 3.34× / 3.33× |
| 671 | regular | 2.516 / 2.514 / 2.518 | 2.460 / 2.461 / 2.464 | -0.18% / -0.11% | 1.00× / 1.00× |
| 4,097 | regular | 6.598 / 6.596 / 6.602 | 6.605 / 6.605 / 6.608 | -0.09% / -0.04% | 1.00× / 1.00× |

The 24 expert observations with 672–2,048 queries save 3.11–5.20% over the previous kernel. All 36 comparisons have zero maximum row relative L2 versus the previous result. The worst original-to-previous error is 0.0328%, including the earlier change in mixture reduction. No graph timing enters the eager tables.

- At 945 queries, projection kernels in launch order took 314 / 316 / 303 µs before and 554 / 303 µs after. Peak temporary allocation stayed at 88.69 MiB. Graph capture and replay matched the prior eager result.
- At 2,486 queries, projection kernels in launch order took 531 / 533 / 565 µs before and 531 / 533 / 564 µs after. Peak temporary allocation stayed at 233.26 MiB. Graph capture and replay matched the prior eager result.
- In the new 48-layer replay at 945 queries, CUPTI recorded 94 projection calls taking 41.53 ms and 48 paged calls taking 14.36 ms. A long global operation can span multiple calls.
- In the new 48-layer replay at 2,486 queries, CUPTI recorded 141 projection calls taking 79.69 ms and 66 paged calls taking 180.24 ms. A long global operation can span multiple calls.

## Independent controls

The three-way results show a 0.42–1.41% slowdown at 2,049–4,096 queries where the shared projection is disabled. With just the two implementations, those gaps shrink to 0.03–0.09%, still slightly slower. The experiment cannot separate ordering effects from launch overhead. We claim no improvement on these grouped controls.

The three-way run placed the candidate between two different baselines. A separate run alternated only the previous and current expert implementations for 41 samples per seed. It regenerated the same inputs in order. All 20 comparisons have zero maximum row relative L2. The [control samples](controls.jsonl) also include the following round-start comparison.

| Queries | Routing | Seed 831, ms | Seed 1729, ms | Time saved vs `0f685f0` |
|---:|:---|---:|---:|---:|
| 2,486 | regular | 1.8204 → 1.8215 | 1.8230 → 1.8245 | -0.06% / -0.08% |
| 4,096 | regular | 2.5642 → 2.5653 | 2.5899 → 2.5922 | -0.04% / -0.09% |
| 945 | regular | 1.0666 → 1.0020 | 1.0921 → 1.0250 | 6.05% / 6.14% |
| 945 | skew | 1.2245 → 1.1607 | 1.2194 → 1.1588 | 5.21% / 4.97% |
| 1,686 | regular | 1.2966 → 1.2131 | 1.3068 → 1.2227 | 6.44% / 6.44% |
| 2,048 | regular | 1.6210 → 1.5284 | 1.6715 → 1.5823 | 5.71% / 5.34% |
| 2,049 | regular | 1.6972 → 1.6983 | 1.7072 → 1.7086 | -0.06% / -0.08% |
| 2,486 | skew | 2.0502 → 2.0508 | 2.0452 → 2.0469 | -0.03% / -0.08% |
| 671 | regular | 2.4204 → 2.4229 | 2.3683 → 2.3702 | -0.10% / -0.08% |
| 4,097 | regular | 6.4894 → 6.4915 | 6.4988 → 6.5010 | -0.03% / -0.03% |

## Full round against `38073f0`

This independent 48-layer replay compares just the start and end of this round. Both versions ran on the same inputs, interleaved for 17 samples per seed. These values include conversion, half tiles, paired attention scaling and the shared gate and up inputs. They come from direct timings.

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved vs `38073f0` |
|---:|---:|---:|---:|---:|
| 945 | 32,499 | 76.54 → 59.46 | 77.11 → 59.56 | 22.32% / 22.76% |
| 928 | 163,840 | 128.28 → 110.19 | 129.01 → 110.43 | 14.10% / 14.40% |
| 1,686 | 133,429 | 166.82 → 150.43 | 168.41 → 151.29 | 9.82% / 10.17% |
| 2,486 | 171,168 | 280.75 → 263.80 | 281.26 → 264.61 | 6.04% / 5.92% |
| 947 | 64,760 | 90.14 → 73.00 | 90.11 → 72.29 | 19.02% / 19.78% |
| 1,061 | 40,715 | 83.48 → 66.67 | 83.48 → 67.00 | 20.13% / 19.74% |
| 672 | 4,291 | 62.33 → 44.11 | 62.44 → 44.35 | 29.22% / 28.97% |

- 5 Hz shape mix, seed 831 gives 77.17 → 60.11 ms (22.10% less time).
- 5 Hz shape mix, seed 1729 gives 77.68 → 60.23 ms (22.47% less time).
- 4 Hz shape mix, seed 831 gives 110.34 → 93.33 ms (15.42% less time).
- 4 Hz shape mix, seed 1729 gives 110.59 → 92.93 ms (15.97% less time).

## Arithmetic bound

Use the [same BF16 work and 2.25 PFLOP/s peak](direct.md#arithmetic-bound). Columns for each implementation show median time for seed 831 divided by the optimistic floor. The final column gives the factor of work that would have to disappear even at peak to reach 1,000× over the previous median.

| Queries | Positions | TFLOP | Floor ms | Original | Previous | Current | Work reduction for 1,000× |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 945 | 32,499 | 29.23 | 12.99 | 13.75× | 4.85× | 4.53× | 206× |
| 928 | 163,840 | 73.64 | 32.73 | 9.80× | 3.53× | 3.38× | 283× |
| 1,686 | 133,429 | 114.66 | 50.96 | 7.27× | 3.11× | 2.99× | 322× |
| 2,486 | 171,168 | 203.28 | 90.35 | 7.47× | 3.00× | 2.96× | 333× |
| 947 | 64,760 | 40.56 | 18.03 | 12.09× | 4.24× | 4.00× | 236× |
| 1,061 | 40,715 | 36.01 | 16.01 | 13.25× | 4.43× | 4.14× | 226× |
| 672 | 4,291 | 13.83 | 6.15 | 19.20× | 7.68× | 7.18× | 130× |

### Limits of equivalent work

For arbitrary dense inputs with the same routing, visible positions and exact output contract, all selected experts and all visible keys can contribute. Grouped queries share K/V reads. Their different Q vectors still require distinct logits, and different layers have distinct projected activations and weights. Joint gate and up loads remove duplicated input movement while leaving both matrix products intact.

At 945 queries the standard dense algorithm does 17.88 TFLOP in experts, 11.16 in global attention and 0.19 in sliding attention. At 2,486 queries those numbers are 47.05, 155.73 and 0.51. Even at peak throughput, a 1,000× improvement over the original operator times in these two cases requires about 73× and 134× less work, respectively. The calculation bounds this algorithm with these operands. It is not a lower bound on every possible implementation or on workloads that avoid generating the inputs.

The short shape leaves room to reduce weight staging costs. The long shape would benefit from sharing more paged K/V reads across adjacent query tiles without changing their individual softmax states. Experiments with wider co-resident tiles, page packing and full-page tensor descriptors did not establish a robust gain. Reusing results across different queries or model layers requires a separate proof of equivalent inputs.

### Expert weight traffic

At 945 queries, all 256 experts were active in the regular sample. For each of 47 layers, reading each weight and scale once moves `3 × 256 × 4096 × 2048 × (1/2 + 1/32)` bytes. That is 160.86 GB over the selected layers. At the [Blackwell Ultra family peak of 8 TB/s](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) the transfers alone would take 20.11 ms if served from HBM. The replay reuses weights, and the profile measures kernel times, not DRAM byte counters. This estimate illustrates the cost of reading distinct layers once without cache reuse. It does not establish measured bandwidth or imply that arithmetic and memory costs add.

## Reproduce

All 70 CUDA tests passed, including a full-stride fallback when gate and up have separate allocations. The scratch values above cover the selected operator, not the model weights.

Use the checkout containing this report, PyTorch 2.14.0+cu130 and Triton 3.8.0 on a B300. All inputs are synthetic.

```bash
export PYTHONPATH="$PWD/python:$PWD/scripts"
python -m pytest -q tests/kernels/test_mimo_moe.py tests/kernels/test_mimo_global.py
D=$(mktemp -d)
git show 0f685f0:python/trio_engine/kernels/mimo_moe.py > "$D/baseline.py"
git show 0f685f0:python/trio_engine/kernels/mimo_attention.py > "$D/original.py"
git show 627a1de:python/trio_engine/kernels/mimo_moe.py > "$D/old_moe.py"
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > "$D/old_att.py"
cp bench/results/mimo-prefill/{direct,paired}.py "$D"
git show 38073f0:python/trio_engine/kernels/mimo_moe.py > "$D/earlier.py"
(cd "$D" && python direct.py --previous-attention original.py)
(cd "$D" && python direct.py --controls)
(cd "$D" && python paired.py --chain --moe-baseline earlier.py)
```
