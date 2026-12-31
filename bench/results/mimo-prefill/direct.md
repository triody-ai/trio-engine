# Direct E2M1 conversion and partial expert tiles on B300

## What ran

This is the [same synthetic eager replay](README.md) of selected operations across 48 layers. It still excludes model loading, media processing, output projection, router scoring, the dense MLP, sampling and scheduling. Layer inputs are fixed and layer outputs do not feed the next layer. No serving path changed.

The three paths run on the same B300 with the same synthetic BF16 activations and MXFP4 weights. Every triplet below uses the following order.

1. **Original** combines attention from `5205b37`, grouped experts from `627a1de` and the reproduced native staging sequence in `original()`. This is an assembled operator baseline from the development tree, not a previously measured serving system.
2. **Previous** is `38073f0`, including the [prior TMA work](bulk.md).
3. **Current** includes `000507c`. Only the expert implementation changed.

Each median uses 17 warm CUDA-event intervals. Execution alternates previous → current → original and original → current → previous after warmup. Seeds 831 and 1729 fix both data and routes. Separate CUPTI passes supply the kernel timings. The [raw results](direct.jsonl) include all samples, errors, software version, active expert counts, scratch and profiles.

## Why this kernel

The baseline diagnosis at 945 queries and 32,499 positions measured 57.30 ms across 141 projection kernels, versus 14.37 ms across 48 paged calls. At 2,486 queries and 171,168 positions these costs were 93.51 and 180.99 ms. The shorter case dominates by frequency in the 5 Hz trace. These were separate CUPTI observations used to select the next change.

- SM103 has a [PTX 9.2 conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) from two packed E2M1 values to two BF16 values. We replace the byte lookup when the selected Triton assembler supports it. The old unpack stays available. BF16 scaling, BF16 activations, FP32 accumulation and the final mixture are unchanged.
- Routes already fill each expert from the start of its padded range. If the midpoint contains the sentinel pair ID, all subsequent rows are padding. The kernel then uses a half-size accumulator without moving weights or rescheduling routes. At 945 queries one regular run used all 256 experts, with at most 51 assignments each. Uniform 64-row tiles scheduled 16,384 rows for 7,560 pairs.
- Direct conversion makes bulk weight loads profitable on the shallower K tile too. The word path requires four-byte alignment of the actual address, view offset and expert stride. The bulk path requires a 16-byte aligned address and expert stride. The release layout has dense inner weight rows. No persistent copy is introduced.

In screening, conversion alone took 1.229 / 1.221 ms at 945 queries versus 1.396 / 1.393 ms. Adding half tiles reached 1.127 / 1.124 ms. We discarded a second launch to separate short experts and a full-grid 32-row policy. Both increased latency. Folding the gate multiplication into the next projection saved under 1% on the common shape, below the 3% adoption threshold. Activation gathers and full-page attention loads also lost. The 49 attention tests initially failed to import in a stripped-down remote package. Restoring the repository's registration order fixed the harness without changing attention.

## Selected operations over 48 layers

Timings show original / previous / current. Ratios use the full precision samples.

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved vs previous | Speedup vs original |
|---:|:---|---:|---:|---:|---:|
| 945 | 32,499 | 178.91 / 77.03 / 62.51 | 178.12 / 77.55 / 63.44 | 18.84% / 18.20% | 2.86× / 2.81× |
| 928 | 163,840 | 320.90 / 128.73 / 116.67 | 322.71 / 128.91 / 116.88 | 9.37% / 9.33% | 2.75× / 2.76× |
| 1,686 | 133,429 | 370.48 / 168.72 / 158.97 | 373.00 / 169.85 / 160.18 | 5.78% / 5.69% | 2.33× / 2.33× |
| 2,486 | 171,168 | 674.60 / 286.59 / 272.52 | 677.29 / 285.75 / 271.35 | 4.91% / 5.04% | 2.48× / 2.50× |
| 947 | 64,760 | 218.27 / 90.72 / 77.04 | 212.34 / 90.71 / 76.50 | 15.08% / 15.67% | 2.83× / 2.78× |
| 1,061 | 40,715 | 212.08 / 83.04 / 70.77 | 211.90 / 83.02 / 70.82 | 14.78% / 14.69% | 3.00× / 2.99× |
| 672 | 4,291 | 118.12 / 62.44 / 46.95 | 116.11 / 62.34 / 46.76 | 24.82% / 24.99% | 2.52× / 2.48× |

### Trace-weighted estimates

Weight the per-shape medians by request counts, then divide the totals. These estimates use representative shapes for the buckets with at least 889 queries. They are neither trace replays nor sums of separate graph and eager timings.

- 5 Hz, 78/81 requests represented by 945 × 71, 1061 × 7. Seed 831 gives 181.89 / 77.57 / 63.25 ms, saving 18.45% over previous and reaching 2.88× over original. Seed 1729 gives 181.15 / 78.04 / 64.10 ms, saving 17.86% over previous and reaching 2.83× over original.

- 4 Hz, 197/205 requests represented by 947 × 157, 1686 × 32, 2486 × 8. Seed 831 gives 261.53 / 111.35 / 98.29 ms, saving 11.73% over previous and reaching 2.66× over original. Seed 1729 gives 257.32 / 111.49 / 98.00 ms, saving 12.09% over previous and reaching 2.63× over original.

### Timing spread

Full min–max range across both seeds and 34 warm samples per implementation, in ms.

| Queries | Original | Previous | Current |
|---:|---:|---:|---:|
| 945 | 177.34–179.61 | 75.73–77.68 | 61.45–63.84 |
| 928 | 319.57–324.32 | 127.67–129.67 | 113.38–117.74 |
| 1,686 | 368.18–374.05 | 166.45–170.88 | 154.27–160.96 |
| 2,486 | 673.75–678.46 | 285.04–287.41 | 266.76–273.70 |
| 947 | 211.53–219.29 | 90.54–90.85 | 74.60–77.34 |
| 1,061 | 210.87–213.94 | 82.89–83.44 | 68.46–71.36 |
| 672 | 115.30–118.88 | 62.12–63.77 | 46.62–47.48 |

## One grouped expert layer

From selected routes through the mixed output, in the same original / previous / current order. Rows 671 and 4,097 are outside the optimized range. Their small differences are noise.

| Queries | Routing | Seed 831, ms | Seed 1729, ms | Time saved vs previous | Speedup vs original |
|---:|:---|---:|---:|---:|---:|
| 928 | regular | 2.928 / 1.312 / 1.043 | 2.945 / 1.318 / 1.049 | 20.55% / 20.43% | 2.81× / 2.81× |
| 928 | skew | 3.250 / 1.555 / 1.193 | 3.254 / 1.565 / 1.197 | 23.26% / 23.55% | 2.72× / 2.72× |
| 672 | regular | 2.323 / 1.294 / 0.977 | 2.378 / 1.303 / 0.984 | 24.53% / 24.52% | 2.38× / 2.42× |
| 1,739 | regular | 3.032 / 1.486 / 1.269 | 3.061 / 1.489 / 1.272 | 14.57% / 14.52% | 2.39× / 2.41× |
| 2,486 | regular | 4.898 / 2.087 / 1.789 | 5.025 / 2.092 / 1.802 | 14.28% / 13.87% | 2.74× / 2.79× |
| 4,096 | regular | 6.515 / 3.088 / 2.529 | 6.482 / 3.036 / 2.502 | 18.10% / 17.59% | 2.58× / 2.59× |
| 945 | regular | 2.910 / 1.321 / 1.053 | 2.969 / 1.321 / 1.051 | 20.28% / 20.45% | 2.76× / 2.83× |
| 945 | skew | 3.298 / 1.568 / 1.206 | 3.295 / 1.564 / 1.198 | 23.05% / 23.42% | 2.73× / 2.75× |
| 1,686 | regular | 3.001 / 1.461 / 1.252 | 2.983 / 1.449 / 1.238 | 14.29% / 14.60% | 2.40× / 2.41× |
| 1,888 | regular | 3.401 / 1.661 / 1.388 | 3.478 / 1.699 / 1.409 | 16.44% / 17.11% | 2.45× / 2.47× |
| 1,920 | regular | 3.471 / 1.692 / 1.407 | 3.509 / 1.717 / 1.427 | 16.82% / 16.90% | 2.47× / 2.46× |
| 1,984 | regular | 3.746 / 1.837 / 1.511 | 3.664 / 1.794 / 1.480 | 17.76% / 17.48% | 2.48× / 2.48× |
| 2,048 | regular | 3.983 / 1.955 / 1.593 | 3.933 / 1.924 / 1.580 | 18.51% / 17.87% | 2.50× / 2.49× |
| 2,049 | regular | 3.913 / 2.074 / 1.685 | 3.939 / 2.072 / 1.688 | 18.72% / 18.52% | 2.32× / 2.33× |
| 2,486 | skew | 4.292 / 2.630 / 2.038 | 4.288 / 2.626 / 2.032 | 22.52% / 22.62% | 2.11× / 2.11× |
| 1,061 | regular | 3.459 / 1.327 / 1.092 | 3.400 / 1.326 / 1.083 | 17.74% / 18.35% | 3.17× / 3.14× |
| 671 | regular | 2.405 / 2.404 / 2.406 | 2.347 / 2.345 / 2.349 | -0.07% / -0.13% | 1.00× / 1.00× |
| 4,097 | regular | 6.490 / 6.487 / 6.489 | 6.485 / 6.484 / 6.485 | -0.02% / -0.02% | 1.00× / 1.00× |

The 32 in-range observations save 13.87–24.53% over the previous kernel. All 36 comparisons have zero maximum row relative L2 versus the previous result. The worst original-to-previous error is 0.0328%, including the earlier change in mixture reduction. No graph timing enters the eager tables.

- At 945 queries, gate / up / down took 407 / 408 / 404 µs before and 317 / 316 / 304 µs after. Peak temporary allocation remained 88.69 MiB. Graph capture and replay matched the prior eager result.
- At 2,486 queries, gate / up / down took 633 / 636 / 672 µs before and 534 / 532 / 564 µs after. Peak temporary allocation remained 233.26 MiB. Graph capture and replay matched the prior eager result.
- In the new 48-layer replay at 945 queries, CUPTI recorded 141 projection calls taking 45.67 ms and 48 paged calls taking 14.89 ms. A long global operation can span multiple calls.
- In the new 48-layer replay at 2,486 queries, CUPTI recorded 141 projection calls taking 79.91 ms and 66 paged calls taking 185.06 ms. A long global operation can span multiple calls.

## Arithmetic bound

For one sequence with q queries and L visible positions, the useful BF16 matrix products require

```
experts = 47 × 2 × 3 × 8 × 4096 × 2048 × q
global  = 9 × 64 × 2 × (192 + 128) × q × (L − (q − 1) / 2)
sliding = 39 × 64 × 2 × (192 + 128) × q × 128
```

The sliding formula assumes all queries have 128 visible positions, true for these cases. Divide the sum by 2.25 PFLOP/s, the [HGX B300](https://www.nvidia.com/en-gb/data-center/hgx/) sparse BF16 peak divided by eight devices and two for dense work. This optimistic floor ignores padding, weight expansion, softmax, data movement, launch overhead and other model operations. It is a bound for these fixed dense products, not a prediction for another algorithm or device. Columns under each implementation give the maximum speedup from its measured median at this floor, using seed 831. The last column gives the minimum factor by which useful work would have to shrink even at peak throughput to reach 1,000× versus the previous median.

| Queries | Positions | TFLOP | Floor ms | Original | Previous | Current | Work reduction for 1,000× |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 945 | 32,499 | 29.23 | 12.99 | 13.77× | 5.93× | 4.81× | 169× |
| 928 | 163,840 | 73.64 | 32.73 | 9.80× | 3.93× | 3.56× | 254× |
| 1,686 | 133,429 | 114.66 | 50.96 | 7.27× | 3.31× | 3.12× | 302× |
| 2,486 | 171,168 | 203.28 | 90.35 | 7.47× | 3.17× | 3.02× | 315× |
| 947 | 64,760 | 40.56 | 18.03 | 12.11× | 5.03× | 4.27× | 199× |
| 1,061 | 40,715 | 36.01 | 16.01 | 13.25× | 5.19× | 4.42× | 193× |
| 672 | 4,291 | 13.83 | 6.15 | 19.21× | 10.16× | 7.63× | 98× |

## Validation and spend

All 69 B300 tests passed. The release-size projection kernels compiled with PTX 9.3. Their PTX contained 256 static pair conversions at 945 queries and 128 at 2,486, versus zero in the forced legacy branch. Static counts establish which path compiled. They do not measure dynamically executed instructions.

The first 15 additional single-container applications through this comparison used an estimated $2.388849, including unsuccessful trials. The cumulative estimate is $10.708451 for 65 stopped applications. Charges cover each entire application lifetime plus three seconds at the [B300 rate](https://modal.com/pricing) rounded up to $8.99 per hour, plus ceilings of four CPU cores and 16 GiB. This is an upper estimate, separate from the actual bill.

## Reproduce

Use revision `0f685f0` with the three frozen modules below. The timing script takes only those exported files and synthetic tensors. The tests cover all 256 packed bytes crossed with 256 scale codes, including the signs of zero, overflow, NaNs, nonzero view offsets and unaligned DLPack imports. The older assembler branch was exercised on B300 by forcing the selection and checking compiled PTX, plus a simulated version boundary. Older hardware was not retested.

```bash
export PYTHONPATH="$PWD/python:$PWD/scripts"
python -m pytest -q tests/kernels/test_mimo_moe.py tests/kernels/test_mimo_global.py
D=$(mktemp -d)
git show 38073f0:python/trio_engine/kernels/mimo_moe.py > "$D/baseline.py"
git show 627a1de:python/trio_engine/kernels/mimo_moe.py > "$D/old_moe.py"
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > "$D/old_att.py"
cp bench/results/mimo-prefill/direct.py "$D"
(cd "$D" && python direct.py)
```
