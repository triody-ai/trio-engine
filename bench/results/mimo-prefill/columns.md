# Wider down projection and earlier scale loads

## Scope

[The prior profile](shared.md) had 94 projection launches taking 41.53 ms at 945 queries. In each expert, the up and gate streams both need an 8-bit scale per 32 weights. The kernel requests both sets of scales before the second descriptor load. For the down projection, doubling output columns from 128 to 256 halves the number of input tile loads within an expert. This applies only to the existing direct SM103 bulk path with 4,096 output columns and 128 input channels per tile. That tile is selected for 672–2,048 queries. The two weight streams, activation roundings and FP32 accumulators remain intact.

At 945 queries the isolated wider output tile saved 2.2–2.8% in screening. Issuing both scale loads together on its own saved 2.3–2.8%. The combined change saved 5.0–5.3% in the multi-candidate screen. A different approach also evaluated removing the separate up output with a fused activation. The strict division variant increased register use from 141 to 168 and lost time. A lookup table matched the BF16 activation codes but gained only 1.7–2.1% by itself. Neither alternative is included.

These are [selected standalone calls](README.md) across 48 layers, with fixed inputs, 47 grouped expert calls, 48 cache writes, 39 sliding windows and 9 global attention calls. No model or server was loaded. The timings exclude the rest of inference. The operator measurements use BF16 activations and MXFP4 weights. Each comparison used one B300, PyTorch 2.14.0+cu130 and Triton 3.8.0. They use two seeds and alternate the order of eager calls after warmup. The [multi-version run](columns.jsonl) alternates previous → current → original → round start with its reverse for the sequence. The expert measurements omit round start. The independent [two-way repeat](repeat.jsonl) alternates previous → current with its reverse. All timings are medians in milliseconds.

- **Original** uses `5205b37` attention, `627a1de` experts and the original staging sequence.
- **Round start** uses `38073f0`.
- **Previous** uses `06d5c43`.
- **Current** changes only the ordering and tile width described above.

## Independent two-way expert measurements

Previous / current. Each implementation ran 41 times per seed and shape in this table. Other tables use 17. All 70 CUDA tests passed, and each of the 56 grouped comparisons had zero maximum row relative L2 against the previous result.

| Queries | Routing | Seed 831, ms | Seed 1729, ms | Time saved vs previous |
|---:|---:|---:|---:|---:|
| 2,486 | regular | 1.7913 / 1.8016 | 1.8159 / 1.8181 | -0.58% / -0.12% |
| 4,096 | regular | 2.5838 / 2.5805 | 2.5839 / 2.5789 | 0.13% / 0.19% |
| 945 | regular | 0.9556 / 0.9065 | 1.0087 / 0.9584 | 5.14% / 4.99% |
| 945 | skew | 1.1177 / 1.0676 | 1.1586 / 1.1012 | 4.49% / 4.96% |
| 1,686 | regular | 1.1592 / 1.1466 | 1.2276 / 1.1729 | 1.09% / 4.45% |
| 2,048 | regular | 1.5257 / 1.4512 | 1.5649 / 1.4894 | 4.88% / 4.82% |
| 2,049 | regular | 1.6569 / 1.6570 | 1.7008 / 1.7096 | 0.00% / -0.51% |
| 2,486 | skew | 2.0102 / 2.0112 | 2.0103 / 2.0113 | -0.05% / -0.05% |
| 671 | regular | 2.3732 / 2.3735 | 2.3101 / 2.3099 | -0.01% / 0.01% |
| 4,097 | regular | 6.4313 / 6.4319 | 6.4253 / 6.4260 | -0.01% / -0.01% |

## Independent two-way sequence

Previous / current. The [frequency estimates](shared.md#trace-weighted-estimates) use 78 of 81 requests at 5 Hz and 197 of 205 at 4 Hz.

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved vs previous |
|---:|---:|---:|---:|---:|
| 945 | 32,499 | 61.200 / 58.872 | 61.176 / 58.857 | 3.80% / 3.79% |
| 928 | 163,840 | 111.354 / 109.149 | 111.867 / 109.616 | 1.98% / 2.01% |
| 1,686 | 133,429 | 152.685 / 150.387 | 153.589 / 151.147 | 1.51% / 1.59% |
| 2,486 | 171,168 | 266.182 / 266.350 | 267.340 / 267.212 | -0.06% / 0.05% |
| 947 | 64,760 | 74.353 / 72.216 | 74.143 / 71.906 | 2.87% / 3.02% |
| 1,061 | 40,715 | 68.360 / 66.194 | 68.574 / 66.514 | 3.17% / 3.00% |
| 672 | 4,291 | 45.724 / 43.066 | 45.917 / 43.320 | 5.81% / 5.66% |

- 5 Hz, seed 831 gives 61.84 / 59.53 ms. Time falls 3.74% vs previous.
- 5 Hz, seed 1729 gives 61.84 / 59.54 ms. Time falls 3.71% vs previous.
- 4 Hz, seed 831 gives 94.87 / 92.80 ms. Time falls 2.18% vs previous.
- 4 Hz, seed 1729 gives 94.89 / 92.71 ms. Time falls 2.30% vs previous.

In the two-way repeat, the six targeted shapes were faster in all 204 pairs. The 2,486-query case bypasses this optimization. It moved by −0.06% / +0.05%, with no consistent speedup.

## Four-way sequence

Original / round start / previous / current. Each version saw the same input for each measurement.

| Queries | Positions | Seed 831, ms | Seed 1729, ms | Time saved vs previous |
|---:|---:|---:|---:|---:|
| 945 | 32,499 | 179.288 / 75.332 / 59.980 / 57.593 | 178.762 / 75.806 / 60.217 / 57.621 | 3.98% / 4.31% |
| 928 | 163,840 | 321.521 / 127.466 / 110.298 / 108.740 | 324.421 / 128.103 / 110.906 / 109.720 | 1.41% / 1.07% |
| 1,686 | 133,429 | 370.832 / 165.119 / 152.818 / 151.132 | 373.799 / 166.835 / 153.723 / 151.862 | 1.10% / 1.21% |
| 2,486 | 171,168 | 675.000 / 281.850 / 268.466 / 267.181 | 677.966 / 282.328 / 269.226 / 268.099 | 0.48% / 0.42% |
| 947 | 64,760 | 218.481 / 88.349 / 73.178 / 70.913 | 213.345 / 88.607 / 72.973 / 70.505 | 3.10% / 3.38% |
| 1,061 | 40,715 | 213.241 / 81.357 / 67.481 / 64.976 | 213.222 / 81.402 / 67.632 / 65.345 | 3.71% / 3.38% |
| 672 | 4,291 | 118.679 / 62.188 / 45.036 / 42.355 | 116.922 / 62.295 / 45.098 / 42.595 | 5.95% / 5.55% |

- 5 Hz, seed 831 gives 182.33 / 75.87 / 60.65 / 58.26 ms. Time falls 3.95% vs previous. This saves 23.22% vs the round start and reaches 3.13× vs original.
- 5 Hz, seed 1729 gives 181.85 / 76.31 / 60.88 / 58.31 ms. Time falls 4.22% vs previous. This saves 23.58% vs the round start and reaches 3.12× vs original.
- 4 Hz, seed 831 gives 261.77 / 108.68 / 94.04 / 91.91 ms. Time falls 2.27% vs previous. This saves 15.43% vs the round start and reaches 2.85× vs original.
- 4 Hz, seed 1729 gives 258.28 / 109.18 / 94.06 / 91.74 ms. Time falls 2.46% vs previous. This saves 15.97% vs the round start and reaches 2.82× vs original.

## Grouped experts with the original implementation included

Original / previous / current. This run places the candidate between the other two versions. Compare against the independent two-way table above.

| Queries | Routing | Seed 831, ms | Seed 1729, ms | Time saved vs previous |
|---:|---:|---:|---:|---:|
| 928 | regular | 3.079 / 1.056 / 1.028 | 3.177 / 1.074 / 1.041 | 2.62% / 3.07% |
| 928 | skew | 3.439 / 1.211 / 1.176 | 3.470 / 1.225 / 1.189 | 2.87% / 2.94% |
| 672 | regular | 2.515 / 1.003 / 0.971 | 2.608 / 1.026 / 1.010 | 3.16% / 1.54% |
| 1,739 | regular | 3.187 / 1.262 / 1.239 | 3.292 / 1.280 / 1.239 | 1.81% / 3.15% |
| 2,486 | regular | 5.079 / 1.859 / 1.877 | 5.267 / 1.882 / 1.897 | -0.96% / -0.79% |
| 4,096 | regular | 6.756 / 2.609 / 2.634 | 6.740 / 2.583 / 2.597 | -0.96% / -0.52% |
| 945 | regular | 3.127 / 1.070 / 1.044 | 3.201 / 1.076 / 1.059 | 2.51% / 1.56% |
| 945 | skew | 3.522 / 1.227 / 1.201 | 3.520 / 1.227 / 1.189 | 2.09% / 3.09% |
| 1,686 | regular | 3.222 / 1.250 / 1.241 | 3.208 / 1.245 / 1.212 | 0.74% / 2.70% |
| 1,888 | regular | 3.619 / 1.385 / 1.342 | 3.702 / 1.412 / 1.370 | 3.08% / 2.98% |
| 1,920 | regular | 3.689 / 1.407 / 1.363 | 3.735 / 1.423 / 1.390 | 3.18% / 2.31% |
| 1,984 | regular | 3.968 / 1.512 / 1.455 | 3.897 / 1.477 / 1.422 | 3.81% / 3.68% |
| 2,048 | regular | 4.251 / 1.586 / 1.545 | 4.158 / 1.570 / 1.515 | 2.61% / 3.51% |
| 2,049 | regular | 4.138 / 1.762 / 1.796 | 4.162 / 1.769 / 1.784 | -1.94% / -0.85% |
| 2,486 | skew | 4.541 / 2.117 / 2.141 | 4.540 / 2.114 / 2.143 | -1.10% / -1.34% |
| 1,061 | regular | 3.696 / 1.110 / 1.084 | 3.636 / 1.106 / 1.076 | 2.35% / 2.72% |
| 671 | regular | 2.590 / 2.592 / 2.599 | 2.562 / 2.561 / 2.561 | -0.25% / -0.03% |
| 4,097 | regular | 6.706 / 6.708 / 6.712 | 6.715 / 6.715 / 6.719 | -0.05% / -0.06% |

- At 2,486 queries the projections in launch order took 531 / 531 / 562 µs before and 531 / 532 / 562 µs after. Peak scratch stayed at 233.26 MiB. Graph replay matched eager output.
- At 945 queries the projections in launch order took 552 / 303 µs before and 534 / 272 µs after. Peak scratch stayed at 88.69 MiB. Graph replay matched eager output.
- At 945 queries the separate profile measured 94 projection calls in 39.77 ms and 48 paged calls in 14.50 ms.
- At 2,486 queries the separate profile measured 141 projection calls in 80.52 ms and 66 paged calls in 179.87 ms.

## Checking the apparent slowdowns

The three-way expert comparison showed up to 1.94% slower times for unchanged large shapes. In the two-way repeat, two controls still moved by more than 0.5%. At 2,486 queries with seed 831 the ratio of medians implies a 0.58% slowdown. At 2,049 queries with seed 1729 it implies a 0.51% slowdown. Median paired savings were +0.06% and −0.08% respectively, with the middle half of paired differences spanning zero.

A [separate check](guard.jsonl) compared the executable sections of all compiled projection kernels immediately after 2,049 queries. Both implementations produced identical byte sequences of 28,416 and 28,672 bytes. The comparison after compiling the targeted 945-query path detected different instructions. The independent check included 61 eager timings and 41 CUDA Graph timings, each graph timing averaging five replays. Rows give previous → current medians. At 2,049–4,096 queries, the repeated eager and graph medians moved by at most 0.07% and 0.12% respectively. These graph times do not enter the sequence estimates.

| Queries | Seed | Eager ms | Graph ms |
|---:|---:|---:|---:|
| 2,049 | 831 | 1.7071 → 1.7075 | 1.6536 → 1.6530 |
| 2,486 | 831 | 1.8448 → 1.8461 | 1.8170 → 1.8172 |
| 4,096 | 831 | 2.6356 → 2.6361 | 2.5849 → 2.5878 |
| 945 | 831 | 1.0299 → 0.9865 | 0.9784 → 0.9261 |
| 2,049 | 1729 | 1.7084 → 1.7084 | 1.6558 → 1.6566 |
| 2,486 | 1729 | 1.8733 → 1.8728 | 1.8191 → 1.8194 |
| 4,096 | 1729 | 2.6076 → 2.6080 | 2.5518 → 2.5545 |
| 945 | 1729 | 1.0404 → 0.9929 | 0.9643 → 0.9113 |

## Remaining limits

The [useful work](shared.md#arithmetic-bound) is unchanged. At 945 queries the four-way timing of 57.59 ms leaves an optimistic 4.43× to the dense BF16 arithmetic floor of 12.99 ms. At 2,486 queries the corresponding 267.18 ms leaves 2.96× to the 90.35 ms floor. This does not support 1,000× for these fixed dense products.

At 928 queries and 163,840 positions, precomputing token addresses lost 3.4% against the paired attention loop. Larger query tiles either exceeded shared memory or changed output bits. The attention implementation stays unchanged.

## Reproduce

Run the four-way chain with the same attention path for previous and current. Supply the older attention module only for the round start. Then replace the module for the two-way repeat.

```bash
export PYTHONPATH="$PWD/python:$PWD/scripts"
python -m pytest -q tests/kernels/test_mimo_moe.py tests/kernels/test_mimo_global.py
D=$(mktemp -d)
git show 06d5c43:python/trio_engine/kernels/mimo_moe.py > "$D/baseline.py"
git show 38073f0:python/trio_engine/kernels/mimo_attention.py > "$D/original.py"
git show 38073f0:python/trio_engine/kernels/mimo_moe.py > "$D/earlier.py"
git show 627a1de:python/trio_engine/kernels/mimo_moe.py > "$D/old_moe.py"
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > "$D/old_att.py"
cp bench/results/mimo-prefill/{direct,paired,guard}.py "$D"
(cd "$D" && python direct.py --round-start)
(cd "$D" && python direct.py --controls)
(cd "$D" && python guard.py)
git show 06d5c43:python/trio_engine/kernels/mimo_attention.py > "$D/original.py"
(cd "$D" && python paired.py --chain --moe-baseline baseline.py)
```
