# Single-row expert routing on B300

These are synthetic component measurements. The [worker timings](click.md)
used the default kernels in `ddae5c9`, before this routing change and the
[vector loads and ring updates](isolated.md).

| Median µs per replay | A | H | I | H to I paired savings |
| --- | ---: | ---: | ---: | ---: |
| One routed MLP | 215.81 | 96.56 | 83.52 | 13.06 |
| Five local layers | 1428.78 | 793.29 | 717.05 | 76.13 |

[All measured intervals](routing.csv). Ten intervals of 32 replays per
path, with rotating order. I was faster than H on all ten pairs for each
scope. Median absolute deviations of the paired savings were 0.16 µs and
0.30 µs respectively. Compilation and calibration occurred before timing.

The [preceding setup](isolated.md) was repeated on another B300. All
paths here use the combined window update. A uses the unfused expert
projections. H runs `4e51f63` and I changes only the operations after
top-k. In each case the native sigmoid, correction bias, top-k and the
order of the selected experts before normalization remain unchanged.
A CUDA capture check counted one routing call in the MLP graph and
five in the local segment. Outputs agreed with A byte for byte on all
eight forced groups, eight positions and all five persistent rings.

A separate test compared 4,096 single rows both eager and under CUDA
graph replay. Seed 1523 generated FP32 sigmoid scores and correction
biases. Cases included zeros, ties, ties after bias, BF16-rounded scores,
values around 1e-21 and 1e-38, and mixtures of 1 and half-ULP increments.
All expert indices and normalized FP32 weights matched the default
PyTorch 2.14.0+cu130 operations bit for bit in both modes.

For a short independent check under the same [environment](reproduce.md),
run the command below and check that the B300 test ran.

```sh
python -m pytest -q -rs tests/kernels/test_mimo_decode.py -k 'route or calibration'
```

The dispatch requires successful projection calibration and a separate
16-row routing check. A routing mismatch or compilation failure keeps
the original gather, normalization and sort. Other expert counts, top-k
widths, disabled normalization and additional routing scales retain
the original operations. The synthetic timings do not measure launch
costs for the entire model, click latency or grounding.
