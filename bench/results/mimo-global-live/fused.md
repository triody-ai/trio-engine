# Consume odd-width global scores in PV

This is a benchmark candidate with no B300 result. The production
dispatcher and the [A/B/C/D replay](growth.md) remain unchanged.

A uses #90. E keeps the same BF16 QK projection, causal mask, maximum and
ordered FP32 sum over 1,024 logical lanes. It writes two floats per row.
[PV](../../../scripts/mimo_global_fused_pv.py) scales and rounds raw scores
to BF16, computes the exponential and a rounded FP32 division, then rounds
to BF16 before each eight-product group. The implementation disables
flushing subnormals and masks the alignment gap again after division.
A zero score in that gap would otherwise become a positive probability.
NVRTC and Triton can still differ in rounding or compilation behavior.

In the last eight turns E replaces only Q = 512 with odd K. It leaves
even K, shorter tails including Q = 336, and decode on A.

| Final length | Visible K for E | Layer calls | Prefill Q × K share | Logical bytes avoided |
|---:|---|---:|---:|---:|
| 471859 | 470247 | 9 | 9.06% | 554.72 GB |
| 524288 | 520301, 521027, 521539, 522051, 523525, 524037 | 54 | 54.29% | 3695.20 GB |

Count two bytes per BF16 score access. A writes QK, reads for maximum,
sum and normalization, writes probabilities, then reads them for PV.
E removes the last write and read, taking 12 bytes to 8 per score plus
16 bytes per row to write and read statistics. Compute savings in logical
traffic as `64 × 9 × sum(Q × (4K − 16))` bytes. This excludes padding,
mask writes, caches, spills and all other tensors. At 7.7 TB/s the byte
difference corresponds to 72.04 and 479.90 ms across eight turns, or
69.34 and 461.90 ms at 8 TB/s. Actual HBM traffic and latency can differ.
The full score matrix stays resident.

## Reproduce

Use SM103, PyTorch 2.14.0+cu130, Triton 3.8 and CUDA 13 bindings.
The session command uses the [#88 checkout and synthetic weights](tails.md#repeat-the-comparison)
through the `git apply` step. It repeats the layer checks before loading
the model. Run it separately from other benchmarks.

```sh
PYTHONPATH=python python scripts/mimo_global_fused.py
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_fused.py --turn "$MODEL_DIR"
```

Both commands check the listed shapes plus Q = 160 with K = 32489 and
471849 on seeds 831 and 1729. The two Q = 160 cases are isolated controls.
Before timing each shape, compare every BF16 probability bit and PV output
against A on random scores and on zeros, infinities, NaNs and subnormals.
A separate check requires identical output with probability tracing off.
The diagnostic can hold three score-sized tensors, about 103 GB together,
before the timed run. Layer timing includes QK, normalization and PV.

After one warm-up per arm, report five alternating pairs using the same
[timing and peak conventions](growth.md#reproduce). The optional session
checks the exact replacement sequence, all 39 finite output distributions
and greedy IDs. A failed assertion invalidates the comparison.
