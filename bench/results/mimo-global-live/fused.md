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

## Compare 32 and 64 keys per PV tile

```sh
PYTHONPATH=python python scripts/mimo_global_fused.py --bk32
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_fused.py --bk32 --turn "$MODEL_DIR"
```

For Q512 this adds arm G to A and E, keeping the same inputs, 128 rows,
four warps, three pipeline stages and eight-product groups. Only G uses
32 keys per tile. Q160 retains A/E. The separate [QK experiment](max.md)
never runs in these commands. Each arm warms up once, then runs five
times in rotating order. The seven fixture widths plus 32001, 32031,
32033 and 524287 receive the full probability and output checks.
The stress run also includes signed zero and a cancelling pair of V
values on uniform attention. The session requires G and E to replace
the same ordered 9 or 54 calls and match A on all 39 distributions.

The first gap starts at K mod 32 and ends at the next multiple of eight.
A 32-key boundary can coincide with the end of this gap. Stopping G at
the next 32-key boundary would drop four all-zero groups whenever
K mod 64 is below 32, including K = 521027. G therefore rounds the loop
limit to a multiple of 64, keeping masks based on the logical K.

Offline compilation with Triton 3.8.0 and ptxas 13.3 for SM103a produced
the following assembler reports across the 11 Q512 widths. The timed
specializations disable the trace. Tracing changes register pressure.

| PV specialization | Registers/thread | Shared bytes | Spill stores / loads (bytes) |
|---|---:|---:|---:|
| E | 255 | 114704 | 84 / 84 |
| G | 168 | 57360 | 0 / 0 |
| E with trace | 255 | 114704 | 2416 / 3012 |
| G with trace | 255 | 57360 | 408 / 420 |

The untraced E kernel's machine instructions matched the earlier build
byte for byte. The smaller tile increases loop iterations, so the spill
reduction alone does not establish a speedup. The GPU numerical and
timing comparisons remain pending.
