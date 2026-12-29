# Eight consecutive turns with a resident MiMo prefix

[Run 54](tails.md) measured single layers on shifted and page-reuse
shapes. None of its six measured tail lengths occurs in the continuous
growth fixture. Keep the 47–56% savings local to that single-layer screen.
The following experiment has no B300 results yet.

## Fixture

The [numeric generator](../../../scripts/mimo_global_growth.py) matches
the chunk counts, K values, pending positions and sample counts issued by
the native scheduler on two synthetic growth runs derived from #85.
It contains lengths and control values only. It uses synthetic token IDs
in place of media and user content. The GPU comparison starts with resident
synthetic history and replays the last eight turns without resetting KV
between them. It does not run the preceding turns on the model.

| Final length | Turns generated | Prefill chunks | Single-token appends | Extra tails eligible for alignment |
|---:|---:|---:|---:|---:|
| 471,859 | 657 | 1,241 | 2,543 | 522 |
| 524,288 | 729 | 1,378 | 2,822 | 476 |

A tail is eligible here when 128 ≤ Q ≤ 512, Q differs from 160 and 512,
K ≥ 32,000 and K is not divisible by eight. At capacity the 476 tails
represent 27.55% of the sum of Q × K over prefill, not a latency fraction.
Turn one adds 4,714 positions. Turn two includes 235 or 1,418 extra
positions to reach the target. The eight-turn period advances by 5,694.

| Tail Q | Prior 512 chunks | K at 90% | K at capacity | Outputs |
|---:|---:|---:|---:|---:|
| 291 | 0 | 466455 | 518884 | 2 |
| 294 | 0 | 466750 | 519179 | 2 |
| 302 | 0 | 467053 | 519482 | 2 |
| 305 | 0 | 467359 | 519788 | 2 |
| 213 | 1 | 468085 | 520514 | 2 |
| 89 | 3 | 469711 | 522140 | 25 |
| 336 | 1 | 470583 | 523012 | 2 |
| 249 | 2 | 471857 | 524286 | 2 |

Only the last prefill chunk samples. Append one or 24 synthetic body
tokens, sampling at each step. Force EOS 151645 as the last output of
each turn. It remains pending and occupies the first input position of
the next turn. At capacity the 46 calls cover positions [518593, 524287).
The 39 output distributions include eight EOS decisions. Random model
choices are compared but do not set the sequence length.

## Four benchmark arms

* A runs #90 unchanged.
* B adds [the uncut aligned tails](tails.md). Q = 89 retains the #88
  bounded path. Each eight-turn sequence has 63 eligible tail layer calls.
* C adds two groups of eight query heads per KV head for Q = 512 only.
  This uses the row order, pitch and 128-row odd-PV tiles from run 52.
  The current launcher supplies the temporary PV output and the unmasked
  specialization. Earlier run 52 results do not cover these inputs.
* D starts from B and splits Q = 512 by time into 288 + 224. It uses
  64-row odd-PV tiles. Each subproblem keeps all K columns. Before
  normalization, first-tile row i writes negative infinity to 224 columns
  starting at physical column `lead + K - 511 + i`. This adds 8,257,536
  BF16 bytes per layer. The kernel hides the remaining 287 − i columns.
  The second tile already ends at K. Both tile lengths are multiples of
  four, preserving the logical FP32 reduction lane for each row.

Each split reuses one score buffer and prepares K and V once. Neither
changes production routing. Different GEMM shapes can still change
rounding. CPU mask, addressing and synthetic arithmetic checks cannot
establish SM103 bitwise equality.

## Reproduce

From the checkout, emit the complete numeric trajectories without a GPU.

```sh
PYTHONPATH=python python scripts/mimo_global_growth.py --shapes 471859
PYTHONPATH=python python scripts/mimo_global_growth.py --shapes 524288
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_global_prefill.py
PYTHONPATH=python:scripts python bench/results/mimo-global-live/growth_meta.py
```

The [operator storage estimates](growth-meta.csv) use PyTorch 2.15.0 meta
tensors. Count each live storage once, including QKV, the causal mask and
the gathered KV. Model normalization as in-place and odd PV by its output
allocation. This excludes arena, other layers, addressing, CUDA workspaces,
allocator reserves and fragmentation. Decimal GB are estimated peaks across
the 15 prefill chunks of each fixture.

| Final length | A and B | C | D | Largest C and D chunk |
|---:|---:|---:|---:|---|
| 471,859 | 33.772 | 23.089 | 23.089 | Q336 K470583 |
| 524,288 | 37.627 | 24.830 | 24.830 | Q336 K523012 |

At capacity C and D reduce the largest Q512 peak to 20.447 and 22.600 GB.
Their common Q336 tail now dominates. These estimates do not establish
that a particular arena reservation fits.

For GPU checks use SM103, PyTorch 2.14.0+cu130, Triton and CUDA bindings.
First run individual layers. For the session comparison use the same
`tmp` checkout and `MODEL_DIR` from [the #88 setup](tails.md#repeat-the-comparison).
The setup commands through `git apply` are sufficient.

```sh
PYTHONPATH=python python scripts/mimo_global_growth.py
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_growth.py --turn "$MODEL_DIR"
```

Both entry points use seeds 831 and 1729, exclude one warm-up per arm,
rotate order for five repetitions and print individual milliseconds and
peak allocated bytes. Layer timing uses CUDA events with preallocated
inputs and incremental peaks. It compares A/B on eligible tails and
A/C/D on full chunks, including a separate last-key NaN mask check.
Session timing uses synchronized wall time, absolute peaks and all four
arms. Each replay restores local rings and overwrites the same global
suffix before reading it. It requires 126 successful normalizations for
A/B or 189 for C/D, nine short fallback calls and byte-identical finite
logits plus matching greedy IDs at all 39 positions. The benchmark excludes
checkpoint accuracy, media encoding, client operations and scheduling.

[A separate A/E benchmark](fused.md) tests reading odd-width scores
directly in PV. It leaves the four comparisons above unchanged.

[The A/F benchmark](max.md) instead takes causal block maxima during
QK and keeps the existing probability writes and PV.
