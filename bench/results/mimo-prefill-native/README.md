# Native MiMo multi-token prefill

## Starting trace

A synthetic 672-position preview arrived in two pieces, 512 and 160, in a
B300 trace with decode changes from 9712551. The multi-token expert path was
still the reference path in 41ea997. The 48-layer model used synthetic packed
weights and shuffled BF16 KV pages. CUDA events bracketed each MLP and
attention call. Wall time includes native step construction and sampling.

| End position | Prefill ms | MLP ms | Global attention ms | Following 10 decode steps ms |
|---:|---:|---:|---:|---:|
| 32,499 | 6704.57 | 6406.22 | 261.56 | 282.52 |
| 163,840 | 7280.87 | 6394.71 | 848.83 | 546.93 |

This single diagnostic identifies where to measure. It excludes media
encoding, arrival scheduling, transport and client command execution.

## Choice of projection

The reference looks up two FP32 values for each packed byte. It constructs
an int64 index tensor, expands scales and casts back to BF16 for each linear
operation. The candidate unpacks multiple active matrices directly into
reusable BF16 storage. It retains one linear call per expert with the same
number of routed rows. One gather groups the inputs. The reverse scatter
restores each token's ascending expert order for the eight FP32 additions.

In a B300 screen at seed 913 the [unpack batches](screen.csv) all matched
the reference. The first row includes compilation. At the final 512-row
sample, batches of four, eight and 32 consumed 192, 256 and 640 MiB of
peak additional tensor storage respectively. They took 11.64, 10.07 and
9.35 ms. Eight bounded the unpack scratch at 128 MiB, giving up 0.72 ms
to save 384 MiB. The 672-row case was a kernel-only probe above the
default scheduler limit. This screen starts with selected routes.

A separate grouped matrix multiplication from #80 with adjusted scale
decoding and ordered combination was faster. On the last 512-row screen
it disagreed on 2,271 of 2,097,152 BF16 values. A controlled sweep found
differences between batched and individual linear calls at widths of 4096
with one to eight, 16, 32 and 64 inputs per expert. The candidate keeps
the individual linear shapes. Neither alternative is enabled here.

## Reproduction

Use the MiMo-V2.6-Flash-RL model directory containing config.json on
an SM103 NVIDIA B300 with PyTorch 2.14.0+cu130. Only the configuration is
read. The benchmark creates its own random weights and KV pages.

```sh
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_prefill.py
PYTHONPATH=python python scripts/mimo_native_prefill_bench.py /path/to/MiMo-V2.6-Flash-RL
```

Each preview is a synthetic 512-row append followed by a 160-row tail.
The subsequent one-row decode uses a fixed input. The harness runs native
MiMo.step with all 48 layers and greedy sampling. It warms the candidate on
a short prefix, alternates the call order, and requires bitwise agreement
over all vocabulary logits after each append and decode. Peak GPU storage
is PyTorch's maximum allocated bytes, including weights and KV. The native
model is exercised directly without the scheduler, media encoders, model
checkpoint, or a network round trip.

## Paired 48-layer results

[Raw records](pairs.jsonl) from 81889fe cover the original and packed
paths in this branch alone. The device was a single B300 SXM6 AC with
PyTorch 2.14.0+cu130. Each length has four pairs. Seeds 831 and 1729
each ran both orders. Each time below sums the two synchronized
`MiMo.step` calls for 512 and 160 inputs. The following single-token
call checks that the updated KV remains usable. Its time is recorded
separately in the third entry of `ms`.

| End position | Original median ms (range) | Packed median ms (range) | Ratio |
|---:|---:|---:|---:|
| 32,499 | 6649.61 (6637.41 to 6698.21) | 1242.88 (1240.68 to 1246.90) | 5.35× |
| 163,840 | 7297.83 (7290.33 to 7308.34) | 1868.66 (1853.57 to 1925.15) | 3.91× |

All eight pairs matched bit for bit on all 3,661,824 logits across
the three calls. Both paths used about 220.19 GB and 263.63 GB peak
allocated memory at the two lengths. Attention consumes more time
as history grows. The expert change saves about 5.4 seconds at both
lengths. The table excludes any other draft's speedups.

A separate experiment replaced the expert projections with the grouped
prototype described above. It changed the greedy output on all six
checks for one seed across these lengths. Those outputs do not qualify
for the table.

## Direct grouped projection

The next experiment keeps the packed matrices in device memory and
converts one tile at a time in the projection. The gate and up projections
share each activation load. Down uses a 256-column tile. The experts keep
the reference order for the final FP32 mix.

The unsplit prototype failed because the K=4096 linear operation changes
its reduction order with the number of inputs assigned to an expert.
On the tested B300, counts 1 to 8, 16, 32 to 40, 49 to 56 and 64 matched
two equal K=2048 FP32 partial products followed by an FP32 sum. The other
counts through 512 matched one reduction. The down projection always
matched one reduction. These choices depend on the backend.

At bind, the direct path requires an SM103 B300, PyTorch 2.14.0+cu130,
CUDA 13.0, a PTX 9.2 assembler, aligned weights, compatible scale strides
and the tested math settings. A private generator makes synthetic inputs
for both projection widths. The check compares cuBLAS outputs for all
512 counts against the expected reductions. A mismatch keeps the earlier
packed path. The preflight took 27 ms with warm CUDA libraries and 665 ms
in a new process, each measured once. Peak allocated during that standalone
check was 75.76 MB. These timings exclude Triton compilation. Keep math
settings unchanged after binding.

Run the previous tests and the following paired benchmark on the same
model configuration. The benchmark asserts the direct path is active.

```sh
PYTHONPATH=python python scripts/mimo_native_prefill_bench.py /path/to/MiMo-V2.6-Flash-RL --repeats 3 --direct
```

[Direct versus packed samples](grouped.jsonl) use two seeds with three
pairs each per length. Both arms run on the same B300 within each pair.
Each seed runs packed first, direct first, then packed first. The first
two synchronized calls sum to the preview latency shown below. The third
call remains a single-token check. Separate launches can have different
clocks and warmup states, so compare only within each table.

| End position | Packed median ms (range) | Direct median ms (range) | Ratio |
|---:|---:|---:|---:|
| 32,499 | 1312.44 (1303.13 to 1354.64) | 339.70 (339.45 to 339.94) | 3.86× |
| 163,840 | 1934.46 (1931.82 to 1981.59) | 964.28 (964.12 to 964.37) | 2.01× |

All 5,492,736 logits matched bit for bit. A separate test used 64
512-row inputs with concentrated routing and unused experts. Every
per-expert count between one and 512 occurred. All 134,217,728 BF16
values matched. The check uses synthetic weights. Model quality on a
real checkpoint has not been measured.
