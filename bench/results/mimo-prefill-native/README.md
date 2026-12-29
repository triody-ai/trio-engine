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
PYTHONPATH=python python scripts/mimo_prefill_bench.py /path/to/MiMo-V2.6-Flash-RL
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
