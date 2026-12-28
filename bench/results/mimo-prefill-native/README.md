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
