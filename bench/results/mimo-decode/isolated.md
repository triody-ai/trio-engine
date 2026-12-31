# Packed expert loads and sliding window updates

The [full model click timings](click.md) correspond to the default kernels
in `ddae5c9`, including 11.84 ms per step. A follow-up full model run ended
during loading. These later numbers measure **synthetic components only**.
They do not give a new click latency, task score or throughput.

| Median µs per graph replay | A | G | S | H |
| --- | ---: | ---: | ---: | ---: |
| One routed MLP | 215.10 | 113.74 | 99.30 | same as S |
| Five local layers together | 1479.18 | 911.52 | 838.27 | 792.53 |

[CUDA event timings in execution order](isolated.csv) on B300,
PyTorch 2.14.0+cu130, CUDA 13, Triton 3.8.0. A uses the original unpack
and native GEMVs inside the same captured segment. G uses the fused
projections from `ddae5c9`. S loads 128 bits at a time and exchanges
words within each group of four lanes. H also writes the current KV row
while gathering 127 earlier rows. Each change won all ten comparisons
in its column, with 32 replays per interval. Median paired savings
of G to S and S to H were 73.24 and 45.64 µs per five-layer graph.

## Workload and checks

Use the [B300 environment and kernel tests](reproduce.md). For the two
isolated checks alone no RL weights, tokenizer or screen trace are needed.

```sh
python -m pytest -q -rs tests/kernels/test_mimo_decode.py -k 'fused_projects or append_window'
```

- The synthetic probe used seed 310 for one packed bank of 256 experts,
  13,369,344 bytes apart. Each of the three projections used 4,194,304
  random weight bytes and 262,144 scale bytes from 116 through 120.
  All 47 binding entries pointed to that one bank. Both fused versions
  passed the production calibration. The test reused weights across
  layers, which can change cache behavior.
- Call the native `_mlp` with eight distinct BF16 inputs of width 4,096.
  Add 2 to the eight gate correction biases starting at 0, 248, 16, 224,
  72, 192, 120 and 128 in turn. This selects 64 distinct experts while
  exercising the real sigmoid, top-k, normalization and mixing. Eager
  and captured outputs were finite and byte-identical to A in every case.
- Clear the biases. Capture five local blocks with distinct attention and
  gate weights in one `_WindowGraphs` run. At positions 127, 128, 129, 130,
  4,618, 4,619, 63,138 and 63,139, restore all input rings before comparing
  each arm. Outputs and all five rings matched A byte for byte. The
  positions exercise indexing with synthetic history. Timing includes
  staging the new input, angles and indices. Rings stay inside the graph
  across timed steps. Final rings matched after 320 replays per arm.
- Separately, seed 188 covered 129 writes including the 127 to 0 wrap.
  Alternate ordered and shuffled prior rows, excluding the write slot.
  For every step all BF16 bits matched for both the 128 × 2,560 result
  and the persistent ring. Across six alternating pairs of 128 replays,
  median time fell from 8.22 to 2.52 µs. This isolates the ring operation
  and excludes staging. Do not add these savings to the segment timings.
