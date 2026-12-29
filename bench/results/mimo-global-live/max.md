# Collect causal maxima while writing global QK

In the earlier synthetic 512 + 160 profile, normalization was the
largest single prefill operator at 90% and capacity. Those measurements
do not cover the [growing fixture](growth.md). The new experiment has
offline compiler and layout checks only.

A runs #90. F replaces the QK projection and the first scan in the
normalizer. Every tile of 128 keys writes one raw BF16 maximum per
query row. The maximum excludes future positions, padding and NaNs.
Raw scores retain NaNs. The next kernel masks the original scores and
reduces the tile maxima, then keeps A's ordered FP32 sum, probability
writeback and PV. This tests a different hypothesis from [E](fused.md),
which changes PV and skips the probability writeback. Production and
the earlier comparisons retain their dispatch.

| Last eight turns ending at | Eligible chunks | Q × K share | Extra peak for maxima | Logical traffic removed |
|---:|---:|---:|---:|---:|
| 471859 | 14 / 15 | 98.43% | 241.50 MB | 2965.86 GB |
| 524288 | 14 / 15 | 98.43% | 268.37 MB | 3297.26 GB |

Only the Q89 chunk retains the short fallback. The traffic model counts
12 bytes per score in A and 10 in F, plus four bytes per tile maximum
to write and read it. Sum `64 × 9 × Q × (2K − 4 ceil(K / 128))` over the
eligible chunks. The full score allocation remains. The estimate excludes
query packing, padding, mask writes, extra key reads, caches and the cost
of replacing the original GEMM. Actual HBM traffic and latency are unknown.

## Alignment and ordering

A and F both return a strided view. Before normalization, even padded
rows begin at `pitch − K`. For Q512 the only nonzero offsets here are
10 at K = 468598, 469110, 469622 and 12 at 522676. Odd padded rows
start at zero. All shorter eligible tails keep pitch K, including odd
strides. F uses 64-bit score offsets and masks the final row tile.

For Q512 with odd K, A expands every eight products with eight zeros.
F inserts those zeros in registers. Shorter odd tails originally call
einsum with 192 features. F assumes groups of eight for those tails
and sixteen for even K. Different GEMM choices can invalidate this
assumption. Two large opposing products and a moving unit probe test
group boundaries at every shape. The benchmark stops on the first
mismatch, before reporting any time for that shape.

## Verification

Offline, Triton 3.8.0 with ptxas 13.3 compiled the 28 eligible QK
argument sets for SM103a into five distinct binaries. The assembler
reported 124–128 registers per thread and no QK spills. NVRTC 13.0
compiled the normalization kernel for SM103. Compilation does not
establish numerical equivalence or a speedup.

Use B300, PyTorch 2.14.0+cu130, Triton 3.8.0 and CUDA 13 bindings.
Keep assertions enabled and TRIO_REFERENCE_KERNELS unset.

```sh
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_global_prefill.py
PYTHONPATH=python python scripts/mimo_global_max.py
```

The layer sweep checks raw BF16 scores, every masked tile maximum,
probability bits, zeros at future positions and PV output. It includes
cancellation, a NaN in the last key, then fresh random inputs. These
untimed checks hold two score tensors simultaneously. Timing includes
query packing, QK, normalization and PV. Seeds 831 and 1729 each use one
warm-up and five alternating pairs per shape. JSON records give CUDA
milliseconds and incremental peak allocated bytes.

For the native session, assemble [the #88 checkout](tails.md#repeat-the-comparison)
through the `git apply` step. This command repeats the layer checks
before loading synthetic weights.

```sh
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_max.py --turn "$MODEL_DIR"
```

The session requires the ordered 126 F calls in place of 126 A
normalizations. Both arms must run the original odd-width PV on the
same 9 or 54 full-chunk calls. All 39 finite logits vectors and greedy
IDs must match. Session timing uses synchronized wall milliseconds and
absolute peak allocation, as in [the four-arm replay](growth.md#reproduce).

## H, recompute scores for all three consumers

The [ordered kernels](../../../scripts/mimo_global_ordered.py) use three QK
passes. They compute a maximum, sum exponentials with that fixed maximum,
then regenerate and round probabilities inside PV. No score or probability
matrix crosses kernel boundaries. This increases dot products and KV reads.
The output pass has a long serial loop and the register count can limit
occupancy. H is a separate experiment. It never calls F, E or G.

Each statistics program owns 128 rows and 32 logical lanes per row.
The rows share the alignment of the original unpadded score row. Each
lane visits its optional scalar prefix, then groups of four values in
two pairs every 4,096 columns, then up to four scalar tail values. Two
32-way reductions use distances 16, 8, 4, 2, 1. Reordering those sums or
updating the maximum during summation can change BF16 probabilities.
The PV pass inserts a gap after the leading partial tile and extends
the loop to a multiple of 64. Even K divisible by eight but not sixteen
and unaligned short chunks still depend on matching cuBLAS grouping.

At Q512, H holds 32 partials and two FP32 values per row, 4,456,448 bytes
across all heads. The largest A score tensor in the full growth fixture
takes 34,343,485,440 bytes. These counts exclude input packing, outputs
and other model allocations. Offline Triton 3.8 and ptxas 13.3 compiled
28 shapes for SM103a without spills. The odd-width sum uses 248 registers
per thread. GPU correctness and performance remain unverified.

Use the same environment as F. First run the standalone comparison.
Only use the session command after assembling the native checkout above.

```sh
PYTHONPATH=python python scripts/mimo_global_max.py --ordered
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_max.py --ordered --turn "$MODEL_DIR"
```

Each layer compares FP32 statistics, BF16 probabilities and the output
against A, including the specialization without diagnostic loads. H reads
A's probability matrix for the diagnostic and reports counts per output
block. It does not allocate another score matrix. The stress gate covers
a late NaN, cancellation, and a BF16 subnormal. A mismatch stops timing.

For K ≥ 36,864, head 32 at query zero tests rounding in the denominator.
Its first 35 values on logical lane zero span nine 4,096-key tiles. The
first two products make a small difference possible between adding a
rounded exponential and fusing its final multiplication with the addition.
Three more keys put the reciprocal close to a BF16 midpoint. The maximum
score is zero at key 2,048. The probe uses the normal A/H comparisons,
including the probability check, and leaves the timed inputs unchanged.

A CPU simulation using `exp2f` produced denominator bits `0x3f804021`
with fused addition and `0x3f804020` with separate rounding. The BF16
probabilities differed by one representable step. A one-ULP perturbation
of the exponential can remove that difference. The GPU uses MUFU.EX2,
so the test takes A as its reference and requires no particular CPU
bit pattern. Run the smaller B300 case with
`pytest tests/kernels/test_mimo_global_prefill.py -k 'ordered_recompute and 40961'`.

The session checks native MiMo with compact KV, all 126 replacements,
the nine Q89 bypasses and the 39 distributions and greedy choices. Seeds,
timing and peak conventions match F above. The session runs after the
standalone diagnostics release their tensors.

### Compare the same prefix without extra tokens

The default fixtures add 235 or 1,418 positions in turn two. The first
addition flips K parity. Among the last seven Q512 chunks at turn 657,
one has odd K with padding and six have odd K without it. H pairs every
eight products with eight zeros for odd K. Changing the amount of padding
can therefore change arithmetic independently of context length.

Use `--ordered --unpadded END` to select one of four cuts of a single
synthetic engine workload. Only the final eight turns run on the model.
This benchmark does not exercise a live client, enforce a session
rotation policy or measure API capacity.

| END | Turns | Total prefill chunks | Q89 fallback K in final eight | Boundary |
| ---: | ---: | ---: | ---: | --- |
| 471624 | 657 | 1240 | 469476 | Last turn below 90% of 524288 |
| 471916 | 658 | 1241 | 469476 | First turn above 90% |
| 521596 | 728 | 1372 | 520722 | Last turn before the scripted reserve no longer fits |
| 522870 | 729 | 1375 | 520722 | Reduce the last cap from 2048 to 1420 at K522868 |

The last cap is fixture metadata. The script still samples twice on
turn 729. Each cut consumes eight pending EOS inputs across 15 prefill
chunks. The last chunk of each turn and the 31 single-token steps yield
39 sampled distributions. The final EOS remains pending. Q294 K517761
at turn 723 has just one key before the PV gap. The defaults miss this
case. JSON timing rows identify the fixture, baseline A, last turn and
cap, and distinguish scripted session sampling from layers without sampling.

```sh
PYTHONPATH=python python scripts/mimo_global_growth.py --shapes 522870
PYTHONPATH=python python scripts/mimo_global_max.py --ordered --unpadded 522870
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_max.py --ordered --unpadded 522870 --turn "$MODEL_DIR"
```

### A/K comparison on odd widths

`--k8` selects K instead of H. It uses [native eight-product BF16
instructions](../../../scripts/mimo_global_k8.cu) for the two statistics
passes. Each of four warps shares a key fragment across two groups of
16 query rows. Only 4,096-key tiles entirely visible to the first query
skip masking. H's final reductions and output pass run unchanged.

The layer test compares K directly with A on the odd widths, including
the rounding probe above. The eight-turn test retains A on even widths
and the short fallback on Q89. It checks the ordered sequence of (Q, K)
pairs against the actual requests after each arm. Each fixture currently
yields seven odd chunks across nine global layers and 39 sampled
distributions. The K timing covers the whole mixed session.

NVRTC 13.0.88 compiled the two kernels offline for SM103 with 255 and
254 registers per thread and no local loads or stores. They still read
the keys twice before the final QK and PV pass. GPU equivalence, occupancy
and elapsed time remain unverified. The flag uses the existing NVRTC and
Triton dependencies and does not change production dispatch.

Use the same environment as H. Omit `--unpadded` for both original
fixtures or select one endpoint from the table above.

```sh
PYTHONPATH=python python scripts/mimo_global_max.py --k8
PYTHONPATH=python python scripts/mimo_global_max.py --k8 --unpadded 522870
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_max.py --k8 --unpadded 522870 --turn "$MODEL_DIR"
```

### Pack odd queries once in the output pass

`--k8=pack` runs A, K and P. P uses K's statistics and moves the three
query permutations ahead of the loop over 32-key tiles. The key layout,
causal mask, probability rounding and PV order stay fixed. The benchmark
checks the compiled Triton specialization on each K and P launch. It
compares both with A on the same stress inputs, random inputs and scripted
session. Each seed uses one warmup per arm and all six orders for timing.
Compare P with K to isolate packing, then P with A for the full effect.
Bare `--k8` still runs five paired repetitions of A and K.

Offline SM103 compilation reduced registers per thread from 182 to 97
in the timed odd output kernel and from 250 to 199 in the probability
check. Dynamic shared memory per block rose from 16,392 to 114,696 bytes.
B300 timing and numerical equivalence remain unverified. This comparison
covers odd key counts above 32,000 in the fixtures, with no production
dispatch change.

```sh
PYTHONPATH=python python scripts/mimo_global_max.py --k8=pack
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_max.py --k8=pack --unpadded 522870 --turn "$MODEL_DIR"
```
