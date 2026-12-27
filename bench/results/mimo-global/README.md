# MiMo global prefill on one B300

This first pass records commit `493c3fc`. The [second pass](second-pass.md) improves page access. The [third pass](third-pass.md) schedules longer prefills and includes the latest profiles and replay commands.

## Scope

The native attention module in commit `5205b37` came from the local MiMo development checkout at base `8c3710f`. The target branch lacks the native model executor. This benchmark calls the operator directly, with no model weights or service. Each time includes the entire attention call, including split reduction when enabled.

On 2026-12-27 we ran PyTorch 2.14.0+cu130 and Triton 3.8.0 on one NVIDIA B300 SXM6 AC with 148 SMs. Each query has 64 heads grouped over four KV heads, with 192 channels for keys and 128 for values. Inputs and outputs use BF16. The query comes from a fused QKV layout. Shuffled pages hold 32 positions each. Layer views use the full 111,360-element stride between positions and a nonzero offset. The benchmark populates one layer with synthetic values.

## Results

The table shows the median of 17 warm CUDA-event samples on each side, alternating order. Times exclude JIT compilation, input generation, reference checks, and a separate profiler pass. [Raw measurements](samples.jsonl) include all samples and both seeds.

| Seed | Context | Queries | Baseline (ms) | Optimized (ms) | Speedup | Maximum relative L2 per sampled head |
|---:|---:|---:|---:|---:|---:|---:|
| 91 | 4,291 | 672 | 0.446 | 0.284 | 1.57× | 0.281% |
| 91 | 49,152 | 928 | 6.202 | 2.561 | 2.42× | 0.269% |
| 91 | 163,840 | 928 | 20.593 | 7.939 | 2.59× | 0.275% |
| 91 | 180,177 | 957 | 22.648 | 8.743 | 2.59× | 0.268% |
| 1729 | 4,291 | 672 | 0.446 | 0.283 | 1.58× | 0.284% |
| 1729 | 49,152 | 928 | 6.196 | 2.553 | 2.43× | 0.268% |
| 1729 | 163,840 | 928 | 20.585 | 7.930 | 2.60× | 0.297% |
| 1729 | 180,177 | 957 | 22.631 | 8.728 | 2.59× | 0.280% |

The reference evaluates the first, middle, and last query in FP32. The test suite checks every query and every head on its smaller cases. Both checks use a 2% relative L2 cutoff with a 1e-8 norm floor.

At 928 queries and length 163,840, seed 91, baseline samples ranged from 20.581 to 20.619 ms. Optimized samples ranged from 7.864 to 7.956 ms. The CUDA profiler measured 20.409 ms for the original kernel. The optimized path took 7.868 ms across all kernels (7,839.74 µs attention, 1.86 µs row indices, 25.92 µs reduction). PyTorch reported 116.91 MiB of extra peak allocation excluding the output.

## Why the kernel changed

- A separate diagnostic with 928 queries at length 163,840 took 20.558 ms with interleaved pages, 20.544 ms with compact shuffled pages, and 20.543 ms with compact ordered pages. All outputs matched bitwise. Repacking alone showed no gain in this test. The compact timings exclude the copy.
- In a seven-sample ablation, the original took 20.554 ms. Removing masking on fully visible prefix tiles took 15.847 ms. Folding the scale into base-two exponentiation took 15.906 ms. Together these changes took 10.711 ms. The online maximum stays in dot-product units until the partial log normalizer is written. Scaling the log normalizer preserves the merge contract.
- On 148 SMs, 888 queries fill 444 blocks. Moving to 896 queries launches 448 blocks and requires a fourth wave at one resident block per SM. Baseline time rose from 15.52 to 20.58 ms. The original 128 by 128 tile used 214,576 bytes of shared memory per block. Splitting the keys reduces the length of the final wave. Interleaving those splits reduced 8.260 ms to 7.892 ms in a separate 11-sample comparison. The 128 by 128 tile with eight warps and three stages won the tile sweep.
- For one BF16 sequence without a sink, the Blackwell path splits the keys four ways when the query count is between 256 and 1,024 and the page table covers at least 32,768 positions. At 16,384 positions and 257 queries, four splits cost 0.365 ms versus 0.332 ms for one. The capacity check avoids synchronizing lengths to the host. An overprovisioned page table can still trigger four splits at shorter lengths. Partial values and log normalizers use FP32. At length 163,840, a separate boundary check measured 129 MiB plus a 4 KiB row index at 1,024 queries, then zero scratch at 1,025 queries.
- Each head has 151,613,392 visible query-key pairs in the main case. The two dense products take 6,210,084,536,320 FLOPs. [NVIDIA's HGX B300 specification](https://www.nvidia.com/en-gb/data-center/hgx/) lists 36 sparse BF16 PFLOP/s for eight GPUs. Halving that rate for dense work gives 2.25 PFLOP/s per GPU. Even sustaining that peak with free softmax and memory movement would take 2.760 ms. That limits dense BF16 speedup to 7.46× over the measured baseline or 2.88× over the optimized kernel. The requested 1,000-fold speedup exceeds that arithmetic bound.

## Reproduce

Use a CUDA installation with enough free memory for the largest interleaved input, about 38 GiB plus scratch and runtime allocations. The optional `--compact` mode changes the layout for smaller devices. Make the baseline file from the first commit of this change.

```sh
export PYTHONPATH=python
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > /tmp/mimo_baseline.py
python -m pytest -q tests/kernels/test_mimo_global.py
python scripts/mimo_global_bench.py --baseline /tmp/mimo_baseline.py --runs 17 --profile
python scripts/mimo_global_bench.py --baseline /tmp/mimo_baseline.py --runs 17 --seed 1729
```
