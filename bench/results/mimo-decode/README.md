# Native single-token MiMo decode on B300

This is a single-device `trio_engine.models.mimo_native.MiMo.step` comparison against the arithmetic and dispatch in `41ea997`. It measures the in-tree reference executor. The separate archived graph worker is not in this branch. Neither its historical timings nor any hosted API latencies are the denominator.

## Reproduce

Use a B300, PyTorch 2.14.0+cu130, and the [MiMo-V2.6-Flash-RL config](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/config.json). From an installed checkout, with the reference override unset, run

```sh
python -m pytest -q tests/kernels/test_mimo_decode.py
python scripts/mimo_decode_router.py
python scripts/mimo_decode_bench.py /path/to/config-directory --repeats 4
```

The benchmark builds all 48 layers, with independent packed weights for 256 experts in each of the 47 sparse layers. It uses the native weight manifest and `Run.tensor` layout. The seed is 831. Weights and shuffled BF16 KV pages are synthetic. Model and KV allocations together were 209,432,086,528 bytes. It calls the native stepper with greedy sampling and one token per request. It omits checkpoint loading, encoder, prefill, scheduler, transport and action execution. The Modal runner imported the native decoder, arena, batch, sampler and kernel modules directly, without the server or Rust scheduler.

Input IDs are teacher-forced visible DSL from two synthetic office scenarios. C1 turn 2 is move and click. SF1 turn 3 writes one progress note before a move and click. The hosted input counts (6,546 and 6,659) set the synthetic KV lengths. They do not establish the actual Trio tokenization of those prompts. Two longer stress histories use the same ten-token click. This isolates the compute path. It does not establish task performance, TTFT or service FPS.

## Measurements

At each history length the script checks finite, byte-identical full logits at every position, then times four sequence repeats per arm in alternating order. Each step includes batch construction, KV writes, all layers, the LM head, sampling and the return of the token to the CPU. Every sampled token must match the reference. Step medians pool all steps per arm, while sequence medians are taken over the four sums. The latter preserve the impact of alternating slow and fast positions.

The first [eager trial](eager.jsonl) measured experts and then KV gathering. The 10-step long-history median went from 1,892.89 to 729.38 to 665.16 ms. The gather barely moved the short workloads. A separate paired trial measures graph replay on top.

[Final paired trial](samples.jsonl). All values in ms except the last column.

| Initial KV | Steps | Reference per step | Experts | + Gather | + Graph | Reference sequence | Final sequence | Sequence speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,546 | 10 | 115.80 | 27.49 | 27.54 | 16.75 | 1,156.43 | 167.09 | 6.92× |
| 6,659 | 40 | 115.86 | 27.58 | 27.65 | 16.83 | 4,627.79 | 669.78 | 6.91× |
| 32,499 | 10 | 121.41 | 28.09 | 27.96 | 20.55 | 1,211.87 | 203.90 | 5.94× |
| 163,840 | 10 | 163.35 | 65.72 | 54.07 | 53.54 | 1,623.27 | 525.09 | 3.09× |

The final run matched 47 layer outputs and every one of the 152,576 logits at each of 70 positions byte for byte. All 1,120 timed step outputs matched. The two B300 allocations had different eager times. Ratios use controls on the same allocation. The long-history step distribution is bimodal, around 28.6 and 78.2 ms after optimization, so the step median alone is a poor latency predictor.

Graph capture took 87.8 ms **after** warmup. This excludes JIT and checkpoint loading. The reported allocator reserve delta was −48 MiB because cached allocations were released. It cannot measure graph footprint. One 64 MiB workspace is reused across projections in a shared graph pool, with extra graph metadata and library workspaces. The 47 captures belong to one binding and replay in layer order, consuming each output immediately on the same worker stream. Do not run the same bound stepper concurrently.

## Decisions and limits

- A separate CUDA graph replay of the 47 FP32 gate chains took 0.927 ms. In the initial eager diagnostic at 6,546 positions a step took 146.80 ms, and bypassing the sparse MLPs left 22.55 ms. The bypass is a diagnostic that changes the computation. It is excluded from speedup calculations.
- Keep top-k routing unchanged, sort selected experts on device and combine in ascending order. A two-expert gate/up GEMV and four-expert down batch preserved reference results. Wider batching changed BF16 values and was rejected. The fixed scratch size is 64 MiB. The scale test exhausts all 256 packed byte codes against all 256 scale codes, including the subnormal scale at code zero.
- At 163,841 positions, nine strided PV operations accounted for 58.05 ms in an intermediate CUDA trace. A single isolated PV took 6.35 ms at that length but 0.19 ms at 163,848. Faster regrouping changed outputs. The gather instead preserves row contents, improving a standalone shuffled global KV read from 1.417 to 0.135 ms per layer at 163,841.
- The active weights in this representation total 15.843 GB per token, including 8.965 GB of attention projections and 5.027 GB of packed experts and scales. Reading these and the visible KV once, with no workspace traffic and an assumed 8 TB/s, gives an optimistic 2.00 ms at 6,546 and 2.46 ms at 163,840. At this batch size and representation even the optimistic bandwidth estimate falls well short of 1,000× over eager. It is not a measured lower bound on other architectures.
- The prefill work in #80 adds separate kernels. Do not multiply gains across the two stages. A future change to expert packing must revalidate the storage views. Irregular strides fall back to the eager path. The optimized path requires SM103, BF16, the release MXFP4 dimensions and a single input row. `TRIO_REFERENCE_KERNELS=1` disables it. Other torch, Triton and cuBLAS versions need independent numerical checks before deployment.

## Odd-length global PV

This follow-up addresses the slow parity in the previous profile. The measured SM103 batched GEMM took the SIMT path for a single query and odd K. Its output depends on the order of FP32 additions. At K = 524,287, extending K by one zero changed 1,457 of 8,192 BF16 values in one isolated test. Extending only the physical stride of the probabilities preserved the output but took 20.55 ms instead of 20.44 ms.

A probe placed two opposite large values and a unit value at different positions. Whether the unit survived cancellation revealed separate 256-position segments for long contexts, restarting at the ceiling of K/2. At shorter lengths, 128-position segments restart every ceiling of K/4. The kernel reproduces that order within each segment and adds the partials in order within each half. Four adjacent queries share one tile of V. At 524,287 positions the partials occupy 64 MiB. The expert graphs are unchanged.

Run `python scripts/mimo_decode_bench.py . --pv-only` on a B300 with PyTorch 2.14.0+cu130 and its default cuBLAS settings. [Raw measurements](pv.jsonl) give reference and candidate CUDA event times in ms, excluding warmup and input generation. The 28 lengths include 65,533 and 524,289 as direct probes outside the enabled range. All 688,128 BF16 values matched across three seeds, using normalized probabilities, signed weights with cancellation, and random signed weights. Other cuBLAS implementations may choose different reductions.

| K | Reference median [range] ms | Four-query median [range] ms | Speedup |
|---:|---:|---:|---:|
| 65,535 | 2.422 [2.349, 2.468] | 0.172 [0.168, 0.188] | 14.11× |
| 163,841 | 6.425 [6.416, 6.467] | 0.361 [0.358, 0.363] | 17.79× |
| 471,859 | 18.484 [18.478, 18.500] | 0.914 [0.906, 0.921] | 20.22× |
| 524,287 | 20.645 [20.633, 20.665] | 1.009 [0.993, 1.011] | 20.46× |

These five alternating pairs per length measure only the multiplication of probabilities by V in one layer. At 524,288 positions the last ten decode steps hit the odd path 45 times across nine global layers. Dispatch is limited to odd K in 16,385–32,767 or 65,535–524,287. The short variant matched three seeds at all six odd positions from 32,489 through 32,499. It failed at 40,959, so the gap between the ranges retains the original contraction. Nondefault workspace settings and deterministic execution also bypass the change.

## Even lengths between eight-position boundaries

At K mod 8 of 2, 4 or 6 the reference uses a different reduction. In cancellation tests, adding zeros solely at the beginning or end could change the result. Instead, insert zeros after the first K mod 64 positions so each later tile retains its original inputs. A Triton copy repacks the 512 value elements per position, then the batched matrix multiplication runs on an aligned length. The K positions in the model, the cache, and all softmax inputs are unchanged.

At revision `e449d46`, the same `--pv-only` command covers [183 even-length cases](pv-even.jsonl) across four seeds, including two cancellation probes. All 1,499,136 outputs matched the original BF16 bits. Events include temporary allocation on the warm allocator, probability and V packing, and multiplication. The first measurement follows one call per arm, with five pairs in alternating order.

| K | Reference median ms | Including packing ms | Speedup |
|---:|---:|---:|---:|
| 32,490 | 0.259 | 0.139 | 1.86× |
| 65,534 | 0.479 | 0.187 | 2.57× |
| 163,838 | 1.130 | 0.343 | 3.29× |
| 471,854 | 3.206 | 0.895 | 3.58× |
| 524,282 | 3.522 | 0.990 | 3.56× |
| 524,286 | 3.526 | 1.037 | 3.40× |

The enabled even ranges are 32,490–32,766 and 65,534–524,286, excluding multiples of eight. Before fusing the page read, at 524,286, packing added 512 MiB of V and 64 MiB of probabilities. The checkpoint-config benchmark has separate `graph`, `odd_pv`, and `both_pv` arms so the incremental gains can be checked independently. These measurements concern one layer, not a complete request.

## Projecting directly from pages

The final path contracts each 32-row tile of keys directly from the paged cache. In the same pass it writes V in its final layout, including the zero gap for even K. This replaces the previous full KV staging buffer and the separate V repack. At odd K, each group of eight products is followed by eight zeros in registers to reproduce the reference accumulation. Omitting those zeros changed 1,080 of 33,554,368 BF16 scores at K=524,287 in a random test. Multiples of eight still use the original gather and attention.

[Raw B300 records](paged-qk.jsonl) include 29 lengths under both random and cancellation inputs. Every QK score and staged V element matched. The last 36 records compare the new path to the previous odd and even PV kernels, holding the other native changes fixed. These are medians of three alternating pairs with seeded synthetic weights, resident compact KV, 512 and 160 prefill tokens and ten decode steps. The old benchmark above remains a separate control. The current `--pv-only` command starts with V in the final layout. The `odd_pv` and `both_pv` benchmark arms include direct page projection for their enabled lengths.

| Final K | Ten steps before / after (ms) | Full turn before / after (ms) |
|---:|---:|---:|
| 32,499 | 166.96 / 163.42 | 347.34 / 343.82 |
| 163,840 | 215.34 / 200.81 | 524.92 / 510.23 |
| 471,859 | 348.52 / 301.64 | 1,234.73 / 1,188.04 |
| 524,288 | 364.35 / 318.13 | 1,100.52 / 1,053.92 |

All 21,970,944 logits matched bitwise and 144 of 144 greedy decisions agreed. The measurements exclude image encoding, networking, orchestration and external actions. At K=524,287 a single projection requires at least 1.34 GB of KV reads, 0.54 GB of V writes and 0.067 GB of score writes. At 8 TB/s that is about 0.243 ms assuming no redundant traffic, compared with a measured median of 0.351 ms. This estimate concerns projection only.
