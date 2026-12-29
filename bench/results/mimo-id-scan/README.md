# Time to prepare one more image on the CPU

Measure from entry to `NativeExecutor._open` to `turn.first_step`. This includes validation, projection, comparison with the resident prefix, and preparation of the media slice. An empty CPU tensor stands in for the vision encoder. No scheduler or model steps run. These numbers do not measure GPU time or time to first token.

## Measurement

The five inputs reproduce the last preview of each growth tier from #103, with 75 text IDs, one image placeholder expanding to 672 positions, and one pending output token. Each retained prefix includes all preceding attachments and the last sampled ID. The test uses the recorded packet layout and reconstructs prior replies from the recorded move/click coordinates and EOS. It checks all lengths, cache hits, a single 672-position encode and a 747-position injection.

The table shows milliseconds on an Apple M2 with CPython 3.12.9, PyTorch 2.15.0 and a release PyO3 build. Each cell lists the median of nine runs after one warmup. Execution order rotated among the base (`fed8c51`), #106 (`465c541`) and this patch. Each column lists those three implementations in that order.

| Context | Raw IDs | Images | Same list extended | IDs boxed again | IDs from full retokenization |
| --- | ---: | ---: | --- | --- | --- |
| 32K | 29,289 | 5 | 2.22 / 1.21 / 0.59 | 2.42 / 1.31 / 0.73 | 2.32 / 1.30 / 0.69 |
| 64K | 58,702 | 10 | 4.25 / 2.31 / 1.10 | 4.54 / 2.57 / 1.37 | 4.57 / 2.60 / 1.38 |
| 128K | 120,883 | 15 | 8.87 / 4.84 / 2.26 | 9.82 / 5.66 / 2.95 | 9.45 / 5.39 / 2.85 |
| 256K | 248,600 | 20 | 18.08 / 9.65 / 4.47 | 19.42 / 11.02 / 5.75 | 19.71 / 11.37 / 5.90 |
| 512K | 507,389 | 25 | 36.73 / 19.56 / 9.29 | 39.98 / 23.01 / 12.34 | 40.14 / 22.65 / 11.87 |

At 512K the same-list ranges were 36.14–37.43, 19.32–20.32 and 8.89–9.78 ms. Of the final 9.29 ms, projection took 7.13 ms and prefix comparison and assignment took about 2.10 ms. The scan still reads every token. Reboxing makes equality more expensive. The reboxed and retokenized lists matched every token and shared no integer objects above 256 with the previous inputs. All arms take IDs as input. Full tokenization itself cost a separate 563 ms at 512K and is unnecessary when extending the recorded list.

## Reproduce the CPU comparison

Run the following from the root of this checkout. Use a release build of the wheel matching the Python sources. The probe uses synthetic token IDs and the same history lengths, media counts, pending sample and cache checks. It covers list extension and reboxing without requiring a private capture, a tokenizer or a checkpoint.

```sh
maturin develop --release --locked
python bench/results/mimo-id-scan/measure.py
```

Run that same script with an interpreter containing the comparison wheel to compare revisions. Each line gives the number of raw IDs, input mode and minimum, median and maximum milliseconds. The synthetic values and host scheduling can change the absolute times.
