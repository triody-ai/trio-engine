# Single-device MiMo KV capacity

The native MiMo-V2.6-Flash-RL BF16/MXFP4 weight manifest in 41ea997 requires 172,926,467,840 bytes. The initial B300 reported 287,438,405,632 bytes total and 286,784,421,888 bytes free. Dense KV storage alone is 222,720 bytes per position. Holding all 524,288 positions alongside weights would require 289,695,891,200 bytes before any workspace.

Nine layers require global history. The 39 others read only their latest 128 positions. Keeping 11,520 BF16 elements per position plus a bounded 99,840-element local state per recent position would reduce this 512K KV requirement from 116,769,423,360 to 12,105,154,560 bytes, ignoring allocator padding.

## Reproduce

Use a single B300 and the [MiMo-V2.6-Flash-RL config](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/config.json). From an installed checkout run the following in separate processes.

```sh
python -m pytest -q tests/models/test_mimo_native.py
python scripts/mimo_kv_bench.py /path/to/config-directory --attention-only
python scripts/mimo_kv_bench.py /path/to/config-directory
```

Enable this layout with `MiMo(path, dtype=torch.bfloat16, compact_kv=True)`. It requires a hybrid model. The default stays dense. The public live prefix API checkpoints local state alongside global pages and restores into private state before a suffix. The scheduler skips ordinary KV-only sharing for stateful nodes and rebuilds state on rollback.

Measurements use the native 48-layer stepper with independent synthetic BF16 and MXFP4 weights and synthetic shuffled history, seed 831, PyTorch 2.14.0+cu130. The harness assigns disjoint ranges in an actual device arena rather than launching the scheduler. Only checkpoint loading is patched at bind. The CPU tests cover the real engine and small checkpoint loader. The B300 runner used the checkout's Python modules directly, without the Rust scheduler. No other draft PR was included.

## Single-device results

[Raw samples](samples.jsonl) include two separate tests. In the first, each attention record contains two arrays of bounded flag, mean ms over two warm calls, peak allocated bytes and differing output count. Peak includes test inputs and retained output tensors. All nine shapes matched the original attention. At 512 queries and 524,288 keys the isolated peak fell from 173.47 GB to 70.41 GB. This saves memory at similar latency. Splitting query rows instead changed 194 BF16 outputs at 129 queries and 471,859 keys. Even normalizing one head at a time changed 191 outputs at 129 queries and 524,287 keys. Processing four heads at once preserved the FP32 alignment and the original contraction shapes.

The second test used 2 MiB chunks and four tokens per page. The physical arena was 185,449,054,208 bytes including weights and padding. On the same prefix, the dense and compact paths matched all 152,576 logits byte for byte after appending 129 positions to 6,546, then after each of two single-token steps. At the larger lengths, a dense all-layer comparison cannot fit. We checked finite append logits and completed ten teacher-forced decode steps at each boundary.

| Final positions | Initial prefix | Append 512 ms | Append 160 ms | 10 decode steps ms | Peak allocated GB | Peak reserved GB |
|---:|---:|---:|---:|---:|---:|---:|
| 471,859 | 471,177 | 5,869 | 4,151 | 2,922 | 248.80 | 257.13 |
| 524,288 | 523,606 | 5,735 | 4,006 | 2,953 | 255.83 | 268.28 |

The two append chunks stand for 672 visual positions, the count produced by the 1024 × 662 preview dimensions in the offline harness fixture. They use token embeddings. Each row is one capacity check, with no throughput claim. These are populated synthetic prefixes, not elapsed time to ingest the entire history. No actual window handoff, image encoding, network, action execution or model quality is measured.

The device exposed 287.44 GB. The CUDA allocator reported a recoverable allocation retry in each process, on the dense control and when moving to the longer prefix respectively. Both completed. Leave workspace outside the arena. A 90% arena reservation would leave only about 29 GB, below the observed 70.38 GB transient requirement at 512 queries. The result applies to this single stream, these batch sizes and the stated arena size. Larger batches may require smaller chunks or a different attention implementation. The model configuration allows 1,048,576 positions. This test stops at 524,288.

The standalone stepper still expands each active expert separately. Its timings do not include the independent decode or prefill optimizations. When integrating them preserve the per-session layer selection, compact local writes and bounds on global workspace. The 512K peak must be rechecked on any combined path.

## Live admission and prefix reuse on CPU

Run `python -m pytest -q tests/models/test_mimo_native.py`. The small packed model checks three appends against fresh inference, cancellation during prefill, a changed window and different media with identical placeholder IDs. A continuing session uses `Engine.inject` and retains its writable state. The next append consumes the previous sample once. Across sessions, `start_live` can reuse one explicitly marked public text checkpoint, rounded down to whole pages. It cannot restore a checkpoint containing media placeholders or automatically extend it to the new prompt length.

A separate check ran the [harness replay](../../harness_replay) capture from Taco 628e2ad through the 9ab15d2b tokenizer and the Rust scheduler. With recorded histories and prefill only, twelve requests over three windows scheduled 76,259 positions when reopened from scratch, 41,987 with a fixed 3,808-position text checkpoint and 20,574 when appending the exact suffix on the same session until each window change. These counts assume unchanged earlier text and media. A serving worker must verify that assumption against committed output before appending.

The first request contained 4,040 text and template positions, two audio positions and 672 image positions. The 512K regression uses synthetic IDs in that layout and prepends 519,564 text positions. The scheduler restores all 39 rings and runs nine 512-position chunks plus 106 positions. Ten sampled outputs require nine further one-position inputs. The media buffer must cover all 674 placeholders in that injection, independently of the 512-position model batch.

`chunk_for` selects 2,621,440 bytes here. With the packed weights, four-position KV pages, a frozen and a writable copy of the local rings, and encoder credit for 674 FP32 vectors, 185,267,650,560 bytes admitted the next session. One fewer chunk reproduced a memory refusal on reopening. This test uses the release manifest and real scheduler with a meta-device arena, placeholder encoder pages and fixed outputs. It measures scheduler capacity only. GPU workspace, media towers, graph pools and other streams require separate headroom.

## Retained reply limits

For independent requests on one live session, pass `request_max_new` to each `Engine.start_live` or `Engine.inject`. Set the session's `sampling["lm"]["max_new"]` to its actual total allowance when opening it. Each request reserves its own outputs including EOS. The scheduler counts the last sampled token even before its next forward pass. A request either fits both the context and remaining session allowance, or is rejected before any input is queued. A caller can then change windows or retry with a smaller allowance if appropriate. Omit the keyword to keep the existing cumulative reservation. This does not change the duplex protocol.

The local scheduler replay forced each recorded answer followed by EOS. The 12 cuts in three windows scheduled 20,577 positions. To test a longer stream, we repeated the first window's eight incremental inputs in order, with one text fill to reach each target. The 90% case consumed 3,200 outputs. A cumulative cap of 2,048 cut a 25-position answer down to eight. With a session allowance of 524,288 and individual limits of 1,024 or 2,048 the same stream completed. The full-window case consumed 3,551 outputs and processed 524,287 positions in 4,200 decoder steps. The last two requests initially exceeded the context. The replay explicitly retried with the remaining 1,276 and two positions. This tests scheduling and reproducibility of token order, not whether a model can finish a command in two tokens.

The largest append contained two 672-position previews. With a 1,344-position buffer, one writable session and no frozen snapshot, allow nine additional chunks of 160 encoder pages each. This admitted the next session at 184,025,088,000 arena bytes for 471,859 positions and 185,251,921,920 for 524,288 positions. Eight extra chunks finished the tested streams but refused the next opening. Physical page exhaustion can still interrupt a reply after some tokens were emitted. Validate physical capacity separately and only dispatch complete commands.

## Check a single live stream before opening it

When using native compact MiMo, call `model.check_live_capacity` after binding both steppers and before the first `open`. Pass the same graph to `open`. The example assumes an existing single-device engine, a stateless encoder named `encoder`, and a compact `model`. The encoder must emit one FP32 vector of the decoder's hidden width per media position. Its stride must cover the stream's cumulative media. The buffer only covers outstanding media.

```python
from trio_engine import pipeline

limit = 524288
graph = pipeline.llm("lm", "encoder", buffer=1344)
engine.add(encoder)
engine.add(model)
minimum_bytes = model.check_live_capacity(engine, graph, limit=limit)
events = []
sid = engine.open(
    graph,
    {"lm": ("tokens", [])},
    {"lm": {"max_new": 25, "eos": [], "temperature": 0.0}},
    on_event=events.append,
)
engine.inject(sid, [3, 5], [], limit=limit, request_max_new=25)
while engine.step():
    pass
engine.abort(sid)
```

The check counts pinned chunks and rounds global KV, one writable set of local rings and the media buffer up separately to whole chunks. A short arena raises `MemoryError` before any session starts. Retry with a smaller limit or rebuild with more arena bytes. Keep each injection within the checked limit. Run one session at a time, drain and abort it before reopening, and use `inject` without a prefix snapshot. An earlier text snapshot may be evicted or fail to update even if the session itself fits. The check does not reserve pages or enforce future limits. It excludes other streams, GPU workspace and graph pools.

Run `python -m pytest -q tests/models/test_mimo_native.py -k compact_live_preflight`. On the release layout above, 517,120 positions followed by 7,143 text positions and a 25-token reply at 185,225,707,520 bytes previously produced ten outputs and then ran out of pages. The startup check rejects this configuration. At 185,251,921,920 bytes the test completes all 25 outputs, closes the session and completes another with a full media buffer in the final input. This uses the Rust scheduler with synthetic inputs on meta.

### Size the buffer for a window change

An active task can carry images into a new window. In a separate Taco integration replay, cut 47 contains five 672-position previews and one 1,134-position inspection. Sending all six together requires `buffer=4494`. At the 524,288-position limit this raises the arena minimum by 50 MiB to 185,304,350,720 bytes. The capacity check sizes the configured graph. A buffer of 4,493 passes that check but rejects this request before scheduling.

Run `python -m pytest -q tests/models/test_mimo_native.py -k compact_live_history_reopen`. The test uses synthetic IDs and media with the recorded offsets. The 9,688-position prompt takes 18 full chunks and a 472-position tail. After nine scripted samples, cut 55 adds 103 positions plus the pending EOS. The Rust scheduler completes both requests in 29 decoder steps and repeats them on a fresh session. This checks page order and sampling boundaries on meta. It does not run a media encoder or measure GPU latency.
