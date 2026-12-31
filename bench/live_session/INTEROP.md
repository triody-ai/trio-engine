# Live 0.1 text interoperability

Run from the repository root in the development environment with the native extension and `websockets>=14` installed. The fixture creates tiny random weights locally. Use a throwaway loopback key in both terminals.

Start Trio on CPU in the first terminal.

```sh
TRIO_API_KEY=local-test-only PYTHONPATH=python:tests HF_HUB_OFFLINE=1 \
  python tests/support/live_cpu.py --port 18693
```

Run the cross-test in the second terminal. Stop the first process with Ctrl-C when finished.

```sh
TRIO_API_KEY=local-test-only python -m bench.live_session.interop \
  --port 18693 --model XiaomiMiMo/MiMo-V2.6-Flash-RL
```

The probe starts a second local WebSocket server on an ephemeral port. This test-only peer predicts the most frequent successor of the last word from counts in its current window. It shares no protocol implementation, vocabulary or model code with Trio. Only the Trio socket receives the key.

The same Python client submits text with `none`, requests one token with `required`, rotates to an empty window and requests another token. Before and after rotation it retries the first decision. Identical input must return the original terminal and event ID. Changed text with the same commit ID must return `commit_conflict`. The next fresh event must still be contiguous.

The client then tries an obsolete window and an obsolete revision separately. It appends the second of two inputs first and requests both positions. Both peers must identify the gap and reject a changed submission under that ID. The client repairs the gap with `input.append`, retries the original request and checks that replay returns the same `input.applied`.

Expect 20 matching replayable events across two windows. The word peer predicts `east` then `west` because the old prefix was discarded. The CPU fixture disables EOS, so both engines must report `truncated` at the one-token budget. The probe checks response identity and settlement independently of token values. It does not measure model quality, successful natural stopping, media or transport recovery.

The separate `controls` trace requires only `text`. An unknown opening policy must return `invalid_policy` and close with code 1000. On a fresh connection, rejected commits must preserve the current revision and sequence. The client then sends two commits before reading either receipt. The first inherits `none` and the second names the first with `after_commit_id`. Both apply without generation. The client retries the second, requests one token, cancels the settled response, and verifies the complete terminal on cancellation and retry. It applies another input, cancels the old response again, checks the current revision, and closes normally. Expect 15 new events in this session.

The word peer reads one packet at a time and finishes its single prediction before reading another packet. This checks cancellation after settlement. It cannot show that cancellation interrupts an active decode.
