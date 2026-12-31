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
