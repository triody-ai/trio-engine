# Taco Live Harness replay

Keep [live_agent](../live_agent) as the fixed workload for kernel and version
comparisons. This companion benchmark targets the requests that Taco sends at
decision boundaries, including accumulated audio, command receipts, inspection
frames and context rollover. Track the remaining attribution work in [#79](https://github.com/triody-ai/trio-engine/issues/79).

Only generated media and scripted tasks belong in fixtures. Offline replay
checks workload fidelity. Inference measurements require a native Trio worker
([#83](https://github.com/triody-ai/trio-engine/issues/83)).
