# Live Intelligence Protocol v0.1

Trio and [Taco](https://github.com/justkyriecai/taco/issues/73) use [#94](https://github.com/triody-ai/trio-engine/issues/94) as the draft contract. Keep the input window separate from GPU residency. One connection owns the current writer lease, and one response at a time can advance the model history.

The new route is `/v1/live`. Existing `/v1/duplex` and Chat clients keep their original contracts.
