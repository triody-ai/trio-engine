# Single-stream global attention at long context

Measure one native B300 MiMo-V2.6-Flash-RL worker. Use the same paged KV
and screen captures for the original and candidate paths. Build the long
prefix outside the timing interval. Include output sampling and EOS.
Profile baseline decode before testing the candidate. Keep profiler runs
out of timing statistics and report gaps separately from active kernels.

Require a lower warm median decode time across five alternating pairs
at 512 Ki positions, beyond the spread of the pairs. Check free generation
against the actual target bounds and compare logits at fixed prefixes.
Per-element identity is not a release criterion. Keep the changed arithmetic
opt-in until there is broader task coverage.
