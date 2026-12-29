# MiMo global prefill on live chunks

The 672-position preview in the replay fixture reaches the native model in
two chunks of 512 and 160 positions. In [the capacity test](https://github.com/triody-ai/trio-engine/pull/88),
one dense attention layer with 512 queries and 524,288 visible positions
took 220.89 ms on B300. This was a two-call mean on synthetic BF16 inputs.
The nine global layers retain the full prefix.

[The standalone kernel](https://github.com/triody-ai/trio-engine/pull/80)
used 32-position pages. Compact KV in the capacity test uses four positions
per page. The two chunk sizes also take different dispatch paths. Test both
on shuffled pages. Compare with the dense operator and include the split
reduction in each timing. Check causal masking, every sampled head against
FP32, and effects on whole-model logits separately. Keep decode fixed.
