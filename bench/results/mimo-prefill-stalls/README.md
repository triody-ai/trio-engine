# B300 prefill replay

This investigation uses the native executor from #93 at 2eb8938.
Two measurements need separate controls.

* Cut 16 of the profiled Taco replay reused 6,098 positions and processed
  one image in 512 and 213 position chunks. It generated two tokens.
  Across 288.3 ms, 99.2 ms had no recorded GPU activity. One 52.62 ms
  gap occurred during the tail. Compare first use with repeated calls
  before attributing that gap to a particular kernel.
* The unprofiled long-context calibration appended one 672-position image
  and 75 text positions per turn. After a silent fill the chunks had
  512 and 235 positions. On subsequent turns a pending output token
  changed the tail to 236. At capacity the five tail widths were
  521132, 521890, 522648, 523406 and 524164. Input order and key
  alignment varied together. Isolate the effect at identical widths.

These are different requests. The short trace does not exercise the
long-context global attention path. The long calibration measures model
latency on a padded history and does not establish task success.
