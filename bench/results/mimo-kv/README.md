# Single-device MiMo KV capacity

The native MiMo-V2.6-Flash-RL BF16/MXFP4 weight manifest in 41ea997 requires 172,926,467,840 bytes. The initial B300 reported 287,438,405,632 bytes total and 286,784,421,888 bytes free. Dense KV storage alone is 222,720 bytes per position. Holding all 524,288 positions alongside weights would require 289,695,891,200 bytes before any workspace.

Nine layers require global history. The 39 others read only their latest 128 positions. Keeping 11,520 BF16 elements per position plus a bounded 99,840-element local state per recent position would reduce this 512K KV requirement from 116,769,423,360 to 12,105,154,560 bytes, ignoring allocator padding.
