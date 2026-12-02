# Collector-row internal idle check: result (H200 job 6745023; rules b8a6fee)
Per call, from the collector's nsys traces (rowgap.py): kernel sum K, span S; R = the plain row (no nsys).
| Module | R plain (us) | K (nsys) | R - K | Serving internal idle (same-block gaps, H200 TP2 verify) | Repeated? (R-K >= half) |
|---|---|---|---|---|---|
| MoE fp8_block zipf 32 tok EP2 (15 kernels) | 148.5 | 149.6 | -1.1 (0) | ~3.5 per layer (moe>moe 169 us / 48) | no |
| mHC mix (6 kernels) | 15.9 | 13.8 | 2.1 | | |
| mHC combine (2 kernels) | 5.3 | 3.9 | 1.4 | | |
| mHC per site (mix + combine) | | | 3.5 | ~3.7 per site (mhc>mhc ~362 us / ~97 sites) | YES |
| QSA verify bs 8 x120.7k (17 kernels, two streams) | 208.0 | 223.5 | <0 | ~3.9 per layer (qwen38>qwen38 47 / 12) | no (two streams overlap; R-K not informative) |
Decision (rule as written): the mHC family's same-block idle is repeated by the verify graph term; MoE and QSA are not.
Next verify attempt candidate: verify constants without mHC same-block idle (rollup with mhc>mhc excluded); per cell
(us per verify): B200 TP1 31-38 at bs 3-6 and 161-176 at bs 7-8 (this is the open B200 TP1 bs 7-9 step), B200 TP2 33-44,
GB300 TP1 31, B300 TP1 134-138, B300 TP4 34-38, H200 TP2 302-364, H200 TP4 302-366.
Also: nsys inflates the collector's own rows (MoE +14.9 %, mHC +13..+87 %), mostly at graph-replay boundaries (MoE
in-graph period 142.8 us < plain row), consistent with the GB300 CUPTI-vs-nsys idle gap.
