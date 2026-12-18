# Paper 9 rerun: changes to the frozen design (DESIGN.md, revision 2)

## D1. KetGPT pool has 4 circuits, not 8 (decided 18 Dec 2026, before any rerun result)

**Design said:** each seed's pool is #160, #180 and 6 random library circuits that pass QSTAR's filter (8 qubits, 10-80 trainable parameters, at most 150 gates), drawn with seed 60000+s.

**What happened:** the first Kaggle run (p9-xqstar-rerun v1, 17 Dec 2026, 17:14 UTC) stopped at the pool draw, after about 1 minute and before any training: there were fewer eligible circuits than the design asked for. A count-only job (p9-ketgpt-count v1, 17 Dec 2026; output in `results/ketgpt_count/`) loaded the same PennyLane KetGPT dataset:
- library size 1,000; 16 circuits have 8 qubits; 4 of them pass the parameter limit, 9 pass the gate limit, 4 pass both;
- eligible: #22 (8, 25, 126), #160 (8, 10, 9), #180 (8, 58, 49), #442 (8, 12, 46) (qubits, parameters, gates);
- #160 and #180 match the counts QSTAR v2 published.

**Change:** every seed's pool is all 4 eligible circuits (#22, #160, #180, #442). No random draw is needed. The code takes min(6, available) extra circuits and logs a DEVIATION line, so the filter, the counting and every other part of the design are unchanged.

**Effect:** P1-P6 (#160) are unaffected. P7-P9 (KetGPT-valsel) choose among 4 candidates instead of 8, so the selection-bias analysis has less room for bias. This is reported in Methods.

**Approved by the author** on 18 Dec 2026, after the count-only job.

Code: `xqstar_rerun.py` `ket_library()`; the earlier version and the diff are in `kaggle/xqstar_rerun_v1_before_pool_fix/`.
