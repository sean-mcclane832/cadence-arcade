# World 7 meter, first pass: RomulusA ck100-230, RomulusB ck100-220 (2026-12-01)

Registered: REGISTRATION.md (198a5bc, header fe3321e). Data: results_pick.jsonl (27 lines), run_pick.log. PICK starts
(cs.SEL8), greedy, frozen, stuck 225. 27 checkpoints x 32 attempts = 864 World 7 attempts, 60-100 s per checkpoint.

## Numbers
- Mean furthest x per checkpoint (mean over 7-1..7-4): mean 758, range 516 (B ck200) to 958 (B ck150).
- Per level, mean over checkpoints: 7-1 599, 7-2 804, 7-3 1000, 7-4 630.
- Clears: 2 of 864, both on 7-3 (2-3's layout): A ck140 and B ck120.
- Endings: 17.2% stuck, the rest died except the 2 clears.
- Spearman(chunk, mean furthest x): RomulusA +0.42 (n 14), RomulusB -0.28 (n 13).

## Predictions (REGISTRATION), scored
| Prediction | Registered | Result | |
|---|---|---|---|
| Mean furthest x | 430 (80%: 330-560) | 758 | miss (well above) |
| Any World 7 clear | 60% | yes (2) | hit |
| Total clears | 2 (0-8) | 2 | hit |
| Most clears on 7-3 | 80% | 2 of 2 | hit |
| Stall share | 0.35 (0.15-0.60) | 0.17 | inside the range |
| Spearman > +0.3 in both runs | 35% | no (A +0.42, B -0.28) | the likelier side |
| Spearman > +0.3 in at least one | 55% | yes (A) | the likelier side |
| 7-4 lowest per-level mean | 60% | no (7-1 599 < 7-4 630) | miss |

The mean-x miss: I anchored on the 11/25 endless rows (B ck96, memory-retry starts: 7-1 ~434, 7-2 ~514, 7-4 ~345), which
were one checkpoint on other starts. On SEL8 starts the same levels run 600-1000.

## Reading (descriptive, decides nothing by itself)
- More training does not clearly move World 7 between chunks 100 and 230 (one seed per run): one drifts up, the other down, and neighbouring checkpoints swing by
  up to ~300 px (B ck190 748, ck200 516, ck210 800). Same picture as F-101's checkpoint jitter on coached levels.
- On World 7 the brains get partway and almost never finish: 2 clears in 864, both on 7-3, which reuses 2-3's layout
  (7-2 reuses 2-2's with more enemies; 7-1 and 7-4 are new). No untrained or hold-right baseline was run, so how much
  of the partial progress is learned is not measured here. (Corrected 12/01 after review: I had called 7-3 the only reuse.)
- For the exam: two reused layouts make World 7 an easier test than World 8 is likely to be. The pick rule (12/21) works
  on mean furthest x because completions are this rare.
- Not applied yet (the pick is 12/21, with more checkpoints and the forks), but for orientation: the pooled stall median
  is 5 of 32, and the top mean-x checkpoints past that filter today are A ck140 (884), B ck120 (877), B ck130 (875).
