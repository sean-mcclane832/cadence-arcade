# T4 own practice on World 7: results (2026-12-09, registered read; design and predictions committed 12/01 before the fork)

Question: can a brain get better at levels nobody coaches it on by practising them itself? RomulusBw = RomulusB as it
was at chunk 300, plus World 7 (never coached) as self-taught levels: each DAgger round it plays its own attempts from
just before its furthest point and from random POOL starts (temperature 0.2), keeps an archive of its furthest attempt
per level, and imitates only the new stretch of an attempt that beat the archive by 32+ px (at most 5% of lessons).
Coached levels 1-6 exactly as B. Compared with B's own continuation at the same chunks.

Read (t4practice_PLAN.md "Read", amendment 12/05, note 12/09 01:00; script t4practice_read.py, output
t4practice_read_output.txt; in the private working folder these are PLAN.md, t4read.py and t4read_final.log):
World 7 mean furthest x on T4SET (8 held starts never used for practice or any pick, x 4 levels x 3 reps = 96 attempts
per checkpoint, exam policy unstick(40, 0.2), fixed seeds), Bw minus B, averaged over the 12 common checkpoints
310..420. Floor 2 x s x sqrt(2) / sqrt(12) = 113.1 px (s = 138.5, the SD of B's own T4SET scores on B ck200..300,
measured before Bw existed).

## Registered read
| Condition | Needed | Result | |
|---|---|---|---|
| 1. Primary (four levels) above the floor | > 113.1 | -24.4 | no |
| 2. Above max(\|Bd - B\| 48.2, floor) | > 113.1 | -24.4 | no |
| 3. 7-1 + 7-4 (new layouts) same sign as the primary | same sign | -105.0 | yes |
| 4. Coached SEL clears per 10 scored checkpoints, Bw - B (302..420, 60 chunks) | not below -32 | -22.5 (Bw 176.0, B 198.5) | yes |
| **Verdict** | all four | | **does not meet the registered rule** |

One run per arm; the drift check (Bd, a sibling fork of B with no World 7 practice) used 2 checkpoints.

## Per checkpoint (T4SET mean furthest x, 96 attempts each)
| ck | 310 | 320 | 330 | 340 | 350 | 360 | 370 | 380 | 390 | 400 | 410 | 420 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bw | 860 | 968 | 913 | 687 | 868 | 1015 | 972 | 988 | 963 | 750 | 656 | 609 |
| B | 903 | 765 | 733 | 1047 | 689 | 821 | 719 | 1052 | 976 | 1011 | 828 | 996 |
| Bw - B | -43 | +204 | +180 | -360 | +179 | +193 | +253 | -65 | -13 | -261 | -172 | -387 |

- Per level, Bw - B: 7-1 +19.9, 7-2 +20.7, 7-3 +91.9, 7-4 -230.0. T4SET clears summed: Bw 21, B 24 (of 1,152 each).
- The first seven checkpoints averaged +86.5, the last five were all negative, and Bw's last two (656, 609) are its two lowest.
  One run per arm, so this is a description, not a trend test.

## Practice side (Bw's own archive, at ck420)
- Furthest x reached in practice (attempts started from replays of its own earlier attempts): 7-1 2857, 7-2 3161,
  7-3 3593 (the flag), 7-4 2350, against 1193 / 1181 / 1426 / 1284 after round 1 (+1,066 to +2,167 px).
- Practice attempts reached the flag on 7-1, 7-2 and 7-3 (from replayed starts), and once on 7-3 from the start (ck320).
  Never on 7-4.
- From the level start, its best practice attempts reached 1502 / 2083 / 3593 / 1719.
- Taught self rows: 2,673; self share of lessons 1.5%.

So practice moved its own records a long way, mostly from replayed mid-level starts, and that did not show up when the
same brain played World 7 from held-out starts.

## Predictions (committed 12/01), scored
| Prediction | Registered | Result | |
|---|---|---|---|
| Floor | point 80, 80% 45-140 | 113.1 | inside |
| Primary, Bw - B | point +20, 80% -90..+130 | -24.4 | inside |
| Helps by the rule | 15% | no | |
| Coached clears eroded past -32 | 15% | no (-22.5) | |
| A level's practice best 100+ px above round 1 | 85% | yes (+1,066 to +2,167) | |
| Any practice attempt clears a World 7 level | 45% | yes | |
| Taught self rows | point 2,500, 80% 600-8,000 | 2,673 | inside |
| Final self share | point 4%, 1-5% | 1.5% | inside (low; a 12/02 note before data said ~2%) |

## What follows
By the rule fixed before the read (amendment 12/07), the exam brain is the checkpoint picked on 12/21 by the World 7
meter rule, not a practised copy, unless a World 8 practice exam on 12/28 is allowed to decide (open; that needs Sean's
yes before 12/22). The World 8 practice week (12/22-28) still runs on a copy of that pick, with a
death-site rule added for practice after a level's first flag, which this read did not test.
