# T5 stall breaking: results (2026-12-01, registered read; REGISTRATION.md committed fe3321e before any play)

Data: greedy.jsonl (1,344 attempts: RomulusA ck210/220/230, RomulusB ck200/210/220 x 28 levels x 8 SEL8 starts),
arm_t05.jsonl and arm_t20.jsonl (the 340 attempts where greedy reached 40 decisions without a new furthest x).
Determinism check: 20 greedy attempts replayed identically (determinism.json), so the pairing holds.

## Registered read
| | t05 (temp 0.05) | t20 (temp 0.2) |
|---|---|---|
| (1) coached b, c, b - c, one-sided binomial p | 33, 0, +33, p < 1e-9 | 38, 0, +38, p < 1e-11 |
| (2) World 7 paired mean d (SE) | +157 px (50) | +168 px (49) |
| (3) World 7 b7 >= c7 | 0 >= 0 | 0 >= 0 |
| (4) coached stalled mean x not down by > 1 SE | +428 px (SE 28) | +570 px (SE 32) |
| **Pass (all four)** | **yes** | **yes** |

Both pass. The rule: the larger b - c wins, so **t20 = unstick(40, temp 0.2) is the exam policy**, and the T2 pick pool
is rescored under it before the 12/21 pick (w7meter REGISTRATION).

## Whole set (arm where it differs, greedy elsewhere; identical by construction)
- Coached levels, 1,152 attempts: clears 93 -> 131 (t20; t05: 126), mean furthest x 1121 -> 1269. Every one of the
  6 checkpoints gains clears (A210 14->20, A220 18->22, A230 13->22, B200 13->21, B210 21->30, B220 14->16).
- New clears by level (t20): 1-1 16, 3-2 8, 2-4 5, 4-1 3, 5-4 3, 2-2 1, 2-3 1, 3-1 1. Mostly a few known stall spots.
- World 7, 192 attempts: clears 0 -> 0, mean furthest x 698 -> 734. Only 41 of 192 World 7 attempts stall (157 die),
  so stall breaking can only touch a fifth of them.
- Endings on stalled attempts (t20): greedy 275 stuck + 65 died -> 38 flags, 266 died, 36 stuck.

## Predictions, scored
| Prediction | Registered | Result | |
|---|---|---|---|
| Share reaching stuck 40 | 0.40 (0.25-0.60) | 0.253 | inside, at the bottom edge |
| t05 coached b - c | +2 (-4..+10) | +33 | miss (far above) |
| t05 World 7 mean d | +15 (-40..+80) | +157 | miss (above) |
| t20 coached b - c | +1 (-8..+10) | +38 | miss (far above) |
| t20 World 7 mean d | +20 (-60..+100) | +168 | miss (above) |
| t05 passes / t20 passes / either | 10% / 10% / 15% | yes / yes / yes | miss |
| Stuck endings fall 30%+ in both | 70% | -74%, -87% | hit |
| Deaths rise in both | 75% | 65 -> 235, 266 | hit |

Why I was so low: I carried over #391 (sampling from the start halved a frozen brain's score) and B1's calibration
(temp 0.05 barely moves the action). Neither fits a brain that is already stuck: greedy usually sits in the same loop until
the limit (275 of 340 stalled attempts end stuck), so a change of action has little to lose there. It did lose three
attempts greedy recovered on (A230 7-1 start 18: 1198 -> 434; also 751 -> 435 and 802 -> 663).

## What it means (and doesn't)
- c = 0 is what happened, not something the design forces: greedy can go on after a stall (65 of 340 stalled attempts
  moved on and died later), it just never went on to clear. With no clears lost, "up at every checkpoint" follows from
  any new clear, so it is not separate evidence. Where they come from: 24 of t20's 38 are on 1-1 (4 -> 20 of 48) and 3-2 (+8).
- World 7: the 41 stalled attempts are 22 distinct greedy runs (some starts play out identically, e.g. B220 7-1: five
  starts stall at x 290). Per checkpoint the t20 gain is +133 px (SE 75): A210 +130, A220 -66, A230 -29, B200 +75,
  B210 +420, B220 +270, so B220 gives most of it, and most of it is stalls turned into later deaths. It passes the
  registered rule (per attempt); as an effect it is weak.
- (Review 12/01, reviewer-deep FIX: these three points and the next were added after the first write-up.)
- Under the exam rules a stall is a death, so the swap of stuck endings for deaths costs nothing. The new clears are the
  whole gain.
- It is a play-time rule, not learning: when no new furthest x comes for 40 decisions (2.7 s), the brain's actions are
  drawn from its own output at temperature 0.2 until it makes progress again. No hand-made moves, nothing learned.
  The switch is a hand-written rule that reads Mario's position from the game's memory (the same counter that ends an attempt after 15 s); the brain never sees it and only chooses the buttons.
- World 8: the World 7 picture says most first-sight failures are deaths (82% of World 7 attempts), which this does not
  touch. It raises the exam odds a little and leaves the main problem where it was.
- For T4 (own practice): this is the material B1 lacked. Sampling at a stall finds clears greedy never finds, so there are
  successful attempts the brain could learn from.
