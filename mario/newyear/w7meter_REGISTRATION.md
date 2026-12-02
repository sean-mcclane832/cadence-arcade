# World 7 meter + exam pick rule (T2, Mario New Year plan), registered 2026-12-01 before any scored play

(The pre-flight selftest played 22 PICK attempts on RomulusB ck220 first; see Pre-flight. The script kept only the first
and last of them, so the other 20 are unrecorded. Header reworded after review, 12/01.)

Plan: vault Plans/Mario New Year 2026-12-01.md (T2). Reviewer-deep FIX 12/01 item 4 taken: pick metric named now,
start sets fixed before anything plays World 7 again, scored under the exam policy, World 7-practised brains out of the pool.

## What is measured
- Levels: 7-1, 7-2, 7-3, 7-4. Never coached, never trained on (Sean 11/7 "hold world 7 out").
- Policy: the exam policy. Today that is greedy (`mem.episode`, kind "act", senses "fabius"); greedy act never calls
  learn, temporal context and paths reset per attempt, place records are the checkpoint's and are not written. Tested,
  not just read: see Pre-flight (selftest). Stuck limit 225 (MARIO_STUCK, flags.sh), 900-decision cap as in training SEL. If T5 passes before the
  pick, the whole pool is rescored under the T5 policy first.
- Start sets (idle frames), fixed now:
  - PICK = cs.SEL8 = 0, 48, 9, 57, 18, 66, 27, 75 (2 per frame phase).
  - REPORT = from C.HELD, for each frame phase (start mod 4) the smallest and the largest: 32, 33, 34, 35, 97, 99, 136, 138.
  - The 11/25 endless runs (RomulusB ck96/ck100) played World 7 from mem.RETRY + the MANY order; those were never used for
    any selection, so overlap does not matter. REPORT is played only for the picked checkpoint (and the runner-up).
- Checkpoints: RomulusA and RomulusB every 10th chunk from 100 to the newest, then each new 10th; later the forks Bd, Bs.
  **Amended 12/01 (before any fork exists; review of forks/PLAN.md):** Bs is dropped (surprise is off in Romulus). Bd is
  a copy of B's folder resumed at ck300, so it keeps B's numbering: its chunk already is the B-equivalent chunk, and
  checkpoints are keyed by (run, chunk), so Bd ck310 and B ck310 are two pool entries. The text below is the original.
  Forks start from B ck300 and number their own chunks from 1, so every checkpoint is keyed by its **B-equivalent chunk**
  (fork chunk + 300; A and B: their own chunk). "From 100 on", "later" and every floor use that key.
- Per checkpoint (32 attempts on PICK): mean furthest x over the four levels (mean of per-level means), clears, died,
  stuck, stall share = stuck / 32.

## Exam pick rule (applied on 12/21)
1. Pool: every PICK-scored checkpoint of A, B, Bd, Bs with B-equivalent chunk 100 or more. Nothing that practised on
   World 7 or World 8, where practised = its weights were changed by playing there (T4, or any World 8 practice). Greedy
   plays that change and save nothing do not count: RomulusB ck100 (and ck96, not a 10th) played World 7 in the 11/25
   endless gauntlet with no lesson and no save (cgauntlet.py saves only a poster), so ck100 stays in the pool.
2. Drop checkpoints whose stall share is above the median stall share of the whole pool (pooled, not per run: a run with
   1-2 checkpoints makes a per-run median meaningless).
3. Pick the highest mean furthest x, computed from the raw per-attempt x (unrounded). Tie band: candidates within one
   standard error of the top value, where SE = sqrt(sum over the 4 levels of var(x)/8) / 4 from the top checkpoint's own
   32 attempts. Inside the band: more World 7 clears, then the higher B-equivalent chunk.
4. Report the pick (and the runner-up) on REPORT. REPORT never changes the pick.

## Predictions (committed before the first meter play)
- Mean furthest x (per checkpoint, averaged over all scored checkpoints of A and B): point 430, 80% range 330-560.
- Any World 7 clear on PICK across all scored checkpoints of A and B: 60%. Total clears: point 2, 80% range 0-8.
- Most clears (if any) on 7-3 (2-3's layout): 80%.
- Stall share (all scored checkpoints): point 0.35, 80% range 0.15-0.60. (Was 0.30 / 0.15-0.50; moved before any meter
  play after the reviewer cited the 11/25 endless rows, 7-1 stalled 18 of 30 under memory retries.)
- More training moves World 7: Spearman(chunk, mean furthest x) above +0.3 in BOTH runs: 35%. Above +0.3 in at least one: 55%.
  This is descriptive (one seed per run, checkpoints swing a lot, F-101); it decides nothing by itself.
- 7-4 (castle) has the lowest per-level mean furthest x: 60%.

## Pre-flight (done before any scored play)
- Start check (`w7meter.py --startcheck`, startcheck.json, 12/01): 7-1..7-4 stepped 139 idle frames from reset, the game
  never ends (an enemy never reaches idle Mario), so every PICK and REPORT start is playable. No set amended.
- Selftest (`w7meter.py --selftest`, selftest.json): RomulusB ck220, 7-3 from start 9, played in a fresh worker, then 20
  other attempts in that worker, then again. Required: identical actions, max_x and end. Result 12/01 ~20:40: **identical** (50 actions, x 587, died, both times).
  Order, stated plainly: the selftest's 22 attempts are PICK plays of B ck220 (7-1, 7-2, 7-3) and ran before this file was
  committed. The predictions above were final before its result came back; the only number seen is that one attempt
  (7-3 start 9: x 587, died). The selftest output is not a scored result; the meter scores ck220 itself.
- Launch (the session gets the exit notice; Normal priority checked with Get-Process after launch):
  `cd P:/projects/cadence-arcade-romulus/mario/scipio && source flags.sh && P:/projects/cadence-arcade-romulus/.venv-101/Scripts/python.exe P:/projects/harry/workbench/w7meter/w7meter.py --runs RomulusA,RomulusB > P:/projects/harry/workbench/w7meter/run_pick.log 2>&1`
  The script asserts STUCK 225 and MAX_DECISIONS 900 before it plays.

## Cost
32 episodes per checkpoint, 4 worker processes at Normal priority (idle starves beside BelowNormal training), about 27
checkpoints now (A 100-230, B 100-220), roughly 1 h. Results: results_pick.jsonl (and results_report.jsonl) here, one line per checkpoint.
