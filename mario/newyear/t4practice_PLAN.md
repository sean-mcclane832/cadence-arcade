# T4: own practice on unseen levels (Mario New Year plan), design 2026-12-01, reviewer-deep FIX taken 12/01 (see the end)

Question: can a brain get better at a level nobody coaches it on, by practising it itself? World 7 is the test bed (never
coached); if it works, the same method is the World 8 practice week (12/22-28), only with Sean's own yes (Q3).

## What changed since B1 (F-44, 11/5: "not distinguishable")
- B1 had nothing to imitate: its sampled attempts died in the same places as greedy. T5 (F-107) shows sampling at a stall
  finds progress greedy never finds (38 new coached clears, +168 px on stalled World 7 attempts).
- B1 taught 100 lessons per 16 attempts, and lessons alone (anchors only) swung greedy play on the unseen level by up to
  790 px. So: little lesson mass on own rows, and a control that runs the same lessons without them.
- B1 used one checkpoint and one greedy eval. Here: a long run with a meter on every 10th checkpoint, against B's own
  continuation at the same chunks, under the exam policy.

## Design: RomulusBw = a fork of B at ck300 with World 7 added as self-taught levels
Same fork mechanics as Bd (forks/fork.py, --fork-allow; B's recipe, 1-6 coached exactly as in B). One change: ctrain gets
`--self-levels 7-1,7-2,7-3,7-4`. For those levels:
- No coach, no coach data. The World 7 coach piles on disk are never loaded (asserted).
- Each DAgger round: K = 4 attempts per level from its wall start (the archive's furthest failed attempt, cut 45 and 90
  decisions before its peak, as Romulus) plus 1 from a random POOL start, played by the brain sampled at temperature 0.2
  from the end of the prefix (no learning while playing).
- Archive: per level, the furthest attempt so far (its start + actions). An attempt that beats it, or reaches the flag,
  becomes the new archive entry.
- Teaching (self-imitation): only an attempt that beat the archive by at least 32 px (B1's margin) is taught, and only its new stretch: the decisions
  from the end of the replayed prefix to its peak (its first decision at its furthest x), minus the last 3 if it died.
  Labels = its own buttons, weight 1. Coached levels keep their own-weight 4 rows as B does.
- Lesson share: self rows get at most `--self-share 0.05` of lessons AND no self row is drawn more often than an average
  coached row (share = min(0.05, coached per-row rate x self rows); review: 5% over a few hundred rows would draw each
  tens of times more often than a coached row, B1's lesson-mass drift in a new form).
- Workers: 2 (B and Bd keep 4 each; A stops at 300).

## Read (registered before the fork)
- Eval set **T4SET = 40, 41, 82, 83, 89, 91, 128, 130**: 8 HELD starts in neither REPORT nor EXAM nor REPLAY, two per
  frame phase. Never used for
  practice (practice uses POOL and wall starts), never used for any pick. This mirrors World 8: practice on POOL starts,
  exam on EXAM starts.
- Policy: the exam policy, unstick(40, 0.2) (F-107), fixed sampling seeds per (level, start, rep), 3 reps: 96 attempts per
  checkpoint.
- Checkpoints: every 10th chunk of Bw and of B over the same chunks (310 up to Bw's last before 12/18).
- Primary: World 7 mean furthest x on T4SET, Bw minus B, averaged over the n common checkpoints. Floor: 2 x s x sqrt(2) /
  sqrt(n), where s is the SD of B's own per-checkpoint T4SET scores on B ck200..300 (11 checkpoints, measured BEFORE Bw
  starts), i.e. 2 SD of a mean of n unpaired differences. That floor does not cover two sibling runs drifting apart
  (w7meter: A +0.42, B -0.28), so Bd is metered on T4SET at the same chunks as a sibling with no World 7 practice.
- Per level, reported: 7-2 and 7-3 reuse 2-2's and 2-3's layouts (coached), 7-1 and 7-4 are new like World 8, so
  the 7-1 + 7-4 primary is reported beside the four-level one (deciding nothing alone).
- Secondary: World 7 clears on T4SET; coached SEL clears per 10 checkpoints (erosion check: Bw minus B not below -32,
  the T3 floor); practice-side numbers (archive x per level per round).
- Helps if all of: the primary is above the floor; Bw - B is above |Bd - B| on the same measure; Bw - B on 7-1 + 7-4
  (the new layouts) has the same sign; coached clears not eroded past -32. Then the World 8 practice week
  uses this method on the picked checkpoint (with Sean's yes), and the exam brain is that practised copy.

## Predictions (committed 12/01, before the floor run and before Bw exists)
- Floor (2 x s x sqrt(2) / sqrt(n)): point 80 px, 80% range 45-140.
- Primary, Bw - B (four levels, mean over common checkpoints): point +20 px, 80% range -90..+130.
- Helps by the rule (all four conditions): 15%.
- Coached SEL clears eroded past -32 per 10 checkpoints: 15%.
- Practice side by 12/18: some level's archive best x 100+ px above its round-1 best: 85%. Any practice attempt clears a
  World 7 level: 45%. Taught self rows: point 2,500, 80% range 600-8,000; final self share 4% (1%-5%).
- (12/02 note, before any data: the share prediction used the stale 247,000 row count; at ~500,000 rows, 2,500 self rows
  give 2%. The original line stays as committed.)

## Build
ctrain.py: `--self-levels`, `--self-share`, self branch in dagger_round (label=False, temp 0.2 from the prefix, archive,
teach the new stretch), no pile for self levels. Tests on the trial copy (forks/testruns), as T3. Meter: w7meter gets
`--set t4` and `--policy t20`. Then review, then the fork at B ck300 next to Bd.

## Build decisions (12/01 late; for the build review)
- **Exposure cap 4, not 1 (a change from the reviewed text).** Corrected numbers (build review 12/02; my first version
  used 247,000 rows, B's count at its ck127 resume): at ck300 B has ~500,000 ordered rows, 75-88% of them its own
  (weight 4), so own rows are drawn only ~1.2x an average row. A chunk draws 16,000 items: an average row ~0.032 times a
  chunk. Cap 4 = a self row drawn ~3.4x as often as an own row and ~14x a coach row, ~15 draws by 12/18 (cap 1: ~4,
  too few for anything to be learned, so a null read would say nothing about practice). The 5% ceiling binds near 6,000
  self rows. Kept at 4: self rows never exceed 5% of lessons, counts are live, and the read has the Bd sibling check, the
  7-1/7-4 sign rule and the -32 erosion check against drift. (My first reason, "= own-weight", was wrong.) `--self-cap 4`, `--self-share 0.05`; share = min(0.05, 4 x self rows / coached rows), recomputed every
  chunk, logged in history.jsonl ("self").
- Round 1 teaches nothing (an empty archive is never beaten); it sets the archive and the front.
- Per level per round at most two stretches: the round's best front attempt (if it beats the best x of every earlier
  attempt by 32) and the POOL attempt (if it beats the best x of every earlier from-start attempt by 32). Not every
  attempt that beats the archive: the best one only.
- A from-start stretch begins 90 decisions (the larger wall cut) before it first reaches the old from-start best.
- Practice attempts end like DAgger attempts: stuck 100, 900-decision cap.
- Build review 12/02 also: a fork never resumes without its --fork-allow, and from its second leg on with the same set
  (else a Bw resumed on B's flags would train as a B copy); fit() leaves self rows out (comparable with B); taught
  records carry `end` and length. To watch in the first rounds: an attempt that beats the archive and then falls in a
  pit teaches its fatal jump (the "minus 3 if it died" rule is 12 frames). If most early taught stretches end in pit
  deaths, cut at the last decision on the ground (a dated amendment, before the read).
- `--coach smart` (Romulus) is allowed: the coach labels coached levels only, practice attempts never call it, and plug
  refuses coach labels on World 8 anyway.
- Fork keys: from a fork's second leg on, every --fork-allow key must equal the fork's own first leg (also holds for Bd).
- Files: seq_7-x_dNNNN.npz (taught stretches only), self_dNNNN.json (archive + every practice attempt of the round).
- Flags for Bw: ROMULUS_COMMON + `--self-levels 7-1,7-2,7-3,7-4 --fork-allow self_levels`, 2 workers (the guard needs a
  per-run worker count before Bw joins RUNS).
- Tests: t4practice/test1.log (selfplay alone: logic + seeded play + a 137-decision replay, 18/18), test_unstick.log
  (the shared exam policy replays T5's t20 arm exactly, 3/3), forks/testruns/test_ctrain.log (old vs new code with no
  self levels must match bit for bit; two practice rounds and a resume; refusals).

## Review 12/01 (reviewer-deep FIX), taken
1. Floor and drift: done above (difference-based floor, Bd as the sibling-drift check, 7-1 + 7-4 sign rule). No extra drift
   arm: no cores for a fourth run (B 4 + Bd 4 + Bw 2 workers on 8 cores).
2. Lesson mass: per-row exposure cap and the +32 px margin, above.
3. Memory rows: **not taken.** Romulus has no history and no efference copy (checked on RomulusB ck220: both None), so
   no row carries a memory state; the frame-difference senses come from the screens, which the player sees through the
   prefix (play_attempt calls act on every prefix screen).
4. Start states: the one POOL attempt per round keeps its own from-start archive per level and is taught (its new stretch,
   +32 px rule) when it beats it. Round 1 (no archive): the K attempts start from POOL starts, as ctrain's wall starts
   do (POOL[1 + j]). An archive holding a flag: exploring continues from the furthest failed attempt (ctrain's walls rule),
   and the flag path is not taught again.
5. Build: a sampled episode kind with a recorded seed per attempt (seed = round x 1000 + level index x 10 + attempt);
   `self_levels` and `self_share` in the resume recipe check; self levels kept OUT of `levels` (no SEL, best_*, curve or
   per-level share changes; no pile lookup); self POOL starts from their own RNG (seeded 13), so B's main RNG stream is
   untouched; `--self-levels` refuses any 8-x level unless `--practice-reg <file>` names an existing registration that
   records Sean's own yes.
6. Critical path: RomulusBw is copied by fork.py at B's ck300 stop together with Bd (B moves on to 1,000 right after), and
   stays out of the guard's RUNS until built, tested and reviewed. Target: build 12/2-12/5, launch by ~12/6 (expect
   10-13 chunks a day at 2 workers, so ~12 common checkpoints by 12/18). World 8 week: fork.py gets `--at` for a past
   checkpoint (truncating history and dropping seq/walls files past it), and a registered budget plus a rule for which
   practised checkpoint sits the exam, both before 12/22.

## Amendment 12/05 (before any Bw data; review FIX taken): Bd stopped, Bw forked late from B's ck300, 4 workers
- Why: only two runs fit in RAM (each main process holds 8.4 GB; New Year plan 4b), so Bw could not start beside B + Bd.
  Q5 as texted 12/04 05:00: "Reply swap in a session and I'll stop Bd (at most its current chunk is lost) and start Bw in
  the same step... Otherwise Bd keeps going and Bw waits." One reminder 12/05 12:54. Sean's answer 12/05 14:08 ET in the
  Pausanias session (checked in that session's transcript: a typed prompt replying to the relayed question): "Do whatever
  he thinks is better." My call: stop Bd at its last finished chunk (325) and start Bw. Reason: T4 is the only lever
  aimed at transfer and tests the method planned for the World 8 practice week; Bd (DAgger every 2) cannot help World 8
  directly. Stopping Bd is reversible: raising its target resumes it from 325 (only the round in progress is lost).
- How Bw is made: fork.py needs the parent stopped at --at, and B has moved on (ck343). forks/fork_past.py rebuilds B's
  folder as it was at ck300 and checks every file against RomulusBd/fork.json (the hashes of the 12/04 04:53 fork of B at
  ck300). Test build 12/05: 1,905 of 1,906 files byte-identical (checkpoint, history/log/curve prefixes, 1,875 seq and
  walls files, best.json + best_*.npz rebuilt from curve.csv <= 300). Left out: policy_dagger.npz, which ctrain saves
  from the live brain at the start of every round before anything reads it. So Bw is the registered design: a fork of B
  at ck300, as if made on 12/04.
- Workers 4, not 2: Bw takes Bd's slot (B 4 + Bw 4 = the load B + Bd ran at). That would give ~40 common checkpoints by
  12/18 instead of the ~12 planned, and the floor 2 x s x sqrt(2) / sqrt(n) would fall from 113 to ~62 px with n,
  though adjacent checkpoints are not independent. So the read is **pinned to the 12 common 10th checkpoints
  310..420** (floor 113.1 px at n = 12, s = 138.5 from floor.json), read when Bw reaches ck420 or on 12/18 with what
  exists, whichever comes first. The floor prediction (point 80, range 45-140) was made before s was known; 113 is
  inside its range.
- Condition 2 of "Helps" becomes: Bw - B above max(|Bd - B|, the floor), where |Bd - B| is the absolute mean of Bd - B
  on T4SET (same policy and seeds) over the only two common 10th checkpoints, 310 and 320, scored after this amendment is
  committed. A 2-point drift estimate is noisy and can land near 0, which is why the floor stays under it. Any read says
  the drift check used 2 checkpoints.
- Practice-side predictions (taught rows, archive gains, a World 7 clear, final share) were made for ~12 checkpoints at 2
  workers; they are scored at the same read point (Bw ck420, or 12/18 if earlier). The primary, floor and helps
  predictions stand as committed and are scored at the read.
- Meter slot: T4SET (t20 x 3, 96 attempts) for each new 10th checkpoint of B and Bw runs at the session ticks in the
  foreground at 2 workers, one job at a time with a memory check, as the pick meters have since 12/04 13:05 beside two
  trainers (Available ~1.7-2.5 GB, no paging). B ck320..340 are scored first.
- T3 (Bd) is not read (it needed ck360). Bd's checkpoints stay on disk; Bd ck310 and ck320 stay in the exam pick pool.

## Data log (results only, no rule changes)
- 12/05 16:35, drift check landed (T4SET, t20 x 3, 96 attempts each, 2 workers beside B + Bw): B ck320 764.6,
  ck330 732.9, ck340 1046.9 (6 clears, all on 7-3); Bd ck310 683.5, ck320 1080.4. Bd - B = -219.5 at 310, +315.8 at
  320, mean +48.2, so |Bd - B| = 48.2 px over 2 checkpoints. That is below the floor, so condition 2's bar is the floor,
  113.1 px. The two single differences (220, 316) fit s = 138.5 (SD of one unpaired difference ~196): sibling runs
  swing this much checkpoint to checkpoint, which is why the read averages 12.
- 12/05 21:50, pit watch (pitcheck.py replays each taught front attempt; all 4 replays matched the logged x and length):
  Bw round 1 (ck304) taught nothing (archive set: 7-1 1193, 7-2 1181, 7-3 1426, 7-4 1284). Round 2 (ck308) taught 4
  front stretches (148/133/170/226 rows), all ending in deaths: 7-1, 7-2, 7-3 enemies; 7-4 a pit, whose stretch keeps
  the take-off (last decision on the ground 246, hi 249: 3 decisions). 1 of 4 is not "most": no amendment. Rerun
  each round while the stretches are early. Bests after round 2: 2047 / 1476 / 2416 / 1655.
- 12/05 21:55: Bw ck310 T4SET 859.7 (3 clears, all 7-2) vs B ck310 903.0. One of 12 checkpoints; nothing is read
  before Bw ck420 or 12/18.
- 12/06 00:50, Bw round 3 (ck312): 4 front stretches taught (201/181/51/150 rows). 7-1's reached the flag: x 2857 in
  382 decisions from start 2, the first 181 replayed from its own round-2 front (all sampled own play, stitched across
  rounds; not a from-start clear). Archive: 7-1 1 flag; bests 2857 / 2042 / 2466 / 2322. Pit watch over rounds 2-3:
  8 stretches, 7 deaths, 1 pit (the 7-4 one at ck308), 6 enemies. No amendment. (pitcheck.py patched: a flag stretch is
  not in the archive front, which keeps failed attempts only.)
- 12/06 03:50, Bw round 4 (ck316): 2 front stretches taught (7-2 122 rows, enemy death; 7-3 82 rows, pit death, keeps
  the take-off + 2 airborne decisions); 7-1 and 7-4 under the margin. Bests 2857 (flag) / 2142 / 2921 / 2327. Pit watch
  rounds 2-4: 10 stretches, 9 deaths, 2 pits. No amendment.
- 12/06 04:00: B ck360 T4SET 821.3 (0 clears).
- 12/06 06:50, Bw round 5 (ck320): 4 stretches taught, 3 of them through the flag: 7-2 front (stitched, x 3161),
  7-3 front (stitched) and 7-3 pool, a from-start practice clear (start 71, no prefix, 350 decisions). The 7-2 pool
  stretch died at 1244 and cannot be classified: the archive keeps only the front's buttons, so pool attempts are not
  replayable (pitcheck lists them; not changing a live run for it). Archive flags 7-1 2, 7-2 1, 7-3 2, 7-4 0; bests
  2857 / 3161 / 3593 / 2327. Pit watch rounds 2-5: 14 stretches, 10 deaths, 9 classified, 2 pits. No amendment.
- 12/06 06:57: Bw ck320 T4SET 968.2 (3 clears, all 7-3) vs B ck320 764.6. 2 of 12 checkpoints; not read before ck420
  or 12/18.
- 12/06 09:50, Bw round 6 (ck324): 1 stretch taught, 7-1 pool (from start 1193 -> 1502, died; not replayable). No front
  attempt beat its best by 32. Pit watch unchanged (2 pits in 9 classified deaths). B ck370 T4SET 719.4 (0 clears).
- 12/06 12:50, Bw round 7 (ck328): nothing taught. Teaching is drying up by design: once a level has a flag, its best
  is the flag x, which no later attempt can beat by 32, so front teaching has stopped on 7-1, 7-2 and 7-3 (and pool
  teaching on 7-3, whose from-start best is a flag too); 7-4's front sits at 2327 (rounds 4-7 all within 30 px of it).
  Taught rows so far 0 / 677 / 583 / 204 / 752 / 112 / 0 = 2,328. Not an amendment (the rule is as registered; the read
  is unchanged). For the World 8 practice registration (before 12/22): a clear-once archive stops teaching after the
  first flag, which is short of the exam's "clear with at most 1 death" bar, so that design needs its own rule.
- 12/06 12:56: Bw ck330 T4SET 913.3 (0 clears) vs B ck330 732.9.
- 12/06 19:05: rounds 8-9 (ck332, ck336) taught nothing (taught rows stay 2,328). Archive flag counts by round 9: 7-1 6,
  7-2 1, 7-3 5, 7-4 0; 7-4's best still 2327. Pit watch unchanged (2 pits in 9 classified deaths). B ck380 T4SET 1052.4
  (0 clears).
- 12/06 22:05: round 10 (ck340) taught nothing (2,328 rows); 7-4 best still 2327. Bw ck340 T4SET 686.7 (0 clears) vs
  B ck340 1046.9. Bw pick greedy 752.7, t20 777.3 (1 clear each).
- 12/07 01:05: B ck390 T4SET 975.7 (6 clears, all 7-3: 2 starts x 3 reps; no stuck attempts, so the reps repeat).
- 12/07 07:03: round 12 (ck348) taught nothing (2,328 rows). Bw ck350 T4SET 868.1 (3 clears) vs B ck350 689.
  Bw pick greedy 970.6, t20 987.3 (2 clears each).
- 12/07 16:13: rounds 13-15 (ck352, ck356, ck360) taught nothing (2,328 rows). Archive at ck360: 7-1 14 flags, 7-2 6,
  7-3 13, 7-4 0 (best 2329). Bw ck360 T4SET 1014.8 (0 clears) vs B ck360 821.3. B ck400 T4SET 1011.4 (9 clears),
  B ck410 828.0 (0). Bw - B so far on 310..360: -43.3, +203.6, +180.4, -360.2, +179.0, +193.5 (mean +58.8, n 6 of 12).
- 12/07 22:01: rounds 16-17 (ck364, ck368) taught nothing (2,328 rows); 7-4 best 2336 (+7, under the 32 px margin).
  Archive flags at ck368: 7-1 19, 7-2 8, 7-3 15, 7-4 0. Bw ck370 T4SET 972.2 (6 clears) vs B ck370 719.4: +252.8;
  mean over 310..370 +86.5 (n 7 of 12). Bw pick greedy 745.0, t20 805.2 (0 clears).
- 12/08 01:07: B ck420 T4SET 996.3 (3 clears), pick greedy 871.6, t20 941.5 (0 clears). Bw ck420 not yet (Bw ck375,
  in its ck376 round). B T4SET 360..420: 821.3, 719.4, 1052.4, 975.7, 1011.4, 828.0, 996.3.

## Amendment 12/07 late (before the read; w8practice review): what follows the read
- The read, its floor, the "Helps if" test and the verdict are unchanged.
- Changed: "Then the World 8 practice week uses this method" no longer depends on the verdict. The practice week runs
  either way (w8practice/PLAN.md), because Sean allowed it (Q3) and Bw stopped teaching after round 6, so this read
  mostly tests rounds 1-6 while w8practice adds a rule for after the first flag. Unchanged: "the exam brain is that
  practised copy" only if the verdict is "helps" (w8practice rule B), unless Sean says yes to a held-out World 8
  practice exam deciding it (w8practice rule A, Q6).
- Data seen before this amendment, disclosed: Bw - B on T4SET at ck310-370 (7 of 12 common checkpoints), mean +86.5.
- 12/08 06:58: Bw ck380 T4SET 987.6 (3 clears) vs B ck380 1052.4: -64.8. Bw - B on 310..380: -43.3, +203.6, +180.4,
  -360.2, +179.0, +193.5, +252.8, -64.8 (mean +67.6, n 8 of 12). Bw ck380 pick greedy 940.9, t20 1026.6 (0 clears).
  Two console logs lost to a redirect bug; numbers from the meter's results files (stub logs say so).
- 12/08 10:06: B ck430 T4SET 1015.9 (0 clears). Outside the read window (310..420); B T4SET 360..430: 821.3, 719.4,
  1052.4, 975.7, 1011.4, 828.0, 996.3, 1015.9. B ck430 pick greedy 1225.1 (3 clears), t20 1332.8 (3 clears, stuck 8 of
  32 = 0.25): the highest t20 mean so far, but above the pooled stall median 0.094 (57 pool checkpoints), so the rule
  drops it; leader still B ck150 1123.3 (stall 0.031, SE 96.2).
- 12/08 13:17: Bw ck390 T4SET 962.6 (3 clears) vs B ck390 975.7 (6 clears): -13.0. Bw - B on 310..390 (from the raw
  means): -43.3, +203.6, +180.4, -360.2, +179.0, +193.4, +252.8, -64.8, -13.0 (mean +58.7, n 9 of 12). Bw ck390 pick
  greedy 876.3 (0 clears), t20 979.9 (0 clears; Bw is outside the pick pool, it practised on World 7).
- 12/08 18:56: B ck440 T4SET 583.4 (0 clears, died 96 of 96, stuck 0), B's lowest T4SET of 360..440 (was 719.4 at
  ck370); per level 423 / 777 / 786 / 347 (7-4 ends at x 347 on every attempt, as at ck400). Outside the read window.
  Pick greedy 740.2 = t20 740.2 (0 clears, stuck 0; identical x lists, as on 9 earlier checkpoints). Coached SEL at
  chunk 440 (RomulusB/log.txt): mean 1421, so the drop is World 7 only.
- **Correction (12/08 19:05), the tie band.** My 10:06 and 13:17 lines said "leader still B ck150"; I had applied steps
  1-2 and the top of step 3 but not its tie band. Replayed in full (w7meter/pick_now.py, log pick_now.log; it reproduces
  pool 57, median 0.094, SE 96.2): from B ck430 (pool 57, median 0.094) B ck290 (1069.1, stall 3/32 = 0.094, 1 clear)
  was kept and inside B ck150's band (1123.3 - 96.2 = 1027.1), and wins it on clears: the pick was B ck290 from the
  B ck430 meter (pick_topup_B430_t20.log, written 10:06) to the B ck440 one (pick_topup_B440_t20.log, 18:56). B ck440 (stall 0) moved the median to 0.078 (pool 58), B ck290 drops, and the pick is B ck150 again. Not
  texted anywhere. The pick sits on a knife edge: B ck290's stall share 0.094 is the top of the range the median has taken
  since pool 50 (0.062-0.094), so each new pool row can flip it. The rule is registered and decides on 12/21; pick_now.py prints it. SE uses the
  sample variance (n-1), as in every SE I reported; population gives 90.0 and the same pick both times. Review: Haiku
  QUICK FIX (5), all taken.
- 12/08 22:28: Bw ck400 T4SET 750.2 (0 clears, died 96, stuck 0; per level 670 / 937 / 1048 / 346) vs B ck400 1011.4
  (9 clears): -261.1. Bw - B on 310..400: -43.3, +203.6, +180.4, -360.2, +179.0, +193.4, +252.8, -64.8, -13.0, -261.1
  (mean +26.7, n 10 of 12). Not the read (that is at Bw ck420), but for orientation: a 12-point mean above the 113.1
  floor now needs the last two differences (410, 420) to average above +545, over twice the largest so far (+252.8).
  Bw ck400 pick greedy 701.5, t20 716.7 (0 clears; outside the pick pool). 7-4 ends near x 347 for both runs at ck400.

## Note 12/09 01:00 (before Bw ck410 and ck420 exist; read script t4practice/t4read.py, Haiku FULL FIX taken)
- Settles two things the text left open, nothing else. Erosion boundary: this plan says "not below -32", so exactly -32
  passes (T3's "hurts if <= -32" is the same boundary). Erosion window: coached SEL clears on the 24 coached levels per
  10 scored checkpoints over chunks 301..420 (the even, scored chunks both runs have), as T3 counted 301..its end.
- Seen before this note, disclosed: on 302..400 that measure is Bw 168.4, B 194.6, Bw - B -26.2. The four-level primary
  (+26.7) and 7-1 + 7-4 (-17.9) at n 10 are in the data log above.
- Verdict wording: "meets the registered rule" / "does not meet the registered rule", with "one run per arm" and "the
  drift check used 2 checkpoints". |Bd - B| is recomputed from the Bd rows (48.2, asserted). The script also prints the
  registered secondary "archive x per level per round" (front best / from-start best0 / flags per self_d file).
- 12/09 01:06: B ck450 T4SET 1181.6 (0 clears, stuck 24 of 96; per level 700 / 1325 / 1438 / 1263), B's highest T4SET
  of 360..450. Pick greedy 915.7, t20 1115.2 (0 clears, stall 7/32 = 0.219). It is above the median, so it is dropped,
  and adding it moves the pooled median back to 0.094 (pool 59): B ck290 is kept again, sits in B ck150's band and wins
  on clears. Pick under the full rule now B ck290 (pick_now.log). The knife edge from 12/08 19:05, as expected.
- 12/09 05:34: Bw ck410 T4SET 656.4 (0 clears, died 96, stuck 0), Bw's lowest of 310..410, vs B ck410 828.0: -171.7.
  t4read.py interim (n 11): primary +8.6 (floor 118.1 at n 11), 7-1 + 7-4 -61.2, coached clears per 10 -25.3
  (302..410). For condition 1 at n 12 the ck420 difference would need to exceed about +1,262 (Bw ck420 above ~2,258
  against B's 996.3; no T4SET score so far is above 1,182). Practice: rounds 404 and 408 taught from-start pool stretches
  (best0 7-2 1268 -> 2083, 7-4 1306 -> 1719), taught rows 2,328 -> 2,673, share 0.0153. Bw ck410 pick greedy 634.9,
  t20 686.1 (0 clears; outside the pool).
- 12/09 10:21: B ck460 T4SET 936.4 (0 clears, died 91, stuck 5; per level 596 / 1278 / 1195 / 678). The two pick
  meters did not run: Claude Code stopped meter_ck.sh's shell at ~10:12 for low memory (the guard's public gauntlet on
  B ck460 started alongside it, ~3.8 GB free). The T4SET child finished on its own (563 s, row complete, one line).
  No pick-pool row for ck460, so the pick is unchanged (B ck290). The rerun of the two pick meters waits for an ask
  (standing rule on stopped shells). For Bw ck420: start after its gauntlet ends, T4SET step in the foreground.
- 12/09 15:52: **The read (t4read.py at n 12, t4read_final.log).** Bw ck420 T4SET 609.0 (0 clears, died 96, stuck 0;
  meter run in the foreground by hand, t4_Bw420.log, 213 s) vs B ck420 996.3 (3 clears): -387.4. Bw - B on 310..420:
  -43.3, +203.6, +180.4, -360.2, +179.0, +193.4, +252.8, -64.8, -13.0, -261.1, -171.7, -387.4.
  1. Primary -24.4 vs floor 113.1: no. 2. Above max(|Bd - B| 48.2, 113.1): no. 3. 7-1 + 7-4 -105.0, same sign: yes.
  4. Coached SEL clears per 10, 302..420 (60 scored chunks): Bw 176.0, B 198.5, -22.5, not below -32: yes.
  **VERDICT: DOES NOT MEET THE REGISTERED RULE** (n 12, one run per arm; the drift check used 2 checkpoints).
  Per level Bw - B: 7-1 +19.9, 7-2 +20.7, 7-3 +91.9, 7-4 -230.0. T4SET clears summed Bw 21, B 24. Bw's last two
  T4SET scores (656, 609) are its two lowest (then 687 at ck340, 750 at ck400); B's 310..420 range 689-1052.
  Practice side at ck420: archive front best 7-1 2857, 7-2 3161, 7-3 3593, 7-4 2350 (round 1: 1193, 1181, 1426, 1284;
  gain +1066 to +2167); front flags 7-1 51, 7-2 14, 7-3 21, 7-4 0; from-start best0 1502 / 2083 / 3593 / 1719. Taught
  self rows 2,673, self share 0.0149.
  Predictions (12/01) scored: floor 113.1 in 45-140 (point 80); primary -24.4 in -90..+130 (point +20); "helps" 15%:
  did not; erosion past -32 15%: did not (-22.5); archive +100 px 85%: yes; a practice clear 45%: yes (front flags on
  7-1/7-2/7-3, 7-3 from the start at ck320); taught rows 2,673 in 600-8,000 (point 2,500); self share 1.5% in 1-5%
  (point 4%; the 12/02 note's 2% at ~500k rows is the better point). All inside their ranges. The 12/07 re-forecast
  (35% "helps", w8practice) is not scored.
  What follows (amendment 12/07 late, w8practice rule B): the 12/21 pick (P0) sits the exam unless Sean says yes to Q6
  (rule A) before 12/22; the World 8 practice week runs either way. Q6, Q7, Q8 go to Sean in today's text.
