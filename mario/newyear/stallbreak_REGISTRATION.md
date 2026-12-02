# T5 stall breaking at play time, registered 2026-12-01 before any play (Mario New Year plan)

Plan: vault Plans/Mario New Year 2026-12-01.md, T5 (reviewer-deep 12/01 item 4: read on all coached levels plus World 7,
count only if clears rise; #391: sampled play from the start halved a frozen brain's score, so sampling here starts only
after a stall).

## Policy under test: unstick(N, temp)
Greedy until the attempt has gone N = 40 decisions (2.7 s) without a new furthest x, then sampled at `temp` with no
learning (weights frozen, nothing saved) until a new furthest x resets the counter, then greedy again. Two arms, fixed now,
no tuning after data: t05 = temp 0.05 (cgauntlet's default), t20 = temp 0.2. The stuck limit that ends an attempt stays 225.

## Design (paired, cheap)
- Checkpoints: RomulusA ck210, ck220, ck230; RomulusB ck200, ck210, ck220 (the newest 3 of each run, all in the T2 pool).
- Levels: the 24 coached levels 1-1..6-4 and 7-1..7-4. Starts: cs.SEL8 (training SEL; World 7 PICK). 6 x 28 x 8 = 1,344.
- Pass 1: greedy on all 1,344, recording the first decision with stuck >= 40 (switch_at). Greedy is deterministic: greedy
  act calls b.act(greedy=True) and never learn (mem.py 164-165, 176), and Cadence's greedy choice is an argmax with no RNG
  draw (cadence/plasticity.py 489; the RNG is used only on the sampled path, 491); the w7meter selftest replayed one attempt
  identically after 20 others. In-run check: 20 greedy attempts (every 67th of pass 1) are replayed after pass 1 and the
  run halts on any difference in max_x, end or decisions. So unstick is identical to greedy before switch_at, and attempts
  without one are identical by construction.
- Pass 2: each arm on the attempts with a switch_at, sampling seed fixed per (level, start): 7000 + 100 x level index + start.

## Read (registered; amended before any play after reviewer FIX 1, 12/01: a pass must not come from trained levels alone)
For each arm, paired with greedy, coached (1-1..6-4) and World 7 read and reported separately:
- Coached stalled attempts: b = clears by the arm where greedy did not clear; c = greedy clears the arm lost.
- World 7 stalled attempts: d = paired difference in furthest x (arm minus greedy); b7, c7 as b, c on World 7.
- **Pass needs all four:** (1) coached b - c >= 5 and one-sided exact binomial P(X >= b | b + c, 0.5) < 0.05;
  (2) World 7 mean d above zero by at least one standard error of d (the unseen-level test; clears there are too rare to
  count); (3) World 7 clears not down: b7 >= c7; (4) coached stalled-attempt mean furthest x not lower than greedy's by
  more than one standard error of the paired differences.
- If both arms pass, the larger b - c wins (ties: t05, closer to greedy). The winner becomes the exam policy, and the T2
  pool is rescored under it before the 12/21 pick (w7meter REGISTRATION). If neither passes, the exam policy stays greedy.
- Reported beside it, deciding nothing: stuck and died endings per arm, per-world clears, sampled decisions per attempt.

## Predictions (committed before the first play)
- Share of greedy attempts reaching stuck 40: point 0.40, 80% range 0.25-0.60.
- t05: coached b - c point +2, 80% range -4..+10. World 7 mean d point +15 px, 80% range -40..+80. Passes: 10%.
- t20: coached b - c point +1, 80% range -8..+10. World 7 mean d point +20 px, 80% range -60..+100. Passes: 10%.
- Either arm passes: 15%. (Pass odds were 15/15/25% under the first rule; lowered with the stricter rule, before any play.)
- Stuck endings fall by 30%+ in both arms: 70%. Deaths rise in both arms: 75%.

## Run
After the T2 meter finishes (both at Normal priority would crowd 8 cores). From mario/scipio with flags.sh sourced:
`P:/projects/cadence-arcade-romulus/.venv-101/Scripts/python.exe P:/projects/harry/workbench/t5unstick/t5unstick.py > P:/projects/harry/workbench/t5unstick/run.log 2>&1`
Asserts STUCK 225 and MAX_DECISIONS 900. About 1,344 + ~2 x 550 attempts, roughly 2-4 h on 4 workers.
Results: greedy.jsonl, arm_t05.jsonl, arm_t20.jsonl (one line per attempt).
