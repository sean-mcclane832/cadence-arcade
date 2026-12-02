"""World 7 meter (T2, Mario New Year plan; REGISTRATION.md here, committed before the first play).

Plays 7-1..7-4 from a fixed start set (PICK = cs.SEL8, or REPORT) with the exam policy (greedy, frozen, mem.episode
kind "act", senses fabius) on every 10th checkpoint of the given runs from --from on. Idempotent: checkpoints already in
the output file are skipped. One JSON line per checkpoint. Never plays World 8.

Run from the Romulus worktree's scipio/ folder with flags.sh sourced (MARIO_STUCK=225, CPU backend):
    source flags.sh && $SCIPIO_PY P:/projects/harry/workbench/w7meter/w7meter.py --runs RomulusA,RomulusB
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

MARIO = Path("P:/projects/cadence-arcade-romulus/mario")
CS_DIR = MARIO / "coldstart"
sys.path[:0] = [str(CS_DIR), str(MARIO / "memory"), str(MARIO / "concepts"), str(MARIO)]
import cs  # noqa: E402
import gamecheck  # noqa: E402  (memory/)
import mem  # noqa: E402
D = mem.D  # dagger: STUCK, MAX_DECISIONS

HERE = Path(__file__).resolve().parent
LEVELS = ("7-1", "7-2", "7-3", "7-4")
SETS = {"pick": tuple(cs.SEL8), "report": (32, 33, 34, 35, 97, 99, 136, 138)}
assert set(SETS["report"]) <= set(mem.C.HELD) and not set(SETS["report"]) & set(SETS["pick"])
assert all(not L.startswith("8-") for L in LEVELS)


def ckpts(run, every, first, only):
    d = CS_DIR / "runs" / run
    out = []
    for p in sorted(d.glob(f"{run}_ck[0-9][0-9][0-9][0-9].npz")):
        k = int(re.search(r"_ck(\d{4})\.npz$", p.name).group(1))
        if (only and k in only) or (not only and k >= first and k % every == 0):
            out.append((k, p))
    return out


def startcheck():
    """Pre-flight (review 12/01 FIX 2): NOOP from reset on each World 7 level up to the largest start; any start at or
    past the frame the game ends (an enemy reaching idle Mario) is unplayable. Same logic as coldstart/startcheck.py."""
    from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
    need = max(max(SETS["pick"]), max(SETS["report"])) + 1
    out = {}
    for L in LEVELS:
        env = SuperMarioBrosEnv(rom_mode="vanilla", lost_levels=False, target=tuple(int(v) for v in L.split("-")))
        env.reset(); dead_at = None
        for f in range(1, need + 1):
            _, _, done, _ = env.step(0)
            if done:
                dead_at = f; break
        env.close()
        bad = {k: sorted(s for s in v if dead_at is not None and s >= dead_at) for k, v in SETS.items()}
        out[L] = dict(idle_frames_checked=need, game_ends_at=dead_at, bad_starts=bad)
        print(L, out[L], flush=True)
    (HERE / "startcheck.json").write_text(json.dumps(out, indent=1))


def selftest(path):
    """Pre-flight (review 12/01 FIX 1): one attempt played in a fresh worker, then 20 other attempts in the same worker,
    then the first attempt again. Greedy act must not carry anything over: same actions, max_x and end."""
    T = dict(policy=str(path), kind="act", level="7-3", start=9, senses="fabius")
    others = [dict(T, level=L, start=s) for L in LEVELS for s in SETS["pick"]][:20]
    ex = ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=cs.worker_init, initargs=(None,))
    try:
        res = list(ex.map(mem.episode, [T] + others + [T], chunksize=1))
    finally:
        ex.shutdown()
    a, b = res[0], res[-1]
    same = a["actions"] == b["actions"] and a["max_x"] == b["max_x"] and a["end"] == b["end"]
    rec = dict(ckpt=Path(path).name, task=dict(level=T["level"], start=T["start"]), first=dict(max_x=a["max_x"], end=a["end"], n=len(a["actions"])),
               last=dict(max_x=b["max_x"], end=b["end"], n=len(b["actions"])), between=len(others), identical=same)
    (HERE / "selftest.json").write_text(json.dumps(rec, indent=1))
    print(rec, flush=True)
    return same


def main():
    assert D.STUCK == 225 and D.MAX_DECISIONS == 900, (D.STUCK, D.MAX_DECISIONS)  # flags.sh env (review 12/01 FIX 6)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="RomulusA,RomulusB")
    ap.add_argument("--set", choices=sorted(SETS), default="pick")
    ap.add_argument("--from", dest="first", type=int, default=100)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--only", default="", help="comma list of chunks (REPORT plays of the pick and runner-up)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--startcheck", action="store_true", help="pre-flight: are all PICK/REPORT starts playable on 7-x")
    ap.add_argument("--selftest", default=None, help="pre-flight: checkpoint path; same attempt fresh and after 20 others")
    args = ap.parse_args()
    if args.startcheck:
        return startcheck()
    if args.selftest:
        return None if selftest(args.selftest) else sys.exit("selftest: attempts differ")
    out = Path(args.out) if args.out else HERE / f"results_{args.set}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["run"], r["chunk"]))
    only = {int(v) for v in args.only.split(",") if v.strip()}
    starts = SETS[args.set]
    todo = [(run, k, p) for run in args.runs.split(",") for k, p in ckpts(run, args.every, args.first, only) if (run, k) not in done]
    print(f"{len(todo)} checkpoints to play on {args.set} ({len(starts)} starts x {len(LEVELS)} levels)", flush=True)
    ex = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=cs.worker_init, initargs=(None,))
    try:
        play(ex, todo, starts, args, out)
    finally:
        ex.shutdown()


def play(ex, todo, starts, args, out):
    for run, k, p in todo:
        while gamecheck.gaming():  # Normal priority would lag a game (HOI4 sessions): wait it out between checkpoints
            print("game running: waiting 5 min", flush=True); time.sleep(300)
        t0 = time.time()
        tasks = [dict(policy=str(p), kind="act", level=L, start=s, senses="fabius") for L in LEVELS for s in starts]
        res = list(ex.map(mem.episode, tasks, chunksize=1))
        per = {}
        for i, L in enumerate(LEVELS):
            ev = res[i * len(starts):(i + 1) * len(starts)]
            per[L] = dict(x=[r["max_x"] for r in ev], end=[r["end"] for r in ev],
                          mean=sum(r["max_x"] for r in ev) / len(ev), flags=sum(r["end"] == "flag" for r in ev))  # unrounded (FIX 5)
        ends = [e for L in LEVELS for e in per[L]["end"]]
        rec = dict(run=run, chunk=k, ckpt=p.name, mtime=round(p.stat().st_mtime), set=args.set, starts=list(starts),
                   mean_x=sum(per[L]["mean"] for L in LEVELS) / len(LEVELS),
                   clears=ends.count("flag"), died=ends.count("died"), stuck=ends.count("stuck"),
                   stall_share=round(ends.count("stuck") / len(ends), 3), levels=per, secs=round(time.time() - t0))
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{run} ck{k}: mean_x {rec['mean_x']:.1f} clears {rec['clears']} died {rec['died']} stuck {rec['stuck']} ({rec['secs']} s)", flush=True)


if __name__ == "__main__":
    main()
