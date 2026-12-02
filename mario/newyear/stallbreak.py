"""T5 stall breaking at play time (Mario New Year plan; REGISTRATION.md here, committed before the first play).

Policy "unstick(N, temp)": greedy until the attempt has gone N decisions without a new furthest x (g.stuck >= N), then
sampled at `temp` (no learning) until a new furthest x resets g.stuck, then greedy again. Weights frozen, nothing saved.

Greedy is deterministic, so unstick plays exactly like greedy up to the first decision with g.stuck >= N. Pass 1 plays
greedy on every (checkpoint, level, start) and records that decision (switch_at) or None. Pass 2 plays each unstick arm
only on attempts with a switch_at; the others are identical by construction. Comparison is paired per attempt.

Run from mario/scipio with flags.sh sourced (MARIO_STUCK=225), like w7meter.py:
    $PY P:/projects/harry/workbench/t5unstick/t5unstick.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MARIO = Path("P:/projects/cadence-arcade-romulus/mario")
CS_DIR = MARIO / "coldstart"
sys.path[:0] = [str(CS_DIR), str(MARIO / "memory"), str(MARIO / "concepts"), str(MARIO)]
import cs  # noqa: E402
import gamecheck  # noqa: E402  (memory/)
import mem  # noqa: E402
D = mem.D

HERE = Path(__file__).resolve().parent
COACHED = [f"{w}-{s}" for w in range(1, 7) for s in range(1, 5)]
W7 = ["7-1", "7-2", "7-3", "7-4"]
LEVELS = COACHED + W7
assert not any(L.startswith("8-") for L in LEVELS)
STARTS = tuple(cs.SEL8)  # the training SEL starts for 1-6; World 7 PICK (= SEL8, w7meter REGISTRATION)
CKPTS = [("RomulusA", 210), ("RomulusA", 220), ("RomulusA", 230), ("RomulusB", 200), ("RomulusB", 210), ("RomulusB", 220)]
N = 40
ARMS = {"t05": 0.05, "t20": 0.2}


def ck_path(run, k):
    return CS_DIR / "runs" / run / f"{run}_ck{k:04d}.npz"


def seed_of(level, start):
    return 7000 + 100 * LEVELS.index(level) + start  # fixed per attempt, the same for every checkpoint and arm


class Unstick:
    """Wraps a greedy MemPlayer; samples while the game's stuck counter is at or past N (read through the cb hook)."""

    def __init__(self, pl, n, temp):
        self.pl, self.n, self.temp, self.g = pl, n, temp, None
        self.senses, self.xkey, self.xamp = pl.senses, pl.xkey, pl.xamp

    def begin(self, seed=0):
        self.pl.begin(seed); self.g = None

    def act(self, o):
        if self.g is None or self.g.stuck < self.n:
            return self.pl.act(o)
        x = o[None].astype(np.float64)
        return int(np.asarray(self.pl.b.act(x, temperature=self.temp)).reshape(-1)[0])

    def end(self, o, outcome):
        self.pl.end(o, outcome)


def play(task):
    """task: policy, level, start, arm (None = greedy). Returns outcome + switch_at (greedy) or n_sampled (arm)."""
    pl = mem._player(task["policy"], "greedy", senses="fabius")
    assert pl.mode == "greedy"
    seen = dict(switch_at=None, sampled=0)
    if task["arm"] is None:
        def cb(g, o, a):
            if seen["switch_at"] is None and g.stuck >= N:
                seen["switch_at"] = g.decisions
        r = mem.play_attempt(pl, task["level"], task["start"], seed=seed_of(task["level"], task["start"]), cb=cb)
    else:
        w = Unstick(pl, N, ARMS[task["arm"]])

        def cb(g, o, a):
            if w.g is not None and g.stuck >= N:
                seen["sampled"] += 1
            w.g = g
        r = mem.play_attempt(w, task["level"], task["start"], seed=seed_of(task["level"], task["start"]), cb=cb)
    return dict(task, max_x=r["max_x"], end=r["end"], decisions=r["decisions"], **seen)


def run_tasks(ex, tasks, out):
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["policy"], r["level"], r["start"], r["arm"]))
    todo = [t for t in tasks if (t["policy"], t["level"], t["start"], t["arm"]) not in done]
    print(f"{len(todo)} attempts to play -> {out.name}", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 64):
        while gamecheck.gaming():
            print("game running: waiting 5 min", flush=True); time.sleep(300)
        res = list(ex.map(play, todo[i:i + 64], chunksize=1))
        with open(out, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        print(f"  {i + len(res)}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)


def main():
    assert D.STUCK == 225 and D.MAX_DECISIONS == 900, (D.STUCK, D.MAX_DECISIONS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ex = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=cs.worker_init, initargs=(None,))
    try:
        greedy = [dict(policy=str(ck_path(r, k)), run=r, chunk=k, level=L, start=s, arm=None) for r, k in CKPTS for L in LEVELS for s in STARTS]
        run_tasks(ex, greedy, HERE / "greedy.jsonl")
        g = [json.loads(line) for line in (HERE / "greedy.jsonl").read_text().splitlines()]
        check = g[::67][:20]  # determinism check (review 12/01 FIX 3): replay, halt on any difference
        again = list(ex.map(play, [{k: r[k] for k in ("policy", "run", "chunk", "level", "start", "arm")} for r in check], chunksize=1))
        bad = [(a["level"], a["start"], a["chunk"]) for a, b in zip(check, again) if (a["max_x"], a["end"], a["decisions"]) != (b["max_x"], b["end"], b["decisions"])]
        (HERE / "determinism.json").write_text(json.dumps(dict(replayed=len(check), differ=bad), indent=1))
        if bad:
            sys.exit(f"greedy not deterministic on {bad}: halting before the arms")
        print(f"determinism: {len(check)} greedy attempts replayed identically", flush=True)
        stalled = [r for r in g if r["switch_at"] is not None]
        print(f"greedy: {len(g)} attempts, {len(stalled)} reach stuck {N}", flush=True)
        for arm in ARMS:
            tasks = [dict(policy=r["policy"], run=r["run"], chunk=r["chunk"], level=r["level"], start=r["start"], arm=arm) for r in stalled]
            run_tasks(ex, tasks, HERE / f"arm_{arm}.jsonl")
    finally:
        ex.shutdown()


if __name__ == "__main__":
    main()
