# The registered T4 read (t4practice/PLAN.md "Read", amendment 12/05, amendment 12/07 late, note 12/09 01:00). Run at
# Bw ck420 or on 12/18 with what exists, whichever comes first. Reads only: w7meter/results_t4_t20_r3.jsonl (T4SET,
# t20 x 3), the history.jsonl of RomulusB and RomulusBw, RomulusBw's self_dNNNN.json, floor.json. Changes nothing.
#   python t4read.py           (prints the verdict only at n 12)
#   python t4read.py --final   (12/18 with fewer than 12 common checkpoints)
import json, math, sys, glob, os
RUNS = "P:/projects/cadence-arcade-romulus/mario/coldstart/runs"
W = "P:/projects/harry/workbench"
CKS = list(range(310, 421, 10))                   # pinned: the 12 common 10th checkpoints 310..420 (amendment 12/05)
T4SET = [40, 41, 82, 83, 89, 91, 128, 130]
ERODE = -32                                       # coached SEL clears per 10 scored checkpoints: "not below -32" passes
NEW = ("7-1", "7-4")                              # the new layouts

t4 = {}
for l in open(f"{W}/w7meter/results_t4_t20_r3.jsonl"):
    r = json.loads(l)
    k = (r["run"], r["chunk"])
    assert k not in t4, f"duplicate T4SET row {k}"
    t4[k] = r
def xs(r, levels=None): return [x for lv, v in r["levels"].items() if levels is None or lv in levels for x in v["x"]]
def mean(a): return sum(a) / len(a)
def ok(r):  # every row the read uses was scored the registered way: set t4, t20, 3 reps, the 8 T4SET starts, 24 per level
    assert r["set"] == "t4" and r["policy"] == "t20" and r["reps"] == 3 and r["starts"] == T4SET, f"{r['run']} ck{r['chunk']} not T4SET t20 x 3"
    assert sorted(r["levels"]) == ["7-1", "7-2", "7-3", "7-4"] and all(len(v["x"]) == 24 for v in r["levels"].values()), f"{r['run']} ck{r['chunk']} attempts"
    return r

# |Bd - B| over the only two common checkpoints 310, 320 (amendment 12/05; data log 12/05 16:35 says 48.2)
BD_B = abs(mean([mean(xs(ok(t4[("RomulusBd", c)]))) - mean(xs(ok(t4[("RomulusB", c)]))) for c in (310, 320)]))
assert abs(BD_B - 48.2) < 0.1, f"|Bd-B| {BD_B:.1f}, logged 48.2"

common = [c for c in CKS if ("RomulusBw", c) in t4 and ("RomulusB", c) in t4]
for c in common: ok(t4[("RomulusBw", c)]); ok(t4[("RomulusB", c)])
n = len(common)
floor = json.load(open(f"{W}/t4practice/floor.json"))
s = floor["s"]; fl = 2 * s * math.sqrt(2) / math.sqrt(n)
assert abs(fl - floor["floor_by_n"][str(n)]) < 0.1, "floor formula disagrees with floor.json"
d4 = [mean(xs(t4[("RomulusBw", c)])) - mean(xs(t4[("RomulusB", c)])) for c in common]
dnew = [mean(xs(t4[("RomulusBw", c)], NEW)) - mean(xs(t4[("RomulusB", c)], NEW)) for c in common]  # 48 attempts each side
prim, pnew = mean(d4), mean(dnew)
print(f"T4 read, common checkpoints {common[0]}..{common[-1]}: n {n} of 12")
for c, a, b in zip(common, d4, dnew):
    print(f"  ck{c}: Bw {mean(xs(t4[('RomulusBw', c)])):7.1f}  B {mean(xs(t4[('RomulusB', c)])):7.1f}  Bw-B {a:+7.1f}"
          f"  7-1+7-4 {b:+7.1f}  clears Bw {t4[('RomulusBw', c)]['clears']} B {t4[('RomulusB', c)]['clears']}")
print(f"primary (four levels) Bw-B mean {prim:+.1f}; floor 2 x {s} x sqrt(2) / sqrt({n}) = {fl:.1f}")
print(f"7-1 + 7-4 Bw-B mean {pnew:+.1f} (pooled attempts of the two new layouts; decides only through condition 3)")
for lv in ("7-1", "7-2", "7-3", "7-4"):
    print(f"  {lv}: Bw-B mean {mean([mean(xs(t4[('RomulusBw', c)], (lv,))) - mean(xs(t4[('RomulusB', c)], (lv,))) for c in common]):+.1f}")
print(f"T4SET clears summed: Bw {sum(t4[('RomulusBw', c)]['clears'] for c in common)}, B {sum(t4[('RomulusB', c)]['clears'] for c in common)}")

# coached SEL clears per 10 scored checkpoints, window 301..last common checkpoint (history.jsonl "solo" flags, 24 levels)
def hist(run):
    h = {}
    for l in open(f"{RUNS}/{run}/history.jsonl"):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue      # a torn last line of a live file
        assert r["chunk"] not in h, f"{run} duplicate history chunk {r['chunk']}"
        h[r["chunk"]] = r
    return h
hB, hW = hist("RomulusB"), hist("RomulusBw")
last = common[-1]
sc = [c for c in range(301, last + 1) if "solo" in hB.get(c, {}) and "solo" in hW.get(c, {})]
def clears(r): return sum(v["flags"] for v in r["solo"].values())
assert all(len(hB[c]["solo"]) == 24 and len(hW[c]["solo"]) == 24 for c in sc), "a scored chunk without 24 coached levels"
cB, cW = 10 * mean([clears(hB[c]) for c in sc]), 10 * mean([clears(hW[c]) for c in sc])
print(f"coached SEL clears per 10 scored checkpoints, window 301..{last}: scored chunks {sc[0]}..{sc[-1]} ({len(sc)} common): "
      f"Bw {cW:.1f}  B {cB:.1f}  Bw-B {cW - cB:+.1f}")

c1 = prim > fl
c2 = prim > max(BD_B, fl)
c3 = (pnew > 0) == (prim > 0) and pnew != 0
c4 = (cW - cB) >= ERODE
print(f"1. primary above the floor: {c1} ({prim:+.1f} vs {fl:.1f})")
print(f"2. above max(|Bd-B| {BD_B:.1f} (the drift check used 2 checkpoints), floor {fl:.1f}): {c2}")
print(f"3. 7-1 + 7-4 same sign as the primary: {c3} ({pnew:+.1f} vs {prim:+.1f})")
print(f"4. coached clears not below {ERODE}: {c4} ({cW - cB:+.1f})")

# practice side (scored at the read point) and the registered secondary "archive x per level per round"
hp = hW[max(c for c in hW if c <= last)]["self"]
r1 = hW[304]["self"]["best"]                      # round 1 (ck304) set the archive, taught nothing
gain = {lv: hp["best"][lv] - r1[lv] for lv in r1}
files = sorted(f for f in glob.glob(f"{RUNS}/RomulusBw/self_d*.json") if int(os.path.basename(f)[6:10]) <= last)
print("archive per round (front best / from-start best0 / flags):")
for f in files:
    a = json.load(open(f))["arch"]
    print(f"  {os.path.basename(f)[5:10]}: " + "  ".join(f"{lv} {a[lv]['best']}/{a[lv]['best0']}/{a[lv]['flags']}" for lv in sorted(a)))
arch = json.load(open(files[-1]))["arch"]
fl_ = {lv: arch[lv]["flags"] for lv in arch}
print(f"practice at ck{last}: best {hp['best']}, round-1 best {r1}, gain {gain}")
print(f"  a level 100+ px above its round-1 best: {any(g >= 100 for g in gain.values())}")
print(f"  any practice clear: archive flags {fl_} (front, stitched across rounds) -> {any(fl_.values())}; from-start best0 "
      f"{ {lv: arch[lv]['best0'] for lv in arch} } (7-3's from-start pool clear at ck320, data log 12/06 06:50)")
print(f"  taught self rows {hp['rows']} (predicted 2,500, 80% 600-8,000); self share {hp['share']:.4f} (predicted 4%, 1%-5%)")

if n == 12 or "--final" in sys.argv:
    label = 'MEETS THE REGISTERED RULE ("helps")' if c1 and c2 and c3 and c4 else "DOES NOT MEET THE REGISTERED RULE"
    print(f"VERDICT: {label} (n {n}, one run per arm; the drift check used 2 checkpoints)")
else:
    print(f"interim: n {n} of 12, no verdict (the read is at Bw ck420 or 12/18; on 12/18 run with --final)")
