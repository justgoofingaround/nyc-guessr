"""Put the readers' answers into a submission: for every test query a reader answered with evidence (basis text / landmark, confidence high / medium,
the rule validated on fold 0), the reader's point and borough replace the ensemble's.
  .venv/bin/python hpc/tools/apply_reader.py <base.csv> <out.csv> <map.json> <answers.json> [<answers.json> ...] [--conf high,medium] [--basis text,landmark]
Tiny CSV work: runs on the laptop."""
import sys, json, csv, glob, math, argparse
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("mapf"); ap.add_argument("answers", nargs="+")
ap.add_argument("--conf", default="high,medium"); ap.add_argument("--basis", default="text,landmark")
ap.add_argument("--pmin", type=float, default=0.75, help="the reader's own probability for its borough must be at least this (validation: drops the billboard / chain-store misreads)"); a_ = ap.parse_args()
CONF, BASIS = set(a_.conf.split(",")), set(a_.basis.split(",")); base, out, mapf = a_.base, a_.out, a_.mapf
files = [f for a in a_.answers for f in sorted(glob.glob(a))]
M = json.load(open(mapf)); rows = list(csv.DictReader(open(base))); by = {int(r["sample_id"]): r for r in rows}
B = {"manhattan": "Manhattan", "brooklyn": "Brooklyn", "queens": "Queens", "bronx": "Bronx", "the bronx": "Bronx", "staten island": "Staten Island"}
def hav(a, b, c, d):
    p = math.pi / 180; x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2; return 2 * 6371.0 * math.asin(math.sqrt(x))
seen, used, moved, bchg, bad = 0, 0, [], 0, 0
for f in files:
    for a in json.load(open(f)):
        key = a.get("id", "") + ".jpg"
        if key not in M: bad += 1; continue
        seen += 1; r = by[M[key]]
        if str(a.get("basis", "")).lower() not in BASIS or str(a.get("confidence", "")).lower() not in CONF: continue
        try: pm = max(float(v) for v in a.get("probs", {}).values()) / max(sum(float(v) for v in a.get("probs", {}).values()), 1e-9)
        except Exception: pm = 0.0
        if pm < a_.pmin: continue
        try: lat, lon = float(a["lat"]), float(a["lon"])
        except Exception: bad += 1; continue
        b = B.get(str(a.get("borough", "")).strip().lower())
        if b is None or not (40.45 < lat < 40.95 and -74.3 < lon < -73.65): bad += 1; continue
        moved.append(hav(float(r["latitude"]), float(r["longitude"]), lat, lon)); bchg += b != r["borough"]
        r["latitude"], r["longitude"], r["borough"] = f"{lat:.6f}", f"{lon:.6f}", b; used += 1
with open(out, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
moved.sort()
print(f"{len(files)} answer files, {seen} answers, replaced {used} ({100 * used / max(seen, 1):.0f}%), borough changed {bchg}, unusable {bad}; "
      f"moved: median {moved[len(moved) // 2] if moved else 0:.2f} km, > 1 km {sum(m > 1 for m in moved)}, > 5 km {sum(m > 5 for m in moved)} -> {out}")
