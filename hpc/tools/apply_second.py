"""Replace a prediction where the FIRST and the SECOND (independent) reader agree: both cite text / a landmark, same borough, points within
--maxd km -> the midpoint of the two points and the agreed borough. Everything else stays as in the base CSV (e.g. sp6).
  .venv/bin/python hpc/tools/apply_second.py <base.csv> <out.csv> [--maxd 1.0] [--work ~/nycg_second]"""
import os, sys, csv, json, glob, math, argparse
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--maxd", type=float, default=1.0)
ap.add_argument("--work", default="~/nycg_second"); a = ap.parse_args(); W = os.path.expanduser(a.work)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]


def hv(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(math.radians, [la1, lo1, la2, lo2])
    return 6371 * 2 * math.asin(math.sqrt(math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2))


def info(x):
    try: lat, lon = float(x["lat"]), float(x["lon"])
    except (KeyError, TypeError, ValueError): return None
    p = x.get("probs", {}); bor = max(B, key=lambda b: float(p.get(b, 0) or 0)) if p else x.get("borough")
    if not (40.45 < lat < 40.95 and -74.30 < lon < -73.65): return None
    return lat, lon, bor, x.get("basis"), x.get("confidence")


M1 = json.load(open(os.path.join(REPO, "reader/test123_map.json"))); first = {}
for f in glob.glob(os.path.join(REPO, "reader/test1_answers_[0-3]*.json")):
    for x in json.load(open(f)):
        if x.get("id", "") + ".jpg" in M1: first[x["id"]] = x
K = json.load(open(os.path.join(W, "map.json"))); second = {}
for f in glob.glob(os.path.join(W, "answers_*.json")):
    try: second.update({x["id"]: x for x in json.load(open(f))})
    except Exception as e: print("skip unreadable", f, e)
rows = list(csv.DictReader(open(a.base))); by = {int(r["sample_id"]): r for r in rows}
n2 = agree = 0; moved = []
for s, k in K.items():
    x2 = second.get(s[:-4]); x1 = first.get(k["first"])
    if not x2 or not x1: continue
    n2 += 1; i1, i2 = info(x1), info(x2)
    if not i1 or not i2 or i2[3] not in ("text", "landmark") or i1[2] != i2[2] or hv(i1[0], i1[1], i2[0], i2[1]) > a.maxd: continue
    agree += 1; r = by[k["row"]]; lat, lon = (i1[0] + i2[0]) / 2, (i1[1] + i2[1]) / 2
    moved.append(hv(float(r["latitude"]), float(r["longitude"]), lat, lon)); r["latitude"], r["longitude"], r["borough"] = f"{lat:.6f}", f"{lon:.6f}", i1[2]
w = csv.DictWriter(open(a.out, "w", newline=""), fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
moved.sort(); big = sum(m > 1 for m in moved)
print(f"second answers {n2} of {len(K)} photos; both readers agree (evidence, same borough, <= {a.maxd} km): {agree} -> replaced; "
      f"moved > 1 km: {big}, median move {moved[len(moved) // 2] if moved else 0:.2f} km -> {a.out} ({len(rows)} rows)")
