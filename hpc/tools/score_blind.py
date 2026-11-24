"""Score blind borough answers (JSON arrays with id, borough, probs, lat, lon, basis, confidence) against the fold-0 truth.
  .venv/bin/python hpc/tools/score_blind.py <train.csv> <f0_mix.npz> <map.json> <answers.json> [<answers.json> ...]
Tiny: runs on the laptop."""
import sys, json, csv, math
import numpy as np
tr, mixf, mapf = sys.argv[1:4]; rows_csv = list(csv.DictReader(open(tr))); z = np.load(mixf); pos = {int(r): i for i, r in enumerate(z["rows"])}
names = sorted({r["borough"] for r in rows_csv}); order = {}
for i, r in enumerate(z["rows"][:400]): order[int(z["bq"][i])] = rows_csv[int(r)]["borough"]       # index -> name, from the data itself
B = [order[i] for i in range(5)]; M = json.load(open(mapf))
def hav(a, b, c, d):
    p = math.pi / 180; x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2; return 2 * 6371.0 * math.asin(math.sqrt(x))
A = []
for f in sys.argv[4:]: A += json.load(open(f))
R = []
for a in A:
    row = M[a["id"] + ".jpg"]; i = pos[row]; t = rows_csv[row]; tb = t["borough"]; eb = B[int(z["b_xy"][i])]
    d = hav(float(a["lat"]), float(a["lon"]), float(t["latitude"]), float(t["longitude"])) if a.get("lat") else float("nan")
    R.append(dict(id=a["id"], row=row, truth=tb, ens=eb, ens_err=float(z["err"][i]), got=a["borough"], ok=a["borough"] == tb, basis=a.get("basis", "?"), conf=a.get("confidence", "?"), d=d, pt=float(a.get("probs", {}).get(tb, float("nan"))), pmax=max(a.get("probs", {"x": float("nan")}).values()), text=a.get("text", []), clues=a.get("clues", ""), hood=a.get("neighborhood", "")))
def rate(L): return f"{sum(r['ok'] for r in L)}/{len(L)}" + (f" = {100 * sum(r['ok'] for r in L) / len(L):.0f}%" if L else "")
W = [r for r in R if r["ens"] != r["truth"]]; G = [r for r in R if r["ens"] == r["truth"]]
print(f"{len(R)} answers | reader right: {rate(R)} | where the ensemble is WRONG: {rate(W)} (reader names the ensemble's wrong borough: {sum(r['got'] == r['ens'] for r in W)}) | where the ensemble is right: {rate(G)}")
for key in ("basis", "conf"):
    for v in sorted({r[key] for r in R}):
        L = [r for r in R if r[key] == v]; print(f"  {key} {v}: {rate(L)} | ensemble-wrong part {rate([r for r in L if r['ens'] != r['truth']])} | ensemble-right part {rate([r for r in L if r['ens'] == r['truth']])} | median distance of the reader's point {np.median([r['d'] for r in L]):.1f} km (ensemble {np.median([r['ens_err'] for r in L]):.1f})")
ev = [r for r in R if r["basis"] in ("text", "landmark")]
print(f"  with evidence (text or landmark): {len(ev)}/{len(R)}; right {rate(ev)}; reader's point within 2 km: {sum(r['d'] < 2 for r in ev)}, within 5 km: {sum(r['d'] < 5 for r in ev)}")
print(f"  mean probability given to the true borough: {np.nanmean([r['pt'] for r in R]):.2f} (ensemble-wrong {np.nanmean([r['pt'] for r in W]):.2f}, ensemble-right {np.nanmean([r['pt'] for r in G]):.2f}); log loss {-np.nanmean([math.log(max(r['pt'], 1e-3)) for r in R]):.2f} (uniform 1.61)")
print(f"  mean error if the reader's point replaced the ensemble's: all {np.mean([r['d'] for r in R]):.2f} km vs ensemble {np.mean([r['ens_err'] for r in R]):.2f}; evidence only {np.mean([r['d'] if r['basis'] in ('text', 'landmark') else r['ens_err'] for r in R]):.2f}")
if "-v" in sys.argv or True:
    for r in sorted(R, key=lambda r: (r["ens"] == r["truth"], r["id"])):
        print(f"   {r['id']} {'ens WRONG' if r['ens'] != r['truth'] else 'ens right'} truth {r['truth'][:9]:9s} ens {r['ens'][:9]:9s} ({r['ens_err']:5.1f} km) reader {r['got'][:9]:9s} {'OK ' if r['ok'] else 'no '} {r['basis'][:5]:5s} {r['conf'][:4]:4s} p_true {r['pt']:.2f} d {r['d']:5.1f} km | {r['hood'][:28]:28s} | {str(r['text'])[:90]}")
json.dump(R, open(sys.argv[4].replace(".json", "_scored.json"), "w"))
