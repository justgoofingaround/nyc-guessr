"""Borough + LOCATION gate from reader answers on the test set (extends mk_reader_gate.py). Every candidate (train point or cell centre) of every
member gets x P[query, nearest train point] in predict_ens.py --gate_dir, with
    P = P_reader(borough of the point) * (floor + (1 - floor) * exp(-distance(point, reader's lat/lon) / lam))
so the model's own candidates near the reader's point are preferred; if the model has no mass there, nothing changes (all factors ~ floor).
(lam km, floor) per answer kind, env "lam,floor" or 0 = borough only:
    SP_EV  basis text / landmark            default 1.5,0.1  (validation: reader point median 0.33 km from the truth when it fails the
                                                               replacement rule, model 4.1 km; but 38% of them are > 3 km off)
    SP_HM  basis style, confidence high/med default 3,0.4
    SP_LO  basis style, confidence low      default 0 (off; reader point median 3.9 km, model 1.9 km)
Queries without an answer get a uniform row (no effect).
  py '' final/mk_reader_gate_sp.py <out_dir> <chunk.json> [<chunk.json> ...]   (chunks from final/reader_gate_json_sp.py) -> <out_dir>/m0.npz"""
import os, sys, json
import numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "core"))
import geo_features as gf, geo_heads as gh
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32); bt = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values


def par(k, d):
    v = os.environ.get(k, d).strip()
    if v in ("", "0", "off"): return None
    lam, floor = (float(x) for x in v.split(",")); return lam, floor


SP = {"e": par("SP_EV", "1.5,0.1"), "h": par("SP_HM", "3,0.4"), "l": par("SP_LO", "0")}
out = sys.argv[1]; A = [r for f in sys.argv[2:] for r in json.load(open(f))]; nq = 7908; os.makedirs(out, exist_ok=True)
if not A: sys.exit("no reader answers found in " + " ".join(sys.argv[2:]))
P = np.full((nq, len(xy)), 0.2, dtype=np.float32); n = {"e": 0, "h": 0, "l": 0, "no_point": 0}
for row_id, *probs, lat, lon, kind in [(r[0], *r[1:6], r[6], r[7], r[8]) for r in A]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-3, None); p /= p.sum(); row = p[bt]; s = SP[kind]
    if s and lat is not None and 40.45 < lat < 40.95 and -74.30 < lon < -73.65:
        r = frame.to_xy(np.array([lat]), np.array([lon]))[0]; d = np.linalg.norm(xy - r, axis=1)
        row = row * (s[1] + (1 - s[1]) * np.exp(-d / s[0])); n[kind] += 1
    elif s: n["no_point"] += 1
    P[int(row_id)] = row.astype(np.float32)
np.savez(os.path.join(out, "m0.npz"), cells=xy, P=P)
print(f"location gate: {len(A)} answers; location factor on evidence {n['e']}, style high/med {n['h']}, style low {n['l']}, "
      f"no usable point {n['no_point']}; (lam, floor) e/h/l {SP['e']} {SP['h']} {SP['l']} -> {out}/m0.npz")
