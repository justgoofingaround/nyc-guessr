"""Pseudo labels from the gated decode (f100 npz) with the reader replacements on top (conf 1.0), top FRAC by confidence.
  py '' scripts/mk_pseudo_reader.py <f100.npz> <replaced.json> <out.npz> [frac]"""
import os, sys, json, numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
import geo_features as gf, geo_heads as gh
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
z = np.load(sys.argv[1]); rows, xy, conf = z["rows"].copy(), z["xy"].copy(), z["conf"].copy(); pos = {int(r): i for i, r in enumerate(rows)}
R = json.load(open(sys.argv[2])); frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75
for a in R:
    i = pos[int(a["row"])]; xy[i] = frame.to_xy(np.array([a["lat"]]), np.array([a["lon"]]))[0]; conf[i] = 1.0
k = int(round(frac * len(rows))); o = np.argsort(-conf)[:k]
np.savez(sys.argv[3], rows=rows[o], xy=xy[o].astype(np.float32), conf=conf[o].astype(np.float32))
print(f"{len(R)} reader replacements; kept {k} of {len(rows)} (confidence >= {conf[o].min():.3f}) -> {sys.argv[3]}")
