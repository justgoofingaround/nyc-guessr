"""Region gate from reader answers on the test set: every candidate (train point or cell centre) of every member gets x P_reader(borough of its nearest
train point)^g in predict_ens.py --gate_dir. Queries without an answer get a uniform row (no effect).
  py '' scripts/mk_reader_gate.py <answers.json: [{"row": test row, "probs": [5, gh.BOROUGHS order]}]> <out_dir>   -> <out_dir>/m0.npz"""
import os, sys, json
import numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
import geo_features as gf, geo_heads as gh
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32); bt = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
A = json.load(open(sys.argv[1])); nq = 7908; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
P = np.full((nq, len(xy)), 0.2, dtype=np.float32)
for a in A:
    p = np.asarray(a["probs"], dtype=np.float64); p = np.clip(p, 1e-3, None); p /= p.sum(); P[int(a["row"])] = p[bt].astype(np.float32)
np.savez(os.path.join(out, "m0.npz"), cells=xy, P=P)
print(f"gate: {len(A)} answered queries of {nq}, {len(xy)} regions (train points) -> {out}/m0.npz ({P.nbytes / 1e6:.0f} MB)")
