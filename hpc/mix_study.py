"""Fold-0 mixing study on saved members: what does each candidate add to a base mix, and at which weight?

  python hpc/mix_study.py --dir <folder with six/m*.npz and m9xx.npz> [--base six] [--cands m963 m921 ...]

Decoder = scripts/predict_ens.py decode_members (weighted geometric median over every member's top cells and neighbours).
"""
import os, sys, argparse, itertools, glob, re
import numpy as np, pandas as pd, torch
ROOT = os.environ.get("ROOT", f"/scratch/{os.environ.get('USER', 'x')}/nycg")
CODE = os.environ.get("CODE", f"{ROOT}/code"); sys.path.insert(0, CODE)
import geo_heads as gh
DATA = os.environ.get("DATA_DIR", f"{ROOT}/data")
df = pd.read_csv(f"{DATA}/train.csv"); frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy_all = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro_all = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values

def load(path):
    z = np.load(path); return {k: z[k] for k in ("cells", "P", "sim", "nxy", "tr", "va") if k in z.files}

def parts(m, nnw=0.7, nn_temp=0.05, top=30, k=32):
    P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :top]; pc = np.take_along_axis(P, idx, 1); pc = pc / pc.sum(1, keepdims=True)
    wn = torch.as_tensor(m["sim"][:, :k].astype(np.float64) / nn_temp).softmax(-1).numpy()
    return [m["cells"][idx], m["nxy"][:, :k]], [pc * (1 - nnw), wn * nnw]

class Study:
    def __init__(self, members):
        self.M = members; n0 = next(iter(members)); self.va, self.tr = members[n0]["va"], members[n0]["tr"]
        for n, m in members.items(): assert np.array_equal(m["va"], self.va), f"{n}: other fold"
        self.Y, self.Ytr, self.Btr = xy_all[self.va], xy_all[self.tr], boro_all[self.tr]; self.cache = {}
    def part(self, n, **kw):
        key = (n, tuple(sorted(kw.items())))
        if key not in self.cache: self.cache[key] = parts(self.M[n], **kw)
        return self.cache[key]
    def pred(self, wts, **kw):
        pts, ws = [], []
        for n, w in wts.items():
            if w <= 0: continue
            p, q = self.part(n, **kw); pts += p; ws += [x * w for x in q]
        return gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1))
    def km(self, wts, **kw): return np.linalg.norm(self.pred(wts, **kw) - self.Y, axis=1)
    def line(self, wts, **kw):
        p = self.pred(wts, **kw); k = np.linalg.norm(p - self.Y, axis=1)
        s = gh.score(boro_all[self.va], gh.borough_from_xy(p, self.Ytr, self.Btr).argmax(1), k)
        return f"{s['score']:.4f} | {k.mean():.3f} km | median {np.median(k):.3f} | >5 km {100 * (k > 5).mean():4.1f}% | >10 km {100 * (k > 10).mean():4.1f}% | F1 {s['macro_f1']:.3f}"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--base", default="six")
    ap.add_argument("--cands", nargs="*"); ap.add_argument("--base_n", type=int, default=12)
    a = ap.parse_args()
    M = {}
    for f in sorted(glob.glob(f"{a.dir}/{a.base}/m*.npz"), key=lambda f: int(re.search(r"m(\d+)\.npz", f).group(1)))[:a.base_n]:
        M["f" + re.search(r"m(\d+)\.npz", f).group(1)] = load(f)
    base = {n: 1.0 for n in M}
    for f in sorted(glob.glob(f"{a.dir}/m*.npz")):
        n = os.path.basename(f)[:-4]
        if a.cands is None or n in a.cands: M[n] = load(f)
    S = Study(M); cands = [n for n in M if n not in base]
    print(f"{len(base)} base members, candidates {cands}, {len(S.va)} validation rows\n")
    print(f"base ({len(base)} frozen x1)                 {S.line(base)}")
    b0 = S.km(base).mean()
    print("\n== each candidate alone, and added to the base at weight w (mean km; delta vs base)")
    for n in cands:
        row = [f"{S.km({**base, n: w}).mean():.3f}" for w in (1, 2, 3, 4, 6, 9)]
        print(f"  {n}: alone {S.km({n: 1.0}).mean():.3f} | +w1 {row[0]} | w2 {row[1]} | w3 {row[2]} | w4 {row[3]} | w6 {row[4]} | w9 {row[5]}")
