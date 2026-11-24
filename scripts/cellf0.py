"""Fold 0: orientation / place-recognition factors on the CELL candidates of the decode (so far only the retrieved neighbours get them).
A cell centre is not a photo, so it gets the evidence of the K training rows nearest to it:
  orientation: mean cosine between the query's street-grid fingerprint and those rows' fingerprints -> cell weight x exp(a * (c - 1))
  place recognition: mean (or max) over those rows of the query-row descriptor cosine              -> cell weight x v ** b
Decode otherwise as on the leaderboard (neighbours: orientation 10, place recognition 4, nn_temp 0.02, nn_weight 0.7).
  py '' scripts/cellf0.py [--split pseudo/ps_f0_r1_f75.npz] name=<glob or comma list, relative to $ROOT>=<weight per member> ...     (all groups together form the mix)
"""
import os, sys, glob, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
from scipy.spatial import cKDTree
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(int(os.environ.get("THREADS", 16)))
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va); tree = cKDTree(B)
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy()
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30; KC = [int(k) for k in os.environ.get("KC", "4,8,16").split(",")]
args = sys.argv[1:]; SPLIT = None
if args and args[0] == "--split": SPLIT = np.isin(va, np.load(args[1] if os.path.isabs(args[1]) else f"{ROOT}/{args[1]}")["rows"]); args = args[2:]
M = []
for a in args:
    name, src, w = a.split("=")
    for s in src.split(","):
        for f in sorted(glob.glob(s if os.path.isabs(s) else f"{ROOT}/{s}"), key=lambda f: (len(f), f)):
            z = np.load(f); assert np.array_equal(z["va"], va), f"{f} is not a fold-0 member"; cells = z["cells"]; nxy = z["nxy"][:, :K]
            j = torch.cat([torch.cdist(T(nxy[i:i + 512]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K).numpy()
            P = z["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
            w1 = torch.as_tensor(z["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy() * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1).astype(np.float64) ** 4; w1 /= w1.sum(1, keepdims=True)
            fac = {}
            for kc in KC:                                    # evidence of the kc training rows nearest to each cell centre
                rows = tree.query(cells, kc)[1].reshape(len(cells), kc)
                co = np.take_along_axis(Dq @ Dt[rows].mean(1).T, idx, 1)                                  # [nq, TOP] mean cosine of the fingerprints
                v = VP[:, rows.reshape(-1)].reshape(nq, len(cells), kc)
                fac[kc] = (co, np.take_along_axis(v.mean(2), idx, 1).astype(np.float64), np.take_along_axis(v.max(2), idx, 1).astype(np.float64))
            M.append((cells[idx], pc, nxy, w1, float(w), fac))
print(f"{len(M)} members, {nq} fold-0 queries" + ("" if SPLIT is None else f" ({SPLIT.sum()} confident, {(~SPLIT).sum()} hard)"), flush=True)
def dec(a=0.0, b=0.0, kc=8, agg="mean", nnw=NNW):
    pts, ws = [], []
    for c, pc, n, w1, w, fac in M:
        co, vm, vx = fac[kc]; p = pc * np.exp(a * (co - 1)) * (vm if agg == "mean" else vx) ** b; p /= p.sum(1, keepdims=True)
        pts += [c, n]; ws += [p * (1 - nnw) * w, w1 * nnw * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
e0 = dec()
def line(tag, e):
    d = e0 - e; h = "" if SPLIT is None else f" [confident {e[SPLIT].mean():.3f} / hard {e[~SPLIT].mean():.3f}]"
    print(f"  {tag:46s} {e.mean():.3f} km ({d.mean():+.3f} +- {d.std() / np.sqrt(nq):.3f}){h} | median {np.median(e):.3f} | > 5 km {100 * (e > 5).mean():.1f}%", flush=True)
line("no cell factors (leaderboard decode)", e0)
for a in (5, 10, 20, 40): line(f"cells: orientation {a} (8 rows)", dec(a=a))
for b in (2, 4, 8, 16): line(f"cells: place recognition {b}, mean of 8 rows", dec(b=b))
for b in (2, 4, 8, 16): line(f"cells: place recognition {b}, max of 8 rows", dec(b=b, agg="max"))
for kc in KC:
    if kc != 8: line(f"cells: orientation 10, {kc} rows", dec(a=10, kc=kc)); line(f"cells: place recognition 4 max, {kc} rows", dec(b=4, agg="max", kc=kc))
for a, b, agg in ((10, 4, "mean"), (10, 4, "max"), (20, 8, "max"), (10, 8, "max"), (20, 4, "max")): line(f"cells: orientation {a} + place rec. {b} {agg}", dec(a=a, b=b, agg=agg))
for nnw in (0.5, 0.6, 0.8): line(f"nn_weight {nnw}, no cell factors", dec(nnw=nnw)); line(f"nn_weight {nnw}, orientation 10 + place rec. 4 max", dec(a=10, b=4, agg="max", nnw=nnw))
