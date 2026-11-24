"""Fold 0: what do groups of saved members (same fold, own cells + neighbours) add to a base mix? Decode as on the leaderboard:
orientation 10 + place recognition 4 on the neighbours, nn_temp 0.02, nn_weight 0.7 (plain decode in brackets).
  py '' scripts/mixf0.py [--split pseudo/ps_f0_r1_f75.npz] [--base A,B] name=<glob or comma list, relative to $ROOT>=<weight per member> ...
--base: comma list of group names that form the base (default: the six frozen 8x8 heads frozen/six8_cv/m0..m5 at x1, named H)
Every group is reported alone, and added to the base (paired difference +- standard error).
"""
import os, sys, glob, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(int(os.environ.get("THREADS", 10)))
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va)
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy()
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30; CACHE = {}
def member(path):
    if path not in CACHE:
        z = np.load(path); assert np.array_equal(z["va"], va), f"{path} is not a fold-0 member"; m = {k: z[k] for k in ("P", "cells", "sim", "nxy")}
        j = torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K).numpy()
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        w0 = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy()
        w1 = w0 * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1).astype(np.float64) ** 4; w1 /= w1.sum(1, keepdims=True)
        CACHE[path] = (m["cells"][idx], pc, m["nxy"][:, :K], w0, w1)
    return CACHE[path]
def dec(spec, factors=True, nnw=NNW):
    pts, ws = [], []
    for path, w in spec:
        c, pc, n, w0, w1 = member(path); pts += [c, n]; ws += [pc * (1 - nnw) * w, (w1 if factors else w0) * nnw * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
args = sys.argv[1:]; base_names = ["H"]; SPLIT = None
if args and args[0] == "--split":      # npz with rows = the CONFIDENT fold-0 queries (pseudo-label file); errors are then also given for them and for the other (hard) queries
    SPLIT = np.isin(va, np.load(args[1] if os.path.isabs(args[1]) else f"{ROOT}/{args[1]}")["rows"]); args = args[2:]
H2 = lambda e: "" if SPLIT is None else f" [confident {e[SPLIT].mean():.3f} / hard {e[~SPLIT].mean():.3f}]"
if args and args[0] == "--base": base_names = [b for b in args[1].split(",") if b]; args = args[2:]
G = {"H": [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)]}
for a in args:
    name, src, w = a.split("="); files = []
    for s in src.split(","):
        s = s if os.path.isabs(s) else f"{ROOT}/{s}"; files += sorted(glob.glob(s), key=lambda f: (len(f), f))
    if not files: print(f"skip {name}: nothing matches {src}", flush=True); continue
    G[name] = [(f, float(w)) for f in files]
S = lambda e: f"{e.mean():.3f} km (plain {{}}) | median {np.median(e):.3f} | > 5 km {100 * (e > 5).mean():.1f}%"
base = [m for b in base_names for m in G[b]]; e0 = dec(base); print(f"base {'+'.join(base_names)} ({len(base)} members): " + S(e0).format(f"{dec(base, False).mean():.3f}") + H2(e0) + ("" if SPLIT is None else f" | {SPLIT.sum()} confident, {(~SPLIT).sum()} hard queries"), flush=True)
for name, spec in G.items():
    if name in base_names: continue
    singles = [dec([(f, 1.0)]).mean() for f, _ in spec]; ea = dec(spec); e = dec(base + spec); d = e0 - e
    print(f"[{name}] {len(spec)} members x{spec[0][1]:g}: singles " + " ".join(f"{s:.3f}" for s in singles) + f" (cells only {np.mean([dec([(f, 1.0)], nnw=0.0).mean() for f, _ in spec]):.3f}, neighbours only {np.mean([dec([(f, 1.0)], nnw=0.999).mean() for f, _ in spec]):.3f})"
          f" | group alone {ea.mean():.3f}{H2(ea)} (plain {dec(spec, False).mean():.3f}) | base + group: {e.mean():.3f}{H2(e)} ({d.mean():+.3f} +- {d.std() / np.sqrt(nq):.3f}), plain {dec(base + spec, False).mean():.3f}, > 5 km {100 * (e > 5).mean():.1f}%", flush=True)
