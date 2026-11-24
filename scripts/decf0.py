"""Fold 0: are the leaderboard decode settings still right for the mix WITH single-backbone heads?
Base = six 8x8 heads (H) + 12 4x4 heads x0.5 (F12) + 3 fine-tunes (FT4) + six single-backbone heads on fine-tuned tokens x2 (AF) = 1.685 km with
nn_weight 0.7, nn_temp 0.02, 32 neighbours, top 30 cells, orientation 10, place recognition power 4 (scripts/mixf0.py).
Part 1 changes one setting for ALL members; part 2 changes it only for one group (single-backbone heads: their cells are much weaker than their neighbours).
  py '' scripts/decf0.py            every line: mean km, paired gain over the default +- standard error, confident / hard quarter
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
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy().astype(np.float64)
SPLIT = np.isin(va, np.load(f"{ROOT}/pseudo/ps_f0_r1_f75.npz")["rows"])
g = lambda *pats: [f for p in pats for f in sorted(glob.glob(f"{ROOT}/{p}"), key=lambda f: (len(f), f))]
GROUPS = {"H": (g("frozen/six8_cv/m[0-5].npz"), 1.0), "F12": (g("frozen/six_cv/m*.npz"), 0.5),
          "FT4": (g("runs/x_pel_448_u1e5/m963.npz", "runs/x_dv3_512_g8/m973.npz", "runs/x_dv2_518_u1e5/m961.npz"), 1.0),
          "AF": (g("frozen/ftf0_pel_g8/m*.npz", "frozen/ftf0_pel_g8a2/m*.npz", "frozen/ftf0_dv3_g8/m*.npz"), 2.0)}
for a in sys.argv[1:]:                                  # extra groups: name=<comma list of globs>=<weight>
    n, src, w = a.split("="); GROUPS[n] = (g(*src.split(",")), float(w))
MEM = {}
def member(path):
    if path not in MEM:
        z = np.load(path); assert np.array_equal(z["va"], va), f"{path} is not a fold-0 member"; m = {k: z[k] for k in ("P", "cells", "sim", "nxy")}
        kmax = m["sim"].shape[1]
        j = torch.cat([torch.cdist(T(m["nxy"][i:i + 512]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, kmax).numpy()
        m["cos"] = np.einsum("qd,qkd->qk", Dq, Dt[j]).astype(np.float64); m["vp"] = np.take_along_axis(VP, j, 1)
        m["order"] = np.argsort(-m["P"].astype(np.float64), 1)[:, :128]; MEM[path] = m
    return MEM[path]
DEF = dict(nnw=0.7, temp=0.02, k=32, top=30, o=10.0, v=4.0, ct=1.0)
def cand(path, s):
    m = member(path); k = min(int(s["k"]), m["sim"].shape[1]); idx = m["order"][:, :int(s["top"])]
    pc = np.take_along_axis(m["P"].astype(np.float64), idx, 1) ** (1 / s["ct"]); pc /= pc.sum(1, keepdims=True)
    w = torch.as_tensor(m["sim"][:, :k].astype(np.float64) / s["temp"]).softmax(-1).numpy() * np.exp(s["o"] * (m["cos"][:, :k] - 1)) * m["vp"][:, :k] ** s["v"]; w /= w.sum(1, keepdims=True)
    return [m["cells"][idx], m["nxy"][:, :k]], [pc * (1 - s["nnw"]), w * s["nnw"]]
def run(over=None, only=None, wmul=None):
    '''over: settings changed; only: the groups they apply to (None = all); wmul: {group: factor on its member weight}'''
    pts, ws = [], []
    for name, (files, w) in GROUPS.items():
        s = dict(DEF, **(over or {})) if (only is None or name in only) else DEF
        for f in files:
            p, q = cand(f, s); pts += p; ws += [x * w * (wmul or {}).get(name, 1.0) for x in q]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
e0 = run(); print(f"default ({sum(len(f) for f, _ in GROUPS.values())} members: {' + '.join(f'{n} {len(f)} x{w:g}' for n, (f, w) in GROUPS.items())}): {e0.mean():.3f} km [confident {e0[SPLIT].mean():.3f} / hard {e0[~SPLIT].mean():.3f}], neighbours stored per member: {member(GROUPS['H'][0][0])['sim'].shape[1]}", flush=True)
def show(tag, e):
    d = e0 - e; print(f"  {tag:46s} {e.mean():.3f} ({d.mean():+.3f} +- {d.std() / np.sqrt(nq):.3f}) [confident {e[SPLIT].mean():.3f} / hard {e[~SPLIT].mean():.3f}]", flush=True)
GRID = {"nnw": (0.5, 0.6, 0.8, 0.9), "temp": (0.012, 0.016, 0.025, 0.03), "k": (8, 16, 24), "top": (10, 60, 120), "o": (6, 14, 20), "v": (2, 6, 8), "ct": (0.7, 1.5)}
print("part 1: one setting changed for all members")
for key, vals in GRID.items():
    for val in vals: show(f"{key} = {val}", run({key: val}))
print("part 2: one setting changed for one group only")
for grp in ("AF", "H", "F12", "FT4"):
    for key, vals in (("nnw", (0.4, 0.55, 0.85, 0.95, 1.0)), ("temp", (0.012, 0.03)), ("top", (10, 60)), ("o", (5, 16)), ("v", (2, 7))):
        for val in vals: show(f"{grp}: {key} = {val}", run({key: val}, only=(grp,)))
print("part 3: group weights")
for grp in GROUPS:
    for f in (0.0, 0.5, 1.5, 2.5): show(f"{grp} weight x{f}", run(wmul={grp: f}))
