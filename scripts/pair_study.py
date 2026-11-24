"""Fold 0: which pretrained similarities lower the error of a mix when they re-weight the retrieved neighbours (on top of the
orientation and place-recognition factors of predict_ens.py)?
  py '' scripts/pair_study.py <feature name> ...      e.g. pe_l_448g8 dv3_512g8 (uses <name>_train.npy: CLS token and mean patch token per view)
"""
import os, sys, glob, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B)
spec = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)] + [(f"{ROOT}/runs/{r}.npz", 3.0) for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
mem = []
for f, w in spec:
    z = np.load(f); assert np.array_equal(z["va"], va); mem.append(({k: z[k] for k in ("P", "cells", "sim", "nxy")}, w))
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
J = [torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, len(va), 512)]).reshape(len(va), K) for m, _ in mem]
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(len(va), -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3)
def dec(extra=None, g=0.0, vpr=4.0, beta=10.0):
    pts, ws = [], []
    for (m, w), j in zip(mem, J):
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        wn = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy()
        if beta: wn = wn * np.exp(beta * (np.einsum("qd,qkd->qk", Dq, Dt[j.numpy()]) - 1))
        if vpr: wn = wn * torch.gather(VP, 1, j).numpy().astype(np.float64) ** vpr
        if g: s = torch.gather(extra, 1, j).numpy().astype(np.float64); wn = wn * np.exp(g * (s - s.max(1, keepdims=True)))
        wn /= wn.sum(1, keepdims=True); pts += [m["cells"][idx], m["nxy"][:, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
e00 = dec(vpr=0, beta=0); e0 = dec(vpr=0); e1 = dec()
print(f"fold 0, 6 heads (8x8) + 3 fine-tunes x3: plain {e00.mean():.3f} km | orientation {e0.mean():.3f} | orientation + place recognition {e1.mean():.3f} (median {np.median(e1):.3f}, > 5 km {100 * (e1 > 5).mean():.1f}%)", flush=True)
def sims(F):      # F [N, 4, D] -> [query, bank] mean cosine over the views, after removing the mean descriptor
    F = T(F); F = torch.nn.functional.normalize(F - F.mean((0, 1), keepdim=True), dim=-1); return torch.stack([F[va][:, v] @ F[tr][:, v].T for v in range(4)]).mean(0)
for name in sys.argv[1:]:
    X = np.load(os.path.join(gf.FEAT_DIR, f"{name}_train.npy"), mmap_mode="r"); kinds = {"cls": np.asarray(X[:, :, 0], np.float32)}
    if X.shape[2] > 1 and os.environ.get("MEAN_TOK", "1") == "1": kinds["mean"] = np.stack([np.asarray(X[i:i + 256, :, 1:], np.float32).mean(2) for i in range(0, len(X), 256)]).reshape(len(X), 4, -1) if len(X) % 256 == 0 else np.concatenate([np.asarray(X[i:i + 256, :, 1:], np.float32).mean(2) for i in range(0, len(X), 256)])
    for kind, F in kinds.items():
        S = sims(F); res = []
        for g in (5, 10, 20, 40):
            e = dec(S, g); res.append(f"g {g}: {e.mean():.3f} ({(e1 - e).mean():+.3f} +- {(e1 - e).std() / np.sqrt(len(e)):.3f})")
        print(f"  {name} {kind}: " + " | ".join(res), flush=True)
