"""Fold 0: apply the pair signals (line orientation, place recognition) to the WHOLE bank instead of each member's 32 best
neighbours: neighbours = top K' by sim / T + 10 * orientation cosine + 4 * log(place-recognition cosine).
  py '' scripts/pair_wide.py
"""
import os, sys, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(int(os.environ.get("THREADS", 10)))
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va)
spec = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)] + [(f"{ROOT}/runs/{r}.npz", 3.0) for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
mem = []
for f, w in spec:
    z = np.load(f); assert np.array_equal(z["va"], va); mem.append(({k: z[k] for k in z.files if k in ("P", "cells", "sim", "nxy", "Eq", "Etr")}, w))
print("member keys:", [sorted(m) for m, _ in mem][0], "| embeddings in", sum("Eq" in m for m, _ in mem), "of", len(mem), "members | stored neighbours per query:", mem[0][0]["sim"].shape[1], flush=True)
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); ORI = T(D[va]) @ T(D[tr]).T
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VPL = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).log()
FAC = 10.0 * (ORI - 1) + 4.0 * VPL                                                                   # log of the two factors, [query, bank]
def dec(kk=32, wide=False, check=False):
    pts, ws = [], []
    for m, w in mem:
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        if wide and "Eq" in m:
            s = T(m["Eq"]) @ T(m["Etr"]).T
            if check: print(f"    stored top similarity vs embeddings: max abs difference {float((s.topk(K, 1).values - T(m['sim'][:, :K])).abs().max()):.4f}", flush=True)
            v, ix = (s / TEMP + FAC).topk(kk, 1); wn = v.double().softmax(-1).numpy(); nx = B[ix.numpy()]
        else:
            j = torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K)
            wn = (T(m["sim"][:, :K]) / TEMP + torch.gather(FAC, 1, j)).double().softmax(-1).numpy(); nx = m["nxy"][:, :K]
        pts += [m["cells"][idx], nx]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
e1 = dec(); print(f"reference (each member's 32 neighbours re-weighted): {e1.mean():.3f} km, median {np.median(e1):.3f}, > 5 km {100 * (e1 > 5).mean():.1f}%", flush=True)
for i, kk in enumerate((32, 64, 128, 256)):
    e = dec(kk, True, check=(i == 0)); print(f"  whole bank scored, top {kk}: {e.mean():.3f} ({(e1 - e).mean():+.3f} +- {(e1 - e).std() / np.sqrt(nq):.3f}) | median {np.median(e):.3f}, > 5 km {100 * (e > 5).mean():.1f}%", flush=True)
