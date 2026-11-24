"""Fold 0: hierarchical decode. Heads trained with COARSE cells (frozen/six8_cv_coarse, 32-256 regions) are region classifiers;
every candidate (retrieved neighbour, fine cell centre) is multiplied by the probability of its region ^ g.
Control: the same gate computed from the FINE heads' own cell probabilities summed per region (no new training).
  py '' scripts/coarse_gate.py
"""
import os, sys, glob, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(8)
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va); bt, bq = boro[tr], boro[va]
spec = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)] + [(f"{ROOT}/runs/{r}.npz", 3.0) for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
mem = []
for f, w in spec:
    z = np.load(f); assert np.array_equal(z["va"], va); mem.append(({k: z[k] for k in ("P", "cells", "sim", "nxy")}, w))
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
J = [torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K).numpy() for m, _ in mem]
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy()
near = lambda pts, cen: torch.cdist(T(pts), T(cen)).argmin(1).numpy()
def dec(gates=None, g_nn=0.0, g_cell=0.0, ret=False):
    '''gates: list of (P [nq, R], region centres [R, 2]); a candidate's gate = geometric mean over the list of P[q, region of the candidate]'''
    pts, ws = [], []
    for (m, w), j in zip(mem, J):
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1)
        wn = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy() * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1).astype(np.float64) ** 4
        if gates and (g_nn or g_cell):
            ln, lc = 0.0, 0.0
            for Pg, cen in gates:
                rb, rc = near(B, cen), near(m["cells"], cen); ln = ln + np.log(np.take_along_axis(Pg, rb[j], 1) + 1e-4) / len(gates); lc = lc + np.log(np.take_along_axis(Pg, rc[idx], 1) + 1e-4) / len(gates)
            wn = wn * np.exp(g_nn * ln); pc = pc * np.exp(g_cell * lc)
        pc /= pc.sum(1, keepdims=True); wn /= wn.sum(1, keepdims=True); pts += [m["cells"][idx], m["nxy"][:, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    pred = gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)); e = np.linalg.norm(pred - Y, axis=1); return (e, pred) if ret else e
e1, pred = dec(ret=True); b_xy = gh.borough_from_xy(pred, B, bt).argmax(1); wrong = b_xy != bq; S = lambda e: f"{e.mean():.3f} ({(e1 - e).mean():+.3f} +- {(e1 - e).std() / np.sqrt(nq):.3f})"
print(f"reference: {e1.mean():.3f} km, wrong borough {100 * wrong.mean():.1f}% of the queries", flush=True)
coarse = []
for f in sorted(glob.glob(f"{ROOT}/frozen/six8_cv_coarse/m*.npz")):
    z = np.load(f); assert np.array_equal(z["va"], va); P, cen = z["P"].astype(np.float64), z["cells"]; coarse.append((P, cen, os.path.basename(f)))
    pb = np.stack([P[:, near(cen, B) * 0 + bt[near(cen, B)] == b].sum(1) for b in range(5)], 1); bb = pb.argmax(1); top = cen[P.argmax(1)]
    print(f"  coarse head {os.path.basename(f)}: {len(cen)} regions | region of the truth is its top region for {100 * (near(Y, cen) == P.argmax(1)).mean():.1f}% | borough accuracy {100 * (bb == bq).mean():.1f}% (macro-F1 {f1_score(bq, bb, average='macro'):.3f}); right on {100 * (bb == bq)[wrong].mean():.0f}% of the queries the mix puts in the wrong borough", flush=True)
for P, cen, name in coarse:
    imp = np.zeros_like(P)                                                          # control: fine heads' cell mass per region of this partition
    for m, w in mem: r = near(m["cells"], cen); Pm = m["P"].astype(np.float64); imp += w * np.stack([Pm[:, r == k].sum(1) for k in range(len(cen))], 1)
    imp /= imp.sum(1, keepdims=True)
    print(f"  gate = {name} ({len(cen)} regions): " + " | ".join(f"g {g}: {S(dec([(P, cen)], g, g))}" for g in (0.25, 0.5, 1.0)) + f" | neighbours only g 0.5: {S(dec([(P, cen)], 0.5, 0))} || control (fine heads' mass per region) g 0.5: {S(dec([(imp, cen)], 0.5, 0.5))}", flush=True)
if len(coarse) > 1:
    G = [(P, cen) for P, cen, _ in coarse]; print(f"  all {len(G)} coarse heads together: " + " | ".join(f"g {g}: {S(dec(G, g, g))}" for g in (0.5, 1.0, 2.0, 4.0)) + " | neighbours only: " + " | ".join(f"g {g}: {S(dec(G, g, 0))}" for g in (1.0, 2.0)), flush=True)
    e = dec(G, 1.0, 1.0); print(f"      g 1: > 5 km {100 * (e > 5).mean():.1f}% (ref {100 * (e1 > 5).mean():.1f}%), median {np.median(e):.3f} (ref {np.median(e1):.3f})", flush=True)
