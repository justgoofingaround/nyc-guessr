"""Fold 0: does the panorama heading read from the watermarks (scripts/wm_heading.py) help the decode when it re-weights the
retrieved neighbours? Reference: orientation (line fingerprint) + place recognition, as in predict_ens.py --orient 10 --vpr 4.
  py '' scripts/wm_study.py [quick]
"""
import os, sys, numpy as np, pandas as pd, torch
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
J = [torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, len(va), 512)]).reshape(len(va), K).numpy() for m, _ in mem]
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(len(va), -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy()
W = np.load(os.path.join(gf.FEAT_DIR, "wm_heading_train.npy")).astype(np.float64)
def cd(a, b, period): return np.abs((a - b + period / 2) % period - period / 2)
def dec(beta=10.0, vpr=4.0, sigma=0.0, floor=0.1, unk=1.0, minv=3, margin=2, g180=0.0, period=90.0):
    known = (W[:, 1] >= minv) & (W[:, 1] >= W[:, 2] + margin); psi = W[:, 0]; kq, kt, pq, pt = known[va], known[tr], psi[va], psi[tr]; pts, ws = [], []
    for (m, w), j in zip(mem, J):
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        wn = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy()
        if beta: wn = wn * np.exp(beta * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1))
        if vpr: wn = wn * np.take_along_axis(VP, j, 1).astype(np.float64) ** vpr
        if sigma:
            d = cd(pq[:, None], pt[j], period); f = floor + (1 - floor) * np.exp(-0.5 * (d / sigma) ** 2)
            if g180: f = f * (1 + g180 * np.exp(-0.5 * (cd(pq[:, None], pt[j], 180.0) / sigma) ** 2))
            f = np.where(kt[j], f, unk); wn = wn * np.where(kq[:, None], f, 1.0)
        wn /= wn.sum(1, keepdims=True); pts += [m["cells"][idx], m["nxy"][:, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
kn = (W[:, 1] >= 3) & (W[:, 1] >= W[:, 2] + 2); print(f"heading known (>= 3 agreeing marks, margin 2): {100 * kn[va].mean():.1f}% of the fold-0 queries, {100 * kn[tr].mean():.1f}% of the bank", flush=True)
e00, e0, e1 = dec(0, 0), dec(10, 0), dec(); S = lambda e, r: f"{e.mean():.3f} ({(r - e).mean():+.3f} +- {(r - e).std() / np.sqrt(len(e)):.3f})"
print(f"fold 0, 6 heads (8x8) + 3 fine-tunes x3: plain {e00.mean():.3f} km | line orientation {e0.mean():.3f} | line orientation + place recognition {e1.mean():.3f} (median {np.median(e1):.3f}, > 5 km {100 * (e1 > 5).mean():.1f}%)", flush=True)
for sigma in (1.5, 3.0, 6.0):
    print(f"  + heading (mod 90), sigma {sigma}: " + " | ".join(f"floor {fl}: {S(dec(sigma=sigma, floor=fl), e1)}" for fl in (0.02, 0.1, 0.3)), flush=True)
if len(sys.argv) > 1 and sys.argv[1] == "quick": sys.exit()
best = min(((dec(sigma=s, floor=fl).mean(), s, fl) for s in (2.0, 3.0, 4.0) for fl in (0.05, 0.1, 0.2)), key=lambda t: t[0]); _, s, fl = best; eb = dec(sigma=s, floor=fl)
print(f"best of a finer grid: sigma {s}, floor {fl}: {S(eb, e1)} | median {np.median(eb):.3f}, > 5 km {100 * (eb > 5).mean():.1f}%, > 10 km {100 * (eb > 10).mean():.1f}% (reference {100 * (e1 > 10).mean():.1f}%)", flush=True)
print("  without the line orientation: " + " | ".join(f"beta {b}: {S(dec(beta=b, sigma=s, floor=fl), e1)}" for b in (0, 5)), flush=True)
print("  without place recognition: " + S(dec(vpr=0, sigma=s, floor=fl), e1) + " | heading alone (no lines, no place recognition): " + S(dec(0, 0, sigma=s, floor=fl), e1), flush=True)
print("  neighbours with unknown heading weighted " + " | ".join(f"{u}: {S(dec(sigma=s, floor=fl, unk=u), e1)}" for u in (0.3, 0.6)), flush=True)
print("  heading accepted from " + " | ".join(f">= {mv} marks, margin {mg}: {S(dec(sigma=s, floor=fl, minv=mv, margin=mg), e1)}" for mv, mg in ((2, 1), (2, 2), (4, 2))), flush=True)
print("  period: " + " | ".join(f"mod {p:g}: {S(dec(sigma=s, floor=fl, period=p), e1)}" for p in (180.0, 360.0)) + " | mod 90 with a bonus for the same axis (mod 180): " + " | ".join(f"g {g}: {S(dec(sigma=s, floor=fl, g180=g), e1)}" for g in (0.5, 1.5)), flush=True)
sharp = Dq.max(1); q = np.digitize(sharp, np.quantile(sharp, [0.25, 0.5, 0.75]))
print("  by sharpness of the query's line fingerprint (blurry -> sharp): " + " | ".join(f"{e1[q == g].mean():.3f} -> {eb[q == g].mean():.3f}" for g in range(4)), flush=True)
