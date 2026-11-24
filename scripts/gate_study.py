"""Fold 0: where does the gain of the region gate come from (scripts/coarse_gate.py: 1.860 -> 1.76)? Coarse classes, or any classifier that is NOT a member of the mix,
used as a product of experts? Gates tried on the same mix (six 8x8 heads x1 + three fine-tunes x3, orientation + place recognition):
  coarse heads (32-256 regions) | plain FINE heads that are not in the mix (frozen/six_cv, 4x4 tokens), summed over the same coarse regions, or at their own cell resolution | both
  py '' scripts/gate_study.py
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
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
near = lambda pts, cen: torch.cat([torch.cdist(T(pts[i:i + 4096]), T(cen)).argmin(1) for i in range(0, len(pts), 4096)]).numpy()
def load(path):
    z = np.load(path); assert np.array_equal(z["va"], va), path; m = {k: z[k] for k in ("P", "cells", "sim", "nxy")}
    m["j"] = near(m["nxy"][:, :K].reshape(-1, 2), B).reshape(nq, K); P = m["P"].astype(np.float64); m["idx"] = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, m["idx"], 1); m["pc"] = pc / pc.sum(1, keepdims=True)
    m["wn"] = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy() * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[m["j"]]) - 1)) * np.take_along_axis(VP, m["j"], 1).astype(np.float64) ** 4
    return m
class Gate:
    '''P [nq, R] over regions with centres cen; value of a training point / a cell centre = P of its region'''
    def __init__(self, P, cen): self.P, self.cen, self.rb = np.asarray(P, np.float64), cen, near(B, cen); self.rc = {}
    def nn(self, m): return np.take_along_axis(self.P, self.rb[m["j"]], 1)
    def cells(self, m):
        k = id(m)
        if k not in self.rc: self.rc[k] = near(m["cells"], self.cen)
        return np.take_along_axis(self.P, self.rc[k][m["idx"]], 1)
def dec(mix, gates=(), g_nn=0.0, g_cell=0.0, floor=1e-4, arith=False):
    pts, ws = [], []
    for m, w in mix:
        wn, pc = m["wn"], m["pc"]
        if gates and g_nn:
            f = np.log(sum(g.nn(m) for g in gates) / len(gates) + floor) if arith else sum(np.log(g.nn(m) + floor) for g in gates) / len(gates); wn = wn * np.exp(g_nn * f)
        if gates and g_cell:
            f = np.log(sum(g.cells(m) for g in gates) / len(gates) + floor) if arith else sum(np.log(g.cells(m) + floor) for g in gates) / len(gates); pc = pc * np.exp(g_cell * f); pc = pc / pc.sum(1, keepdims=True)
        wn = wn / wn.sum(1, keepdims=True); pts += [m["cells"][m["idx"]], m["nxy"][:, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
H = [load(f"{ROOT}/frozen/six8_cv/m{i}.npz") for i in range(6)]; FT = [load(f"{ROOT}/runs/{r}.npz") for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
M = [(m, 1.0) for m in H] + [(m, 3.0) for m in FT]; e1 = dec(M); S = lambda e, ref=None: f"{e.mean():.3f} ({((e1 if ref is None else ref) - e).mean():+.3f} +- {((e1 if ref is None else ref) - e).std() / np.sqrt(nq):.3f})"
print(f"mix (six 8x8 heads + three fine-tunes x3): {e1.mean():.3f} km", flush=True)
CO = []
for f in sorted(glob.glob(f"{ROOT}/frozen/six8_cv_coarse/m*.npz")): z = np.load(f); CO.append(Gate(z["P"], z["cells"]))
print("coarse heads as the gate (neighbours only): " + " | ".join(f"g {g}: {S(dec(M, CO, g))}" for g in (0.5, 1.0, 1.5)) + " || arithmetic mean of the four, g 1: " + S(dec(M, CO, 1.0, arith=True)) + " | floor 1e-2: " + S(dec(M, CO, 1.0, floor=1e-2)) + " | floor 1e-6: " + S(dec(M, CO, 1.0, floor=1e-6)), flush=True)
for k, g in enumerate(CO): print(f"    only the {g.P.shape[1]}-region head, g 0.5: {S(dec(M, [g], 0.5))} | g 1: {S(dec(M, [g], 1.0))}", flush=True)
print("    pairs: " + " | ".join(f"{CO[a].P.shape[1]}+{CO[b].P.shape[1]}: {S(dec(M, [CO[a], CO[b]], 1.0))}" for a in range(len(CO)) for b in range(a + 1, len(CO))), flush=True)
# plain fine heads that are not members of the mix
FI = [np.load(f) for f in sorted(glob.glob(f"{ROOT}/frozen/six_cv/m*.npz"), key=lambda f: (len(f), f))]; FI = [z for z in FI if np.array_equal(z["va"], va)]
print(f"{len(FI)} plain fine heads outside the mix (frozen/six_cv, {FI[0]['P'].shape[1]}.. cells)", flush=True)
def agg(zs, cen):      # arithmetic mean over the heads of the cell mass per coarse region
    out = 0
    for z in zs: r = near(z["cells"], cen); P = z["P"].astype(np.float64); out = out + np.stack([P[:, r == k].sum(1) for k in range(len(cen))], 1)
    return out / len(zs)
FA = [Gate(agg(FI, g.cen), g.cen) for g in CO]
print("fine heads outside the mix, summed over the coarse regions: " + " | ".join(f"g {g}: {S(dec(M, FA, g))}" for g in (0.5, 1.0, 2.0)) + " | with the cells too, g 1: " + S(dec(M, FA, 1.0, 1.0)), flush=True)
FA6 = [Gate(agg(FI[:3], g.cen), g.cen) for g in CO]; print("    the same from only 3 fine heads, g 1: " + S(dec(M, FA6, 1.0)), flush=True)
FN = [Gate(z["P"], z["cells"]) for z in FI]
print("fine heads outside the mix at their own cells (geometric mean): " + " | ".join(f"g {g}: {S(dec(M, FN, g))}" for g in (0.25, 0.5, 1.0)) + " | arithmetic mean: " + " | ".join(f"g {g}: {S(dec(M, FN, g, arith=True))}" for g in (0.25, 0.5, 1.0)), flush=True)
MS = [(m, 1.0) for m in H]; MSg = []
for z in [np.load(f"{ROOT}/frozen/six8_cv/m{i}.npz") for i in range(6)]: MSg.append(z)
SELF = [Gate(agg(MSg, g.cen), g.cen) for g in CO]; print("control, the mix's own six heads summed over the coarse regions, g 1: " + S(dec(M, SELF, 1.0)), flush=True)
print("coarse heads + fine heads outside the mix (coarse regions), g 1 each: " + S(dec(M, CO + FA, 2.0)) + " | g 0.5 each: " + S(dec(M, CO + FA, 1.0)), flush=True)
# the fine heads outside the mix as ordinary members instead
EX = [load(f) for f in sorted(glob.glob(f"{ROOT}/frozen/six_cv/m*.npz"), key=lambda f: (len(f), f))[:len(FI)]]
for w in (0.25, 0.5, 1.0): print(f"the same {len(EX)} fine heads as ordinary members x{w}: {S(dec(M + [(m, w) for m in EX]))}", flush=True)
e2 = dec(M + [(m, 0.5) for m in EX]); print("   ... and gated by the coarse heads, g 1: " + S(dec(M + [(m, 0.5) for m in EX], CO, 1.0), e2) + " (against the ungated larger mix)", flush=True)
# split the mix's own heads: three as members, three as the gate
A, Bm = [(m, 1.0) for m in H[:3]] + [(m, 3.0) for m in FT], MSg[3:]; ea = dec(A)
print(f"mix with only heads 0-2 (+ fine-tunes): {ea.mean():.3f} | heads 3-5 as its gate (coarse regions), g 1: {S(dec(A, [Gate(agg(Bm, g.cen), g.cen) for g in CO], 1.0), ea)} | heads 3-5 as members: {S(e1, ea)} | coarse heads as the gate: {S(dec(A, CO, 1.0), ea)}", flush=True)
