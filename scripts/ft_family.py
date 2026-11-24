"""Fold 0: what do fine-tuned members add to the six frozen 8x8 heads - is it the number of fine-tunes or the number of backbone FAMILIES?
Total fine-tune weight is fixed (9 against 6 heads), so only the diversity changes. Decode: orientation 10 + place recognition 4 (plain in brackets).
  py '' scripts/ft_family.py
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
        z = np.load(path); assert np.array_equal(z["va"], va), path; m = {k: z[k] for k in ("P", "cells", "sim", "nxy")}
        j = torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K).numpy()
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        w0 = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy()
        w1 = w0 * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1).astype(np.float64) ** 4; w1 /= w1.sum(1, keepdims=True)
        CACHE[path] = (m["cells"][idx], pc, m["nxy"][:, :K], w0, w1)
    return CACHE[path]
def dec(spec, factors=True):
    pts, ws = [], []
    for path, w in spec:
        c, pc, n, w0, w1 = member(path); pts += [c, n]; ws += [pc * (1 - NNW) * w, (w1 if factors else w0) * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y, axis=1)
H = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)]
FT = {os.path.basename(os.path.dirname(f))[2:]: f for f in sorted(glob.glob(f"{ROOT}/runs/x_*/m9*.npz")) if "_ps" not in f}
print("fold-0 fine-tunes:", ", ".join(f"{k} ({os.path.basename(v)})" for k, v in FT.items()), flush=True)
ref = dec(H); print(f"six heads alone: {ref.mean():.3f} km (plain {dec(H, False).mean():.3f})", flush=True)
for k, f in FT.items(): e = dec([(f, 1.0)]); print(f"   {k} alone: {e.mean():.3f} (plain {dec([(f, 1.0)], False).mean():.3f}) | with the six heads (x9): {dec(H + [(f, 9.0)]).mean():.3f} | (x3): {dec(H + [(f, 3.0)]).mean():.3f}", flush=True)
def show(title, names, total=9.0):
    names = [n for n in names if n in FT]
    if not names: return
    spec = H + [(FT[n], total / len(names)) for n in names]; e = dec(spec); print(f"   {title:<58} {e.mean():.3f} km (plain {dec(spec, False).mean():.3f}) | > 5 km {100 * (e > 5).mean():.1f}%   <- {' + '.join(names)}", flush=True)
fam = lambda s: [n for n in FT if n.startswith(s)]
P, D3, D2 = fam("pel"), fam("dv3"), fam("dv2"); print(f"families: PE-L {P} | DINOv3 {D3} | DINOv2 {D2}\nheads + fine-tunes, total fine-tune weight 9:", flush=True)
show("PE-L, 1 fine-tune", P[:1]); show("PE-L, 2 fine-tunes", P[:2]); show("PE-L, all its fine-tunes", P)
show("DINOv3, 1 fine-tune", D3[:1]); show("DINOv3, all its fine-tunes", D3); show("DINOv2, 1 fine-tune", D2[:1])
show("2 families, 1 each: PE-L + DINOv3", P[:1] + D3[:1]); show("2 families, 1 each: PE-L + DINOv2", P[:1] + D2[:1]); show("2 families, 1 each: DINOv3 + DINOv2", D3[:1] + D2[:1])
show("3 families, 1 each", P[:1] + D3[:1] + D2[:1]); show("3 families, 2 + 2 + 1", P[:2] + D3[:2] + D2[:1]); show("3 families, everything", P + D3 + D2)
for tot in (6.0, 12.0, 18.0): show(f"3 families, 1 each, total weight {tot:.0f}", P[:1] + D3[:1] + D2[:1], tot)
# ---- weight scans: how much fine-tune weight, and long (11-epoch) vs short (4-epoch) fine-tunes
def scan(title, names, totals=(1.5, 3.0, 4.5, 6.0, 9.0)):
    names = [n for n in names if n in FT]; out = []
    for t in totals:
        e = dec(H + [(FT[n], t / len(names)) for n in names]); out.append(f"{t:g}: {e.mean():.3f}")
    print(f"   {title:<46} " + " | ".join(out) + f"   <- {' + '.join(names)}", flush=True)
print("total fine-tune weight against six heads (weight 6):", flush=True)
scan("PE-L 11 epochs", ["pel448_e11"]); scan("PE-L 4 epochs", ["pel_448_u1e5"]); scan("PE-L 4 epochs, 8x8", ["pel448_g8"]); scan("PE-L 4 epochs, both", ["pel_448_u1e5", "pel448_g8"])
scan("DINOv3 (best single)", ["dv3_512_g8"]); scan("DINOv2", ["dv2_518_u1e5"]); scan("three 4-epoch families", ["pel_448_u1e5", "dv3_512_g8", "dv2_518_u1e5"])
scan("PE-L 11 epochs + DINOv3 + DINOv2", ["pel448_e11", "dv3_512_g8", "dv2_518_u1e5"]); scan("all seven", list(FT))
e0 = dec(H + [(FT["pel448_e11"], 3.0)])
for n in FT:
    if n != "pel448_e11":
        e = dec(H + [(FT["pel448_e11"], 3.0), (FT[n], 1.5)]); print(f"   heads + PE-L 11 epochs x3 ({e0.mean():.3f}) + {n} x1.5: {e.mean():.3f} ({(e0 - e).mean():+.3f} +- {(e0 - e).std() / np.sqrt(nq):.3f})", flush=True)
ps = glob.glob(f"{ROOT}/runs/x_pel448_g8_ps/m9*.npz")
if ps:
    for w in (1.5, 3.0): e = dec(H + [(ps[0], w)]); print(f"   heads + self-trained PE-L 4 epochs 8x8 (x{w:g}): {e.mean():.3f} | alone {dec([(ps[0], 1.0)]).mean():.3f}", flush=True)
    e = dec(H + [(FT["pel448_e11"], 3.0), (ps[0], 3.0)]); print(f"   heads + PE-L 11 epochs x3 + self-trained PE-L x3: {e.mean():.3f}", flush=True)
ea, eb = dec(H + [(FT["pel448_e11"], 3.0)]), dec(H + [(FT["pel_448_u1e5"], 3.0)]); print(f"   paired: 11 epochs vs 4 epochs (each x3 with the heads): {(eb - ea).mean():+.3f} +- {(eb - ea).std() / np.sqrt(nq):.3f} km in favour of 11 epochs", flush=True)
