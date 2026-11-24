"""No-label diagnostics on saved TEST members: how far is each member's own prediction from the frozen-ensemble consensus,
and which decoding of a member (cells only / kNN only / both) agrees with it best?

The consensus of the 12 frozen members scores 0.6486 on the leaderboard (~1.9 km), so "mean km to the consensus" is a
usable proxy for a member's error (it is not the error itself). Frozen members are compared with the other 11.

  python hpc/analyze_members.py            # prints one table
"""
import os, re, sys, glob
import numpy as np, torch
ROOT = os.environ.get("ROOT", f"/scratch/{os.environ.get('USER', 'x')}/nycg")
sys.path.insert(0, f"{ROOT}/code"); import geo_heads as gh

def load(f):
    z = np.load(f); return z["cells"], z["P"].astype(np.float64), z["sim"].astype(np.float64), z["nxy"]

def parts(m, nnw, top=30, nn_temp=0.05, k=None):
    cells, P, sim, nxy = m
    if k: sim, nxy = sim[:, :k], nxy[:, :k]
    idx = np.argsort(-P, 1)[:, :top]; pc = np.take_along_axis(P, idx, 1); pc = pc / pc.sum(1, keepdims=True)
    wn = torch.as_tensor(sim / nn_temp).softmax(-1).numpy()
    return [cells[idx], nxy], [pc * (1 - nnw), wn * nnw]

def dec(ms, nnw=0.7, wts=None, **kw):
    pts, ws = [], []; wts = wts or [1.0] * len(ms)
    for m, w in zip(ms, wts):
        p, q = parts(m, nnw, **kw); pts += p; ws += [x * w for x in q]
    return gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1))

def d(a, b): return np.linalg.norm(a - b, axis=1)
def stat(x): return f"{x.mean():6.3f} {np.median(x):6.3f} {100 * (x > 5).mean():5.1f}%"

B = f"{ROOT}/bundle"
frozen = sorted(glob.glob(f"{B}/v9/full_frozen/m*.npz"), key=lambda f: int(re.search(r"m(\d+)\.npz", f).group(1)))
ft = {"m101 PE-L colab": f"{B}/v10/full_ft/m101.npz", "m102 PE-L colab": f"{B}/v11/full_ft/m102.npz", "m104 PE-L hpc": f"{ROOT}/v17a/m104.npz",
      "m105 PE-L hpc": f"{ROOT}/v17b/m105.npz", "m113 DINOv2 hpc": f"{ROOT}/v18b/m113.npz"}
for a in sys.argv[1:]:            # extra members: name=path
    k, v = a.split("=", 1); ft[k] = v
F = [load(f) for f in frozen]; ref = dec(F)
print(f"{len(F)} frozen members; table = km from the frozen consensus: mean, median, share > 5 km")
print(f"{'member':24s} | {'cells + kNN (0.7)':21s} | {'cells only':21s} | {'kNN only':21s} | {'top cell':21s} | {'top-1 neighbour':21s}")
def row(name, m, r):
    c = m[0][m[1].argmax(1)]; n1 = m[3][:, 0]
    print(f"{name:24s} | {stat(d(dec([m]), r))} | {stat(d(dec([m], 0.0), r))} | {stat(d(dec([m], 0.999), r))} | {stat(d(c, r))} | {stat(d(n1, r))}", flush=True)
for i, m in enumerate(F):
    if i in (0, 5, 11): row(f"frozen m{i} (vs other 11)", m, dec(F[:i] + F[i + 1:]))
for k, f in ft.items():
    if os.path.exists(f): row(k, load(f), ref)
    else: print(f"{k:24s} | missing {f}")
# the fine-tunes together, and how a mix moves when the fine-tunes use cells only
FT = [load(f) for f in ft.values() if os.path.exists(f)]
if FT:
    print(f"{'all fine-tunes together':24s} | {stat(d(dec(FT), ref))} | {stat(d(dec(FT, 0.0), ref))} | {stat(d(dec(FT, 0.999), ref))}")
    best = dec(F + FT[:2], wts=[1] * len(F) + [3, 3])
    print(f"current best mix (frozen + m101 x3 + m102 x3) vs consensus: {stat(d(best, ref))}")
    for nm, (i, j) in {"m101 vs m102": (0, 1), "m102 vs m104": (1, 2), "m102 vs m113": (1, 4)}.items():
        if max(i, j) < len(FT): print(f"{nm}: both {stat(d(dec([FT[i]]), dec([FT[j]])))} | cells only {stat(d(dec([FT[i]], 0.0), dec([FT[j]], 0.0)))} | kNN only {stat(d(dec([FT[i]], 0.999), dec([FT[j]], 0.999)))}")
