"""Fold-0 validation study on saved members (finetune_geo.py --fold 0): which decoder and which mix is best?

  python hpc/cv_study.py name=path/to/m901.npz name2=path2 ...        (paths relative to $ROOT allowed)

For every member: mean km / median / share of gross errors for several decoders. Then every pair and the full set, mixed
three ways (candidate union as in predict_ens.py; averaged similarity matrices; product of the members' distributions
over training points). Members must come from the same fold (same train rows), with embeddings saved (Eq, Etr).
"""
import os, sys, itertools
import numpy as np, pandas as pd, torch
ROOT = os.environ.get("ROOT", f"/scratch/{os.environ.get('USER', 'x')}/nycg")
CODE = os.environ.get("CODE", f"{ROOT}/code"); sys.path.insert(0, CODE)
import geo_heads as gh
DATA = os.environ.get("DATA_DIR", f"{ROOT}/data")

df = pd.read_csv(f"{DATA}/train.csv")
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy_all = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro_all = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values

M = {}
for a in sys.argv[1:]:
    name, path = a.split("=", 1); path = path if os.path.isabs(path) else f"{ROOT}/{path}"
    if not os.path.exists(path): print(f"skip {name}: no {path}"); continue
    z = np.load(path); M[name] = {k: z[k] for k in z.files}
assert M, "no members"
names = list(M); va, tr = M[names[0]]["va"], M[names[0]]["tr"]
for n in names: assert np.array_equal(M[n]["va"], va), f"{n} is from another fold"
Y, Ytr, Btr = xy_all[va], xy_all[tr], boro_all[tr]
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)

def km(pred): return np.linalg.norm(pred - Y, axis=1)
def line(pred, bprob=None):
    k = km(pred); b = gh.borough_from_xy(pred, Ytr, Btr).argmax(1) if bprob is None else bprob.argmax(1)
    s = gh.score(boro_all[va], b, k)
    return f"{s['score']:.4f} | {k.mean():.3f} km | median {np.median(k):.3f} | >5 km {100 * (k > 5).mean():4.1f}% | >10 km {100 * (k > 10).mean():4.1f}% | F1 {s['macro_f1']:.3f}"

def cand(m, nnw=0.7, nn_temp=0.05, top=30, k=32, cell_temp=1.0):
    P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :top]
    pc = np.take_along_axis(P, idx, 1) ** (1 / cell_temp); pc = pc / pc.sum(1, keepdims=True)
    wn = torch.as_tensor(m["sim"][:, :k].astype(np.float64) / nn_temp).softmax(-1).numpy()
    return [m["cells"][idx], m["nxy"][:, :k]], [pc * (1 - nnw), wn * nnw]

def union(ms, wts=None, **kw):
    pts, ws = [], []; wts = wts or [1.0] * len(ms)
    for m, w in zip(ms, wts):
        p, q = cand(m, **kw); pts += p; ws += [x * w for x in q]
    return gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1))

def sims(m): return T(m["Eq"]) @ T(m["Etr"]).T                                     # [n_val, n_train]

def point_probs(m, nnw=0.7, nn_temp=0.05, cell_temp=1.0):
    '''The member's distribution over TRAINING POINTS: cell mass shared equally by the cell's points + softmax retrieval.'''
    C = T(m["cells"]); a = torch.cdist(T(Ytr), C).argmin(1)                         # train point -> its cell
    cnt = torch.bincount(a, minlength=len(C)).clamp_min(1).float()
    P = T(m["P"]) ** (1 / cell_temp); P = P / P.sum(1, keepdim=True)
    pc = (P / cnt)[:, a]                                                            # [n_val, n_train]
    pn = (sims(m) / nn_temp).softmax(-1)
    return (1 - nnw) * pc / pc.sum(1, keepdim=True) + nnw * pn

def median_of(p, top=256):
    w, ix = p.topk(top, dim=1); return gh.geometric_median(Ytr[ix.numpy()], w.double().numpy())

print(f"{len(names)} members, {len(va)} validation rows, {len(tr)} training rows\n")
print("== single members: score | mean km | median | gross errors | borough F1 (borough from the 15 nearest training points)")
best = {}
for n in names:
    m = M[n]
    print(f"[{n}]")
    print(f"   cells + kNN (0.7)      {line(union([m]))}")
    print(f"   cells only             {line(union([m], nnw=0.0))}")
    print(f"   kNN only               {line(union([m], nnw=0.999))}")
    if "Bq" in m: print(f"   cells + kNN, borough head F1: {line(union([m]), m['Bq'].astype(np.float32)).split('F1')[1].strip()}")
    grid = []
    for nnw in (0.3, 0.5, 0.7, 0.85):
        for nt in (0.02, 0.05, 0.1):
            for k in (8, 32):
                for top in (10, 30):
                    grid.append((km(union([m], nnw=nnw, nn_temp=nt, k=k, top=top)).mean(), nnw, nt, k, top))
    g = min(grid); best[n] = g
    print(f"   best of the grid       {g[0]:.3f} km at nn_weight {g[1]}, nn_temp {g[2]}, k {g[3]}, top cells {g[4]}")
    print(f"   training-point median  {line(median_of(point_probs(m)))}")

if len(names) > 1:
    print("\n== mixes (default decoder settings unless stated)")
    sets = [c for r in (2, 3) for c in itertools.combinations(names, r)] if len(names) <= 5 else [c for c in itertools.combinations(names, 2)]
    if len(names) > 3 and tuple(names) not in sets: sets.append(tuple(names))
    rows = []
    for c in sets:
        ms = [M[n] for n in c]
        u = km(union(ms)).mean()
        s_avg = sum(sims(m) for m in ms) / len(ms); sv, ix = s_avg.topk(32, 1)
        P_avg_pts, P_avg_w = [], []
        for m in ms:
            p, q = cand(m, nnw=0.0); P_avg_pts += p; P_avg_w += [x * 0.3 / len(ms) for x in q]
        wn = (sv.double() / 0.05).softmax(-1).numpy() * 0.7
        sf = km(gh.geometric_median(np.concatenate(P_avg_pts + [Ytr[ix.numpy()]], 1), np.concatenate(P_avg_w + [wn], 1))).mean()
        logp = sum(torch.log(point_probs(m) + 1e-6) for m in ms) / len(ms); pe = km(median_of(logp.softmax(-1))).mean()
        rows.append((u, sf, pe, c))
    for u, sf, pe, c in sorted(rows)[:25]: print(f"   union {u:.3f} | fused similarity {sf:.3f} | product {pe:.3f} km   <- {' + '.join(c)}")
    allm = [M[n] for n in names]
    print(f"\n   all {len(names)} members, union: {line(union(allm))}")
    if all('Bq' in m for m in allm):
        print(f"   all members, union, mean borough head: F1 {line(union(allm), sum(m['Bq'].astype(np.float32) for m in allm)).split('F1')[1].strip()}")
