"""Fold 0: fit ALL untrained pair signals jointly instead of tuning one factor at a time.
Every retrieved neighbour i of query q gets the weight softmax_i(sim / T + sum_k beta_k x_k(q, i)); x = line-orientation cosine
(mod 90 and mod 180), MegaLoc cosines, raw similarities of the pretrained backbones (CLS and mean patch token), watermark heading.
beta is fitted on one half of the fold-0 queries (listwise: the weight of the neighbours near the truth) and judged on the other
half by the real decode error (and vice versa). Reference = the hand-tuned decode (orientation 10, place recognition power 4).
  py '' scripts/pair_fit.py [backbone ...]        (default: all seven with stored features)
"""
import os, sys, json, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(int(os.environ.get("THREADS", 12)))
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va)
spec = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)] + [(f"{ROOT}/runs/{r}.npz", 3.0) for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
mem = []
for f, w in spec:
    z = np.load(f); assert np.array_equal(z["va"], va); mem.append(({k: z[k] for k in ("P", "cells", "sim", "nxy")}, w))
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
J = [torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K) for m, _ in mem]
# ---- pair features, dense [query, bank]
F = {}; Hh = np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy")); D = fingerprint(Hh); F["ori90"] = T(D[va]) @ T(D[tr]).T
def fp180(H, sigma=0.3, power=2.0):
    h = H.sum(1).astype(np.float64); r = max(1, int(4 * sigma / 0.5)); k = np.exp(-0.5 * (np.arange(-r, r + 1) * 0.5 / sigma) ** 2); k /= k.sum()
    sm = np.stack([np.convolve(np.concatenate([x[-r:], x, x[:r]]), k, mode="valid") for x in h]) ** power; return sm / (np.linalg.norm(sm, axis=1, keepdims=True) + 1e-9)
D2 = fp180(Hh); F["ori180"] = T(D2[va]) @ T(D2[tr]).T
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); Vq, Vt = T(V[va]), T(V[tr]); pv = torch.stack([Vq[:, v] @ Vt[:, v].T for v in range(4)])
F["vpr_log"] = pv.mean(0).clamp_min(1e-3).log(); F["vpr_max"] = pv.max(0).values; F["vpr_min"] = pv.min(0).values; F["vpr_opp"] = torch.stack([Vq[:, v] @ Vt[:, (v + 2) % 4].T for v in range(4)]).mean(0); del pv, Vq, Vt
def sims(X):
    X = T(X); X = torch.nn.functional.normalize(X - X.mean((0, 1), keepdim=True), dim=-1); return torch.stack([X[va][:, v] @ X[tr][:, v].T for v in range(4)]).mean(0)
for name in (sys.argv[1:] or ["dv2_518g8", "dv3_512g8", "sig2_512", "clip_h_378g8", "sclip_336g8", "pe_l_448g8", "pe_g_448g8"]):
    X = np.load(os.path.join(gf.FEAT_DIR, f"{name}_train.npy"), mmap_mode="r"); F[f"cls_{name}"] = sims(np.asarray(X[:, :, 0], np.float32))
    F[f"mean_{name}"] = sims(np.concatenate([np.asarray(X[i:i + 512, :, 1:], np.float32).mean(2) for i in range(0, len(X), 512)])); print(f"  features of {name} ready", flush=True)
W = np.load(os.path.join(gf.FEAT_DIR, "wm_heading_train.npy")).astype(np.float64); kn = (W[:, 1] >= 3) & (W[:, 1] >= W[:, 2] + 2); psi = np.radians(np.nan_to_num(W[:, 0]))
F["head_known"] = T(np.outer(kn[va], kn[tr]).astype(np.float32)); F["head90"] = F["head_known"] * T(np.cos(4 * (psi[va][:, None] - psi[tr][None, :])))
names = list(F); X = [torch.stack([torch.gather(F[k], 1, j) for k in names], -1) for j in J]                   # per member [nq, K, F]
S = [T(m["sim"][:, :K].astype(np.float64) / TEMP) for m, _ in mem]; Dm = [T(np.linalg.norm(m["nxy"][:, :K] - Y[:, None], axis=2)) for m, _ in mem]
mu = torch.cat([x.reshape(-1, len(names)) for x in X]).mean(0); sd = torch.cat([x.reshape(-1, len(names)) for x in X]).std(0) + 1e-6
print("pair features:", ", ".join(f"{k} ({m:.2f} +- {s:.2f})" for k, m, s in zip(names, mu.tolist(), sd.tolist())), flush=True)
def decode(beta, rows):
    pts, ws = [], []
    for (m, w), x, s in zip(mem, X, S):
        P = m["P"][rows].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
        wn = (s[rows] + x[rows] @ beta).double().softmax(-1).numpy(); pts += [m["cells"][idx], m["nxy"][rows, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]
    return np.linalg.norm(gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1)) - Y[rows], axis=1)
ref = torch.zeros(len(names)); ref[names.index("ori90")] = 10.0; ref[names.index("vpr_log")] = 4.0
def fit(rows, loss="near", l2=1e-3, steps=400, free=None):
    beta = ref.clone().requires_grad_(True); opt = torch.optim.Adam([beta], lr=0.05); r = torch.as_tensor(rows); mask = torch.ones(len(names)) if free is None else T([1.0 if k in free else 0.0 for k in names])
    for _ in range(steps):
        L = 0.0
        for (m, w), x, s, d in zip(mem, X, S, Dm):
            lp = (s[r] + x[r] @ (ref + (beta - ref) * mask)).log_softmax(-1)
            if loss == "near":
                nr = d[r] < 0.15; has = nr.any(1); L = L - w * torch.logsumexp(lp.masked_fill(~nr, -1e9), 1)[has].mean()
            else: L = L + w * (lp.exp() * d[r].clamp_max(float(loss))).sum(1).mean()
        L = L + l2 * (((beta - ref) * sd) ** 2).sum(); opt.zero_grad(); L.backward(); opt.step()
    return (ref + (beta.detach() - ref) * mask)
rng = np.random.default_rng(0); perm = rng.permutation(nq); halves = [np.sort(perm[: nq // 2]), np.sort(perm[nq // 2:])]; e_ref = decode(ref, np.arange(nq))
print(f"reference (orientation 10, place recognition 4): {e_ref.mean():.3f} km", flush=True)
core = ["ori90", "ori180", "vpr_log", "vpr_max", "vpr_min", "vpr_opp"]; raw = [k for k in names if k.startswith(("cls_", "mean_"))]; sets = {"core signals re-tuned": core, "+ raw backbone similarities": core + raw, "+ heading": core + raw + ["head_known", "head90"], "raw mean-token only": ["ori90", "vpr_log"] + [k for k in raw if k.startswith("mean_")]}
for loss in ("near", "5", "2"):
    for label, free in sets.items():
        e = np.zeros(nq); betas = []
        for a, b in ((0, 1), (1, 0)):
            beta = fit(halves[a], loss, free=free); e[halves[b]] = decode(beta, halves[b]); betas.append(beta)
        g = e_ref - e; print(f"loss {loss:>4} | {label}: held-out {e.mean():.3f} km ({g.mean():+.3f} +- {g.std() / np.sqrt(nq):.3f}) | > 5 km {100 * (e > 5).mean():.1f}% (ref {100 * (e_ref > 5).mean():.1f}%)", flush=True)
        if label == "+ heading": print("      beta (half 1 / half 2): " + ", ".join(f"{k} {b0:.1f}/{b1:.1f}" for k, b0, b1 in zip(names, betas[0].tolist(), betas[1].tolist())), flush=True)
beta = fit(np.arange(nq), "near", free=core + raw); json.dump({"names": names, "beta": beta.tolist()}, open(f"{ROOT}/wm/pair_fit_f0.json", "w")); print("all fold-0 queries, loss near, core + raw:", ", ".join(f"{k} {b:.1f}" for k, b in zip(names, beta.tolist())), flush=True)
