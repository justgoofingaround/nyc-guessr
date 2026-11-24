"""Held-out split (members saved with --cv [--holdout 2]): do self-trained members help on the queries they were LABELLED for? There they repeat their label
(scripts/echo_check.py), so the mix's answer for a confident query has been frozen since the first round. Every group gets the pseudo-label file it was trained
with ('-' = plain). Decode (leaderboard settings: orientation 10, place recognition 4, nn_temp 0.02, nn_weight 0.7) per query
  (a) with all members,
  (b) "label-free": only with the members that had NO label for that query (all members when their weight is below --min_free of the total).
Errors by band: A = queries in --band_a file, B = in --band_b file but not A, U = the rest.
  py '' scripts/echo40.py [--min_free 0.15] [--band_a pseudo/x_f50.npz] [--band_b pseudo/x_f75.npz] name=<glob,glob>=<weight>=<label npz or -> ...
"""
import os, sys, glob, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(int(os.environ.get("THREADS", 10)))
P_ = lambda p: p if os.path.isabs(p) else f"{ROOT}/{p}"
args = sys.argv[1:]; OPT = {"--min_free": "0.15", "--band_a": "pseudo/ps_cv40_r3_f50.npz", "--band_b": "pseudo/ps_cv40_r3_f75.npz"}
while args and args[0] in OPT: OPT[args[0]] = args[1]; args = args[2:]
MIN_FREE = float(OPT["--min_free"])
G = []                                                   # (name, files, weight, label rows or None)
for a in args:
    name, src, w, lab = a.split("="); files = [f for s in src.split(",") for f in sorted(glob.glob(P_(s)), key=lambda f: (len(f), f))]
    if not files: print(f"skip {name}: nothing matches {src}"); continue
    G.append((name, files, float(w), None if lab == "-" else np.load(P_(lab))["rows"]))
z0 = np.load(G[0][1][0]); va, tr = z0["va"], z0["tr"]; nq = len(va)
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
Y, B = xy[va], xy[tr]; tt = T(B)
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy().astype(np.float64)
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
def cand(path):
    z = np.load(path); assert np.array_equal(z["va"], va), f"{path}: other split"; nxy = z["nxy"][:, :K]
    j = torch.cat([torch.cdist(T(nxy[i:i + 512]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, -1).numpy()
    P = z["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1); pc /= pc.sum(1, keepdims=True)
    w = torch.as_tensor(z["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy() * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1) ** 4; w /= w.sum(1, keepdims=True)
    return np.concatenate([z["cells"][idx], nxy], 1), np.concatenate([pc * (1 - NNW), w * NNW], 1)
PTS, WS, FREE, WT, NAME = [], [], [], [], []
for name, files, w, rows in G:
    free = np.ones(nq, bool) if rows is None else ~np.isin(va, rows)
    for f in files:
        p, q = cand(f); PTS.append(p); WS.append(q * w); FREE.append(free); WT.append(w); NAME.append(name)
FREE = np.stack(FREE, 1); WT = np.asarray(WT)                                        # [nq, members]
def decode(mask):                                                                    # mask [nq, members] of 0/1 (or weights)
    return np.linalg.norm(gh.geometric_median(np.concatenate(PTS, 1), np.concatenate([w * mask[:, i:i + 1] for i, w in enumerate(WS)], 1)) - Y, axis=1)
A = np.isin(va, np.load(P_(OPT["--band_a"]))["rows"]); Bb = np.isin(va, np.load(P_(OPT["--band_b"]))["rows"]) & ~A; U = ~A & ~Bb
def line(tag, e, ref=None):
    d = "" if ref is None else f" ({(ref - e).mean():+.3f} +- {(ref - e).std() / np.sqrt(nq):.3f})"
    print(f"  {tag:58s} {e.mean():.3f} km{d} | A {e[A].mean():.3f} | B {e[Bb].mean():.3f} | U {e[U].mean():.3f} | > 5 km {100 * (e > 5).mean():.1f}%", flush=True)
print(f"{len(WT)} members ({', '.join(f'{n} {len(f)} x{w:g}' for n, f, w, _ in G)}), {nq} queries: band A {A.sum()}, B {Bb.sum()}, U {U.sum()}")
ones = np.ones_like(FREE, dtype=np.float64); e_all = decode(ones); line("all members", e_all)
share = (FREE * WT).sum(1) / WT.sum(); ok = share >= MIN_FREE
m = np.where(ok[:, None], FREE.astype(np.float64), 1.0); e_free = decode(m)
line(f"label-free members (used for {100 * ok.mean():.0f}% of the queries)", e_free, e_all)
print(f"     share of the weight that is label-free: A {share[A].mean():.2f}, B {share[Bb].mean():.2f}, U {share[U].mean():.2f}")
for f in [float(x) for x in os.environ.get("FRACS", "0.25,0.5").split(",")]:        # in between: labelled members keep a fraction of their weight (env FRACS)
    line(f"labelled members at x{f}", decode(np.where(FREE, 1.0, f)), e_all)
    line(f"labelled members at x{f} where the free share >= {MIN_FREE:g}", decode(np.where(FREE | ~ok[:, None], 1.0, f)), e_all)
for name in ([] if os.environ.get("NOGROUPS") else dict.fromkeys(NAME)):             # each group alone, and the mix without it (env NOGROUPS=1 skips this)
    sel = np.asarray([n == name for n in NAME]); line(f"only {name}", decode(ones * sel)); line(f"without {name}", decode(ones * ~sel), e_all)
