"""From the faint watermarks of a location (scripts/wm_marks.py) to the panorama's own heading.

The marks form ONE fixed constellation in the panorama's frame. The four photos are compass-aligned, so the rotation of the
constellation about the vertical is the compass direction of the panorama's zero meridian; for a Street View car that is
the driving direction, i.e. the bearing of the street (no learning, no external data: it is read from the photos themselves).

  py '' scripts/wm_heading.py      ->  $ROOT/wm/constellation.npy [K, 3] (azimuth, elevation, support)
                                       $FEAT_DIR/wm_heading_{train,test}.npy [N, 4]: heading (degrees, 0..360), marks that agree, runner-up, marks found
"""
import os, sys, numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
ROOT = os.environ.get("ROOT", "."); THR = float(os.environ.get("WM_NCC", 0.25)); TOL_EL = 4.5
def marks(split):
    z = np.load(f"{ROOT}/wm/marks_{split}.npz"); m = z["ncc"] >= THR; n = len(gf.image_paths(split)) // 4; loc = z["loc"][m]
    o = np.argsort(loc, kind="stable"); cut = np.searchsorted(loc[o], np.arange(n + 1)); az, el, c = z["az"][m].astype(np.float64)[o], z["el"][m].astype(np.float64)[o], z["ncc"][m][o]
    return [(az[cut[i]:cut[i + 1]], el[cut[i]:cut[i + 1]], c[cut[i]:cut[i + 1]]) for i in range(n)]
def cdiff(a, b, period=360.0): return (a - b + period / 2) % period - period / 2
def cluster(rel, el, n_loc, min_share=0.02):
    '''greedy: densest spot of the (relative azimuth, elevation) cloud -> a constellation point; remove its members; repeat'''
    out = []; live = np.ones(len(rel), bool)
    while True:
        h = np.histogram2d(rel[live] % 360, el[live], bins=[np.arange(0, 360.5, 0.5), np.arange(-37, 42, 1.0)])[0]
        h = sum(np.roll(h, s, 0) for s in (-2, -1, 0, 1, 2)); h = sum(np.pad(h, ((0, 0), (3, 3)))[:, 3 + s:3 + s + h.shape[1]] for s in (-3, -2, -1, 0, 1, 2, 3))
        i, j = np.unravel_index(h.argmax(), h.shape)
        if h[i, j] < min_share * n_loc: break
        a0, e0 = i * 0.5 + 0.25, -37 + j + 0.5; m = live & (np.abs(cdiff(rel, a0)) < 1.5) & (np.abs(el - e0) < 4.0)
        a1 = (a0 + cdiff(rel[m], a0).mean()) % 360; e1 = el[m].mean(); m = live & (np.abs(cdiff(rel, a1)) < 1.5) & (np.abs(el - e1) < 4.0)
        out.append(((a1 + cdiff(rel[m], a1).mean()) % 360, el[m].mean(), int(m.sum()))); live &= ~m
    return np.asarray(sorted(out), np.float64).reshape(-1, 3)
def vote(M, C):
    '''-> [n, 4]: heading, number of marks that agree with it, runner-up (same count for the best other heading), marks found'''
    out = np.full((len(M), 4), np.nan); out[:, 1:] = 0
    for i, (a, e, c) in enumerate(M):
        out[i, 3] = len(a)
        if len(a) < 2: continue
        ok = np.abs(e[:, None] - C[None, :, 1]) <= TOL_EL; mi, ci = np.nonzero(ok)
        if len(mi) < 2: continue
        psi = (a[mi] - C[ci, 0]) % 360; h = np.bincount((psi * 4).astype(np.int64) % 1440, minlength=1440).astype(np.float64); hs = sum(np.roll(h, s) for s in range(-4, 5))
        b = hs.argmax(); p0 = b / 4 + 0.125; m = np.abs(cdiff(psi, p0)) < 1.25; p1 = (p0 + cdiff(psi[m], p0).mean()) % 360; m = np.abs(cdiff(psi, p1)) < 1.25
        far = np.abs(cdiff(np.arange(1440) / 4 + 0.125, p1)) > 6; out[i, 0] = (p1 + cdiff(psi[m], p1).mean()) % 360; out[i, 1] = len(np.unique(mi[m])); out[i, 2] = hs[far].max()
    return out
tr = marks("train"); n = len(tr); print(f"train: {n} locations, {sum(len(a) for a, _, _ in tr)} marks with NCC >= {THR} (mean {np.mean([len(a) for a, _, _ in tr]):.1f} per location)", flush=True)
psi0 = np.full(n, np.nan)        # bootstrap: the pair of marks 24.75 degrees apart near elevation -20
for i, (a, e, c) in enumerate(tr):
    best = 0
    for p in np.flatnonzero((e > -26) & (e < -14)):
        for j in np.flatnonzero((np.abs((a - a[p]) % 360 - 24.75) < 1.0) & (e - e[p] > -1.0) & (e - e[p] < 4.0)):
            if c[p] + c[j] > best: best = c[p] + c[j]; psi0[i] = a[p]
k = np.isfinite(psi0); print(f"bootstrap pair found on {k.sum()} locations ({100 * k.mean():.0f}%)", flush=True)
C = cluster(np.concatenate([(tr[i][0] - psi0[i]) % 360 for i in np.flatnonzero(k)]), np.concatenate([tr[i][1] for i in np.flatnonzero(k)]), int(k.sum()))
for it in range(2):
    V = vote(tr, C); good = (V[:, 1] >= 3) & (V[:, 1] >= V[:, 2] + 2)
    print(f"round {it}: constellation of {len(C)} marks; heading with >= 3 agreeing marks and a clear margin: {100 * good.mean():.1f}% of the locations", flush=True)
    C = cluster(np.concatenate([(tr[i][0] - V[i, 0]) % 360 for i in np.flatnonzero(good)]), np.concatenate([tr[i][1] for i in np.flatnonzero(good)]), int(good.sum()), min_share=0.01)
C[:, 0] = (C[:, 0] - C[np.argmin(np.abs(C[:, 1] + 20.2) + np.abs(cdiff(C[:, 0], 0.0))), 0]) % 360; C = C[np.argsort(C[:, 0])]      # zero = the first mark of the bootstrap pair
np.save(f"{ROOT}/wm/constellation.npy", C); print(f"constellation ({len(C)} marks: azimuth, elevation, share of locations where it was found):\n  " + " ".join(f"({a:.1f},{e:.1f},{s / good.sum():.2f})" for a, e, s in C), flush=True)
for split, M in (("train", tr), ("test", marks("test"))):
    V = vote(M, C); np.save(os.path.join(gf.FEAT_DIR, f"wm_heading_{split}.npy"), V.astype(np.float32)); m = V[:, 1] - V[:, 2]
    print(f"{split}: {len(V)} locations, marks found {np.nanmean(V[:, 3]):.1f} per location | heading from >= 2 agreeing marks: {100 * (V[:, 1] >= 2).mean():.1f}%, >= 3: {100 * (V[:, 1] >= 3).mean():.1f}%, >= 4: {100 * (V[:, 1] >= 4).mean():.1f}% | margin over the runner-up >= 2: {100 * (m >= 2).mean():.1f}%", flush=True)
# sanity: does the heading behave like a street bearing?
from orient import fingerprint
V = np.load(os.path.join(gf.FEAT_DIR, "wm_heading_train.npy")).astype(np.float64); ok = (V[:, 1] >= 3) & (V[:, 1] >= V[:, 2] + 2); psi = V[:, 0]
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); peak = D.argmax(1) * 0.5; d = np.abs(cdiff(psi, peak, 90.0))[ok]
print(f"heading vs the line-based street bearing (both mod 90): within 2 deg {100 * (d < 2).mean():.0f}%, within 5 deg {100 * (d < 5).mean():.0f}% (a random direction: 4% / 11%); sharpest quarter of the fingerprints: within 2 deg {100 * (d[D.max(1)[ok] > np.quantile(D.max(1), 0.75)] < 2).mean():.0f}%")
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude)
from scipy.spatial import cKDTree
ix = np.flatnonzero(ok); t = cKDTree(xy[ix]); dd, jj = t.query(xy[ix], k=2); near = dd[:, 1] < 0.15; a, b = psi[ix][near], psi[ix[jj[:, 1]]][near]; rng = np.random.default_rng(0); r = psi[ix][rng.permutation(len(ix))][near]
for name, x in (("nearest train neighbour within 150 m", b), ("a random other location", r)):
    print(f"  {name}: headings agree mod 90 within 2 deg {100 * (np.abs(cdiff(a, x, 90.0)) < 2).mean():.0f}%, within 5 deg {100 * (np.abs(cdiff(a, x, 90.0)) < 5).mean():.0f}% | mod 180 within 5 deg {100 * (np.abs(cdiff(a, x, 180.0)) < 5).mean():.0f}% | same direction within 5 deg {100 * (np.abs(cdiff(a, x, 360.0)) < 5).mean():.0f}%  ({near.sum()} pairs)")
