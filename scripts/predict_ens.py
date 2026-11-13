"""Diverse seed ensemble: each member gets its own k-means cell partition (sizes cycle through --cell_sizes) and seed.
Decode = weighted geometric median over the union of every member's top cells and retrieved neighbours.
  --cv    : train on fold-0 train rows, report fold-0 val score for 1..S members (no submission)
  default : train on all train rows, write a validated submission."""
import os, sys, argparse, time
REPO = r"C:\Users\aryan\OneDrive\Desktop\NYU\Courses\Computer Vision\Kaggle comp 4"
sys.path.insert(0, REPO)
import numpy as np, pandas as pd, torch
from sklearn.model_selection import KFold
import geo_features as gf, geo_heads as gh

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["streetclip_grid", "dinov2_l_grid", "dinov3_l_grid", "pe_l_grid"])
ap.add_argument("--pca", type=int, default=512); ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--cell_sizes", type=int, nargs="+", default=[768, 1024, 1536])
ap.add_argument("--nn_weight", type=float, default=0.7); ap.add_argument("--k", type=int, default=32); ap.add_argument("--nn_temp", type=float, default=0.05)
ap.add_argument("--test_cpu", action="store_true", help="keep test features in CPU RAM (needs ~2-3 GB free)")
ap.add_argument("--cv", action="store_true"); ap.add_argument("--out", default="submission_v5_ensemble")
a = ap.parse_args()

df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); sub = pd.read_csv(os.path.join(gf.DATA_DIR, "sample_submission.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
if a.cv:
    (X,) = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], pca_dim=a.pca)
    tr, qrows = next(iter(KFold(5, shuffle=True, random_state=42).split(xy))); Q = X
else:
    X, Q = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], [[gf.feature_path(m, "test") for m in a.models]], pca_dim=a.pca, other_device="cpu" if a.test_cpu else None)
    tr, qrows = np.arange(len(xy)), np.arange(len(Q)); assert len(Q) == len(sub) == 7908
print(f"{'CV fold 0' if a.cv else 'FULL'}: train {len(tr)} query {len(qrows)}", flush=True)

def decode_members(members):
    pts, ws = [], []
    S = len(members)
    for cells, P, sim, nxy in members:
        idx = np.argsort(-P, 1)[:, :30]; pc = np.take_along_axis(P, idx, 1); pc = pc / pc.sum(1, keepdims=True)
        wn = torch.as_tensor(sim / a.nn_temp).softmax(-1).numpy()
        pts += [cells[idx], nxy]; ws += [pc * (1 - a.nn_weight) / S, wn * a.nn_weight / S]
    return gh.geometric_median(np.concatenate(pts, 1), np.concatenate(ws, 1))

def write_submission(members, name):
    pred = decode_members(members); lat, lon = frame.to_latlon(pred)
    lat = np.clip(lat, df.latitude.min() - 0.005, df.latitude.max() + 0.005); lon = np.clip(lon, df.longitude.min() - 0.005, df.longitude.max() + 0.005)
    b = gh.borough_from_xy(pred, xy, boro).argmax(1)
    out = pd.DataFrame({"sample_id": sub.sample_id.values, "borough": [gh.BOROUGHS[i] for i in b], "latitude": lat, "longitude": lon})
    checks = {"rows": len(out) == 7908, "cols": list(out.columns) == ["sample_id", "borough", "latitude", "longitude"],
              "unique ids": out.sample_id.is_unique and set(out.sample_id) == set(range(7908)), "no NaN": not out.isna().any().any(),
              "boroughs": bool(out.borough.isin(gh.BOROUGHS).all()), "lat/lon": bool(out.latitude.between(40.4, 41.0).all() and out.longitude.between(-74.3, -73.6).all())}
    assert all(checks.values()), checks
    path = os.path.join(REPO, "submissions", name + ".csv"); out.to_csv(path, index=False)
    print("  checks ok; wrote", path, "| borough mix", out.borough.value_counts(normalize=True).round(3).to_dict(), flush=True)

members = []; t0 = time.time()
for s in range(a.seeds):
    cells = gh.make_cells(xy[tr], a.cell_sizes[s % len(a.cell_sizes)], seed=s)
    m = gh.train_head(X, xy[tr], boro[tr], cells, epochs=40, tau=0.5, w_con=1.0, seed=100 + s, rows=tr)
    P, _, E = gh.predict(m, Q, rows=qrows); _, _, Etr = gh.predict(m, X, rows=tr)
    sim, ix = gh.knn(E, Etr, a.k); members.append((cells, P, sim, xy[tr][ix])); del m; torch.cuda.empty_cache()
    msg = f"member {s} ({len(cells)} cells) {time.time() - t0:.0f}s"
    if a.cv:
        for sub_n, name in ((1, "this member"), (len(members), f"ensemble of {len(members)}")):
            pred = decode_members(members[-sub_n:] if sub_n == 1 else members)
            lat, lon = frame.to_latlon(pred); km = gh.haversine_km(df.latitude.values[qrows], df.longitude.values[qrows], lat, lon)
            sc = gh.score(boro[qrows], gh.borough_from_xy(pred, xy[tr], boro[tr]).argmax(1), km)
            msg += f" | {name}: {sc['score']:.4f} / {sc['mean_km']:.3f} km / F1 {sc['macro_f1']:.3f}"
    print(msg, flush=True)
    if not a.cv and len(members) >= 2: write_submission(members, a.out)   # one file, overwritten with each added member

print("all done", flush=True)
