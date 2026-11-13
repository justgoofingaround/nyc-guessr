"""Train heads on all training data (several seeds) and write a validated submission.
usage: python predict_test.py --models streetclip dinov2_l --seeds 3 --out NAME"""
import os, sys, argparse, time
REPO = r"C:\Users\aryan\OneDrive\Desktop\NYU\Courses\Computer Vision\Kaggle comp 4"
sys.path.insert(0, REPO)
import numpy as np, pandas as pd
import geo_features as gf, geo_heads as gh

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--cells", type=int, default=512); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--w_con", type=float, default=1.0); ap.add_argument("--out", required=True); ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--pca", type=int, default=0)
ap.add_argument("--nn_weight", type=float, default=0.7); ap.add_argument("--k", type=int, default=32); ap.add_argument("--nn_temp", type=float, default=0.05)
a = ap.parse_args()

df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); sub = pd.read_csv(os.path.join(gf.DATA_DIR, "sample_submission.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values

X, Xte = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], [[gf.feature_path(m, "test") for m in a.models]], pca_dim=a.pca or None)
assert len(Xte) == len(sub) == 7908, (Xte.shape, len(sub))
print(f"train {tuple(X.shape)} test {tuple(Xte.shape)}", flush=True)

cells = gh.make_cells(xy, a.cells, seed=0)
P_sum = 0; nn_sims, nn_xys = [], []; t0 = time.time()
for s in range(a.seeds):
    model = gh.train_head(X, xy, boro, cells, epochs=a.epochs, w_con=a.w_con, tau=a.tau, seed=100 + s)
    P, _, E = gh.predict(model, Xte); _, _, Etr = gh.predict(model, X)
    sim, ix = gh.knn(E, Etr, a.k)
    P_sum = P_sum + P; nn_sims.append(sim); nn_xys.append(xy[ix])
    print(f"seed {s} done {time.time() - t0:.0f}s", flush=True)
P = P_sum / a.seeds
# pool retrieved neighbours from every seed (each seed's similarities keep their own softmax mass)
sim = np.concatenate(nn_sims, 1); nxy = np.concatenate(nn_xys, 1)
pred = gh.decode(P, cells, sim, nxy, top_cells=30, cell_temp=1.0, nn_temp=a.nn_temp, nn_weight=a.nn_weight)
lat, lon = frame.to_latlon(pred)
lat = np.clip(lat, df.latitude.min() - 0.005, df.latitude.max() + 0.005); lon = np.clip(lon, df.longitude.min() - 0.005, df.longitude.max() + 0.005)
b = gh.borough_from_xy(pred, xy, boro).argmax(1)
out = pd.DataFrame({"sample_id": sub.sample_id.values, "borough": [gh.BOROUGHS[i] for i in b], "latitude": lat, "longitude": lon})
checks = {"rows": len(out) == 7908, "cols": list(out.columns) == ["sample_id", "borough", "latitude", "longitude"],
          "unique ids": out.sample_id.is_unique and set(out.sample_id) == set(range(7908)), "no NaN": not out.isna().any().any(),
          "boroughs": out.borough.isin(gh.BOROUGHS).all(), "lat/lon": out.latitude.between(40.4, 41.0).all() and out.longitude.between(-74.3, -73.6).all()}
assert all(checks.values()), checks
path = os.path.join(REPO, "submissions", a.out + ".csv"); out.to_csv(path, index=False)
print("checks ok:", checks); print("wrote", path); print("borough mix", out.borough.value_counts(normalize=True).round(3).to_dict())
