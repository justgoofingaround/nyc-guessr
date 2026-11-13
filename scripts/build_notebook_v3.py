"""Writes nyc_streetview_geolocation.ipynb for the frozen-features pipeline (v3+)."""
import sys, nbformat as nbf
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NYCGuessr: 4 street-view headings → borough + GPS

**Metric:** `0.10 · borough macro-F1 + 0.90 · max(0, 1 − mean_haversine_km / 10)`. GPS mean error is almost everything.

**Approach**
1. **Frozen pretrained ViTs** (StreetCLIP, DINOv2-L, optionally DINOv3-L and Perception-Encoder-L) encode every image once.
   Per view we keep the CLS token plus a **4×4 grid of pooled patch tokens**, so local detail (signs, storefronts,
   building edges) survives. Cached to disk; extraction is resumable (`geo_features.py`).
2. A small **ViewFusion transformer** reads the 4 views × 17 tokens and predicts a distribution over ~1,000
   k-means **geo-cells** (trained with geographically smoothed targets), plus the borough.
3. A **contrastive loss** pulls together training locations that are 100 m grid neighbours, so the embedding
   is good for **retrieving the adjacent training panorama**.
4. **Decoding:** weighted **geometric median** of {top cells by probability} ∪ {retrieved neighbours}. The
   geometric median is the point that minimises *expected distance*, which is exactly what the metric rewards.

| version | change | 1-fold CV | leaderboard |
|---|---|---|---|
| v1 | ConvNeXt-T fine-tuned end-to-end | 0.476 | 0.47658 |
| v2 | frozen StreetCLIP + DINOv2 global features, contrastive head, retrieval | 0.674 | 0.72886 |
| v3 | + 4×4 patch-grid tokens per view, 1024 cells | 0.728 | 0.77420 |
| v4 | + DINOv3-L and Perception-Encoder-L grids, PCA-512 per backbone | 0.751 | pending |

The leaderboard runs ~+0.05 above 1-fold CV: at test time the retrieval bank is all of train, which is denser
than an 80% fold.
""")

md("## 0. Setup & configuration")
code(r"""
import os, sys, time, json
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from sklearn.model_selection import KFold
REPO = os.path.abspath("."); sys.path.insert(0, REPO)
import geo_features as gf, geo_heads as gh

CFG = dict(
    MODELS   = ["streetclip_grid", "dinov2_l_grid", "dinov3_l_grid", "pe_l_grid"],
    PCA      = None,                      # set below: 512 per model (unwhitened) when >2 backbones, so they fit in 8 GB
    CELLS    = 1024, TAU = 0.5,           # geo-cells and the km scale of their soft targets
    EPOCHS   = 40, W_CON = 1.0,           # contrastive weight (positives = locations within 150 m)
    SEEDS    = 3,                         # final ensemble size
    NN_K     = 32, NN_WEIGHT = 0.7, NN_TEMP = 0.05, TOP_CELLS = 30,
    RUN_CV   = True,                      # 1-fold validation before the final fit
    OUT_NAME = "submission_notebook",
)
CFG["PCA"] = 512 if len(CFG["MODELS"]) > 2 else 0
print(json.dumps(CFG, indent=1)); print("device:", gh.DEV, "| data:", gf.DATA_DIR, "| features:", gf.FEAT_DIR)
""")

md("## 1. Data and the 100 m grid\nAll locations are nodes of a regular ~100 m grid: latitude takes only a few hundred distinct values, exactly 0.0008983° apart. Most nodes have a training neighbour one block away, which is why retrieval matters so much.")
code(r"""
df  = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); sub = pd.read_csv(os.path.join(gf.DATA_DIR, "sample_submission.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
print(f"{len(df)} train | {len(sub)} test | boroughs {df.borough.value_counts().to_dict()}")
lat_steps = np.diff(np.sort(df.latitude.unique()))
print(f"distinct latitudes: {df.latitude.nunique()}, typical step {np.median(lat_steps):.7f}° = {np.median(lat_steps) * 110574:.1f} m")
nn_m = torch.cdist(torch.tensor(xy), torch.tensor(xy)).fill_diagonal_(1e9).min(1).values.numpy() * 1000
print(f"nearest other training location: median {np.median(nn_m):.0f} m, share within 150 m {np.mean(nn_m < 150):.0%}")
fig, ax = plt.subplots(figsize=(6, 6))
for b, g in df.groupby("borough"): ax.scatter(g.longitude, g.latitude, s=1, label=b)
ax.set_aspect(1.32); ax.legend(markerscale=8); ax.set_title("training locations"); plt.show()
""")

md("## 2. Feature extraction (cached, resumable)\nEach model takes ~15–35 min for all 79k images on an RTX 4060. Already-finished files are skipped. For long runs prefer `python -u geo_features.py <model>` in a separate terminal.")
code(r"""
for m in CFG["MODELS"]:
    for split in ("train", "test"):
        gf.extract(m, split)
""")

md("## 3. Load features to the GPU\nEach model's tokens are standardised (and PCA-reduced when more than two backbones are used) while streaming from disk straight into fp16 GPU tensors, so CPU RAM never holds the full arrays.")
code(r"""
X, Xte = gh.load_to_gpu([gf.feature_path(m, "train") for m in CFG["MODELS"]],
                        [[gf.feature_path(m, "test") for m in CFG["MODELS"]]], pca_dim=CFG["PCA"] or None)
print("train", tuple(X.shape), "test", tuple(Xte.shape), f"GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB")
""")

md("## 4. Decoding helpers")
code(r"""
def decode_and_borough(P, cells, sim, nxy, bank_xy, bank_boro):
    pred = gh.decode(P, cells, sim, nxy, top_cells=CFG["TOP_CELLS"], nn_temp=CFG["NN_TEMP"], nn_weight=CFG["NN_WEIGHT"])
    return pred, gh.borough_from_xy(pred, bank_xy, bank_boro).argmax(1)

def fit_predict(train_rows, query_X, query_rows, seed):
    '''train on X[train_rows]; return cell probabilities and retrieved neighbours for the query rows.'''
    cells = gh.make_cells(xy[train_rows], CFG["CELLS"], seed=0)
    model = gh.train_head(X, xy[train_rows], boro[train_rows], cells, epochs=CFG["EPOCHS"], tau=CFG["TAU"], w_con=CFG["W_CON"], seed=seed, rows=train_rows)
    P, _, E = gh.predict(model, query_X, rows=query_rows); _, _, Etr = gh.predict(model, X, rows=train_rows)
    sim, ix = gh.knn(E, Etr, CFG["NN_K"])
    return cells, P, sim, xy[train_rows][ix]
""")

md("## 5. One-fold validation")
code(r"""
if CFG["RUN_CV"]:
    tr, va = next(iter(KFold(5, shuffle=True, random_state=42).split(xy)))
    t0 = time.time(); cells, P, sim, nxy = fit_predict(tr, X, va, seed=0)
    pred, b = decode_and_borough(P, cells, sim, nxy, xy[tr], boro[tr])
    lat, lon = frame.to_latlon(pred); km = gh.haversine_km(df.latitude.values[va], df.longitude.values[va], lat, lon)
    print(f"1-fold CV ({time.time() - t0:.0f}s):", {k: round(v, 4) for k, v in gh.score(boro[va], b, km).items()})
    d1 = np.linalg.norm(nxy[:, 0] - xy[va], axis=1)
    print(f"top-1 retrieved neighbour within 150 m: {np.mean(d1 < 0.15):.1%}, within 1 km: {np.mean(d1 < 1):.1%}")
    plt.hist(np.minimum(km, 20), bins=80); plt.xlabel("error km (capped 20)"); plt.title(f"mean {km.mean():.2f} km, median {np.median(km):.2f} km"); plt.show()
""")

md("## 6. Final fit on all training data (seed ensemble) and submission")
code(r"""
all_rows = np.arange(len(xy)); P_sum = 0; sims, nxys = [], []
for s in range(CFG["SEEDS"]):
    t0 = time.time(); cells, P, sim, nxy = fit_predict(all_rows, Xte, np.arange(len(Xte)), seed=100 + s)
    P_sum = P_sum + P; sims.append(sim); nxys.append(nxy); print(f"seed {s}: {time.time() - t0:.0f}s")
pred, b = decode_and_borough(P_sum / CFG["SEEDS"], cells, np.concatenate(sims, 1), np.concatenate(nxys, 1), xy, boro)
lat, lon = frame.to_latlon(pred)
lat = np.clip(lat, df.latitude.min() - 0.005, df.latitude.max() + 0.005); lon = np.clip(lon, df.longitude.min() - 0.005, df.longitude.max() + 0.005)
out = pd.DataFrame({"sample_id": sub.sample_id.values, "borough": [gh.BOROUGHS[i] for i in b], "latitude": lat, "longitude": lon})
checks = {"7908 rows": len(out) == 7908, "4 columns": list(out.columns) == ["sample_id", "borough", "latitude", "longitude"],
          "ids 0..7907 once": set(out.sample_id) == set(range(7908)) and out.sample_id.is_unique, "no NaN": not out.isna().any().any(),
          "valid boroughs": out.borough.isin(gh.BOROUGHS).all(), "lat/lon in NYC": out.latitude.between(40.4, 41.0).all() and out.longitude.between(-74.3, -73.6).all()}
assert all(checks.values()), checks
path = os.path.join(REPO, "submissions", CFG["OUT_NAME"] + ".csv"); out.to_csv(path, index=False)
print("all checks passed ->", path); print("borough mix:", out.borough.value_counts(normalize=True).round(3).to_dict())
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(cells), "cells")
