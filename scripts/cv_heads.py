"""CV experiments on cached features. usage: python cv_heads.py --models streetclip [dinov2_l] [--folds 5] [--quick]"""
import os, sys, argparse, time, json, itertools
sys.path.insert(0, r"C:\Users\aryan\OneDrive\Desktop\NYU\Courses\Computer Vision\Kaggle comp 4")
import numpy as np, pandas as pd, torch
from sklearn.model_selection import KFold
import geo_features as gf, geo_heads as gh

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["streetclip"]); ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--quick", action="store_true"); ap.add_argument("--cells", type=int, default=512)
ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--width", type=int, default=512); ap.add_argument("--drop", type=float, default=0.3)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--tag", default=""); ap.add_argument("--w_con", type=float, default=0.0); ap.add_argument("--con_temp", type=float, default=0.05); ap.add_argument("--pca", type=int, default=0)
a = ap.parse_args()

df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values

(X,) = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], pca_dim=a.pca or None)      # fp16 on GPU, standardised
print(f"X {tuple(X.shape)} {X.dtype} from {a.models}", flush=True)
Xg = (X[:, :, 0] if X.ndim == 4 else X).float().reshape(len(X), -1)            # global (CLS) part for raw retrieval
Xflat = torch.nn.functional.normalize(Xg, dim=-1).cpu().numpy(); del Xg

kf = list(KFold(a.folds, shuffle=True, random_state=42).split(xy))
if a.quick: kf = kf[:1]
val_idx = np.concatenate([v for _, v in kf])
res = {}
oof = {"P": {}, "E": {}, "B": {}}
t0 = time.time()
# raw-feature retrieval baseline + head, per fold
raw_preds, head_preds, cells_by_fold = {}, {}, {}
for f, (tr, va) in enumerate(kf):
    s, ix = gh.knn(Xflat[va], Xflat[tr], 32)
    raw_preds[f] = (s, xy[tr][ix])
    cells = gh.make_cells(xy[tr], a.cells, seed=f); cells_by_fold[f] = cells
    model = gh.train_head(X, xy[tr], boro[tr], cells, epochs=a.epochs, tau=a.tau, width=a.width, drop=a.drop, lr=a.lr, wd=a.wd, seed=f, w_con=a.w_con, con_temp=a.con_temp, rows=tr)
    P, B, E = gh.predict(model, X, rows=va); _, _, Etr = gh.predict(model, X, rows=tr)
    s2, ix2 = gh.knn(E, Etr, 32)
    head_preds[f] = (P, B, s2, xy[tr][ix2], tr, va)
    for name, nxy_ in (("raw", xy[tr][ix]), ("learned", xy[tr][ix2])):
        d1 = np.linalg.norm(nxy_[:, 0] - xy[va], axis=1); d5 = np.linalg.norm(nxy_[:, :5] - xy[va][:, None], axis=2).min(1)
        print(f"  {name} retrieval: top1 within 150m {np.mean(d1 < 0.15):.3f}, within 1km {np.mean(d1 < 1):.3f}; top5 any within 150m {np.mean(d5 < 0.15):.3f}", flush=True)
    print(f"fold {f} done {time.time() - t0:.0f}s", flush=True)

def evaluate(fn):
    pred = np.zeros((len(df), 2), np.float32); bpred = np.zeros(len(df), int)
    for f, (tr, va) in enumerate(kf):
        p, bp = fn(f, tr, va); pred[va] = p; bpred[va] = bp
    lat, lon = frame.to_latlon(pred[val_idx])
    km = gh.haversine_km(df.latitude.values[val_idx], df.longitude.values[val_idx], lat, lon)
    return gh.score(boro[val_idx], bpred[val_idx], km)

def boro_xy(p, tr): return gh.borough_from_xy(p, xy[tr], boro[tr]).argmax(1)

# A) raw kNN: geometric median of neighbours
for k, t in itertools.product([1, 5, 10, 20], [0.02, 0.05]):
    def fn(f, tr, va, k=k, t=t):
        s, nxy = raw_preds[f]; w = torch.as_tensor(s[:, :k] / t).softmax(-1).numpy()
        p = gh.geometric_median(nxy[:, :k], w); return p, boro_xy(p, tr)
    res[f"rawknn k{k} t{t}"] = evaluate(fn)
# B) head only
for top, T in itertools.product([1, 10, 30, 100], [0.5, 1.0, 2.0]):
    def fn(f, tr, va, top=top, T=T):
        P, B, s2, nxy, _, _ = head_preds[f]; p = gh.decode(P, cells_by_fold[f], top_cells=top, cell_temp=T); return p, boro_xy(p, tr)
    res[f"head top{top} T{T}"] = evaluate(fn)
# C) head + learned-embedding kNN
for nw, k, t in itertools.product([0.3, 0.5, 0.7, 0.9], [5, 10, 32], [0.01, 0.02, 0.05]):
    def fn(f, tr, va, nw=nw, k=k, t=t):
        P, B, s2, nxy, _, _ = head_preds[f]
        p = gh.decode(P, cells_by_fold[f], s2[:, :k], nxy[:, :k], top_cells=30, cell_temp=1.0, nn_temp=t, nn_weight=nw); return p, boro_xy(p, tr)
    res[f"head+knn nw{nw} k{k} t{t}"] = evaluate(fn)
# borough from classifier head, for comparison with the best GPS decode
best = min(res, key=lambda k: res[k]["mean_km"])
out = pd.DataFrame(res).T.sort_values("mean_km")
print(out.head(12).round(4).to_string()); print("\nbest:", best, res[best])
print("raw kNN best:", out[out.index.str.startswith("rawknn")].iloc[0].round(4).to_dict())
print("head best   :", out[out.index.str.startswith("head top")].iloc[0].round(4).to_dict())
print(f"total {time.time() - t0:.0f}s")
json.dump({"args": vars(a), "best": best, "res": res}, open(os.path.join(os.path.dirname(__file__), f"cv_{'_'.join(a.models)}{a.tag}.json"), "w"))


