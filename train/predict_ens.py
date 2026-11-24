"""Diverse seed ensemble: each member gets its own k-means cell partition (sizes cycle through --cell_sizes) and seed.
Decode = weighted geometric median over the union of every member's top cells and retrieved neighbours.
  --cv    : train on fold-0 train rows, report fold-0 val score for 1..S members (no submission)
  default : train on all train rows, write a validated submission.
Parallel use of a big GPU: run several workers, each with its own --members and the same --save_dir (each member is
saved as <save_dir>/m<seed>.npz), then one --merge_dir <save_dir> call scores (with --cv) or writes the submission."""
import os, sys, argparse, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root, wherever it is checked out
sys.path.insert(0, os.path.join(REPO, "core"))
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
ap.add_argument("--out_dir", default=os.path.join(REPO, "submissions"))
ap.add_argument("--members", type=int, nargs="+", help="member seeds to train (default: 0..seeds-1)")
ap.add_argument("--save_dir", help="worker mode: save each trained member here instead of decoding the ensemble")
ap.add_argument("--merge_dir", help="merge mode: decode every saved member in this folder, no training")
ap.add_argument("--weights", nargs="*", default=[], help="merge mode: per-member weights as name=w, e.g. m100=4 (default 1 each)")
ap.add_argument("--aug", type=int, default=0, help="train heads on the features plus K augmented copies (<model>_train_aug{1..K}.npy from extract/extract_feats.py --aug)")
ap.add_argument("--depth", type=int, default=2); ap.add_argument("--width", type=int, default=512); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--drop", type=float, default=0.3); ap.add_argument("--fold", type=int, default=0, help="--cv: which of the 5 folds is held out")
ap.add_argument("--xbm", type=int, default=-1, help="from this epoch on, the contrastive loss ranks against the latest embedding of every training sample (-1 = batch only)")
ap.add_argument("--con_radius", type=float, default=0.15, help="contrastive loss: training samples within this many km are positives")
ap.add_argument("--neg_min", type=float, default=0.0, help="contrastive loss: samples between 0.15 km and this many km from the anchor are neither positives nor negatives")
ap.add_argument("--trans", type=float, default=0.0, help="merge mode: the queries join the retrieval pool of every member that has embeddings saved; a retrieved query passes on this factor times its own location distribution (0 = off; 2 with --trans_delta -0.05 validated on the 60/40 split)")
ap.add_argument("--trans_iters", type=int, default=1, help="rounds of passing distributions between queries (--trans)")
ap.add_argument("--trans_delta", type=float, default=-0.05, help="added to query-query similarities before they compete with query-train similarities")
ap.add_argument("--pseudo", help="npz with rows (query rows) and xy (their predicted positions, km frame): these queries are added to the training set of the heads with the predicted position as label (the retrieval bank stays the labelled data)")
ap.add_argument("--save_pseudo", help="merge mode: write the mix's prediction for its most confident queries (share --pseudo_frac) to this npz, for --pseudo")
ap.add_argument("--pseudo_frac", type=float, default=0.5)
ap.add_argument("--pseudo_skip", type=int, default=-1, help="leave out the pseudo-labelled queries with row %% 2 == this value (cross-fitting: they are then predicted by a head that never saw them)")
ap.add_argument("--holdout", type=int, default=1, help="--cv: hold out this many of the 5 folds (2 = a 60/40 split, the train/test proportion of the competition)")
ap.add_argument("--aug_cpu", action="store_true", help="keep the augmented copies in CPU RAM (large token grids)")
ap.add_argument("--tta", type=int, default=0, help="--cv: average cell probabilities and embeddings of queries and bank over the plain features and this many augmented copies")
ap.add_argument("--d_tok", type=int, default=0, help="per-token retrieval embedding size (0 = off): adds an aligned token InfoNCE loss and a second neighbour list (sim_t, nxy_t) to each member")
ap.add_argument("--w_tok", type=float, default=1.0); ap.add_argument("--tok_temp", type=float, default=0.03)
ap.add_argument("--pool", type=int, default=0, help="average-pool the patch-token grid of the loaded features to pool x pool (0 = as stored)")
ap.add_argument("--orient", type=float, default=0.0, help="merge mode: > 0 multiplies every retrieved neighbour's weight by exp(orient * (c - 1)), c = cosine of the street-grid orientation fingerprints of query and neighbour (scripts/orient.py -> $FEAT_DIR/orient_{train,test}.npy)")
ap.add_argument("--orient_sigma", type=float, default=0.3); ap.add_argument("--orient_power", type=float, default=2.0)
ap.add_argument("--vpr", type=float, default=0.0, help="merge mode: > 0 multiplies every retrieved neighbour's weight by c ** vpr, c = mean over the four views of the cosine between the place-recognition descriptors of query and neighbour (scripts/vpr_feats.py -> $FEAT_DIR/vpr_megaloc_{train,test}.npy; fold 0: 4 is best)")
ap.add_argument("--gate_dir", help="merge mode: folder of REGION classifiers = members saved with coarse --cell_sizes (32-256 cells) for the same queries. Every candidate of every member is multiplied by (geometric mean over the classifiers of the probability of the candidate's region) ** gate, a product of experts: a confident region classifier can veto look-alike places elsewhere. Fold 0 (scripts/coarse_gate.py): 1.860 -> 1.76-1.78 km; the members' own cell mass per region as the gate gives nothing. The classifiers must not be trained on pseudo labels of the queries they gate.")
ap.add_argument("--gate", type=float, default=1.0, help="exponent for the retrieved neighbours (needs --gate_dir)")
ap.add_argument("--gate_cells", type=float, default=-1.0, help="exponent for the cell centres (default: the same as --gate)")
ap.add_argument("--labels", nargs="*", default=[], help="merge mode: name=npz per self-trained member = the pseudo-label file it was trained with (--pseudo). On those queries the member only repeats its label (scripts/echo_check.py), so with --lf_weight < 1 its weight is multiplied by that factor there (60/40 split, scripts/echo40.py: 1.989 -> 1.936 km at 0)")
ap.add_argument("--lf_weight", type=float, default=1.0, help="weight factor of a member on the queries it was pseudo-labelled for (needs --labels; 1 = off)")
ap.add_argument("--lf_min", type=float, default=0.15, help="queries whose label-free members hold less than this share of the total weight are decoded with all members at full weight")
a = ap.parse_args()

df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); sub = pd.read_csv(os.path.join(gf.DATA_DIR, "sample_submission.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
todo = list(a.members if a.members is not None else range(a.seeds))
if a.save_dir and not a.merge_dir:   # resumable workers: skip members already saved (e.g. before a Colab restart)
    todo = [s for s in todo if not os.path.exists(os.path.join(a.save_dir, f"m{s}.npz"))]
    if not todo: print("all members already saved in", a.save_dir, flush=True); sys.exit()
if a.cv:
    tr, qrows = list(KFold(5, shuffle=True, random_state=42).split(xy))[a.fold]
    if a.holdout > 1:
        folds = list(KFold(5, shuffle=True, random_state=42).split(xy))
        qrows = np.sort(np.concatenate([folds[(a.fold + i) % 5][1] for i in range(a.holdout)])); tr = np.setdiff1d(np.arange(len(xy)), qrows)
    if not a.merge_dir:
        X, *XA = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], [[gf.feature_path(m, f"train_aug{k}") for m in a.models] for k in range(1, max(a.aug, a.tta) + 1)],
                                pca_dim=a.pca, other_device="cpu" if a.aug_cpu else None); Q = X
else:
    tr, qrows = np.arange(len(xy)), np.arange(len(sub)); assert len(sub) == 7908
    if not a.merge_dir:
        X, Q, *XA = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], [[gf.feature_path(m, "test") for m in a.models]]
                                   + [[gf.feature_path(m, f"train_aug{k}") for m in a.models] for k in range(1, a.aug + 1)], pca_dim=a.pca,
                                   other_device=["cpu" if a.test_cpu else None] + ["cpu" if a.aug_cpu else None] * a.aug)
        assert len(Q) == 7908
def pool_tokens(T, G):
    '''[N, 4, 1 + g*g, F] -> [N, 4, 1 + G*G, F]: the CLS token is kept, the g x g patch grid is average-pooled to G x G.'''
    n, v, t, f = T.shape; g = int(round((t - 1) ** 0.5))
    if not G or G >= g: return T
    out = torch.empty((n, v, 1 + G * G, f), dtype=T.dtype, device=T.device)
    for i in range(0, n, 256):
        x = T[i:i + 256].to(gh.DEV); p = x[:, :, 1:].float().reshape(-1, g, g, f).permute(0, 3, 1, 2)
        p = torch.nn.functional.adaptive_avg_pool2d(p, G).permute(0, 2, 3, 1).reshape(len(x), v, G * G, f)
        out[i:i + 256] = torch.cat([x[:, :, :1], p.to(T.dtype)], 2).to(T.device)
    return out
if a.pool and not a.merge_dir:
    same = Q is X; X = pool_tokens(X, a.pool); Q = X if same else pool_tokens(Q, a.pool); XA = [pool_tokens(t, a.pool) for t in XA]; gh.empty_cache()
print(f"{f'CV fold {a.fold}' if a.cv else 'FULL'}: train {len(tr)} query {len(qrows)}" + (f" | {a.aug} augmented copies" if a.aug and not a.merge_dir else ""), flush=True)

def decode_members(members, wts=None):
    pts, ws = [], []
    wts = [1.0] * len(members) if wts is None else wts; S = sum(wts)
    if a.trans > 0 and EMB is not None and len(EMB) == len(members): return decode_trans(members, wts, EMB)
    lfm = LF if LF is not None and LF.shape[1] == len(members) else None      # [queries, members] weight factors of the label-free decode
    for i_m, ((cells, P, sim, nxy), w) in enumerate(zip(members, wts)):
        S_m = S / w   # member weight w / S
        lf = 1.0 if lfm is None else lfm[:, i_m:i_m + 1]
        idx = np.argsort(-P, 1)[:, :30]; pc = np.take_along_axis(P, idx, 1); pc = pc / pc.sum(1, keepdims=True)
        wn = torch.as_tensor(sim / a.nn_temp).softmax(-1).numpy()
        if ORI is not None:      # neighbours whose street directions differ from the query's lose weight
            j = ORI[2].query(nxy.reshape(-1, 2))[1].reshape(nxy.shape[:2]); wn = wn * np.exp(a.orient * (np.einsum("qd,qkd->qk", ORI[1], ORI[0][j]) - 1)); wn = wn / wn.sum(1, keepdims=True)
        if VPR is not None:      # neighbours that the place-recognition model finds unlike the query lose weight
            j = VPR[1].query(nxy.reshape(-1, 2))[1].reshape(nxy.shape[:2]); wn = wn * np.clip(np.take_along_axis(VPR[0], j, 1), 1e-3, None) ** a.vpr; wn = wn / wn.sum(1, keepdims=True)
        if GATE is not None:     # candidates in regions that the region classifiers find unlikely lose weight
            if a.gate > 0: wn = wn * _gate(nxy) ** a.gate; wn = wn / wn.sum(1, keepdims=True)
            if a.gate_cells > 0: pc = pc * _gate(cells[idx]) ** a.gate_cells; pc = pc / pc.sum(1, keepdims=True)
        pts += [cells[idx], nxy]; ws += [pc * (1 - a.nn_weight) / S_m * lf, wn * a.nn_weight / S_m * lf]
    pts, ws = np.concatenate(pts, 1), np.concatenate(ws, 1); pred = gh.geometric_median(pts, ws)
    if a.save_pseudo and a.merge_dir:      # confidence = share of the candidate mass within 1 km of the prediction
        conf = (ws * (np.linalg.norm(pts - pred[:, None], axis=2) < 1.0)).sum(1) / ws.sum(1); sel = np.argsort(-conf)[: int(a.pseudo_frac * len(pred))]
        np.savez(a.save_pseudo, rows=np.asarray(qrows)[sel].astype(np.int64), xy=pred[sel].astype(np.float32), conf=conf[sel].astype(np.float32))
        msg = f"  pseudo labels: {len(sel)} of {len(pred)} queries (confidence >= {conf[sel].min():.2f}) -> {a.save_pseudo}"
        if a.cv: e = np.linalg.norm(pred - xy[qrows], axis=1); msg += f" | their error: mean {e[sel].mean():.3f} km, > 1 km {100 * (e[sel] > 1).mean():.1f}%, > 5 km {100 * (e[sel] > 5).mean():.1f}% (all queries: {e.mean():.3f} km)"
        print(msg, flush=True)
    return pred

EMB = None      # merge mode with --trans: per member (Eq, Etr) or None, aligned with the member list
LF = None       # merge mode with --labels and --lf_weight < 1: [queries, members] factor on a member's weight (lf_weight where the member had a pseudo label for the query)
def _factors(ix, isq):
    '''Orientation and place-recognition factors of the neighbours ix [nq, k] of every query: rows of the bank, or (where isq) rows of the query set.'''
    f = torch.ones(ix.shape, dtype=torch.float64); r = torch.arange(len(ix))[:, None]; it, iq = torch.where(isq, 0, ix), torch.where(isq, ix, 0)
    if ORI is not None:
        Dq, Dt = torch.as_tensor(ORI[1]), torch.as_tensor(ORI[0]); c = torch.where(isq, torch.einsum("qd,qkd->qk", Dq, Dq[iq]), torch.einsum("qd,qkd->qk", Dq, Dt[it])); f = f * torch.exp(a.orient * (c - 1))
    if VPR is not None:
        if len(VPR) < 3: VPR.append(_vpr_qq())
        c = torch.where(isq, torch.as_tensor(VPR[2])[r, iq], torch.as_tensor(VPR[0])[r, it]); f = f * c.clamp_min(1e-3).double() ** a.vpr
    return f.float()

def decode_trans(members, wts, emb):
    '''decode_members with the queries in the retrieval pool. Every member's candidates become one distribution per query over
    all points (training points + every member's cell centres): p0 = the standard decode. For members with embeddings, the
    top-k is then taken over training points and the other queries together; a retrieved query contributes a.trans * p0[that query].'''
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    B = xy[tr]; nq, nt, k = len(members[0][1]), len(tr), members[0][2].shape[1]
    offs = np.cumsum([0] + [len(m[0]) for m in members]); PTS = np.concatenate([B] + [m[0] for m in members]).astype(np.float64)
    cells_p = torch.zeros(nq, len(PTS)); std = torch.zeros(nq, len(PTS)); new = torch.zeros(nq, len(PTS)); Wq = torch.zeros(nq, nq)
    for i, ((cells, P, sim, nxy), w, e) in enumerate(zip(members, wts, emb)):
        if LF is not None and LF.shape[1] == len(members): w = w * T(LF[:, i:i + 1])      # per-query member weight [nq, 1]
        v, ix = T(P).topk(30, 1); cells_p.scatter_add_(1, ix + nt + offs[i], w * (1 - a.nn_weight) * v / v.sum(1, keepdim=True))
        ixs = torch.cat([torch.cdist(T(nxy[j:j + 512]).reshape(-1, 2), T(B)).argmin(1) for j in range(0, nq, 512)]).reshape(nq, k)
        om = (T(sim) / a.nn_temp).softmax(-1) * _factors(ixs, torch.zeros_like(ixs, dtype=torch.bool)); om = om / om.sum(1, keepdim=True) * w * a.nn_weight
        std.scatter_add_(1, ixs, om)
        if e is None: new.scatter_add_(1, ixs, om); continue
        Eq, Et = T(e[0]), T(e[1]); s_qq = Eq @ Eq.T; s_qq.fill_diagonal_(-9)
        v, ix = torch.cat([Eq @ Et.T, s_qq + a.trans_delta], 1).topk(k, 1); isq = ix >= nt
        om = (v / a.nn_temp).softmax(-1) * _factors(torch.where(isq, ix - nt, ix), isq); om = om / om.sum(1, keepdim=True) * w * a.nn_weight
        new.scatter_add_(1, ix.clamp_max(nt - 1), om * (~isq)); Wq.scatter_add_(1, (ix - nt).clamp_min(0), om * isq)
    p0 = std + cells_p; p0 = p0 / p0.sum(1, keepdim=True)
    p1 = p0
    for _ in range(a.trans_iters): p1 = new + cells_p + a.trans * (Wq @ (p1 / p1.sum(1, keepdim=True)))      # each round passes the queries' distributions one step further
    print(f"  queries in the pool: {sum(e is not None for e in emb)} of {len(members)} members have embeddings; share of all weight that went through other queries {100 * float(Wq.sum() / (new.sum() + cells_p.sum() + Wq.sum())):.1f}%", flush=True)
    out = []
    for j in range(0, nq, 1024):
        wj, ij = p1[j:j + 1024].topk(min(1024, p1.shape[1]), 1); out.append(gh.geometric_median(PTS[ij.numpy()], wj.double().numpy()))
    return np.concatenate(out)

def write_submission(members, name, wts=None):
    pred = decode_members(members, wts); lat, lon = frame.to_latlon(pred)
    lat = np.clip(lat, df.latitude.min() - 0.005, df.latitude.max() + 0.005); lon = np.clip(lon, df.longitude.min() - 0.005, df.longitude.max() + 0.005)
    b = gh.borough_from_xy(pred, xy, boro).argmax(1)
    out = pd.DataFrame({"sample_id": sub.sample_id.values, "borough": [gh.BOROUGHS[i] for i in b], "latitude": lat, "longitude": lon})
    checks = {"rows": len(out) == 7908, "cols": list(out.columns) == ["sample_id", "borough", "latitude", "longitude"],
              "unique ids": out.sample_id.is_unique and set(out.sample_id) == set(range(7908)), "no NaN": not out.isna().any().any(),
              "boroughs": bool(out.borough.isin(gh.BOROUGHS).all()), "lat/lon": bool(out.latitude.between(40.4, 41.0).all() and out.longitude.between(-74.3, -73.6).all())}
    assert all(checks.values()), checks
    os.makedirs(a.out_dir, exist_ok=True); path = os.path.join(a.out_dir, name + ".csv"); out.to_csv(path, index=False)
    print("  checks ok; wrote", path, "| borough mix", out.borough.value_counts(normalize=True).round(3).to_dict(), flush=True)

def cv_msg(members, sub_n, name, wts=None):
    pred = decode_members(members[-sub_n:], None if wts is None else wts[-sub_n:])
    lat, lon = frame.to_latlon(pred); km = gh.haversine_km(df.latitude.values[qrows], df.longitude.values[qrows], lat, lon)
    sc = gh.score(boro[qrows], gh.borough_from_xy(pred, xy[tr], boro[tr]).argmax(1), km)
    return f" | {name}: {sc['score']:.4f} / {sc['mean_km']:.3f} km / F1 {sc['macro_f1']:.3f}"

ORI = None        # (fingerprints of the bank rows, of the queries, KD-tree of the bank positions)
if a.orient > 0 and a.merge_dir:
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(REPO, "extract")); from orient import fingerprint
    _D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy")), a.orient_sigma, a.orient_power)
    ORI = (_D[tr], _D[qrows] if a.cv else fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_test.npy")), a.orient_sigma, a.orient_power), cKDTree(xy[tr]))
    assert len(ORI[1]) == len(qrows); print(f"orientation fingerprints: neighbour weights x exp({a.orient:g} x (cosine - 1)), sigma {a.orient_sigma:g} deg, power {a.orient_power:g}", flush=True)
VPR = None        # ([query, bank row] mean cosine of the place-recognition descriptors of the four views, KD-tree of the bank positions)
if a.vpr > 0 and a.merge_dir:
    from scipy.spatial import cKDTree
    _V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); _Q = _V[qrows] if a.cv else np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_test.npy"), mmap_mode="r")
    assert len(_Q) == len(qrows); _dev = "cuda" if torch.cuda.is_available() else "cpu"; _B = torch.as_tensor(np.asarray(_V[tr], np.float32).reshape(len(tr), -1), device=_dev)
    VPR = [torch.cat([(torch.as_tensor(np.asarray(_Q[i:i + 512], np.float32).reshape(-1, _B.shape[1]), device=_dev) @ _B.T / 4).cpu() for i in range(0, len(qrows), 512)]).numpy(), cKDTree(xy[tr])]; del _B
    def _vpr_qq():      # query-query similarities, only needed by --trans
        A = torch.as_tensor(np.asarray(_Q, np.float32).reshape(len(qrows), -1), device=_dev); return torch.cat([(A[i:i + 512] @ A.T / 4).cpu() for i in range(0, len(A), 512)]).numpy()
    print(f"place-recognition descriptors: neighbour weights x (mean cosine of the four views) ** {a.vpr:g}", flush=True)
GATE = None       # region classifiers: [(P [queries, regions], KD-tree of the region centres)]
if a.gate_dir and a.merge_dir and max(a.gate, a.gate_cells) > 0:
    import re; from scipy.spatial import cKDTree
    assert a.trans <= 0, "--gate_dir is only implemented for the plain decode (no --trans)"
    GATE = []
    for f in sorted(f for f in os.listdir(a.gate_dir) if re.fullmatch(r"m\d+\.npz", f)):
        z = np.load(os.path.join(a.gate_dir, f)); assert len(z["P"]) == len(qrows) and ("va" not in z.files or len(z["va"]) == 0 or np.array_equal(z["va"], qrows)), f"{f}: other queries"
        GATE.append((z["P"].astype(np.float64), cKDTree(z["cells"])))
    assert GATE, f"no members in {a.gate_dir}"
    if a.gate_cells < 0: a.gate_cells = a.gate
    print(f"region gate: {len(GATE)} classifiers ({', '.join(str(g[0].shape[1]) for g in GATE)} regions) from {a.gate_dir}: neighbours x P(region) ** {a.gate:g}, cells x P(region) ** {a.gate_cells:g}", flush=True)
def _gate(pts):
    '''pts [queries, k, 2] (km frame) -> [queries, k]: geometric mean over the region classifiers of the probability of each point's region'''
    s_ = 0.0
    for Pg, tree in GATE: s_ = s_ + np.log(np.take_along_axis(Pg, tree.query(pts.reshape(-1, 2))[1].reshape(pts.shape[:2]), 1) + 1e-4)
    return np.exp(s_ / len(GATE))
if a.merge_dir:
    import re; files = sorted((f for f in os.listdir(a.merge_dir) if re.fullmatch(r"m\d+\.npz", f)), key=lambda f: int(f[1:-4]))
    members = [tuple(np.load(os.path.join(a.merge_dir, f))[k] for k in ("cells", "P", "sim", "nxy")) for f in files]
    if a.trans > 0:
        EMB = []
        for f in files:
            z = np.load(os.path.join(a.merge_dir, f)); EMB.append((z["Eq"], z["Etr"]) if "Eq" in z.files and len(z["Etr"]) == len(tr) else None)
    wmap = {k: float(v) for k, v in (w.split("=") for w in a.weights)}
    wts = [wmap.get(f[:-4], 1.0) for f in files]
    if a.labels and a.lf_weight != 1.0:
        lmap = dict(l.split("=", 1) for l in a.labels); _c = {}
        def _lab(p):
            if p not in _c: _c[p] = np.isin(qrows, np.load(p)["rows"])
            return _c[p]
        lab = np.stack([_lab(lmap[f[:-4]]) if f[:-4] in lmap else np.zeros(len(qrows), bool) for f in files], 1); w_ = np.asarray(wts)
        share = ((~lab) * w_).sum(1) / w_.sum(); use = share >= a.lf_min; LF = np.where(lab & use[:, None], a.lf_weight, 1.0)
        print(f"  label-free decode: {int(lab.any(0).sum())} of {len(files)} members have a label file ({len(set(lmap) - set(f[:-4] for f in files))} names match no member); weight x{a.lf_weight:g} on the queries a member was labelled for; "
              f"used for {100 * use.mean():.0f}% of the queries (label-free share of the weight >= {a.lf_min:g}; mean share {share.mean():.2f})", flush=True)
    print(f"merging {len(members)} members from {a.merge_dir}: {[f[:-4] + ('' if w == 1 else f'(x{w:g})') for f, w in zip(files, wts)]}", flush=True)
    if a.cv:
        for n in (range(1, len(members) + 1) if a.trans <= 0 and not os.environ.get("CV_LAST") else [len(members)]): print(f"members {n}" + cv_msg(members[:n], n, f"ensemble of {n}", wts[:n]), flush=True)
    else: write_submission(members, a.out, wts)
    print("all done", flush=True); sys.exit()

TX, t_rows, t_xy, t_boro = X if not a.merge_dir else None, tr, xy[tr], boro[tr]        # training table of the heads
if a.pseudo and not a.merge_dir:
    z = np.load(a.pseudo); prow, pxy = z["rows"].astype(np.int64), z["xy"].astype(np.float32)
    if a.pseudo_skip >= 0: k_ = prow % 2 != a.pseudo_skip; prow, pxy = prow[k_], pxy[k_]
    pb = gh.borough_from_xy(pxy, xy[tr], boro[tr]).argmax(1)
    if a.cv: assert np.isin(prow, qrows).all(), "pseudo rows must be held-out rows"; t_rows = np.concatenate([tr, prow])
    else:
        assert not a.aug, "augmented copies do not cover test rows"
        n_ = len(X); dev_ = X.device; Xc = X.cpu(); del X; gh.empty_cache()      # build the joint table in CPU RAM: two copies do not fit on the GPU
        TX = torch.cat([Xc, Q[torch.as_tensor(prow)].cpu()]); del Xc; TX = TX.to(dev_); X = TX[:n_]; t_rows = np.concatenate([tr, n_ + np.arange(len(prow))])
    t_xy = np.concatenate([xy[tr], pxy]); t_boro = np.concatenate([boro[tr], pb])
    print(f"pseudo labels: {len(prow)} queries join the {len(tr)} training rows" + (f" (rows with row % 2 == {a.pseudo_skip} left out)" if a.pseudo_skip >= 0 else ""), flush=True)
members = []; t0 = time.time()
for s in todo:
    cells = gh.make_cells(xy[tr], a.cell_sizes[s % len(a.cell_sizes)], seed=s)
    m = gh.train_head(TX, t_xy, t_boro, cells, epochs=a.epochs, tau=0.5, w_con=1.0, seed=100 + s, rows=t_rows, X_aug=XA[:a.aug],
                      depth=a.depth, width=a.width, drop=a.drop, d_tok=a.d_tok, w_tok=a.w_tok, tok_temp=a.tok_temp, xbm=a.xbm, neg_min=a.neg_min, con_radius=a.con_radius)
    P, _, E, *Tq = gh.predict(m, Q, rows=qrows, with_tok=bool(a.d_tok)); _, _, Etr, *Ttr = gh.predict(m, X, rows=tr, with_tok=bool(a.d_tok))
    if a.tta and a.cv:      # test-time augmentation with the augmented feature copies (queries are train rows here)
        sim0, ix0 = gh.knn(E, Etr, a.k); plain = (cells, P, sim0, xy[tr][ix0]); nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
        for T_ in XA[:a.tta]:
            P2, _, E2 = gh.predict(m, T_, rows=qrows); _, _, Etr2 = gh.predict(m, T_, rows=tr); P, E, Etr = P + P2, E + E2, Etr + Etr2
        P, E, Etr = P / (1 + a.tta), nrm(E), nrm(Etr)
    sim, ix = gh.knn(E, Etr, a.k); members.append((cells, P, sim, xy[tr][ix])); del m; gh.empty_cache()
    msg = f"member {s} ({len(cells)} cells) {time.time() - t0:.0f}s"; extra = {}
    if a.tta and a.cv: msg += cv_msg([plain], 1, 'without TTA')
    if a.d_tok:      # second neighbour list from the aligned token embedding, rescaled to the spread of the CLS similarities
        sim_t, ix_t = gh.knn(Tq[0], Ttr[0], a.k); sim_t = (sim_t - sim_t.mean()) / (sim_t.std() + 1e-9) * sim.std() + sim.mean()
        extra = dict(sim_t=sim_t.astype(np.float32), nxy_t=xy[tr][ix_t])
        if a.cv:
            d = lambda ixx: np.linalg.norm(xy[tr][ixx[:, 0]] - xy[qrows], axis=1)
            alt = (cells, P, sim_t, extra['nxy_t'])
            msg += (f" | top-1 neighbour within 0.3 km: embedding {100 * (d(ix) < 0.3).mean():.1f}%, aligned tokens {100 * (d(ix_t) < 0.3).mean():.1f}%"
                    + cv_msg([alt], 1, 'aligned neighbours') + cv_msg([members[-1], alt], 2, 'both lists'))
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True); tmp = os.path.join(a.save_dir, f"m{s}.tmp.npz")
        np.savez(tmp, cells=cells, P=P.astype(np.float32), sim=sim, nxy=members[-1][3], Eq=E.astype(np.float16), Etr=Etr.astype(np.float16),
                 tr=np.asarray(tr, np.int32), va=np.asarray(qrows if a.cv else [], np.int32), **extra); os.replace(tmp, os.path.join(a.save_dir, f"m{s}.npz"))
        if a.cv: msg += cv_msg(members, 1, "this member")
    elif a.cv: msg += cv_msg(members, 1, "this member") + cv_msg(members, len(members), f"ensemble of {len(members)}")
    print(msg, flush=True)
    if not a.cv and not a.save_dir and len(members) >= 2: write_submission(members, a.out)   # one file, overwritten with each added member

print("all done", flush=True)
