"""Cross-encoder re-ranker for retrieved neighbours.

The heads' pooled embeddings put a training photo within 150 m of the query at rank 1 for only 25% of the fold-0 queries,
yet one is in the top 200 for 97% of the queries that have such a neighbour, and the queries where the ranking fails carry
60% of the error. This model reads the query and ONE candidate together (the tokens of both locations in one transformer)
and scores "is this candidate a neighbour of the query". It is trained on training rows only: anchors are training rows,
candidates are their true neighbours plus look-alikes taken from the heads' own ranking.

  python rerank.py --models pe_l_448g8 dv3_512g8 --cand_dir $ROOT/frozen/six8_cv --cv --out $ROOT/rerank/r1_f0.npz
  --cv [--fold 0 --holdout 1]: queries = held-out rows (scores are printed);  without --cv: all rows train, test queries
Output npz: cand [n_q, K] (rows of train.csv), logit [n_q, K], sim [n_q, K] (the heads' mean similarity), q (query rows), tr.
"""
import os, sys, time, glob, argparse, math
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_features as gf, geo_heads as gh

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--cand_dir", required=True, help="members (m*.npz with Eq, Etr) of the same split: their mean similarity gives the candidate lists")
ap.add_argument("--cv", action="store_true"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--holdout", type=int, default=1)
ap.add_argument("--pca", type=int, default=256); ap.add_argument("--K", type=int, default=200, help="candidates per query that get a score")
ap.add_argument("--K_train", type=int, default=100, help="negatives are drawn from the top K_train of the heads' ranking of the training rows")
ap.add_argument("--C", type=int, default=16, help="candidates per anchor in a training step"); ap.add_argument("--bs", type=int, default=32, help="anchors per step")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--width", type=int, default=384); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--in_drop", type=float, default=0.2)
ap.add_argument("--radius", type=float, default=0.15, help="km: candidates this close to the anchor are positives; the target decays beyond it")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval_every", type=int, default=5); ap.add_argument("--eval_K", type=int, default=64)
ap.add_argument("--pair_bs", type=int, default=1024, help="pairs per forward pass when scoring")
ap.add_argument("--out", required=True)
a = ap.parse_args()
DEV = gh.DEV; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
if DEV.type == "cuda": torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------- rows, features, candidate lists
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
if a.cv:
    folds = list(KFold(5, shuffle=True, random_state=42).split(xy))
    q = np.sort(np.concatenate([folds[(a.fold + i) % 5][1] for i in range(a.holdout)])); tr = np.setdiff1d(np.arange(len(xy)), q)
    X, = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], pca_dim=a.pca); Q = X; qsel = torch.as_tensor(q)
else:
    tr = np.arange(len(xy)); X, Q = gh.load_to_gpu([gf.feature_path(m, "train") for m in a.models], [[gf.feature_path(m, "test") for m in a.models]], pca_dim=a.pca, other_device="cpu")
    q = np.arange(len(Q)); qsel = torch.as_tensor(q)
files = sorted(glob.glob(os.path.join(a.cand_dir, "m*.npz"))); assert files, a.cand_dir
St = Sq = 0
for f in files:
    m = np.load(f); assert np.array_equal(m["tr"], tr), f"{f}: other training rows"
    if a.cv: assert np.array_equal(m["va"], q), f"{f}: other query rows"
    Et = torch.tensor(m["Etr"].astype(np.float32), device=DEV); Eq = torch.tensor(m["Eq"].astype(np.float32), device=DEV); assert len(Eq) == len(q)
    St = St + Et @ Et.T; Sq = Sq + Eq @ Et.T
St /= len(files); Sq /= len(files); St.fill_diagonal_(-9.0)
K = min(a.K, len(tr) - 1); KT = min(a.K_train, len(tr) - 1)
sim_q, cq = Sq.topk(K, 1); ct = St.topk(KT, 1).indices.cpu().numpy(); del St, Sq, Et, Eq; gh.empty_cache()       # indices into tr
XY = torch.tensor(xy[tr], device=DEV); trg = torch.as_tensor(tr, device=X.device); nbrs = gh.neighbour_lists(xy[tr], a.radius)
V, T_, F_in = X.shape[1], X.shape[2], X.shape[3]
print(f"{'CV' if a.cv else 'FULL'}: train rows {len(tr)}, queries {len(q)}, features {tuple(X.shape[1:])} from {len(a.models)} backbones, candidate lists from {len(files)} members; "
      f"{100 * np.mean([len(n) > 0 for n in nbrs]):.0f}% of the training rows have a neighbour within {a.radius * 1000:.0f} m", flush=True)

# ---------------------------------------------------------------- model
class CrossRank(nn.Module):
    '''[CLS] + all tokens of the query (4 views x T) + all tokens of the candidate -> transformer -> one logit.'''
    def __init__(self):
        super().__init__()
        w = a.width; self.inp = nn.Sequential(nn.LayerNorm(F_in), nn.Dropout(a.in_drop), nn.Linear(F_in, w))
        self.view = nn.Parameter(torch.zeros(V, 1, w)); self.pos = nn.Parameter(torch.zeros(1, T_, w)); self.seg = nn.Parameter(torch.zeros(2, 1, 1, w))
        self.cls = nn.Parameter(torch.zeros(1, 1, w))
        for p in (self.view, self.pos, self.seg, self.cls): nn.init.normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(w, a.heads, w * 2, dropout=a.drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, a.depth, enable_nested_tensor=False); self.norm = nn.LayerNorm(w); self.out = nn.Linear(w, 1)
    def forward(self, xq, xc):                               # [B, V, T, F] each
        B = len(xq)
        hq = (self.inp(xq.float()) + self.view + self.pos + self.seg[0]).reshape(B, V * T_, -1)
        hc = (self.inp(xc.float()) + self.view + self.pos + self.seg[1]).reshape(B, V * T_, -1)
        h = self.enc(torch.cat([self.cls.expand(B, -1, -1), hq, hc], 1))
        return self.out(self.norm(h[:, 0])).squeeze(-1)
model = CrossRank().to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
steps = len(tr) // a.bs; total = a.epochs * steps; warm = max(1, int(0.05 * total))
def set_lr(s):
    f = s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    for g in opt.param_groups: g["lr"] = a.lr * f
def amp(): return torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda")

def target(d): return torch.where(d <= a.radius, torch.ones_like(d), torch.exp(-(d - a.radius) / a.radius))
def sample(an):
    '''-> candidates [B, C] (indices into tr) for the anchors an: up to 3 true neighbours, 2 random rows, look-alikes from the heads' ranking.'''
    out = np.empty((len(an), a.C), np.int64)
    for i, j in enumerate(an):
        pos = nbrs[j]; pos = rng.permutation(pos)[:3] if len(pos) else pos
        c = np.concatenate([pos, rng.integers(0, len(tr), 2), ct[j][rng.choice(KT, min(KT, a.C + 2), replace=False)], rng.integers(0, len(tr), a.C)])
        _, first = np.unique(c, return_index=True); c = c[np.sort(first)]; out[i] = c[c != j][:a.C]
    return out

@torch.no_grad()
def score(cand):
    '''cand [n_q, k] (indices into tr) -> logits [n_q, k] for every query.'''
    model.eval(); k = cand.shape[1]; per = max(1, a.pair_bs // k); out = []
    for i in range(0, len(q), per):
        xq = Q[qsel[i:i + per].to(Q.device)].to(DEV); c = cand[i:i + per]
        xc = X[trg[c.reshape(-1).to(trg.device)]].to(DEV)
        with amp(): out.append(model(xq.repeat_interleave(k, 0), xc).float().view(len(xq), k))
    model.train(); return torch.cat(out)

Yq = torch.tensor(xy[q], device=DEV) if a.cv else None
def report(tag, k):
    cand = cq[:, :k]; lg = score(cand); d = (XY[cand] - Yq[:, None]).norm(dim=-1); has = (d < a.radius).any(1); ar = torch.arange(len(q), device=DEV)
    order = lg.argsort(1, descending=True); dr = d.gather(1, order); msg = f"[{tag}] top {k} candidates, {100 * has.float().mean():.1f}% of the queries have a neighbour among them | neighbour at rank 1: heads {100 * (d[:, 0] < a.radius)[has].float().mean():.1f}% -> re-ranked {100 * (dr[:, 0] < a.radius)[has].float().mean():.1f}%"
    msg += f" | in the top 5: {100 * (d[:, :5] < a.radius).any(1)[has].float().mean():.1f}% -> {100 * (dr[:, :5] < a.radius).any(1)[has].float().mean():.1f}%"
    kk = min(32, k); C_ = XY[cand].cpu().numpy(); L = lg.cpu().double(); S = sim_q[:, :k].cpu().double() / 0.02; km = lambda p: np.linalg.norm(p - xy[q], axis=1).mean()
    def dec(sc, t=1.0):                                        # geometric median of the kk best candidates under the score sc, weights softmax(sc / t)
        o = sc.argsort(1, descending=True)[:, :kk]; return km(gh.geometric_median(np.take_along_axis(C_, o.numpy()[:, :, None], 1), (sc.gather(1, o) / t).softmax(-1).numpy()))
    msg += f" | kNN-only decode: heads {dec(S):.3f} km" + "".join(f", re-ranked T={t:g} {dec(L, t):.3f}" for t in (0.5, 1.0, 2.0)) + "".join(f", heads + {lam:g} x logit {dec(S + lam * L):.3f}" for lam in (0.5, 1.0))
    print(msg, flush=True)

# ---------------------------------------------------------------- training
print(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {1 + 2 * V * T_} tokens per pair, {steps} steps/epoch x {a.epochs}, {a.bs} anchors x {a.C} candidates per step", flush=True)
step = 0; t0 = time.time()
for ep in range(a.epochs):
    perm = rng.permutation(len(tr)); tot = 0.0
    for s in range(steps):
        an = perm[s * a.bs:(s + 1) * a.bs]; c = torch.as_tensor(sample(an), device=DEV); ant = torch.as_tensor(an, device=DEV)
        y = target((XY[c] - XY[ant][:, None]).norm(dim=-1))                                   # [B, C]
        xq = X[trg[ant.to(trg.device)]].to(DEV).repeat_interleave(a.C, 0); xc = X[trg[c.reshape(-1).to(trg.device)]].to(DEV)
        if rng.random() < 0.5: xq, xc = xc, xq                # the relation is symmetric
        set_lr(step); step += 1
        with amp(): lg = model(xq, xc).float().view(len(an), a.C)
        lw = -((y / y.sum(1, keepdim=True).clamp_min(1e-6)) * lg.log_softmax(-1)).sum(1); ok = y.sum(1) > 0.5
        loss = (lw[ok].mean() if ok.any() else 0.0) + F.binary_cross_entropy_with_logits(lg, y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
    print(f"epoch {ep} loss {tot / steps:.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.cv and (ep % a.eval_every == a.eval_every - 1) and ep < a.epochs - 1: report(f"epoch {ep}", min(a.eval_K, K))

if a.cv: report("final", min(a.eval_K, K)); report("final", K)
lg = score(cq)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out + ".tmp.npz", cand=tr[cq.cpu().numpy()].astype(np.int32), logit=lg.cpu().numpy().astype(np.float32), sim=sim_q.cpu().numpy().astype(np.float32), q=np.asarray(q, np.int32), tr=np.asarray(tr, np.int32))
os.replace(a.out + ".tmp.npz", a.out); print("saved", a.out, "| all done", flush=True)
