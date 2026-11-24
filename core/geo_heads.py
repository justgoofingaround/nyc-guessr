"""Heads on frozen features for NYCGuessr: geometry, geo-cells, the fusion model, training, and decoding.

Shapes: features X [N, 4 views, F] float32; coordinates in a local km frame xy [N, 2].
"""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans

BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


FDT = torch.float32 if DEV.type == "mps" else None   # MPS has no float64; CUDA/CPU keep numpy's dtype


def empty_cache():
    if DEV.type == "cuda": torch.cuda.empty_cache()
    elif DEV.type == "mps": torch.mps.empty_cache()


# ---------------------------------------------------------------- geometry
class Frame:
    '''Equirectangular km frame around a reference point (accurate to <0.1% across NYC).'''
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.kx, self.ky = 111.320 * math.cos(math.radians(lat0)), 110.574
    def to_xy(self, lat, lon): return np.stack([(np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * self.ky], -1)
    def to_latlon(self, xy): xy = np.asarray(xy); return self.lat0 + xy[..., 1] / self.ky, self.lon0 + xy[..., 0] / self.kx

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def score(boro_true, boro_pred, km):
    from sklearn.metrics import f1_score
    f1 = f1_score(boro_true, boro_pred, average="macro", labels=list(range(5)))
    return dict(score=0.1 * f1 + 0.9 * max(0.0, 1 - float(np.mean(km)) / 5), mean_km=float(np.mean(km)), median_km=float(np.median(km)), macro_f1=float(f1))


def load_to_gpu(paths_train, paths_other=(), chunk=500, pca_dim=None, other_device=None):
    '''Standardise each feature file (stats from a train subsample) and concatenate along the feature axis,
    streaming chunk by chunk from the .npy memmaps straight into fp16 GPU tensors (no full CPU copy).
    pca_dim: project each model's standardised features onto its top principal components (fit on the
    train subsample) so several backbones fit in GPU memory; components are whitened to unit variance.
    Returns [train tensor] + [one tensor per entry of paths_other]; each entry is a list of per-model paths.
    other_device="cpu" keeps the paths_other tensors in CPU RAM (predict() moves batches to the GPU); a list gives one
    device per entry of paths_other (None = GPU).'''
    stats = []
    for p in paths_train:
        A = np.load(p, mmap_mode="r"); S = torch.tensor(A[::7].reshape(-1, A.shape[-1]).astype(np.float32), device=DEV)
        mu, sd = S.mean(0), S.std(0) + 1e-6; W = None
        if pca_dim:
            Z = (S - mu) / sd; _, sv, V = torch.linalg.svd(Z[torch.randperm(len(Z), device=DEV)[:40000]], full_matrices=False)
            W = V[:pca_dim].T                                                            # [D, k], no whitening (whitening cost 0.02 CV)
        stats.append((mu, sd, W)); del S
    out = []
    for j, paths in enumerate([paths_train] + list(paths_other)):
        arrs = [np.load(p, mmap_mode="r") for p in paths]
        n = len(arrs[0]); shape = arrs[0].shape[1:-1] + (sum((W.shape[1] if W is not None else a.shape[-1]) for a, (_, _, W) in zip(arrs, stats)),)
        dev_j = DEV if j == 0 else (other_device[j - 1] if isinstance(other_device, (list, tuple)) else other_device) or DEV
        T = torch.empty((n,) + shape, dtype=torch.float16, device=dev_j)
        for i in range(0, n, chunk):
            parts = []
            for a, (mu, sd, W) in zip(arrs, stats):
                z = (torch.as_tensor(np.asarray(a[i:i + chunk]), device=DEV).float() - mu) / sd
                parts.append(z @ W if W is not None else z)
            T[i:i + chunk] = torch.cat(parts, -1).half().to(T.device)
        out.append(T)
    return out


def make_cells(xy, k, seed=0):
    return KMeans(k, n_init=1, random_state=seed).fit(xy).cluster_centers_.astype(np.float32)


# ---------------------------------------------------------------- model
class ViewFusion(nn.Module):
    '''Input [B, 4, F] (one vector per view) or [B, 4, T, F] (T tokens per view, e.g. CLS + 4x4 patch grid).
    Tokens -> linear projection + view embedding + token-position embedding -> small transformer with a CLS
    token -> pooled embedding -> geo-cell head and borough head.'''
    def __init__(self, f_in, n_cells, width=512, depth=2, drop=0.3, view_drop=0.15, n_tok=1, d_tok=0):
        super().__init__()
        self.tok = nn.Linear(width, d_tok) if d_tok else None      # per-token retrieval embedding (aligned late interaction)
        self.inp = nn.Sequential(nn.LayerNorm(f_in), nn.Dropout(drop), nn.Linear(f_in, width))
        self.view = nn.Parameter(torch.zeros(4, 1, width)); self.pos = nn.Parameter(torch.zeros(1, n_tok, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 8, width * 2, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.cell_head = nn.Linear(width, n_cells)
        self.boro_head = nn.Linear(width, 5)
        self.view_drop = view_drop
    def forward(self, x, with_tok=False):
        '''with_tok: also return the aligned token embedding [B, V*T*d_tok] (unit norm; the dot product of two samples is the mean
        cosine of their tokens at the same view and grid position).'''
        x = x.float()
        if x.dim() == 3: x = x.unsqueeze(2)
        B, V, T, _ = x.shape
        h = (self.inp(x) + self.view + self.pos).reshape(B, V * T, -1)
        mask = None
        if self.training and self.view_drop > 0:          # randomly hide whole views (never all four)
            m = torch.rand(B, V, device=x.device) < self.view_drop
            m[m.all(1)] = False
            mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), m.repeat_interleave(T, 1)], 1)
        h = self.enc(torch.cat([self.cls.expand(B, -1, -1), h], 1), src_key_padding_mask=mask)
        e = self.norm(h[:, 0])
        if not with_tok: return self.cell_head(e), self.boro_head(e), e
        t = F.normalize(self.tok(self.norm(h[:, 1:])), dim=-1).flatten(1) / (V * T) ** 0.5
        return self.cell_head(e), self.boro_head(e), e, t


def soft_targets(xy, cells, tau):
    '''Geographic label smoothing: q_k ∝ exp(-dist(cell_k, y) / tau).'''
    d = torch.cdist(xy, cells)
    return (-d / tau).softmax(-1)


def neighbour_lists(xy, radius):
    from scipy.spatial import cKDTree
    t = cKDTree(xy); return [np.array([j for j in t.query_ball_point(p, radius) if j != i], dtype=np.int64) for i, p in enumerate(xy)]


def train_head(X, xy, boro, cells, X_val=None, epochs=40, bs=256, lr=1e-3, wd=0.05, tau=1.0, w_boro=0.3,
               width=512, depth=2, drop=0.3, view_drop=0.15, seed=0, verbose=False,
               w_con=0.0, con_radius=0.15, con_temp=0.05, rows=None, X_aug=(), d_tok=0, w_tok=1.0, tok_temp=0.03,
               xbm=-1, neg_min=0.0):
    '''w_con > 0 adds a multi-positive InfoNCE loss on the embedding: training locations within con_radius km
    (adjacent 100 m grid nodes) are positives. Batches are built as (anchor, random neighbour) pairs so every
    batch contains positives. rows: optional indices into X selecting the training rows (xy/boro are already
    aligned to them), so a shared GPU feature tensor is never copied.
    X_aug: tensors shaped like X holding the same samples under image augmentation; every sample of every batch is
    read from a random one of X and these copies, so the head cannot memorise one exact feature vector per image.
    d_tok > 0 (needs w_con > 0): a second InfoNCE loss, weight w_tok, on the aligned token embedding (ViewFusion.forward with_tok).
    xbm >= 0: from this epoch on the contrastive loss also ranks against a memory of every training sample's latest embedding
    (no gradient), so the look-alike places of the whole training set are negatives, not only the 254 others of the batch.
    neg_min: samples between con_radius and neg_min km from the anchor are neither positives nor negatives.'''
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xt = X if torch.is_tensor(X) else torch.tensor(X, dtype=torch.float16, device=DEV)   # fp16 on GPU; cast per batch in the model
    R = torch.as_tensor(np.arange(len(xy)) if rows is None else rows, device=DEV)
    src = [Xt] + list(X_aug)
    def feats(idx):
        r = R[idx]
        if len(src) == 1: return Xt[r]
        c = torch.randint(len(src), (len(r),), device=DEV); out = torch.empty((len(r),) + tuple(Xt.shape[1:]), dtype=Xt.dtype, device=DEV)
        for k, T_ in enumerate(src):
            m = c == k
            if m.any(): out[m] = T_[r[m].to(T_.device)].to(DEV)
        return out
    yt, bt = torch.tensor(xy, dtype=FDT, device=DEV), torch.tensor(boro, device=DEV)
    C = torch.tensor(cells, dtype=FDT, device=DEV)
    model = ViewFusion(X.shape[-1], len(cells), width, depth, drop, view_drop, n_tok=X.shape[2] if X.ndim == 4 else 1, d_tok=d_tok).to(DEV)
    X = xy  # length reference below = number of training rows
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(X) / (bs // 2 if w_con > 0 else bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    cnt = np.bincount(boro, minlength=5); bw = torch.tensor((cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float32, device=DEV)
    nbrs = neighbour_lists(xy, con_radius) if w_con > 0 else None
    mem = torch.zeros(len(xy), width, device=DEV) if xbm >= 0 and w_con > 0 else None
    filled = torch.zeros(len(xy), dtype=torch.bool, device=DEV)
    for ep in range(epochs):
        model.train(); tot = 0
        if nbrs is None:
            order = torch.randperm(len(X), device=DEV); batches = [order[i:i + bs] for i in range(0, len(X), bs)]
        else:       # half the batch anchors, half a random grid neighbour of each anchor (or a random sample)
            anchors = rng.permutation(len(X)); h = bs // 2; batches = []
            for i in range(0, len(X), h):
                a = anchors[i:i + h]
                p = np.array([rng.choice(nbrs[j]) if len(nbrs[j]) else rng.integers(len(X)) for j in a])
                batches.append(torch.tensor(np.concatenate([a, p]), device=DEV))
        for idx in batches:
            cl, bl, e, *zt = model(feats(idx), with_tok=bool(d_tok))
            q = soft_targets(yt[idx], C, tau)
            loss = -(q * cl.log_softmax(-1)).sum(-1).mean() + w_boro * F.cross_entropy(bl, bt[idx], weight=bw)
            if w_con > 0:
                z = F.normalize(e, dim=-1); sim = z @ z.T / con_temp
                eye = torch.eye(len(idx), dtype=torch.bool, device=DEV)
                dist = torch.cdist(yt[idx], yt[idx]); pos = (dist < con_radius) & ~eye
                logits = sim.masked_fill(eye | ((dist >= con_radius) & (dist < neg_min)), -1e4)
                if mem is not None and ep >= xbm:
                    use = filled.clone(); use[idx] = False; mi = use.nonzero().squeeze(1)
                    dm = torch.cdist(yt[idx], yt[mi]); pm = dm < con_radius
                    logits = torch.cat([logits, (z @ mem[mi].T / con_temp).masked_fill((dm >= con_radius) & (dm < neg_min), -1e4)], 1)
                    pos = torch.cat([pos, pm], 1)
                logp = logits.log_softmax(-1)
                has = pos.any(1)
                con = -(logp * pos).sum(1)[has] / pos.sum(1)[has]
                loss = loss + w_con * con.mean()
                if d_tok:
                    pb = pos[:, :len(idx)]; logp = (zt[0] @ zt[0].T / tok_temp).masked_fill(eye, -1e4).log_softmax(-1); hb = pb.any(1)
                    loss = loss + w_tok * (-(logp * pb).sum(1)[hb] / pb.sum(1)[hb]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
            if mem is not None: mem[idx] = z.detach().float(); filled[idx] = True
        if verbose and (ep % 10 == 0 or ep == epochs - 1): print(f"  ep {ep:3d} loss {tot / len(X):.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, X, bs=512, rows=None, with_tok=False):
    '''-> cell probabilities, borough probabilities, embeddings (unit norm) [, aligned token embeddings fp16 if with_tok]'''
    model.eval(); P, B, E, T = [], [], [], []
    rows = np.arange(len(X)) if rows is None else np.asarray(rows)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        xb = X[torch.as_tensor(r, device=X.device)].to(DEV) if torch.is_tensor(X) else torch.as_tensor(X[r], device=DEV)
        cl, bl, e, *t = model(xb, with_tok=with_tok)
        P.append(cl.softmax(-1).cpu()); B.append(bl.softmax(-1).cpu()); E.append(F.normalize(e, dim=-1).cpu())
        if with_tok: T.append(t[0].half().cpu())
    out = (torch.cat(P).numpy(), torch.cat(B).numpy(), torch.cat(E).numpy())
    return out + (torch.cat(T).numpy(),) if with_tok else out


# ---------------------------------------------------------------- decoding
def geometric_median(points, weights, iters=50, eps=1e-6):
    '''Weighted geometric median per row (Weiszfeld). points [N, M, 2], weights [N, M] -> [N, 2].
    This is the point that minimises expected distance under the weighted candidate distribution,
    i.e. exactly what the mean-haversine metric rewards.'''
    P = torch.as_tensor(points, dtype=torch.float64); W = torch.as_tensor(weights, dtype=torch.float64)
    W = W / W.sum(1, keepdim=True)
    z = (W.unsqueeze(-1) * P).sum(1)                                   # start at the weighted mean
    for _ in range(iters):
        d = (P - z.unsqueeze(1)).norm(dim=-1).clamp_min(eps)
        w = W / d
        z = (w.unsqueeze(-1) * P).sum(1) / w.sum(1, keepdim=True)
    return z.numpy()


def knn(query, bank, k):
    '''cosine top-k on L2-normalised float arrays -> (similarities [N,k], indices [N,k]).'''
    q, b = torch.as_tensor(query, dtype=FDT, device=DEV), torch.as_tensor(bank, dtype=FDT, device=DEV)
    S, I = [], []
    for i in range(0, len(q), 2048):
        s, ix = (q[i:i + 2048] @ b.T).topk(k, dim=-1); S.append(s.cpu()); I.append(ix.cpu())
    return torch.cat(S).numpy(), torch.cat(I).numpy()


def decode(p_cell, cells, nn_sim=None, nn_xy=None, top_cells=30, cell_temp=1.0, nn_temp=0.05, nn_weight=0.0):
    '''Candidate set = top cells (weights p^(1/T)) ∪ retrieved neighbours (weights softmax(sim/t) * nn_weight);
    answer = weighted geometric median.'''
    idx = np.argsort(-p_cell, 1)[:, :top_cells]
    pts = cells[idx]; w = np.take_along_axis(p_cell, idx, 1) ** (1 / cell_temp)
    w = w / w.sum(1, keepdims=True)
    if nn_weight > 0 and nn_sim is not None:
        wn = torch.as_tensor(nn_sim / nn_temp).softmax(-1).numpy() * nn_weight
        pts = np.concatenate([pts, nn_xy], 1); w = np.concatenate([w * (1 - nn_weight), wn], 1)
    return geometric_median(pts, w)


def borough_from_xy(xy_pred, xy_bank, boro_bank, k=15):
    '''majority borough among the k training locations closest to the predicted point.'''
    d = torch.cdist(torch.as_tensor(xy_pred, dtype=torch.float32), torch.as_tensor(xy_bank, dtype=torch.float32))
    nn_idx = d.topk(k, largest=False).indices.numpy()
    votes = np.zeros((len(xy_pred), 5)); np.add.at(votes, (np.arange(len(xy_pred))[:, None], boro_bank[nn_idx]), 1)
    return votes / k
