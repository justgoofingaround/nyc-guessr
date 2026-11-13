"""Fine-tune the last blocks of StreetCLIP end to end on the geo task, then extract grid features with it.

Same objective as the frozen-feature head (geo_heads.train_head): soft geo-cell CE + borough CE + multi-positive
InfoNCE over locations within 150 m, with a ViewFusion head over CLS + 4x4 patch-grid tokens of the 4 views.
The fine-tuned backbone is saved to FT_DIR/streetclip_<tag>.pt and its features become model "streetclip_<tag>_grid"
in geo_features (so cv_heads.py / predict_test.py can use them like any other backbone).

  python -u finetune_streetclip.py --fold 0          # CV: train on fold-0 train rows, extract train features
  python -u finetune_streetclip.py --fold -1         # final: all train rows, extract train + test features
Resumable: a checkpoint is written every epoch.
"""
import os, sys, math, time, json, argparse
os.environ.setdefault("HF_HOME", r"D:\Computer Vision\Kaggle Competition 4\hf_cache")
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.io import decode_jpeg
from sklearn.model_selection import KFold
import geo_features as gf, geo_heads as gh

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--n_train", type=int, default=8, help="number of final transformer blocks to fine-tune")
ap.add_argument("--locs", type=int, default=16, help="locations per batch (half anchors, half grid neighbours)")
ap.add_argument("--lr_bb", type=float, default=2e-5); ap.add_argument("--lr_head", type=float, default=5e-4)
ap.add_argument("--smoke", type=int, default=0, help="run only this many steps, report speed/memory, exit")
ap.add_argument("--no_extract", action="store_true")
a = ap.parse_args()
tag = "ftall" if a.fold < 0 else f"ft{a.fold}"
os.makedirs(gf.FT_DIR, exist_ok=True)
ckpt_path = os.path.join(gf.FT_DIR, f"train_state_{tag}.pt"); final_path = os.path.join(gf.FT_DIR, f"streetclip_{tag}.pt")
DEV = gh.DEV; SIZE = 336

df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv"))
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy_all = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro_all = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
if a.fold < 0: tr, va = np.arange(len(df)), np.array([], int)
else: tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy_all))[a.fold]
xy, boro = xy_all[tr], boro_all[tr]
cells = gh.make_cells(xy, 1024, seed=0)
nbrs = gh.neighbour_lists(xy, 0.15)
ids = df.sample_id.values

# ---------------------------------------------------------------- data (thread-pool reads, GPU decode + augment)
mean = torch.tensor(gf.CLIP_MEAN, device=DEV).view(1, 3, 1, 1); std = torch.tensor(gf.CLIP_STD, device=DEV).view(1, 3, 1, 1)
def read_loc(rows):
    return [gf._read(os.path.join(gf.DATA_DIR, "train", f"img_{ids[r]:06d}_{v}.jpg")) for r in rows for v in gf.VIEWS]
def to_pixels(raw, train):
    imgs = decode_jpeg(raw, device="cuda"); out = []
    for im in imgs:
        im = im.float() / 255
        if train:                                     # mild random-resized crop + brightness/contrast jitter, no flips
            H, W = im.shape[-2:]; s = math.sqrt(np.random.uniform(0.75, 1.0))
            h, w = int(H * s), int(W * s); y0, x0 = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
            im = im[:, y0:y0 + h, x0:x0 + w]
            im = ((im - im.mean()) * np.random.uniform(0.85, 1.15) + im.mean() * np.random.uniform(0.85, 1.15)).clamp(0, 1)
        out.append(F.interpolate(im[None], size=(SIZE, SIZE), mode="bicubic", antialias=True)[0])
    x = (torch.stack(out).clamp(0, 1) - mean) / std
    return x.view(-1, 4, 3, SIZE, SIZE)

# ---------------------------------------------------------------- model
class FTStreetCLIP(nn.Module):
    def __init__(self, n_cells, n_train):
        super().__init__()
        from transformers import CLIPVisionModel, logging; logging.set_verbosity_error()
        self.bb = CLIPVisionModel.from_pretrained("geolocal/StreetCLIP", torch_dtype=torch.float32)
        self.bb.requires_grad_(False)
        self.layers = self.bb.encoder.layers; self.split = len(self.layers) - n_train
        for l in self.layers[self.split:]: l.requires_grad_(True)
        for l in self.layers[:self.split]: l.to(torch.bfloat16)          # frozen part in bf16 to save memory
        self.bb.embeddings.to(torch.bfloat16); self.bb.pre_layrnorm.to(torch.bfloat16)
        self.head = gh.ViewFusion(1024, n_cells, width=512, depth=2, drop=0.1, view_drop=0.15, n_tok=17)
    def tokens(self, x):
        with torch.no_grad():
            h = self.bb.pre_layrnorm(self.bb.embeddings(x.to(torch.bfloat16)))
            for l in self.layers[:self.split]: h = l(h, None)
        h = h.float()
        for l in self.layers[self.split:]:
            h = checkpoint(l, h, None, use_reentrant=False) if self.training else l(h, None)
        return h
    def forward(self, x):                                                   # x [B, 4, 3, S, S]
        B = x.shape[0]
        g = gf._pool(self.tokens(x.flatten(0, 1)), 4)                       # [B*4, 17, 1024]
        return self.head(g.view(B, 4, 17, -1))
    def trainable_backbone_state(self):
        return {k: v.detach().cpu() for k, v in self.bb.state_dict().items() if any(k.startswith(f"encoder.layers.{i}.") for i in range(self.split, len(self.layers)))}

model = FTStreetCLIP(len(cells), a.n_train).to(DEV)
bb_params = [p for l in model.layers[model.split:] for p in l.parameters()]
opt = torch.optim.AdamW([{"params": bb_params, "lr": a.lr_bb}, {"params": model.head.parameters(), "lr": a.lr_head}], weight_decay=0.05)
steps_per_epoch = len(tr) // a.locs; total = a.epochs * steps_per_epoch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr_bb, a.lr_head], total_steps=total, pct_start=0.05)
start_ep = 0
if os.path.exists(ckpt_path) and not a.smoke:
    st = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(st["model"], strict=False); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start_ep = st["epoch"] + 1
    print(f"resumed from epoch {st['epoch']}", flush=True)

C = torch.tensor(cells, device=DEV); yt = torch.tensor(xy, device=DEV); bt = torch.tensor(boro, device=DEV)
cnt = np.bincount(boro, minlength=5); bw = torch.tensor((cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float32, device=DEV)

def loss_fn(cl, bl, e, idx):
    q = gh.soft_targets(yt[idx], C, 0.5)
    loss = -(q * cl.log_softmax(-1)).sum(-1).mean() + 0.3 * F.cross_entropy(bl, bt[idx], weight=bw)
    z = F.normalize(e, dim=-1); sim = z @ z.T / 0.05
    eye = torch.eye(len(idx), dtype=torch.bool, device=DEV)
    pos = (torch.cdist(yt[idx], yt[idx]) < 0.15) & ~eye; has = pos.any(1)
    logp = sim.masked_fill(eye, -1e4).log_softmax(-1)
    if has.any(): loss = loss + (-(logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
    return loss

@torch.no_grad()
def val_head_km(n=600):
    '''head-only decode error on a fixed val subset (cheap progress signal; kNN needs the full bank).'''
    if not len(va): return float("nan")
    model.eval(); rows = va[:n]; P = []
    for i in range(0, len(rows), 16):
        x = to_pixels(read_loc(rows[i:i + 16]), False)
        with torch.autocast("cuda", dtype=torch.bfloat16): P.append(model(x)[0].float().softmax(-1).cpu())
    pred = gh.decode(torch.cat(P).numpy(), cells, top_cells=30)
    model.train(); return float(np.linalg.norm(pred - xy_all[rows], axis=1).mean())

rng = np.random.default_rng(1234)
pool = ThreadPoolExecutor(8)
def batches(ep):
    r = np.random.default_rng(ep); anchors = r.permutation(len(tr)); h = a.locs // 2
    for s in range(steps_per_epoch):
        an = anchors[(s * h) % len(tr):(s * h) % len(tr) + h]
        if len(an) < h: an = r.choice(len(tr), h, replace=False)
        p = np.array([r.choice(nbrs[j]) if len(nbrs[j]) else r.integers(len(tr)) for j in an])
        yield np.concatenate([an, p])

print(f"[{tag}] train rows {len(tr)}, val rows {len(va)}, {steps_per_epoch} steps/epoch x {a.epochs}, "
      f"tuning last {a.n_train} blocks ({sum(p.numel() for p in bb_params) / 1e6:.0f}M params)", flush=True)
if start_ep == 0 and len(va) and not a.smoke: print(f"epoch -1 val head-only km {val_head_km():.3f}", flush=True)
for ep in range(start_ep, a.epochs):
    model.train(); t0 = time.time(); tot = 0; it = batches(ep)
    futs = [(b, pool.submit(read_loc, tr[b])) for b in [next(it) for _ in range(4)]]
    for s in range(steps_per_epoch):
        idx, f = futs.pop(0)
        try: nb = next(it); futs.append((nb, pool.submit(read_loc, tr[nb])))
        except StopIteration: pass
        x = to_pixels(f.result(), True); idx_t = torch.as_tensor(idx, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cl, bl, e = model(x)
        loss = loss_fn(cl.float(), bl.float(), e.float(), idx_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_params, 1.0); opt.step(); sched.step(); tot += loss.item()
        if a.smoke and s + 1 == a.smoke:
            dt = time.time() - t0
            print(f"smoke: {a.smoke} steps {dt:.0f}s -> {a.smoke * a.locs * 4 / dt:.1f} img/s, epoch ~{steps_per_epoch * dt / a.smoke / 60:.0f} min, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, loss {tot / a.smoke:.3f}", flush=True); sys.exit(0)
        if s % 100 == 0: print(f"  ep {ep} step {s}/{steps_per_epoch} loss {tot / (s + 1):.4f} {(s + 1) * a.locs * 4 / (time.time() - t0):.1f} img/s", flush=True)
    torch.save({"model": {k: v for k, v in model.state_dict().items() if not k.startswith("bb.") or "encoder.layers" in k and int(k.split(".")[3]) >= model.split},
                "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep}, ckpt_path)
    print(f"epoch {ep} loss {tot / steps_per_epoch:.4f} | val head-only km {val_head_km():.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)

torch.save(model.trainable_backbone_state(), final_path); print("saved", final_path, flush=True)
del model, opt; pool.shutdown(); torch.cuda.empty_cache()
if not a.no_extract:
    name = f"streetclip_{tag}_grid"
    for split in (("train", "test") if a.fold < 0 else ("train",)): gf.extract(name, split)
print("all done", flush=True)
