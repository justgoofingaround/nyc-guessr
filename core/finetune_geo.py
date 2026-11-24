"""Full fine-tune of a ViT backbone on NYCGuessr (Colab A100); the result is one ensemble member for predict_ens.py.

The fine-tuned network is used directly as a predictor: its geo-cell head gives P over its own cells and its embedding
retrieves the nearest training locations. It is saved as a member npz (cells, P, sim, nxy) that
`predict_ens.py --merge_dir` decodes alone or together with frozen-feature members.
(finetune_streetclip.py instead trained fresh heads on the fine-tuned model's *train* features. Those features had
already memorised their own labels, so the heads overfit; that is one reason it lost to frozen features.)

Objective as in geo_heads.train_head: soft geo-cell CE + borough CE + multi-positive InfoNCE over 100 m grid neighbours,
ViewFusion over CLS + 4x4 patch grid of the 4 views. All backbone layers train, with layer-wise lr decay.

  python -u finetune_geo.py --smoke 30                              # speed / memory check, then exit
  python -u finetune_geo.py --fold 0  --out <dir>/m100.npz          # CV: train on fold-0 train rows, member for fold-0 val
  python -u finetune_geo.py --fold -1 --out <dir>/m100.npz          # final: all train rows, member for the test set
Resumable: training state is saved to --ckpt_dir every --ckpt_every epochs; a finished --out is never redone.
"""
import os, sys, math, time, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.io import decode_jpeg, ImageReadMode
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_features as gf, geo_heads as gh

BACKBONES = {   # name -> (timm model, image size, mean, std)
    "pe_l": ("vit_pe_core_large_patch14_336.fb", 336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "clip_h_dfn": ("vit_huge_patch14_clip_378.dfn5b", 378, gf.CLIP_MEAN, gf.CLIP_STD),
    "dinov3_l": ("vit_large_patch16_dinov3.lvd1689m", 384, gf.IMNET_MEAN, gf.IMNET_STD),
    "dinov2_l": ("vit_large_patch14_dinov2.lvd142m", 336, gf.IMNET_MEAN, gf.IMNET_STD),   # same weights as the frozen dinov2_l_grid@336
    "vit_tiny": ("vit_tiny_patch16_224.augreg_in21k", 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}   # local pipeline tests only

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="pe_l", choices=list(BACKBONES)); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--locs", type=int, default=96, help="locations per step: half anchors, half a 100 m grid neighbour of each")
ap.add_argument("--lr", type=float, default=3e-5, help="backbone lr of the top block; lower blocks get lr * layer_decay^depth")
ap.add_argument("--layer_decay", type=float, default=0.8); ap.add_argument("--lr_head", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--cells", type=int, default=1024); ap.add_argument("--k", type=int, default=32)
ap.add_argument("--eval_every", type=int, default=2, help="CV only: val head-only km every N epochs")
ap.add_argument("--ckpt_every", type=int, default=2); ap.add_argument("--ckpt_dir", default="/content/ft_ckpt")
ap.add_argument("--out", help="member npz written at the end"); ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--io_threads", type=int, default=16)
ap.add_argument("--eval_locs", type=int, default=64, help="locations per forward pass in evaluation / final embedding (x4 images)")
ap.add_argument("--freeze_blocks", type=int, default=0, help="freeze patch/pos embeddings + the first N blocks (no backward through them)")
ap.add_argument("--low_res", type=int, default=0, help="train the first --low_res_frac of epochs at this size (e.g. 224), the rest at full size")
ap.add_argument("--low_res_frac", type=float, default=0.7)
ap.add_argument("--grad_ckpt", type=int, default=1, help="1 = recompute activations in backward (less memory, ~25%% slower)")
ap.add_argument("--size", type=int, default=0, help="input resolution; default = the backbone's entry in BACKBONES (source images are 640 px)")
ap.add_argument("--drop_path", type=float, default=0.0, help="stochastic depth rate of the backbone")
ap.add_argument("--w_con", type=float, default=1.0, help="weight of the InfoNCE term (0 = cells + borough only)")
ap.add_argument("--eval_steps", type=int, default=0, help="CV only: also print val head-only km every N training steps")
ap.add_argument("--warmup", type=float, default=0.05, help="fraction of all steps used for the linear lr warm-up")
ap.add_argument("--lp_epochs", type=int, default=0, help="LP-FT: first train the head for N epochs on cached frozen features of this backbone "
                                                       "(about a minute), then fine-tune from that head instead of a random one")
ap.add_argument("--tta", type=int, default=0, help="1 = also embed a second, slightly zoomed view at the end and average (member arrays)")
ap.add_argument("--tta_zooms", default="", help="comma list of extra zoom factors to average at the end, e.g. 1.15,1.3 (--tta 1 = 1.15)")
ap.add_argument("--pseudo", help="npz with rows (query rows: test rows, or with --fold rows of train.csv from the held-out fold) and xy (their predicted positions): these queries are trained on as if labelled (self-training); the retrieval bank and the cells stay the labelled rows")
ap.add_argument("--lp_aug", type=int, default=0, help="LP stage: also train the head on this many augmented copies of the frozen tokens (smaller shock when fine-tuning starts)")
ap.add_argument("--head_depth", type=int, default=2, help="transformer layers of the fusion head")
ap.add_argument("--grid", type=int, default=4, help="patch tokens per view for the head: grid x grid averages (+ CLS). 8 was far better than 4 for frozen heads")
ap.add_argument("--eval_size", type=int, default=0, help="embed at this image size instead of the training size (studies of train/test resolution)")
ap.add_argument("--eval_zoom", type=float, default=1.0, help="embed only the central 1/zoom of every image (studies; --tta_zooms averages instead)")
ap.add_argument("--embed_only", action="store_true", help="no training: load the final weights saved by a finished run (same --ckpt_dir and settings) and write a member")
a = ap.parse_args()
if a.out and os.path.exists(a.out): print("already done:", a.out, flush=True); sys.exit()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # CPU only for local tests with --backbone vit_tiny
if DEV.type == "cuda": torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
else: print("WARNING: no CUDA GPU, running on CPU (tests only)", flush=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
NAME, SIZE, MEAN, STD = BACKBONES[a.backbone]; SIZE = a.size or SIZE
tag = f"{a.backbone}{f'_{a.size}' if a.size else ''}_{'all' if a.fold < 0 else f'f{a.fold}'}_s{a.seed}"

# ---------------------------------------------------------------- rows (same frame and fold split as predict_ens.py)
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); sub = pd.read_csv(os.path.join(gf.DATA_DIR, "sample_submission.csv"))
if os.environ.get("DEBUG_ROWS"):          # tiny end-to-end test runs: the first N train rows and N/4 test rows
    _n = int(os.environ["DEBUG_ROWS"]); df = df.iloc[:_n].reset_index(drop=True); sub = sub.iloc[:max(32, _n // 4)].reset_index(drop=True)
frame = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy_all = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro_all = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
if a.fold < 0: tr, va = np.arange(len(df)), np.array([], int); q_split, q_ids = "test", sub.sample_id.values
else: tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy_all))[a.fold]; q_split, q_ids = "train", df.sample_id.values[va]
xy, boro, tr_ids = xy_all[tr], boro_all[tr], df.sample_id.values[tr]
cells = gh.make_cells(xy, a.cells, seed=a.seed); nbrs = gh.neighbour_lists(xy, 0.15)
bank_ids, bank_xy = tr_ids, xy                    # retrieval bank = the labelled rows
tr_split = np.array(["train"] * len(tr), dtype=object)
if a.pseudo:
    _z = np.load(a.pseudo); _prow, _pxy = _z["rows"].astype(np.int64), _z["xy"].astype(np.float32)
    if os.environ.get("DEBUG_ROWS"): _k = _prow < (len(sub) if a.fold < 0 else len(df)); _prow, _pxy = _prow[_k], _pxy[_k]
    if a.fold < 0: _pids, _psplit = sub.sample_id.values[_prow], "test"
    else:
        _k = np.isin(_prow, va); _prow, _pxy = _prow[_k], _pxy[_k]; _pids, _psplit = df.sample_id.values[_prow], "train"
    _pb = gh.borough_from_xy(_pxy, xy_all[tr], boro_all[tr]).argmax(1)
    xy = np.concatenate([xy, _pxy]); boro = np.concatenate([boro, _pb]); tr_ids = np.concatenate([tr_ids, _pids])
    tr_split = np.concatenate([tr_split, np.array([_psplit] * len(_prow), dtype=object)]); nbrs = gh.neighbour_lists(xy, 0.15)
    print(f"pseudo labels: {len(_prow)} {_psplit}-folder queries join the {len(tr)} labelled rows", flush=True)
NTR = len(xy)                                     # rows of the training table (labelled + pseudo-labelled)

# ---------------------------------------------------------------- data: thread-pool file reads, GPU decode + batched augmentation
pool = ThreadPoolExecutor(a.io_threads)
mean = torch.tensor(MEAN, device=DEV).view(1, 3, 1, 1); std = torch.tensor(STD, device=DEV).view(1, 3, 1, 1)
# JPEG decoding runs on CPU threads by default. GPU (nvjpeg) decoding is the suspect for the random memory corruption on
# the NYU A100 nodes (weights turning NaN, models collapsing, with finite losses and gradients right before);
# GPU_DECODE=1 brings it back (it was fine on Colab).
GPU_DECODE = os.environ.get("GPU_DECODE", "0") == "1" and DEV.type == "cuda"
dpool = ThreadPoolExecutor(int(os.environ.get("DECODE_THREADS", 8)))
def _decode_cpu(p):
    x = decode_jpeg(gf._read(p), mode=ImageReadMode.RGB)                   # uint8 [3, H, W]; the GIL is released while decoding
    if tuple(x.shape[1:]) != (640, 640): x = F.interpolate(x[None].float(), size=(640, 640), mode="bilinear", antialias=True)[0].round().clamp(0, 255).byte()
    return x
def read(split, ids):
    sp = [split] * len(ids) if isinstance(split, str) else split            # one folder for all rows, or one per row
    paths = [os.path.join(gf.DATA_DIR, s_, f"img_{i:06d}_{v}.jpg") for s_, i in zip(sp, ids) for v in gf.VIEWS]
    if GPU_DECODE: return [gf._read(p) for p in paths]
    x = torch.stack(list(dpool.map(_decode_cpu, paths)))                   # uint8 [n, 3, 640, 640] on the CPU
    return x.pin_memory() if DEV.type == "cuda" else x

def to_pixels(raw, train, chunk=64, size=None):
    '''raw JPEG bytes for B locations x 4 views -> [B, 4, 3, S, S]. Train: random crop (75-100% area) + brightness/contrast.
    Full-resolution float images are made `chunk` at a time (384 of them at 640x640 in fp32 alone would take 1.9 GB).'''
    S = size or SIZE
    if torch.is_tensor(raw): get = lambda i: raw[i:i + chunk].to(DEV)       # CPU-decoded uint8 batch
    else: imgs = decode_jpeg(raw, device=DEV.type); get = lambda i: torch.stack(imgs[i:i + chunk])    # nvjpeg
    return torch.cat([_pixels(get(i).float() / 255, train, S) for i in range(0, len(raw), chunk)]).view(-1, 4, 3, S, S)

def _pixels(x, train, S):
    if not train: x = F.interpolate(x, size=(S, S), mode="bicubic", antialias=True)
    else:
        n = len(x); x = F.interpolate(x, size=(int(S * 1.16),) * 2, mode="bicubic", antialias=True)
        s = torch.empty(n, device=DEV).uniform_(0.866, 1.0); t = (torch.rand(n, 2, device=DEV) * 2 - 1) * (1 - s)[:, None]
        theta = torch.zeros(n, 2, 3, device=DEV); theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, :, 2] = t
        x = F.grid_sample(x, F.affine_grid(theta, (n, 3, S, S), align_corners=False), mode="bilinear", align_corners=False)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.85, 1.15) + m * torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.85, 1.15)
    return (x.clamp(0, 1) - mean) / std

def prefetch(jobs, depth=6):
    '''jobs: iterable of zero-arg functions, run on the I/O pool `depth` ahead; yields their results in order.'''
    it = iter(jobs); q = [pool.submit(j) for j in (next(it, None) for _ in range(depth)) if j is not None]
    while q:
        f = q.pop(0); j = next(it, None)
        if j is not None: q.append(pool.submit(j))
        yield f.result()

# ---------------------------------------------------------------- model
class GeoNet(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.bb = timm.create_model(NAME, pretrained=True, num_classes=0, img_size=SIZE, **({"dynamic_img_size": True} if (a.low_res or a.eval_size) else {}),
                                    **({"drop_path_rate": a.drop_path} if a.drop_path else {}))
        self.bb.set_grad_checkpointing(bool(a.grad_ckpt))
        if a.freeze_blocks:     # frozen params get no grad, so autograd skips their backward and timm's optimizer leaves them out
            for n, p in self.bb.named_parameters():
                if not (n.startswith("blocks.") and int(n.split(".")[1]) >= a.freeze_blocks) and not n.startswith(("norm.", "fc_norm.")): p.requires_grad_(False)
        self.k = getattr(self.bb, "num_prefix_tokens", 1)
        self.head = gh.ViewFusion(getattr(self.bb, "embed_dim", self.bb.num_features), len(cells), width=512, depth=a.head_depth, drop=0.1, view_drop=0.15, n_tok=1 + a.grid ** 2)
    def tokens(self, x):                                            # x [B, 4, 3, s, s] (s = SIZE, or low_res early in training)
        B = x.shape[0]
        t = self.bb.forward_features(x.flatten(0, 1))
        t = torch.cat([t[:, :1], t[:, self.k:]], 1)                 # CLS + patch tokens (registers dropped), as in extraction
        return gf._pool(t.float(), a.grid).view(B, 4, 1 + a.grid ** 2, -1)   # [B, 4 views, CLS + grid x grid, D]
    def forward(self, x): return self.head(self.tokens(x))

model = GeoNet().to(DEV)
from timm.optim import create_optimizer_v2
opt = create_optimizer_v2(model.bb, "adamw", lr=a.lr, weight_decay=a.wd, layer_decay=a.layer_decay)
opt.add_param_group({"params": list(model.head.parameters()), "lr": a.lr_head, "weight_decay": a.wd, "lr_scale": 1.0})
for g in opt.param_groups: g["base_lr"] = (a.lr_head if g is opt.param_groups[-1] else a.lr) * g.get("lr_scale", 1.0)
h = a.locs // 2; steps_per_epoch = NTR // h; total = a.epochs * steps_per_epoch; warm = max(1, int(a.warmup * total))
def set_lr(step):
    f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    for g in opt.param_groups: g["lr"] = g["base_lr"] * f

C = torch.tensor(cells, device=DEV); yt = torch.tensor(xy, device=DEV); bt = torch.tensor(boro, device=DEV)
cnt = np.bincount(boro, minlength=5); bw = torch.tensor((cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float32, device=DEV)
def loss_fn(cl, bl, e, idx):
    q = gh.soft_targets(yt[idx], C, 0.5)
    loss = -(q * cl.log_softmax(-1)).sum(-1).mean() + 0.3 * F.cross_entropy(bl, bt[idx], weight=bw)
    z = F.normalize(e, dim=-1); sim = z @ z.T / 0.05
    eye = torch.eye(len(idx), dtype=torch.bool, device=DEV)
    pos = (torch.cdist(yt[idx], yt[idx]) < 0.15) & ~eye; has = pos.any(1)
    logp = sim.masked_fill(eye, -1e4).log_softmax(-1)
    if a.w_con > 0 and has.any(): loss = loss + a.w_con * (-(logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
    return loss

@torch.no_grad()
def embed(split, ids, bs=None, zoom=1.0):
    '''-> cell probabilities [n, cells], L2-normalised embeddings [n, 512], borough probabilities [n, 5]; no augmentation.
    zoom > 1 embeds the central 1/zoom of every image instead of the whole image (test-time augmentation).'''
    bs = bs or a.eval_locs
    model.eval(); P, E, B = [], [], []
    chunks = [ids[i:i + bs] for i in range(0, len(ids), bs)]
    for raw in prefetch(lambda c=c: read(split, c) for c in chunks):
        S = a.eval_size or SIZE; x = to_pixels(raw, False, size=S)
        if zoom != 1.0:
            m = int(round(S * (1 - 1 / zoom) / 2)); n = x.shape[0]
            x = F.interpolate(x.flatten(0, 1)[:, :, m:S - m, m:S - m], size=(S, S), mode="bicubic", antialias=False).view(n, 4, 3, S, S)
        with torch.autocast(DEV.type, dtype=torch.bfloat16): cl, bl, e = model(x)
        P.append(cl.float().softmax(-1).cpu()); E.append(F.normalize(e.float(), dim=-1).cpu()); B.append(bl.float().softmax(-1).cpu())
    model.train(); return torch.cat(P).numpy(), torch.cat(E).numpy(), torch.cat(B).numpy()

def val_head_km():
    P, _, _ = embed("train", q_ids); pred = gh.decode(P, cells, top_cells=30)
    return float(np.linalg.norm(pred - xy_all[va], axis=1).mean())

# ---------------------------------------------------------------- resume
os.makedirs(a.ckpt_dir, exist_ok=True); ckpt = os.path.join(a.ckpt_dir, f"state_{tag}.pt"); start_ep = 0
final = os.path.join(a.ckpt_dir, f"final_{tag}.pt")          # model weights after the last epoch: kept, for re-embedding (TTA) later
if a.embed_only:
    assert os.path.exists(final), f"--embed_only needs {final}"
    st = torch.load(final, map_location="cpu", weights_only=False); model.load_state_dict(st["model"]); start_ep = a.epochs
    print(f"embed only: loaded {final}", flush=True); del st
if os.path.exists(ckpt) and not a.smoke and not a.embed_only:
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start_ep = st["epoch"] + 1
    print(f"resumed {tag} after epoch {st['epoch']}", flush=True); del st

# ---------------------------------------------------------------- LP-FT: start from a head trained on frozen features
# A random head needs thousands of steps before it is useful, and meanwhile it sends noise into the backbone. So cache
# this backbone's frozen tokens once (no augmentation), train the head on them as the frozen-feature pipeline does
# (geo_heads.train_head, ~1 min), and fine-tune from there.
@torch.no_grad()
def frozen_tokens(split, ids, aug=False):
    model.eval(); out = []
    sp = np.array([split] * len(ids), dtype=object) if isinstance(split, str) else split
    chunks = [(sp[i:i + a.eval_locs], ids[i:i + a.eval_locs]) for i in range(0, len(ids), a.eval_locs)]
    for raw in prefetch(lambda c=c: read(*c) for c in chunks):
        with torch.autocast(DEV.type, dtype=torch.bfloat16): out.append(model.tokens(to_pixels(raw, aug)).half().cpu())
    model.train(); return torch.cat(out)                            # [n, 4, 17, D] fp16 on the CPU (1.7 GB for all rows at D = 1024)

if a.lp_epochs and start_ep == 0 and not a.smoke:
    _t = time.time(); X = frozen_tokens(tr_split, tr_ids).to(gh.DEV)
    XA = [frozen_tokens(tr_split, tr_ids, aug=True).to(gh.DEV) for _ in range(a.lp_aug)]
    lp = gh.train_head(X, xy, boro, cells, epochs=a.lp_epochs, tau=0.5, w_con=a.w_con, seed=100 + a.seed, depth=a.head_depth, X_aug=XA)
    model.head.load_state_dict({k: v.to(DEV) for k, v in lp.state_dict().items()}); del lp, X, XA; gh.empty_cache()
    print(f"LP init: head trained {a.lp_epochs} epochs on frozen {a.backbone}@{SIZE} features ({a.grid}x{a.grid} grid, {a.lp_aug} augmented copies) in {time.time() - _t:.0f}s"
          + (f" | val head-only {val_head_km():.3f} km" if len(va) else ""), flush=True)

def batches(ep):
    r = np.random.default_rng(1000 * a.seed + ep); anchors = r.permutation(NTR)
    for s in range(steps_per_epoch):
        an = anchors[s * h:(s + 1) * h]
        p = np.array([r.choice(nbrs[j]) if len(nbrs[j]) else r.integers(NTR) for j in an])
        yield np.concatenate([an, p])

n_low = int(round(a.low_res_frac * a.epochs)) if a.low_res else 0
def size_at(ep): return a.low_res if ep < n_low else SIZE
if a.smoke and a.low_res: n_low = a.epochs          # smoke-test the low-res phase
print(f"[{tag}] {NAME}@{SIZE}" + (f" ({n_low} epochs at {a.low_res} first)" if n_low else "") + f", {a.freeze_blocks} blocks frozen, "
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.0f}M trainable: train rows {NTR}, query {q_split} {len(q_ids)}, {steps_per_epoch} steps/epoch x {a.epochs} "
      f"({a.locs} locations = {4 * a.locs} images per step), {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params", flush=True)
step = start_ep * steps_per_epoch
# ---------------------------------------------------------------- guard against a corrupted training state
# On the NYU A100 nodes weights went NaN, or the model silently collapsed (loss back to ~11.5), although the loss and the
# gradients were finite just before. So: keep CPU snapshots of model + optimizer (every SNAP_EVERY healthy steps, the
# last two). A step is "bad" when the loss or the gradient norm is non-finite, or the loss sits far above its running
# mean; bad steps are never applied, and BAD_STEPS of them in a row restore a snapshot.
# DEBUG_NAN_AT / DEBUG_JUMP_AT=<global step> fake a NaN / a collapsed model to test this.
SNAP_EVERY, MAX_ROLLBACKS = int(os.environ.get("SNAP_EVERY", 100)), int(os.environ.get("MAX_ROLLBACKS", 30))
BAD_STEPS, JUMP = int(os.environ.get("BAD_STEPS", 4)), float(os.environ.get("LOSS_JUMP", 3.0))
DEBUG_NAN_AT, DEBUG_JUMP_AT = int(os.environ.get("DEBUG_NAN_AT", -1)), int(os.environ.get("DEBUG_JUMP_AT", -1))
G = {"bad": 0, "bad_total": 0, "rollbacks": 0, "last_rb": -10**9, "lema": None, "seen": 0}
snaps = []            # [(global step, model state, optimizer state)], oldest first, at most 2
def _cpu(o):
    if torch.is_tensor(o): return o.detach().to("cpu", copy=True)
    if isinstance(o, dict): return {k: _cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(_cpu(v) for v in o)
    return o
def take_snapshot():
    snaps.append((step, _cpu(model.state_dict()), _cpu(opt.state_dict()))); del snaps[:-2]
def diagnose(cl, bl, e, where):
    bad_p = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    bad_o = [k for k, t in (("cell logits", cl), ("borough logits", bl), ("embedding", e)) if not torch.isfinite(t).all()]
    big = max(((p.detach().abs().max().item(), n) for n, p in model.named_parameters()), default=(0, ""))
    print(f"  DIAG: non-finite params {len(bad_p)} {bad_p[:4]} | non-finite outputs {bad_o} | largest |weight| {big[0]:.3g} in {big[1]}", flush=True)
def on_bad(ep, s, what, cl, bl, e):
    G["bad"] += 1; G["bad_total"] += 1
    if G["bad"] == 1: print(f"  WARNING {what} at ep {ep} step {s} (global {step})", flush=True); diagnose(cl, bl, e, what)
    if G["bad"] < BAD_STEPS: return
    if not snaps or G["rollbacks"] >= MAX_ROLLBACKS:
        print(f"ABORT: {G['bad']} bad steps in a row, {G['rollbacks']} rollbacks used (ep {ep} step {s})", flush=True); sys.exit(4)
    # a second rollback soon after one means the newest snapshot already held the damage: fall back to the older one
    if len(snaps) > 1 and step - G["last_rb"] < 3 * SNAP_EVERY // 2: snaps.pop()
    st = snaps[-1]; model.load_state_dict(st[1]); opt.load_state_dict(st[2])
    G["rollbacks"] += 1; G["bad"] = 0; G["last_rb"] = step
    G["lema"] = None; G["seen"] = 0      # the restored model has an older loss level: re-learn the running mean first
    print(f"  ROLLBACK {G['rollbacks']}/{MAX_ROLLBACKS} to the snapshot from global step {st[0]} (now {step})", flush=True)
def train():
  global step
  for ep in range(start_ep, a.epochs):
    model.train(); t0 = time.time(); tot = torch.zeros((), device=DEV)
    if ep > start_ep and size_at(ep) != size_at(ep - 1): G["lema"] = None; G["seen"] = 0      # resolution switch: new loss level
    sync = (lambda: torch.cuda.synchronize()) if (a.smoke and DEV.type == "cuda") else (lambda: None)
    tw = {"data wait": 0.0, "decode+augment": 0.0, "model": 0.0}; tm = time.time()
    for s, (idx, raw) in enumerate(prefetch(lambda b=b: (b, read(tr_split[b], tr_ids[b])) for b in batches(ep))):
        if a.smoke and s == 2: t0 = time.time(); tw = dict.fromkeys(tw, 0.0); tm = t0     # time steps 2.. (skip warm-up)
        tw["data wait"] += time.time() - tm; tm = time.time()
        set_lr(step); step += 1
        x = to_pixels(raw, True, size=size_at(ep)); idx_t = torch.as_tensor(idx, device=DEV); sync()
        tw["decode+augment"] += time.time() - tm; tm = time.time()
        with torch.autocast(DEV.type, dtype=torch.bfloat16): cl, bl, e = model(x)
        loss = loss_fn(cl.float(), bl.float(), e.float(), idx_t)
        if 0 <= DEBUG_NAN_AT <= step < DEBUG_NAN_AT + 5: loss = loss * float("nan")
        if 0 <= DEBUG_JUMP_AT <= step < DEBUG_JUMP_AT + 8: loss = loss + 6.0
        opt.zero_grad(set_to_none=True); lv = loss.item()
        bad = "non-finite loss" if not math.isfinite(lv) else (f"loss {lv:.2f} far above its running mean {G['lema']:.2f}"
                                                               if G["lema"] is not None and G["seen"] >= 100 and lv > G["lema"] + JUMP else "")
        if bad:
            on_bad(ep, s, bad, cl, bl, e)
            del loss, cl, bl, e      # no backward here, so drop the graph now: kept into the next forward pass it doubled memory (OOM at 448+ px)
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn): on_bad(ep, s, "non-finite gradient norm", cl, bl, e)
            else:
                if step % SNAP_EVERY == 0 or not snaps: take_snapshot()        # weights that just gave a healthy loss
                opt.step(); G["bad"] = 0; G["seen"] += 1; tot += loss.detach()
                G["lema"] = lv if G["lema"] is None else 0.98 * G["lema"] + 0.02 * lv
        sync()
        tw["model"] += time.time() - tm; tm = time.time()
        if a.smoke and s + 1 == a.smoke:
            n = a.smoke - 2; dt = time.time() - t0; mem = (torch.cuda.max_memory_allocated() / 2**30, torch.cuda.get_device_properties(0).total_memory / 2**30) if DEV.type == "cuda" else (0, 0)
            split = ", ".join(f"{k} {100 * v / dt:.0f}%" for k, v in tw.items())
            print(f"smoke: {n} steps {dt:.0f}s -> {n * a.locs * 4 / dt:.0f} img/s, epoch ~{steps_per_epoch * dt / n / 60:.1f} min, "
                  f"{a.epochs} epochs ~{a.epochs * steps_per_epoch * dt / n / 60:.0f} min | peak GPU {mem[0]:.1f} GB "
                  f"of {mem[1]:.0f} | time: {split} | loss {tot.item() / max(1, a.smoke - G['bad_total']):.3f} | bad steps {G['bad_total']}, rollbacks {G['rollbacks']}", flush=True)
            sys.exit(0)
        if a.eval_steps and len(va) and step % a.eval_steps == 0: print(f"  global step {step}: val head-only {val_head_km():.3f} km", flush=True)
        if s % 100 == 0: print(f"  ep {ep} step {s}/{steps_per_epoch} loss {tot.item() / (s + 1):.4f} {(s + 1) * a.locs * 4 / (time.time() - t0):.0f} img/s", flush=True)
    msg = f"epoch {ep} loss {tot.item() / steps_per_epoch:.4f} | {(time.time() - t0) / 60:.1f} min"
    if len(va) and (ep % a.eval_every == a.eval_every - 1 or ep == a.epochs - 1): msg += f" | val head-only {val_head_km():.3f} km"
    print(msg, flush=True)
    if ep % a.ckpt_every == a.ckpt_every - 1 and ep < a.epochs - 1:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep}, ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)

try: train()
except torch.OutOfMemoryError:                 # exit code 3 = "lower --locs" (the notebook's cell 2 steps it down)
    print(f"OOM: --locs {a.locs} ({4 * a.locs} images per step) does not fit on this GPU; lower --locs", flush=True); sys.exit(3)

if not a.smoke and not a.embed_only and a.out:
    torch.save({"model": model.state_dict(), "epochs": a.epochs}, final + ".tmp"); os.replace(final + ".tmp", final)
# ---------------------------------------------------------------- member: own cells + retrieval against the training bank
P, Eq, Bq = embed(q_split, q_ids, zoom=a.eval_zoom); _, Etr, _ = embed("train", bank_ids, zoom=a.eval_zoom)
zooms = [float(z) for z in a.tta_zooms.split(",") if z] or ([1.15] if a.tta else [])
if zooms:                                       # average with zoomed views (probabilities and embeddings)
    nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
    for z_ in zooms:
        P2, Eq2, Bq2 = embed(q_split, q_ids, zoom=z_); _, Etr2, _ = embed("train", bank_ids, zoom=z_)
        P, Bq, Eq, Etr = P + P2, Bq + Bq2, Eq + Eq2, Etr + Etr2
    P, Bq, Eq, Etr = P / (1 + len(zooms)), Bq / (1 + len(zooms)), nrm(Eq), nrm(Etr)
sim, ix = gh.knn(Eq, Etr, a.k)
if len(va):                                     # CV: this member alone, decoded the way predict_ens.py does
    km = lambda pred: np.linalg.norm(pred - xy_all[va], axis=1)
    k_all, k_head = km(gh.decode(P, cells, sim, bank_xy[ix], top_cells=30, nn_weight=0.7)), km(gh.decode(P, cells, top_cells=30))
    k_nn = km(gh.decode(P, cells, sim, bank_xy[ix], top_cells=30, nn_weight=0.999))
    f1 = gh.score(boro_all[va], Bq.argmax(1), k_all)["macro_f1"]
    print(f"CV fold {a.fold} [{tag}]: cells+kNN mean {k_all.mean():.3f} km (median {np.median(k_all):.3f}, >5 km {100 * (k_all > 5).mean():.1f}%, "
          f">10 km {100 * (k_all > 10).mean():.1f}%) | cells only {k_head.mean():.3f} | kNN only {k_nn.mean():.3f} | borough-head F1 {f1:.4f}", flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out + ".tmp.npz", cells=cells, P=P.astype(np.float32), sim=sim, nxy=bank_xy[ix], Eq=Eq.astype(np.float16), Etr=Etr.astype(np.float16),
             Bq=Bq.astype(np.float16), tr=np.asarray(tr, np.int32), va=np.asarray(va, np.int32))
    os.replace(a.out + ".tmp.npz", a.out)
    print("saved member", a.out, flush=True)
if os.path.exists(ckpt): os.remove(ckpt)
print("all done", flush=True)
