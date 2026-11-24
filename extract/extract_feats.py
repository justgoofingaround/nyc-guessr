"""Frozen-backbone token features on NYU HPC, in the layout geo_heads.load_to_gpu / train/predict_ens.py expect:
  $FEAT_DIR/<name>_{train,test}.npy   float16 [n_samples, 4 views, 1 + g*g tokens, D]   (CLS + g x g patch grid, --grid g, default 4)

  python extract/extract_feats.py pe_l_448=pe_l@448 dv3_512=dinov3_l@512 sclip_336=streetclip@336 ...
  --weights name=ckpt   features of a FINE-TUNED backbone (final checkpoint of finetune_geo.py) under the given name
  --aug K   also writes <name>_train_aug{1..K}.npy: the training images under the fine-tune augmentation (random crop +
            brightness/contrast), for heads that should not memorise one exact feature vector per image

JPEGs are decoded on CPU threads (no nvjpeg). Resumable per file (a finished .npy is skipped).
"""
import os, sys, time, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torchvision.io import decode_jpeg, ImageReadMode
ROOT = os.environ.get("ROOT", f"/scratch/{os.environ.get('USER', 'x')}/nycg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import geo_features as gf

FEAT = os.environ.get("FEAT_DIR", f"{ROOT}/features"); os.makedirs(FEAT, exist_ok=True)
DEV = torch.device("cuda")
C, I, H = (gf.CLIP_MEAN, gf.CLIP_STD), (gf.IMNET_MEAN, gf.IMNET_STD), ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
TIMM = {"pe_l": ("vit_pe_core_large_patch14_336.fb", H), "pe_g": ("vit_pe_core_gigantic_patch14_448.fb", H),
        "dinov3_l": ("vit_large_patch16_dinov3.lvd1689m", I), "dinov3_hp": ("vit_huge_plus_patch16_dinov3.lvd1689m", I),
        "dinov2_l": ("vit_large_patch14_dinov2.lvd142m", I), "dinov2_lr": ("vit_large_patch14_reg4_dinov2.lvd142m", I),
        "clip_h_dfn": ("vit_huge_patch14_clip_378.dfn5b", C), "siglip2_l": ("vit_large_patch16_siglip_512.v2_webli", H),
        "siglip2_so": ("vit_so400m_patch16_siglip_512.v2_webli", H),
        "pe_spatial_l": ("vit_pe_spatial_large_patch14_448.fb", H), "pe_lang_l": ("vit_pe_lang_large_patch14_448.fb", H)}

def build(backbone, size, weights=None):
    '''-> (fn: pixels [B,3,S,S] (normalised) -> tokens [B, 1 + P, D] with a global token first, (mean, std)).
    weights: checkpoint of a finished fine-tune (finetune_geo.py, ckpt/final_<tag>.pt); its backbone ("bb." keys) replaces the pretrained weights.'''
    if backbone == "streetclip":
        from transformers import CLIPVisionModel, logging; logging.set_verbosity_error()
        m = CLIPVisionModel.from_pretrained("geolocal/StreetCLIP", torch_dtype=torch.float32).to(DEV).eval()
        return (lambda x: m(pixel_values=x, interpolate_pos_encoding=(size != 336)).last_hidden_state), C
    import timm
    name, norm = TIMM[backbone]
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=size)
    if weights:
        st = torch.load(weights, map_location="cpu", weights_only=False)["model"]; bb = {k[3:]: v for k, v in st.items() if k.startswith("bb.")}
        m.load_state_dict(bb, strict=True); print(f"  {backbone}@{size}: fine-tuned backbone from {weights} ({len(bb)} tensors)", flush=True); del st, bb
    m = m.to(DEV).eval()
    k = getattr(m, "num_prefix_tokens", 1)
    if backbone.startswith("siglip"):       # no CLS token: the attention-pooled embedding goes first
        def fn(x):
            t = m.forward_features(x); return torch.cat([m.forward_head(t, pre_logits=True)[:, None], t], 1)
        return fn, norm
    def fn(x):
        t = m.forward_features(x)
        if k == 0: return torch.cat([t.mean(1, keepdim=True), t], 1)                # no CLS token: mean patch token goes first
        return torch.cat([t[:, :1], t[:, k:]], 1)                                   # CLS + patches, registers dropped
    return fn, norm

pool = ThreadPoolExecutor(int(os.environ.get("DECODE_THREADS", 10)))
def _dec(p):
    x = decode_jpeg(gf._read(p), mode=ImageReadMode.RGB)
    if tuple(x.shape[1:]) != (640, 640): x = F.interpolate(x[None].float(), size=(640, 640), mode="bilinear", antialias=True)[0].round().clamp(0, 255).byte()
    return x
def load(paths): return torch.stack(list(pool.map(_dec, paths))).pin_memory()

def pixels(x, S, train, mean, std):
    x = x.to(DEV).float() / 255
    if not train: x = F.interpolate(x, size=(S, S), mode="bicubic", antialias=True)
    else:                                   # the augmentation of finetune_geo.py
        n = len(x); x = F.interpolate(x, size=(int(S * 1.16),) * 2, mode="bicubic", antialias=True)
        s = torch.empty(n, device=DEV).uniform_(0.866, 1.0); t = (torch.rand(n, 2, device=DEV) * 2 - 1) * (1 - s)[:, None]
        th = torch.zeros(n, 2, 3, device=DEV); th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, :, 2] = t
        x = F.grid_sample(x, F.affine_grid(th, (n, 3, S, S), align_corners=False), mode="bilinear", align_corners=False)
        mu = x.mean((1, 2, 3), keepdim=True)
        x = (x - mu) * torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.85, 1.15) + mu * torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.85, 1.15)
    return (x.clamp(0, 1) - mean) / std

def rotate_views(x, deg):
    '''x [B, 4, 3, S, S] float: the north/east/south/west photos of B locations. They are the four side faces of a cube map
    (90 degree field of view, verified: a 45 degree re-render is seamless), so the same panorama can be rendered at other
    headings. Returns the views with headings deg, deg + 90, deg + 180, deg + 270 (same field of view and size). Directions
    more than 35 degrees above/below the horizon at the old seams were never photographed: the border pixel is repeated.'''
    import math
    B, _, C, S, _ = x.shape; dev = x.device
    strip = torch.cat([x[:, k] for k in range(4)] + [x[:, 0]], -1)                   # [B, 3, S, 5S]: N E S W N
    v, u = torch.meshgrid(torch.linspace(-1, 1, S, device=dev) * (1 - 1 / S), torch.linspace(-1, 1, S, device=dev) * (1 - 1 / S), indexing="ij")
    out = []
    for k in range(4):
        th = math.radians(deg + 90 * k)
        east = math.sin(th) + u * math.cos(th); north = math.cos(th) - u * math.sin(th)      # ray (u right, -v up, 1 forward) in world axes
        az = torch.atan2(east, north) % (2 * math.pi)                                        # 0 = north, clockwise
        f = torch.floor((az + math.pi / 4) / (math.pi / 2)) % 4; thf = f * (math.pi / 2)     # source face and its heading
        zf = east * torch.sin(thf) + north * torch.cos(thf); xf = east * torch.cos(thf) - north * torch.sin(thf)
        gx = (f + (xf / zf + 1) / 2) * S / (5 * S) * 2 - 1; gy = (v / zf).clamp(-1, 1)
        out.append(F.grid_sample(strip, torch.stack([gx, gy], -1)[None].expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False))
    return torch.stack(out, 1)

@torch.no_grad()
def extract(name, backbone, size, split, aug=0, bs=64):
    out = os.path.join(FEAT, f"{name}_{split}" + (f"_aug{aug}" if aug else "") + ".npy")
    if os.path.exists(out): print("exists", out, flush=True); return
    paths = gf.image_paths(split)
    if os.environ.get("DEBUG_ROWS"): paths = paths[:4 * int(os.environ["DEBUG_ROWS"])]
    key = (backbone, size, WEIGHTS.get(name))
    if key not in MODELS: MODELS[key] = build(*key)
    fn, (mean, std) = MODELS[key]
    mean = torch.tensor(mean, device=DEV).view(1, 3, 1, 1); std = torch.tensor(std, device=DEV).view(1, 3, 1, 1)
    torch.manual_seed(1000 + aug)
    chunks = [paths[i:i + bs] for i in range(0, len(paths), bs)]
    futs = [pool_io.submit(load, c) for c in chunks[:4]]; arr = None; t0 = time.time(); done = 0
    for i in range(len(chunks)):
        x = futs.pop(0).result()
        if i + 4 < len(chunks): futs.append(pool_io.submit(load, chunks[i + 4]))
        if a.rot: x = rotate_views(x.to(DEV).float().view(-1, 4, *x.shape[1:]), a.rot).flatten(0, 1)      # 4 views of a location are consecutive
        with torch.autocast("cuda", dtype=torch.bfloat16): tok = fn(pixels(x, size, bool(aug), mean, std))
        f = gf._pool(tok.float(), a.grid).half().cpu().numpy()               # [b, 1 + grid * grid, D]
        if arr is None: arr = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float16, shape=(len(paths),) + f.shape[1:])
        arr[done:done + len(f)] = f; done += len(f)
        if i % 100 == 0: print(f"  [{name}/{split}{f'/aug{aug}' if aug else ''}] {done}/{len(paths)} images, {done / (time.time() - t0):.0f} img/s", flush=True)
    arr.flush(); n = len(paths) // 4; shape = (n, 4) + arr.shape[1:]; del arr
    mm = np.load(out + ".tmp", mmap_mode="r").reshape(shape)
    np.save(out + ".tmp2.npy", mm); del mm; os.remove(out + ".tmp"); os.replace(out + ".tmp2.npy", out)
    print(f"wrote {out} {shape} in {(time.time() - t0) / 60:.1f} min", flush=True)

ap = argparse.ArgumentParser(); ap.add_argument("specs", nargs="+"); ap.add_argument("--aug", type=int, default=0); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--grid", type=int, default=4, help="patch tokens are average-pooled to grid x grid per view")
ap.add_argument("--only_aug", action="store_true", help="skip the plain train/test files (they exist under another name or are not needed)")
ap.add_argument("--rot", type=float, default=0.0, help="render the four views rotated by this many degrees (the photos are cube-map faces); use a name like pe_l_448g8r45")
ap.add_argument("--splits", nargs="+", default=["train", "test"], help="which plain files to write (two GPUs can share one backbone)")
ap.add_argument("--weights", nargs="*", default=[], help="name=checkpoint: extract <name> with the backbone of a finished fine-tune (ckpt/final_<tag>.pt of finetune_geo.py) instead of the pretrained weights")
a = ap.parse_args(); MODELS = {}; pool_io = ThreadPoolExecutor(4); WEIGHTS = dict(w.split("=", 1) for w in a.weights)
for spec in a.specs:
    name, rest = spec.split("="); backbone, size = rest.split("@"); size = int(size)
    for split in (() if a.only_aug else a.splits): extract(name, backbone, size, split, bs=a.bs)
    for k in range(1, a.aug + 1): extract(name, backbone, size, "train", aug=k, bs=a.bs)
    MODELS.clear(); torch.cuda.empty_cache()
print("all done", flush=True)
