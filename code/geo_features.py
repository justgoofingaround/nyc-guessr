"""Frozen-backbone feature extraction for NYCGuessr.

For every sample and each of the 4 views (N, E, S, W) we store [CLS token, mean of patch tokens] from a
pretrained ViT, as float16 arrays of shape [n_samples, 4, 2 * D] in FEAT_DIR/<model>_<split>.npy.
Extraction is resumable: rows are written into a memory-mapped file and progress is recorded every chunk.

Run directly (survives the notebook/session):   python geo_features.py [model ...]
"""
import os, sys, json, time
# NYCG_ROOT = the project folder holding data/, features/ and the members (on Colab: a Google Drive folder)
ROOT = os.environ.get("NYCG_ROOT", "/content/drive/MyDrive/nycguessr")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torchvision.io import decode_jpeg

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
FEAT_DIR = os.environ.get("FEAT_DIR", os.path.join(ROOT, "features"))
VIEWS = ("north", "east", "south", "west")
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# name -> (image size, normalisation, loader). Each loader returns a function: pixels [B,3,S,S] -> tokens [B,1+P,D]
def _streetclip():
    from transformers import CLIPVisionModel, logging; logging.set_verbosity_error()
    m = CLIPVisionModel.from_pretrained("geolocal/StreetCLIP", torch_dtype=torch.float16).cuda().eval()
    return lambda x: m(pixel_values=x).last_hidden_state            # [B, 1+576, 1024]; CLS is pre-post_layernorm
def _dinov2_l(size=224):
    import timm
    m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=size).cuda().half().eval()
    return lambda x: m.forward_features(x)                          # [B, 1+P, 1024], final norm applied
def _timm_tokens(name, size, dtype=torch.float16):
    '''timm ViT -> [B, 1+P, D]: CLS + patch tokens (register/extra prefix tokens dropped).
    DINOv3 overflows in fp16 (NaNs), so it runs in bfloat16.'''
    import timm
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=size).cuda().to(dtype).eval()
    k = getattr(m, "num_prefix_tokens", 1)
    def fwd(x):
        t = m.forward_features(x.to(dtype)).float(); return torch.cat([t[:, :1], t[:, k:]], 1)
    return fwd
# name -> (image size, mean, std, builder, grid). grid=0 stores [CLS, mean patch] -> [N,4,2D];
# grid=g stores CLS + a g x g average-pooled patch grid -> [N,4,1+g*g,D] (mean patch == mean of the grid cells).
MODELS = {"streetclip":      (336, CLIP_MEAN, CLIP_STD, _streetclip, 0),
          "dinov2_l":        (224, IMNET_MEAN, IMNET_STD, _dinov2_l, 0),
          "streetclip_grid": (336, CLIP_MEAN, CLIP_STD, _streetclip, 4),
          "dinov2_l_grid":   (336, IMNET_MEAN, IMNET_STD, lambda: _dinov2_l(336), 4),
          "dinov3_l_grid":   (384, IMNET_MEAN, IMNET_STD, lambda: _timm_tokens("vit_large_patch16_dinov3.lvd1689m", 384, torch.bfloat16), 4),
          "pe_l_grid":       (336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), lambda: _timm_tokens("vit_pe_core_large_patch14_336.fb", 336), 4),
          # larger backbones (1.9B / 632M params)
          "pe_g_grid":       (448, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), lambda: _timm_tokens("vit_pe_core_gigantic_patch14_448.fb", 448), 4),
          "clip_h_dfn_grid": (378, CLIP_MEAN, CLIP_STD, lambda: _timm_tokens("vit_huge_patch14_clip_378.dfn5b", 378), 4),
          "clip_h_mc2_grid": (378, CLIP_MEAN, CLIP_STD, lambda: _timm_tokens("vit_huge_patch14_clip_378.metaclip2_worldwide", 378), 4),
          # giant backbones for the Colab A100 (bf16)
          "siglip2_g_grid":  (384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), lambda: _siglip("vit_giantopt_patch16_siglip_384.v2_webli", 384), 4),
          "dinov2_g_grid":   (336, IMNET_MEAN, IMNET_STD, lambda: _timm_tokens("vit_giant_patch14_reg4_dinov2.lvd142m", 336, torch.bfloat16), 4),
          # PE-G with a finer 8x8 patch grid (65 tokens per view)
          "pe_g_grid8":      (448, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), lambda: _timm_tokens("vit_pe_core_gigantic_patch14_448.fb", 448), 8)}

def _siglip(name, size, dtype=torch.bfloat16):
    '''SigLIP has no CLS token: use its attention-pooled (MAP head) embedding in the CLS slot, then all patch tokens.'''
    import timm
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=size).cuda().to(dtype).eval()
    def fwd(x):
        t = m.forward_features(x.to(dtype)); return torch.cat([m.forward_head(t, pre_logits=True)[:, None], t], 1).float()
    return fwd

# StreetCLIP with its last blocks fine-tuned by finetune_streetclip.py (weights in FT_DIR/streetclip_<tag>.pt)
FT_DIR = os.environ.get("FT_DIR", os.path.join(ROOT, "finetune"))
def _streetclip_ft(tag):
    from transformers import CLIPVisionModel, logging; logging.set_verbosity_error()
    m = CLIPVisionModel.from_pretrained("geolocal/StreetCLIP", torch_dtype=torch.float32)
    missing, unexpected = m.load_state_dict(torch.load(os.path.join(FT_DIR, f"streetclip_{tag}.pt")), strict=False)
    assert not unexpected, unexpected
    m = m.half().cuda().eval()
    return lambda x: m(pixel_values=x).last_hidden_state
for _t in ("ft0", "ftall"):
    MODELS[f"streetclip_{_t}_grid"] = (336, CLIP_MEAN, CLIP_STD, lambda t=_t: _streetclip_ft(t), 4)


def _pool(tok, grid):
    if not grid: return torch.cat([tok[:, 0], tok[:, 1:].mean(1)], -1)
    B, P, D = tok.shape[0], tok.shape[1] - 1, tok.shape[2]; s = int(round(P ** 0.5))
    g = F.adaptive_avg_pool2d(tok[:, 1:].reshape(B, s, s, D).permute(0, 3, 1, 2), grid)    # [B, D, g, g]
    return torch.cat([tok[:, :1], g.flatten(2).transpose(1, 2)], 1)                        # [B, 1+g*g, D]


def sample_ids(split):
    if split == "train": return pd.read_csv(os.path.join(DATA_DIR, "train.csv")).sample_id.values
    return pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv")).sample_id.values

def image_paths(split):
    return [os.path.join(DATA_DIR, split, f"img_{i:06d}_{v}.jpg") for i in sample_ids(split) for v in VIEWS]

def feature_path(model, split): return os.path.join(FEAT_DIR, f"{model}_{split}.npy")

def load_features(model, split):
    '''float32 array [n_samples, 4, 2D] (or [n_samples, 4, 1+g*g, D] for *_grid); raises if extraction is incomplete.'''
    prog = feature_path(model, split) + ".progress.json"
    if os.path.exists(prog): raise RuntimeError(f"{model}/{split} extraction incomplete: {open(prog).read()}")
    return np.load(feature_path(model, split), mmap_mode="r").astype(np.float32)


def _read(p):
    with open(p, "rb") as f: return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)

@torch.no_grad()
def extract(model, split, batch_views=32, log_every=200):
    size, mean, std, build, grid = MODELS[model]
    paths = image_paths(split); n = len(paths) // 4
    out_path, prog_path = feature_path(model, split), feature_path(model, split) + ".progress.json"
    if os.path.exists(out_path) and not os.path.exists(prog_path):
        print(f"[{model}/{split}] already complete -> {out_path}", flush=True); return out_path
    os.makedirs(FEAT_DIR, exist_ok=True)
    fwd = build()
    start = json.load(open(prog_path))["done_views"] if os.path.exists(prog_path) else 0
    row = tuple(_pool(fwd(torch.zeros(1, 3, size, size, device="cuda", dtype=torch.float16)), grid).shape[1:])
    if start == 0:
        np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, 4) + row); json.dump({"done_views": 0}, open(prog_path, "w"))
    arr = np.load(out_path, mmap_mode="r+").reshape((n * 4,) + row)
    m = torch.tensor(mean, device="cuda").view(1, 3, 1, 1); s = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    chunks = [(i, paths[i:i + batch_views]) for i in range(start, len(paths), batch_views)]
    t0 = time.time(); print(f"[{model}/{split}] {n} samples, resuming at view {start}/{len(paths)}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        futs = [(i, ex.submit(lambda b: [_read(p) for p in b], b)) for i, b in chunks[:8]]
        for k, (i, b) in enumerate(chunks):
            raw = futs.pop(0)[1].result()
            if k + 8 < len(chunks): futs.append((chunks[k + 8][0], ex.submit(lambda b: [_read(p) for p in b], chunks[k + 8][1])))
            x = torch.stack(decode_jpeg(raw, device="cuda")).float() / 255
            x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True)
            tok = fwd(((x - m) / s).half()).float()
            arr[i:i + len(b)] = _pool(tok, grid).half().cpu().numpy()
            if k % log_every == 0 or k == len(chunks) - 1:
                arr.flush(); done = i + len(b); json.dump({"done_views": done}, open(prog_path, "w"))
                rate = (done - start) / max(time.time() - t0, 1e-6)
                print(f"[{model}/{split}] {done}/{len(paths)} views, {rate:.0f} img/s, eta {(len(paths) - done) / max(rate, 1e-6) / 60:.1f} min", flush=True)
    arr.flush(); del arr; os.remove(prog_path)
    print(f"[{model}/{split}] done in {(time.time() - t0) / 60:.1f} min -> {out_path}", flush=True)
    del fwd; torch.cuda.empty_cache(); return out_path


if __name__ == "__main__":
    for model in (sys.argv[1:] or list(MODELS)):
        for split in ("train", "test"): extract(model, split)
