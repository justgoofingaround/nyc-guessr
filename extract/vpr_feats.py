"""Place-recognition descriptors (MegaLoc, a pretrained DINOv2-B + aggregation model, weights from the Hugging Face hub) of the
four views of every location -> $FEAT_DIR/vpr_megaloc_{train,test}.npy   float16 [n_samples, 4, 8448], L2-normalised per view.
predict_ens.py --vpr uses them to re-weight the retrieved neighbours.   python extract/vpr_feats.py [train] [test]
"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torchvision.io import decode_jpeg, ImageReadMode
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_features as gf
from megaloc_model import MegaLoc
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
S = int(os.environ.get("VPR_SIZE", 322)); BS = int(os.environ.get("VPR_BS", 64))
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
m = MegaLoc(); m.load_state_dict(load_file(hf_hub_download(repo_id="gberton/MegaLoc", filename="model.safetensors"))); m = m.to(dev).eval()
mean = torch.tensor(gf.IMNET_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(gf.IMNET_STD, device=dev).view(1, 3, 1, 1)
pool = ThreadPoolExecutor(int(os.environ.get("DECODE_THREADS", 10))); dec = lambda p: decode_jpeg(gf._read(p), mode=ImageReadMode.RGB)
for split in (sys.argv[1:] or ["train", "test"]):
    out = os.path.join(gf.FEAT_DIR, f"vpr_megaloc_{split}.npy")
    if os.path.exists(out): print("exists", out, flush=True); continue
    paths = gf.image_paths(split)
    if os.environ.get("DEBUG_ROWS"): paths = paths[:4 * int(os.environ["DEBUG_ROWS"])]
    arr = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float16, shape=(len(paths) // 4, 4, 8448)); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), 4 * BS):
            x = torch.stack(list(pool.map(dec, paths[i:i + 4 * BS]))).to(dev).float() / 255
            x = (F.interpolate(x, size=(S, S), mode="bilinear", antialias=True) - mean) / std
            arr[i // 4:i // 4 + len(x) // 4] = m(x).float().view(-1, 4, 8448).half().cpu().numpy()
            if (i // (4 * BS)) % 20 == 0: print(f"  [{split}] {i // 4}/{len(paths) // 4} locations, {(i + len(x)) / (time.time() - t0):.0f} img/s", flush=True)
    arr.flush(); del arr; os.replace(out + ".tmp", out); print(f"wrote {out} in {(time.time() - t0) / 60:.1f} min", flush=True)
print("all done", flush=True)
