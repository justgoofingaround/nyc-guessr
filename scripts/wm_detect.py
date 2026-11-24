"""The faint "(c) 2026 Google" marks inside the photos sit at fixed places of the panorama (their text follows the horizon
curves of the view), not of the photo. Find them: blobs of thin vertical strokes, about 60 x 10 px, on a calm background.
  py '' scripts/wm_detect.py <split> <n locations, 0 = all> <out.npz> [debug.png]
out: loc (row of the split), view (0 north .. 3 west), x, y (pixels, 640 px views), az (compass degrees), el (degrees above the horizon), score, e_in, e_out, unif
"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torchvision.io import decode_jpeg, ImageReadMode
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
import geo_features as gf
split, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dbg = sys.argv[4] if len(sys.argv) > 4 else None
paths = gf.image_paths(split); paths = paths[:4 * n] if n else paths
torch.set_num_threads(int(os.environ.get("THREADS", 8))); pool = ThreadPoolExecutor(int(os.environ.get("THREADS", 8)))
KW, KH, RW, RH, C, THR, UMIN = 57, 11, 121, 41, float(os.environ.get("WM_C", 1.0)), float(os.environ.get("WM_THR", 3.0)), float(os.environ.get("WM_UNIF", 0.3))
def load(p):
    x = decode_jpeg(gf._read(p), mode=ImageReadMode.GRAY)[0].float()
    return x if tuple(x.shape) == (640, 640) else F.interpolate(x[None, None], size=(640, 640), mode="bilinear", antialias=True)[0, 0]
def box(e, kh, kw): return F.avg_pool2d(F.avg_pool2d(e, (1, kw), stride=1, padding=(0, kw // 2), count_include_pad=False), (kh, 1), stride=1, padding=(kh // 2, 0), count_include_pad=False)      # separable: cost ~ kh + kw per pixel
def highpass(g): return g - F.avg_pool2d(F.pad(g, (2, 2, 0, 0), mode="replicate"), (1, 5), stride=1)
def detect(g):      # g [B, 1, 640, 640] -> (score map pieces, peaks [k, 3] = image, y, x)
    hp = highpass(g); e = hp * hp; e_in = box(e, KH, KW); e_big = box(e, RH, RW)
    e_out = ((e_big * RH * RW - e_in * KH * KW) / (RH * RW - KH * KW)).clamp_min(0)
    t = box(e, KH, 19); unif = torch.minimum(torch.minimum(torch.roll(t, 19, 3), t), torch.roll(t, -19, 3)) / (e_in + 1e-6)
    score = e_in / (e_out + C)
    ok = torch.zeros_like(score, dtype=torch.bool); ok[:, :, 8:596, 34:606] = True
    peak = (score == F.max_pool2d(F.max_pool2d(score, (1, 81), stride=1, padding=(0, 40)), (25, 1), stride=1, padding=(12, 0))) & (score > THR) & (unif > UMIN) & ok
    return hp, score, e_in, e_out, unif, peak.nonzero()[:, [0, 2, 3]]
rows = []; crops = []; t0 = time.time(); BS = 32
for i in range(0, len(paths), BS):
    g = torch.stack(list(pool.map(load, paths[i:i + BS])))[:, None]
    hp, score, e_in, e_out, unif, pk = detect(g)
    for b, y, x in pk.tolist():
        w = (hp[b, 0, max(0, y - 6):y + 7, max(0, x - 32):x + 33] ** 2); ys, xs = torch.meshgrid(torch.arange(w.shape[0]), torch.arange(w.shape[1]), indexing="ij")
        cy = max(0, y - 6) + float((w * ys).sum() / w.sum()); cx = max(0, x - 32) + float((w * xs).sum() / w.sum())
        rows.append(((i + b) // 4, (i + b) % 4, cx, cy, float(score[b, 0, y, x]), float(e_in[b, 0, y, x]), float(e_out[b, 0, y, x]), float(unif[b, 0, y, x])))
        if dbg and len(crops) < 400: crops.append((float(score[b, 0, y, x]), hp[b, 0, max(0, y - 24):y + 24, max(0, x - 80):x + 80].clone()))
    if (i // BS) % 100 == 0: print(f"  [{split}] {i}/{len(paths)} images, {len(rows)} marks, {(i + BS) / (time.time() - t0):.0f} img/s", flush=True)
R = np.asarray(rows, np.float64).reshape(-1, 8); loc, view, x, y = R[:, 0].astype(np.int64), R[:, 1].astype(np.int64), R[:, 2], R[:, 3]
VIEW_HEADING = {"north": 0, "east": 90, "south": 180, "west": 270}; order = [VIEW_HEADING[os.path.basename(p).rsplit("_", 1)[1].split(".")[0]] for p in paths[:4]]
az = (np.asarray(order)[view] + np.degrees(np.arctan2(x - 319.5, 320.0))) % 360; el = np.degrees(np.arctan2(319.5 - y, np.hypot(320.0, x - 319.5)))
np.savez(out, loc=loc, view=view, x=x.astype(np.float32), y=y.astype(np.float32), az=az.astype(np.float32), el=el.astype(np.float32), score=R[:, 4].astype(np.float32), e_in=R[:, 5].astype(np.float32), e_out=R[:, 6].astype(np.float32), unif=R[:, 7].astype(np.float32))
nl = len(paths) // 4; cnt = np.bincount(loc, minlength=nl)
print(f"{len(R)} marks on {nl} locations ({time.time() - t0:.0f}s): per location mean {cnt.mean():.1f}, median {np.median(cnt):.0f}, >= 3 marks {100 * (cnt >= 3).mean():.0f}%, none {100 * (cnt == 0).mean():.0f}% | view order {order}")
print("elevation histogram (5 deg bins from -45):", np.histogram(el, np.arange(-45, 50, 5))[0].tolist())
d = []
for l in np.flatnonzero(cnt >= 2)[:20000]:
    m = loc == l; a, e = az[m], el[m]; ii, jj = np.triu_indices(len(a), 1); keep = np.abs(e[ii] - e[jj]) < 4; dd = np.abs(a[ii] - a[jj])[keep]; d.append(np.minimum(dd, 360 - dd))
d = np.concatenate(d) if d else np.zeros(0)
print("azimuth difference of two marks of one location at the same elevation (+-4 deg), 2.5 deg bins from 0 to 180:", np.histogram(d, np.arange(0, 182.5, 2.5))[0].tolist())
if dbg and crops:
    from PIL import Image
    crops.sort(key=lambda c: -c[0]); sel = crops[:: max(1, len(crops) // 40)][:40]; sheet = np.full((10 * 50, 4 * 164), 128, np.uint8)
    for k, (s, c) in enumerate(sel):
        c = (128 + 10 * c).clamp(0, 255).numpy().astype(np.uint8); r, q = k // 4, k % 4; sheet[r * 50:r * 50 + c.shape[0], q * 164:q * 164 + c.shape[1]] = c
    Image.fromarray(sheet).resize((4 * 164 * 2, 10 * 50 * 2), Image.NEAREST).save(dbg); print("debug sheet (best score first, row by row):", dbg, [round(s, 1) for s, _ in sel])
