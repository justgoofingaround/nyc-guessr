"""Find every faint watermark of every location with the learned template (normalised cross-correlation in the unwrapped panorama).
  py '' scripts/wm_marks.py <split> <n locations, 0 = all> <template.npy> <out.npz> [first location]
out: loc, x, y (strip pixels, sub-pixel), az, el (degrees), ncc, amp
"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from wm_lib import *
split, n, tpl, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; first = int(sys.argv[5]) if len(sys.argv) > 5 else 0
paths = gf.image_paths(split); paths = paths[4 * first:4 * (first + n)] if n else paths[4 * first:]
torch.set_num_threads(int(os.environ.get("THREADS", 8))); pool = ThreadPoolExecutor(int(os.environ.get("THREADS", 8)))
T = torch.as_tensor(np.load(tpl)); TH, TW = T.shape; Tp = torch.zeros(H, A); Tp[:TH, :TW] = T; Tf = torch.fft.rfft2(Tp).conj()
THR = float(os.environ.get("WM_NCC", 0.25)); rows = []; t0 = time.time(); BS = int(os.environ.get("WM_BS", 8)); okc = None
for i in range(0, len(paths), 4 * BS):
    v = torch.stack(list(pool.map(load, paths[i:i + 4 * BS]))).reshape(-1, 4, 640, 640); s, ok = strip(v); hp = highpass(s) * ok
    if okc is None: okc = box(ok.expand(1, 1, -1, -1), TH + 1, TW + 1) > 0.98; okc[:, :, :TH // 2 + 2] = False; okc[:, :, H - TH // 2 - 2:] = False      # the template must lie inside the strip
    r = torch.roll(torch.fft.irfft2(torch.fft.rfft2(hp) * Tf, s=(H, A)), (TH // 2, TW // 2), (2, 3))        # correlation with the template centred at every pixel
    ncc = r / (torch.sqrt(box(hp * hp, TH + 1, TW + 1) * TH * TW) + 1e-3)
    pk = ((ncc == F.max_pool2d(F.max_pool2d(cpad(ncc, 14, 44), (1, 89), stride=1), (29, 1), stride=1)) & (ncc > THR) & okc).nonzero()
    for b, _, y, x in pk.tolist():
        c = r[b, 0, y, x]; xl, xr = r[b, 0, y, (x - 1) % A], r[b, 0, y, (x + 1) % A]; yu, yd = r[b, 0, max(y - 1, 0), x], r[b, 0, min(y + 1, H - 1), x]
        sx = float(0.5 * (xl - xr) / (xl - 2 * c + xr - 1e-9)); sy = float(0.5 * (yu - yd) / (yu - 2 * c + yd - 1e-9))
        rows.append((first + i // 4 + b, x + max(-0.5, min(0.5, sx)), y + max(-0.5, min(0.5, sy)), float(ncc[b, 0, y, x]), float(c)))
    if (i // (4 * BS)) % 50 == 0: print(f"  [{split}] {i // 4}/{len(paths) // 4} locations, {len(rows)} marks, {(i // 4 + BS) / (time.time() - t0):.1f} loc/s", flush=True)
R = np.asarray(rows, np.float64).reshape(-1, 5); loc = R[:, 0].astype(np.int64); az, el = az_el(R[:, 1], R[:, 2]); az = az % 360
np.savez(out, loc=loc, x=R[:, 1].astype(np.float32), y=R[:, 2].astype(np.float32), az=az.astype(np.float32), el=el.astype(np.float32), ncc=R[:, 3].astype(np.float32), amp=R[:, 4].astype(np.float32))
nl = len(paths) // 4; cnt = np.bincount(loc - first, minlength=nl)
print(f"{len(R)} marks (NCC > {THR}) on {nl} locations in {time.time() - t0:.0f}s: per location mean {cnt.mean():.1f}, median {np.median(cnt):.0f}, none {100 * (cnt == 0).mean():.0f}%, >= 2: {100 * (cnt >= 2).mean():.0f}%, >= 4: {100 * (cnt >= 4).mean():.0f}%")
if os.environ.get("WM_STATS", "1") == "1":
    g = R[:, 3] > 0.35; print(f"NCC quantiles 10/50/90: {np.quantile(R[:, 3], [0.1, 0.5, 0.9]).round(2).tolist()} | marks with NCC > 0.35: {int(g.sum())}")
    print("elevation histogram, 1 deg bins from -36 to 40 (NCC > 0.35):", np.histogram(el[g], np.arange(-36, 41, 1))[0].tolist())
    d, de = [], []
    for l in np.unique(loc[g]):
        m = g & (loc == l)
        if m.sum() < 2: continue
        a, e = az[m], el[m]; ii, jj = np.triu_indices(len(a), 1); dd = np.abs(a[ii] - a[jj]); d.append(np.minimum(dd, 360 - dd)); de.append(np.abs(e[ii] - e[jj]))
    d, de = np.concatenate(d), np.concatenate(de)
    print("pairs of marks of one location: elevation difference histogram, 1 deg bins 0..40:", np.histogram(de, np.arange(0, 41, 1))[0].tolist())
    print("azimuth difference when the elevation differs by < 1.5 deg, 2 deg bins 0..180:", np.histogram(d[de < 1.5], np.arange(0, 182, 2))[0].tolist())
    print("azimuth difference for all pairs, 2 deg bins 0..180:", np.histogram(d, np.arange(0, 182, 2))[0].tolist())
    shown = 0
    for l in np.unique(loc[g]):
        m = g & (loc == l)
        if m.sum() >= 5 and shown < 25:
            o = np.argsort(az[m]); print(f"  location {l}: " + " ".join(f"({a:.1f},{e:.1f},{c:.2f})" for a, e, c in zip(az[m][o], el[m][o], R[m, 3][o]))); shown += 1
