"""Street-grid orientation fingerprint from line geometry (no learning, no external data).

The four photos are compass-aligned cube faces (north/east/south/west, 90 degree field of view; check: the fingerprints of
Manhattan peak at 29 degrees, the street grid's bearing). A straight, non-vertical line segment in a photo whose 3D line is
horizontal (curb, lane marking, window row, cornice) fixes that line's compass bearing: extended, it meets the horizon at
x_vp, and bearing = view heading + atan(x_vp / f). All segments of the four views vote, weighted by their length, into
histograms of bearings (mod 180 degrees, 0.5 degree bins). The peaks are the street directions at that place: neighbours on
the same street grid share them, look-alike places elsewhere in the city mostly do not.

  python extract/orient.py train test      ->  $FEAT_DIR/orient_<split>.npy   float32 [N, 4 views, 360 bins]
  python extract/orient.py feature orient8 8   ->  $FEAT_DIR/orient8_{train,test}.npy  float16 [N, 4, 1 + 8*8, 180]: the fingerprint
                                               repeated on every token, so it can be listed in predict_ens.py --models like a backbone

Used by predict_ens.py --orient (merge mode): every retrieved neighbour's weight is multiplied by
exp(beta * (cosine of the two fingerprints - 1)). Fold 0 (F4 + FT x3): 1.905 -> 1.79 km; 60/40 split: 2.208 -> 2.13.
"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import geo_features as gf
VIEWS = ("north", "east", "south", "west"); F = 320.0; NB = 360
lsd = None
def one(job):
    global lsd
    split, i = job; import cv2        # only the extraction needs OpenCV, not fingerprint()
    if lsd is None: cv2.setNumThreads(1); lsd = cv2.createLineSegmentDetector(0)
    out = np.zeros((4, NB), np.float32)
    for k, v in enumerate(VIEWS):
        img = cv2.imread(os.path.join(gf.DATA_DIR, split, f"img_{i:06d}_{v}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        if img.shape != (640, 640): img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
        s = lsd.detect(img)[0]
        if s is None: continue
        s = s.reshape(-1, 4).astype(np.float64) - 320.0; tx, ty = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]; L = np.hypot(tx, ty)
        xm, ym = (s[:, 0] + s[:, 2]) / 2, (s[:, 1] + s[:, 3]) / 2
        A = xm * ty - ym * tx; B = F * ty                                   # tan(phi) = A / B = x_vp / f
        S = F * np.abs(ym) * L ** 2 / (A ** 2 + B ** 2 + 1e-9)              # |d phi / d (segment angle)|
        ok = (L >= 15) & (np.abs(tx) / np.maximum(L, 1e-9) > 0.174) & (S / np.maximum(L, 1e-9) < 0.035)   # not vertical; bearing error under ~2 degrees
        az = (90.0 * k + np.degrees(np.arctan2(A[ok], B[ok]))) % 180.0
        out[k] = np.bincount((az * (NB / 180.0)).astype(np.int64) % NB, weights=L[ok], minlength=NB)
    return out

def fingerprint(H, sigma=0.3, power=2.0):
    '''[N, 4, 360] votes -> unit vectors [N, 180]: bearings mod 90 degrees (a street grid has two perpendicular directions),
    smoothed with a Gaussian of sigma degrees, raised to power (sharper peaks).'''
    h = H.sum(1).astype(np.float64); h = h[:, :180] + h[:, 180:]
    r = max(1, int(4 * sigma / 0.5)); k = np.exp(-0.5 * (np.arange(-r, r + 1) * 0.5 / sigma) ** 2); k /= k.sum()
    sm = np.stack([np.convolve(np.concatenate([x[-r:], x, x[:r]]), k, mode="valid") for x in h]) ** power
    return sm / (np.linalg.norm(sm, axis=1, keepdims=True) + 1e-9)

if __name__ == "__main__":
    if sys.argv[1] == "feature":
        name, g = sys.argv[2], int(sys.argv[3])
        for split in ("train", "test"):
            D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, f"orient_{split}.npy"))).astype(np.float16); out = gf.feature_path(name, split)
            A = np.lib.format.open_memmap(out + ".tmp.npy", mode="w+", dtype=np.float16, shape=(len(D), 4, 1 + g * g, D.shape[1])); A[:] = D[:, None, None, :]; A.flush(); del A
            os.replace(out + ".tmp.npy", out); print("wrote", out, (len(D), 4, 1 + g * g, D.shape[1]), flush=True)
        sys.exit()
    for split in sys.argv[1:]:
        out = os.path.join(gf.FEAT_DIR, f"orient_{split}.npy")
        if os.path.exists(out): print("exists", out, flush=True); continue
        ids = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv" if split == "train" else "sample_submission.csv")).sample_id.values; t = time.time()
        with Pool(int(os.environ.get("ORIENT_PROCS", max(1, (os.cpu_count() or 4) - 2)))) as p: H = np.stack(p.map(one, [(split, i) for i in ids], chunksize=32))
        np.save(out + ".tmp.npy", H); os.replace(out + ".tmp.npy", out)
        print(f"wrote {out} {H.shape} in {time.time() - t:.0f}s; mean voting length per location {H.sum((1, 2)).mean():.0f} px", flush=True)
