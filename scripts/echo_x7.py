"""Test set: are the cross-fitted heads (frozen/x7_<k>/m<id>.npz, trained with pseudo/test_r7_f75_x<k>.npz) really label-free on their held-out half?
For every head: distance of its top-1 neighbour / top cell to the r7 label on  L = confident queries it was labelled for,  H = confident queries of the held-out half,
U = queries outside the label file (bottom 25%: compared with the s9a prediction, read from pseudo/test_r7_f100.npz if present).
References on the same rows: a plain head (frozen/six8_full/m0), a full-label head of generation 1 (frozen/sb_pel_ft5_ps6/m0, labels r6 f75).
  py '' scripts/echo_x7.py
"""
import os, glob, numpy as np
ROOT = os.environ["ROOT"]; L = lambda n: np.load(f"{ROOT}/pseudo/{n}.npz")
z = L("test_r7_f75"); n = 7908; lab = np.full((n, 2), np.nan, np.float32); lab[z["rows"]] = z["xy"]; conf = np.zeros(n, bool); conf[z["rows"]] = True
q = lambda d: f"median {np.median(d):.3f} / mean {d.mean():.3f} km / < 0.2 km {100 * (d < 0.2).mean():.0f}%"
def show(name, path, k):
    m = np.load(path); d = np.linalg.norm(m["nxy"][:, 0] - lab, axis=1); c = np.linalg.norm(m["cells"][m["P"].argmax(1)] - lab, axis=1); par = np.arange(n) % 2
    if k is None: print(f"[{name}] top-1 neighbour vs r7 label: confident, even rows {q(d[conf & (par == 0)])} | odd rows {q(d[conf & (par == 1)])}\n      top cell: even {q(c[conf & (par == 0)])} | odd {q(c[conf & (par == 1)])}", flush=True); return
    lb = conf & (par != k); ho = conf & (par == k)
    print(f"[{name}] top-1 neighbour vs r7 label: LABELLED half {q(d[lb])} | HELD-OUT half {q(d[ho])}\n      top cell: labelled {q(c[lb])} | held-out {q(c[ho])}", flush=True)
show("plain six-backbone head six8_full/m0", f"{ROOT}/frozen/six8_full/m0.npz", None)
show("generation 1 PE-L FT single, labels r6 f75 (sb_pel_ft5_ps6/m0)", f"{ROOT}/frozen/sb_pel_ft5_ps6/m0.npz", None)
show("generation 1 PE-G single, labels r6 f75 (sb_peg_ps6/m0)", f"{ROOT}/frozen/sb_peg_ps6/m0.npz", None)
for k in (0, 1):
    for f in sorted(glob.glob(f"{ROOT}/frozen/x7_{k}/m[0-9]*.npz"), key=lambda f: int(os.path.basename(f)[1:-4])):
        if ".tmp" in f: continue
        show(f"x7_{k}/{os.path.basename(f)[:-4]}", f, k)
