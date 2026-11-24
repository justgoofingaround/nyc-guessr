"""How far is a self-trained head's own prediction from the pseudo label it was trained on? (test set, round-5 heads)
A head that sits on the label only repeats the mix that made the label: it adds nothing new for that query.
  py '' scripts/echo_check.py
"""
import os, numpy as np
ROOT = os.environ["ROOT"]
z75 = np.load(f"{ROOT}/pseudo/test_r5_f75.npz"); z100 = np.load(f"{ROOT}/pseudo/test_r5_f100.npz")
n = int(z100["rows"].max()) + 1; lab = np.full((n, 2), np.nan, np.float32); lab[z100["rows"]] = z100["xy"]
in75 = np.zeros(n, bool); in75[z75["rows"]] = True
q = lambda d: f"median {np.median(d):.3f} km, mean {d.mean():.3f}, within 0.2 km {100 * (d < 0.2).mean():.0f}%"
for name, what in (("six8_full_ps5/m36", "trained with the confident 75%"), ("six8_full_ps5/m39", "trained with ALL queries labelled"), ("six8_full/m0", "plain head, no pseudo labels")):
    m = np.load(f"{ROOT}/frozen/{name}.npz"); top = m["nxy"][:, 0]; cell = m["cells"][m["P"].argmax(1)]
    d1 = np.linalg.norm(top - lab, axis=1); d2 = np.linalg.norm(cell - lab, axis=1)
    print(f"[{name}] {what}\n   top-1 neighbour vs label: confident 75%: {q(d1[in75])} | other 25%: {q(d1[~in75])}\n   top cell centre vs label:  confident 75%: {q(d2[in75])} | other 25%: {q(d2[~in75])}", flush=True)
