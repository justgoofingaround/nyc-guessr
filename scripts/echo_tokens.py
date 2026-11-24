"""Test set: do heads on FINE-TUNED tokens repeat the pseudo labels their BACKBONE was fine-tuned with (on queries the head itself had no label for)?
For f50 heads (labels pseudo/test_r6_f50.npz): distance of the head's top-1 neighbour / top cell to the round-3 label (pseudo/test_r3_f100.npz has one for every query), on
  H = queries the head was labelled for, T = queries only the backbone's fine-tune was labelled for (in test_r3_f75 or test_r5_f75, not in r6_f50), N = neither.
A frozen-token head (PE-G) is the reference for T: it never saw those labels in any form.
  py '' scripts/echo_tokens.py
"""
import os, numpy as np
ROOT = os.environ["ROOT"]; L = lambda n: np.load(f"{ROOT}/pseudo/{n}.npz")
ref = L("test_r3_f100"); n = int(ref["rows"].max()) + 1; lab = np.full((n, 2), np.nan, np.float32); lab[ref["rows"]] = ref["xy"]
def mask(name): m = np.zeros(n, bool); m[L(name)["rows"]] = True; return m
h50 = mask("test_r6_f50"); q = lambda d: f"median {np.median(d):.3f} / mean {d.mean():.3f} km / within 0.2 km {100 * (d < 0.2).mean():.0f}%"
for name, bb, what in (("sb_peg_ps6/m2", None, "PE-G, frozen tokens"), ("sb_pel_ft3_ps6/m2", "test_r3_f75", "PE-L tokens of m241 (fine-tuned with r3 f75)"), ("sb_pel_ft3b_ps6/m2", "test_r3_f75", "PE-L tokens of m244 (r3 f75)"),
                       ("sb_pel_ft5_ps6/m2", "test_r5_f75", "PE-L tokens of m251 (r5 f75)"), ("sb_dv3_ft3_ps6/m2", "test_r3_f75", "DINOv3 tokens of m243 (r3 f75)"), ("sb_dv3_ft1_ps6/m2", "test_r1", "DINOv3 tokens of m233 (r1, 50%)"),
                       ("six8ft3_full_ps6/m69", "test_r3_f75", "six backbones, three fine-tuned (r3 f75)"), ("six8_full_ps5/m36", None, "six frozen backbones, head labels r5 f75 (bands by r6 f50 are only approximate)")):
    m = np.load(f"{ROOT}/frozen/{name}.npz"); d = np.linalg.norm(m["nxy"][:, 0] - lab, axis=1); c = np.linalg.norm(m["cells"][m["P"].argmax(1)] - lab, axis=1)
    t = (mask(bb) if bb else mask("test_r3_f75")) & ~h50; nn = ~h50 & ~t
    print(f"[{name}] {what}\n   top-1 neighbour vs r3 label: H ({h50.sum()}) {q(d[h50])} | T ({t.sum()}) {q(d[t])} | N ({nn.sum()}) {q(d[nn])}\n   top cell vs r3 label:        H {q(c[h50])} | T {q(c[t])} | N {q(c[nn])}", flush=True)
