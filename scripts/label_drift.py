"""How much did the pseudo labels of the test queries move between self-training rounds? (old-round heads repeat OLD labels on their confident set)
  py '' scripts/label_drift.py
"""
import os, numpy as np
ROOT = os.environ["ROOT"]; P = f"{ROOT}/pseudo"
new = np.load(f"{P}/test_r6_f100.npz"); n = int(new["rows"].max()) + 1
ref = np.full((n, 2), np.nan, np.float32); ref[new["rows"]] = new["xy"]; rank = np.empty(n, int); rank[new["rows"]] = np.arange(len(new["rows"]))
for name in ("test_r1", "test_r2_f75", "test_r3_f75", "test_r4_f75", "test_r5_f75", "test_r6_f75"):
    f = f"{P}/{name}.npz"
    if not os.path.exists(f): print("no", f); continue
    z = np.load(f); d = np.linalg.norm(z["xy"] - ref[z["rows"]], axis=1); top = rank[z["rows"]] < 0.75 * n
    print(f"{name}: {len(d)} rows | moved since then (vs round-6 labels): mean {d.mean():.3f} km, > 0.3 km {100 * (d > 0.3).mean():.1f}%, > 1 km {100 * (d > 1).mean():.1f}%, > 5 km {100 * (d > 5).mean():.1f}% | "
          f"of these rows {100 * top.mean():.0f}% are still in the confident 75% of round 6", flush=True)
