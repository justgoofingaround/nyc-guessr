"""Compare two submission CSVs (tiny, runs on the Mac):  .venv/bin/python hpc/tools/cmp_sub.py <new.csv> <reference.csv>
Prints how far the predictions moved (haversine km: mean, median, share > 1 km and > 5 km) and the share of changed boroughs."""
import csv, sys, numpy as np
def load(p):
    r = sorted(csv.DictReader(open(p)), key=lambda x: int(x["sample_id"]))
    return np.array([int(x["sample_id"]) for x in r]), np.array([x["borough"] for x in r]), np.radians(np.array([[float(x["latitude"]), float(x["longitude"])] for x in r]))
(ia, ba, a), (ib, bb, b) = load(sys.argv[1]), load(sys.argv[2])
assert len(ia) == len(ib) == 7908 and np.array_equal(ia, ib), "the files do not hold the same 7,908 sample ids"
h = np.sin((a[:, 0] - b[:, 0]) / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((a[:, 1] - b[:, 1]) / 2) ** 2
km = 2 * 6371.0088 * np.arcsin(np.sqrt(h))
print(f"moved: mean {km.mean():.3f} km, median {np.median(km):.3f} | > 1 km {100 * (km > 1).mean():.1f}% | > 5 km {100 * (km > 5).mean():.1f}% | borough changed {100 * (ba != bb).mean():.1f}%")
