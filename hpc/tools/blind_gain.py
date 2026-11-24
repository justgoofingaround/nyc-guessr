"""What would replacing the ensemble's point by the blind reader's point be worth on fold 0? (stratified sample -> whole fold)
  .venv/bin/python hpc/tools/blind_gain.py <f0_mix.npz> <scored.json> [<scored.json> ...]   (scored files from score_blind.py)
The sample was drawn from the queries whose largest borough mass is below 0.9, separately among those the ensemble puts in the wrong borough and the others."""
import sys, json
import numpy as np
z = np.load(sys.argv[1]); R = []
for f in sys.argv[2:]: R += json.load(open(f))
e = z["err"]; n = len(e); unc = z["mass"].max(1) < 0.9; wr = z["b_xy"] != z["bq"]
N = {True: int((unc & wr).sum()), False: int((unc & ~wr).sum())}
rules = {"evidence (text / landmark)": lambda r: r["basis"] in ("text", "landmark"),
         "evidence and confidence high / medium": lambda r: r["basis"] in ("text", "landmark") and r["conf"] in ("high", "medium"),
         "confidence high only": lambda r: r["conf"] == "high",
         "every answer": lambda r: True}
print(f"fold 0: {n} queries, mean error {e.mean():.3f} km; uncertain: {N[True]} wrong-borough + {N[False]} others; sample: {sum(r['ens'] != r['truth'] for r in R)} + {sum(r['ens'] == r['truth'] for r in R)}")
for name, use in rules.items():
    tot, parts = 0.0, []
    for w in (True, False):
        S = [r for r in R if (r["ens"] != r["truth"]) == w]
        if not S: continue
        g = np.array([(r["ens_err"] - r["d"]) if use(r) else 0.0 for r in S]); k = sum(use(r) for r in S)
        tot += N[w] * g.mean(); se = g.std(ddof=1) / np.sqrt(len(g)) * N[w]
        parts.append(f"{'wrong' if w else 'right'}-borough: used {k}/{len(S)}, gain {g.mean():+.2f} +- {g.std(ddof=1) / np.sqrt(len(g)):.2f} km per query, made worse {sum(1 for r in S if use(r) and r['d'] > r['ens_err'] + 0.5)}")
    print(f"  replace when {name}: fold-0 mean {e.mean():.3f} -> {(e.sum() - tot) / n:.3f} km ({-100 * tot / e.sum():+.0f}%) | " + " | ".join(parts))
