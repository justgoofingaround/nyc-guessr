"""Fold 0: what does the vision-language model's answer (scripts/vlm_geo.py --fold0) know that the ensemble does not?
Parses <prefix>.shard*.jsonl, reports borough accuracy / coordinate error by the model's own "basis" and "confidence", and writes calibrated borough
probabilities [fold-0 queries, 5] for the candidate gate of scripts/boro_gate.py (BORO_FILES=...):
  <prefix>_P_cal.npy    P(true borough | answer), from the confusion table of each (basis, confidence) group
  <prefix>_P_text.npy   the same for answers with basis text / landmark, uniform (no information) for the rest
  py '' scripts/vlm_eval_f0.py $ROOT/vlm/f0_q3vl8b
"""
import os, sys, json, glob, re, numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
pre = sys.argv[1]
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; nq = len(va); pos = {int(r): i for i, r in enumerate(va)}; bq = boro[va]; Y = xy[va]
def parse(raw):
    t = raw.strip(); t = re.sub(r"^```(?:json)?", "", t).strip(); t = re.sub(r"```$", "", t).strip(); d = None
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try: d = json.loads(m.group(0))
        except Exception: d = None
    if d is None:      # field by field
        d = {}
        for k in ("borough", "neighborhood", "street", "basis", "confidence"):
            m = re.search(rf'"{k}"\s*:\s*"([^"]*)"', t); d[k] = m.group(1) if m else ""
        for k in ("lat", "lon"):
            m = re.search(rf'"{k}"\s*:\s*(-?[0-9.]+)', t); d[k] = float(m.group(1)) if m else None
        m = re.search(r'"text"\s*:\s*(\[[^\]]*\]|"[^"]*")', t); d["text"] = m.group(1) if m else ""
    return d
NAME = {"bronx": 0, "the bronx": 0, "brooklyn": 1, "manhattan": 2, "queens": 3, "staten island": 4}
PR = np.full((nq, 5), np.nan); vb = np.full(nq, -1); basis = np.array(["none"] * nq, dtype=object); conf = np.array(["none"] * nq, dtype=object); vxy = np.full((nq, 2), np.nan, np.float32); txt = [""] * nq; hood = [""] * nq; got = np.zeros(nq, bool)
for f in sorted(glob.glob(pre + ".shard*.jsonl")):
    for line in open(f):
        try: r = json.loads(line)
        except Exception: continue
        if r["row"] not in pos: continue
        i = pos[r["row"]]; d = parse(r["raw"]); got[i] = True
        vb[i] = NAME.get(str(d.get("borough", "")).strip().lower(), -1); basis[i] = str(d.get("basis", "")).strip().lower() or "none"; conf[i] = str(d.get("confidence", "")).strip().lower() or "none"
        pr = d.get("probabilities")
        if not isinstance(pr, dict):      # broken JSON: pick the five numbers up one by one
            pr = {k_: float(m_.group(1)) for k_ in ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island") for m_ in [re.search(rf'"{k_}"\s*:\s*([0-9.]+)', r["raw"])] if m_}
        if pr:      # prompt v2: a probability per borough; "confidence" = size of the largest one
            v = np.zeros(5)
            for k_, x_ in pr.items():
                j_ = NAME.get(str(k_).strip().lower(), -1)
                try:
                    if j_ >= 0: v[j_] = max(float(x_), 0.0)
                except Exception: pass
            if v.sum() > 0:
                v /= v.sum(); PR[i] = v; vb[i] = int(v.argmax()); conf[i] = "high" if v.max() >= 0.8 else "medium" if v.max() >= 0.55 else "low"
        t = d.get("text", ""); txt[i] = " | ".join(map(str, t)) if isinstance(t, list) else str(t); hood[i] = str(d.get("neighborhood", ""))
        try:
            la, lo = float(d.get("lat")), float(d.get("lon"))
            if 40.3 < la < 41.1 and -74.5 < lo < -73.5: vxy[i] = frame.to_xy(la, lo)
        except Exception: pass
basis[~np.isin(basis, ["text", "landmark", "style"])] = "other"; conf[~np.isin(conf, ["high", "medium", "low"])] = "other"
if os.path.exists(os.path.join(os.path.dirname(pre), "f0_mix.npz")):      # the ensemble's state (scripts/boro_gate.py DUMP=...)
    zm = np.load(os.path.join(os.path.dirname(pre), "f0_mix.npz")); assert np.array_equal(zm["rows"], va); WR = zm["b_xy"] != zm["bq"]
else: WR = None
ok = vb >= 0; print(f"{got.sum()} of {nq} fold-0 queries answered, borough parsed for {ok.sum()}, coordinates for {np.isfinite(vxy[:, 0]).sum()}", flush=True)
acc = lambda m: f"{100 * (vb[m] == bq[m]).mean():.1f}%" if m.sum() else "-"
print(f"borough accuracy of the model: {acc(ok)} (macro-F1 {f1_score(bq[ok], vb[ok], average='macro'):.3f}); always-Queens would be {100 * (bq == 3).mean():.1f}%")
if WR is not None:
    print(f"where the ENSEMBLE's point is in the wrong borough ({(WR & ok).sum()} answered queries): the model names the right borough for {acc(WR & ok)}, the ensemble's wrong borough for "
          f"{100 * (vb[WR & ok] == zm['b_xy'][WR & ok]).mean():.1f}% | where the ensemble is right ({(~WR & ok).sum()}): the model is right for {acc(~WR & ok)}")
    for bs in ("text", "landmark", "style"):
        m = ok & (basis == bs)
        if (m & WR).sum(): print(f"    basis {bs}: ensemble wrong {(m & WR).sum()} queries, model right for {acc(m & WR)} | ensemble right {(m & ~WR).sum()}, model right for {acc(m & ~WR)}")
print("  answers by borough: " + ", ".join(f"{b} {100 * (vb == i).mean():.0f}% (truth {100 * (bq == i).mean():.0f}%)" for i, b in enumerate(gh.BOROUGHS)))
e = np.linalg.norm(vxy - Y, axis=1)
for bs in ("text", "landmark", "style", "other"):
    for cf in ("high", "medium", "low", "other"):
        m = ok & (basis == bs) & (conf == cf)
        if m.sum() < 5: continue
        mm = m & np.isfinite(e); print(f"  basis {bs:8s} confidence {cf:6s}: {m.sum():5d} queries ({100 * m.mean():4.1f}%) | borough right {acc(m)} | its coordinates: median {np.median(e[mm]):.2f} km, mean {e[mm].mean():.2f}, < 1 km {100 * (e[mm] < 1).mean():.0f}%, > 5 km {100 * (e[mm] > 5).mean():.0f}%")
# calibrated borough probabilities per (basis, confidence) group: rows of the confusion table (Laplace-smoothed)
grp = np.array([f"{b}/{c}" for b, c in zip(basis, conf)], dtype=object); P = np.full((nq, 5), 0.2)
for g in np.unique(grp[ok]):
    m = ok & (grp == g); C = np.full((5, 5), 0.5); np.add.at(C, (vb[m], bq[m]), 1); C /= C.sum(1, keepdims=True); P[m] = C[vb[m]]
np.save(pre + "_P_cal.npy", P.astype(np.float32))
Pt = P.copy(); Pt[~np.isin(basis, ["text", "landmark"])] = 0.2; np.save(pre + "_P_text.npy", Pt.astype(np.float32))
Ph = np.full((nq, 5), 0.2); m = ok & (conf == "high"); Ph[m] = P[m]; np.save(pre + "_P_high.npy", Ph.astype(np.float32))
if np.isfinite(PR[:, 0]).sum() > 0.5 * got.sum():      # the model's own probabilities: how sharp should they be? (log loss on fold 0), saved at the best sharpness
    mraw = np.isfinite(PR[:, 0]); best = None
    for t in (0.25, 0.5, 0.75, 1.0, 1.5):
        Q = (PR[mraw] + 0.02) ** t; Q /= Q.sum(1, keepdims=True); ll = -np.log(Q[np.arange(mraw.sum()), bq[mraw]]).mean(); best = (ll, t) if best is None or ll < best[0] else best
        print(f"  stated probabilities ^ {t}: log loss {ll:.3f} (uniform 1.609, calibrated groups {-np.log(P[mraw][np.arange(mraw.sum()), bq[mraw]]).mean():.3f})")
    Pr = np.full((nq, 5), 0.2); Q = (PR[mraw] + 0.02) ** best[1]; Pr[mraw] = Q / Q.sum(1, keepdims=True); np.save(pre + "_P_raw.npy", Pr.astype(np.float32)); print(f"wrote {pre}_P_raw.npy (stated probabilities ^ {best[1]})")
np.savez(pre + "_parsed.npz", rows=va, vb=vb, vxy=vxy, basis=basis.astype(str), conf=conf.astype(str), text=np.array(txt, dtype=str), hood=np.array(hood, dtype=str))
print(f"wrote {pre}_P_cal.npy (all answers), _P_text.npy ({np.isin(basis, ['text', 'landmark']).sum()} answers with basis text / landmark), _P_high.npy ({m.sum()} with confidence high), _parsed.npz")
rng = np.random.default_rng(0); print("examples with basis text:")
for i in rng.permutation(np.where(ok & (basis == "text"))[0])[:14]:
    print(f"  row {va[i]}: truth {gh.BOROUGHS[bq[i]]} | model {gh.BOROUGHS[vb[i]]}, {hood[i][:30]}, {conf[i]}, {e[i]:.1f} km off | text: {txt[i][:150]}")
