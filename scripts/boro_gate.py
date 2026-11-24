"""Fold 0: do the members' borough classifiers (5-way heads) help the position decode when they re-weight the candidates
(retrieved neighbours and cell centres) by the probability of the candidate's borough? Also: which borough rule gives the best macro-F1?
  py '' scripts/boro_gate.py
"""
import os, sys, numpy as np, pandas as pd, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from orient import fingerprint
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
ROOT = os.environ.get("ROOT", "."); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); torch.set_num_threads(8)
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); frame = gh.Frame(df.latitude.mean(), df.longitude.mean()); xy = frame.to_xy(df.latitude, df.longitude).astype(np.float32)
boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]; Y, B = xy[va], xy[tr]; tt = T(B); nq = len(va); bt, bq = boro[tr], boro[va]
spec = [(f"{ROOT}/frozen/six8_cv/m{i}.npz", 1.0) for i in range(6)] + [(f"{ROOT}/runs/{r}.npz", 3.0) for r in ("x_dv3_512_u1e5/m960", "x_dv2_518_u1e5/m961", "x_pel_448_u1e5/m963")]
if os.environ.get("MEMBERS"):      # MEMBERS="<glob relative to $ROOT>=<weight> ...": another fold-0 mix than the old reference
    import glob; spec = []
    for a_ in os.environ["MEMBERS"].split():
        g_, w_ = a_.rsplit("=", 1); fs = sorted(glob.glob(g_ if os.path.isabs(g_) else f"{ROOT}/{g_}"), key=lambda f: (len(f), f)); assert fs, a_; spec += [(f, float(w_)) for f in fs]
mem = []
for f, w in spec:
    z = np.load(f); assert np.array_equal(z["va"], va); mem.append(({k: z[k] for k in z.files if k in ("P", "cells", "sim", "nxy", "Bq")}, w))
print("members with a borough head:", sum("Bq" in m for m, _ in mem), "of", len(mem), "| Bq row sums:", np.round(mem[0][0]["Bq"][:2].sum(1), 3).tolist() if "Bq" in mem[0][0] else None, flush=True)
NNW, TEMP, K, TOP = 0.7, 0.02, 32, 30
J = [torch.cat([torch.cdist(T(m["nxy"][i:i + 512, :K]).reshape(-1, 2), tt).argmin(1) for i in range(0, nq, 512)]).reshape(nq, K).numpy() for m, _ in mem]
CB = [bt[torch.cdist(T(m["cells"]), tt).argmin(1).numpy()] for m, _ in mem]                         # borough of every cell centre
D = fingerprint(np.load(os.path.join(gf.FEAT_DIR, "orient_train.npy"))); Dq, Dt = D[va], D[tr]
V = np.load(os.path.join(gf.FEAT_DIR, "vpr_megaloc_train.npy"), mmap_mode="r"); VP = (T(V[va]).reshape(nq, -1) @ T(V[tr]).reshape(len(tr), -1).T / 4).clamp_min(1e-3).numpy()
def sm(b): b = b.astype(np.float64); return b / b.sum(1, keepdims=True) if (b >= 0).all() and abs(b[0].sum() - 1) < 0.05 else torch.as_tensor(b).softmax(-1).numpy()
PB = sum(w * np.log(sm(m["Bq"]) + 1e-6) for m, w in mem if "Bq" in m) / sum(w for m, w in mem if "Bq" in m); PB = np.exp(PB); PB /= PB.sum(1, keepdims=True)   # geometric mean of the heads
PA = sum(w * sm(m["Bq"]) for m, w in mem if "Bq" in m); PA /= PA.sum(1, keepdims=True)
def dec(g_nn=0.0, g_cell=0.0, pb=PB, ret=False):
    pts, ws, cb = [], [], []
    for (m, w), j, cbm in zip(mem, J, CB):
        P = m["P"].astype(np.float64); idx = np.argsort(-P, 1)[:, :TOP]; pc = np.take_along_axis(P, idx, 1)
        if g_cell: pc = pc * np.take_along_axis(pb, cbm[idx], 1) ** g_cell
        pc /= pc.sum(1, keepdims=True)
        wn = torch.as_tensor(m["sim"][:, :K].astype(np.float64) / TEMP).softmax(-1).numpy() * np.exp(10 * (np.einsum("qd,qkd->qk", Dq, Dt[j]) - 1)) * np.take_along_axis(VP, j, 1).astype(np.float64) ** 4
        if g_nn: wn = wn * np.take_along_axis(pb, bt[j], 1) ** g_nn
        wn /= wn.sum(1, keepdims=True); pts += [m["cells"][idx], m["nxy"][:, :K]]; ws += [pc * (1 - NNW) * w, wn * NNW * w]; cb += [cbm[idx], bt[j]]
    pts, ws, cb = np.concatenate(pts, 1), np.concatenate(ws, 1), np.concatenate(cb, 1); pred = gh.geometric_median(pts, ws); e = np.linalg.norm(pred - Y, axis=1)
    return (e, pred, ws, cb) if ret else e
F1 = lambda b: f1_score(bq, b, average="macro")
e1, pred, ws, cb = dec(ret=True); mass = np.stack([(ws * (cb == b)).sum(1) for b in range(5)], 1); mass /= mass.sum(1, keepdims=True)
b_xy = gh.borough_from_xy(pred, B, bt).argmax(1)
if os.environ.get("DUMP"): np.savez(os.environ["DUMP"], rows=va, pred=pred, err=e1, b_xy=b_xy, bq=bq, mass=mass)      # per-query state of the reference mix
print(f"reference: {e1.mean():.3f} km | borough macro-F1: from the predicted point (current rule) {F1(b_xy):.4f} | largest candidate mass {F1(mass.argmax(1)):.4f} | borough heads (geometric mean) {F1(PB.argmax(1)):.4f} | heads (mean) {F1(PA.argmax(1)):.4f} | heads x mass {F1((PB * mass).argmax(1)):.4f} | heads^0.5 x mass {F1((PB ** 0.5 * mass).argmax(1)):.4f}", flush=True)
print(f"  wrong borough at the predicted point: {100 * (b_xy != bq).mean():.1f}% of the queries, carrying {100 * e1[b_xy != bq].sum() / e1.sum():.0f}% of the error; of those the heads name the right borough for {100 * (PB.argmax(1) == bq)[b_xy != bq].mean():.0f}%; heads wrong where the point is right: {100 * ((PB.argmax(1) != bq) & (b_xy == bq)).mean():.1f}% of all queries", flush=True)
S = lambda e: f"{e.mean():.3f} ({(e1 - e).mean():+.3f} +- {(e1 - e).std() / np.sqrt(nq):.3f})"
for name, pb in (("geometric mean of the heads", PB), ("mean of the heads", PA)):
    print(f"  candidates x P(borough)^g, {name}: " + " | ".join(f"neighbours g {g}: {S(dec(g, 0, pb))}" for g in (0.25, 0.5, 1.0)), flush=True)
    print("      " + " | ".join(f"neighbours and cells g {g}: {S(dec(g, g, pb))}" for g in (0.25, 0.5, 1.0)) + " | cells only g 0.5: " + S(dec(0, 0.5, pb)), flush=True)
e, pred2, ws2, cb2 = dec(0.5, 0.5, PB, ret=True); print(f"  after gating (g 0.5 both): borough F1 from the point {F1(gh.borough_from_xy(pred2, B, bt).argmax(1)):.4f} | > 5 km {100 * (e > 5).mean():.1f}% (ref {100 * (e1 > 5).mean():.1f}%)", flush=True)
for f in os.environ.get("BORO_FILES", "").split():      # dedicated borough classifiers (scripts/boro_probe.py)
    Pf = np.load(f).astype(np.float64); bf = Pf.argmax(1); wrong = b_xy != bq
    print(f"classifier {os.path.basename(f)}: accuracy {100 * (bf == bq).mean():.1f}%, macro-F1 {F1(bf):.4f} | where the point is in the wrong borough ({100 * wrong.mean():.1f}% of queries) it is right for {100 * (bf == bq)[wrong].mean():.0f}% | where the point is right it is wrong for {100 * (bf != bq)[~wrong].mean():.1f}% | F1 of classifier x candidate mass {F1((Pf * mass).argmax(1)):.4f}", flush=True)
    for t in (1.0, 0.5):
        Pt = Pf ** t; Pt /= Pt.sum(1, keepdims=True); print(f"    candidates x P^g (P sharpened by {t}): " + " | ".join(f"g {g}: {S(dec(g, g, Pt))}" for g in (0.5, 1.0, 2.0)) + " | neighbours only g 1: " + S(dec(1.0, 0, Pt)), flush=True)
if os.environ.get("BORO_FILES"): sys.exit()
if os.environ.get("READER_FILE"):  # real reader answers on some fold-0 queries: replacement rule + borough gate from the reader's stated probabilities, per stratum
    import json
    RA = json.load(open(os.environ["READER_FILE"])); rpos = {int(r): i for i, r in enumerate(va)}; wrong = b_xy != bq; unc0 = mass.max(1) < 0.9
    idx = np.array([rpos[a["row"]] for a in RA]); Prd = np.array([a["probs"] for a in RA], dtype=np.float64)
    xy_r = frame.to_xy(np.array([a["lat"] for a in RA]), np.array([a["lon"] for a in RA])).astype(np.float32)
    ev = np.array([a["basis"] in ("text", "landmark") and a["conf"] in ("high", "medium") and max(a["probs"]) >= 0.75 for a in RA])
    st = np.where(~unc0[idx], 2, np.where(wrong[idx], 0, 1)); N = [int((unc0 & wrong).sum()), int((unc0 & ~wrong).sum()), int((~unc0).sum())]
    d_r = np.linalg.norm(xy_r - Y[idx], axis=1); e_ref = e1[idx]
    def report(name, e_new):
        g = e_ref - e_new; tot = sum(N[s] * g[st == s].mean() for s in range(3) if (st == s).any()); se = np.sqrt(sum((N[s] * g[st == s].std(ddof=1) / np.sqrt((st == s).sum())) ** 2 for s in range(3) if (st == s).sum() > 1))
        print(f"  {name}: fold-0 {e1.mean():.3f} -> {(e1.sum() - tot) / nq:.3f} km ({-100 * tot / e1.sum():+.1f}% +- {100 * se / e1.sum():.1f}%) | per stratum gain W {g[st == 0].mean():+.2f} R {g[st == 1].mean():+.2f} C {g[st == 2].mean():+.2f} km/query (n {[(st == s).sum() for s in range(3)]})", flush=True)
    print(f"reader answers: {len(RA)} (W {(st == 0).sum()}, R {(st == 1).sum()}, C {(st == 2).sum()}), replacement rule true for {ev.sum()}", flush=True)
    report("replace only (current rule)", np.where(ev, d_r, e_ref))
    for only_unc in (False, True):
        for t in (1.0, 0.5):
            for g in (0.5, 1.0, 2.0):
                P = np.full((nq, 5), 0.2); Pt = Prd ** t; Pt /= Pt.sum(1, keepdims=True)
                use = ~ev & (unc0[idx] if only_unc else True); P[idx[use]] = Pt[use]
                e_g = dec(g, g, P)[idx]; report(f"gate on non-replaced answers{' (uncertain only)' if only_unc else ''} sharpen {t} g {g} + replace", np.where(ev, d_r, e_g))
    sys.exit()
if os.environ.get("READER"):      # READER="T:cw:aw:cr:ar ...": a reader that only looks at the queries whose largest borough mass is below T; it has evidence for a
    # share cw of the queries the ensemble's point gets wrong (and then names the right borough with probability aw) and for a share cr of the others (right with
    # probability ar); without evidence it says nothing (uniform). The gate gives the named borough the measured precision of such calls. NSEED draws are averaged.
    unc0 = mass.max(1); wrong = b_xy != bq; ns = int(os.environ.get("NSEED", 3)); gs = [float(v) for v in os.environ.get("GS", "1.0,2.0").split(",")]
    for spec_ in os.environ["READER"].split():
        t_, cw, aw, cr, ar = (float(v) for v in spec_.split(":")); look = unc0 < t_; res = {g: [] for g in gs}; fixed = []; broke = []
        for sd in range(ns):
            rng = np.random.default_rng(100 + sd); u1, u2, u3 = rng.random(nq), rng.random(nq), rng.random(nq)
            ev = look & (u1 < np.where(wrong, cw, cr)); ok = u2 < np.where(wrong, aw, ar)
            other = (bq + rng.integers(1, 5, nq)) % 5; named = np.where(ok, bq, np.where(wrong & (u3 < 0.5), b_xy, other))
            prec = max(0.5, min(0.98, (ev & (named == bq)).sum() / max(ev.sum(), 1))); Pn = np.full((nq, 5), 0.2)
            Pn[ev] = (1 - prec) / 4; Pn[ev, named[ev]] = prec
            for g in gs:
                e, pr, _, _ = dec(g, g, Pn, ret=True); res[g].append(e.mean())
                if g == gs[-1]: b2 = gh.borough_from_xy(pr, B, bt).argmax(1); fixed.append(((b2 == bq) & wrong).sum()); broke.append(((b2 != bq) & ~wrong).sum())
        print(f"  reader on mass < {t_} ({look.sum()} queries = {100 * look.mean():.0f}%, {int((look & wrong).sum())} of the {int(wrong.sum())} wrong-borough ones): evidence for {100 * cw:.0f}% of the wrong (right {100 * aw:.0f}%) and {100 * cr:.0f}% of the others (right {100 * ar:.0f}%), precision {100 * prec:.0f}%: "
              + " | ".join(f"g {g}: {np.mean(res[g]):.3f} ({100 * (np.mean(res[g]) / e1.mean() - 1):+.1f}%)" for g in gs) + f" | boroughs fixed {np.mean(fixed):.0f}, broken {np.mean(broke):.0f}", flush=True)
    sys.exit()
# upper bound of any borough classifier: gate with the TRUE borough (and with a classifier that is right for a share of the queries the point gets wrong)
OR = np.full((nq, 5), 1e-4); OR[np.arange(nq), bq] = 1.0; eo = dec(1.0, 1.0, OR); print(f"ORACLE, candidates of the true borough only: {S(eo)} | > 5 km {100 * (eo > 5).mean():.1f}% | error left on the queries whose point was in the wrong borough: {eo[b_xy != bq].mean():.2f} km (was {e1[b_xy != bq].mean():.2f})", flush=True)
rng = np.random.default_rng(0)
for acc in [float(v) for v in os.environ.get('ACCS', '0.95,0.97,0.99').split(',')]:      # ACCS=0.6,0.7,0.8: how good must an INDEPENDENT borough signal be?
    lab = np.where(rng.random(nq) < acc, bq, (bq + rng.integers(1, 5, nq)) % 5); Pn = np.full((nq, 5), (1 - acc) / 4); Pn[np.arange(nq), lab] = acc
    print(f"  a classifier that is right for {100 * acc:.0f}% of the queries (errors at random), used as P(borough): " + " | ".join(f"g {g}: {S(dec(g, g, Pn))}" for g in [float(v) for v in os.environ.get("GS", "0.5,1.0,2.0").split(",")]), flush=True)
