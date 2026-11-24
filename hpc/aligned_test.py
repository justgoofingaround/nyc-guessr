"""Diagnostic (fold 0, frozen 8x8 tokens, no training): does position-aligned token similarity find the grid neighbours?
Nearby panoramas taken on the same drive share far-field content (sky, clouds, skyline) at the same pixel positions of
the same-heading views. Compare: CLS cosine, mean-token cosine, aligned token cosine over rows of the grid, with and
without removing the mean token of each (view, position).
  python hpc/aligned_test.py pe_l_448g8 [dv3_512g8 ...]"""
import os, sys
import numpy as np, pandas as pd, torch
from sklearn.model_selection import KFold
ROOT = os.environ.get("ROOT", f"/scratch/{os.environ.get('USER', 'x')}/nycg"); sys.path.insert(0, os.environ.get("CODE", f"{ROOT}/code"))
import geo_heads as gh, geo_features as gf
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); fr = gh.Frame(df.latitude.mean(), df.longitude.mean())
xy = torch.tensor(fr.to_xy(df.latitude, df.longitude).astype(np.float32)).cuda()
tr, va = list(KFold(5, shuffle=True, random_state=42).split(np.zeros(len(df))))[0]
D = torch.cdist(xy[va], xy[tr]); pos = D < 0.15; has = pos.any(1)
def report(name, S):
    top = S.argmax(1); d1 = D[torch.arange(len(va)), top]
    k10 = S.topk(10, 1).indices; d10 = D.gather(1, k10).min(1).values
    # AUC of neighbour pairs against a sample of non-neighbour pairs
    p = S[pos].float().cpu().numpy(); n = S[~pos].float().cpu().numpy()[::997]
    auc = np.searchsorted(np.sort(n), p).mean() / len(n)
    rank = (S > (S * pos + (~pos) * -1e9).max(1, keepdim=True).values).sum(1)[has].float()      # rank of the best neighbour
    print(f"  {name:46s} top-1 within 0.3 km {100 * (d1 < 0.3).float().mean():5.1f}% | top-10 {100 * (d10 < 0.3).float().mean():5.1f}% | AUC {auc:.3f} | "
          f"median rank of the best neighbour {rank.median().item():.0f} | mean km of top-1 {d1.mean():.2f}", flush=True)
    return S
def zs(S): return (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
for name in sys.argv[1:]:
    X = np.load(gf.feature_path(name, "train"), mmap_mode="r"); g = int(round((X.shape[2] - 1) ** 0.5))
    T = torch.tensor(np.asarray(X), device="cuda")                      # [N, 4, 1 + g*g, D] fp16
    print(f"{name}: {tuple(T.shape)}, grid {g}; {len(va)} queries, {len(tr)} bank, queries with a neighbour within 150 m: {100 * has.float().mean():.0f}%")
    tri, vai = torch.tensor(tr, device="cuda"), torch.tensor(va, device="cuda")
    def aligned(tok_idx, center):
        S = torch.zeros(len(va), len(tr), device="cuda")
        for v in range(4):
            for t in tok_idx:
                A = T[:, v, t].float()
                if center: A = A - A[tri].mean(0, keepdim=True)
                A = torch.nn.functional.normalize(A, dim=-1); S += A[vai] @ A[tri].T
        return S / (4 * len(tok_idx))
    rows = lambda r0, r1: [1 + r * g + c for r in range(r0, r1) for c in range(g)]
    out = {}
    out["cls"] = report("CLS cosine (4 views)", aligned([0], False))
    out["cls_c"] = report("CLS cosine, centred", aligned([0], True))
    M = T[:, :, 1:].float().mean(2); M = torch.nn.functional.normalize(M - M[tri].mean(0, keepdim=True), dim=-1)
    report("mean patch token, centred", torch.einsum("qvd,bvd->qb", M[vai], M[tri]) / 4); del M
    for nm, (r0, r1) in (("all rows", (0, g)), ("top 3 rows", (0, 3)), ("rows 2-4", (2, 5)), ("bottom 3 rows", (g - 3, g)), ("top row", (0, 1))):
        report(f"aligned tokens, {nm}", aligned(rows(r0, r1), False)); out[nm] = report(f"aligned tokens, {nm}, centred", aligned(rows(r0, r1), True))
    report("CLS centred + aligned all rows centred (z-sum)", zs(out["cls_c"]) + zs(out["all rows"]))
    report("CLS centred + aligned top 3 rows centred", zs(out["cls_c"]) + zs(out["top 3 rows"]))
    del T; torch.cuda.empty_cache()
