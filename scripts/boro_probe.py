"""Fold 0: a dedicated 5-way borough classifier on the frozen features (CLS + mean patch token of the four views of every backbone).
Wrong-borough predictions are 5.7% of the queries and 46% of the error of the mix, and knowing the borough would cut the error by a third
(scripts/boro_gate.py), so what matters is whether a classifier makes DIFFERENT mistakes than the position models.
  py '' scripts/boro_probe.py <out.npy> [backbone ...]      -> probabilities [n fold-0 queries, 5]
"""
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn.functional as Fn
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import geo_features as gf, geo_heads as gh
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
torch.set_num_threads(int(os.environ.get("THREADS", 12))); out = sys.argv[1]; names = sys.argv[2:] or ["pe_l_448g8", "dv3_512g8", "dv2_518g8", "pe_g_448g8", "clip_h_378g8", "sclip_336g8"]
df = pd.read_csv(os.path.join(gf.DATA_DIR, "train.csv")); boro = df.borough.map({b: i for i, b in enumerate(gh.BOROUGHS)}).values
xy = gh.Frame(df.latitude.mean(), df.longitude.mean()).to_xy(df.latitude, df.longitude); tr, va = list(KFold(5, shuffle=True, random_state=42).split(xy))[0]
yt, yv = torch.as_tensor(boro[tr]), boro[va]; F1 = lambda p: f1_score(yv, p.argmax(1), average="macro"); cw = torch.as_tensor(len(tr) / (5 * np.bincount(boro[tr], minlength=5)), dtype=torch.float32)
def feats(name):
    X = np.load(os.path.join(gf.FEAT_DIR, f"{name}_train.npy"), mmap_mode="r"); c = np.asarray(X[:, :, 0], np.float32)
    m = np.concatenate([np.asarray(X[i:i + 512, :, 1:], np.float32).mean(2) for i in range(0, len(X), 512)]); f = torch.as_tensor(np.concatenate([c, m], -1).reshape(len(X), -1))
    mu, sd = f[tr].mean(0), f[tr].std(0) + 1e-6; return (f - mu) / sd
def probe(X, hidden=0, wd=1e-2, epochs=60, drop=0.5, seed=0, balanced=True):
    torch.manual_seed(seed); d = X.shape[1]
    net = torch.nn.Linear(d, 5) if not hidden else torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, 5))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if hidden else 3e-4, weight_decay=wd); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"] * 3, total_steps=epochs * ((len(tr) + 255) // 256))
    Xt = X[tr]
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 256):
            b = perm[i:i + 256]; loss = Fn.cross_entropy(net(Xt[b]), yt[b], weight=cw if balanced else None, label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): return net(X[va]).softmax(-1).numpy()
P = {}; t0 = time.time(); allX = []
for name in names:
    X = feats(name); allX.append(X); P[name] = probe(X); print(f"  {name}: linear probe on {X.shape[1]} features: accuracy {100 * (P[name].argmax(1) == yv).mean():.1f}%, macro-F1 {F1(P[name]):.4f} ({time.time() - t0:.0f}s)", flush=True)
ens = np.exp(sum(np.log(p + 1e-6) for p in P.values()) / len(P)); ens /= ens.sum(1, keepdims=True); print(f"geometric mean of the {len(P)} linear probes: accuracy {100 * (ens.argmax(1) == yv).mean():.1f}%, macro-F1 {F1(ens):.4f}", flush=True)
X = torch.cat(allX, 1); pj = probe(X, wd=3e-2); print(f"joint linear probe on {X.shape[1]} features: accuracy {100 * (pj.argmax(1) == yv).mean():.1f}%, macro-F1 {F1(pj):.4f}", flush=True)
best = np.exp((2 * np.log(ens + 1e-6) + np.log(pj + 1e-6)) / 3); best /= best.sum(1, keepdims=True); pm = ens
np.save(out, best.astype(np.float32)); np.save(out.replace(".npy", "_mlp.npy"), pm.astype(np.float32)); print("saved", out, flush=True)
