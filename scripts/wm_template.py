"""Learn the shape of the faint watermark from clean examples (calm sky) in the unwrapped panoramas.
  py '' scripts/wm_template.py <split> <n locations> <out prefix>      -> <prefix>_template.npy [TH, TW], <prefix>.png (template + aligned examples)
"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from wm_lib import *
split, n, pre = sys.argv[1], int(sys.argv[2]), sys.argv[3]; paths = gf.image_paths(split)[:4 * n]
torch.set_num_threads(int(os.environ.get("THREADS", 8))); pool = ThreadPoolExecutor(int(os.environ.get("THREADS", 8)))
KW, KH, RW, RH, TW, TH = 61, 13, 125, 45, 96, 24; big = []; t0 = time.time(); BS = 8
for i in range(0, len(paths), 4 * BS):
    v = torch.stack(list(pool.map(load, paths[i:i + 4 * BS]))).reshape(-1, 4, 640, 640); s, ok = strip(v); hp = highpass(s) * ok; e = hp * hp
    e_in = box(e, KH, KW); e_out = ((box(e, RH, RW) * RH * RW - e_in * KH * KW) / (RH * RW - KH * KW)).clamp_min(0); t = box(e, KH, 21)
    unif = torch.minimum(torch.minimum(torch.roll(t, 20, 3), t), torch.roll(t, -20, 3)) / (e_in + 1e-6); score = e_in / (e_out + 0.5)
    okc = box(ok.expand(1, 1, -1, -1), RH, RW) > 0.98
    pk = ((score == F.max_pool2d(F.max_pool2d(cpad(score, 14, 44), (1, 89), stride=1), (29, 1), stride=1)) & (score > 6) & (e_out < 1.5) & (unif > 0.3) & okc).nonzero()
    hpp = cpad(hp, 20, 64)
    for b, _, y, x in pk.tolist(): big.append((float(score[b, 0, y, x]), i // 4 + b, x, y, hpp[b, 0, y + 20 - 20:y + 20 + 20, x + 64 - 64:x + 64 + 64].clone()))     # 40 x 128 around the peak
    if (i // (4 * BS)) % 20 == 0: print(f"  {i // 4}/{len(paths) // 4} locations, {len(big)} clean candidates, {(i // 4 + BS) / (time.time() - t0):.1f} loc/s", flush=True)
P = torch.stack([c[4] for c in big]); print(f"{len(P)} clean candidates from {len(paths) // 4} locations in {time.time() - t0:.0f}s", flush=True)
def crop(P, dy, dx): return torch.stack([p[8 + a:8 + a + TH, 16 + b:16 + b + TW] for p, a, b in zip(P, dy.tolist(), dx.tolist())])
dy = torch.zeros(len(P), dtype=torch.long); dx = torch.zeros(len(P), dtype=torch.long); keep = torch.ones(len(P), dtype=torch.bool)
for it in range(6):
    Q = crop(P, dy, dx); Q = Q / (Q.flatten(1).norm(dim=1)[:, None, None] + 1e-6); T = Q[keep].mean(0); T = T - T.mean(); T = T / T.norm()
    r = F.conv2d(P[:, None], T[None, None])                                              # [n, 1, 17, 33] correlation at every shift
    nrm = torch.sqrt(F.avg_pool2d(P[:, None] ** 2, (TH, TW), stride=1) * TH * TW) + 1e-6; ncc = (r / nrm).flatten(1); best, ix = ncc.max(1)
    dy, dx = ix // r.shape[3] - 8, ix % r.shape[3] - 16; keep = best > (0.15 if it < 2 else 0.3)
    print(f"  round {it}: NCC with the template: median {best.median():.3f}, > 0.3: {int((best > 0.3).sum())}, > 0.5: {int((best > 0.5).sum())} of {len(P)}", flush=True)
np.save(pre + "_template.npy", T.numpy()); np.savez(pre + "_cands.npz", loc=np.asarray([c[1] for c in big]), x=np.asarray([c[2] for c in big]) + dx.numpy(), y=np.asarray([c[3] for c in big]) + dy.numpy(), ncc=best.numpy(), score=np.asarray([c[0] for c in big]))
from PIL import Image
Q = crop(P, dy, dx); order = torch.argsort(-best); sheet = np.full((TH * 6 + 13 * (TH + 2), 4 * (TW + 2)), 128, np.uint8)
big_t = np.kron(np.clip(128 + 900 * T.numpy(), 0, 255), np.ones((4, 4))); sheet[:TH * 4, :TW * 4] = big_t
for k, j in enumerate(order[:: max(1, len(order) // 52)][:52].tolist()):
    c = np.clip(128 + 10 * Q[j].numpy(), 0, 255); r, q = k // 4, k % 4; sheet[TH * 6 + r * (TH + 2):TH * 6 + r * (TH + 2) + TH, q * (TW + 2):q * (TW + 2) + TW] = c
Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(pre + ".png"); print("saved", pre + ".png", "| NCC of the shown examples:", [round(float(best[j]), 2) for j in order[:: max(1, len(order) // 52)][:52].tolist()][:20])
