"""Uniform weight average ("soup") of the backbones of several fine-tunes of the same pretrained model (same init, small learning rate: same basin).

  python scripts/soup.py out.pt runs/A/ckpt/final_x.pt runs/B/ckpt/final_y.pt ...

Only the backbone ("bb." keys of finetune_geo.py checkpoints) is averaged and saved, in the layout `hpc/extract_feats.py --weights name=out.pt` reads.
Prints how far every checkpoint is from the average (relative L2 over all float weights) as a sanity check.
"""
import sys, torch
out, files = sys.argv[1], sys.argv[2:]
assert len(files) >= 2, "need at least two checkpoints"
acc, first, n2 = None, None, []
for f in files:
    st = torch.load(f, map_location="cpu", weights_only=False)["model"]
    bb = {k: v for k, v in st.items() if k.startswith("bb.")}; del st
    if acc is None:
        first = {k: (v.dtype, v.clone()) for k, v in bb.items()}
        acc = {k: v.double().clone() for k, v in bb.items() if v.is_floating_point()}
    else:
        assert bb.keys() == first.keys(), f"{f}: other backbone keys"
        for k, v in bb.items():
            if v.is_floating_point(): acc[k] += v.double()
            else: assert torch.equal(v, first[k][1]), f"{f}: integer buffer {k} differs"
    print(f"read {f} ({len(bb)} tensors)", flush=True)
soup = {k: ((acc[k] / len(files)).to(dt) if k in acc else v) for k, (dt, v) in first.items()}
norm = sum(float((v.double() ** 2).sum()) for k, v in soup.items() if k in acc) ** 0.5
for f in files:
    st = torch.load(f, map_location="cpu", weights_only=False)["model"]
    d = sum(float(((st[k].double() - soup[k].double()) ** 2).sum()) for k in acc) ** 0.5
    print(f"   {f.split('/runs/')[-1]}: |w - soup| / |soup| = {d / norm:.5f}", flush=True); del st
torch.save({"model": soup, "soup_of": files}, out)
print(f"wrote {out}: average of {len(files)} backbones, {len(soup)} tensors, |soup| = {norm:.1f}", flush=True)
