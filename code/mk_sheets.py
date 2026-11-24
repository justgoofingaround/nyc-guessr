"""Contact sheets (2x2: north, east / south, west) of locations, with neutral file names, for looking at them by eye
or showing them to a vision-language model.

  --pick W,R,T  : from vlm/f0_mix.npz take W fold-0 queries whose ensemble point is in the wrong borough and R with the
                  right borough, among those whose largest borough mass is below T; shuffled; mapping saved as <out>/map.json
  --rows <npy>  : or explicit rows of --split
"""
import os, sys, json, argparse, time
import numpy as np
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--split", default="train"); ap.add_argument("--rows")
ap.add_argument("--pick", default=""); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--prefix", default="q")
ap.add_argument("--skip", default="", help="map.json files whose rows must not be picked again")
ap.add_argument("--quality", type=int, default=90); ap.add_argument("--width", type=int, default=3, help="digits of the sheet number")
ap.add_argument("--start", type=int, default=0, help="number of the first sheet")
ap.add_argument("--certain", type=int, default=0, help="with --pick: also this many queries whose largest borough mass is >= T")
a = ap.parse_args()
ROOT = os.environ.get("NYCG_ROOT", "/content/drive/MyDrive/nycguessr"); DATA = os.path.join(ROOT, "data"); os.makedirs(a.out, exist_ok=True)
if a.pick:
    w, r, t = a.pick.split(","); w, r, t = int(w), int(r), float(t)
    z = np.load(os.path.join(ROOT, "vlm/f0_mix.npz")); unc = z["mass"].max(1) < t; wr = z["b_xy"] != z["bq"]
    used = set()
    for f in a.skip.split():
        used |= set(json.load(open(f)).values())
    free = ~np.isin(z["rows"], list(used)) if used else np.ones(len(unc), bool)
    rng = np.random.default_rng(a.seed)
    iw = rng.permutation(np.where(unc & wr & free)[0])[:w]; ir = rng.permutation(np.where(unc & ~wr & free)[0])[:r]
    ic = rng.permutation(np.where(~unc & free)[0])[:a.certain]
    idx = rng.permutation(np.concatenate([iw, ir, ic])); rows = z["rows"][idx].astype(int)
    print(f"uncertain (largest borough mass < {t}): {unc.sum()} queries, wrong borough {int((unc & wr).sum())}; picked {len(iw)} wrong + {len(ir)} right + {len(ic)} certain")
else:
    rows = np.load(a.rows).astype(int)
t0 = time.time(); m = {}
for k, row in enumerate(rows):
    ims = [Image.open(os.path.join(DATA, a.split, f"img_{row:06d}_{v}.jpg")).convert("RGB") for v in ("north", "east", "south", "west")]
    s = ims[0].size[0]; g = 6; sheet = Image.new("RGB", (2 * s + g, 2 * s + g), (255, 255, 255)); d = ImageDraw.Draw(sheet)
    for j, (im, lab) in enumerate(zip(ims, "NESW")):
        x, y = (j % 2) * (s + g), (j // 2) * (s + g); sheet.paste(im, (x, y)); d.rectangle([x, y, x + 13, y + 13], fill=(0, 0, 0)); d.text((x + 4, y + 1), lab, fill=(255, 255, 255))
    name = f"{a.prefix}_{k + a.start:0{a.width}d}.jpg"; sheet.save(os.path.join(a.out, name), quality=a.quality); m[name] = int(row)
json.dump(m, open(os.path.join(a.out, "map.json"), "w"))
print(f"{len(rows)} sheets of {sheet.size} px in {time.time() - t0:.1f} s ({(time.time() - t0) / len(rows) * 250:.0f} ms per image read) -> {a.out}")
