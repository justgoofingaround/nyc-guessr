"""Zero-shot pass of a PRETRAINED vision-language model over the four views of a location (no training, no external tables):
it copies the location-relevant text it can read (shop names, signs, bus routes) and names borough / neighbourhood / coordinates from what it knows about New York City.
  py $GPU scripts/vlm_geo.py --model Qwen/Qwen3-VL-8B-Instruct --fold0 --shard 0/2 --out $ROOT/vlm/f0_q3vl8b          # fold-0 validation rows of train
  py $GPU scripts/vlm_geo.py --model ... --split test [--rows rows.npy] --shard 0/2 --out $ROOT/vlm/test_q3vl8b
Writes <out>.shard<k>.jsonl, one line per location: {"row", "raw" (the model's answer), "sec"}; rows already in the file are skipped (resumable).
"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd, torch
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--split", default="train", choices=["train", "test"])
ap.add_argument("--fold0", action="store_true", help="the fold-0 validation rows of train (KFold 5, seed 42), as in scripts/mixf0.py")
ap.add_argument("--rows", help="npy with the row numbers to process (default: all rows of the split)")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=6); ap.add_argument("--size", type=int, default=640, help="side the views are resized to before the model sees them")
ap.add_argument("--max_new", type=int, default=0, help="default: 170 for prompt v1, 230 for v2"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--prompt", default="v2", choices=["v1", "v2"], help="v1: one borough + confidence; v2: clues first, then a probability for each borough")
ap.add_argument("--auto_map", action="store_true", help="spread the model over all visible GPUs"); ap.add_argument("--max_mem", default="33,38", help="with --auto_map: GiB of weights per GPU (the first one also holds the inputs)"); ap.add_argument("--cpu", action="store_true", help="smoke test without a GPU (float32)")
ap.add_argument("--max_sec", type=float, default=0, help="stop (exit 3) when the first two batches take more than this many seconds per location: a faulty node must not burn GPU hours")
ap.add_argument("--ahead", type=int, default=4, help="batches of images read ahead in background threads")
ap.add_argument("--slow_conv", action="store_true", help="keep the library's Conv3d patch embedding"); ap.add_argument("--diag", action="store_true", help="time the patch embedding both ways on the first batch")
a = ap.parse_args()
DATA = os.environ.get("DATA_DIR", "data"); VIEWS = ("north", "east", "south", "west")
if a.split == "train":
    n = len(pd.read_csv(os.path.join(DATA, "train.csv")))
else:
    n = len(pd.read_csv(os.path.join(DATA, "sample_submission.csv")))
rows = np.arange(n)
if a.fold0:
    from sklearn.model_selection import KFold
    assert a.split == "train"; rows = list(KFold(5, shuffle=True, random_state=42).split(np.zeros((n, 1))))[0][1]
if a.rows: rows = np.load(a.rows).astype(np.int64)
k, m = (int(v) for v in a.shard.split("/")); rows = rows[k::m]
out = f"{a.out}.shard{k}.jsonl"; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
done = set()
if os.path.exists(out):
    for line in open(out):
        try: done.add(json.loads(line)["row"])
        except Exception: pass
rows = [int(r) for r in rows if int(r) not in done]
if a.limit: rows = rows[:a.limit]
print(f"{a.model}, prompt {a.prompt}: {len(rows)} locations to do ({len(done)} done), split {a.split}, shard {a.shard}, views at {a.size} px, batch {a.batch} -> {out}", flush=True)
if not rows: sys.exit(0)
PROMPT = ("These four photos were taken from the same spot on a street in New York City, facing north, east, south and west (in this order).\n"
          "Step 1: read every piece of text that can help to locate the spot: street-name signs, shop and restaurant names, names of buildings or institutions, bus route numbers, "
          "highway or exit signs, subway signs. Copy it exactly as written. Do not invent text, and ignore the Google watermark and copyright marks.\n"
          "Step 2: use that text and everything you know about New York City to decide where this spot is.\n"
          "Answer with one JSON object and nothing else:\n"
          '{"text": [the strings you read, at most 8], "borough": "Manhattan" or "Brooklyn" or "Queens" or "Bronx" or "Staten Island", "neighborhood": "...", '
          '"street": "nearest street or intersection, empty if unknown", "lat": 40.0000, "lon": -73.0000, "basis": "text" or "landmark" or "style", "confidence": "high" or "medium" or "low"}\n'
          'Use "basis": "text" only if text you read identifies the borough or the neighbourhood, "landmark" if a recognisable landmark does, otherwise "style".')
PROMPT2 = ("These four photos were taken from the same spot in New York City, facing north, east, south and west (in this order).\n"
           "Work like a geolocation expert:\n"
           "1. Read all text that can help: street-name signs, shop, restaurant and institution names, bus route numbers, highway and exit signs, subway signs, phone numbers. "
           "Copy it exactly. Do not invent text, and ignore the Google watermark and copyright marks.\n"
           "2. Note other clues: recognisable bridges, skylines, parks, waterfronts, elevated train lines, housing types and density.\n"
           "3. Combine the clues with what you know about New York City (how streets are named and numbered in each borough, bus route prefixes, which neighbourhoods look like this) "
           "and decide how likely each borough is.\n"
           "Answer with one JSON object and nothing else:\n"
           '{"text": [the strings you read, at most 6], "clues": "one or two sentences with the decisive clues", '
           '"probabilities": {"Manhattan": 0.00, "Brooklyn": 0.00, "Queens": 0.00, "Bronx": 0.00, "Staten Island": 0.00}, '
           '"neighborhood": "best guess", "lat": 40.0000, "lon": -73.0000, "basis": "text" or "landmark" or "style"}\n'
           'The five probabilities must sum to 1. Use "basis": "text" only if text you read identifies the borough or the neighbourhood, "landmark" if a recognisable landmark does, otherwise "style".')
if a.prompt == "v2": PROMPT = PROMPT2
if not a.max_new: a.max_new = 170 if a.prompt == "v1" else 230
from transformers import AutoModelForImageTextToText, AutoProcessor
def fast_patch_embed():
    """Qwen3-VL embeds image patches with a Conv3d whose kernel is the whole patch. On this cluster (torch 2.9.1+cu126, cuDNN 9.10.2) the model's GPU
    forward pass took ~60 s per location with the GPUs nearly idle (jobs vl2 / vl3), while the CPU node does it in 6 s; the bfloat16 Conv3d is the
    suspect (not yet proven: --diag times both versions on the GPU). The same operation written as one matrix product (identical up to rounding):"""
    import torch.nn.functional as F
    from transformers.models.qwen3_vl import modeling_qwen3_vl as mq
    def forward(self, hidden_states):
        w = self.proj.weight
        return F.linear(hidden_states.reshape(-1, w[0].numel()).to(dtype=w.dtype), w.reshape(w.shape[0], -1), self.proj.bias)
    mq.Qwen3VLVisionPatchEmbed.forward_conv = mq.Qwen3VLVisionPatchEmbed.forward; mq.Qwen3VLVisionPatchEmbed.forward = forward
if "Qwen3-VL" in a.model and not a.slow_conv: fast_patch_embed()
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
kw = dict(device_map="auto" if a.auto_map else ("cpu" if a.cpu else {"": 0}))
if a.auto_map: kw["max_memory"] = {i: f"{g}GiB" for i, g in enumerate(a.max_mem.split(","))}
try: model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32 if a.cpu else torch.bfloat16, **kw)
except TypeError: model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.float32 if a.cpu else torch.bfloat16, **kw)
model.eval(); dev = next(model.parameters()).device
print(f"model loaded on {dev} ({sum(p.numel() for p in model.parameters()) / 1e9:.1f}B parameters)", flush=True)
print(f"torch {torch.__version__}, cudnn available {torch.backends.cudnn.is_available()}, version {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}, patch embedding: {'Conv3d (library)' if a.slow_conv else 'matrix product'}", flush=True)
def diag(pv):                                                     # the two patch embeddings on the patches of one image: same numbers? how long?
    pe = [m for m in model.modules() if type(m).__name__ == "Qwen3VLVisionPatchEmbed"][0]; x = pv[:1600].to(pe.proj.weight.device)
    def T(f):
        if x.is_cuda: torch.cuda.synchronize()
        t = time.time(); y = f(x)
        if x.is_cuda: torch.cuda.synchronize()
        return time.time() - t, y
    with torch.inference_mode():
        T(pe.forward); t1, y1 = T(pe.forward); t2, y2 = T(pe.forward_conv)
    print(f"  patch embedding of {len(x)} patches: matrix product {t1 * 1000:.1f} ms, Conv3d {t2 * 1000:.1f} ms; largest difference {(y1.float() - y2.float()).abs().max().item():.2e} (values up to {y2.float().abs().max().item():.2f})", flush=True)
def views(r):
    ims = []
    for v in VIEWS:
        im = Image.open(os.path.join(DATA, a.split, f"img_{r:06d}_{v}.jpg")).convert("RGB")
        if a.size != im.size[0]: im = im.resize((a.size, a.size), Image.LANCZOS)
        ims.append(im)
    return ims
from concurrent.futures import ThreadPoolExecutor
ex = ThreadPoolExecutor(16); futs = {}
def ahead(i):                                                    # read the images of this batch and the next ones in background threads
    for r in rows[i:i + a.batch * (1 + a.ahead)]:
        if r not in futs: futs[r] = ex.submit(views, r)
t0 = time.time(); nd = 0
with open(out, "a") as fo:
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]; t1 = time.time(); ahead(i)
        ims = [futs.pop(r).result() for r in chunk]; t2 = time.time()
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im} for im in v] + [{"type": "text", "text": PROMPT}]}] for v in ims]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to(dev); t3 = time.time()
        if a.diag and i == 0 and not a.slow_conv: diag(inp["pixel_values"])
        with torch.inference_mode(): gen = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
        new = gen.shape[1] - inp["input_ids"].shape[1]; t4 = time.time()
        txt = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        sec = (time.time() - t1) / len(chunk)
        for r, t in zip(chunk, txt): fo.write(json.dumps({"row": r, "raw": t.strip(), "sec": round(sec, 2)}) + "\n")
        fo.flush(); nd += len(chunk); b = i // a.batch
        if i == 0: print(f"first batch: {inp['input_ids'].shape[1]} input tokens per location, {sec:.1f} s per location\n  example (row {chunk[0]}): {txt[0].strip()[:600]}", flush=True)
        if b < 3 or b % 20 == 0: print(f"  {nd}/{len(rows)} locations, {(time.time() - t0) / nd:.2f} s per location, about {(len(rows) - nd) * (time.time() - t0) / nd / 60:.0f} min left | this batch: images {t2 - t1:.1f} s, processor {t3 - t2:.1f} s, generate {t4 - t3:.1f} s for {new} new tokens ({(t4 - t3) / max(new, 1) * 1000:.0f} ms per step)", flush=True)
        if a.max_sec and b == 1 and (time.time() - t0) / nd > a.max_sec:
            print(f"TOO SLOW: {(time.time() - t0) / nd:.1f} s per location in the first two batches (limit {a.max_sec}): stopping", flush=True); sys.exit(3)
print(f"done: {nd} locations in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
