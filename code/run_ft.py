"""One fine-tune -> member npz -> submission CSVs (all data) or a CV score (one fold), on NYU HPC.
One process per GPU; e.g. OUT=$NYCG_ROOT/runs/<run> MEMBER=m241 python code/run_ft.py  (with <run>/recipe.json).

env: NYCG_ROOT (default /content/drive/MyDrive/nycguessr), OUT (run directory), MEMBER (file name m<digits>), TAG (label used in CSV names)
{OUT}/recipe.json, all keys optional:
  backbone (pe_l | dinov2_l | dinov3_l | clip_h_dfn ...), size (input px; default the backbone's), freeze_blocks (4),
  lr (1e-4), lr_head, layer_decay, epochs (10), fold (-1 = all data; 0..4 = CV fold), seed (1), cells (1024),
  locs (batch sizes to try, largest first; default [64, 48, 40, 32, 24]), low_res + low_res_frac, drop_path, tta,
  mix (default 1: also write the old-ensemble mix CSV)
Resumable: finetune_geo.py checkpoints every epoch; the batch size found by the memory search is cached in choices.json.
"""
import os, re, sys, json, subprocess, glob, shutil, time
import torch

ROOT = os.environ.get("NYCG_ROOT", "/content/drive/MyDrive/nycguessr")
OUT, MEMBER = os.environ["OUT"], os.environ.get("MEMBER", "m200")
TAG = os.environ.get("TAG", os.path.basename(OUT))
assert re.fullmatch(r"m\d+", MEMBER), MEMBER
CODE, B, NEW = os.path.dirname(os.path.abspath(__file__)), f"{ROOT}/bundle", f"{OUT}/{MEMBER}.npz"
RC = json.load(open(f"{OUT}/recipe.json"))
BACKBONE, SIZE, FREEZE = RC.get("backbone", "pe_l"), int(RC.get("size", 0)), int(RC.get("freeze_blocks", 4))
LR, EPOCHS, FOLD, SEED = float(RC.get("lr", 1e-4)), int(RC.get("epochs", 10)), int(RC.get("fold", -1)), int(RC.get("seed", 1))
LOW = int(RC.get("low_res", 0))
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{ROOT}/submissions", exist_ok=True)
ENV = dict(os.environ, DATA_DIR=f"{ROOT}/data", HF_HOME=f"{ROOT}/hf", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
# No expandable_segments: every corrupted run on these nodes had PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (with
# nvjpeg decoding); the runs without it stayed clean. Keep both off here.
for _k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"): ENV.pop(_k, None)
NCPU = len(os.sched_getaffinity(0))
print(f"[{TAG}] {MEMBER}: {json.dumps(RC)} | fold {'all data' if FOLD < 0 else FOLD}", flush=True)

eval_locs = max(16, int(128 * (336 / (SIZE or 336)) ** 2) // 8 * 8)
BASE = ["--backbone", BACKBONE, "--freeze_blocks", str(FREEZE), "--eval_locs", str(eval_locs), "--io_threads", "12",
        "--lr", repr(LR), "--seed", str(SEED), "--cells", str(RC.get("cells", 1024)), "--ckpt_every", "1"]
if SIZE: BASE += ["--size", str(SIZE)]
for key in ("layer_decay", "lr_head", "drop_path", "tta", "wd", "w_con", "lp_epochs", "eval_every", "eval_steps", "warmup", "grid", "head_depth", "tta_zooms", "lp_aug", "pseudo"):
    if key in RC: BASE += [f"--{key}", str(RC[key])]

def ft(*extra, capture=False):
    return subprocess.run([sys.executable, "-u", "finetune_geo.py", *BASE, *extra], cwd=CODE, env=ENV, capture_output=capture, text=True)

if not os.path.exists(NEW):
    CH = f"{OUT}/choices.json"
    ch = json.load(open(CH)) if os.path.exists(CH) else {}
    if "locs_fixed" in RC: ch = {"locs": int(RC["locs_fixed"])}       # no memory search (needed for epochs = 0: frozen-feature member only)
    if "locs" not in ch:      # the largest batch that leaves 6 GB of this GPU free
        total = torch.cuda.get_device_properties(0).total_memory / 2**30; cap = total - 6
        print(f"GPU {torch.cuda.get_device_name(0)} {total:.0f} GB, cap {cap:.0f} GB, {NCPU} CPUs, torch {torch.__version__}", flush=True)
        for locs in RC.get("locs", [64, 48, 40, 32, 24]):
            r = ft("--locs", str(locs), "--smoke", "12", "--epochs", str(EPOCHS), "--ckpt_dir", f"{OUT}/smoke_ckpt", capture=True)
            out = r.stdout + r.stderr; line = next((l for l in out.splitlines() if l.startswith(("smoke:", "OOM:"))), out[-1500:])
            print(f"LOCS {locs}: {line}", flush=True)
            if r.returncode not in (0, 3): sys.exit("speed check failed (not memory):\n" + out[-3000:])
            if r.returncode == 0 and float(re.search(r"peak GPU ([0-9.]+) GB", line).group(1)) <= cap:
                ch = {"locs": locs}; json.dump(ch, open(CH, "w")); break
        else: sys.exit("nothing fits on this GPU")
    print(f"==> LOCS {ch['locs']}, {EPOCHS} epochs" + (f" ({LOW} px for the first {RC.get('low_res_frac', 0.7):.0%})" if LOW else ""), flush=True)
    t = time.time()
    r = ft("--locs", str(ch["locs"]), "--epochs", str(EPOCHS), "--fold", str(FOLD), "--out", NEW, "--ckpt_dir", f"{OUT}/ckpt",
           *(["--low_res", str(LOW), "--low_res_frac", str(RC.get("low_res_frac", 0.7))] if LOW else []))
    if r.returncode: sys.exit(r.returncode if r.returncode < 128 else 1)
    print(f"fine-tune done in {(time.time() - t) / 3600:.1f} h (this run; resumed runs count only their last part)", flush=True)
if not os.path.exists(NEW): sys.exit(f"missing {NEW}")

FROZEN_NAMES = ["streetclip_grid", "dinov2_l_grid", "dinov3_l_grid", "pe_l_grid", "pe_g_grid", "clip_h_dfn_grid"]   # names only (merge mode)
def merge(files, name, weights=(), cv=False):
    d = f"{OUT}/merge_{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in files: os.symlink(f, os.path.join(d, os.path.basename(f)))
    r = subprocess.run([sys.executable, "-u", "predict_ens.py", "--models", *FROZEN_NAMES, "--merge_dir", d, *(["--cv"] if cv else []),
                        *(["--weights", *weights] if weights else []), "--out", name, "--out_dir", f"{ROOT}/submissions"],
                       cwd=CODE, env=ENV, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    for l in r.stdout.splitlines():
        if l.startswith(("members", "  checks")): print(l.replace("  checks ok; ", ""), flush=True)

if os.environ.get("DEBUG_ROWS"): print("debug run: no merge", flush=True)
elif FOLD >= 0: merge([NEW], f"cv_{TAG}", cv=True)        # prints "members 1 | ensemble of 1: score / km / F1"
else:
    merge([NEW], f"sub_{TAG}_single")
    old = sorted(f for f in glob.glob(f"{B}/v9/full_frozen/*.npz") if re.fullmatch(r"m\d+\.npz", os.path.basename(f)))
    old += [f"{B}/v10/full_ft/m101.npz", f"{B}/v11/full_ft/m102.npz"]
    if RC.get("mix", 1) and len(old) == 14 and all(os.path.exists(f) for f in old):
        # the previous best ensemble (12 frozen x1, m101 x3, m102 x3 = 18) and the new member at the same total weight
        merge(old + [NEW], f"sub_{TAG}_mix50", weights=["m101=3", "m102=3", f"{MEMBER}=18"])
print("run_ft done", flush=True)
