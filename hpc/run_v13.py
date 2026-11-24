"""v13 on NYU HPC: one more PE-L fine-tune with v11's exact recipe but a new seed (m104), then ONE submission:
v9's 12 frozen + m101 + m102 + m104, each fine-tune at weight W.
Resumable: re-running (or a Slurm requeue after preemption) continues from the last checkpoint; a finished m104 is never redone.
  python run_v13.py                      # train (if needed) + write the CSV
  MERGE_ONLY=1 WEIGHT=4 python run_v13.py   # just another CSV at a different weight (m104 must exist)
env: ROOT (default /scratch/$USER/nycg), SEED (1), WEIGHT (3), EPOCHS (18, as v11)"""
import os, re, sys, json, subprocess, glob, shutil, time
import torch

ROOT = os.environ.get('ROOT', f"/scratch/{os.environ['USER']}/nycg")
SEED, W, EPOCHS = int(os.environ.get('SEED', 1)), os.environ.get('WEIGHT', '3'), int(os.environ.get('EPOCHS', 18))
# OUT / MEMBER / TAG let two runs share a node (one per GPU) without touching each other's files
CODE, B, OUT = f'{ROOT}/code', f'{ROOT}/bundle', os.environ.get('OUT', f'{ROOT}/v13')
MEMBER, TAG = os.environ.get('MEMBER', 'm104'), os.environ.get('TAG', '')
NEW = f'{OUT}/{MEMBER}.npz'
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{ROOT}/submissions', exist_ok=True)
ENV = dict(os.environ, DATA_DIR=f'{ROOT}/data', HF_HOME=f'{ROOT}/hf', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
NCPU = len(os.sched_getaffinity(0))
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # names only (merge)

def need(p):
    if not os.path.exists(p): sys.exit(f'missing {p}: run setup_nycg.sh first')
for p in (f'{ROOT}/data/train.csv', f'{B}/v9/full_frozen', f'{B}/v10/full_ft/m101.npz', f'{B}/v11/full_ft/m102.npz', f'{CODE}/finetune_geo.py'): need(p)

# v11's recipe exactly (LB 0.83638 old scale / 0.67925 new as v11_2ft): PE-L, lr 1e-4, freeze 8, 70% of 18 epochs at 224 px
c10 = json.load(open(f'{B}/v10/choices.json')) if os.path.exists(f'{B}/v10/choices.json') else {}
# recipe overrides, read when the job STARTS (so a queued job picks up a fix): {OUT}/recipe.json e.g. {"lr": 5e-5, "low_res": 0}
RC = json.load(open(f'{OUT}/recipe.json')) if os.path.exists(f'{OUT}/recipe.json') else {}
LR, LOW, EPOCHS = str(RC.get('lr', 1e-4)), int(RC.get('low_res', 224)), int(RC.get('epochs', EPOCHS))
BACKBONE, FREEZE = RC.get('backbone', 'pe_l'), str(RC.get('freeze_blocks', 8))
print(f'recipe: {BACKBONE} freeze {FREEZE}, lr {LR}, low_res {LOW or "off"}, {EPOCHS} epochs' + (f' (from {OUT}/recipe.json)' if RC else ' (default)'), flush=True)
BASE = ['--backbone', BACKBONE, '--freeze_blocks', FREEZE, '--eval_locs', '128', '--io_threads', str(max(16, 2 * NCPU)),
        '--lr', LR, '--seed', str(SEED)]

def ft(*extra, capture=False):
    return subprocess.run(['python', '-u', 'finetune_geo.py', *BASE, *extra], cwd=CODE, env=ENV, capture_output=capture, text=True)

if not os.environ.get('MERGE_ONLY') and not os.path.exists(NEW):
    CH = f'{OUT}/choices.json'
    ch = json.load(open(CH)) if os.path.exists(CH) else {}
    if 'locs' not in ch:
        # this GPU may not be Colab's 80 GB A100: keep v11's batch (from v10) if it fits, else the largest that does
        total = torch.cuda.get_device_properties(0).total_memory / 2**30; cap = min(70, total - 6)
        print(f'GPU {torch.cuda.get_device_name(0)} {total:.0f} GB, cap {cap:.0f} GB, {NCPU} CPUs', flush=True)
        v11 = (c10.get('grad_ckpt', 1), c10.get('locs', 64))
        for ck, locs in [v11] + [(1, l) for l in (64, 48, 40, 32, 24) if (1, l) != v11]:
            r = ft('--locs', str(locs), '--grad_ckpt', str(ck), '--smoke', '12', '--ckpt_dir', f'{ROOT}/smoke_ckpt', capture=True)
            out = r.stdout + r.stderr; line = next((l for l in out.splitlines() if l.startswith(('smoke:', 'OOM:'))), out[-1500:])
            print(f'grad_ckpt {ck} LOCS {locs}: {line}', flush=True)
            if r.returncode not in (0, 3): sys.exit('speed check failed (not memory):\n' + out[-3000:])
            if r.returncode == 0 and float(re.search(r'peak GPU ([0-9.]+) GB', line).group(1)) <= cap:
                ch = {'locs': locs, 'grad_ckpt': ck}; json.dump(ch, open(CH, 'w')); break
        else: sys.exit('nothing fits on this GPU')
    print(f"==> seed {SEED}, LOCS {ch['locs']}, grad_ckpt {ch['grad_ckpt']}, {EPOCHS} epochs (70% at 224 px)", flush=True)
    t = time.time()
    r = ft('--locs', str(ch['locs']), '--grad_ckpt', str(ch['grad_ckpt']), *(['--low_res', str(LOW), '--low_res_frac', '0.7'] if LOW else []),
           '--epochs', str(EPOCHS), '--fold', '-1', '--out', NEW, '--ckpt_dir', f'{OUT}/ckpt')
    if r.returncode: sys.exit(f'fine-tune failed (code {r.returncode})')
    print(f'fine-tune done in {(time.time() - t) / 3600:.1f} h', flush=True)

need(NEW)
d = f'{OUT}/merge_x{W}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
frozen12 = sorted(f for f in glob.glob(f'{B}/v9/full_frozen/*.npz') if re.fullmatch(r'm\d+\.npz', os.path.basename(f))); assert len(frozen12) == 12, frozen12
for f in frozen12 + [f'{B}/v10/full_ft/m101.npz', f'{B}/v11/full_ft/m102.npz', NEW]: os.symlink(f, os.path.join(d, os.path.basename(f)))
name = f"submission_{os.environ.get('NAME_PREFIX', 'v13')}{TAG}_3ft_x{W}_s{SEED}"
r = subprocess.run(['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, '--merge_dir', d,
                    '--weights', f'm101={W}', f'm102={W}', f'{MEMBER}={W}', '--out', name, '--out_dir', f'{ROOT}/submissions'],
                   cwd=CODE, env=ENV, capture_output=True, text=True)
if r.returncode: sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
import pandas as pd
s = pd.read_csv(f'{ROOT}/submissions/{name}.csv')
print('wrote', f'{ROOT}/submissions/{name}.csv', s.shape, 'ids ok:', set(s.sample_id) == set(range(7908)),
      s.borough.value_counts(normalize=True).round(3).to_dict(), flush=True)
