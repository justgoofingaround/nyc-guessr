"""Builds colab_v12.ipynb: fine-tune a second backbone (CLIP-H DFN @378, 632M) with v11's fast recipe
(bottom blocks frozen, most epochs at 224 px, epochs fitted to a time budget). Its own batch-size search (PE-L's does not carry over).
Writes 3 submissions from saved members: the new fine-tune alone (diagnostic) and two ensembles with the PE-L fine-tunes.
usage: python scripts/build_colab_v12.py colab_v12.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr v12: fine-tune CLIP-H DFN (Colab A100)
Needs in `MyDrive/nycguessr/`: `nyc_data.tar`, `code/` (v11's `finetune_geo.py` or newer), `v9/full_frozen/`,
`v10/full_ft/m101.npz`, `v11/full_ft/m102.npz`.

Runtime → Change runtime type → **A100 GPU**. Run the cells in order:
1. setup (~5 min, first CLIP-H download ~2.5 GB) · 2. batch-size search + speed check + epoch plan (~15 min)
· 3. long fine-tune on all data + 3 submissions (BUDGET_H, default 4 h) · 4. check the files.

After a disconnect: re-run cell 1, then the cell that was running (plan in `v12/choices.json`, checkpoints on Drive every 2 epochs)."""))

c.append(nbf.v4.new_code_cell("""# 1. setup
from google.colab import drive; drive.mount('/content/drive')
import os, sys, shutil, time, subprocess, re, json
D = '/content/drive/MyDrive/nycguessr'; W = f'{D}/v12'
for f in ('geo_heads.py', 'geo_features.py', 'finetune_geo.py', 'scripts/predict_ens.py'):
    assert os.path.exists(f'{D}/code/{f}'), f'missing {D}/code/{f}: upload the code/ folder'
assert '--freeze_blocks' in open(f'{D}/code/finetune_geo.py').read(), 'code/finetune_geo.py is an old copy: upload the v11 one'
FT = {'m101': f'{D}/v10/full_ft/m101.npz', 'm102': f'{D}/v11/full_ft/m102.npz'}
for f in [f'{D}/v9/full_frozen', *FT.values()]: assert os.path.exists(f), f'missing {f}'
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U "timm>=1.0.30"
shutil.copytree(f'{D}/code', '/content/nyc-guessr', dirs_exist_ok=True)
t = time.time()
def data_complete():    # every image present, not just the CSVs (a partial or CSV-only extract once broke a run)
    if not os.path.exists('/content/data/train.csv'): return False
    return (len(os.listdir('/content/data/train')) if os.path.isdir('/content/data/train') else 0) >= 4 * 11864 and \\
           (len(os.listdir('/content/data/test')) if os.path.isdir('/content/data/test') else 0) >= 4 * 7908
if not data_complete():
    !tar -xf "{D}/nyc_data.tar" -C /content
assert data_complete(), 'images still missing after extracting nyc_data.tar'
print(f'data ready {time.time() - t:.0f}s')
os.makedirs(W, exist_ok=True); os.makedirs('/content/logs', exist_ok=True)
os.environ.update(DATA_DIR='/content/data', HF_HOME='/content/hf', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # names only (merge)
import torch

BACKBONE = 'clip_h_dfn'      # ViT-H/14 @378, 32 blocks
FREEZE_BLOCKS = 12           # of 32 (v11 froze 8 of PE-L's 24: same idea, bottom ~third)
LOW_RES, LOW_FRAC = 224, 0.7 # first 70% of epochs at 224 px (257 tokens vs 730 at 378)
BUDGET_H = 4.0               # training hours; epochs are fitted to it
GPU_CAP_GB = 70              # batch search keeps peak training memory under this (A100 80 GB)
EVAL_LOCS = 96
RECIPE = ['--lr', '1e-4']    # v10/v11's recipe B
BASE = ['--backbone', BACKBONE, '--freeze_blocks', str(FREEZE_BLOCKS), '--eval_locs', str(EVAL_LOCS),
        '--io_threads', str(max(16, 2 * os.cpu_count())), *RECIPE]
ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
CHOICES = f'{W}/choices.json'
def load_choices(): return json.load(open(CHOICES)) if os.path.exists(CHOICES) else {}
def save_choice(**kw): ch = load_choices(); ch.update(kw); json.dump(ch, open(CHOICES, 'w'), indent=1); return ch

def follow(pr, log, pattern=r'^(\\[|epoch|  ep \\d+ step \\d*00/|saved|resumed|already|all done|Traceback|\\w*Error|OOM)'):
    seen = 0
    while True:
        lines = open(log).read().splitlines()
        for l in lines[seen:]:
            if re.search(pattern, l): print(l, flush=True)
        seen = len(lines)
        if pr.poll() is not None: break
        time.sleep(20)
    if pr.returncode: print(open(log).read()[-3000:]); raise RuntimeError(f'fine-tune failed, see {log}')

def merge(dir_, extra=()):
    r = subprocess.run(['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, '--merge_dir', dir_, *extra],
                       cwd='/content/nyc-guessr', capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout

def link_dir(path, files):
    shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
    for f in files: os.symlink(f, os.path.join(path, os.path.basename(f)))
    return path
npz = lambda d: sorted(f'{d}/{f}' for f in os.listdir(d) if re.fullmatch(r'm\\d+\\.npz', f))
print('setup done; saved plan:', load_choices())"""))

c.append(nbf.v4.new_code_cell("""# 2. batch-size search at full resolution (largest first; peak must stay under GPU_CAP_GB), for grad_ckpt on and off,
#    keep the faster; then time the 224 px phase and fit the epochs to BUDGET_H.
total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
def smoke(ckpt, locs, extra=()):
    r = subprocess.run(['python', '-u', 'finetune_geo.py', *BASE, '--locs', str(locs), '--grad_ckpt', str(ckpt), '--smoke', '12',
                        '--ckpt_dir', '/content/smoke_ckpt', *extra], cwd='/content/nyc-guessr', env=ENV, capture_output=True, text=True)
    out = r.stdout + r.stderr; line = next((l for l in out.splitlines() if l.startswith(('smoke:', 'OOM:'))), out[-1500:])
    print(f'{"224 px" if extra else "378 px"}, grad_ckpt {ckpt}, LOCS {locs:>3}: {line}', flush=True)
    if r.returncode == 3: return None
    if r.returncode: raise RuntimeError('speed test failed (not memory), send this to Claude: ' + out[-3000:])
    if float(re.search(r'peak GPU ([0-9.]+) GB', line).group(1)) > min(GPU_CAP_GB, total_gb - 6): return None
    return float(re.search(r'-> ([0-9.]+) img/s', line).group(1)), float(re.search(r'epoch ~([0-9.]+) min', line).group(1)) * 11864 / 9491
ch = load_choices()
if 'epochs' not in ch:
    found = {}
    for ckpt, sizes in ((1, (160, 128, 96, 80, 64, 48)), (0, (64, 48, 40, 32, 24))):
        for locs in sizes:
            r = smoke(ckpt, locs)
            if r: found[ckpt] = (locs, *r); break
    assert found, 'nothing fits: send this output to Claude'
    best = 1 if 1 in found else 0
    if 0 in found and 1 in found and found[0][1] > 1.15 * found[1][1] and found[0][0] >= 32: best = 0
    locs, _, t_high = found[best]
    t_low = smoke(best, locs, ['--low_res', str(LOW_RES)])[1]
    cost = lambda E: round(LOW_FRAC * E) * t_low + (E - round(LOW_FRAC * E)) * t_high
    E = max([e for e in range(6, 41) if cost(e) <= BUDGET_H * 60] or [6])
    ch = save_choice(grad_ckpt=best, locs=locs, epochs=E, t_low=t_low, t_high=t_high, est_min=cost(E))
print(f"==> grad_ckpt {ch['grad_ckpt']}, LOCS {ch['locs']}: {ch['epochs']} epochs ({round(LOW_FRAC * ch['epochs'])} at {LOW_RES} px at "
      f"~{ch['t_low']:.1f} min, the rest at 378 px at ~{ch['t_high']:.1f} min) = ~{ch['est_min'] / 60:.1f} h of training")"""))

c.append(nbf.v4.new_code_cell("""# 3. the long fine-tune on all training data, then 3 submissions from saved members (nothing else is recomputed):
#    v12_ft  = v9's 12 frozen + CLIP-H fine-tune x3                       (diagnostic: is the new fine-tune good on its own?)
#    v12_2ft = v9's 12 frozen + v11 PE-L x2 + CLIP-H x2                   (best PE-L + the new backbone)
#    v12_3ft = v9's 12 frozen + v10 PE-L x2 + v11 PE-L x2 + CLIP-H x2     (all three)
ch = load_choices(); assert 'epochs' in ch, 'run cell 2 first'
E = ch['epochs']; new = f'{W}/full_ft/m103.npz'; log = '/content/logs/ft_full.log'
argv = ['python', '-u', 'finetune_geo.py', *BASE, '--locs', str(ch['locs']), '--grad_ckpt', str(ch['grad_ckpt']),
        '--low_res', str(LOW_RES), '--low_res_frac', str(LOW_FRAC), '--epochs', str(E), '--fold', '-1', '--out', new, '--ckpt_dir', f'{W}/ckpt']
follow(subprocess.Popen(argv, cwd='/content/nyc-guessr', env=ENV, stdout=open(log, 'a'), stderr=subprocess.STDOUT), log)
frozen12 = npz(f'{D}/v9/full_frozen'); assert len(frozen12) == 12, frozen12
tag = f'cliph_f{FREEZE_BLOCKS}_{E}ep'
for name, files, wts in (('v12_ft', frozen12 + [new], ['m103=3']),
                         ('v12_2ft', frozen12 + [FT['m102'], new], ['m102=2', 'm103=2']),
                         ('v12_3ft', frozen12 + [FT['m101'], FT['m102'], new], ['m101=2', 'm102=2', 'm103=2'])):
    print(merge(link_dir(f'/content/sub_{name}', files), ['--weights', *wts, '--out', f'submission_{name}_{tag}', '--out_dir', f'{D}/submissions']))"""))

c.append(nbf.v4.new_code_cell("""# 4. check the 3 newest submissions on Drive before uploading to Kaggle (works on its own, even after a runtime restart)
import os, glob, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/nycguessr'
for f in sorted(glob.glob(f'{D}/submissions/*.csv'), key=os.path.getmtime)[-3:]:
    s = pd.read_csv(f)
    print(os.path.basename(f), s.shape, 'ids ok:', set(s.sample_id) == set(range(7908)), s.borough.value_counts(normalize=True).round(3).to_dict())"""))

nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
