"""Builds colab_v11.ipynb: one long PE-L fine-tune, cheaper per epoch (bottom blocks frozen, most epochs at 224 px), so more
epochs fit the same time. No CV, no recipe tests: batch size / grad checkpointing / recipe come from v10's choices.json.
Merged with v9's 12 frozen members and v10's fine-tune (both already on Drive).
usage: python scripts/build_colab_v11.py colab_v11.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr v11: faster fine-tune, more epochs (Colab A100)
Needs in `MyDrive/nycguessr/`: `nyc_data.tar`, `v9/full_frozen/`, `v10/full_ft/m101.npz`, `v10/choices.json`, and the
updated `code/` folder (`finetune_geo.py` changed for v11).

Runtime → Change runtime type → **A100 GPU**. Run the cells in order:
1. setup (~3 min) · 2. speed check + epoch plan (~5 min) · 3. long fine-tune on all data + 2 submissions (BUDGET_H, default 3 h)
· 4. check the files.

After a disconnect: re-run cell 1, then the cell that was running. The plan is saved in `v11/choices.json` and the
fine-tune resumes from its checkpoint (saved to Drive every 2 epochs)."""))

c.append(nbf.v4.new_code_cell("""# 1. setup
from google.colab import drive; drive.mount('/content/drive')
import os, sys, shutil, time, subprocess, re, json
D = '/content/drive/MyDrive/nycguessr'; W = f'{D}/v11'; V9 = f'{D}/v9'; V10 = f'{D}/v10'
for f in ('geo_heads.py', 'geo_features.py', 'finetune_geo.py', 'scripts/predict_ens.py'):
    assert os.path.exists(f'{D}/code/{f}'), f'missing {D}/code/{f}: upload the code/ folder'
assert '--freeze_blocks' in open(f'{D}/code/finetune_geo.py').read(), 'code/finetune_geo.py is an old copy: upload the v11 one'
for f in (f'{V9}/full_frozen', f'{V10}/full_ft/m101.npz'): assert os.path.exists(f), f'missing {f}'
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
print(f'data ready {time.time() - t:.0f}s')   # no feature copy: v11 trains on images and merges saved members only
os.makedirs(W, exist_ok=True); os.makedirs('/content/logs', exist_ok=True)
os.environ.update(DATA_DIR='/content/data', HF_HOME='/content/hf', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # names only (merge)
import torch

BACKBONE = 'pe_l'
FREEZE_BLOCKS = 8        # of 24; with layer decay 0.8 these barely moved in v10 anyway
LOW_RES, LOW_FRAC = 224, 0.7   # first 70% of epochs at 224 px (~2.2x fewer tokens), the rest at full 336
BUDGET_H = 3.0           # training hours; the number of epochs is fitted to it (v10: 12 epochs in ~4.5 h)
EVAL_LOCS = 128
RECIPES = {'A_v9': [], 'B_lr1e-4': ['--lr', '1e-4'], 'C_lr1e-4_ld09': ['--lr', '1e-4', '--layer_decay', '0.9']}   # as in v10

c10 = json.load(open(f'{V10}/choices.json')) if os.path.exists(f'{V10}/choices.json') else {}
LOCS, GRAD_CKPT = c10.get('locs', 64), c10.get('grad_ckpt', 1)
RECIPE = c10.get('long_variant', 'B_lr1e-4')          # v10's winner (LB 0.83497)
print(f'from v10: LOCS {LOCS}, grad_ckpt {GRAD_CKPT}, recipe {RECIPE} {RECIPES[RECIPE]}' + ('' if c10 else '  (v10/choices.json not found: defaults)'))
COMMON = ['--backbone', BACKBONE, '--locs', str(LOCS), '--grad_ckpt', str(GRAD_CKPT), '--freeze_blocks', str(FREEZE_BLOCKS),
          '--eval_locs', str(EVAL_LOCS), '--io_threads', str(max(16, 2 * os.cpu_count())), *RECIPES[RECIPE]]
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

c.append(nbf.v4.new_code_cell("""# 2. speed check (10 timed steps at 224 px and at 336 px, both with the bottom blocks frozen), then fit the epochs to BUDGET_H.
ch = load_choices()
if 'epochs' not in ch:                          # fixed once, so a resumed run keeps the same schedule
    def smoke(extra):
        r = subprocess.run(['python', '-u', 'finetune_geo.py', *COMMON, '--smoke', '12', '--ckpt_dir', '/content/smoke_ckpt', *extra],
                           cwd='/content/nyc-guessr', env=ENV, capture_output=True, text=True)
        out = r.stdout + r.stderr; line = next((l for l in out.splitlines() if l.startswith(('smoke:', 'OOM:'))), out[-1500:])
        print(('224 px: ' if extra else '336 px: ') + line, flush=True)
        if r.returncode: raise RuntimeError('speed check failed (send this to Claude): ' + out[-3000:])
        return float(re.search(r'epoch ~([0-9.]+) min', line).group(1)) * 11864 / 9491   # smoke times a fold-0 epoch; full data is 25% bigger
    t_low, t_high = smoke(['--low_res', str(LOW_RES)]), smoke([])
    cost = lambda E: round(LOW_FRAC * E) * t_low + (E - round(LOW_FRAC * E)) * t_high
    E = max([e for e in range(6, 41) if cost(e) <= BUDGET_H * 60] or [6])
    ch = save_choice(epochs=E, t_low=t_low, t_high=t_high, est_min=cost(E))
    print(f'v10 at full res, nothing frozen: ~{c10.get("epoch_min_fold0", float("nan")) * 11864 / 9491:.1f} min/epoch on all data')
print(f"==> {ch['epochs']} epochs ({round(LOW_FRAC * ch['epochs'])} at {LOW_RES} px at ~{ch['t_low']:.1f} min, the rest at 336 px at "
      f"~{ch['t_high']:.1f} min) = ~{ch['est_min'] / 60:.1f} h of training")"""))

c.append(nbf.v4.new_code_cell("""# 3. the long fine-tune on all training data, then 2 submissions from saved members (nothing else is recomputed):
#    v11_ft  = v9's 12 frozen + new fine-tune x3            (replaces v10's fine-tune)
#    v11_2ft = v9's 12 frozen + v10 fine-tune x2 + new x2   (both fine-tunes)
ch = load_choices(); assert 'epochs' in ch, 'run cell 2 first'
E = ch['epochs']; new = f'{W}/full_ft/m102.npz'; log = '/content/logs/ft_full.log'
argv = ['python', '-u', 'finetune_geo.py', *COMMON, '--low_res', str(LOW_RES), '--low_res_frac', str(LOW_FRAC),
        '--epochs', str(E), '--fold', '-1', '--out', new, '--ckpt_dir', f'{W}/ckpt']
follow(subprocess.Popen(argv, cwd='/content/nyc-guessr', env=ENV, stdout=open(log, 'a'), stderr=subprocess.STDOUT), log)
frozen12 = npz(f'{V9}/full_frozen'); assert len(frozen12) == 12, frozen12
tag = f'{RECIPE}_f{FREEZE_BLOCKS}_{E}ep'
for name, files, wts in (('v11_ft', frozen12 + [new], ['m102=3']),
                         ('v11_2ft', frozen12 + [f'{V10}/full_ft/m101.npz', new], ['m101=2', 'm102=2'])):
    print(merge(link_dir(f'/content/sub_{name}', files), ['--weights', *wts, '--out', f'submission_{name}_{tag}', '--out_dir', f'{D}/submissions']))"""))

c.append(nbf.v4.new_code_cell("""# 4. check the 2 newest submissions on Drive before uploading to Kaggle (works on its own, even after a runtime restart)
import os, glob, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/nycguessr'
for f in sorted(glob.glob(f'{D}/submissions/*.csv'), key=os.path.getmtime)[-2:]:
    s = pd.read_csv(f)
    print(os.path.basename(f), s.shape, 'ids ok:', set(s.sample_id) == set(range(7908)), s.borough.value_counts(normalize=True).round(3).to_dict())"""))

nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
