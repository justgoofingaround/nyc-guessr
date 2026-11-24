"""Builds colab_v9.ipynb: fine-tuned backbone + frozen-feature ensemble on a Colab A100.
usage: python scripts/build_colab_v9.py colab_v9.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr v9: fine-tuned backbone + frozen ensemble (Colab A100)
Needs in `MyDrive/nycguessr/`: `nyc_data.tar`, the `*_grid_{train,test}.npy` features (all of v8's are there now), and the
`code/` folder (`geo_features.py`, `geo_heads.py`, `finetune_geo.py`, `scripts/predict_ens.py`).

Runtime → Change runtime type → **A100 GPU**. Run cells in order:
1. setup · 2. picks the largest batch that fits (a few minutes) · 3. CV: frozen v8 members (parallel), then the fine-tune on fold 0 (GPU to itself)
· 4. CV comparison table (send it to Claude) · 5. full run → submission · 6. check the file.

Everything is saved under `MyDrive/nycguessr/v9/` (members, fine-tune checkpoints every 2 epochs). After a disconnect,
re-run cell 1 and then the cell that was running: finished work is skipped and the fine-tune resumes from its checkpoint."""))

c.append(nbf.v4.new_code_cell("""# 1. setup
from google.colab import drive; drive.mount('/content/drive')
import os, sys, shutil, time, subprocess, re
D = '/content/drive/MyDrive/nycguessr'; W = f'{D}/v9'
for f in ('geo_heads.py', 'geo_features.py', 'finetune_geo.py', 'scripts/predict_ens.py'):
    assert os.path.exists(f'{D}/code/{f}'), f'missing {D}/code/{f}: upload the code/ folder'
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U "timm>=1.0.30"
shutil.copytree(f'{D}/code', '/content/nyc-guessr', dirs_exist_ok=True)
t = time.time()
if not os.path.exists('/content/data/train.csv'):
    !tar -xf "{D}/nyc_data.tar" -C /content
print(f'data ready {time.time() - t:.0f}s')
os.makedirs('/content/features', exist_ok=True)
os.environ.update(DATA_DIR='/content/data', FEAT_DIR='/content/features', HF_HOME='/content/hf', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # v8 (LB 0.82101)
t = time.time()
for m in FROZEN:
    for s in ('train', 'test'):
        f = f'{m}_{s}.npy'; assert os.path.exists(f'{D}/{f}'), f'missing {f} on Drive (run colab_v8 cell 2 first)'
        if not os.path.exists(f'/content/features/{f}'): shutil.copy(f'{D}/{f}', '/content/features/')
print(f'features copied {time.time() - t:.0f}s')

import torch
CPUS = os.cpu_count()
MAX_PARALLEL = None   # None = as many frozen workers as free GPU memory and CPUs allow; set e.g. 2 if they slow the fine-tune too much
def run_parallel(jobs, gb_per_job, log_dir):
    '''jobs: list of (name, argv). Runs as many at once as free GPU memory (4 GB headroom) and CPU cores allow.'''
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    while free_gb - 4 < gb_per_job:      # never squeeze a job in beside something that already fills the GPU
        print(f'waiting for GPU memory ({free_gb:.0f} GB free, need ~{gb_per_job + 4:.0f})', flush=True); time.sleep(60)
        free_gb = torch.cuda.mem_get_info()[0] / 2**30
    width = min(len(jobs), int((free_gb - 4) // gb_per_job), max(1, CPUS // 2 - 2), MAX_PARALLEL or len(jobs))
    print(f'{len(jobs)} frozen jobs, {width} at a time ({free_gb:.0f} GB GPU free, ~{gb_per_job:.0f} GB each, {CPUS} CPUs)', flush=True)
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, CPUS // (width + 2))))
    queue, running, failed, t0 = list(jobs), [], [], time.time()
    while queue or running:
        while queue and len(running) < width:
            name, argv = queue.pop(0)
            running.append((name, subprocess.Popen(argv, cwd='/content/nyc-guessr', env=env, stdout=open(f'{log_dir}/{name}.log', 'w'), stderr=subprocess.STDOUT)))
        time.sleep(10)
        for name, pr in [r for r in running if r[1].poll() is not None]:
            running.remove((name, pr)); ok = pr.returncode == 0
            print(f'  [{time.time() - t0:5.0f}s] {name} {"done" if ok else "FAILED"}', flush=True)
            if not ok: failed.append(name)
    for name in failed: print(f'----- {name}.log'); print(open(f'{log_dir}/{name}.log').read()[-3000:])
    if failed: raise RuntimeError(f'{len(failed)} jobs failed: {failed}')

def frozen_jobs(prefix, n_members, save_dir, cv, per_job=2):
    return [(f'{prefix}_m{i}', ['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, *(['--cv'] if cv else []),
             '--save_dir', save_dir, '--members', *map(str, range(i, min(i + per_job, n_members)))]) for i in range(0, n_members, per_job)]

def start_finetune(fold, out, log):
    os.makedirs('/content/logs', exist_ok=True)
    argv = ['python', '-u', 'finetune_geo.py', '--backbone', BACKBONE, '--locs', str(LOCS), '--epochs', str(EPOCHS),
            '--fold', str(fold), '--out', out, '--ckpt_dir', f'{W}/ckpt']
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    pr = subprocess.Popen(argv, cwd='/content/nyc-guessr', env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    return pr

def follow(pr, log, pattern=r'^(epoch|saved|resumed|already|all done|Traceback|\\w*Error)'):
    '''print the fine-tune's epoch lines as they appear, until it exits.'''
    seen = 0
    while True:
        lines = open(log).read().splitlines()
        for l in lines[seen:]:
            if re.search(pattern, l.strip()): print(l, flush=True)
        seen = len(lines)
        if pr.poll() is not None: break
        time.sleep(20)
    if pr.returncode: print(open(log).read()[-3000:]); raise RuntimeError(f'fine-tune failed, see {log}')

def merge(dir_, cv, extra=()):
    argv = ['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, '--merge_dir', dir_, *(['--cv'] if cv else []), *extra]
    return subprocess.run(argv, cwd='/content/nyc-guessr', capture_output=True, text=True).stdout

def link_dir(path, files):
    '''a folder of symlinks, so one merge can combine members saved in different places.'''
    shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
    for f in files: os.symlink(f, os.path.join(path, os.path.basename(f)))
    return path

BACKBONE, LOCS, EPOCHS = 'pe_l', 64, 10      # cell 2 replaces LOCS with the largest batch that fits"""))

c.append(nbf.v4.new_code_cell("""# 2. find the largest batch (LOCS locations = 4*LOCS images per step) that fits the GPU with ~3 GB headroom,
#    using 15-step speed/memory tests from large to small. Sets LOCS for cells 3 and 5; stops with an error if nothing fits.
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
for LOCS in (96, 80, 64, 48, 32):
    r = subprocess.run(['python', '-u', 'finetune_geo.py', '--backbone', BACKBONE, '--locs', str(LOCS), '--epochs', str(EPOCHS),
                        '--smoke', '15', '--ckpt_dir', '/content/smoke_ckpt'], cwd='/content/nyc-guessr', env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    line = next((l for l in out.splitlines() if l.startswith(('smoke:', 'OOM:'))), out[-1500:])
    print(f'LOCS {LOCS}: {line}', flush=True)
    if r.returncode == 3: continue                       # out of memory: try a smaller batch
    if r.returncode != 0: raise RuntimeError('speed test failed (not memory), log tail: ' + out[-3000:])
    peak = float(re.search(r'peak GPU ([0-9.]+) GB', line).group(1))
    if peak + 3 <= total_gb: break                       # fits with headroom for evaluation passes
else:
    raise RuntimeError('no batch size fits: send this output to Claude')
print(f'==> using LOCS = {LOCS} ({4 * LOCS} images per step, peak {peak:.1f} of {total_gb:.0f} GB)')"""))

c.append(nbf.v4.new_code_cell("""# 3. CV on fold 0: the 6 frozen v8 members first (parallel workers fill the GPU; members already on Drive are skipped),
#    then the fine-tune, which fills the GPU on its own. Epoch lines appear every few minutes; ~1-1.5 h in total.
run_parallel(frozen_jobs('cv', 6, f'{W}/cv_frozen', cv=True), 2.5 + 0.9 * len(FROZEN), '/content/logs/cv')
print('frozen members done; starting the fine-tune', flush=True)
follow(start_finetune(0, f'{W}/cv_ft/m100.npz', '/content/logs/ft_cv.log'), '/content/logs/ft_cv.log')"""))

c.append(nbf.v4.new_code_cell("""# 4. CV comparison (fold 0). Send this table to Claude. Score = 0.1*F1 + 0.9*(1 - km/10); higher is better.
frozen = sorted(f'{W}/cv_frozen/{f}' for f in os.listdir(f'{W}/cv_frozen') if f.endswith('.npz') and '.tmp' not in f)
ft_m = f'{W}/cv_ft/m100.npz'
last = lambda out: [l for l in out.splitlines() if l.startswith('members')][-1].split('|', 1)[1].strip()
print(f'frozen v8, {len(frozen)} members :', last(merge(f'{W}/cv_frozen', True)))
print('fine-tune alone          :', last(merge(link_dir('/content/cmb_ft', [ft_m]), True)))
combo = link_dir('/content/cmb', frozen + [ft_m])
for w in (1, 3, 6, 12):
    print(f'frozen + fine-tune x{w:<3}   :', last(merge(combo, True, ['--weights', f'm100={w}'])))"""))

c.append(nbf.v4.new_code_cell("""# 5. full run: fine-tune on all of train + 12 frozen members, merged with the fine-tune weight chosen from cell 4.
FT_WEIGHT = 3          # <- set from cell 4 (the x-weight with the best score); 0 = submit without the fine-tune
FULL_MEMBERS = 12
run_parallel(frozen_jobs('full', FULL_MEMBERS, f'{W}/full_frozen', cv=False), 2.5 + 1.5 * len(FROZEN), '/content/logs/full')
if FT_WEIGHT:
    print('frozen members done; starting the fine-tune', flush=True)
    follow(start_finetune(-1, f'{W}/full_ft/m100.npz', '/content/logs/ft_full.log'), '/content/logs/ft_full.log')
files = sorted(f'{W}/full_frozen/{f}' for f in os.listdir(f'{W}/full_frozen') if f.endswith('.npz') and '.tmp' not in f)
if FT_WEIGHT: files.append(f'{W}/full_ft/m100.npz')
OUT = f'submission_v9_ft{BACKBONE}_x{FT_WEIGHT}_{FULL_MEMBERS}m'
print(merge(link_dir('/content/full_cmb', files), False, ['--weights', f'm100={FT_WEIGHT}', '--out', OUT, '--out_dir', f'{D}/submissions']))"""))

c.append(nbf.v4.new_code_cell("""# 6. check the newest submission on Drive before uploading it to Kaggle (works on its own, even after a runtime restart)
import os, glob, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/nycguessr'
files = sorted(glob.glob(f'{D}/submissions/*.csv'), key=os.path.getmtime)
assert files, f'no submission CSV in {D}/submissions'
f = files[-1]; s = pd.read_csv(f)
print(os.path.basename(f), s.shape, list(s.columns), 'ids ok:', set(s.sample_id) == set(range(7908)))
print(s.borough.value_counts(normalize=True).round(3).to_dict())
print(s[['latitude', 'longitude']].describe().loc[['min', 'max']])"""))

nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
