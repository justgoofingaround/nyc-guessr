"""Builds colab_v8.ipynb: the v8 head ensemble on a Colab A100.  usage: python scripts/build_colab_v8.py colab_v8.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr v8: head ensemble on a Colab A100
Needs in Google Drive `MyDrive/nycguessr/`: `nyc_data.tar`, the `*_grid_{train,test}.npy` files already there, and a `code/` folder
with `geo_features.py`, `geo_heads.py`, `scripts/predict_ens.py` (upload the local `colab_upload/code` folder).

Runtime → Change runtime type → **A100 GPU**. Run cells 1-3, read cell 3's output, set `WINNER` in cell 4, run 4-5.
Training runs as several worker processes at once (sized from free GPU memory and CPU cores) so the A100 stays busy.
Feature files extracted here are saved back to Drive, so after a disconnect just re-run from cell 1: finished work is skipped."""))

c.append(nbf.v4.new_code_cell("""# 1. setup: Drive, code, images + csvs, existing features copied to local disk (faster than reading from Drive)
from google.colab import drive; drive.mount('/content/drive')
import os, sys, shutil, time
D = '/content/drive/MyDrive/nycguessr'
assert os.path.exists(f'{D}/code/geo_heads.py') and os.path.exists(f'{D}/code/scripts/predict_ens.py'), 'upload the code/ folder to MyDrive/nycguessr/'
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U "timm>=1.0.30"
shutil.copytree(f'{D}/code', '/content/nyc-guessr', dirs_exist_ok=True)
t = time.time()
if not os.path.exists('/content/data/train.csv'):
    !tar -xf "{D}/nyc_data.tar" -C /content
print(f'data ready {time.time() - t:.0f}s:', len(os.listdir('/content/data/train')), 'train imgs,', len(os.listdir('/content/data/test')), 'test imgs')
os.makedirs('/content/features', exist_ok=True)
os.environ.update(DATA_DIR='/content/data', FEAT_DIR='/content/features', HF_HOME='/content/hf', PYTHONUNBUFFERED='1')
sys.path.insert(0, '/content/nyc-guessr'); import geo_features as gf

V6 = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid']
CANDIDATES = {'v6': V6, 'v6+dfn': V6 + ['clip_h_dfn_grid'], 'v6+dinov2g': V6 + ['dinov2_g_grid']}
NEEDED = sorted({m for ms in CANDIDATES.values() for m in ms})
t = time.time()
for m in NEEDED:
    for s in ('train', 'test'):
        f = f'{m}_{s}.npy'
        if os.path.exists(f'{D}/{f}') and not os.path.exists(f'/content/features/{f}'): shutil.copy(f'{D}/{f}', '/content/features/')
print(f'copied features from Drive {time.time() - t:.0f}s:', sorted(os.listdir('/content/features')))

import subprocess, torch
CPUS = os.cpu_count()
MAX_PARALLEL = None   # None = as many as GPU memory and CPUs allow; set e.g. 2 if per-member times get much slower
def run_parallel(jobs, gb_per_job, log_dir):
    '''jobs: list of (name, argv). Runs as many at once as GPU memory (with 4 GB headroom) and CPU cores allow.'''
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    width = max(1, min(len(jobs), int((free_gb - 4) // gb_per_job), CPUS // 2, MAX_PARALLEL or len(jobs)))
    print(f'{len(jobs)} jobs, {width} at a time ({free_gb:.0f} GB GPU free, ~{gb_per_job:.0f} GB each, {CPUS} CPUs)', flush=True)
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, CPUS // width)))
    queue, running, failed, t0 = list(jobs), [], [], time.time()
    while queue or running:
        while queue and len(running) < width:
            name, argv = queue.pop(0)
            running.append((name, subprocess.Popen(argv, cwd='/content/nyc-guessr', env=env, stdout=open(f'{log_dir}/{name}.log', 'w'), stderr=subprocess.STDOUT)))
        time.sleep(10)
        for name, pr in [r for r in running if r[1].poll() is not None]:
            running.remove((name, pr)); ok = pr.returncode == 0
            print(f'  [{time.time() - t0:5.0f}s] {name} {"done" if ok else "FAILED (see " + log_dir + "/" + name + ".log)"}', flush=True)
            if not ok: failed.append(name)
    if failed:
        for name in failed: print(f'----- {name}.log'); print(open(f'{log_dir}/{name}.log').read()[-3000:])
        raise RuntimeError(f'{len(failed)} jobs failed: {failed}')

def ens_args(models, *extra):
    return ['python', '-u', 'scripts/predict_ens.py', '--models', *models, *map(str, extra)]
GB_PER_MODEL = {'train': 0.9, 'both': 1.5}   # PCA-512 grid features held on the GPU per backbone (train only / train+test)"""))

c.append(nbf.v4.new_code_cell("""# 2. extract the backbones that are not on Drive yet (about 5-15 min each on an A100), saving each file back to Drive
missing = [(m, s) for m in NEEDED for s in ('train', 'test') if not os.path.exists(gf.feature_path(m, s))]
print('to extract:', missing or 'nothing')
for m, s in missing:
    t = time.time(); gf.extract(m, s, batch_views=256)
    shutil.copy(gf.feature_path(m, s), D); print(f'{m} {s}: {time.time() - t:.0f}s, saved to Drive', flush=True)"""))

c.append(nbf.v4.new_code_cell("""# 3. CV on fold 0, 6 members per candidate, all candidates' members training at once.
# Compare the LAST line of each ('ensemble of 6'): score / mean km / borough F1. +-0.005 single-member deltas are seed noise.
CV_MEMBERS, PER_JOB = 6, 2
jobs = [(f'{name}_m{i}', ens_args(ms, '--cv', '--save_dir', f'/content/cv/{name}', '--members', *range(i, i + PER_JOB)))
        for name, ms in CANDIDATES.items() for i in range(0, CV_MEMBERS, PER_JOB)]
run_parallel(jobs, gb_per_job=2.5 + GB_PER_MODEL['train'] * max(map(len, CANDIDATES.values())), log_dir='/content/logs/cv')
for name, ms in CANDIDATES.items():
    print('=====', name, flush=True)
    !cd /content/nyc-guessr && python -u scripts/predict_ens.py --cv --models {' '.join(ms)} --merge_dir /content/cv/{name} 2>&1 | grep -E "^members|Error|error" """))

c.append(nbf.v4.new_code_cell("""# 4. full run on all of train: 12 members split across parallel workers, then one merge writes the submission to Drive
WINNER = 'v6+dfn'   # <- set to the best candidate from cell 3
FULL_MEMBERS, PER_JOB = 12, 2
OUT = 'submission_v8_' + WINNER.replace('+', '_') + f'_{FULL_MEMBERS}m'
ms = CANDIDATES[WINNER]; save = f'/content/full/{WINNER}'
jobs = [(f'full_m{i}', ens_args(ms, '--save_dir', save, '--members', *range(i, i + PER_JOB))) for i in range(0, FULL_MEMBERS, PER_JOB)]
run_parallel(jobs, gb_per_job=2.5 + GB_PER_MODEL['both'] * len(ms), log_dir='/content/logs/full')
!cd /content/nyc-guessr && python -u scripts/predict_ens.py --models {' '.join(ms)} --merge_dir {save} --out {OUT} --out_dir "{D}/submissions" 2>&1 | grep -E "merging|checks|Error|error" """))

c.append(nbf.v4.new_code_cell("""# 5. check the newest submission on Drive before uploading it to Kaggle (works on its own, even after a runtime restart)
import os, glob, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/nycguessr'
files = sorted(glob.glob(f'{D}/submissions/*.csv'), key=os.path.getmtime)
assert files, f'no submission CSV in {D}/submissions: cell 4 did not finish, re-run cells 1 and 4'
f = files[-1]; s = pd.read_csv(f)
print(os.path.basename(f), s.shape, list(s.columns), 'ids ok:', set(s.sample_id) == set(range(7908)))
print(s.borough.value_counts(normalize=True).round(3).to_dict())
print(s[['latitude', 'longitude']].describe().loc[['min', 'max']])"""))

nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
