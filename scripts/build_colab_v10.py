"""Builds colab_v10.ipynb: one A100 session, one job at a time.
speed test -> frozen PE-L bar -> short recipe tests (fold 0) -> one long full-data fine-tune of the best recipe -> 2 submissions.
Reuses v9's saved members (Drive nycguessr/v9/: cv_frozen, cv_ft, full_frozen, full_ft); nothing from v9 is recomputed.
usage: python scripts/build_colab_v10.py colab_v10.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr v10: a faster, longer fine-tune (Colab A100, one job at a time)
Needs in `MyDrive/nycguessr/`: `nyc_data.tar`, the v8 `*_grid_{train,test}.npy` features, the `v9/` folder from the v9 run,
and the updated `code/` folder (`finetune_geo.py` changed for v10).

Runtime → Change runtime type → **A100 GPU**. Run the cells in order; each one waits for the previous step:
1. setup · 2. speed test (~15 min) · 3. frozen PE-L bar (~2 min) · 4. short recipe tests (~1.5-2 h, send the table to Claude)
· 5. long fine-tune on all data + 2 submissions (~4-5 h) · 6. check the file.

Choices made by cells 2 and 4 are saved to `MyDrive/nycguessr/v10/choices.json`, so after a disconnect you only re-run
cell 1 and then the cell that was running. Finished work is skipped and the fine-tune resumes from its checkpoint."""))

c.append(nbf.v4.new_code_cell("""# 1. setup
import os, sys, shutil, time, subprocess, re, json
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # v8/v9
from google.colab import drive; drive.mount('/content/drive'); D = '/content/drive/MyDrive/nycguessr'
W = f'{D}/v10'; V9 = f'{D}/v9'
for f in ('geo_heads.py', 'geo_features.py', 'finetune_geo.py', 'scripts/predict_ens.py'):
    assert os.path.exists(f'{D}/code/{f}'), f'missing {D}/code/{f}: upload the code/ folder'
assert '--grad_ckpt' in open(f'{D}/code/finetune_geo.py').read(), 'code/finetune_geo.py is the old v9 copy: upload the new one'
for d in ('cv_frozen', 'cv_ft', 'full_frozen', 'full_ft'): assert os.path.isdir(f'{V9}/{d}'), f'missing {V9}/{d}'
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U "timm>=1.0.30"
shutil.copytree(f'{D}/code', '/content/nyc-guessr', dirs_exist_ok=True)
t = time.time()
if not os.path.exists('/content/data/train.csv'):
    !tar -xf "{D}/nyc_data.tar" -C /content
print(f'data ready {time.time() - t:.0f}s')
os.makedirs('/content/features', exist_ok=True); os.makedirs(W, exist_ok=True); os.makedirs('/content/logs', exist_ok=True)
os.environ.update(DATA_DIR='/content/data', FEAT_DIR='/content/features', HF_HOME='/content/hf', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
t = time.time()
for m in FROZEN:
    for s in ('train', 'test'):
        f = f'{m}_{s}.npy'; assert os.path.exists(f'{D}/{f}'), f'missing {f} on Drive'
        if not os.path.exists(f'/content/features/{f}'): shutil.copy(f'{D}/{f}', '/content/features/')
print(f'features copied {time.time() - t:.0f}s')
import torch
BACKBONE = 'pe_l'
GPU_CAP_GB = 70        # training may use up to this much of the A100's 80 GB; the rest is headroom for evaluation passes
EVAL_LOCS = 128        # locations per forward pass when embedding (512 images; no gradients, so it is cheap)
VARIANTS = {                                   # recipe tests for cell 4 (v9 used A)
    'A_v9':         [],                                        # backbone lr 3e-5, layer decay 0.8, head lr 1e-3
    'B_lr1e-4':     ['--lr', '1e-4'],
    'C_lr1e-4_ld09': ['--lr', '1e-4', '--layer_decay', '0.9'],
}
CHOICES = f'{W}/choices.json'
def load_choices(): return json.load(open(CHOICES)) if os.path.exists(CHOICES) else {}
def save_choice(**kw): ch = load_choices(); ch.update(kw); json.dump(ch, open(CHOICES, 'w'), indent=1); return ch

def start_finetune(fold, out, log, extra, epochs, ckpt_dir):
    ch = load_choices()
    argv = ['python', '-u', 'finetune_geo.py', '--backbone', BACKBONE, '--locs', str(ch['locs']), '--grad_ckpt', str(ch['grad_ckpt']),
            '--epochs', str(epochs), '--fold', str(fold), '--out', out, '--ckpt_dir', ckpt_dir, '--eval_every', '100',
            '--eval_locs', str(EVAL_LOCS), '--io_threads', str(max(16, 2 * os.cpu_count())), *extra]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return subprocess.Popen(argv, cwd='/content/nyc-guessr', env=env, stdout=open(log, 'a'), stderr=subprocess.STDOUT)

def follow(pr, log, pattern=r'^(\\[|epoch|  ep \\d+ step \\d*00/|saved|resumed|already|all done|Traceback|\\w*Error)'):
    '''print the fine-tune's progress lines as they appear, until it exits.'''
    seen = 0
    while True:
        lines = open(log).read().splitlines()
        for l in lines[seen:]:
            if re.search(pattern, l): print(l, flush=True)
        seen = len(lines)
        if pr.poll() is not None: break
        time.sleep(20)
    if pr.returncode: print(open(log).read()[-3000:]); raise RuntimeError(f'fine-tune failed, see {log}')

def merge(dir_, cv, extra=()):
    argv = ['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, '--merge_dir', dir_, *(['--cv'] if cv else []), *extra]
    r = subprocess.run(argv, cwd='/content/nyc-guessr', capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout

def link_dir(path, files):
    '''a folder of symlinks, so one merge can combine members saved in different places.'''
    shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
    for f in files: os.symlink(f, os.path.join(path, os.path.basename(f)))
    return path

def cv_line(out):    # 'ensemble of 7: 0.7981 / 2.162 km / F1 0.927' -> (text, score)
    t = [l for l in out.splitlines() if l.startswith('members')][-1].split('|', 1)[1].strip()
    return t, float(re.search(r':\\s*([0-9.]+)', t).group(1))
npz = lambda d: sorted(f'{d}/{f}' for f in os.listdir(d) if re.fullmatch(r'm\\d+\\.npz', f))
print('setup done; saved choices:', load_choices())"""))

c.append(nbf.v4.new_code_cell("""# 2. speed test: for each setting, the largest batch whose peak memory stays under GPU_CAP_GB (70 of 80 GB), timed over 10 steps.
#    grad_ckpt 1 = recompute activations (big batch, slower per image); 0 = keep them (small batch, faster per image).
#    The time split shows where each step goes: high 'data wait' means the GPU is starved for images.
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
def smoke(ckpt, locs):
    r = subprocess.run(['python', '-u', 'finetune_geo.py', '--backbone', BACKBONE, '--locs', str(locs), '--grad_ckpt', str(ckpt),
                        '--smoke', '12', '--ckpt_dir', '/content/smoke_ckpt'], cwd='/content/nyc-guessr', env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    line = next((l for l in out.splitlines() if l.startswith(('smoke:', 'OOM:'))), out[-1500:])
    print(f'grad_ckpt {ckpt}, LOCS {locs:>2}: {line}', flush=True)
    if r.returncode == 3: return None
    if r.returncode: raise RuntimeError('speed test failed (not memory), log tail: ' + out[-3000:])
    if float(re.search(r'peak GPU ([0-9.]+) GB', line).group(1)) > min(GPU_CAP_GB, total_gb - 6): return None   # too big: try smaller
    return float(re.search(r'-> ([0-9.]+) img/s', line).group(1)), float(re.search(r'epoch ~([0-9.]+) min', line).group(1))
found = {}
for ckpt, sizes in ((1, (224, 192, 160, 128, 96, 64, 48)), (0, (112, 96, 80, 64, 48, 40, 32, 24))):   # largest first
    for locs in sizes:
        r = smoke(ckpt, locs)
        if r: found[ckpt] = (locs, *r); break
assert found, 'nothing fits: send this output to Claude'
best = 1 if 1 in found else 0
if 0 in found and 1 in found and found[0][1] > 1.15 * found[1][1] and found[0][0] >= 32: best = 0   # small batches weaken the contrastive loss
locs, ips, ep_min = found[best]
ch = save_choice(grad_ckpt=best, locs=locs, img_s=ips, epoch_min_fold0=ep_min)
print(f'==> grad_ckpt {best}, LOCS {locs} ({4 * locs} images/step): {ips:.0f} img/s, ~{ep_min:.1f} min per CV epoch (v9 ran at ~74 img/s, 17.2 min). Saved to {CHOICES}')"""))

c.append(nbf.v4.new_code_cell("""# 3. the bar the fine-tune has to beat: one frozen-feature member on PE-L features alone (fold 0), next to v9's fine-tune alone.
d = f'{W}/cv_pel_frozen'
r = subprocess.run(['python', '-u', 'scripts/predict_ens.py', '--models', 'pe_l_grid', '--cv', '--save_dir', d, '--members', '0'],
                   cwd='/content/nyc-guessr', capture_output=True, text=True)
if r.returncode: raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
pel, s1 = cv_line(merge(d, True)); ft9, s2 = cv_line(merge(link_dir('/content/cmb_ft9', [f'{V9}/cv_ft/m100.npz']), True))
print('frozen PE-L features, 1 member :', pel); print('v9 fine-tuned PE-L alone      :', ft9)
save_choice(bar_frozen_pel=s1, v9_ft_alone=s2)"""))

c.append(nbf.v4.new_code_cell("""# 4. short recipe tests on fold 0: each variant trains SHORT_EPOCHS (a complete short schedule), then is scored alone and
#    added at x3 to v9's 6 frozen CV members. Send the table to Claude. A short test favours fast learners; it is a ranking, not a final score.
SHORT_EPOCHS = 2
frozen_cv = npz(f'{V9}/cv_frozen')
base, s0 = cv_line(merge(f'{V9}/cv_frozen', True))
rows = [('frozen v9, 6 members', base, s0)]
for name, extra in VARIANTS.items():
    out = f'{W}/short/{name}/m100.npz'
    if not os.path.exists(out):
        print(f'--- {name} {extra}', flush=True)
        follow(start_finetune(0, out, f'/content/logs/short_{name}.log', extra, SHORT_EPOCHS, f'{W}/ckpt_short/{name}'), f'/content/logs/short_{name}.log')
    alone, sa = cv_line(merge(link_dir('/content/cmb_s', [out]), True))
    combo, sc = cv_line(merge(link_dir('/content/cmb_c', frozen_cv + [out]), True, ['--weights', 'm100=3']))
    rows.append((name, alone, sc)); print(f'{name:14s} alone: {alone} | frozen + x3: {combo}', flush=True)
best = max(VARIANTS, key=lambda n: next(r[2] for r in rows if r[0] == n))
save_choice(short=[(n, a, s) for n, a, s in rows], best_variant=best)
print(f'==> best recipe: {best} (saved; cell 5 uses it unless you set VARIANT by hand)')"""))

c.append(nbf.v4.new_code_cell("""# 5. one long fine-tune of the best recipe on ALL training data (no CV run), then 2 submissions built from v9's saved members:
#    v10_ft  = 12 frozen + new fine-tune x3            (replaces v9's fine-tune)
#    v10_2ft = 12 frozen + v9 fine-tune x2 + new x2    (both fine-tunes; total fine-tune weight 4, near the CV optimum of x3)
ch = load_choices(); assert 'best_variant' in ch and 'locs' in ch, 'run cells 2 and 4 first'
VARIANT = ch['best_variant']                    # or e.g. 'B_lr1e-4'
BUDGET_H = 4.5                                  # training hours you are willing to wait; epochs are fitted to it (8-20)
if 'long_epochs' not in ch:                     # fixed once, so a resumed run keeps the same schedule
    full_ep_min = ch['epoch_min_fold0'] * 11864 / 9491
    ch = save_choice(long_epochs=max(8, min(20, int(BUDGET_H * 60 / full_ep_min))), long_variant=VARIANT)
E, VARIANT = ch['long_epochs'], ch['long_variant']
print(f'{VARIANT} {VARIANTS[VARIANT]}: {E} epochs on all data, ~{E * ch["epoch_min_fold0"] * 11864 / 9491 / 60:.1f} h', flush=True)
new = f'{W}/full_ft/m101.npz'
follow(start_finetune(-1, new, '/content/logs/ft_full.log', VARIANTS[VARIANT], E, f'{W}/ckpt'), '/content/logs/ft_full.log')
frozen12 = npz(f'{V9}/full_frozen'); assert len(frozen12) == 12, frozen12
for name, files, wts in (('v10_ft', frozen12 + [new], ['m101=3']),
                         ('v10_2ft', frozen12 + [f'{V9}/full_ft/m100.npz', new], ['m100=2', 'm101=2'])):
    print(merge(link_dir(f'/content/sub_{name}', files), False, ['--weights', *wts, '--out', f'submission_{name}_{VARIANT}_{E}ep', '--out_dir', f'{D}/submissions']))"""))

c.append(nbf.v4.new_code_cell("""# 6. check the 2 newest submissions on Drive before uploading to Kaggle (works on its own, even after a runtime restart)
import os, glob, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/nycguessr'
for f in sorted(glob.glob(f'{D}/submissions/*.csv'), key=os.path.getmtime)[-2:]:
    s = pd.read_csv(f)
    print(os.path.basename(f), s.shape, 'ids ok:', set(s.sample_id) == set(range(7908)), s.borough.value_counts(normalize=True).round(3).to_dict())"""))

nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
