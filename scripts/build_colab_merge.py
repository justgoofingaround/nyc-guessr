"""Builds colab_merge.ipynb: new submissions from members already on Drive (no training; any Colab runtime, ~5 min).
Edit VARIANTS in cell 1 to add mixes. Member files keep unique names: v9 fine-tune m100, v10 m101, v11 m102 (v12 will add m103).
usage: python scripts/build_colab_merge.py colab_merge.ipynb"""
import sys, nbformat as nbf

c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr: merge saved members into submissions (no training)
Any runtime works (GPU is faster). Needs in `MyDrive/nycguessr/`: `nyc_data.tar` (only its 2 CSVs are extracted), `code/`,
`v9/full_frozen/`, and the fine-tuned members (`v9/full_ft/m100.npz`, `v10/full_ft/m101.npz`, `v11/full_ft/m102.npz`).
Run cell 1, then cell 2. Each variant becomes one CSV in `MyDrive/nycguessr/submissions/`; existing files are not redone."""))

c.append(nbf.v4.new_code_cell("""# 1. setup + the mixes to write (weights are relative to each frozen member = 1)
from google.colab import drive; drive.mount('/content/drive')
import os, shutil, subprocess, re, time
D = '/content/drive/MyDrive/nycguessr'
shutil.copytree(f'{D}/code', '/content/nyc-guessr', dirs_exist_ok=True)
if not os.path.exists('/content/merge_data/data/train.csv'):   # own folder: a CSV-only extract must never look like the full data
    os.makedirs('/content/merge_data', exist_ok=True)
    !tar -xf "{D}/nyc_data.tar" -C /content/merge_data --wildcards '*.csv'
assert os.path.exists('/content/merge_data/data/train.csv') and os.path.exists('/content/merge_data/data/sample_submission.csv')
os.environ.update(DATA_DIR='/content/merge_data/data', PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
FT = {'m100': f'{D}/v9/full_ft/m100.npz', 'm101': f'{D}/v10/full_ft/m101.npz', 'm102': f'{D}/v11/full_ft/m102.npz',
      'm103': f'{D}/v12/full_ft/m103.npz'}      # m103 exists only after v12
FROZEN12 = sorted(f'{D}/v9/full_frozen/{f}' for f in os.listdir(f'{D}/v9/full_frozen') if re.fullmatch(r'm\\d+\\.npz', f))
assert len(FROZEN12) == 12, FROZEN12
VARIANTS = {                                   # name -> {fine-tuned member: weight}
    'merge_3ft_x2':       {'m100': 2, 'm101': 2, 'm102': 2},     # all three PE-L fine-tunes
    'merge_v10v11_x3':    {'m101': 3, 'm102': 3},                # best two, more fine-tune weight
    'merge_v10v11_x1.5':  {'m101': 1.5, 'm102': 1.5},            # best two, less fine-tune weight
    'merge_v10v11_x4':    {'m101': 4, 'm102': 4},                # LB rose x2 0.83638 -> x3 0.83821: keep going
    'merge_v10v11_x6':    {'m101': 6, 'm102': 6},
}
for name, w in VARIANTS.items():
    missing = [m for m in w if not os.path.exists(FT[m])]
    print(f'{name:20s}', w, f'MISSING {missing}' if missing else 'ok')"""))

c.append(nbf.v4.new_code_cell("""# 2. write the CSVs (one merge each, ~1 min on CPU)
FROZEN = ['streetclip_grid', 'dinov2_l_grid', 'dinov3_l_grid', 'pe_l_grid', 'pe_g_grid', 'clip_h_dfn_grid']   # names only
for name, w in VARIANTS.items():
    out = f'{D}/submissions/submission_{name}.csv'
    if os.path.exists(out): print('already written:', out); continue
    if any(not os.path.exists(FT[m]) for m in w): print('skipped (member missing):', name); continue
    d = f'/content/merge_{name}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in FROZEN12 + [FT[m] for m in w]: os.symlink(f, os.path.join(d, os.path.basename(f)))
    t = time.time()
    r = subprocess.run(['python', '-u', 'scripts/predict_ens.py', '--models', *FROZEN, '--merge_dir', d, '--weights',
                        *[f'{m}={v}' for m, v in w.items()], '--out', f'submission_{name}', '--out_dir', f'{D}/submissions'],
                       cwd='/content/nyc-guessr', capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    print(f'[{time.time() - t:.0f}s]', [l for l in r.stdout.splitlines() if 'wrote' in l or 'merging' in l], flush=True)"""))

nb = nbf.v4.new_notebook(cells=c)
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
