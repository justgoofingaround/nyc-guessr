import sys, nbformat as nbf
c = []
c.append(nbf.v4.new_markdown_cell("""# NYCGuessr: extract giant-backbone grid features on a Colab A100
1. Upload **`nyc_data.tar`** and the latest **`geo_features.py`** to Google Drive folder **`MyDrive/nycguessr/`**.
2. Runtime → Change runtime type → **A100 GPU**. Set `MODELS` in the third cell, then run all cells.
   Finished files already on Drive are skipped, so after a disconnect just re-run.
3. Download each **`<model>_train.npy`** and **`<model>_test.npy`** from `MyDrive/nycguessr/` into
   `D:\\Computer Vision\\Kaggle Competition 4\\features\\` on the laptop."""))
c.append(nbf.v4.new_code_cell("""from google.colab import drive; drive.mount('/content/drive')
import os, sys, shutil, time
D = '/content/drive/MyDrive/nycguessr'
assert os.path.exists(f'{D}/nyc_data.tar') and os.path.exists(f'{D}/geo_features.py'), os.listdir(D)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U "timm>=1.0.30"
t = time.time()
!tar -xf "{D}/nyc_data.tar" -C /content
print(f'untar {time.time() - t:.0f}s', len(os.listdir('/content/data/train')), len(os.listdir('/content/data/test')))
shutil.copy(f'{D}/geo_features.py', '/content/geo_features.py')"""))
c.append(nbf.v4.new_code_cell("""MODELS = ['pe_g_grid8']     # models to extract, in order (each ~1 h on an A100)
REDUCE = {'pe_g_grid8': 512}  # big grids: standardise + PCA to this many dims on Colab, save as <model>p_<split>.npy
os.environ.update(DATA_DIR='/content/data', FEAT_DIR='/content/features', HF_HOME='/content/hf')
sys.path.insert(0, '/content'); import geo_features as gf
import numpy as np, torch

def reduce_model(m, k):
    '''same standardise + unwhitened PCA as geo_heads.load_to_gpu, fit on train, applied to train and test.'''
    A = np.load(gf.feature_path(m, 'train'), mmap_mode='r')
    S = torch.tensor(np.asarray(A[::7]).reshape(-1, A.shape[-1]).astype(np.float32), device='cuda')
    mu, sd = S.mean(0), S.std(0) + 1e-6; Z = (S - mu) / sd
    W = torch.linalg.svd(Z[torch.randperm(len(Z), device='cuda')[:40000]], full_matrices=False)[2][:k].T; del S, Z
    for split in ('train', 'test'):
        A = np.load(gf.feature_path(m, split), mmap_mode='r')
        out = np.lib.format.open_memmap(f'/content/features/{m}p_{split}.npy', mode='w+', dtype=np.float16, shape=A.shape[:-1] + (k,))
        for i in range(0, len(A), 500):
            out[i:i + 500] = (((torch.tensor(np.asarray(A[i:i + 500]), device='cuda').float() - mu) / sd) @ W).half().cpu().numpy()
        out.flush(); del out
        shutil.copy(f'/content/features/{m}p_{split}.npy', D); print('copied to Drive:', f'{m}p_{split}.npy')

for m in MODELS:
    names = [f'{m}p' if m in REDUCE else m]
    if all(os.path.exists(f'{D}/{names[0]}_{s}.npy') for s in ('train', 'test')): print('already on Drive:', names[0]); continue
    for split in ('train', 'test'):
        gf.extract(m, split, batch_views=64)
        if m not in REDUCE: shutil.copy(gf.feature_path(m, split), D); print('copied to Drive:', m, split)
    if m in REDUCE: reduce_model(m, REDUCE[m])"""))
c.append(nbf.v4.new_code_cell("""for m in MODELS:
    for split in ('train', 'test'):
        name = f'{m}p' if m in REDUCE else m
        a = np.load(f'{D}/{name}_{split}.npy', mmap_mode='r'); s = np.asarray(a[::500], dtype=np.float32)
        print(name, split, a.shape, a.dtype, 'nan', np.isnan(s).any(), 'absmax', np.abs(s).max())"""))
nb = nbf.v4.new_notebook(cells=c); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
