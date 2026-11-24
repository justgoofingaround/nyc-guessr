# v13 on NYU Cloud Bursting (one CSV per run)

v13 is one more PE-L fine-tune with v11's recipe and a new seed (m104). It is merged with v9's 12 frozen members plus m101, m102 and m104, each fine-tune at weight 3 (the current best), and writes ONE CSV:
`/scratch/$USER/nycg/submissions/submission_v13_3ft_x3_s1.csv`.

## 1. Colab, once (any runtime, ~2 min): pack what the merge needs into one file on Drive
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/nycguessr
!tar -cf hpc_bundle.tar v9/full_frozen v10/full_ft/m101.npz v10/choices.json v11/full_ft/m102.npz && ls -la hpc_bundle.tar
```

## 2. Get 3 files into `/scratch/$USER/nycg/` on the cluster
- `hpc_code.tar`: from this folder on the Mac. Upload it with the OOD file browser (Files → /scratch/<netid>/nycg).
- `nyc_data.tar` and `hpc_bundle.tar` from Drive. Easiest: in Drive, share each one as "Anyone with the link", copy the id from the link (`/d/<ID>/`), and pass the ids to the setup command below as `DATA_ID=... BUNDLE_ID=...`. Or download them and upload them through OOD.

## 3. Setup, once (OOD → Clusters → shell; ~15 min)
```bash
mkdir -p /scratch/$USER/nycg
srun --account=cs_gy_6643-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty \
  bash -c 'tar -xf /scratch/$USER/nycg/hpc_code.tar -C /scratch/$USER/nycg && DATA_ID=<id> BUNDLE_ID=<id> bash /scratch/$USER/nycg/code/hpc/setup_nycg.sh'
```
This needs the course env (`setup_cv_env.sh`, i.e. overlay + `/ext3/envs/torch`) to exist already.

## 4. Run
```bash
sbatch /scratch/$USER/nycg/code/hpc/v13.sbatch           # ~3-4 h on an A100; it resumes by itself if preempted
squeue -u $USER
tail -f /scratch/$USER/nycg/logs/v13_<jobid>.out
```
Another weight later, without retraining (~5 min):
`sbatch --export=ALL,MERGE_ONLY=1,WEIGHT=4 --time=00:30:00 /scratch/$USER/nycg/code/hpc/v13.sbatch`
A different seed for a further member: `--export=ALL,SEED=2`. That also needs its own output name (ask Claude first: m104 is fixed).
