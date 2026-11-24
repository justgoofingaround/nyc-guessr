#!/bin/bash
# One-time setup on NYU Cloud Bursting, from an OOD shell. Safe to re-run (each step skips itself when done).
# Needs: the course env from setup_cv_env.sh (overlay + /ext3/envs/torch), and in /scratch/$USER/nycg/ the 3 uploads:
#   hpc_code.tar  (from the Mac)  ·  nyc_data.tar and hpc_bundle.tar (from Drive; or set DATA_ID / BUNDLE_ID to
#   Drive file ids shared as "anyone with the link" and this script downloads them)
# Run on a compute node (CPU is enough):
#   srun --account=cs_gy_6643-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty \
#        bash -c 'tar -xf /scratch/$USER/nycg/hpc_code.tar -C /scratch/$USER/nycg && bash /scratch/$USER/nycg/code/hpc/setup_nycg.sh'
set -euo pipefail
ROOT=/scratch/$USER/nycg; mkdir -p "$ROOT"/{logs,pylib,hf,submissions}; cd "$ROOT"
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
[ -f "$OVERLAY" ] || { echo "no course env at $OVERLAY: run setup_cv_env.sh first"; exit 1; }

gdl() {   # Drive file shared "anyone with the link" -> local file (direct URL; gdown chokes on big files)
  [ -f "$2" ] || curl -L --fail -C - -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
}
[ -n "${DATA_ID:-}" ] && gdl "$DATA_ID" nyc_data.tar
[ -n "${BUNDLE_ID:-}" ] && gdl "$BUNDLE_ID" hpc_bundle.tar
for f in nyc_data.tar hpc_bundle.tar; do [ -f "$f" ] || { echo "missing $ROOT/$f: upload it (see hpc/README.md)"; exit 1; }; done

n=$(ls data/train 2>/dev/null | wc -l || true)
if [ ! -f data/train.csv ] || [ "$n" -lt 47456 ]; then echo "extracting images..."; tar -xf nyc_data.tar; fi
echo "train images: $(ls data/train | wc -l) (need 47456), test: $(ls data/test | wc -l) (need 31632)"
[ -d bundle/v9/full_frozen ] || { mkdir -p bundle; tar -xf hpc_bundle.tar -C bundle; }
ls bundle/v9/full_frozen | wc -l | xargs echo "frozen members (need 12):"; ls bundle/v10/full_ft bundle/v11/full_ft

export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
singularity exec --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c "
  set -e; source /ext3/env.sh; conda activate /ext3/envs/torch; export PYTHONPATH=$ROOT/pylib HF_HOME=$ROOT/hf
  python -c 'import timm' 2>/dev/null && python -c 'import timm,sys; from packaging.version import Version as V; sys.exit(V(timm.__version__) < V(\"1.0.30\"))' || \
    pip install -q --target $ROOT/pylib --no-deps 'timm>=1.0.30'
  python -c 'import sklearn' 2>/dev/null || pip install -q --target $ROOT/pylib scikit-learn
  python -c \"import timm, torch, sklearn; print('timm', timm.__version__, 'torch', torch.__version__)
m = timm.create_model('vit_pe_core_large_patch14_336.fb', pretrained=True, num_classes=0); print('PE-L weights cached')\""
echo "setup done. Next:  sbatch $ROOT/code/hpc/v13.sbatch"
