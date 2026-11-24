#!/bin/bash
# Why did v13 go NaN on the cluster? Three short PE-L runs (150 steps each, v13 settings: freeze 8, LOCS 64, grad_ckpt 1, seed 1):
#   A = v13 as-is (224 px phase, lr 1e-4)   B = 336 px only, lr 1e-4   C = 224 px, lr 5e-5
# finetune_geo.py's NaN guard prints the first non-finite step and the smoke line reports how many steps were non-finite.
# Submit:  sbatch /scratch/$USER/nycg/code/hpc/diag_nan.sbatch      Log: /scratch/$USER/nycg/logs/diag_<jobid>.out
#SBATCH --job-name=nycg_diag
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/nycg/logs/diag_%j.out

ROOT=/scratch/$USER/nycg
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c "
  source /ext3/env.sh; conda activate /ext3/envs/torch
  export PYTHONPATH=$ROOT/pylib DATA_DIR=$ROOT/data HF_HOME=$ROOT/hf PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  cd $ROOT/code
  python -c 'import torch, timm; print(\"torch\", torch.__version__, \"timm\", timm.__version__)'
  BASE='--backbone pe_l --freeze_blocks 8 --eval_locs 64 --io_threads 24 --seed 1 --locs 64 --grad_ckpt 1 --smoke 150 --ckpt_dir $ROOT/diag_ckpt'
  run() { echo; echo \"=== \$1\"; shift; python -u finetune_geo.py \$BASE \"\$@\" 2>&1 | grep -E '^(smoke|OOM|ABORT|  WARNING|\[|Traceback|\w*Error)'; echo \"exit \${PIPESTATUS[0]}\"; }
  run 'A: v13 as-is (224 px, lr 1e-4)'  --lr 1e-4 --low_res 224 --low_res_frac 0.7 --epochs 18
  run 'B: 336 px only, lr 1e-4'         --lr 1e-4 --epochs 18
  run 'C: 224 px, lr 5e-5'              --lr 5e-5 --low_res 224 --low_res_frac 0.7 --epochs 18
"
