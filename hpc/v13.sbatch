#!/bin/bash
# v13: PE-L fine-tune (new seed) + one submission CSV. Submit:  sbatch /scratch/$USER/nycg/code/hpc/v13.sbatch
# Watch:  squeue -u $USER   ·   tail -f /scratch/$USER/nycg/logs/v13_<jobid>.out
# Other weight later, no retraining (~5 min):  sbatch --export=ALL,MERGE_ONLY=1,WEIGHT=4 --time=00:30:00 .../v13.sbatch
#SBATCH --job-name=nycg_v13
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/nycg/logs/v13_%j.out

ROOT=/scratch/$USER/nycg
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c "
  source /ext3/env.sh; conda activate /ext3/envs/torch
  export PYTHONPATH=$ROOT/pylib ROOT=$ROOT SEED=${SEED:-1} WEIGHT=${WEIGHT:-3} MERGE_ONLY=${MERGE_ONLY:-}
  python -u $ROOT/code/hpc/run_v13.py"
