#!/bin/bash
# Gentle fine-tuning after the frozen-feature head, fold 0, PE-L 336 px, 2 epochs, validation every 100 steps: g_c (GPU 0), g_d (GPU 1)
#SBATCH --job-name=v23b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v23b.sbatch
MAX_GEN=1
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 g_c m952 '{"backbone": "pe_l", "freeze_blocks": 4, "lp_epochs": 40, "seed": 1, "epochs": 2, "locs_fixed": 64, "fold": 0, "eval_every": 1, "eval_steps": 100, "lr": 5e-05, "lr_head": 2e-05}' ) & P0=$!
( chain 1 g_d m953 '{"backbone": "pe_l", "freeze_blocks": 4, "lp_epochs": 40, "seed": 1, "epochs": 2, "locs_fixed": 64, "fold": 0, "eval_every": 1, "eval_steps": 100, "lr": 1e-05, "lr_head": 0.0001}' ) & P1=$!
wait $P0 $P1
job_end
