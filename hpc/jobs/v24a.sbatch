#!/bin/bash
# Whole-network fine-tuning at high resolution from the frozen-feature head, fold 0, validation every 100 steps: x_dv3_512_u1e5 (GPU 0), x_dv2_518_u1e5 (GPU 1)
#SBATCH --job-name=v24a
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v24a.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 x_dv3_512_u1e5 m960 '{"lp_epochs": 40, "seed": 1, "fold": 0, "eval_every": 1, "eval_steps": 100, "freeze_blocks": 0, "backbone": "dinov3_l", "size": 512, "lr": 1e-05, "layer_decay": 1.0, "lr_head": 2e-05, "epochs": 4, "locs": [48, 40, 32]}' ) & P0=$!
( chain 1 x_dv2_518_u1e5 m961 '{"lp_epochs": 40, "seed": 1, "fold": 0, "eval_every": 1, "eval_steps": 100, "freeze_blocks": 0, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "lr_head": 2e-05, "epochs": 4, "locs": [40, 32, 24]}' ) & P1=$!
wait $P0 $P1
job_end
