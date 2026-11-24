#!/bin/bash
# Longer schedule: DINOv2-L@518 10 epochs on all data (GPU 0); PE-L@448 11 epochs on fold 0 = validation twin of l1 (GPU 1)
#SBATCH --job-name=l2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=11:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/l2.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_dv2_518_e10 m212 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "epochs": 10, "locs": [32, 24], "fold": -1, "seed": 1}'; drain 0 ) & P0=$!
( chain 1 x_pel448_e11 m971 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "epochs": 11, "locs": [48, 40, 32], "fold": 0, "seed": 1, "eval_every": 1}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
