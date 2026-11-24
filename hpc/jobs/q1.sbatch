#!/bin/bash
# Full-data fine-tunes with the recipes validated on fold 0 (4 epochs): PE-L@448 (GPU 0), DINOv2-L@518 (GPU 1)
#SBATCH --job-name=q1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/q1.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_pel448_e4 m201 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "epochs": 4, "locs": [48, 40, 32], "fold": -1, "seed": 1}'; drain 0 ) & P0=$!
( chain 1 p_dv2_518_e4 m202 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "epochs": 4, "locs": [32, 24], "fold": -1, "seed": 1}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
