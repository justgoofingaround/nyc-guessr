#!/bin/bash
# Self-training round 1, full-data fine-tunes with pseudo-labelled test photos: DINOv3-L@512 8x8 head (GPU 0), DINOv2-L@518 (GPU 1)
#SBATCH --job-name=h2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/h2.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_dv3_512_g8_ps m233 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "grid": 8, "seed": 1, "epochs": 4, "backbone": "dinov3_l", "size": 512, "lr": 3e-05, "layer_decay": 0.9, "locs": [48, 40, 32], "fold": -1, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r1.npz"}'; drain 0 ) & P0=$!
( chain 1 p_dv2_518_e4_ps m232 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "epochs": 4, "locs": [32, 24], "seed": 1, "fold": -1, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r1.npz"}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
