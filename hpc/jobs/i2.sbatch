#!/bin/bash
# Self-training fine-tunes (full data + pseudo-labelled test photos from pseudo/test_r3_f75.npz): one run per GPU 0 and GPU 1
#SBATCH --job-name=i2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/i2.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_dv2_518_e4_ps3 m242 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "epochs": 4, "fold": -1, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "locs": [32, 24], "seed": 2, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r3_f75.npz"}'; drain 0 ) & P0=$!
( chain 1 p_pel448_e4_ps3 m244 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "epochs": 4, "fold": -1, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "locs": [48, 40, 32], "seed": 3, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r3_f75.npz"}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
