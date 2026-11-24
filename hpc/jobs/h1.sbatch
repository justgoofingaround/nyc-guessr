#!/bin/bash
# Self-training round 1, fine-tunes (PE-L@448, 8x8 head): fold-0 twin of x_pel448_g8 with pseudo-labelled fold-0 queries (GPU 0), full data + pseudo-labelled test photos (GPU 1)
#SBATCH --job-name=h1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=05:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/h1.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 x_pel448_g8_ps m974 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "grid": 8, "seed": 1, "epochs": 4, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "locs": [48, 40, 32], "lp_aug": 2, "fold": 0, "eval_every": 1, "pseudo": "/scratch/ay3140/nycg/pseudo/ps_f0_r1_f50.npz"}'; drain 0 ) & P0=$!
( chain 1 p_pel448_g8_ps m231 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "grid": 8, "seed": 1, "epochs": 4, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "locs": [48, 40, 32], "lp_aug": 2, "fold": -1, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r1.npz"}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
