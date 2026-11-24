#!/bin/bash
# Self-training fine-tunes, round 6, LONG schedules: full data + test photos labelled by the mix r6 (s7c members + round-5 heads + round-3 fine-tunes: pseudo/test_r6_f75.npz).
# Fold 0 (scripts/ft_family.py): six heads + ONE 11-epoch PE-L fine-tune x3 = 1.739 km, with a 4-epoch one 1.809, heads alone 1.859. One run per GPU, ~12.0-12.4 h each (66-70 min per epoch with the pseudo rows).
#SBATCH --job-name=k1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/k1.sbatch
MAX_GEN=1
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_pel448_e11_ps6 m261 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "epochs": 11, "locs": [48, 40, 32], "fold": -1, "seed": 6, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r6_f75.npz"}'; drain 0 ) & P0=$!
( chain 1 p_dv2_518_e10_ps6 m262 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "dinov2_l", "size": 518, "lr": 1e-05, "layer_decay": 1.0, "epochs": 10, "locs": [32, 24], "fold": -1, "seed": 6, "pseudo": "/scratch/ay3140/nycg/pseudo/test_r6_f75.npz"}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
