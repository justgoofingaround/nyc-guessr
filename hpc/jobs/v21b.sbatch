#!/bin/bash
# LP-FT PE-L at 448 px: all data (GPU 0) + fold 0 (GPU 1)
#SBATCH --job-name=v21b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v21b.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 v21b_all m132 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "size": 448, "lr": 5e-05, "epochs": 5, "locs": [48, 40, 32], "fold": -1}' ) & P0=$!
( chain 1 v21b_f0 m133 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "size": 448, "lr": 5e-05, "epochs": 5, "locs": [48, 40, 32], "fold": 0, "eval_every": 1}' ) & P1=$!
wait $P0 $P1
job_end
