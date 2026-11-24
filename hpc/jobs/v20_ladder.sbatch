#!/bin/bash
# Recipe ladder on CV fold 0 (PE-L at 336 px, 6 epochs, freeze 4): what makes one fine-tune strong?
# Reference runs e1 (lr 1e-4, batch 64) and e2 (same, no contrastive loss) run on another node.
#   GPU 0: lr 3e-5, then lr 1e-5         GPU 1: lr 1e-4 with batch 96, then lr 5e-5 with layer decay 0.9
# Each run prints "CV fold 0 [...]: cells+kNN ... | cells only ... | kNN only ..." in $ROOT/runs/<name>/run_1.log
#SBATCH --job-name=v20_ladder
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v20_ladder.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
B='"backbone": "pe_l", "freeze_blocks": 4, "epochs": 6, "fold": 0, "seed": 1'
( chain 0 l_lr3e5 m911 "{$B, \"lr\": 3e-5, \"locs\": [64, 48]}"; chain 0 l_lr1e5 m912 "{$B, \"lr\": 1e-5, \"locs\": [64, 48]}" ) & P0=$!
( chain 1 l_b96 m913 "{$B, \"lr\": 1e-4, \"locs\": [96, 80, 64]}"; chain 1 l_ld9 m914 "{$B, \"lr\": 5e-5, \"layer_decay\": 0.9, \"locs\": [64, 48]}" ) & P1=$!
wait $P0 $P1
job_end
