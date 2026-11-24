#!/bin/bash
# Fold-0 recipe test for the PE-L fine-tune (hpc/queue/a0_pel_lr*.task): 4 epochs at backbone lr 3e-5 (uniform) and at 6e-5 with layer decay 0.9, against the twins at 1e-5 (4 and 11 epochs).
# What counts now is the quality of the fine-tuned TOKENS for heads (fold 0: heads on fine-tuned tokens are 8-14% better than on pretrained tokens). Then both GPUs run $ROOT/queue/*.task. No successor.
#SBATCH --job-name=l1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=03:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/l1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( ( export GPU=0; source $ROOT/code/hpc/queue/a0_pel_lr3.task ); echo "[l1 gpu0] lr 3e-5 done $(date +%H:%M)"; drain 0 ) & P0=$!
( ( export GPU=1; source $ROOT/code/hpc/queue/a0_pel_lr6.task ); echo "[l1 gpu1] lr 6e-5 ld 0.9 done $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
