#!/bin/bash
# Fold-0 test: heads trained on the tokens of fine-tuned backbones (hpc/queue/e0_ft_*.task), then both GPUs run $ROOT/queue/*.task; ends when the queue is empty. No successor.
#SBATCH --job-name=t1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/t1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( ( export GPU=0; source $ROOT/code/hpc/queue/e0_ft_pel.task ); echo "[t1 gpu0] fold-0 fine-tuned-token heads done $(date +%H:%M)"; drain 0 ) & P0=$!
( ( export GPU=1; source $ROOT/code/hpc/queue/e0_ft_dv3.task ); echo "[t1 gpu1] fold-0 fine-tuned-token heads done $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
