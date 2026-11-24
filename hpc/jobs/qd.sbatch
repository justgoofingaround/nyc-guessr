#!/bin/bash
# Queue worker: both GPUs run $ROOT/queue/*.task in name order and the job ends when the queue is empty. No successor.
#SBATCH --job-name=qd
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/qd.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( drain 0 ) & P0=$!
( sleep 20; drain 1 ) & P1=$!
wait $P0 $P1
job_end
