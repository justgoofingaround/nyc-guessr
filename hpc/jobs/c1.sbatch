#!/bin/bash
# Region classifiers for the gated decode (hpc/queue/g0_coarse_*.task: full data, then the 60/40 split), then both GPUs run $ROOT/queue/*.task; ends when the queue is empty. No successor.
#SBATCH --job-name=c1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/c1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( ( export GPU=0; source $ROOT/code/hpc/queue/g0_coarse_a.task ); echo "[c1 gpu0] region classifiers done $(date +%H:%M)"; drain 0 ) & P0=$!
( ( export GPU=1; source $ROOT/code/hpc/queue/g0_coarse_b.task ); echo "[c1 gpu1] region classifiers done $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
