#!/bin/bash
# Mix job (2026-11-20 evening): the leaderboard mixes with the cross-fitted generation-2 heads need a 160 GB node (the 23 GB CPU node is killed by the OOM killer).
# Two mix workers ($ROOT/mixq.sh, list $ROOT/mixq.list) run on the CPU cores while both GPUs train six more pair heads (queue k3_x7_26..31).
# The job ends when the list and the queue are both done. (z1 lost its mixes: they ran as a queue task with the other GPU idle and the job was cancelled after 23 min.)
#SBATCH --job-name=m1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/m1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( drain 0 ) & P0=$!
( sleep 20; drain 1 ) & P1=$!
( bash $ROOT/mixq.sh 1 ) & M1=$!
( sleep 45; bash $ROOT/mixq.sh 2 ) & M2=$!
wait $P0 $P1 $M1 $M2
job_end
