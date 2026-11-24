#!/bin/bash
# Queue runner (2026-11-20 midday): both GPUs run $ROOT/queue/*.task = cross-fitted generation 2 on the test set (k0_x7_00..17: pair / triple / single / six-backbone heads, halves of the r7 labels).
# The page cache is warmed with the fine-tuned token sets and PE-G while the first tasks run. A drain that finds the queue empty ends: keep both GPUs supplied
# (a job with ONE idle GPU is cancelled after ~25 min).
#SBATCH --job-name=z1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/z1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( for f in pe_l_448g8_ft5 dv3_512g8_ft5 pe_l_448g8_ft3 dv3_512g8_ft3 pe_l_448g8_ft3b dv3_512g8_ft1 pe_g_448g8; do cat $ROOT/features/${f}_train.npy $ROOT/features/${f}_test.npy > /dev/null 2>&1; done; echo "[z1] page cache warm $(date +%H:%M)" ) &
( drain 0 ) & P0=$!
( drain 1 ) & P1=$!
wait $P0 $P1
job_end
