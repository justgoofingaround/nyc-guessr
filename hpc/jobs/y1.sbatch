#!/bin/bash
# Queue runner (2026-11-20 morning): both GPUs run $ROOT/queue/*.task: cross-fitting test on the 60/40 split (h5_xfit_*), then generation 2 on the test set.
# The page cache is warmed with the six frozen 8x8 training feature sets while the first tasks run. A drain that finds the queue empty ends: keep both GPUs supplied
# (a job with ONE idle GPU is cancelled after ~25 min).
#SBATCH --job-name=y1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/y1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( for f in pe_l_448g8 pe_g_448g8 dv3_512g8 dv2_518g8 clip_h_378g8 sclip_336g8; do cat $ROOT/features/${f}_train.npy > /dev/null 2>&1; done; echo "[y1] page cache warm $(date +%H:%M)" ) &
( drain 0 ) & P0=$!
( drain 1 ) & P1=$!
wait $P0 $P1
job_end
