#!/bin/bash
# Long-lived command watcher on a small CPU node, so hpc/tools/ood.py can run light commands (squeue, sbatch, scancel,
# tail) even when no GPU job is alive. Only takes command files named *.lite.sh (these nodes have ~1.5 GB of RAM).
#SBATCH --job-name=nycg_watch
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/watcher.sbatch
MAX_GEN=40
WATCH_GLOB="*.lite.sh"
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
wait $WATCH_PID
