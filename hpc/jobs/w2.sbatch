#!/bin/bash
# CPU-only control job (no GPU-hours): command watcher for hpc/tools/ood.py plus mixes / studies / sbatch when no GPU job is alive.
# The cluster cancels CPU jobs that sit idle (the 1-core watcher after ~38 min, Jupyter sessions after 65-85 min): submit it when there is work.
#SBATCH --job-name=w2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=23000M
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/w2.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
wait $WATCH_PID
