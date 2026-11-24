#!/bin/bash
# Test of the successor mechanism in lib.sh: generation 0 kills itself, generation 1 must start and finish normally.
#SBATCH --job-name=deptest
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/dep_test.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
sleep 20
if [ "$GEN" = "0" ]; then echo "gen 0: simulating a kill"; kill -9 $$; fi
job_end
