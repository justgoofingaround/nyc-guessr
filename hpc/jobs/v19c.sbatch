#!/bin/bash
# DINOv3-L/16 at 512 px
# GPU 0 trains on all data (-> submission CSVs), GPU 1 the same recipe on CV fold 0 (-> a validation score and a member
# for tuning the decoder / ensemble weights). Resumes from per-epoch checkpoints; a successor job takes over if the
# system kills this one. Logs: $ROOT/logs/v19c_<jobid>.out and $ROOT/runs/<run>/run_1.log
#SBATCH --job-name=v19c
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v19c.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
chain 0 v19c_all m124 '{"backbone": "dinov3_l", "size": 512, "freeze_blocks": 4, "lr": 6e-05, "epochs": 10, "seed": 1, "locs": [48, 40, 32, 24], "fold": -1}' & P0=$!
chain 1 v19c_f0 m125 '{"backbone": "dinov3_l", "size": 512, "freeze_blocks": 4, "lr": 6e-05, "epochs": 10, "seed": 1, "locs": [48, 40, 32, 24], "fold": 0}' & P1=$!
wait $P0 $P1
job_end
