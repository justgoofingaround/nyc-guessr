#!/bin/bash
# PE-L/14 at 448 px (our best backbone so far, was 224->336)
# GPU 0 trains on all data (-> submission CSVs), GPU 1 the same recipe on CV fold 0 (-> a validation score and a member
# for tuning the decoder / ensemble weights). Resumes from per-epoch checkpoints; a successor job takes over if the
# system kills this one. Logs: $ROOT/logs/v19b_<jobid>.out and $ROOT/runs/<run>/run_1.log
#SBATCH --job-name=v19b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v19b.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
chain 0 v19b_all m122 '{"backbone": "pe_l", "size": 448, "freeze_blocks": 4, "lr": 8e-05, "epochs": 10, "seed": 1, "locs": [48, 40, 32, 24], "fold": -1}' & P0=$!
chain 1 v19b_f0 m123 '{"backbone": "pe_l", "size": 448, "freeze_blocks": 4, "lr": 8e-05, "epochs": 10, "seed": 1, "locs": [48, 40, 32, 24], "fold": 0}' & P1=$!
wait $P0 $P1
job_end
