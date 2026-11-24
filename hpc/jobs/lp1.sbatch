#!/bin/bash
# LP-FT test on CV fold 0: the head is first trained on the backbone's frozen features, then everything is fine-tuned.
#   GPU 0: PE-L at 336 px, 4 epochs (compare with e1: same backbone and size, random head, 6 epochs)
#   GPU 1: DINOv3-L at 512 px, 5 epochs (compare with v19c_f0: random head, 10 epochs)
# Validation is printed after every epoch ("val head-only"), starting with the frozen-feature head ("LP init").
#SBATCH --job-name=lp1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/lp1.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
chain 0 lp_pel336 m921 '{"backbone": "pe_l", "freeze_blocks": 4, "lr": 5e-5, "lr_head": 2e-4, "lp_epochs": 40, "epochs": 4, "eval_every": 1, "fold": 0, "seed": 1, "locs": [64, 48]}' & P0=$!
chain 1 lp_dv3_512 m922 '{"backbone": "dinov3_l", "size": 512, "freeze_blocks": 4, "lr": 4e-5, "lr_head": 2e-4, "lp_epochs": 40, "epochs": 5, "eval_every": 1, "fold": 0, "seed": 1, "locs": [48, 40, 32]}' & P1=$!
wait $P0 $P1
job_end
