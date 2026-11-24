#!/bin/bash
# LP-FT on all data: DINOv3-L at 512 px (GPU 0) and PE-L at 336 px (GPU 1); their fold-0 twins run in job lp1
#SBATCH --job-name=v21a
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v21a.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 v21a_dv3_512_all m130 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "dinov3_l", "size": 512, "lr": 4e-05, "epochs": 5, "locs": [48, 40, 32], "fold": -1}' ) & P0=$!
( chain 1 v21a_pel_336_all m138 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "lr": 5e-05, "epochs": 4, "locs": [64, 48], "fold": -1}' ) & P1=$!
wait $P0 $P1
job_end
