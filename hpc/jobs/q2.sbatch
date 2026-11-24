#!/bin/bash
# Full-data fine-tunes with the recipes validated on fold 0 (4 epochs): DINOv3-L@512 (GPU 0), PE-L@448 seed 2 (GPU 1)
#SBATCH --job-name=q2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/q2.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 p_dv3_512_e4 m203 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "dinov3_l", "size": 512, "lr": 3e-05, "layer_decay": 0.9, "epochs": 4, "locs": [48, 40, 32], "fold": -1, "seed": 1}'; drain 0 ) & P0=$!
( chain 1 p_pel448_e4_s2 m204 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "backbone": "pe_l", "size": 448, "lr": 1e-05, "layer_decay": 1.0, "epochs": 4, "locs": [48, 40, 32], "fold": -1, "seed": 2}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
