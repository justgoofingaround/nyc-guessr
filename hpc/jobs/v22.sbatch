#!/bin/bash
# LP-FT recipe variants on fold 0 (PE-L, 336 px, 3 epochs each; reference = lp_pel336 with lr 5e-5): GPU 0 lr 2e-5 then lr 1e-4; GPU 1 no contrastive loss, then 12 frozen blocks
#SBATCH --job-name=v22
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v22.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
( chain 0 lpl_lr2e5 m941 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "epochs": 3, "locs_fixed": 64, "fold": 0, "eval_every": 1, "lr": 2e-05}'; chain 0 lpl_lr1e4 m942 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "epochs": 3, "locs_fixed": 64, "fold": 0, "eval_every": 1, "lr": 0.0001}' ) & P0=$!
( chain 1 lpl_nocon m943 '{"freeze_blocks": 4, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "epochs": 3, "locs_fixed": 64, "fold": 0, "eval_every": 1, "lr": 5e-05, "w_con": 0}'; chain 1 lpl_fr12 m944 '{"freeze_blocks": 12, "lr_head": 0.0002, "lp_epochs": 40, "seed": 1, "backbone": "pe_l", "epochs": 3, "locs_fixed": 64, "fold": 0, "eval_every": 1, "lr": 5e-05}' ) & P1=$!
wait $P0 $P1
job_end
