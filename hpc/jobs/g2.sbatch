#!/bin/bash
# DINOv3-L@512 LP-FT with an 8x8 token head, 4 epochs: fold 0 (GPU 0, then test-time view variants), full data (GPU 1)
#SBATCH --job-name=g2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/g2.sbatch
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
variants() {   # variants <gpu> <run dir> "<model args>" name:"<extra args>" ...   members of a finished run under other test-time views
  local gpu=$1 D=$2 A=$3 v; shift 3
  for v in "$@"; do
    [ -f $D/v_${v%%:*}.npz ] || py $gpu finetune_geo.py $A --ckpt_dir $D/ckpt --embed_only ${v#*:} --out $D/v_${v%%:*}.npz 2>&1 | grep -E "^CV fold|Error|error" | sed "s/^/[${v%%:*}] /" >> $D/variants.log
  done
}
( chain 0 x_dv3_512_g8 m973 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "grid": 8, "seed": 1, "epochs": 4, "backbone": "dinov3_l", "size": 512, "lr": 3e-05, "layer_decay": 0.9, "locs": [48, 40, 32], "fold": 0, "eval_every": 1}'
  variants 0 $ROOT/runs/x_dv3_512_g8 "--backbone dinov3_l --size 512 --grid 8 --freeze_blocks 0 --eval_locs 48 --io_threads 12 --lr 3e-05 --seed 1 --cells 1024 --layer_decay 0.9 --lr_head 2e-05 --locs 48 --epochs 4 --fold 0" "z115:--eval_zoom 1.15" "z130:--eval_zoom 1.3" "s576:--eval_size 576 --eval_locs 32" "s640:--eval_size 640 --eval_locs 24"
  drain 0 ) & P0=$!
( chain 1 p_dv3_512_g8 m223 '{"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "grid": 8, "seed": 1, "epochs": 4, "backbone": "dinov3_l", "size": 512, "lr": 3e-05, "layer_decay": 0.9, "locs": [48, 40, 32], "fold": -1}'; drain 1 ) & P1=$!
wait $P0 $P1
job_end
