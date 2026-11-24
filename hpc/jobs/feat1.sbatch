#!/bin/bash
# Frozen-feature pipeline on the cluster.
# 1. Token features for the six backbones of the 0.68268 mix (same settings) and five higher-resolution ones.
# 2. Frozen-feature members as in v8/v9 (six backbones, PCA 512 each, 12 heads): fold 0 (validation) and all data.
# 3. Stays up to 150 min for more head-training commands (ood.py run --job <id>).
#SBATCH --job-name=feat1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/feat1.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
export FEAT_DIR=$ROOT/features; mkdir -p $FEAT_DIR $ROOT/frozen
SIX="streetclip_grid dinov2_l_grid dinov3_l_grid pe_l_grid pe_g_grid clip_h_dfn_grid"
( py 0 hpc/extract_feats.py streetclip_grid=streetclip@336 pe_l_grid=pe_l@336 dinov2_l_grid=dinov2_l@336 dinov3_l_grid=dinov3_l@384 clip_h_dfn_grid=clip_h_dfn@378 pe_l_448=pe_l@448 dv3_512=dinov3_l@512 > $ROOT/logs/feat_a.log 2>&1 ) & P0=$!
( py 1 hpc/extract_feats.py pe_g_grid=pe_g@448 dv2_518=dinov2_l@518 sig2_512=siglip2_l@512 dv3_640=dinov3_l@640 > $ROOT/logs/feat_b.log 2>&1 ) & P1=$!
wait $P0 $P1
grep -h -E "^wrote|Error|Traceback" $ROOT/logs/feat_a.log $ROOT/logs/feat_b.log
( py 0 scripts/predict_ens.py --models $SIX --cv --seeds 12 --save_dir $ROOT/frozen/six_cv > $ROOT/logs/frozen_six_cv.log 2>&1
  py 0 scripts/predict_ens.py --models $SIX --cv --merge_dir $ROOT/frozen/six_cv >> $ROOT/logs/frozen_six_cv.log 2>&1 ) & P0=$!
( py 1 scripts/predict_ens.py --models $SIX --seeds 12 --save_dir $ROOT/frozen/six_full --test_cpu > $ROOT/logs/frozen_six_full.log 2>&1 ) & P1=$!
wait $P0 $P1
grep -h -E "^member|^members|Error|Traceback" $ROOT/logs/frozen_six_cv.log | tail -30
linger 150
job_end
