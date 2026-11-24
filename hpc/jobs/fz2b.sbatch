#!/bin/bash
# Frozen pipeline v2 study on fold 0, one backbone per GPU (PE-L@448 on GPU 0, DINOv3-L@512 on GPU 1):
# does a finer token grid (8x8 instead of 4x4 per view) and/or training the head on augmented feature copies help?
#SBATCH --job-name=fz2b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/fz2b.sbatch
MAX_GEN=3
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
study() {   # study <gpu> <tag> <feature name> <backbone@size>
  local gpu=$1 tag=$2 name=$3 spec=$4 L=$ROOT/logs/fz2b_$2.log
  py $gpu hpc/extract_feats.py $name=$spec --grid 8 --aug 3 >> $L 2>&1
  fzhead() { local d=$ROOT/frozen/v2_${tag}_$1; shift
    py $gpu scripts/predict_ens.py --models $name --cv --seeds 2 --save_dir $d "$@" >> $L 2>&1
    echo "== $(basename $d): $*" >> $L; py $gpu scripts/predict_ens.py --models $name --cv --merge_dir $d | grep -E "^members" >> $L 2>&1; }
  fzhead g4 --pool 4
  fzhead g4a3 --pool 4 --aug 3
  fzhead g8
  fzhead g8a3 --aug 3
  fzhead g8a3d4 --aug 3 --depth 4
  fzhead g4a3d4 --pool 4 --aug 3 --depth 4
}
( study 0 pel pe_l_448g8 pe_l@448; drain 0 ) & P0=$!
( study 1 dv3 dv3_512g8 dinov3_l@512; drain 1 ) & P1=$!
wait $P0 $P1
grep -h -E "^==|^members 2" $ROOT/logs/fz2b_pel.log $ROOT/logs/fz2b_dv3.log
job_end
