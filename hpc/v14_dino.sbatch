#!/bin/bash
# v14: DINOv2-L fine-tunes (the classmate at 0.72855 fine-tunes DINOv2-L for 14 epochs), one per GPU on a 2x A100 node:
#   GPU 0 -> v14a/m106 (seed 1): FULL fine-tune (freeze 0), lr 5e-5, 14 ep, 70% at 224 px then 336  | fallback lr 2.5e-5
#   GPU 1 -> v14b/m107 (seed 2): our recipe (freeze 8 of 24), lr 1e-4, 18 ep, 224 -> 336           | fallback lr 5e-5
# Each run picks its own batch size (memory search in run_v13.py), has the NaN guard + fallback chain, and resumes after preemption.
# Each success writes /scratch/$USER/nycg/submissions/submission_v14{a,b}_3ft_x3_s{1,2}.csv (v9's 12 frozen + m101 + m102 + new, x3)
#SBATCH --job-name=nycg_v14dino
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/nycg/logs/v14dino_%j.out

ROOT=/scratch/$USER/nycg
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
nvidia-smi --query-gpu=index,name,memory.total --format=csv

chain() {   # chain <gpu> <tag> <member> <seed> <recipe json>...
  local gpu=$1 tag=$2 member=$3 seed=$4; shift 4
  local out=$ROOT/v14$tag; mkdir -p "$out"
  local i=0
  for rc in "$@"; do
    i=$((i + 1))
    [ -f "$out/$member.npz" ] && break
    [ -f "$out/failed_$i" ] && continue
    echo "$rc" > "$out/recipe.json"
    echo "[$tag gpu$gpu] recipe $i: $rc"
    singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c "
      source /ext3/env.sh; conda activate /ext3/envs/torch
      export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$ROOT/pylib ROOT=$ROOT OUT=$out MEMBER=$member TAG=$tag NAME_PREFIX=v14 SEED=$seed WEIGHT=3
      python -u $ROOT/code/hpc/run_v13.py" > "$out/run_$i.log" 2>&1
    local code=$?
    if [ $code -eq 0 ]; then echo "[$tag] recipe $i OK"; tail -1 "$out/run_$i.log"; return 0; fi
    echo "[$tag] recipe $i FAILED (exit $code):"; grep -E "ABORT|WARNING|Error|failed|fits" "$out/run_$i.log" | tail -4
    touch "$out/failed_$i"; rm -rf "$out/ckpt"
  done
  [ -f "$out/$member.npz" ] || echo "[$tag] all recipes failed"
}

chain 0 a m106 1 '{"backbone": "dinov2_l", "freeze_blocks": 0, "lr": 5e-5, "low_res": 224, "epochs": 14}' \
                 '{"backbone": "dinov2_l", "freeze_blocks": 0, "lr": 2.5e-5, "low_res": 224, "epochs": 14}' &
chain 1 b m107 2 '{"backbone": "dinov2_l", "freeze_blocks": 8, "lr": 1e-4, "low_res": 224, "epochs": 18}' \
                 '{"backbone": "dinov2_l", "freeze_blocks": 8, "lr": 5e-5, "low_res": 224, "epochs": 18}' &
wait
ls -la $ROOT/submissions
