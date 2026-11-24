#!/bin/bash
# v13 on a 2x A100 node, one PE-L fine-tune per GPU, each with a NaN fallback chain:
#   GPU 0 -> v13a/m104 (seed 1): lr 1e-4 @224->336, 18 ep (v11 recipe)  | fallback: lr 1e-4, 336 px only, 12 ep
#   GPU 1 -> v13b/m105 (seed 2): lr 5e-5 @224->336, 18 ep                | fallback: lr 5e-5, 336 px only, 12 ep
# A recipe that hits the NaN guard (finetune_geo.py aborts after 20 bad steps) is marked failed and the next one starts.
# Requeue-safe: finished members and failed recipes are remembered on disk; an interrupted recipe resumes from its checkpoint.
# Each successful GPU writes /scratch/$USER/nycg/submissions/submission_v13{a,b}_3ft_x3_s{1,2}.csv
#SBATCH --job-name=nycg_v13x2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/nycg/logs/v13x2_%j.out

ROOT=/scratch/$USER/nycg
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
nvidia-smi --query-gpu=index,name,memory.total --format=csv

chain() {   # chain <gpu> <tag> <member> <seed> <recipe json>...
  local gpu=$1 tag=$2 member=$3 seed=$4; shift 4
  local out=$ROOT/v13$tag; mkdir -p "$out"
  [ -f "$out/choices.json" ] || cp "$ROOT/v13/choices.json" "$out/"      # LOCS 64 / grad_ckpt 1, measured on this GPU type
  local i=0
  for rc in "$@"; do
    i=$((i + 1))
    [ -f "$out/$member.npz" ] && break
    [ -f "$out/failed_$i" ] && continue
    echo "$rc" > "$out/recipe.json"
    echo "[$tag gpu$gpu] recipe $i: $rc"
    singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c "
      source /ext3/env.sh; conda activate /ext3/envs/torch
      export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$ROOT/pylib ROOT=$ROOT OUT=$out MEMBER=$member TAG=$tag SEED=$seed WEIGHT=3
      python -u $ROOT/code/hpc/run_v13.py" > "$out/run_$i.log" 2>&1
    local code=$?
    if [ $code -eq 0 ]; then echo "[$tag] recipe $i OK"; tail -1 "$out/run_$i.log"; return 0; fi
    echo "[$tag] recipe $i FAILED (exit $code):"; grep -E "ABORT|WARNING|Error|failed" "$out/run_$i.log" | tail -4
    touch "$out/failed_$i"; rm -rf "$out/ckpt"                          # never resume the next recipe from a bad checkpoint
  done
  [ -f "$out/$member.npz" ] || echo "[$tag] all recipes failed"
}

chain 0 a m104 1 '{"lr": 1e-4, "low_res": 224, "epochs": 18}' '{"lr": 1e-4, "low_res": 0, "epochs": 12}' &
chain 1 b m105 2 '{"lr": 5e-5, "low_res": 224, "epochs": 18}' '{"lr": 5e-5, "low_res": 0, "epochs": 12}' &
wait
ls -la $ROOT/submissions
