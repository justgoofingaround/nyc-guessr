#!/bin/bash
# Validation of a pretrained vision-language model as a new signal (fold 0): Qwen3-VL-8B reads the location-relevant text in the four views and names borough /
# neighbourhood / coordinates for all 2,373 fold-0 queries (scripts/vlm_geo.py, half of them per GPU). Evaluated on the CPU node (scripts/vlm_eval_f0.py).
# Then both GPUs run $ROOT/queue/*.task, if any. No successor.
#SBATCH --job-name=vl1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=01:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/vl1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
M=${VLM:-Qwen/Qwen3-VL-8B-Instruct}; O=${VLM_OUT:-f0_q3vl8b}
( py 0 scripts/vlm_geo.py --model $M --fold0 --shard 0/2 --out $ROOT/vlm/$O > $ROOT/logs/vlm_${O}_a.log 2>&1; echo "[vl1 gpu0] exit $? $(date +%H:%M)"; drain 0 ) & P0=$!
( py 1 scripts/vlm_geo.py --model $M --fold0 --shard 1/2 --out $ROOT/vlm/$O > $ROOT/logs/vlm_${O}_b.log 2>&1; echo "[vl1 gpu1] exit $? $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
