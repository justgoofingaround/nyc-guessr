#!/bin/bash
# Fold-0 test of pretrained vision-language models as an independent borough signal (scripts/vlm_geo.py), on a subset of the fold-0 queries
# ($ROOT/vlm/f0_sub.npy: the 111 queries the best mix puts in the wrong borough + 300 others). Stage A: Qwen3-VL-8B, prompt v2 on GPU 0 and prompt v1 on GPU 1.
# Stage B: Qwen3-VL-30B-A3B over both GPUs. Stage C: Qwen3-VL-32B over both GPUs. Then both GPUs run $ROOT/queue/*.task (the full run of the best one goes there).
# Evaluation on the CPU node: scripts/vlm_eval_f0.py + scripts/boro_gate.py. No successor.
#SBATCH --job-name=vl2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/vl2.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
S=$ROOT/vlm/f0_sub.npy; V=$ROOT/vlm; L=$ROOT/logs
( py 0 scripts/vlm_geo.py --model Qwen/Qwen3-VL-8B-Instruct --prompt v2 --rows $S --out $V/f0s_q8_v2 > $L/vlm_f0s_q8_v2.log 2>&1; echo "[vl2 gpu0] 8B v2 exit $? $(date +%H:%M)" ) & A0=$!
( py 1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-8B-Instruct --prompt v1 --rows $S --out $V/f0s_q8_v1 > $L/vlm_f0s_q8_v1.log 2>&1; echo "[vl2 gpu1] 8B v1 exit $? $(date +%H:%M)" ) & A1=$!
wait $A0 $A1
py 0,1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-30B-A3B-Instruct --auto_map --prompt v2 --rows $S --batch 4 --out $V/f0s_q30a_v2 > $L/vlm_f0s_q30a_v2.log 2>&1; echo "[vl2] 30B-A3B v2 exit $? $(date +%H:%M)"
py 0,1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-32B-Instruct --auto_map --prompt v2 --rows $S --batch 2 --out $V/f0s_q32_v2 > $L/vlm_f0s_q32_v2.log 2>&1; echo "[vl2] 32B v2 exit $? $(date +%H:%M)"
( drain 0 ) & P0=$!
( sleep 15; drain 1 ) & P1=$!
wait $P0 $P1
job_end
