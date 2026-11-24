#!/bin/bash
# Fold-0 test of the larger pretrained vision-language models as an independent borough signal, on the queries the ensemble is unsure about
# ($ROOT/vlm/f0_unc.npy: 256 fold-0 queries whose largest borough mass is below 0.9: the 48 of the blind reading sample first, then 78 wrong-borough + 130 right ones).
# With the patch-embedding fix in vlm_geo.py (vl3 ran at 70 s per location). Stage A: Qwen3-VL-32B over both GPUs (--diag times the fix on the GPU).
# Stage B: Qwen3-VL-30B-A3B over both GPUs. Stage C: Qwen3-VL-8B, prompt v1 on GPU 0 and v2 on GPU 1. 32B / 30B: prompt v1.
# Guards: the job stops at once when the node's storage is slow (vl2 lost 5 GPU-h on such a node), and each run stops when its first two batches are too slow.
# Evaluation on the CPU node: scripts/vlm_eval_f0.py + scripts/boro_gate.py. No successor, no queue.
#SBATCH --job-name=vl4
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/vl4.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
t=$(date +%s); cat $ROOT/data/train/img_0000{00..39}_north.jpg > /dev/null; dt=$(( $(date +%s) - t )); echo "[vl4] 40 image reads took ${dt} s; home: $(ls -d /home/$USER 2>&1 | head -1)"
if [ $dt -gt 20 ] || [ ! -d /home/$USER ]; then echo "[vl4] this node's storage is faulty: giving up at once $(date +%H:%M)"; job_end; exit 1; fi
S=$ROOT/vlm/f0_unc.npy; V=$ROOT/vlm; L=$ROOT/logs
py 0,1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-32B-Instruct --auto_map --prompt v1 --rows $S --batch 4 --max_sec 20 --diag --out $V/f0u_q32_v1 > $L/vlm_f0u_q32_v1.log 2>&1; echo "[vl4] 32B v1 exit $? $(date +%H:%M)"
py 0,1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-30B-A3B-Instruct --auto_map --prompt v1 --rows $S --batch 6 --max_sec 15 --out $V/f0u_q30a_v1 > $L/vlm_f0u_q30a_v1.log 2>&1; echo "[vl4] 30B-A3B v1 exit $? $(date +%H:%M)"
( py 0 scripts/vlm_geo.py --model Qwen/Qwen3-VL-8B-Instruct --prompt v1 --rows $S --batch 8 --max_sec 15 --out $V/f0u_q8_v1 > $L/vlm_f0u_q8_v1.log 2>&1; echo "[vl4 gpu0] 8B v1 exit $? $(date +%H:%M)" ) & A0=$!
( py 1 scripts/vlm_geo.py --model Qwen/Qwen3-VL-8B-Instruct --prompt v2 --rows $S --batch 8 --max_sec 15 --out $V/f0u_q8_v2 > $L/vlm_f0u_q8_v2.log 2>&1; echo "[vl4 gpu1] 8B v2 exit $? $(date +%H:%M)" ) & A1=$!
wait $A0 $A1
job_end
