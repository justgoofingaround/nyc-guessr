#!/bin/bash
# Single-backbone heads: fold-0 test for the backbones without such heads (hpc/queue/h0_sb_f0_*.task), then the 60/40 self-training test (h0_sb_c40_*.task), then both GPUs run
# $ROOT/queue/*.task (the production heads g0_sb_*). Single-backbone heads load one feature file: no long idle phase. No successor.
#SBATCH --job-name=v1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=02:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/v1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
Q=$ROOT/code/hpc/queue
( export GPU=0; ( source $Q/h0_sb_f0_a.task ); echo "[v1 gpu0] fold-0 singles $(date +%H:%M)"; ( source $Q/h0_sb_c40_a.task ); echo "[v1 gpu0] 60/40 singles $(date +%H:%M)"; drain 0 ) & P0=$!
( export GPU=1; ( source $Q/h0_sb_f0_b.task ); echo "[v1 gpu1] fold-0 singles $(date +%H:%M)"; ( source $Q/h0_sb_c40_b.task ); echo "[v1 gpu1] 60/40 singles $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
