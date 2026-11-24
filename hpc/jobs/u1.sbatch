#!/bin/bash
# Family b of the heads on fine-tuned tokens (hpc/queue/d0_ftfeat_b_*.task, e0_six8ftb_ps6_*.task). Each GPU first extracts (real work from the first minute) while the page cache is
# warmed with the feature files the heads read, so that their loading phase stays short (job t1 was cancelled at 03:41: a GPU at 0% for ~22 min ends the job), then trains two tasks
# of three heads, then runs $ROOT/queue/*.task. No successor.
#SBATCH --job-name=u1
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:15:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/u1.sbatch
MAX_GEN=0
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
Q=$ROOT/code/hpc/queue
( for f in pe_g_448g8 clip_h_378g8 sclip_336g8 pe_l_448g8_ft3b dv3_512g8_ft1; do cat $ROOT/features/${f}_train.npy $ROOT/features/${f}_test.npy > /dev/null 2>&1; done; echo "[u1] page cache warm $(date +%H:%M)" ) &
( export GPU=0; ( source $Q/d0_ftfeat_b_dv2.task ); echo "[u1 gpu0] dv2 features $(date +%H:%M)"; ( source $Q/e0_six8ftb_ps6_a.task ); echo "[u1 gpu0] a done $(date +%H:%M)"; ( source $Q/e0_six8ftb_ps6_c.task ); echo "[u1 gpu0] c done $(date +%H:%M)"; drain 0 ) & P0=$!
( export GPU=1; ( source $Q/d0_ftfeat_b_dv3.task ); ( source $Q/d0_ftfeat_b_pel.task ); echo "[u1 gpu1] dv3 + pel features $(date +%H:%M)"; ( source $Q/e0_six8ftb_ps6_b.task ); echo "[u1 gpu1] b done $(date +%H:%M)"; ( source $Q/e0_six8ftb_ps6_d.task ); echo "[u1 gpu1] d done $(date +%H:%M)"; drain 1 ) & P1=$!
wait $P0 $P1
job_end
