#!/bin/bash
# Self-training round 1: six-backbone 8x8 heads trained on all train rows + the 3954 most confident test photos
# (pseudo labels = predictions of the best mix s1a, LB 0.70647; pseudo/test_r1.npz). Members 6 7 8 (GPU 0), 9 10 11 (GPU 1).
#SBATCH --job-name=ps1b
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/ps1b.sbatch
MAX_GEN=2
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
M="pe_l_448g8 dv3_512g8 dv2_518g8 pe_g_448g8 clip_h_378g8 sclip_336g8"
ps() { py $1 scripts/predict_ens.py --models $M --members $2 --test_cpu --pseudo $ROOT/pseudo/test_r1.npz --save_dir $ROOT/frozen/six8_full_ps1 >> $ROOT/logs/six8ps1_$3.log 2>&1; }
( ps 0 "6 7 8" c; drain 0 ) & P0=$!
( ps 1 "9 10 11" d; drain 1 ) & P1=$!
wait $P0 $P1
job_end
