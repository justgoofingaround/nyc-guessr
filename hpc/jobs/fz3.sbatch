#!/bin/bash
# Frozen pipeline v2: 8x8 token grids for the six-backbone heads (PE-L@448 and DINOv3-L@512 exist from fz2b).
# Extraction split so both GPUs stay busy, then both drain the queue (c0*_six8_*.task: fold-0 members, full-data members).
#SBATCH --job-name=fz3
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/$USER/nycg/code/hpc/jobs/fz3.sbatch
MAX_GEN=3
source /scratch/$USER/nycg/code/hpc/lib.sh
job_start
L=$ROOT/logs/fz3_extract
( DECODE_THREADS=10 py 0 hpc/extract_feats.py pe_g_448g8=pe_g@448 --grid 8 --bs 48 --splits train >> ${L}0.log 2>&1
  DECODE_THREADS=10 py 0 hpc/extract_feats.py dv2_518g8=dinov2_l@518 --grid 8 >> ${L}0.log 2>&1
  drain 0 ) & P0=$!
( DECODE_THREADS=10 py 1 hpc/extract_feats.py sclip_336g8=streetclip@336 clip_h_378g8=clip_h_dfn@378 --grid 8 >> ${L}1.log 2>&1
  DECODE_THREADS=10 py 1 hpc/extract_feats.py pe_g_448g8=pe_g@448 --grid 8 --bs 48 --splits test >> ${L}1.log 2>&1
  drain 1 ) & P1=$!
wait $P0 $P1
grep -h -E "^member [0-9]|^members" $ROOT/logs/six8_c0*.log | tail -40
job_end
