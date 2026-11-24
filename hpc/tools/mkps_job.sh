#!/bin/bash
# mkps_job.sh <job name> <time limit> <pseudo file under $ROOT/pseudo> <run0> <member0> <recipe0> <seed0> <run1> <member1> <recipe1> <seed1>
# Writes hpc/jobs/<job name>.sbatch: two full-data LP-FT fine-tunes with pseudo-labelled test photos (self-training), one per GPU.
# recipes: pelg8 (PE-L@448, 8x8 head, LP on 2 augmented copies), dv3g8 (DINOv3-L@512, 8x8 head), dv2 (DINOv2-L@518), pel4 (PE-L@448, 4x4 head)
cd "$(dirname "$0")/../.." || exit 1
R=/scratch/ay3140/nycg; job=$1; tl=$2; ps=$3; shift 3
recipe() {
  local c='"lp_epochs": 40, "freeze_blocks": 0, "lr_head": 2e-05, "mix": 0, "epochs": 4, "fold": -1'
  case $1 in
    pelg8) echo "{$c, \"grid\": 8, \"backbone\": \"pe_l\", \"size\": 448, \"lr\": 1e-05, \"layer_decay\": 1.0, \"locs\": [48, 40, 32], \"lp_aug\": 2, \"seed\": $2, \"pseudo\": \"$R/pseudo/$ps\"}";;
    dv3g8) echo "{$c, \"grid\": 8, \"backbone\": \"dinov3_l\", \"size\": 512, \"lr\": 3e-05, \"layer_decay\": 0.9, \"locs\": [48, 40, 32], \"seed\": $2, \"pseudo\": \"$R/pseudo/$ps\"}";;
    dv2)   echo "{$c, \"backbone\": \"dinov2_l\", \"size\": 518, \"lr\": 1e-05, \"layer_decay\": 1.0, \"locs\": [32, 24], \"seed\": $2, \"pseudo\": \"$R/pseudo/$ps\"}";;
    pel4)  echo "{$c, \"backbone\": \"pe_l\", \"size\": 448, \"lr\": 1e-05, \"layer_decay\": 1.0, \"locs\": [48, 40, 32], \"seed\": $2, \"pseudo\": \"$R/pseudo/$ps\"}";;
    *) echo "unknown recipe $1" >&2; exit 1;;
  esac
}
{ cat <<HDR
#!/bin/bash
# Self-training fine-tunes (full data + pseudo-labelled test photos from pseudo/$ps): one run per GPU 0 and GPU 1
#SBATCH --job-name=$job
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=$tl
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/nycg/logs/%x_%j.out
JOBFILE=/scratch/\$USER/nycg/code/hpc/jobs/$job.sbatch
MAX_GEN=2
source /scratch/\$USER/nycg/code/hpc/lib.sh
job_start
HDR
echo "( chain 0 $1 $2 '$(recipe $3 $4)'; drain 0 ) & P0=\$!"
echo "( chain 1 $5 $6 '$(recipe $7 $8)'; drain 1 ) & P1=\$!"
echo 'wait $P0 $P1'; echo job_end; } > hpc/jobs/$job.sbatch
bash -n hpc/jobs/$job.sbatch && grep -c chain hpc/jobs/$job.sbatch
