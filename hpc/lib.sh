# Shared shell functions for the NYCGuessr Slurm jobs on NYU Cloud Bursting. Sourced by code/hpc/jobs/*.sbatch and by the
# commands that hpc/tools/ood.py drops into $ROOT/inbox.
export PATH=/opt/slurm/bin:/share/apps/apptainer/bin:/usr/local/bin:/usr/bin:/bin:$PATH
ROOT=/scratch/$USER/nycg
OVERLAY=/scratch/$USER/overlays/overlay.ext3
IMAGE=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
export SINGULARITY_BINDPATH=${SINGULARITY_BINDPATH:-/scratch,/share/apps,/mnt}   # the login profile's value; jobs submitted with a clean environment lack it
mkdir -p $ROOT/inbox $ROOT/outbox $ROOT/logs $ROOT/runs $ROOT/submissions $ROOT/queue

# py <gpu index, or "" for CPU only> <python args...>
# Python in the course container, torch 2.9.1 (pylib_new) ahead of the image's 2.5.1, working directory = code/.
# Variables exported by the caller (OUT, MEMBER, TAG, DEBUG_*...) reach the script.
py() {
  local gpu=$1; shift
  singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /bin/bash -c '
    source /ext3/env.sh; conda activate /ext3/envs/torch
    export CUDA_VISIBLE_DEVICES='"$gpu"' PYTHONPATH='"$ROOT"'/pylib_new:'"$ROOT"'/pylib DATA_DIR='"$ROOT"'/data FEAT_DIR='"$ROOT"'/features HF_HOME='"$ROOT"'/hf
    export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore ROOT='"$ROOT"'
    cd '"$ROOT"'/code && exec python -u "$@"' _ "$@"
}

# watcher: run the command files that hpc/tools/ood.py puts into $ROOT/inbox (one background process per command).
# WATCH_GLOB limits which files this watcher takes (the small CPU watcher only takes *.lite.sh).
# The log appears as $ROOT/outbox/<name>.log when the command ends (<name>.log.part while it runs).
watcher() {
  local me=${SLURM_JOB_ID:-pid$$}
  while true; do
    for f in $ROOT/inbox/${WATCH_GLOB:-*.sh} $ROOT/inbox/*.t${me}.cmd; do      # *.t<jobid>.cmd = only for this job's watcher
      [ -f "$f" ] || continue
      local b; b=$(basename "$f"); b=${b%.sh}; b=${b%.cmd}; b=${b%.t$me}; local claimed=$ROOT/inbox/.run_${me}_$b
      mv "$f" "$claimed" 2>/dev/null || continue                    # atomic claim: only one watcher gets a command
      ( timeout ${WATCH_TIMEOUT:-3600} bash "$claimed" > "$ROOT/outbox/$b.log.part" 2>&1
        echo "__exit $? (job $me on $(hostname -s))" >> "$ROOT/outbox/$b.log.part"
        mv "$ROOT/outbox/$b.log.part" "$ROOT/outbox/$b.log"; mv "$claimed" "$ROOT/outbox/$b.sh" ) &
    done
    sleep 3
  done
}

# job_start: call first in a job script (JOBFILE must be set to the script's own path on /scratch).
# - submits a successor that runs only if this job dies (the system cancels jobs here; runs resume from checkpoints)
# - starts the command watcher
job_start() {
  GEN=${GEN:-0}; NEXT=""
  unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV SBATCH_EXPORT SBATCH_GET_USER_ENV   # no "user env retrieval" for jobs we submit (it fails on fresh nodes and leaves the job held)
  trap 'touch $ROOT/runs/.stopping_$SLURM_JOB_ID' TERM
  if [ -n "$JOBFILE" ] && [ "$GEN" -lt "${MAX_GEN:-6}" ]; then
    NEXT=$(sbatch --parsable --dependency=afternotok:$SLURM_JOB_ID --kill-on-invalid-dep=yes --export=ALL,GEN=$((GEN + 1)) "$JOBFILE" 2>&1 | tail -1)
    echo "$NEXT" > $ROOT/runs/.successor_$SLURM_JOB_ID
  fi
  echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) generation $GEN on $(hostname -s), successor ${NEXT:-none}, $(date)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
  watcher & WATCH_PID=$!
}

# linger <minutes>: keep the job (and its watcher) alive after the scripted work, for commands sent with
# `ood.py run --job <jobid>`; ends early when $ROOT/inbox/release_<jobid> exists.
linger() {
  local t=$(( $1 * 6 ))
  echo "lingering up to $1 min for commands (touch $ROOT/inbox/release_$SLURM_JOB_ID to end)"
  while [ $t -gt 0 ] && [ ! -f $ROOT/inbox/release_$SLURM_JOB_ID ]; do sleep 10; t=$((t - 1)); done
  rm -f $ROOT/inbox/release_$SLURM_JOB_ID
}

# job_end: call last. The job got here on its own, so the successor is not needed. If the job is being terminated
# (the cluster cancels any job whose GPU sits idle for ~25 min, and GCP preempts nodes), the successor stays and resumes.
job_end() {
  if [ -f $ROOT/runs/.stopping_$SLURM_JOB_ID ]; then
    echo "job $SLURM_JOB_ID was terminated $(date): successor ${NEXT:-none} takes over"; wait; exit 143
  fi
  [ -n "$NEXT" ] && scancel "$NEXT" 2>/dev/null
  kill $WATCH_PID 2>/dev/null
  echo "job $SLURM_JOB_ID finished $(date)"; ls -la $ROOT/submissions | tail -12
}

# drain <gpu>: run the queued task scripts ($ROOT/queue/*.task, in name order) on this GPU until none is left.
# Keeps a GPU doing useful work after its fine-tune ends (an idle GPU gets the whole job cancelled). A task is a bash
# snippet with lib.sh sourced and $GPU set; it must be resumable: tasks claimed by a job that no longer exists go back.
drain() {
  local gpu=$1 f b r j me=${SLURM_JOB_ID:-pid$$}
  mkdir -p $ROOT/queue/done
  while [ ! -f $ROOT/runs/.stopping_$me ]; do
    for r in $ROOT/queue/.run_*; do
      [ -f "$r" ] || continue; j=${r##*/.run_}; j=${j%%_*}
      [ "$j" = "$me" ] || squeue -h -j "$j" 2>/dev/null | grep -q . || mv "$r" "$ROOT/queue/${r##*/.run_${j}_}.task" 2>/dev/null
    done
    f=$(ls $ROOT/queue/*.task 2>/dev/null | head -1); [ -n "$f" ] || break
    b=$(basename "$f" .task); r=$ROOT/queue/.run_${me}_$b
    mv "$f" "$r" 2>/dev/null || continue
    echo "[queue gpu$gpu] $b start $(date +%H:%M)"
    ( export GPU=$gpu; source "$r" ) > $ROOT/logs/task_$b.log 2>&1
    echo "[queue gpu$gpu] $b exit $? $(date +%H:%M)"
    [ -f $ROOT/runs/.stopping_$me ] || mv "$r" $ROOT/queue/done/$b.task
  done
}

# chain <gpu> <run name> <member, e.g. m120> <recipe json> [<fallback recipe json> ...]
# Runs hpc/run_ft.py in $ROOT/runs/<run name> with the first recipe that has not failed. A recipe is marked failed only
# when run_ft.py itself gives up (non-zero exit below 128); when the job is being killed, nothing is marked and the
# successor job resumes the same recipe from its checkpoint.
chain() {
  local gpu=$1 name=$2 member=$3; shift 3
  local out=$ROOT/runs/$name; mkdir -p "$out"; local i=0 code
  for rc in "$@"; do
    i=$((i + 1))
    [ -f "$out/$member.npz" ] && [ -f "$out/done" ] && break
    [ -f "$out/failed_$i" ] && continue
    echo "$rc" > "$out/recipe.json"
    echo "[$name gpu$gpu] recipe $i: $rc"
    for attempt in 1 2 3; do       # exit 3 = CUDA out of memory in the middle of training: resume from the checkpoint
      ( export OUT=$out MEMBER=$member TAG=$name; py "$gpu" hpc/run_ft.py ) >> "$out/run_$i.log" 2>&1
      code=$?
      [ $code -eq 3 ] && [ $attempt -lt 3 ] && [ ! -f "$ROOT/runs/.stopping_$SLURM_JOB_ID" ] || break
      echo "[$name] out of memory (attempt $attempt), resuming from the last checkpoint"; sleep 20
    done
    if [ $code -eq 0 ]; then touch "$out/done"; echo "[$name] recipe $i OK"; grep -E "^(CV fold|members 1|wrote)" "$out/run_$i.log" | tail -4; return 0; fi
    if [ -f "$ROOT/runs/.stopping_$SLURM_JOB_ID" ] || [ $code -ge 128 ]; then echo "[$name] interrupted (exit $code), will resume"; return 1; fi
    echo "[$name] recipe $i FAILED (exit $code):"; grep -E "ABORT|WARNING|Error|failed|fits" "$out/run_$i.log" | tail -4
    touch "$out/failed_$i"; [ -d "$out/ckpt" ] && mv "$out/ckpt" "$out/ckpt_failed_$i"      # keep it: never delete training state
  done
  [ -f "$out/done" ] && return 0
  echo "[$name] all recipes failed"; return 2
}

# mix <csv name> <[alias@]member.npz[=weight]> ...   -> $ROOT/submissions/<name>.csv  (CPU only; NN_TEMP / NN_WEIGHT set the decoder;
# TRANS=2 [TRANS_DELTA=-0.05] lets the test photos retrieve each other in every member that has embeddings saved)
# alias (m<number>) renames a member inside the mix, for sets whose file names collide: m300@$ROOT/frozen/six8_full/m0.npz=2
# BASE = the members of the best public mix (0.68268 with NN_TEMP 0.05, 0.69646 with 0.02): v9's 12 frozen x1, m101 x3, m102 x3
BASE="$(for i in 0 1 2 3 4 5 6 7 8 9 10 11; do printf '%s ' $ROOT/bundle/v9/full_frozen/m$i.npz; done) $ROOT/bundle/v10/full_ft/m101.npz=3 $ROOT/bundle/v11/full_ft/m102.npz=3"
members() {   # members <dir> <first alias number> <weight> [count]: the m0.. files of a folder as mix arguments
  local d=$1 n=$2 w=$3 c=${4:-99} i=0
  while [ -f $d/m$i.npz ] && [ $i -lt $c ]; do printf '%s ' "m$((n + i))@$d/m$i.npz=$w"; i=$((i + 1)); done
}
mix() {
  local name=$1; shift; local d=$ROOT/merges/$name w=() a f al wt
  rm -rf "$d"; mkdir -p "$d"
  for a in "$@"; do
    wt=1; f=$a; case "$a" in *=*) wt=${a##*=}; f=${a%=*};; esac
    al=$(basename "$f" .npz); case "$f" in *@*) al=${f%%@*}; f=${f#*@};; esac
    [ -f "$f" ] || { echo "missing $f"; return 1; }
    [ -e "$d/$al.npz" ] && { echo "duplicate member name $al ($f)"; return 1; }
    ln -s "$f" "$d/$al.npz"; [ "$wt" != 1 ] && w+=("$al=$wt")
  done
  py "" scripts/predict_ens.py --merge_dir "$d" --out "$name" --out_dir $ROOT/submissions --nn_temp ${NN_TEMP:-0.02} --nn_weight ${NN_WEIGHT:-0.7} ${ORIENT:+--orient $ORIENT} ${ORIENT_SIGMA:+--orient_sigma $ORIENT_SIGMA} ${ORIENT_POWER:+--orient_power $ORIENT_POWER} ${VPR:+--vpr $VPR} ${GATE_DIR:+--gate_dir $GATE_DIR} ${GATE:+--gate $GATE} ${GATE_CELLS:+--gate_cells $GATE_CELLS} ${TRANS:+--trans $TRANS} ${TRANS_DELTA:+--trans_delta $TRANS_DELTA} ${PSEUDO_OUT:+--save_pseudo $PSEUDO_OUT --pseudo_frac ${PSEUDO_FRAC:-0.5}} ${LABELS:+--labels $LABELS} ${LF:+--lf_weight $LF} ${LF_MIN:+--lf_min $LF_MIN} ${w:+--weights "${w[@]}"} 2>&1 | grep -E "merging|wrote|Error|error|queries in the pool|pseudo labels|region gate|label-free"
}
mixcv() {   # mixcv <name> <members...>: like mix, for members saved with --cv: scores the held-out split (HOLDOUT=2: the 60/40 split) instead of writing a CSV
  local name=$1; shift; local d=$ROOT/merges/cv_$name w=() a f al wt
  rm -rf "$d"; mkdir -p "$d"
  for a in "$@"; do
    wt=1; f=$a; case "$a" in *=*) wt=${a##*=}; f=${a%=*};; esac
    al=$(basename "$f" .npz); case "$f" in *@*) al=${f%%@*}; f=${f#*@};; esac
    [ -f "$f" ] || { echo "missing $f"; return 1; }
    [ -e "$d/$al.npz" ] && { echo "duplicate member name $al ($f)"; return 1; }
    ln -s "$f" "$d/$al.npz"; [ "$wt" != 1 ] && w+=("$al=$wt")
  done
  CV_LAST=1 py "" scripts/predict_ens.py --merge_dir "$d" --cv ${HOLDOUT:+--holdout $HOLDOUT} --nn_temp ${NN_TEMP:-0.02} --nn_weight ${NN_WEIGHT:-0.7} ${ORIENT:+--orient $ORIENT} ${ORIENT_SIGMA:+--orient_sigma $ORIENT_SIGMA} ${ORIENT_POWER:+--orient_power $ORIENT_POWER} ${VPR:+--vpr $VPR} ${GATE_DIR:+--gate_dir $GATE_DIR} ${GATE:+--gate $GATE} ${GATE_CELLS:+--gate_cells $GATE_CELLS} ${TRANS:+--trans $TRANS} ${TRANS_DELTA:+--trans_delta $TRANS_DELTA} ${PSEUDO_OUT:+--save_pseudo $PSEUDO_OUT --pseudo_frac ${PSEUDO_FRAC:-0.5}} ${LABELS:+--labels $LABELS} ${LF:+--lf_weight $LF} ${LF_MIN:+--lf_min $LF_MIN} ${w:+--weights "${w[@]}"} 2>&1 | grep -E "merging|members [0-9]+ |Error|error|queries in the pool|pseudo labels|region gate|label-free"
}
