# bash $ROOT/mixq.sh <worker id>   mix-queue worker for a GPU node (the leaderboard mixes need ~40 GB RAM each: the 23 GB CPU node is killed by the OOM killer).
# Runs the mixes listed in $ROOT/mixq.list, one per line:  <name> <shell assignments for tmp_mk_s11.sh>   e.g.   s12a LF=0.1 X7="0 1 2"
# Each name runs once (lock folder merges/.mixq/<name>); the list may grow while workers run; a worker ends when no line is left.
# WAIT="<file> ..." in the assignments: wait (at most 40 min) until these files exist under $ROOT before the mix starts.
source /scratch/$USER/nycg/code/hpc/lib.sh; cd $ROOT; mkdir -p merges/.mixq; export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
while :; do
  got=""
  while read -r name envs; do
    [ -n "$name" ] || continue; case "$name" in \#*) continue;; esac
    mkdir merges/.mixq/$name 2> /dev/null || continue
    got=1; echo "[mix $1] $name start $(date +%H:%M): $envs"
    ( eval "$envs"; n=0; for f in $WAIT; do while [ ! -f $ROOT/$f ] && [ $n -lt 120 ]; do sleep 20; n=$((n + 1)); done; done
      NAME=$name; source $ROOT/tmp_mk_s11.sh ) > logs/mk_$name.log 2>&1 < /dev/null
    echo "[mix $1] $name exit $? $(date +%H:%M) $(grep -h wrote logs/mk_$name.log | cut -c1-120)"
    break
  done < mixq.list
  [ -n "$got" ] || break
done
