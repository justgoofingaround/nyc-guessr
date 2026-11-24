#!/bin/bash
# Like reader_round.sh (the r7 recipe), but the gate also uses the reader's LOCATION (scripts/mk_reader_gate_sp.py), not only its borough.
# usage: [SP_EV=lam,floor] [SP_HM=lam,floor] [SP_LO=lam,floor] bash hpc/tools/reader_round_sp.sh <name>
#   run from the repo; needs a live control session id in ~/.ood_ctl_job; writes submissions/sub_<name>.csv (~5 min). Stops on any failure.
set -e
NAME=$1; [ -n "$NAME" ] || { echo "usage: bash hpc/tools/reader_round_sp.sh <name>"; exit 1; }
MAP=reader/test123_map.json; R=/scratch/ay3140/nycg; JOB=$(cat ~/.ood_ctl_job)
SP_EV=${SP_EV:-1.5,0.1}; SP_HM=${SP_HM:-3,0.4}; SP_LO=${SP_LO:-0}
GATE_ANS=${GATE_ANS:-test1_answers_[0-3]*.json}   # answers used by the GATE; GATE_ANS='test1_answers_*.json' = every read photo (t_0000-t_5839)
echo "name $NAME | control job $JOB | SP_EV=$SP_EV SP_HM=$SP_HM SP_LO=$SP_LO | GATE_ANS=$GATE_ANS"
rm -rf reader/snap_$NAME reader/snapg_$NAME; mkdir -p reader/snap_$NAME reader/snapg_$NAME
cp reader/test1_answers_[0-3]*.json reader/snap_$NAME/        # REPLACEMENTS: always only t_0000-t_3999 (the r7 answers)
cp reader/$GATE_ANS reader/snapg_$NAME/                       # GATE answers
rm -f reader/gate_${NAME}_*.json
.venv/bin/python hpc/tools/reader_gate_json_sp.py $MAP "reader/snapg_$NAME/test1_answers_*.json" reader/gate_$NAME
for f in reader/gate_${NAME}_*.json scripts/mk_reader_gate_sp.py; do                 # small uploads; stop if one fails
  case $f in scripts/*) dst=$R/code/$f;; *) dst=$R/vlm/$(basename $f);; esac
  out=$(python3 hpc/tools/ood.py put $f $dst 2>&1 | tail -1); echo "$out" | cut -c1-110
  echo "$out" | grep -q -- "-> OK" || { echo "UPLOAD FAILED for $f: check the VPN, reload the OOD portal tab, then run this again"; exit 1; }
done
RUN=$(python3 hpc/tools/ood.py run "export SP_EV=$SP_EV SP_HM=$SP_HM SP_LO=$SP_LO; py '' scripts/mk_reader_gate_sp.py \$ROOT/gates/$NAME \$ROOT/vlm/gate_${NAME}_*.json 2>&1 | tail -1; (NAME=${NAME}_base TR= WS=2 GATE_DIR=\$ROOT/gates/$NAME GATE=1 GATE_CELLS=1 source tmp_mk_s9.sh) 2>&1 | grep -E 'region gate|checks ok|Error|error' | cut -c1-200; rm -rf \$ROOT/gates/$NAME \$ROOT/vlm/gate_${NAME}_*.json" --wait 590 --job $JOB 2>&1 | grep -v "^put " || true)
echo "$RUN" | cut -c1-220
echo "$RUN" | grep -q "checks ok" || { echo "CLUSTER STEP FAILED (output above). If it says 'no watcher answered': python3 hpc/tools/ctl_launch.py connect, then run this again"; exit 1; }
python3 hpc/tools/ood.py get $R/submissions/${NAME}_base.csv submissions/${NAME}_base.csv | tail -1 | cut -c1-80
[ -s submissions/${NAME}_base.csv ] || { echo "DOWNLOAD FAILED: submissions/${NAME}_base.csv missing"; exit 1; }
.venv/bin/python hpc/tools/apply_reader.py submissions/${NAME}_base.csv submissions/sub_$NAME.csv $MAP "reader/snap_$NAME/test1_answers_*.json"
echo "compared with r7:"; .venv/bin/python hpc/tools/cmp_sub.py submissions/sub_$NAME.csv submissions/sub_r7_0.78166.csv | tail -1
