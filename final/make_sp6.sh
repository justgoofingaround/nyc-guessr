#!/bin/bash
# Rebuilds the final submission sp6 (public LB 0.78391) from the trained ensemble members on the cluster and the reader answers.
#   bash final/make_sp6.sh [name=sp6]          (run from the repo root on the laptop; ~5 min)
# Needs: a live control session on the cluster (hpc/ctl_launch.py launch / connect -> job id in ~/.ood_ctl_job) and this repo
# deployed as $ROOT/code on the cluster, with the members listed in ensemble/mix_s9.sh present under $ROOT.
# Steps:
#   1. reader answers -> per-row borough probabilities + reader point + answer kind (final/reader_gate_json_sp.py, laptop)
#   2. cluster: gate member P = P_reader(borough) * (floor + (1 - floor) * exp(-d / lam)) (final/mk_reader_gate_sp.py),
#      then the s9a ensemble decoded with that gate (ensemble/mix_s9.sh, no query pool) -> submissions/<name>_base.csv
#   3. laptop: replace rows where the reader cites text / a landmark with high / medium confidence and p(borough) >= 0.75
#      (final/apply_reader.py) -> submissions/sub_<name>.csv
set -e
NAME=${1:-sp6}; R=${CLUSTER_ROOT:-/scratch/ay3140/nycg}   # same as ROOT in hpc/ood.py
JOB=$(cat ~/.ood_ctl_job); PY=${PY:-python3}
SP_EV=${SP_EV:-1,0.03}    # text / landmark answers: (lambda km, floor)
SP_HM=${SP_HM:-2,0.2}     # style answers, confidence high / medium
SP_LO=${SP_LO:-0}         # style answers, confidence low: borough only
MAP=reader/test123_map.json; ANS='reader/answers/test1_answers_*.json'
mkdir -p build submissions; rm -f build/gate_${NAME}_*.json
$PY final/reader_gate_json_sp.py $MAP "$ANS" build/gate_$NAME
for f in build/gate_${NAME}_*.json final/mk_reader_gate_sp.py; do
  case $f in final/*) dst=$R/code/$f;; *) dst=$R/vlm/$(basename $f);; esac
  out=$(python3 hpc/ood.py put $f $dst 2>&1 | tail -1); echo "$out" | cut -c1-110
  echo "$out" | grep -q -- "-> OK" || { echo "UPLOAD FAILED for $f"; exit 1; }
done
RUN=$(python3 hpc/ood.py run "export SP_EV=$SP_EV SP_HM=$SP_HM SP_LO=$SP_LO; py '' final/mk_reader_gate_sp.py \$ROOT/gates/$NAME \$ROOT/vlm/gate_${NAME}_*.json 2>&1 | tail -1; (NAME=${NAME}_base TR= WS=2 GATE_DIR=\$ROOT/gates/$NAME GATE=1 GATE_CELLS=1 source \$ROOT/code/ensemble/mix_s9.sh) 2>&1 | grep -E 'region gate|checks ok|Error|error' | cut -c1-200; rm -rf \$ROOT/gates/$NAME \$ROOT/vlm/gate_${NAME}_*.json" --wait 590 --job $JOB 2>&1 | grep -v "^put " || true)
echo "$RUN" | cut -c1-220
echo "$RUN" | grep -q "checks ok" || { echo "CLUSTER STEP FAILED (output above)"; exit 1; }
python3 hpc/ood.py get $R/submissions/${NAME}_base.csv submissions/${NAME}_base.csv | tail -1 | cut -c1-80
[ -s submissions/${NAME}_base.csv ] || { echo "DOWNLOAD FAILED"; exit 1; }
$PY final/apply_reader.py submissions/${NAME}_base.csv submissions/sub_$NAME.csv $MAP "$ANS"
