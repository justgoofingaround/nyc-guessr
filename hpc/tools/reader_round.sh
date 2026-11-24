#!/bin/bash
# One round of the reading route: all reader answers -> region gate on the cluster -> gated decode of the s9a members (no query pool) -> replacements -> CSV.
# usage: bash hpc/tools/reader_round.sh <name> [map.json]   (run from the repo; needs the control job id in ~/.ood_ctl_job; env ANS = answer-file glob)
set -e
NAME=$1; MAP=${2:-reader/test123_map.json}; R=/scratch/ay3140/nycg; JOB=$(cat ~/.ood_ctl_job)
ANS=${ANS:-test1_answers_[0-3]*.json}   # default: only answers for t_0000-t_3999 (the uncertain photos; the r7 recipe). ANS="test1_answers_*.json" = all
mkdir -p reader/snap_$NAME && cp reader/$ANS reader/snap_$NAME/
.venv/bin/python hpc/tools/reader_gate_json.py $MAP "reader/snap_$NAME/test1_answers_*.json" reader/gate_$NAME.json
python3 hpc/tools/ood.py put reader/gate_$NAME.json $R/vlm/gate_$NAME.json | tail -1 | cut -c1-100
python3 hpc/tools/ood.py run "py '' scripts/mk_reader_gate.py \$ROOT/vlm/gate_$NAME.json \$ROOT/gates/$NAME 2>&1 | tail -1; (NAME=${NAME}_base TR= WS=2 GATE_DIR=\$ROOT/gates/$NAME GATE=1 GATE_CELLS=1 source tmp_mk_s9.sh) 2>&1 | grep -E 'region gate|checks ok' | cut -c1-200; rm -rf \$ROOT/gates/$NAME" --wait 590 --job $JOB | grep -v "^put " | cut -c1-200
python3 hpc/tools/ood.py get $R/submissions/${NAME}_base.csv submissions/${NAME}_base.csv | tail -1 | cut -c1-80
.venv/bin/python hpc/tools/apply_reader.py submissions/${NAME}_base.csv submissions/sub_$NAME.csv $MAP "reader/snap_$NAME/test1_answers_*.json"
