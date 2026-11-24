#!/bin/bash
# kaggle_submit.sh <csv path> "<description>"   -> uploads one submission through the Kaggle tab in Orca's browser
# kaggle_submit.sh --scores [N]                  -> prints the N most recent submissions with their public scores
# Needs a signed-in Kaggle tab (id in ~/.kaggle_tab).
K=$(cat ~/.kaggle_tab); URL="https://www.kaggle.com/competitions/nycguessr-cs-gy-6643-fall-26/submissions"
cd ~
scores() {
  orca goto --page $K --url "$URL" --json >/dev/null; sleep 8
  orca exec --page $K --command "read" --json | python3 -c "
import json,sys,re
c=json.load(sys.stdin)['result']['content']; i=c.find('Recent'); c=c[max(i,0):]
n=0
for m in re.finditer(r'(\S+\.csv)', c):
    t=c[m.end():m.end()+600]; j=t.find('check_circle'); t=t[:j] if j>=0 else t
    sc=re.search(r'(?<![0-9.])[01]\.[0-9]{3,5}(?![0-9])', t); st=re.search(r'Pending|Running|Error|Complete', t)
    print(sc.group(0) if sc else (st.group(0) if st else '?'), m.group(1)); n+=1
    if n>=int(sys.argv[1]): break
" "${1:-8}"
}
if [ "$1" = "--scores" ]; then scores "${2:-8}"; exit; fi
F="$1"; D="$2"; [ -f "$F" ] || { echo "no such file: $F"; exit 1; }
python3 - "$F" <<'PY' || exit 1
import csv, math, sys
rows = list(csv.DictReader(open(sys.argv[1])))
ok = len(rows) == 7908 and {int(r["sample_id"]) for r in rows} == set(range(7908)) and all(math.isfinite(float(r["latitude"])) and math.isfinite(float(r["longitude"])) for r in rows) \
     and list(rows[0].keys()) == ["sample_id", "borough", "latitude", "longitude"]
print("local check:", "OK" if ok else "PROBLEM", len(rows), "rows"); sys.exit(0 if ok else 1)
PY
orca goto --page $K --url "$URL" --json >/dev/null; sleep 6
SP=$(orca snapshot --page $K --interactive | grep 'button "Submit Prediction"' | grep -o 'ref=e[0-9]*' | cut -d= -f2)
[ -n "$SP" ] || { echo "no Submit Prediction button (signed out?)"; exit 1; }
orca click --page $K --element @$SP --json >/dev/null; sleep 4
S=$(orca snapshot --page $K --interactive)
echo "$S" | grep -o 'You have [0-9]* submissions remaining[^"]*' | head -1
B=$(echo "$S" | grep 'button "Browse Files"' | grep -o 'ref=e[0-9]*' | cut -d= -f2); DS=$(echo "$S" | grep 'textbox "Submission Description"' | grep -o 'ref=e[0-9]*' | cut -d= -f2)
orca upload --page $K --element @$B --files "$F" --json | grep -o '"uploaded": [0-9]*'; sleep 3
orca fill --page $K --element @$DS --value "$D" --json >/dev/null; sleep 1
R=$(orca snapshot --page $K --interactive | grep 'button "Submit"' | grep -o 'ref=e[0-9]*' | tail -1 | cut -d= -f2)
orca click --page $K --element @$R --json | grep -o '"ok": true'; sleep 25; scores 3
