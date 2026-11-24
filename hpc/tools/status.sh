#!/bin/bash
# status.sh [run ...]  -> one line per run from its newest run_*.log on the cluster (through the OOD file API; needs VPN)
cd "$(dirname "$0")/../.."
RUNS=${@:-e1_pel336_base e2_pel336_nocon l_lr3e5 l_lr1e5 l_b96 l_ld9 v19a_f0 v19a_all v19b_f0 v19b_all v19c_f0 v19c_all}
for r in $RUNS; do
  t=""; for i in 3 2 1; do t=$(python3 hpc/tools/ood.py get /scratch/ay3140/nycg/runs/$r/run_$i.log --tail 6000 2>/dev/null) && break; done
  [ -z "$t" ] && { echo "$r: (no log yet)"; continue; }
  ep=$(echo "$t" | grep -E "^epoch" | tail -1); st=$(echo "$t" | grep -E "step [0-9]+/" | tail -1 | sed 's/^ *//')
  cv=$(echo "$t" | grep -E "^CV fold|^members 1|^wrote" | tail -2 | tr '\n' ' ')
  bad=$(echo "$t" | grep -c -E "WARNING|ROLLBACK|ABORT")
  echo "$r: ${ep:-no epoch yet} || $st || guard events in tail: $bad ${cv:+|| $cv}"
done
