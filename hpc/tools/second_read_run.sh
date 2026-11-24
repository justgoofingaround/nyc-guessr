#!/bin/bash
# Runs the second readers (headless Claude Code, one per prompt, all in parallel) on the sheets made by second_read_prep.py.
# Each reader may only Read the sheets and Write its answer file. ~2-4 min; ~140K tokens per reader (9 readers ~1.2M).
# usage: bash hpc/tools/second_read_run.sh [work_dir=~/nycg_second]      (optional: MODEL=<model> to pick the model)
W=${1:-$HOME/nycg_second}; cd "$W" || exit 1; mkdir -p logs
for p in prompts/p_*.txt; do
  b=$(basename $p .txt); [ -s "answers_${b#p_}.json" ] && { echo "skip $b (answers exist)"; continue; }
  claude -p "$(cat $p)" --allowedTools Read Write --disallowedTools Bash Edit WebFetch WebSearch ${MODEL:+--model $MODEL} > logs/$b.log 2>&1 &
  echo "started $b"; sleep 2
done
wait
echo "done. answer files: $(ls answers_*.json 2>/dev/null | wc -l) of $(ls prompts/p_*.txt | wc -l); answers: $(cat answers_*.json 2>/dev/null | grep -o '"id"' | wc -l) of $(ls sheets | wc -l)"
echo "re-run this command to retry only the missing ones; then: .venv/bin/python hpc/tools/apply_second.py (from the repo)"
