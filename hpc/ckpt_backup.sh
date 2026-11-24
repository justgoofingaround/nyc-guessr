#!/bin/bash
# Keeps a second hard link (or copy) of every run's newest checkpoint in runs/<run>/ckpt_bak, once a minute.
# Why: jobs started before the 01:10 fix of 2026-11-19 delete ckpt/ when a run fails (old chain() in lib.sh).
ROOT=/scratch/$USER/nycg
while true; do
  for d in $ROOT/runs/*/; do
    for f in $d/ckpt/state_*.pt; do
      [ -f "$f" ] || continue
      mkdir -p $d/ckpt_bak
      [ "$f" -ef "$d/ckpt_bak/$(basename $f)" ] || ln -f "$f" $d/ckpt_bak/ 2>/dev/null || cp "$f" $d/ckpt_bak/
    done
  done
  sleep 60
done
