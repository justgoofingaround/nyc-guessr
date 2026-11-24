#!/bin/bash
# Runs on the interactive GPU node once the e1/e2 runs are done: two more gentle fine-tuning variants (fold 0).
source /scratch/$USER/nycg/code/hpc/lib.sh
while pgrep -u $USER -f 'finetune_ge[o].py' >/dev/null; do sleep 10; done
chain 0 g_f m956 '{"backbone": "pe_l", "freeze_blocks": 4, "lp_epochs": 40, "seed": 1, "epochs": 2, "locs_fixed": 64, "fold": 0, "eval_every": 1, "eval_steps": 100, "lr": 2e-05, "lr_head": 2e-05, "w_con": 0}' &
chain 1 g_h m957 '{"backbone": "pe_l", "freeze_blocks": 4, "lp_epochs": 40, "seed": 1, "epochs": 2, "locs_fixed": 64, "fold": 0, "eval_every": 1, "eval_steps": 100, "lr": 3e-06, "lr_head": 1e-05}' &
wait
