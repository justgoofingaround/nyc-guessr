# How the ensemble members were built

The final ensemble (`ensemble/mix_s9.sh`, "s9a") has 111 members. Each member is an `.npz` file holding test
predictions (cell probabilities and retrieval embeddings). All of them are made by
`train/predict_ens.py` (heads on cached features) or `core/finetune_geo.py` (end-to-end fine-tunes). Commands
run on the cluster through `py <gpu> ...` from `hpc/lib.sh` (cwd `$ROOT/code`; data in `$ROOT/data`, features in
`$ROOT/features`).

## 1. Features (`extract/`)

```bash
# 8x8 token grids of six frozen pretrained backbones (name=backbone@px)
py 0 extract/extract_feats.py pe_l_448g8=pe_l@448 dv3_512g8=dinov3_l@512 dv2_518g8=dinov2_l@518 --grid 8
py 1 extract/extract_feats.py pe_g_448g8=pe_g@448 clip_h_378g8=clip_h_dfn@378 sclip_336g8=streetclip@336 --grid 8
# tokens of a FINE-TUNED backbone (loads the bb. weights of a finished fine-tune)
py 0 extract/extract_feats.py pe_l_448g8_ft3=pe_l@448 --grid 8 --weights pe_l_448g8_ft3=$ROOT/runs/p_pel448_g8_ps3/ckpt/final_pe_l_448_all_s2.pt
# street-grid orientation fingerprint and MegaLoc place-recognition descriptors (used by the decoder)
py '' extract/orient.py train test
py 0  extract/vpr_feats.py train test
```

## 2. Members (`train/`)

| family (folder under `$ROOT`) | what | weight in the mix |
|---|---|---|
| `bundle/v9/full_frozen/m0..m11` | heads on 4x4 token grids of StreetCLIP, DINOv2-L, DINOv3-L, PE-L, PE-G, CLIP-H (`predict_ens.py --models ...`) | x1 |
| `bundle/v10`, `v11` m101, m102 | PE-L@336 fine-tuned end to end (`core/finetune_geo.py`) | x3 |
| `runs/p_*` m201-m253 | PE-L / DINOv2 / DINOv3 fine-tunes (LP-FT, 4-11 epochs); m231+ also train on pseudo-labelled test photos | x2-x3 |
| `frozen/six8_full_ps{1,2,4,5}` | six-backbone 8x8 heads, self-trained on test pseudo labels of rounds 1-5 | x2 |
| `frozen/six8ft3_full_ps6`, `six8ftb_full_ps6` | six-backbone heads on fine-tuned tokens | x2 |
| `frozen/sb_*_ps6` | single-backbone heads (PE-L / DINOv3 fine-tuned tokens, PE-G) | x4-x8 |

Example commands (the exact member numbers and label files are in `ensemble/mix_s9.sh`):

```bash
M="pe_l_448g8 dv3_512g8 dv2_518g8 pe_g_448g8 clip_h_378g8 sclip_336g8"
# six-backbone heads trained on train + the most confident 75% of the test photos (pseudo labels of round 5)
py 0 train/predict_ens.py --models $M --members 36 37 38 --test_cpu --pseudo $ROOT/pseudo/test_r5_f75.npz --save_dir $ROOT/frozen/six8_full_ps5
# single-backbone head on fine-tuned PE-L tokens
py 0 train/predict_ens.py --models pe_l_448g8_ft3 --members 0 1 --pseudo $ROOT/pseudo/test_r6_f75.npz --save_dir $ROOT/frozen/sb_pel_ft3_ps6
# fine-tune (recipe JSON; see hpc/jobs/finetune_example.sbatch)
chain 0 p_pel448_g8_ps3 m241 '{"backbone": "pe_l", "size": 448, "grid": 8, "lp_epochs": 40, "epochs": 4, "lr": 1e-05, "lr_head": 2e-05, "freeze_blocks": 0, "fold": -1, "pseudo": "'$ROOT'/pseudo/test_r3_f75.npz"}'
```

Pseudo labels for round k come from the previous ensemble:
`PSEUDO_OUT=$ROOT/pseudo/test_rk_f75.npz PSEUDO_FRAC=0.75 mix <name> <members...>` (the 75% most confident test
photos; never train on 100% of them, because such heads only repeat the labels).

## 3. Ensemble decode (`ensemble/`)

`mix` (in `hpc/lib.sh`) links the members into one folder and runs `train/predict_ens.py --merge_dir`. Every
member's candidates are weighted: train-point neighbours and cell centres, re-weighted by the orientation
fingerprint (`ORIENT=10`) and the MegaLoc similarity (`VPR=4`). The answer is the weighted geometric median.
`ensemble/mix_s9.sh` is the member list of the final ensemble.
