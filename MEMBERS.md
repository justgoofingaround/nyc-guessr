# How the ensemble members were built

The final ensemble ("s9a", [`code/members_s9a.py`](code/members_s9a.py)) has 111 members. Each member is an
`.npz` file of test predictions (cell probabilities and retrieval embeddings) under `$NYCG_ROOT`. They come from
`code/predict_ens.py` (heads on cached features) or `code/finetune_geo.py` (end-to-end fine-tunes). All commands
run from the repository root with `NYCG_ROOT` set (see the README). Training needs a GPU (an A100 on Colab).

## 1. Features

```bash
# 8x8 token grids of six frozen pretrained backbones (name=backbone@px)
python code/extract_feats.py pe_l_448g8=pe_l@448 dv3_512g8=dinov3_l@512 dv2_518g8=dinov2_l@518 --grid 8
python code/extract_feats.py pe_g_448g8=pe_g@448 clip_h_378g8=clip_h_dfn@378 sclip_336g8=streetclip@336 --grid 8
# tokens of a FINE-TUNED backbone (loads the backbone weights of a finished fine-tune)
python code/extract_feats.py pe_l_448g8_ft3=pe_l@448 --grid 8 --weights pe_l_448g8_ft3=$NYCG_ROOT/runs/p_pel448_g8_ps3/ckpt/final_pe_l_448_all_s2.pt
# decode signals: street-grid orientation fingerprint, MegaLoc place-recognition descriptors
python code/orient.py train test
python code/vpr_feats.py train test
```

## 2. Members

| family (folder under `$NYCG_ROOT`) | what | weight |
|---|---|---|
| `bundle/v9/full_frozen/m0..m11` | heads on 4x4 token grids of StreetCLIP, DINOv2-L, DINOv3-L, PE-L, PE-G, CLIP-H | x1 |
| `bundle/v10`, `v11` (m101, m102) | PE-L@336 fine-tuned end to end | x3 |
| `runs/p_*` (m201-m254) | PE-L / DINOv2 / DINOv3 fine-tunes (linear probe, then the full network for 4-11 epochs); m231+ also train on pseudo-labelled test photos | x2-x3 |
| `frozen/six8_full_ps{1,2,4,5}` | six-backbone 8x8 heads, self-trained on test pseudo labels of rounds 1-5 | x2 |
| `frozen/six8ft3_full_ps6`, `six8ftb_full_ps6` | six-backbone heads on fine-tuned tokens | x2 |
| `frozen/sb_*_ps6` | single-backbone heads (PE-L / DINOv3 fine-tuned tokens, PE-G) | x4-x8 |

```bash
M="pe_l_448g8 dv3_512g8 dv2_518g8 pe_g_448g8 clip_h_378g8 sclip_336g8"
# six-backbone heads trained on train + the most confident 75% of the test photos (round-5 pseudo labels)
python code/predict_ens.py --models $M --members 36 37 38 --test_cpu --pseudo $NYCG_ROOT/pseudo/test_r5_f75.npz --save_dir $NYCG_ROOT/frozen/six8_full_ps5
# single-backbone heads on fine-tuned PE-L tokens
python code/predict_ens.py --models pe_l_448g8_ft3 --members 0 1 --pseudo $NYCG_ROOT/pseudo/test_r6_f75.npz --save_dir $NYCG_ROOT/frozen/sb_pel_ft3_ps6
# a fine-tune: the recipe goes in <run>/recipe.json, run_ft.py turns it into finetune_geo.py arguments
mkdir -p $NYCG_ROOT/runs/p_pel448_g8_ps3
echo '{"backbone": "pe_l", "size": 448, "grid": 8, "lp_epochs": 40, "lp_aug": 2, "epochs": 4, "lr": 1e-05, "lr_head": 2e-05,
       "layer_decay": 1.0, "freeze_blocks": 0, "fold": -1, "seed": 2, "locs": [48, 40, 32], "mix": 0,
       "pseudo": "'$NYCG_ROOT'/pseudo/test_r3_f75.npz"}' > $NYCG_ROOT/runs/p_pel448_g8_ps3/recipe.json
OUT=$NYCG_ROOT/runs/p_pel448_g8_ps3 MEMBER=m241 python code/run_ft.py
```

**Pseudo labels.** Labels for round k come from the previous ensemble: `predict_ens.py --merge_dir <members>
--save_pseudo $NYCG_ROOT/pseudo/test_rk_f75.npz --pseudo_frac 0.75` keeps the 75% most confident test photos.
Never train on 100% of them: such heads only repeat the labels.

## 3. Ensemble decode

`code/make_sp6.py` links the members listed in `members_s9a.py` into one folder and runs
`predict_ens.py --merge_dir`:
- Every member proposes candidates: retrieved train points and cell centres.
- Candidates are re-weighted by the orientation fingerprint (`--orient 10`), MegaLoc similarity (`--vpr 4`) and
  the reader gate.
- The answer is the weighted geometric median.
