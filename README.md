# nyc-guessr

CS-GY 6643 (NYU) Project 4, Kaggle "NYCGuessr": given four street-view photos (N/E/S/W), predict the borough and
the GPS point. Score = 0.10 · borough macro-F1 + 0.90 · max(0, 1 − mean_km / 5).

**Final submission: [`submissions/sub_sp6_0.78391.csv`](submissions/sub_sp6_0.78391.csv), public LB 0.78391.**

## Pipeline

```
4 photos ──► extract/   token features of pretrained ViTs, orientation fingerprint, MegaLoc descriptors
         ──► train/     111 members: heads on frozen / fine-tuned tokens, end-to-end fine-tunes, self-training on test pseudo labels
         ──► ensemble/  weighted candidates (train neighbours + cell centres) → geometric median            ("s9a")
         ──► reader/    Claude reads the 4,000 least-confident test samples zero-shot (signs, landmarks, style)
         ──► final/     reader gate on the ensemble's candidates + rule-based replacements                     ("sp6")
```

1. **Features** (`extract/`): 8×8 token grids per view from PE-core-L/G, DINOv2-L, DINOv3-L, CLIP-H, StreetCLIP,
   and the same for fine-tuned backbones. Two extra decode signals: a street-grid orientation fingerprint from
   line segments (`orient.py`) and MegaLoc place-recognition descriptors (`vpr_feats.py`).
2. **Members** (`train/`): ViewFusion heads (`core/geo_heads.py`) trained on cached tokens with soft geographic
   cell targets and a contrastive retrieval embedding (`predict_ens.py`), plus end-to-end fine-tunes
   (`core/finetune_geo.py`). Later rounds add the most confident 75% of test predictions as pseudo labels. See
   [`train/MEMBERS.md`](train/MEMBERS.md).
3. **Ensemble** (`ensemble/mix_s9.sh`): every member proposes candidates (retrieved train points and cell
   centres), re-weighted by orientation and place-recognition similarity. The prediction is the weighted geometric
   median, which minimises expected distance.
4. **Reader** (`reader/`): the four views of each of the 4,000 least-confident test samples go into one 2×2 sheet
   (`mk_sheets.py`). Claude, a pretrained model used zero-shot, answers the fixed prompt `PROMPT.txt` with JSON:
   text read, borough probabilities, lat/lon, basis (text / landmark / style) and confidence. It sees only the
   image: no web access and no other data. The answers are in `reader/answers/`.
5. **Final** (`final/`):
   - **Gate:** each ensemble candidate is multiplied by
     `P_reader(borough) · (floor + (1 − floor) · exp(−d / λ))`, where d is its distance to the reader's point.
     (λ km, floor) is (1, 0.03) for text/landmark answers, (2, 0.2) for style answers with high/medium
     confidence, and borough-only otherwise. The gate only reweights the model's own candidates.
   - **Replace:** if the reader cites text or a landmark, with high/medium confidence and p(borough) ≥ 0.75, its
     point and borough replace the prediction (830 rows).

## Reproduce sp6

```bash
python3 hpc/ctl_launch.py launch     # CPU control session on NYU HPC (burst OOD); wait ~2 min until it runs
python3 hpc/ctl_launch.py connect
bash final/make_sp6.sh                                                    # -> submissions/sub_sp6.csv (~5 min)
```

The laptop-side steps are checked: `final/apply_reader.py` on the ensemble output reproduces
`sub_sp6_0.78391.csv` byte for byte.

## Results (public LB)

| submission | change | LB |
|---|---|---|
| s9a | image ensemble only | 0.76647 |
| r1 | + 56 reader replacements | 0.77103 |
| r3b | + reader borough gate | 0.77773 |
| r7 | 4,000 answers, 830 replacements | 0.78166 |
| sp1 | + location gate (λ, floor = 1.5, 0.1 / 3, 0.4) | 0.78336 |
| **sp6** | **location gate (1, 0.03 / 2, 0.2)** | **0.78391** |

These did not help: replacing the model's confident rows (0.78013), self-training on reader-corrected labels,
more cross-fitted heads, and a stronger gate (0.78376).

## Layout

```
core/        geo_features.py  geo_heads.py  finetune_geo.py       shared library
extract/     extract_feats.py  orient.py  vpr_feats.py  megaloc_model.py
train/       predict_ens.py (heads + ensemble decode)  run_ft.py (fine-tune driver)  MEMBERS.md
ensemble/    mix_s7.sh  mix_s9.sh                                 member lists and weights
reader/      PROMPT.txt  mk_sheets.py  test123_map.json  answers/
final/       reader_gate_json_sp.py  mk_reader_gate_sp.py  apply_reader.py  make_sp6.sh
hpc/         lib.sh (Slurm helpers: py, mix, chain)  ood.py / ctl_launch.py / jt.sh (cluster control)  jobs/
submissions/ sub_sp6_0.78391.csv
```

Data, features, member files and photo sheets are not in the repo. They live on the cluster under `$ROOT`.
