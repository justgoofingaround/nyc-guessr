# nyc-guessr

CS-GY 6643 (NYU) Project 4, Kaggle "NYCGuessr": four street-view photos (N/E/S/W) → borough + GPS.
Score = 0.10 · borough macro-F1 + 0.90 · max(0, 1 − mean_km / 5).

**Final submission: `submissions/sub_sp6_0.78391.csv` (public LB 0.78391).**

## Final pipeline (sp6)

1. **Image model ensemble (base, "s9a").** Frozen and fine-tuned pretrained backbones (PE-core-L/G, DINOv2/v3,
   SigLIP2, StreetCLIP) → token features → ViewFusion heads (`geo_heads.py`) trained on the train set, plus
   self-trained heads on pseudo-labels. The members are combined by `scripts/predict_ens.py`: weighted candidates
   (train points and cell centres) → geometric median. The member list and weights are in `hpc/mix/tmp_mk_s9.sh`
   (`NAME=... TR= WS=2 source tmp_mk_s9.sh`, run on the HPC CPU node, ~2 min).
2. **Pretrained vision-language reading of the 4,000 least confident test samples.** Each sample's 4 views go
   into one 2×2 sheet (`scripts/mk_sheets.py`). Claude reads it zero-shot with the fixed prompt `reader/PROMPT.txt`:
   only the image, no web or other data. Answers are in `reader/test1_answers_*.json`; the sheet ↔ row key is
   `reader/test123_map.json`. Validated beforehand on held-out train queries (`reader/blind*_answers_*.json`,
   `hpc/tools/score_blind.py`).
3. **Reader gate on the ensemble's candidates** (`scripts/mk_reader_gate_sp.py`, `hpc/tools/reader_gate_json_sp.py`).
   Every candidate is multiplied by
   `P_reader(borough) · (floor + (1 − floor) · exp(−d / λ))`, where d = distance to the reader's point.
   (λ, floor) per answer kind:
   - text/landmark evidence: (1 km, 0.03)
   - style, high/medium confidence: (2 km, 0.2)
   - style, low confidence: borough only

   This only reweights the model's own candidates.
4. **Replacement** (`hpc/tools/apply_reader.py`): where the reader cites text/landmark, has high/medium confidence
   and its own borough probability is ≥ 0.75, its point and borough replace the prediction (830 rows).

One command reproduces it, given the cluster state (features and trained heads):

```bash
SP_EV=1,0.03 SP_HM=2,0.2 bash hpc/tools/reader_round_sp.sh sp6   # -> submissions/sub_sp6.csv
```

## Leaderboard ladder (metric /5)

| submission | change | public LB |
|---|---|---|
| s9a | image ensemble only | 0.76647 |
| r1 | + 56 reader replacements | 0.77103 |
| r3b | + reader borough gate | 0.77773 |
| r7 | 4,000 answers, 830 replaced | 0.78166 |
| sp1 | + location gate (1.5, 0.1 / 3, 0.4) | 0.78336 |
| **sp6** | **location gate (1, 0.03 / 2, 0.2)** | **0.78391** |

What did not help: self-training on reader-corrected labels, replacing confident rows (r8 0.78013), more
cross-fitted heads, and a stronger gate (sp7 0.78376).

## Layout

- `geo_features.py`, `geo_heads.py`, `finetune_*.py`: features, heads, fine-tuning
- `scripts/`: studies, ensembling (`predict_ens.py`), sheets, gates
- `hpc/`: Slurm jobs and mix recipes for the NYU HPC (burst OOD); `hpc/tools/`: round scripts, submission helpers
- `reader/`: prompt, reader answers, maps (photo sheets are not included)
- `CLAUDE.md`: the full research log

Data, features, model weights and photo sheets are not in the repo (see `.gitignore`).
