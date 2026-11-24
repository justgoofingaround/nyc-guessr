# nyc-guessr

CS-GY 6643 (NYU) Project 4, Kaggle "NYCGuessr": given four street-view photos (N/E/S/W), predict the borough and
the GPS point. Score = 0.10 · borough macro-F1 + 0.90 · max(0, 1 − mean_km / 5).

**Final submission: [`submissions/sub_sp6_0.78391.csv`](submissions/sub_sp6_0.78391.csv), public LB 0.78391.**

All the code is in [`code/`](code). It is plain Python with no cluster-specific parts, so it runs on Google Colab
from a Drive folder.

## Repository

```
code/                       all the code (flat; scripts import each other directly)
  geo_features.py           paths (NYCG_ROOT) and image loading
  geo_heads.py              heads, geo-cells, distance / score, geometric-median decode
  finetune_geo.py           end-to-end backbone fine-tuning
  run_ft.py                 fine-tune driver: <run>/recipe.json -> finetune_geo.py
  extract_feats.py          token features of pretrained / fine-tuned backbones
  orient.py                 street-grid orientation fingerprint
  vpr_feats.py              MegaLoc place-recognition descriptors (+ megaloc_model.py)
  predict_ens.py            trains heads (members) and decodes an ensemble of members
  members_s9a.py            the final ensemble: member files and weights
  mk_sheets.py              2x2 photo sheets for the reader
  reader_gate_json_sp.py    reader answers -> gate inputs
  mk_reader_gate_sp.py      gate member: borough + location of the reader's answer
  apply_reader.py           rule-based replacements from the reader's answers
  make_sp6.py               runs the final step end to end -> submissions/sub_sp6.csv
reader/                     PROMPT.txt, test123_map.json (sheet -> test row), answers/ (4,000 reader answers)
submissions/                sub_sp6_0.78391.csv
colab_sp6.ipynb             Colab notebook: mount Drive, install, run make_sp6.py
MEMBERS.md                  how the 111 ensemble members were trained
```

## Pipeline

1. **Features:** 8×8 token grids per view from PE-core-L/G, DINOv2-L, DINOv3-L, CLIP-H and StreetCLIP, plus the
   same for fine-tuned backbones. Two extra decode signals: an orientation fingerprint and MegaLoc descriptors.
2. **Members:** ViewFusion heads trained on cached tokens with soft geographic cell targets and a contrastive
   retrieval embedding, plus end-to-end fine-tunes. Later rounds self-train on the most confident 75% of test
   predictions. See [`MEMBERS.md`](MEMBERS.md).
3. **Ensemble ("s9a"):** every member proposes candidates (retrieved train points and cell centres), re-weighted
   by orientation and place-recognition similarity. The prediction is the weighted geometric median.
4. **Reader:** the four views of each of the 4,000 least-confident test samples go into one 2×2 sheet. Claude, a
   pretrained model used zero-shot, answers the fixed prompt `reader/PROMPT.txt` with JSON: text read, borough
   probabilities, lat/lon, basis (text / landmark / style) and confidence. It sees only the image: no web access
   and no other data.
5. **Final ("sp6")**, in `make_sp6.py`:
   - **Gate:** each candidate is multiplied by `P_reader(borough) · (floor + (1 − floor) · exp(−d / λ))`, where
     d is its distance to the reader's point. (λ km, floor) is (1, 0.03) for text/landmark answers, (2, 0.2) for
     style answers with high/medium confidence, and borough-only otherwise.
   - **Replace:** if the reader cites text or a landmark, with high/medium confidence and p(borough) ≥ 0.75, its
     point and borough replace the prediction (830 rows).

## Run on Colab

1. Upload this repository to Drive, e.g. `MyDrive/nyc-guessr`.
2. Create the data folder `MyDrive/nycguessr` (`NYCG_ROOT`):
   ```
   data/       train.csv, sample_submission.csv, train/, test/      (competition data)
   features/   orient_{train,test}.npy, vpr_megaloc_{train,test}.npy (from orient.py / vpr_feats.py)
   bundle/  runs/  frozen/                                         (ensemble members, see MEMBERS.md)
   ```
3. Open `colab_sp6.ipynb` and run all cells, or:
   ```bash
   export NYCG_ROOT=/content/drive/MyDrive/nycguessr
   pip install -r requirements.txt
   python code/members_s9a.py      # checks the members are there (111)
   python code/make_sp6.py         # -> submissions/sub_sp6.csv
   ```
The decode runs on the CPU, in a few minutes and needs about 23 GB of RAM (Colab High-RAM). Training members needs a GPU.

**Checks:** `make_sp6.py` gives the same member list as the original recipe, and its gate inputs and replacement
step reproduce `sub_sp6_0.78391.csv` byte for byte (`--base_csv` runs only that last step).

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
