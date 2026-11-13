# Kaggle comp 4 — NYCGuessr: street view → borough + GPS

CS-GY 6643 (NYU) Project 4. Spec: `project4_kaggle.pdf`. Opens Mon 2026-11-09 08:00, due Mon 2026-11-23 23:59. 5 submissions/day.
One sample = 4 street-view photos facing north/east/south/west. Predict `borough` (Bronx, Brooklyn, Manhattan, Queens, Staten Island) and `latitude`, `longitude`.

## Metric (memorise, don't re-read the PDF)
`score = 0.10 * borough macro-F1 + 0.90 * max(0, 1 - mean_haversine_km / 10)`. GPS mean error is everything; city-centre baseline ≈ 12 km ≈ score 0.
Train 11,864 samples (Queens 39%, Brooklyn 24%, Manhattan 15%, Bronx 15%, Staten Island 7%), test 7,908. Images `img_XXXXXX_{north,east,south,west}.jpg`.
Submission: `sample_id` (int 0–7907), `borough` (exact strings), `latitude`, `longitude`; exactly 7,908 rows.
Rules: pretrained weights allowed, external data NOT allowed (no OSM/street tables/extra imagery).

## Results so far
| version | approach | val | leaderboard |
|---|---|---|---|
| v1 | convnext_tiny fine-tuned end to end, 200 cells, kNN blend | 0.476 (5.54 km) | 0.47658 |
| v2 | StreetCLIP+DINOv2-L global feats, ViewFusion head + contrastive (150 m positives), 512 cells, 3 seeds, geomedian of cells ∪ 32-NN | 0.674 (1 fold, 3.47 km) | 0.72886 |
| v3 | as v2 but CLS + 4x4 patch-grid tokens per view (streetclip_grid@336 + dinov2_l_grid@336), 1024 cells, tau 0.5, nn_weight 0.5 | 0.728 (1 fold, 2.91 km) | 0.77420 |
| v4 | as v3 + dinov3_l_grid@384 + pe_l_grid@336, PCA-512 each (unwhitened), nn_weight 0.7 | 0.751 (1 fold, 2.66 km) | 0.80347 |
Leaderboard top (2026-11-11): 0.86139 ⇒ mean error ≈ 1.45 km. That is the target.
| v5 | v4 features, 8-member ensemble, each member own cells (768/1024/1536) + seed, geomedian over union (`predict_ens.py` in scratchpad) | 0.784 (6 members) | 0.80683 |
| v6 | v5 recipe, 6 members, + pe_g_grid@448 (PE-core-G 1.9B, extracted on Colab A100 via `colab_extract_pe_g.ipynb`), PCA 512, test feats on CPU (`--test_cpu`) | 0.7736 (1 member; 4m was 0.7543) | 0.81838 |
| v7 | v6 + siglip2_g_grid@384 (SigLIP2 giant, Colab), 6 members | 0.7789 (1 member) | 0.81556 (worse than v6) |
Lesson from v7: single-member CV deltas of ±0.005 are seed noise (same config gave 0.7457 and 0.7515); don't spend a submission on them — confirm with a 3-member CV ensemble first.
Backbone single-member CV (768 cells, seed 0): 4m 0.7543, +clip_h_dfn 0.7644, +pe_g 0.7736, +pe_g+dfn@pca384 0.7704. PE-G at 448 does not fit the 8 GB GPU (0.1 img/s); CLIP-H 378 extracts locally at ~16 img/s but the extractor got OOM-killed twice (close Chrome).
CV/LB gap: v4's CV 0.751 was single-seed but its submission was a 3-seed ensemble (≈0.775 CV-equivalent), so the real ensemble CV→LB gap is ≈ +0.025. Target ensemble CV ≈ 0.835 for 0.861.
Tried, no gain: pseudo-labelling test, whitened PCA, 60 epochs, decode hedging (cell temp/top-k), learned pair re-ranker (memorises), DISK+LightGlue inlier re-ranking (AUC 0.57 vs cosine 0.71), fine-tuning StreetCLIP last 8 blocks 5 ep (`finetune_streetclip.py`: features CV 0.559 vs frozen 0.689).
Error analysis (v4 fold 0): 7.4% of samples with >10 km error carry 52% of total error (wrong-borough confusions); <1 km samples carry only 9%. Gains must come from fewer gross errors, not finer neighbour matching.
Data facts: locations are nodes of an exact 100 m grid (lat step 0.0008983°); ~65% of nodes have a grid neighbour in train. No leaks (ids random, no EXIF).

## Approach (v2, in progress)
Frozen pretrained ViT features cached once → small heads trained in minutes with 5-fold CV → decode by weighted geometric median of (top geo-cells ∪ retrieved training neighbours), which directly minimises expected distance.

## Files
- `geo_features.py` — resumable feature extraction (StreetCLIP ViT-L/14@336, DINOv2 ViT-L/14@224) → `features/<model>_<split>.npy` [N, 4 views, 2048] fp16 = [CLS, mean patch]. Run standalone: `python -u geo_features.py streetclip dinov2_l`. Throughput: StreetCLIP 38 img/s (~35 min all), DINOv2 100 img/s (~13 min).
- `geo_heads.py` — km frame, haversine/score, k-means cells, `ViewFusion` head (view tokens + small transformer, soft geographic cell targets), `geometric_median`, `knn`, `decode`, `borough_from_xy`.
- `nyc_streetview_geolocation.ipynb` — the pipeline notebook (to be regenerated for v2).
- `submissions/` — scored CSVs, named with their leaderboard score.
- Data (D:, C: is short on space): `D:\Computer Vision\Kaggle Competition 4\data` with `train.csv` (sample_id, image_north..image_west, borough, latitude, longitude), `sample_submission.csv`, `train/`, `test/`, all 640×640. Train and test ids both start at 0: always resolve images inside the split folder.
- Features `D:\...\Kaggle Competition 4\features`, HF model cache `D:\...\Kaggle Competition 4\hf_cache`, old v1 outputs `D:\...\outputs`.

## Environment
- Windows 11, Python 3.12.10, torch 2.14.0+cu126, timm 1.0.30, transformers 5.22. RTX 4060 Laptop 8 GB. 16 GB RAM, often <2 GB free when Chrome is open: avoid multi-process DataLoaders, use thread pools for I/O.
- Windows spawn: any script using multiprocessing needs an `if __name__ == "__main__":` guard.
- GPU health check before long runs: `nvidia-smi`. "GPU access blocked by the operating system" = Windows blocked the GPU after a driver reset; only a reboot fixes it.
- Long jobs: launch in a separate window (`Start-Process powershell -ArgumentList '-NoExit','-Command',...`) so they survive the Claude session.
- `Tee-Object` logs are UTF-16; read them with PowerShell, not grep.
- No `jupyter nbconvert`; headless: `$env:PYTHONUTF8="1"; jupyter execute nb.ipynb --output out.ipynb`.
- Kaggle CLI 2.2.5 installed. rtk hook installed globally.

## Conventions
- Trust the facts above; don't re-probe the environment unless a command fails.
- Report CV `score / mean_km / macro_f1` only; no progress bars or dataframe dumps in replies.
- Use Grep/Glob/Read tools over recursive shell listings.

<!-- rtk-instructions v2 -->
# Command output

Command output here is condensed to save tokens, keeping every signal and
dropping costly noise. Treat it as the complete result: run commands
normally, and batch related commands into one call to avoid extra turns.
Truncated results state their recovery path in their own output. Re-run a
command as `rtk bypass <cmd>` only when its result is unusable: empty when
output was clearly expected, contradicting its exit code, or garbled.
<!-- /rtk-instructions -->
