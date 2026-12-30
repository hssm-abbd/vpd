# Reproduction of Lee & Lee (Appl. Sci. 2023, 13, 3571)

Code and empirical reproduction for:

> **Ji-Na Lee and Ji-Yeoun Lee**, *"An Efficient SMOTE-Based Deep Learning Model for Voice Pathology Detection"*, *Applied Sciences*, 2023, 13(6), 3571. DOI: `10.3390/app13063571`.

## Contents

- [features.py](features.py) — Discovers the exact SVD cohort (`687` normal, `1354` unique pathological speakers with all three normal-pitch vowels `/a_n/`, `/i_n/`, `/u_n/` at 50 kHz, 16-bit mono; `6,123` WAVs total) and caches 20th-order MFCC and LPC frame sequences (`391,127` frames) under `data/svd_features_50k.npz` (gitignored).
- [models.py](models.py) — PyTorch `PaperCNN` (4× `Conv2d(3×3)` with `64, 64, 32, 32` filters + `ReLU` + 4× `MaxPool2d(2×2)` + `Dropout(0.3)` + `Linear(512)` + `ReLU` + `Linear(2)`), `PaperFNN` (2 hidden layers + `ReLU` + `Linear(2)`), paper metric definitions (`Normal = positive class`, Eqs. 1–5 / Table 3), and published target dictionaries (Tables 4–5, Figures 7–10).
- [experiments.py](experiments.py) — Runs both:
  1. **`paper_leaky` protocol** (follows Figure 1 & Section 2.2): oversamples the full dataset (`687 + 1354 -> 1354 + 1354`, `k=4`, `random_state=42`) *before* 70%/30% stratified splitting.
  2. **`leak_free` protocol**: splits the real `2,041` speakers *first* (70%/30%), fits `StandardScaler` and oversampling strictly on the training split, and evaluates on the untouched imbalanced test split.
- [visualize.py](visualize.py) — Generates Figures 5–10 style plots and a multi-metric comparison chart under `results/figures_<tag>/`.

## How to Run

From the repository root (`h:\dev\vpd`), using the project `.venv` (which now includes `imbalanced-learn==0.14.2` added via `uv add imbalanced-learn`):

```powershell
# 1. Extract & cache 50 kHz MFCC/LPC features (~3 min on CPU, one-time)
.venv\Scripts\python.exe -m src.dl.smote_vpd.features

# 2. Run FNN (10 splits, ~22 min on 2-core CPU)
.venv\Scripts\python.exe -u -m src.dl.smote_vpd.experiments `
  --tag fnn_10split --representation vowels_3ch --target-t 16 --time-mode interp `
  --lpc-key lpc_pre --protocols paper_leaky leak_free --models FNN `
  --n-splits 10 --epochs 100 --batch-size 64 --lr-fnn 0.001 --scaling standard --threads 4

# 3. Run CNN (1 split on CPU ~24 min; use --n-splits 10 on a CUDA GPU — auto-detected)
.venv\Scripts\python.exe -u -m src.dl.smote_vpd.experiments `
  --tag cnn_1split --representation vowels_3ch --target-t 16 --time-mode interp `
  --lpc-key lpc_pre --protocols paper_leaky leak_free --models CNN `
  --n-splits 1 --epochs 100 --batch-size 128 --lr-cnn 0.001 --momentum 0.9 `
  --dropout 0.3 --scaling standard --threads 4

# 4. Merge results and generate all figures (Figs. 5-10 + metrics gap)
.venv\Scripts\python.exe -m src.dl.smote_vpd.visualize --tag repro_full --merge fnn_10split cnn_1split
```

Full results are stored in [results/repro_full_summary.csv](results/repro_full_summary.csv) and [results/repro_full_details.json](results/repro_full_details.json), and plots in [results/figures_repro_full/](results/figures_repro_full/).

## Results Summary

All runs below use the shared speaker tensor `vowels_3ch` `(2041, 3, 20, 16)` (three normal-pitch vowels stacked as channels, 20 MFCC or pre-emphasized LPC coefficients, 16 linearly interpolated time steps), `StandardScaler` fit strictly on `X_train`, `k_neighbors=4`, `random_state=42`, `epochs=100`, `SGD(momentum=0.9)`, and **Normal (label `0`) as the positive class** (matching Table 3).

### Table 4 — Imbalanced SVD (no oversampling)

| Model | Feature | Paper Acc | Repro Acc | Paper Rec | Repro Rec | Paper Spec | Repro Spec | Paper G | Repro G | Paper F1 | Repro F1 | Splits | Train Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FNN | MFCC | 72.96% | 73.80% ± 0.44% | 0.43 | 0.56 | 0.88 | 0.83 | 0.62 | 0.68 | 0.51 | 0.59 | 10 | 0.0142 |
| FNN | LPC | 71.34% | 70.24% ± 1.22% | 0.35 | 0.48 | 0.90 | 0.82 | 0.56 | 0.62 | 0.45 | 0.52 | 10 | 0.0162 |
| CNN | MFCC | 72.31% | 69.00% | 0.44 | 0.23 | 0.87 | 0.92 | 0.62 | 0.46 | 0.51 | 0.34 | 1 | 0.5238 |
| CNN | LPC | 66.94%* | 66.39% | 0.27 | 0.00 | 0.95 | 1.00 | 0.51 | 0.00 | 0.40 | 0.00 | 1 | 0.5916 |

\*Figure 10a reports `66.94%`, whereas Figure 7d's own confusion matrix `(TP=56, FN=150, FP=20, TN=388)` computes to `(56+388)/614 = 72.31%`.

### Table 5 — Oversampled SVD (Published vs Paper-Protocol Leaky vs Leak-Free)

| Model | Feature | Oversampler | Paper Acc | Leaky Repro Acc | Leak-Free Acc | Leakage Gap | Paper F1 | Leaky F1 | Leak-Free F1 | Splits |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FNN | MFCC | SMOTE | 84.89% | 83.35% ± 0.81% | 73.88% ± 0.74% | **−9.47 pts** | 0.85 | 0.84 | 0.60 | 10 |
| FNN | MFCC | ADASYN | 69.53% | 83.79% ± 0.96% | 74.11% ± 0.75% | **−9.68 pts** | 0.69 | 0.85 | 0.61 | 10 |
| FNN | MFCC | Borderline-SMOTE | 85.01% | 84.00% ± 1.55% | 74.11% ± 0.83% | **−9.89 pts** | 0.85 | 0.85 | 0.61 | 10 |
| FNN | LPC | SMOTE | 91.52% | 81.13% ± 1.63% | 70.08% ± 1.44% | **−11.05 pts** | 0.91 | 0.82 | 0.54 | 10 |
| FNN | LPC | ADASYN | 91.15% | 81.35% ± 1.11% | 70.20% ± 1.57% | **−11.15 pts** | 0.91 | 0.82 | 0.54 | 10 |
| FNN | LPC | Borderline-SMOTE | 90.79% | 81.02% ± 1.80% | 69.92% ± 1.50% | **−11.10 pts** | 0.90 | 0.82 | 0.54 | 10 |
| CNN | MFCC | SMOTE | 87.96% | 79.95% | 70.15% | **−9.80 pts** | 0.88 | 0.80 | 0.64 | 1 |
| CNN | MFCC | ADASYN | 79.36% | 77.33% | 72.92% | **−4.41 pts** | 0.80 | 0.81 | 0.59 | 1 |
| CNN | MFCC | Borderline-SMOTE | 81.94% | 79.21% | 68.68% | **−10.53 pts** | 0.82 | 0.81 | 0.64 | 1 |
| CNN | LPC | SMOTE | **98.89%** | 69.62% | 69.17% | −0.45 pts† | 0.99 | 0.74 | 0.54 | 1 |
| CNN | LPC | ADASYN | 93.61% | 72.17% | 65.25% | −6.92 pts | 0.93 | 0.75 | 0.57 | 1 |
| CNN | LPC | Borderline-SMOTE | 98.28% | 71.46% | 69.66% | −1.80 pts† | 0.98 | 0.75 | 0.56 | 1 |

†Under `SGD(lr=0.001, momentum=0.9, bs=128)` for 100 epochs, `PaperCNN` on LPC was not fully converged (`loss = 0.47–0.50`). A separate converged `Adam(lr=1e-3, 40 epochs)` probe on the same tensor (`train loss = 0.001–0.014`) confirmed the same ceiling and leakage gap: `LPC` raw `75.03–77.74%` leaky vs `65.74–68.52%` leak-free; `MFCC` `78.84–80.07%` leaky vs `72.10–74.06%` leak-free.

## Key Reproduction Findings

1. **Oversampling before splitting drives the reported accuracy jump (data leakage).**
   - Paper Figure 1, Section 2.2, and balanced test confusion matrices (Figures 8–9 sum to `407 + 407 = 814`, i.e., 30% of the already-oversampled `2,708` dataset) confirm oversampling happened *before* train/test splitting — despite citing Vandewiele et al. [20] warning against this exact pitfall.
   - Across all 10 FNN splits, moving oversampling inside the training fold drops accuracy by **9.5–11.2 points**, back to the imbalanced baseline (`73.80%` → `73.88–74.11%` on MFCC; `70.24%` → `69.92–70.20%` on LPC).
   - A 1-NN geometry check on `vowels_3ch (T=32)` showed **99.5% (MFCC) to 100.0% (LPC)** of synthetic normal test samples sit closest to a normal training sample at **~2× smaller Euclidean distance** than real normal samples (`d ≈ 10.6–11.9` vs `21.6–24.9`). Under `SVC(C=100)`, recall is `96.6–98.1%` on synthetic normal test points vs only `73.0–75.0%` on real normal test points.
2. **The `LPC >> MFCC` inversion and `98.89%` (`LPC + SMOTE + CNN`) headline did not reproduce.**
   - Across every tested representation (`mean_20`, `mean_60`, `stats_120`, `vowels_3ch` with `T=16/32/64/128`, `interp` vs zero-`pad`, raw vs pre-emphasized LPC, frame-level), scaling, optimizer, and classifier (`PaperFNN`, `PaperCNN`, `MLP`, `SVC(RBF, C=10/100)`, `RandomForest`, `ExtraTrees`, `1-NN`, `LogisticRegression`), `MFCC` consistently outperformed `LPC` on SVD, and no speaker-level model exceeded `84.5%` on leaky `LPC + SMOTE` (clean ceiling: `~70–74%` LPC, `~74–78%` MFCC).
   - Frame-level random splitting with SMOTE (mixing frames of the same speaker across splits) produced even larger inflation (`MFCC`: `88.45%` leaky vs `66.25%` speaker-disjoint; `LPC_pre`: `79.34%` vs `62.79%`) — still well below `98.89%`.
3. **Methodological omissions & internal inconsistencies in the paper:**
   - Unspecified how variable-length 3-vowel 20-D frame matrices are collapsed into 2,041 speaker samples compatible with both FNN and 2D CNN;
   - Missing FNN hidden-layer widths, batch size, SGD momentum value, feature scaling/normalization, and CNN padding;
   - CNN output layer text states "four neurons" (carry-over typo from Lee 2021 [38]);
   - Section 3.1 describes 70%/30% splits as "10-fold cross-validation";
   - Figures 5–6 plot ~85,000 frame values while Table 1 lists 687/1,354 speakers;
   - No source code is publicly released;
   - Figure 10a (`66.94%`) disagrees with Figure 7d's confusion matrix (`72.31%`), and p.9 prose swaps FNN/CNN labels relative to Figure 10a.
