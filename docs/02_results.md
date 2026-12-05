# Results
**Project:** COGS 118A Classifier Comparison
**Results source:** `results/*.json` (none yet)
**Version:** v0.2
**Last Updated:** 2026-11-24

---

## 🟢 STATUS — Full sweep complete (216/216 jobs, 2026-11-26)

Data prep ran on yggdrasil 2026-11-16 (§1), but every dataset is now capped at 12,500 rows with Adult left unbalanced (`05` #19, #21) and that server is gone, so `prepare_data.py` must be re-run on the new platform. No classifier has run. Every number in this doc must come from a results file or a script run — no estimates. Superseded numbers stay visible (version table or a note) when anything is re-run. Speed results (§6) added to the plan 2026-11-24.

---

## Run history

| Version | Jobs complete | Change | Date |
|---------|---------------|--------|------|
| v1.0 | 216 / 216 (3 trials) | Trials 2–3 added; same GPU type throughout; trial-1 files unchanged | 2026-11-26 |
| v0.3 | 72 / 216 (trial 1, all cells) | First real sweep on DSMLP; all jobs on one GPU type (RTX PRO 6000 Blackwell Max-Q, MIG slice) | 2026-11-26 |

---

## 1. Dataset summary (after prep) — 🟢 run on DSMLP 2026-11-26

| Dataset | Rows used | Features (after encoding) | % positive | Majority-class baseline | Source rows |
|---------|-----------|---------------------------|------------|-------------------------|-------------|
| Adult | 12,500 | 104 | 24.78% | 75.22% | 45,222 (after dropping missing) |
| Letter | 12,500 | 16 | 50.30% | 50.30% | 20,000 |
| Covertype | 12,500 | 54 | 48.76% | 51.24% | 581,012 |
| HIGGS | 12,500 | 28 | 52.96% | 52.96% | 199,190 (random read of the 11M file) |

> Source: `data/processed/dataset_summary.json` from `src/prepare_data.py`, run on DSMLP 2026-11-26 (12.5k stratified cap, no rebalancing — `05` #19, #23). Training rows per partition: 2,500 / 6,250 / 10,000.
>
> Superseded: the 2026-11-16 yggdrasil run (Adult 45,222 / Letter 20,000 / Covertype 581,012 / HIGGS 1,000,000 used in full or at 100k), and the planned 100k caps and 50/50 balancing (`05` #14, #18).

## 2. Timing test — 🟢 run on DSMLP 2026-11-26

HIGGS, 80/20 (10,000 training rows), trial 1, full grids, 5-fold CV. RTX PRO 6000 Blackwell MIG slice (24 GB). Whole run 15m17s. Source: `results/logs/higgs_*_80_20_trial1.log` (results JSONs on DSMLP, not yet in git).

| Model | Train | Val | Test | Best params | Tune (s) | Fit (s) | Predict (ms / 1k rows) | Job wall time |
|---|---|---|---|---|---|---|---|---|
| TabPFN | 0.8104 | 0.7208 | 0.7316 | — | 92.1 | 3.80 | 3175.08 | 2m43s |
| XGBoost | 0.9102 | 0.7040 | 0.7124 | max_depth 6, n_estimators 128 | 61.0 | 0.22 | 0.72 | 1m06s |
| RF | 1.0000 | 0.7055 | 0.7080 | max_features 8 | 100.2 | 1.71 | 0.63 | 1m46s |
| ANN | 0.7033 | 0.6742 | 0.6872 | hidden (32,), momentum 0.9 | 421.9 | 3.06 | 319.90 | 7m17s |
| SVM | 0.7516 | 0.6659 | 0.6732 | C 100, gamma 0.005 | 105.7 | 0.57 | 1.44 | 1m50s |
| KNN | 1.0000 | 0.6179 | 0.6280 | K 25, distance | 26.5 | 0.00 | 16.44 | 0m32s |

Majority-class baseline (HIGGS): 0.5296.

Findings:
- **Sweep estimate:** ≤ 15.3 min × 36 ≈ 9.2 h upper bound (every job at the 10k size); smaller partitions are faster, so ~5–6 h expected. Fits a 12-h container → **keep 5-fold CV** (no 3-fold fallback).
- **ANN not undertrained (checked 2026-11-26):** `src/ann_check.py` on this split, 2×128 net, 8,000 fit rows / 2,000 held out:

  | Setting | Epochs run | Best epoch | Train | Held-out |
  |---|---|---|---|---|
  | SGD lr 0.01, patience 10 (current) | 31 | 21 | 0.725 | 0.663 |
  | SGD lr 0.01, patience 30 | 51 | 21 | 0.725 | 0.663 |
  | SGD lr 0.05, patience 10 | 20 | 10 | 0.751 | 0.659 |
  | SGD lr 0.1, patience 10 | 14 | 4 | 0.703 | 0.655 |
  | SGD lr 0.1, patience 30 | 34 | 4 | 0.703 | 0.655 |
  | Adam lr 0.001, patience 10 | 17 | 7 | 0.713 | 0.656 |

  Every setting ends at ~0.66 held-out; longer patience finds the same best epoch; higher lr / Adam don't help. Low training accuracy is early stopping keeping pre-overfitting weights, not slow learning. HIGGS at ~8k rows is data-limited for neural nets (smallest net won the timing test). **Settings unchanged.**
- **ANN predict time** inflated by 128-row prediction batches; prediction batch raised to 4,096 (`ANN_PREDICT_BATCH_SIZE`), accuracy unaffected.
- **KNN train accuracy 1.000** is expected with distance weighting (each training point is its own nearest neighbour) — say so in the report.
- **TabPFN predict** is genuinely slow (in-context model re-reads the training set at prediction time) — use in the speed-vs-accuracy section.

## 3. Main results — mean train / val / test accuracy over 3 trials

One table per dataset, rows = classifier, column groups = partition (20/80, 50/50, 80/20), each with Train / Val / Test. To be filled from aggregated results.

## 4. Best hyperparameters

Per classifier × dataset × partition, the selected config in each trial.

## 5. Rankings

Per dataset × partition rank order; overall mean rank.

## 6. Speed — 🟣 [NEW — 2026-11-24]

Per classifier × dataset × partition, median over 3 trials. Definitions in `01` Step 2 (speed measurement).

| Column | Meaning |
|--------|---------|
| Tune (s) | Whole grid search incl. refit |
| Fit (s) | Final model, one training run |
| Predict (ms / 1k rows) | Median of timed repeats on the fixed timing sample |
| Throughput (rows/s) | Same measurement, inverted |

Plus the GPU conditions logged at each job's start, so slow outliers caused by other users' load can be identified. All numbers ⛔ NOT YET RECORDED until the sweep runs.

## 7. Bonus analyses

Rank significance (bootstrap or Friedman / critical-difference), accuracy-vs-speed plot (§6), any optional extras.

## 3. Main results — 3 trials (216 jobs, 2026-11-26)

Source: `results/*_trial{1,2,3}.json` → `python src/aggregate.py` → `results/summary/`. Supersedes the trial-1-only interim tables (v0.3).

Mean over 3 trial(s). Cells: train / val / test accuracy (test ± std when ≥2 trials). Generated by `src/aggregate.py`.

**Adult** (majority-class baseline 0.752)

| Model | 20/80 | 50/50 | 80/20 |
|---|---|---|---|
| Random forest | 0.968 / 0.855 / **0.849** ± 0.003 | 0.904 / 0.857 / **0.855** ± 0.004 | 0.925 / 0.858 / **0.860** ± 0.008 |
| XGBoost | 0.896 / 0.860 / **0.855** ± 0.001 | 0.884 / 0.865 / **0.864** ± 0.003 | 0.884 / 0.867 / **0.869** ± 0.005 |
| SVM (RBF) | 0.881 / 0.840 / **0.842** ± 0.001 | 0.868 / 0.849 / **0.845** ± 0.003 | 0.862 / 0.850 / **0.852** ± 0.004 |
| MLP | 0.857 / 0.840 / **0.836** ± 0.002 | 0.865 / 0.847 / **0.843** ± 0.004 | 0.861 / 0.847 / **0.849** ± 0.009 |
| KNN | 0.893 / 0.833 / **0.830** ± 0.001 | 0.946 / 0.835 / **0.828** ± 0.003 | 0.946 / 0.834 / **0.830** ± 0.010 |
| TabPFN | 0.879 / 0.855 / **0.854** ± 0.002 | 0.873 / 0.860 / **0.856** ± 0.004 | 0.870 / 0.859 / **0.863** ± 0.006 |

**Letter (A–M vs N–Z)** (majority-class baseline 0.503)

| Model | 20/80 | 50/50 | 80/20 |
|---|---|---|---|
| Random forest | 1.000 / 0.919 / **0.924** ± 0.003 | 1.000 / 0.948 / **0.957** ± 0.003 | 1.000 / 0.961 / **0.965** ± 0.001 |
| XGBoost | 1.000 / 0.919 / **0.925** ± 0.004 | 1.000 / 0.952 / **0.957** ± 0.002 | 1.000 / 0.964 / **0.969** ± 0.002 |
| SVM (RBF) | 0.999 / 0.937 / **0.937** ± 0.001 | 1.000 / 0.964 / **0.971** ± 0.001 | 1.000 / 0.974 / **0.977** ± 0.002 |
| MLP | 0.970 / 0.901 / **0.903** ± 0.005 | 0.983 / 0.938 / **0.940** ± 0.007 | 0.989 / 0.951 / **0.956** ± 0.001 |
| KNN | 1.000 / 0.926 / **0.933** ± 0.002 | 1.000 / 0.956 / **0.962** ± 0.002 | 1.000 / 0.965 / **0.968** ± 0.004 |
| TabPFN | 1.000 / 0.956 / **0.959** ± 0.005 | 1.000 / 0.976 / **0.981** ± 0.002 | 1.000 / 0.984 / **0.986** ± 0.001 |

**Covertype** (majority-class baseline 0.512)

| Model | 20/80 | 50/50 | 80/20 |
|---|---|---|---|
| Random forest | 0.992 / 0.797 / **0.792** ± 0.007 | 1.000 / 0.821 / **0.830** ± 0.003 | 1.000 / 0.838 / **0.845** ± 0.008 |
| XGBoost | 0.952 / 0.787 / **0.787** ± 0.002 | 1.000 / 0.817 / **0.825** ± 0.005 | 1.000 / 0.838 / **0.845** ± 0.007 |
| SVM (RBF) | 0.824 / 0.777 / **0.764** ± 0.007 | 0.880 / 0.796 / **0.804** ± 0.004 | 0.899 / 0.821 / **0.821** ± 0.005 |
| MLP | 0.800 / 0.771 / **0.763** ± 0.009 | 0.814 / 0.788 / **0.783** ± 0.004 | 0.843 / 0.800 / **0.798** ± 0.028 |
| KNN | 1.000 / 0.747 / **0.744** ± 0.005 | 1.000 / 0.783 / **0.789** ± 0.005 | 1.000 / 0.804 / **0.806** ± 0.006 |
| TabPFN | 0.934 / 0.807 / **0.819** ± 0.005 | 0.953 / 0.850 / **0.858** ± 0.003 | 0.938 / 0.868 / **0.868** ± 0.014 |

**HIGGS** (majority-class baseline 0.530)

| Model | 20/80 | 50/50 | 80/20 |
|---|---|---|---|
| Random forest | 1.000 / 0.684 / **0.689** ± 0.003 | 1.000 / 0.705 / **0.702** ± 0.006 | 1.000 / 0.709 / **0.713** ± 0.004 |
| XGBoost | 0.896 / 0.685 / **0.687** ± 0.003 | 0.803 / 0.705 / **0.701** ± 0.002 | 0.835 / 0.707 / **0.712** ± 0.006 |
| SVM (RBF) | 0.701 / 0.640 / **0.644** ± 0.005 | 0.765 / 0.663 / **0.663** ± 0.005 | 0.749 / 0.668 / **0.680** ± 0.006 |
| MLP | 0.675 / 0.636 / **0.619** ± 0.012 | 0.696 / 0.657 / **0.662** ± 0.009 | 0.707 / 0.674 / **0.686** ± 0.001 |
| KNN | 0.758 / 0.595 / **0.596** ± 0.003 | 1.000 / 0.613 / **0.615** ± 0.005 | 1.000 / 0.618 / **0.626** ± 0.006 |
| TabPFN | 0.876 / 0.699 / **0.709** ± 0.003 | 0.865 / 0.721 / **0.717** ± 0.007 | 0.828 / 0.721 / **0.732** ± 0.003 |

**Mean rank by test accuracy** (1 = best; over all dataset × partition cells)

| Random forest | XGBoost | SVM (RBF) | MLP | KNN | TabPFN |
|---|---|---|---|---|---|
| 3.00 | 2.67 | 3.58 | 5.33 | 5.17 | 1.25 |

Observations:
- **TabPFN best in 9 of 12 cells**; **XGBoost best in the other 3 (all of Adult)**. Paper ordering for the five paper models holds: boosted trees (XGBoost) ≈ RF > SVM > ANN / KNN.
- **More training data → higher test accuracy in 23 of 24 dataset × model series** (rubric comparison (b)). Only exception: KNN on Adult, flat (0.830 / 0.828 / 0.830). The trial-1 dips (MLP Covertype, TabPFN HIGGS) disappeared with averaging.
- Trial-to-trial spread is small: mean test-accuracy std 0.003–0.008 per model.
- Adult margins over the majority-class baseline (0.752) are the smallest; HIGGS is the hardest problem (best 0.732, baseline 0.530).
- Largest mean train–test gaps: KNN 0.168 (distance weighting → train acc 1.0), RF 0.151 (deep trees); smallest: ANN 0.035, SVM 0.053.

## 4. Ranking significance (bonus)

Blocks = the 12 dataset × partition cells; value = mean test accuracy over 3 trials (Demšar 2006).

| | TabPFN | XGBoost | RF | SVM | KNN | MLP |
|---|---|---|---|---|---|---|
| Mean rank | 1.25 | 2.67 | 3.00 | 3.58 | 5.17 | 5.33 |

- **Friedman test:** χ² = 41.67, p = 6.9e-08 → the models are not all equal.
- **Nemenyi critical difference (α = 0.05):** 2.18 ranks. Significantly different pairs (rank gap > CD): TabPFN vs SVM, KNN, MLP; XGBoost vs KNN, MLP; RF vs MLP. **Not** significant: TabPFN vs XGBoost / RF; XGBoost vs RF vs SVM; RF vs KNN (gap 2.17, just under the CD).
- **Bootstrap rank probabilities** (paper Table 4 format; 1,000 resamples of cells and trials, ranking by mean accuracy): TabPFN 1st 99.9%; XGBoost 2nd 82.6%; RF 3rd 82.3%; SVM 4th 99.6%; MLP 5th 88.4%; KNN 6th 88.4%. Note: by *mean accuracy* MLP edges KNN; by *mean rank* KNN edges MLP — they trade places depending on the summary, consistent with the CD test calling them tied.

Figures: `fig7_bootstrap_ranks`, `fig8_critical_difference`.

## 5. Speed (bonus) — 80/20 split, medians over datasets and trials, one GPU type

| Model | Tune (s) | Final fit (s) | Predict (ms / 1k rows) | Mean test acc (80/20) |
|---|---|---|---|---|
| TabPFN | 104.9 | 3.52 | 3480 | 0.865 |
| XGBoost | 53.8 | 0.52 | 1.73 | 0.857 |
| RF | 84.6 | 1.78 | 0.58 | 0.852 |
| SVM | 52.5 | 0.14 | 1.17 | 0.836 |
| MLP | 307.5 | 5.35 | 80.0 | 0.823 |
| KNN | 29.4 | 0.004 | 15.3 | 0.818 |

TabPFN is the most accurate but ~2,000× slower to predict than RF/XGBoost (it re-reads the training set at prediction time). RF/XGBoost give near-top accuracy at the lowest prediction cost. Source `results/summary/speed_table.csv`; figure `fig5_accuracy_vs_speed`.

Figures (all PNG + PDF in `figures/`): fig1 accuracy vs training share (± 1 std bands), fig2 rank table, fig3 SVM C × gamma heatmaps, fig4 KNN curves, fig5 accuracy vs speed, fig6 Adult confusion matrices, fig7 bootstrap ranks, fig8 critical difference.

## 6. All of the paper's metrics, plus time (added 2026-11-26)

Accuracy, F-score, precision, recall and balanced accuracy come from the sweep's test predictions. ROC area, average precision (APR), break-even point (BEP), lift at 25%, RMS error and cross-entropy (MXE) come from `src/rescore.py` (each job refit with its stored best params on the same split; 216/216 rescored; refit accuracy identical to the sweep for RF, XGBoost, SVM, KNN, TabPFN; MLP mean +0.002, range −0.009 to +0.028). SVM scores = decision values min-max scaled to [0,1] (`05` #25). Source: `results/summary/metric_ranks.csv`, `per_job_metrics.csv`; figure `fig9_metric_rank_table`.

Mean rank over the 12 dataset × split cells (1 = best; errors and times: lower = better):

| Model | ACC | FSC | LFT | ROC | APR | BEP | RMS | MXE | **Mean of 8** | Tune | Fit | Predict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN | 1.25 | 1.25 | 1.50 | 1.17 | 1.25 | 1.25 | 1.17 | 1.17 | **1.25** | 4.25 | 4.83 | 6.00 |
| XGBoost | 2.67 | 2.50 | 2.38 | 2.58 | 2.50 | 2.58 | 2.08 | 2.17 | **2.43** | 2.92 | 2.83 | 2.75 |
| Random forest | 3.00 | 3.17 | 2.33 | 2.75 | 2.75 | 3.08 | 3.00 | 2.92 | **2.88** | 4.75 | 4.58 | 1.00 |
| SVM (RBF) | 3.58 | 3.67 | 4.25 | 3.92 | 3.75 | 3.67 | 6.00 | 5.50 | **4.29** | 2.42 | 2.17 | 2.25 |
| MLP | 5.33 | 5.33 | 4.71 | 4.58 | 4.75 | 5.21 | 4.17 | 3.75 | **4.73** | 5.67 | 5.58 | 5.00 |
| KNN | 5.17 | 5.08 | 5.83 | 6.00 | 6.00 | 5.21 | 4.58 | 5.50 | **5.42** | 1.00 | 1.00 | 4.00 |

- **Over all 8 metrics:** TabPFN > XGBoost > RF > SVM > MLP > KNN. Friedman on each model's mean rank over the 8 metrics per cell: χ² = 49.96, p = 1.4e-09; Nemenyi CD = 2.18.
- **Bootstrap over cells and metrics** (paper Table 4 format; `fig7_bootstrap_ranks`): TabPFN 1st 99.7%; XGBoost 2nd 91.2%; RF 3rd 91.1%; SVM 4th 77.5%; MLP 5th 73.9%; KNN 6th 95.2%. Accuracy-only version moved to `fig7b_bootstrap_ranks_accuracy`.
- **SVM is last on RMS and 5th–6th on cross-entropy** but 4th on the threshold/rank metrics — the paper's finding that uncalibrated SVM outputs are poor probabilities (it fixed this with Platt scaling, which we did not do).
- **MLP gains on the probability metrics** (MXE rank 3.75 vs ACC 5.33): its outputs are reasonable probabilities even where its accuracy trails.
- **KNN is last on ROC/APR** (often K small → coarse scores) and has the worst cross-entropy in several cells.
- **Time:** KNN fastest to tune and fit (fitting stores the data); RF fastest to predict; TabPFN slowest to predict; MLP slowest to tune.

## 7. Bonus analyses tied to lecture themes (added 2026-12-05)

All from saved results (`src/bonus_analysis.py`; no retraining). Tables in `results/summary/`, figures fig10–12.

### 7.1 Generalization gap vs. training size — VC bound (weeks 9–10)

Lecture: test error ≤ train error + a generalization term that **shrinks with more data n** and **grows with model complexity**. Our 3 splits give 3 training sizes (2.5k / 6.25k / 10k rows). Mean train − test accuracy over the 4 datasets (`generalization_gap.csv`, `fig10_generalization_gap`):

| Model | 2.5k | 6.25k | 10k |
|---|---|---|---|
| Random forest | 0.176 | 0.140 | 0.136 |
| XGBoost | 0.122 | 0.085 | 0.081 |
| TabPFN | 0.087 | 0.070 | 0.047 |
| MLP | 0.045 | 0.032 | 0.028 |
| SVM (RBF) | 0.055 | 0.057 | 0.045 |
| KNN | 0.137 | 0.188 | 0.179 |

- The gap falls with n for RF, XGBoost, TabPFN and MLP; SVM is flat then falls. Matches the bound's n term.
- **KNN is the exception, and it's explainable:** with distance weighting its training accuracy is always 1.0 (each point is its own nearest neighbour), so its "gap" is just 1 − test accuracy and says nothing about memorization shrinking. KNN is non-parametric: it *is* its training data. Clearest on HIGGS, where KNN's test accuracy is lowest.
- Complexity term: the most flexible models (RF with deep trees, KNN) have the largest gaps; the most constrained (MLP with early stopping, SVM) the smallest — consistent with the bound's h term.

### 7.2 Wisdom of the crowd — does a vote beat the best model? (week 10, ensembles)

Lecture: a majority vote beats its members **if each beats chance and their mistakes are roughly independent**. Soft vote (average of predicted probabilities) of the 5 models with real probabilities; SVM excluded because its saved scores are min-max-scaled decision values with no 0.5 threshold. 36 test sets (4 datasets × 3 splits × 3 trials). Source `ensemble.csv`, `error_correlation.csv`, `fig11_ensemble_vote`.

- **All 5 (TabPFN in the crowd): vote beats the best single model in 1 of 36** test sets; typically 0.5–2 points worse.
- **Without TabPFN: vote beats the best of the remaining 4 in 18 of 36**, gaining up to ~0.8 points on Letter.
- **Why:** mistakes are strongly correlated — mean pairwise correlation of error indicators **0.56** (RF–XGBoost 0.73, RF–TabPFN 0.69); the most different pair is XGBoost–KNN (0.44). The crowd is not independent, so the lecture's condition fails; and a crowd can't out-vote one member who is clearly better than the rest (TabPFN). When members are closer in skill (the 4 without TabPFN), voting helps about half the time.
- Note RF and XGBoost are themselves ensembles (bagging and boosting of trees) — the lecture's ideas already inside our two strongest classical models.

### 7.3 Accuracy lies on unbalanced data — Adult (week 6)

Adult is 24.8% positive (>50K). Mean over 3 splits × 3 trials at the default threshold; `adult_unbalanced.csv`, `fig12_adult_precision_recall`.

| Model | Accuracy | Sensitivity (recall) | Specificity | Precision | F-score | Best-threshold F (oracle) | Avg. precision |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.863 | 0.629 | 0.940 | 0.775 | 0.694 | 0.721 | 0.814 |
| TabPFN | 0.858 | 0.611 | 0.939 | 0.768 | 0.680 | 0.715 | 0.802 |
| Random forest | 0.855 | 0.603 | 0.937 | 0.761 | 0.673 | 0.709 | 0.784 |
| SVM (RBF) | 0.846 | 0.588 | 0.932 | 0.740 | 0.655 | 0.685 | 0.758 |
| MLP | 0.842 | 0.612 | 0.918 | 0.712 | 0.658 | 0.687 | 0.746 |
| KNN | 0.829 | 0.520 | 0.931 | 0.714 | 0.602 | 0.660 | 0.705 |
| Dummy: always ≤50K | 0.752 | 0 | 1 | — | 0 | — | — |
| Dummy: always >50K | 0.248 | 1 | 0 | 0.248 | 0.397 | — | — |

- Accuracies of 83–86% look strong, but every model **misses 37–48% of >50K earners** (sensitivity 0.52–0.63) while catching ~93% of ≤50K. The always-≤50K dummy already scores 75% accuracy with zero recall.
- **XGBoost beats TabPFN on Adult on every metric**, including average precision — consistent with XGBoost winning all three Adult cells by accuracy.
- Moving the threshold to the best-F point would raise F by ~0.03–0.06 for every model. ⚠️ That column picks the threshold **on the test set**, so it's an upper bound, not a fair score; a fair version would tune the threshold on validation data.

### 7.4 Framings for the report (no new numbers)

- **Parametric vs. non-parametric explains the speed results (week 9).** KNN and TabPFN keep the training set and consult it at every prediction (KNN searches it; TabPFN attends over it in-context), so prediction cost grows with training size: TabPFN ~3,500 ms and KNN ~15 ms per 1k rows. RF, XGBoost, SVM and the MLP compress the data into fixed parameters and predict in ~0.6–80 ms per 1k rows. (SVM's support vectors make it partly non-parametric, but with few of them it stays fast.)
- **Occam's razor vs. scale (lecture 1).** Classical ML prefers the simpler model for the same training fit; Tu noted large modern models flip this — bigger generalizes better. TabPFN, a large pretrained transformer, has the best test accuracy *and* a smaller generalization gap than RF/XGBoost at every training size (§7.1) on small tabular data: a direct example of the modern regime, and the core of the novelty argument.

