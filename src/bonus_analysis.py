"""Bonus analyses tied to COGS 118A lecture themes. Reads saved results only
(no model is retrained). Run after src/aggregate.py.

1. Generalization gap vs. training size (VC bound, weeks 9-10):
   test error <= train error + a term that shrinks with more data n and grows
   with model complexity. Our 3 splits give 3 training sizes per dataset.
   -> results/summary/generalization_gap.csv, figures/fig10_generalization_gap

2. Wisdom of the crowd (ensembles lecture, week 10): a majority vote helps
   when members beat chance AND make roughly independent mistakes. Vote the
   models' saved test scores; measure how correlated their mistakes are.
   SVM is left out: its saved scores are min-max scaled decision values, so
   0.5 is not its decision threshold (rescore.py docstring).
   -> results/summary/ensemble.csv, error_correlation.csv,
      figures/fig11_ensemble_vote

3. Accuracy on unbalanced data (week 6): Adult is 24.8% positive. Dummy
   baselines, sensitivity / specificity / precision / recall at the default
   threshold, and precision-recall curves from the saved scores.
   -> results/summary/adult_unbalanced.csv, figures/fig12_adult_precision_recall

Usage:
    python src/bonus_analysis.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from aggregate import (DATASET_LABELS, MODEL_COLORS, MODEL_LABELS,  # noqa: E402
                       MODEL_MARKERS, PART_LABELS, SUMMARY_DIR, TEXT, TEXT2,
                       save)

SCORES = C.RESULTS_DIR / "scores"
PROB_MODELS = ["rf", "xgboost", "ann", "knn", "tabpfn"]      # have real probabilities
TRIALS = range(1, C.N_TRIALS + 1)


def load_scores(d, m, p, t):
    z = np.load(SCORES / f"{d}_{m}_{p}_trial{t}.npz")
    return z["y_true"].astype(int), z["score"].astype(float)


# ---------------------------------------------------------------- 1. gap
def generalization_gap() -> None:
    raw = [json.loads(f.read_text()) for f in sorted(C.RESULTS_DIR.glob("*_trial*.json"))]
    df = pd.DataFrame([{k: r[k] for k in ["dataset", "model", "partition", "trial",
                                          "n_train", "train_acc", "test_acc"]} for r in raw])
    df["gap"] = df.train_acc - df.test_acc
    g = (df.groupby(["dataset", "model", "partition"])
         .agg(n_train=("n_train", "first"), train_acc=("train_acc", "mean"),
              test_acc=("test_acc", "mean"), gap=("gap", "mean"), gap_std=("gap", "std"))
         .reset_index())
    g.to_csv(SUMMARY_DIR / "generalization_gap.csv", index=False, float_format="%.4f")

    x = [C.PARTITIONS[p] * C.N_ROWS["adult"] for p in C.PARTITIONS]   # 2500, 6250, 10000
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0), sharey=True)
    panels = [("mean", "Mean of 4 datasets")] + [(d, DATASET_LABELS[d].split(" (")[0])
                                                 for d in C.DATASETS]
    for ax, (key, title) in zip(axes, panels):
        sub = g if key == "mean" else g[g.dataset == key]
        for m in C.MODELS:
            s = (sub[sub.model == m].groupby("partition")["gap"].mean()
                 .reindex(list(C.PARTITIONS)))
            ax.plot(x, s.values, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], lw=2,
                    ms=5, markeredgecolor="white", markeredgewidth=0.8,
                    label=MODEL_LABELS[m])
        ax.set_title(title)
        ax.set_xticks(x, ["2.5k", "6.25k", "10k"])
        ax.set_xlabel("Training rows")
        ax.axhline(0, color=TEXT2, lw=0.8)
    axes[0].set_ylabel("Train acc − test acc")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Generalization gap shrinks with more training data for 5 of 6 models "
                 "(VC bound: the gap term falls as n grows)", fontsize=10, y=1.03)
    fig.tight_layout()
    save(fig, "fig10_generalization_gap")

    mean = g.pivot_table(index="model", columns="partition", values="gap")[list(C.PARTITIONS)]
    print("gap (mean over datasets):\n", mean.round(3).to_string())


# ---------------------------------------------------------------- 2. ensemble
def ensemble() -> None:
    rows, corr_sum, corr_n = [], np.zeros((5, 5)), 0
    for d, p, t in itertools.product(C.DATASETS, C.PARTITIONS, TRIALS):
        S, y = {}, None
        for m in PROB_MODELS:
            y, S[m] = load_scores(d, m, p, t)
        pred = {m: (S[m] >= 0.5).astype(int) for m in PROB_MODELS}
        acc = {m: float((pred[m] == y).mean()) for m in PROB_MODELS}
        no_t = [m for m in PROB_MODELS if m != "tabpfn"]

        def soft(ms):
            return float(((np.mean([S[m] for m in ms], axis=0) >= 0.5) == y).mean())

        def hard(ms):
            return float(((np.mean([pred[m] for m in ms], axis=0) > 0.5) == y).mean())

        best_m = max(acc, key=acc.get)
        best_nt = max(no_t, key=lambda m: acc[m])
        rows.append({"dataset": d, "partition": p, "trial": t,
                     "best_single": acc[best_m], "best_single_model": best_m,
                     "vote_soft_5": soft(PROB_MODELS), "vote_hard_5": hard(PROB_MODELS),
                     "best_single_without_tabpfn": acc[best_nt],
                     "best_model_without_tabpfn": best_nt,
                     "vote_soft_4_without_tabpfn": soft(no_t),
                     "vote_hard_4_without_tabpfn": hard(no_t),
                     **{f"acc_{m}": acc[m] for m in PROB_MODELS}})
        err = np.stack([(pred[m] != y).astype(float) for m in PROB_MODELS])
        corr_sum += np.corrcoef(err)
        corr_n += 1
    r = pd.DataFrame(rows)
    r.to_csv(SUMMARY_DIR / "ensemble.csv", index=False, float_format="%.4f")
    corr = pd.DataFrame(corr_sum / corr_n, index=PROB_MODELS, columns=PROB_MODELS)
    corr.to_csv(SUMMARY_DIR / "error_correlation.csv", float_format="%.3f")

    # cell means for the figure
    cell = r.groupby(["dataset", "partition"]).mean(numeric_only=True).reset_index()
    cell["d5"] = cell.vote_soft_5 - cell.best_single
    cell["d4"] = cell.vote_soft_4_without_tabpfn - cell.best_single_without_tabpfn
    cell = cell.set_index(["dataset", "partition"]).loc[
        [(d, p) for d in C.DATASETS for p in C.PARTITIONS]].reset_index()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.6),
                                  gridspec_kw={"width_ratios": [2.2, 1]})
    xs = np.arange(len(cell))
    ax.axhline(0, color=TEXT2, lw=1)
    ax.plot(xs, cell.d5 * 100, "o", color=MODEL_COLORS["tabpfn"], ms=7,
            markeredgecolor="white", label="All 5 vs. best single (TabPFN in the crowd)")
    ax.plot(xs, cell.d4 * 100, "s", color=MODEL_COLORS["rf"], ms=7,
            markeredgecolor="white", label="4 without TabPFN vs. best of those 4")
    ax.set_xticks(xs, [PART_LABELS[p] for p in cell.partition], fontsize=7.5)
    for k, d in enumerate(C.DATASETS):
        ax.text(k * 3 + 1, 1.01, DATASET_LABELS[d].split(" (")[0],
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.5)
        if k:
            ax.axvline(k * 3 - 0.5, color="#e6e6e6", lw=1)
    ax.set_ylabel("Vote accuracy − best single (points)")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("Soft majority vote vs. the best member (mean of 3 trials)", fontsize=9.5,
                 pad=22)

    v = corr.values
    im = ax2.imshow(v, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax2.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if v[i, j] > 0.6 else TEXT)
    labels = [MODEL_LABELS[m] for m in PROB_MODELS]
    ax2.set_xticks(range(5), labels, rotation=30, ha="right", fontsize=7.5)
    ax2.set_yticks(range(5), labels, fontsize=7.5)
    ax2.grid(False)
    ax2.set_title("How correlated their mistakes are\n(0 = independent, 1 = identical)",
                  fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig11_ensemble_vote")

    off = v[np.triu_indices(5, 1)]
    print(f"vote beats best single: {(r.vote_soft_5 > r.best_single).sum()}/{len(r)}; "
          f"without TabPFN: {(r.vote_soft_4_without_tabpfn > r.best_single_without_tabpfn).sum()}"
          f"/{len(r)}; mean error correlation {off.mean():.3f}")


# ---------------------------------------------------------------- 3. Adult
def adult_unbalanced() -> None:
    raw = [json.loads(f.read_text()) for f in sorted(C.RESULTS_DIR.glob("adult_*_trial*.json"))]
    rows = []
    for r in raw:
        (tn, fp), (fn, tp) = r["confusion_matrix"]["rows_true_cols_pred"]
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        y, s = load_scores("adult", r["model"], r["partition"], r["trial"])
        p_, r_, _ = precision_recall_curve(y, s)
        f = 2 * p_ * r_ / np.clip(p_ + r_, 1e-12, None)
        rows.append({"model": r["model"], "partition": r["partition"], "trial": r["trial"],
                     "accuracy": r["test_acc"], "sensitivity_recall": sens,
                     "specificity": spec, "precision": prec,
                     "f1_default_threshold": 2 * prec * sens / (prec + sens),
                     "f1_best_threshold_oracle": float(f.max()),
                     "average_precision": float(average_precision_score(y, s)),
                     "positive_rate": float(y.mean())})
    a = pd.DataFrame(rows)
    pos = a.positive_rate.mean()
    dummies = pd.DataFrame([
        {"model": "dummy: always ≤50K", "accuracy": 1 - pos, "sensitivity_recall": 0.0,
         "specificity": 1.0, "precision": np.nan, "f1_default_threshold": 0.0},
        {"model": "dummy: always >50K", "accuracy": pos, "sensitivity_recall": 1.0,
         "specificity": 0.0, "precision": pos,
         "f1_default_threshold": 2 * pos / (pos + 1)}])
    summ = (a.groupby("model").mean(numeric_only=True).drop(columns=["trial", "positive_rate"])
            .reindex(C.MODELS).reset_index())
    summ["model"] = summ.model.map(MODEL_LABELS)
    out = pd.concat([summ, dummies], ignore_index=True)
    out.to_csv(SUMMARY_DIR / "adult_unbalanced.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())

    # figure: PR curves (80/20, trial 1) + sensitivity/specificity bars
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in C.MODELS:
        y, s = load_scores("adult", m, "80_20", 1)
        p_, r_, _ = precision_recall_curve(y, s)
        ax.plot(r_, p_, color=MODEL_COLORS[m], lw=2,
                label=f"{MODEL_LABELS[m]} (AP {average_precision_score(y, s):.3f})")
    ax.axhline(pos, color=TEXT2, ls="--", lw=1)
    ax.text(0.98, pos - 0.02, f"guessing at random: precision = {pos:.2f}", color=TEXT2,
            fontsize=7.5, ha="right", va="top")
    ax.set_xlabel("Recall (share of >50K earners caught)")
    ax.set_ylabel("Precision (share of flagged who are >50K)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.30))
    ax.set_ylim(0, 1.02)
    ax.set_title("Adult: precision–recall curves (80/20, trial 1)", fontsize=9.5)

    order = summ.sort_values("accuracy", ascending=False)
    ys = np.arange(len(order))
    for k, (col, lab, mk) in enumerate([("accuracy", "Accuracy", "D"),
                                        ("sensitivity_recall", "Sensitivity (recall)", "o"),
                                        ("specificity", "Specificity", "s")]):
        ax2.scatter(order[col], ys, marker=mk, s=45, color=["#191919", "#ec4647", "#257de0"][k],
                    zorder=3, label=lab, edgecolor="white")
    ax2.axvline(1 - pos, color=TEXT2, ls="--", lw=1)
    ax2.text(1 - pos - 0.005, len(order) - 1.5, f"always '≤50K'\n= {1 - pos:.2f} accuracy",
             color=TEXT2, fontsize=7.5, va="center", ha="right")
    ax2.set_yticks(ys, order.model)
    ax2.invert_yaxis()
    ax2.set_xlim(0.4, 1.0)
    ax2.set_xlabel("Rate (default threshold; mean over splits and trials)")
    ax2.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax2.set_title("Accuracy hides that ~40% of >50K earners are missed", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig12_adult_precision_recall")


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    generalization_gap()
    ensemble()
    adult_unbalanced()


if __name__ == "__main__":
    main()
