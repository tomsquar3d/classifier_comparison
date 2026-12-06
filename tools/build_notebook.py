"""Build classifier_comparison.ipynb from the code in src/.

The notebook holds the same code that produced the results (src/*.py), in
pipeline order, with explanations before each step. Only script plumbing is
changed: imports between the src files, sys.path setup, matplotlib's
headless backend and the command-line main() functions are removed, and
`config.X` / `models.build` references become plain names. Driver cells
written here replace the command-line entry points.

Usage (from the repo root):
    python tools/build_notebook.py
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "classifier_comparison.ipynb"

DROP_LINE = re.compile(
    r"^(from __future__ import annotations"
    r"|sys\.path\.insert\(.*"
    r"|import config as C.*"
    r"|import models\b.*"
    r"|from run_job import .*"
    r"|matplotlib\.use\(\"Agg\"\).*"
    r"|RUN_JOB = .*)$")
RENAME_MAIN = {"aggregate": "aggregate_main", "bonus_analysis": "bonus_main",
               "make_workbook": "build_workbook"}
DROP_MAIN = {"prepare_data", "run_job", "run_sweep", "rescore"}


def module_cells(name: str) -> list[tuple[str, str]]:
    """Return [(section title, code)] for one src module."""
    text = (SRC / f"{name}.py").read_text()
    # drop the module docstring (it becomes markdown in the notebook)
    m = re.match(r'\s*"""(.*?)"""\n', text, re.S)
    if m:
        text = text[m.end():]
    # `from aggregate import (...)` can span lines
    text = re.sub(r"from aggregate import \((.|\n)*?\)\n", "", text)
    lines = [ln for ln in text.splitlines() if not DROP_LINE.match(ln.strip())
             or ln.startswith(" ")]
    text = "\n".join(lines)
    # if __name__ == "__main__": block
    text = re.sub(r'\nif __name__ == "__main__":\n(    .*\n?)+', "\n", text)
    # main(): drop or rename
    if name in DROP_MAIN:
        text = re.sub(r"\ndef main\(\) -> None:\n(?:(?:    .*|)\n)*?(?=\n\S|\Z)", "\n", text + "\n")
    elif name in RENAME_MAIN:
        text = text.replace("def main() -> None:", f"def {RENAME_MAIN[name]}() -> None:")
    # config / models references
    text = re.sub(r"(?<![\w.])C\.", "", text)
    text = text.replace("models.build(", "build(")
    if name == "config":
        text = text.replace("ROOT = Path(__file__).resolve().parent.parent",
                            "ROOT = Path.cwd()   # run this notebook from the repo root")
    # split on the '# ---- section' separators
    parts = re.split(r"\n# -{10,} ?([^\n]*)\n", "\n" + text)
    cells = [("", parts[0])]
    for i in range(1, len(parts), 2):
        cells.append((parts[i].strip(), parts[i + 1]))
    return [(t, c.strip("\n")) for t, c in cells if c.strip()]


def docstring(name: str) -> str:
    m = re.match(r'\s*"""(.*?)"""', (SRC / f"{name}.py").read_text(), re.S)
    return m.group(1).strip() if m else ""


nb = nbf.v4.new_notebook()
cells = nb.cells


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def add_module(name: str, heading: str, intro: str) -> None:
    md(f"{heading}\n\n{intro}\n\n<details><summary>Original header of "
       f"<code>src/{name}.py</code></summary>\n\n```text\n{docstring(name)}\n```\n</details>")
    for title, body in module_cells(name):
        if title:
            md(f"**{title[0].upper() + title[1:]}**")
        code(body)


# ====================================================================== intro
md("""
# COGS 118A Final Project — Empirical Comparison of Supervised Learning Algorithms

A replication and modernization of Caruana & Niculescu-Mizil (ICML 2006), *An Empirical Comparison of Supervised Learning Algorithms*.

**Classifiers (6):** random forest, XGBoost (modern boosted trees), SVM with RBF kernel, neural network (MLP), k-nearest neighbors, and TabPFN (a pretrained tabular foundation model, our addition to the paper).
**Datasets (4, binary, UCI):** Adult, Letter (A–M vs. N–Z), Covertype (largest class vs. rest), HIGGS.
**Protocol:** 3 train/test splits (20/80, 50/50, 80/20) × 3 random trials × 4 datasets × 6 models = **216 jobs**. In every job, hyperparameters are tuned by 5-fold cross-validation on that job's training split only, the best setting is refit on the whole training split, and the model is scored on the held-out test split.

### How this notebook is organized

| Part | What it does |
|---|---|
| 0 | Settings and run switches |
| 1 | Configuration: dataset sizes, splits, seeds, hyperparameter grids |
| 2 | Data import and preparation (download, clean, binarize, subsample, split) |
| 3 | Models: the six classifiers and their tuning grids |
| 4 | One experiment job: tune, refit, test, time, record results |
| 5 | The full sweep of 216 jobs (resumable) |
| 6 | Rescoring for the paper's probability-based metrics |
| 7 | Results: tables, statistical tests and figures 1–9 |
| 8 | Bonus analyses tied to lecture themes: figures 10–12 |
| 9 | Export of all metrics and rankings to a spreadsheet |

### Where this code came from

This is the same code that produced the results, taken from the project's `src/` scripts (github.com/tomsquar3d/classifier_comparison) and put in one place in run order. The experiments themselves were run as those scripts on UCSD's DSMLP cluster (one NVIDIA RTX PRO 6000 Blackwell GPU slice); the result files they wrote are in `results/`.

**By default this notebook does not retrain anything.** Parts 2, 5 and 6 are switched off in Part 0, because they need a CUDA GPU with RAPIDS cuML and take about 6 hours. With the switches off, running the notebook top to bottom rebuilds every table and figure from the saved results in `results/`. Turn a switch on to rerun that stage.

**Environment used:** Python 3.11, RAPIDS cuML 26.06, xgboost 3.2.0, PyTorch 2.14.1 (CUDA 13), skorch 1.4.0, tabpfn 10.0.0 (TabPFN v2 weights), scikit-learn 1.9.1, numpy, pandas, scipy, matplotlib, openpyxl.
""")

# ====================================================================== 0
md("""
## Part 0 — Settings and run switches

Run this notebook from the repository root (the folder that holds `results/` and `data/`).
""")
code('''
# Which stages to run. False = skip and use the saved results in results/.
RUN_DATA_PREP = False   # Part 2: download the UCI data and build the splits (~15 min, mostly HIGGS)
RUN_SWEEP     = False   # Part 5: all 216 tuning/testing jobs (GPU, ~5-6 h)
RUN_RESCORE   = False   # Part 6: refit each job to save probabilities (GPU, ~30 min)

DEVICE = "gpu"          # "gpu" = the real setup; "cpu" = CPU stand-ins, for testing only
SMOKE  = False          # True = one setting per grid and 2-fold CV, a quick pipeline check

# Optional: restrict the sweep while testing (None = everything)
SWEEP_DATASETS = None   # e.g. ["higgs"]
SWEEP_MODELS   = None   # e.g. ["rf", "xgboost"]
SWEEP_PARTITIONS = None # e.g. ["80_20"]
SWEEP_TRIALS   = None   # e.g. [1]
''')

# ====================================================================== 1
add_module("config", "## Part 1 — Configuration",
           "Every setting the pipeline uses lives here: file locations, the four datasets and how many rows each keeps, "
           "the three train/test splits, random seeds, the hyperparameter grids, and the speed-timing setup. "
           "Every dataset is cut to the same 12,500 rows, so the largest training split (80%) is exactly 10,000 rows, "
           "which fits TabPFN's limit; every model therefore sees identical data in every job.")

# ====================================================================== 2
add_module("prepare_data", "## Part 2 — Data import and preparation",
           "Downloads each dataset from the UCI repository, cleans it, one-hot encodes categorical features (Adult), "
           "turns multi-class labels into the binary problems the paper used, draws one stratified 12,500-row sample with a fixed seed, "
           "and precomputes the stratified train/test indices for every split and trial. The splits are stored with the data, "
           "so every model is trained and tested on exactly the same rows. Classes keep their natural rates (no rebalancing), as in the paper.")
md("**Run data preparation** (switch: `RUN_DATA_PREP`). Writes `data/processed/<dataset>.npz` and `dataset_summary.json`.")
code('''
if RUN_DATA_PREP:
    summaries = [prepare(name, True) for name in DATASETS]
    path = PROCESSED_DIR / "dataset_summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({s["dataset"]: s for s in summaries})
    path.write_text(json.dumps(old, indent=2))
    print(f"Summary written to {path}")
else:
    print("Skipped (RUN_DATA_PREP = False). Sizes used in the project:")
    print(pd.read_csv(RESULTS_DIR / "summary" / "all_metrics.csv")
          .groupby("dataset")[["n_train"]].max().rename(columns={"n_train": "max training rows"}))
''')

# ====================================================================== 3
add_module("models", "## Part 3 — Models",
           "Builds each classifier and returns it with its hyperparameter grid. SVM, MLP and KNN get feature standardization "
           "inside a pipeline, so the scaler is fit only on each training fold. On the GPU: random forest and SVM use RAPIDS cuML, "
           "XGBoost and the MLP (PyTorch via skorch) run on CUDA, TabPFN runs on CUDA, and KNN uses scikit-learn on the CPU "
           "(cuML's KNN has no distance weighting, which the paper used). `device=\"cpu\"` swaps in CPU versions for testing only.")

# ====================================================================== 4
add_module("run_job", "## Part 4 — One experiment job: tuning, training and testing",
           "`run()` is one job = one dataset × model × split × trial. It loads that split's training and test rows, runs "
           "`GridSearchCV` (5 folds, accuracy) on the training rows only, refits the best setting on the full training split, "
           "and records train / validation / test accuracy, the best hyperparameters, the test confusion matrix, the full "
           "cross-validation table (for the hyperparameter plots), tuning / fit / prediction time and GPU details. "
           "Each result is written to `results/<dataset>_<model>_<split>_trial<k>.json`.")

# ====================================================================== 5
add_module("run_sweep", "## Part 5 — The full sweep (216 jobs, resumable)",
           "Builds the job list (trial 1 for every dataset, split and model first, then trials 2 and 3). A job whose results "
           "file already exists is skipped, so an interrupted sweep picks up where it stopped. On DSMLP each job ran in its own "
           "process via `src/run_sweep.py`; the cell below runs the same jobs in this notebook's process.")
code('''
if RUN_SWEEP:
    out_dir = output_dir(SMOKE, DEVICE)
    jobs = job_list(SWEEP_DATASETS or DATASETS, SWEEP_MODELS or MODELS,
                    SWEEP_PARTITIONS or list(PARTITIONS), SWEEP_TRIALS or list(range(1, N_TRIALS + 1)))
    todo = [j for j in jobs if not result_path(*j, results_dir=out_dir).exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run -> {out_dir}")
    failed, t_start = [], time.perf_counter()
    for i, (d, m, p, t) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}]", end=" ")
        try:
            run(d, m, p, t, device=DEVICE, smoke=SMOKE, results_dir=out_dir)
        except Exception as e:   # keep going; re-run the cell to retry failures
            failed.append((d, m, p, t))
            print(f"FAILED {d}/{m}/{p}/trial{t}: {type(e).__name__}: {e}")
    print(f"Finished {len(todo) - len(failed)}/{len(todo)} in {fmt(time.perf_counter() - t_start)}; failed: {failed}")
else:
    n = len(list(RESULTS_DIR.glob("*_trial*.json")))
    print(f"Skipped (RUN_SWEEP = False). {n} saved job results found in {RESULTS_DIR}.")
''')

# ====================================================================== 6
add_module("rescore", "## Part 6 — Rescoring for the paper's probability-based metrics",
           "The sweep kept each model's hard predictions. The paper's other metrics (ROC area, average precision, break-even point, "
           "lift, squared error, cross-entropy) need each model's predicted probability for every test row. `rescore()` rebuilds "
           "a job's model with its saved best hyperparameters, refits it on the same training split (no tuning), and saves the "
           "test-set scores and those metrics. The refit accuracy is compared with the sweep's as a check.")
code('''
if RUN_RESCORE:
    out_dir = output_dir(SMOKE, DEVICE)
    paths = sorted(out_dir.glob("*_trial*.json"))
    failed = []
    for i, path in enumerate(paths, 1):
        try:
            msg = rescore(path, DEVICE, out_dir, force=False)
        except Exception as e:
            failed.append(path.stem)
            msg = f"FAILED: {type(e).__name__}: {e}"
        print(f"[{i}/{len(paths)}] {path.stem}: {msg}")
    print(f"{len(failed)} failed: {failed}")
else:
    n = len(list((RESULTS_DIR / "metrics").glob("*.json")))
    print(f"Skipped (RUN_RESCORE = False). {n} saved rescore results found.")
''')

# ====================================================================== 7
add_module("aggregate", "## Part 7 — Results: tables, statistical tests and figures 1–9",
           "Reads every results file and builds: the main train / validation / test accuracy table (mean ± std over 3 trials), "
           "rankings by dataset and split, the speed table, a Friedman test with Nemenyi critical difference, paper-style bootstrap "
           "rank probabilities, and rankings on all 8 of the paper's metrics plus 3 time metrics. Figures are written to "
           "`figures/` as PNG and PDF.")
md("**Run the aggregation and show the figures.**")
code('''
from IPython.display import Image, Markdown, display

aggregate_main()
display(Markdown((SUMMARY_DIR / "main_table.md").read_text()))
for name in ["fig1_test_acc_vs_train_size", "fig2_rank_table", "fig3_svm_heatmaps",
             "fig4_knn_curves", "fig5_accuracy_vs_speed", "fig6_confusion_adult",
             "fig7_bootstrap_ranks", "fig7b_bootstrap_ranks_accuracy",
             "fig8_critical_difference", "fig9_metric_rank_table"]:
    display(Markdown(f"**{name}**"), Image(filename=str(FIG_DIR / f"{name}.png")))
''')
md("**Rankings on every metric** (mean rank over the 12 dataset × split cells; 1 = best).")
code('''
display(pd.read_csv(SUMMARY_DIR / "metric_ranks.csv", index_col=0).round(2))
display(pd.read_csv(SUMMARY_DIR / "rankings.csv", index_col=0).round(3).T)
''')

# ====================================================================== 8
add_module("bonus_analysis", "## Part 8 — Bonus analyses tied to lecture themes: figures 10–12",
           "Three analyses built from the saved results (no retraining): (1) the generalization gap vs. training size, tested "
           "against the VC bound; (2) a wisdom-of-the-crowd majority vote, with how correlated the models' mistakes are; "
           "(3) Adult's unbalanced classes: dummy baselines, sensitivity / specificity and precision–recall curves.")
code('''
bonus_main()
for name in ["fig10_generalization_gap", "fig11_ensemble_vote", "fig12_adult_precision_recall"]:
    display(Markdown(f"**{name}**"), Image(filename=str(FIG_DIR / f"{name}.png")))
display(pd.read_csv(SUMMARY_DIR / "adult_unbalanced.csv").round(3))
''')

# ====================================================================== 9
add_module("make_workbook", "## Part 9 — Export to a spreadsheet",
           "Writes `results/summary/classifier_metrics.xlsx` with every metric for every dataset × split × model, every individual job, "
           "and the rankings.")
code("build_workbook()")

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(nb.cells)} cells)")
