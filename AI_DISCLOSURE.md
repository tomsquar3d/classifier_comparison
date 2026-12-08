# AI Use Disclosure

**Project:** COGS 118A Final Project: Empirical Comparison of Supervised Learning Algorithms
**Student:** Tom Taylor
**AI systems used:** Claude (Anthropic), through claude.ai and Claude Code; the most recent sessions used Claude Opus 5.5. Gemini (Google) was used for an independent review.
**Period:** November–December 2026

The assignment allows AI-assisted coding as long as its use is stated clearly. This page describes what the AI did, what I did, and how the work was checked. The same statement appears at the end of the report (`report/main.tex`).

## What the AI was used for

**Design discussion.** I designed the experiment. Examples:
- capping every dataset at 12,500 rows so all six classifiers train on identical data
- tuning in every trial, as the paper did
- the hyperparameter grids, adapted from the paper's Section 2.1
- adding the paper's full set of 8 metrics plus timing

I used Claude to talk through these ideas, explain trade-offs, and check the design against the assignment rubric and the original paper.

**Writing code.** Claude wrote most of the project code in `src/` and the submission notebook (`classifier_comparison.ipynb`, generated from `src/` by `tools/build_notebook.py`). That covers:
- data download and preparation
- model setup
- the tuning / training / testing job
- the resumable 216-job sweep
- rescoring for the probability-based metrics
- aggregation, statistical tests and all 12 figures
- the bonus analyses and the spreadsheet export

**Testing the code.** Claude tested the code in its own workspace on synthetic data, using CPU versions of the models, before I ran it on the GPU.

**Analysis support.** Claude generated the summary tables, the Friedman / Nemenyi tests and the bootstrap rank analysis from the saved results, and drafted the explanations of the results in the project docs (`docs/`).

**Writing the report.** Claude drafted the report from my results, outline and design notes; I reviewed, edited and rewrote it.

**Repository work.** Claude made most of the commits to the GitHub repository, at my direction.

## What I did

- **Designed the project and made the design decisions.** These include:
  - the six classifiers, including TabPFN as my addition to the paper
  - the four datasets
  - keeping all class rates natural, as the paper did
  - which bonus analyses to include
- **Ran all the experiments.** I ran every GPU computation on UCSD's DSMLP cluster:
  - setting up the environment
  - preparing the data
  - the timing test
  - the 216-job sweep (three runs, one per trial)
  - the rescoring run

  No experiment results were produced by the AI; every number in the report comes from those runs.
- **Debugged problems on the cluster** with Claude's help.
- **Reviewed the results and figures,** asked for changes, and checked the outputs against the assignment requirements.
- **Reviewed, edited and rewrote the report.**

## How the work was checked

- The code was tested on synthetic data before the real runs, and with a short GPU test (all 6 models) before the full sweep.
- Each refit model in the rescoring step was checked against the sweep's accuracy. They matched exactly for 5 of 6 models; the neural net differed slightly because GPU neural-net training isn't bit-for-bit repeatable.
- The submission notebook was run top to bottom and reproduced every saved results table and figure exactly.
- As an independent cross-check, I had a second AI system, Gemini (Google), review the report and the code notebook. It checked the method for data leakage and other validity problems, and checked that the numbers in the text match the code's outputs. It found no errors in the method or the main results; I fixed the small wording and rounding issues it pointed out.
- All design decisions, deviations from the paper and their reasons are recorded in `docs/05_decisions.md`, with a dated change log in `docs/06_change_log.md`.

## Limits of the AI's role

- Claude had no direct access to the DSMLP cluster. It could not run anything on the GPU; I ran every real experiment and copied the results back.
- Claude did not have access to the course's grading or to any other student's work.
