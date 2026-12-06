# AI Use Disclosure

**Project:** COGS 118A Final Project — Empirical Comparison of Supervised Learning Algorithms
**Student:** Tom Taylor
**AI system used:** Claude (Anthropic), through claude.ai and Claude Code. The most recent sessions used Claude Opus 5.5.
**Period:** November–December 2026

The assignment allows AI-assisted coding as long as its use is stated clearly. This page describes what the AI did, what I did, and how the work was checked.

## What the AI was used for

**Planning and design discussion.** I used Claude to talk through the experimental design and check it against the assignment rubric and the original paper. It proposed options and explained trade-offs; I made the final decisions (listed below). Examples:
- capping every dataset at 12,500 rows so all six classifiers train on identical data
- tuning in every trial, as the paper did
- the hyperparameter grids, adapted from the paper's Section 2.1
- adding the paper's full set of 8 metrics plus timing

**Writing code.** Claude wrote most of the project code in `src/` and the submission notebook (`classifier_comparison.ipynb`, generated from `src/` by `tools/build_notebook.py`). That covers:
- data download and preparation
- model setup
- the tuning / training / testing job
- the resumable 216-job sweep
- rescoring for the probability-based metrics
- aggregation, statistical tests and all 12 figures
- the bonus analyses and the spreadsheet export

**Testing the code.** Claude tested the code in its own workspace on synthetic data, using CPU versions of the models, before I ran it on the GPU.

**Analysis and write-up support.** Claude did the following:
- computed the summary tables, the Friedman / Nemenyi tests and the bootstrap rank analysis from the saved results
- drafted the explanations of the results in the project docs (`docs/`)
- reviewed my COGS 118A lecture notes with me to find lecture concepts that connect to the results; these became the bonus analyses on the VC bound, ensembles and unbalanced data

**Repository work.** Claude made most of the commits to the GitHub repository, at my direction.

## What I did

- **Chose the project direction and made the design decisions.** These include:
  - the six classifiers, including TabPFN as our addition to the paper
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
- **Debugged problems on the cluster** with Claude's help, for example running out of storage and git conflicts.
- **Reviewed the results and figures,** asked for changes, and checked the outputs against the assignment requirements.
- **[TO CONFIRM — Tom: describe your role in writing the report, e.g. "wrote the report", "drafted with AI assistance and edited", etc.]**

## How the work was checked

- The code was tested on synthetic data before the real runs, and with a short GPU test (all 6 models) before the full sweep.
- Each refit model in the rescoring step was checked against the sweep's accuracy. They matched exactly for 5 of 6 models; the neural net differed slightly because GPU neural-net training isn't bit-for-bit repeatable.
- The submission notebook was run top to bottom and reproduced every saved results table and figure exactly.
- All design decisions, deviations from the paper and their reasons are recorded in `docs/05_decisions.md`, with a dated change log in `docs/06_change_log.md`.

## Limits of the AI's role

- Claude had no direct access to the DSMLP cluster. It could not run anything on the GPU; I ran every real experiment and copied the results back.
- Claude did not have access to the course's grading or to any other student's work.
