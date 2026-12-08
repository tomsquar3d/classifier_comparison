# Report

LaTeX source for the final report (NeurIPS 2023 template).

To build it, download `neurips_2023.sty` from the official NeurIPS 2023 style files and put it in this folder, then compile `main.tex` with `pdflatex` + `bibtex` (or `latexmk -pdf main.tex`). Figures are read from `../figures/`.

- `main.tex`: the paper
- `references.bib`: bibliography
- `tab_*.tex`: results tables, generated from `results/summary/main_table.csv` and `metric_ranks.csv`
