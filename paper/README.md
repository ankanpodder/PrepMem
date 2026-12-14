# Report (IEEE conference format, 6 pages)

- `PrepMem_report.pdf` - the compiled report.
- `main.tex` - main file (`IEEEtran` conference class, the standard Overleaf IEEE template); sections are in `sections/`.
- `refs.bib` - the 7 references (IEEEtran style).
- `figures/` - `fig_system.tex` (TikZ: pipeline + Memory Agent decision), the result figures `fig_acc.pdf`,
  `fig_reuse.pdf`, `fig_cost.pdf`, the script that rebuilds them from `../results/` (`make_figures.py`),
  `FIGURES.md` (what each figure shows) and `figure_numbers.json` (every plotted value).

Compile locally with `latexmk -pdf main.tex`, or zip this folder and upload it to Overleaf
(New Project -> Upload Project), then compile with pdfLaTeX.

The longer 13-page version of the report is in `../docs/extended_report/`.
