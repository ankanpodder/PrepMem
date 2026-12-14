# Report (IEEE conference format)

- `PrepMem_report.pdf` - the compiled report.
- `main.tex` - main file (`IEEEtran` conference class, the standard Overleaf IEEE template); sections are in `sections/`.
- `refs.bib` - bibliography (IEEEtran style).
- `figures/` - result figures (PDF), the two TikZ diagrams (`fig_architecture.tex`, `fig_decision.tex`),
  `make_figures.py` (rebuilds every result figure from `../results/`), `FIGURES.md` (what each figure shows)
  and `figure_numbers.json` (every plotted value).

Compile locally with `latexmk -pdf main.tex`, or upload this folder (as a zip) to Overleaf and compile with pdfLaTeX.
