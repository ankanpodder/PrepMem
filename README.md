# PrepMem: remembering data-preparation steps across questions on the same table

Course project for **COMPSCI 9866 (Topics in Data Management), Western University**, by **Ankan Podder** (2026).

**Report:** [`paper/PrepMem_report.pdf`](paper/PrepMem_report.pdf) (6 pages, IEEE conference format; LaTeX source in [`paper/`](paper/)).
A longer 13-page version with more figures and case studies is kept in [`docs/extended_report/`](docs/extended_report/).

## What this is

[AutoPrep](https://arxiv.org/abs/2412.10422) (Fan et al., PVLDB 2025) answers a natural-language question
about a table by first *preparing* the table for that question (adding derived columns, normalizing
messy values) with a team of LLM agents, and then running SQL. It does this preparation from scratch for
every question. **PrepMem** re-implements the AutoPrep pipeline and adds a **Memory Agent**: when a later
question on the same table needs a preparation step that was already built for an earlier question, the
step is reused (after safety checks for semantic matches and conflicts) instead of being written again by
the LLM. We compare `none` (AutoPrep-style, no memory) with `prepmem` (with memory) on WikiTableQuestions,
TabFact and TableBench, using two small open models (Qwen3.5-9B and Gemma-4-12B) served by Ollama on a
free Google Colab T4 GPU.

**Key findings** (all numbers are in [`results/summary_all.md`](results/summary_all.md)):

- **Accuracy stays within 1 point.** With vs without memory, accuracy is within 1 point on all 6
  (model, dataset) pairs, no difference is statistically significant (paired McNemar test), and no
  changed answer came from a reused step.
- **Memory does get reused on WikiTQ and TabFact:** 17-29% of data-preparation steps are reused, and the
  prep-stage LLM calls (programmer + fix calls, the part memory can save) drop by 16% to 27%.
- **End-to-end savings are small:** total LLM calls per question change by between -4.5% and +0.7%,
  because the planner and analyzer calls (about 2 per question) are fixed costs that memory cannot remove,
  and the memory adds a few judge calls of its own.
- **TableBench sees little reuse** because 291 of its 379 tables have only one question, so there is
  nothing earlier to remember.
- **Model choice matters far more than memory:** Gemma-4-12B beats Qwen3.5-9B by 13-17 accuracy points.

Caveat: for Gemma-4-12B on WikiTQ and TableBench the two conditions were run in different Colab sessions,
so some paired differences there come from LLM run-to-run non-determinism, not from memory.

## Repository layout

```
PrepMem/
├── README.md               this file
├── LICENSE                 MIT licence for the code
├── Makefile                shortcuts: make test / smoke / data / matrix / compare
├── requirements.txt        Python dependencies (Python 3.10+)
├── REPRODUCE.md            detailed step-by-step reproduction guide
├── paper_reference.csv     accuracy numbers quoted from the AutoPrep paper (Tables 3 and 5)
├── prepmem/                the library: agents (planner, programmer, executor, analyzer), memory, pipeline, datasets, analysis
├── scripts/                command-line tools: download_data, run_matrix, run_experiment, analyze, compare_runs, ...
├── tests/                  offline unit and integration tests (mock LLM, no GPU or network needed)
├── notebooks/
│   ├── colab_run.ipynb           clean notebook to run everything on free Colab / Kaggle
│   └── colab_run_executed.ipynb  the notebook exactly as it was run for this study, with outputs
├── data_bundle/            TabFact small-test tables and statements (WikiTQ and TableBench are downloaded)
├── results/                the real experiment outputs of this study
│   ├── <dataset>__<model>/       one folder per run: none/prepmem JSONL (one line per question), run_config.json, sample.json, report/
│   ├── summary_all.md / .csv     combined table of all runs + AutoPrep paper reference rows
│   ├── llm_cache.sqlite          every LLM reply of the study (lets you replay runs without a GPU, see below)
│   └── logs/                     run logs from Colab (matrix_*.log, ollama.log, smoke.log)
├── analysis/
│   ├── analyze_all.py           extra analysis for the report (calls by role, prep-stage calls, reuse by position)
│   ├── findings.json            its output on results/
│   ├── recompute_numbers.py     independent re-computation of every number in the report (CIs, McNemar, judge calls, ...)
│   └── outputs/                 numbers.md / numbers.json (its output) and examples.md (case-study examples)
├── docs/design/            SPEC.md and SPEC2.md: the design specifications the code was built from
├── docs/extended_report/   the earlier, longer 13-page version of the report (PDF + LaTeX), for reference
└── paper/                  the report (6 pages): PrepMem_report.pdf, main.tex, sections/, refs.bib, figures/ (+ make_figures.py)
```

## How to run

Install the dependencies first (a virtual environment is recommended):

```bash
python3 -m pip install -r requirements.txt
```

### 1. Offline tests (no GPU, a few seconds)

```bash
python3 -m pytest -q      # 338 unit + integration tests with a mock LLM
make smoke                # mock LLM + hashing embedder on all 3 datasets and both model names
```

`make smoke` downloads WikiTableQuestions (~155 MB) into `data/` the first time
(if you already have it, use `make smoke DATA=<folder that contains WikiTableQuestions/>`).
Its outputs go to `/tmp/prepmem_mock`.

### 2. The full experiment on a free GPU (Google Colab or Kaggle)

1. Push this repository to GitHub (see the end of this file), or zip it.
2. Open `notebooks/colab_run.ipynb` in Google Colab (or Kaggle) and pick a **T4 GPU** runtime.
3. In section 0 set `GIT_URL` to your repository URL (or leave it empty and upload the zip when asked).
4. Run sections 1-8: mount Drive, check the GPU, get the project, install dependencies and Ollama,
   start the server, pull `qwen3.5:9b`, `gemma4:12b` and `nomic-embed-text` (~15 GB), get the data.
5. Run section 9 (smoke test, 2 tables x 2 questions) and check the answers look sensible.
6. Run section 10 (Qwen3.5-9B) and section 11 (Gemma-4-12B). Each is **resumable**: if the free session
   disconnects, re-run sections 1-7 and then the same cell; finished questions are skipped and the LLM
   cache on Drive is reused.
7. Run sections 13-15 to build the reports, show the combined table and zip the results.

Settings used in this study: temperature 0, seed 0, thinking off, `num_ctx` 8192, at most 2048 output
tokens, similarity thresholds tau_high 0.90 / tau_low 0.75, one retry. Samples: WikiTQ 25 tables x 8
questions = 200; TabFact 25 tables x 8 statements = 200; TableBench all 492 FactChecking +
NumericalReasoning questions (379 tables). The notebook that produced `results/` is
`notebooks/colab_run_executed.ipynb`.

### 3. Re-analysis of the included results (no GPU)

All of these run in seconds on a laptop and were checked on the included `results/`:

```bash
# Combined table of all 6 runs + AutoPrep reference rows (writes into results/ by default)
python3 scripts/compare_runs.py --results-dir results
# ...or write somewhere else to keep results/ untouched
python3 scripts/compare_runs.py --results-dir results --out-md /tmp/summary_all.md --out-csv /tmp/summary_all.csv

# Per-run report (summary.md, metrics.csv, 3 PNG figures) for one run folder
python3 scripts/analyze.py --run-dir results/wtq__qwen3.5-9b --out-dir /tmp/report_wtq_qwen

# Extra statistics used in the report (calls by agent role, prep-stage calls, reuse by position)
python3 analysis/analyze_all.py results /tmp/findings.json
```

`scripts/analyze.py` reproduces `metrics.csv` exactly. One line of `summary.md` (the "RQ1 reuse
potential" count of *semantic* repeats) depends on the text embedder: by default it uses an offline
hashing embedder, while the included reports used `nomic-embed-text`. To reproduce that line exactly, run
a local Ollama with `nomic-embed-text` (CPU is fine) and add `--embed-backend ollama --embed-model nomic-embed-text`.

**Replaying runs from the LLM cache.** `results/llm_cache.sqlite` stores all 2,586 LLM replies of the
study, keyed by model, prompt, temperature and seed. Re-running with the same settings serves every call
from the cache, so no GPU or model download is needed. Copy the cache first so the original stays clean:

```bash
cp results/llm_cache.sqlite /tmp/cache.sqlite
python3 scripts/download_data.py --data-root data --datasets wtq   # or put WikiTableQuestions/ under data/
python3 scripts/run_matrix.py --models qwen3.5:9b --datasets wtq --conditions none \
  --backend ollama --base-url http://127.0.0.1:9 --embed-backend ollama --embed-model nomic-embed-text \
  --data-root data --results-dir /tmp/replay --cache-path /tmp/cache.sqlite \
  --n-tables 25 --q-per-table 8 --min-q 8 --sample-seed 0 --think false --num-predict 2048 --num-ctx 8192 \
  --skip-analysis
```

This was tested: the `none` run is replayed in about one second with all 510 LLM calls served from the
cache and the same 200 predictions as in `results/` (the base URL points at nothing on purpose). The
`prepmem` condition also needs text **embeddings**, which are not in the cache, so replaying it needs a
running Ollama with only `nomic-embed-text` pulled (small, runs on CPU); the LLM replies should then still
come from the cache (not tested here: CPU and GPU embeddings can differ slightly, which could change a
borderline memory decision and cause a cache miss). (With the offline hashing embedder instead, memory decisions change and the replay stops at the
first uncached prompt.) For other runs, copy the sample and model flags from that run's `results/<run>/run_config.json`.

### 4. Rebuild the report's figures, numbers and PDF

```bash
python3 paper/figures/make_figures.py          # the report's result figures (fig_acc, fig_reuse, fig_cost) from results/
python3 paper/figures/make_figures.py --only all --out /tmp/allfigs   # also the separate figures of the extended report
python3 analysis/recompute_numbers.py          # every number of the report -> analysis/outputs/numbers.md
cd paper && latexmk -pdf main.tex              # or upload the paper/ folder to Overleaf (pdfLaTeX + BibTeX)
```

On Overleaf: zip the `paper/` folder, choose *New Project -> Upload Project*, and compile with pdfLaTeX.
`main.tex` uses the standard `IEEEtran` conference class (the Overleaf IEEE template).

## Data sources and licences

| dataset | source | licence |
|---|---|---|
| WikiTableQuestions v1.0.2 (Pasupat & Liang, ACL 2015) | GitHub release `ppasupat/WikiTableQuestions` (downloaded) | CC BY-SA 4.0 |
| TabFact small test (Chen et al., ICLR 2020) | `wenhuchen/Table-Fact-Checking`, bundled in `data_bundle/tabfact/` | MIT (repository licence); tables from Wikipedia (CC BY-SA) |
| TableBench (Wu et al., AAAI 2025) | Hugging Face `Multilingual-Multimodal-NLP/TableBench` (downloaded) | data Apache-2.0, code MIT |

Details are in [`data_bundle/README.md`](data_bundle/README.md). The JSONL files in `results/` quote
questions and answers from these datasets and keep their licences.

## Hardware and cost

Everything ran on **free** Google Colab (one NVIDIA Tesla T4, 15 GB) with open models served by Ollama:
**$0**. The logged running time was about 7-8 GPU hours, spread over several free sessions (the runs are
resumable). No paid API was used.

## Citation

This project extends:

```bibtex
@article{fan2025autoprep,
  title   = {AutoPrep: Natural Language Question-Aware Data Preparation with a Multi-Agent Framework},
  author  = {Fan, Meihao and Fan, Ju and Tang, Nan and Cao, Lei and Li, Guoliang and Du, Xiaoyong},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {18},
  number  = {10},
  year    = {2025},
  note    = {arXiv:2412.10422}
}
```

The reference numbers in `paper_reference.csv` are quoted from that paper (Table 3, NL2SQL + AutoPrep;
Table 5 for TableBench). They use larger models and full test sets, so they are not directly comparable
with our sampled runs.

## Putting this on GitHub

The folder is already a git repository with one commit on `main`. Create an empty repository on GitHub
(no README or licence, so there is nothing to merge), then:

```bash
git remote add origin <url>
git push -u origin main
```

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Datasets keep their own licences (above).
