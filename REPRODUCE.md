# Reproducing the PrepMem results

Every number comes from `scripts/run_matrix.py` (main matrix + optional ablation), the per-run
reports of `scripts/analyze.py` and the combined table of `scripts/compare_runs.py`. The
commands below are the ones the notebook (`notebooks/colab_run.ipynb`, Colab or Kaggle) runs;
there, `data` is a local folder and `results` lives in the persistent work folder.

## 0. Fixed settings

| setting | value |
|---|---|
| LLMs (all agents) | `qwen3.5:9b` and `gemma4:12b` via Ollama, temperature 0, seed 0, `num_ctx` 8192, `think` false, `num_predict` 2048 |
| embeddings | `nomic-embed-text` via Ollama |
| matching thresholds | `tau_high` 0.90 (reuse), `tau_low` 0.75 (judge band) |
| executor retries | 1 |
| main conditions | `none`, `prepmem` (every model x dataset) |
| ablation (optional) | `naive`, `exact`, `prepmem_noconflict` for `qwen3.5:9b` on `wtq` |
| sample seed / order seed | 0 / 0 |

| dataset | source | evaluation set | default sample (`n_tables`, `q_per_table`, `min_q`) |
|---|---|---|---|
| `wtq` | WikiTableQuestions 1.0.2 compact (GitHub release) | `data/pristine-unseen-tables.tsv` | 25, 8, 8 -> 200 questions |
| `tabfact` | `wenhuchen/Table-Fact-Checking` (bundled in `data_bundle/tabfact`) | small test: 298 tables, 2,024 statements | 25, 8, 8 -> 200 statements |
| `tablebench` | Hugging Face `Multilingual-Multimodal-NLP/TableBench`, `TableBench.jsonl` (downloaded at run time) | qtype FactChecking + NumericalReasoning | 1000, 1000, 1 -> every FC+NR question |

These are the defaults in `prepmem/config.py` and `prepmem/datasets/`. `run_config.json` in each run
folder records the exact configuration, including the resolved sample sizes and the task.

**Sample definition.** Tables with at least `min_q` questions are eligible. With `random.Random(0)`,
`n_tables` tables are drawn from the sorted eligible table ids (all of them, shuffled, if fewer are
eligible). Each table's questions are sorted by id, shuffled with a per-table seed (`"0:<table_id>"`),
and the first `q_per_table` are kept. Tables are processed in drawn order, questions in shuffled order.
Smaller samples are usually prefixes of the default one (same first tables and questions), so their
cached replies and results carry over: for WTQ every `n_tables` < 25 is a prefix; for TabFact
`n_tables` 1-14 and 22-24 are, but 15-21 are not (Python's `random.sample` switches algorithm), so shrink
with e.g. `--n-tables 10`.
`sample.json` lists the sample of each run.

## 1. Setup

```bash
pip install -r requirements.txt
python3 -m pytest -q                                   # all tests should pass
python3 scripts/download_data.py --data-root data --datasets all --bundle data_bundle
python3 scripts/dataset_stats.py all --data-root data  # sizes, questions per table, sample size

ollama serve &                                         # skip if already running
ollama pull qwen3.5:9b
ollama pull gemma4:12b
ollama pull nomic-embed-text
```

Use a recent Ollama (the official installer gives the latest): the `think` flag needs it.
On Colab/Kaggle you can upload `data_bundle` zipped as `prepmem_data_bundle.zip` and pass
`--bundle prepmem_data_bundle.zip`.

Optional check without an LLM (a few seconds): `make smoke`.

## 2. Smoke test with the real models (measures speed)

```bash
python3 scripts/run_matrix.py --data-root data --results-dir results_smoke \
    --cache-path results/llm_cache.sqlite --n-tables 2 --q-per-table 2 --log-level WARNING
```

The notebook turns the `wall_time_s` of these lines into seconds per question per (model, dataset) and
an ETA for the full matrix. Sharing the cache means these replies are reused by the main run.

## 3. Main matrix: 2 models x 3 datasets x (`none`, `prepmem`)

```bash
python3 scripts/run_matrix.py --models qwen3.5:9b --data-root data --results-dir results
python3 scripts/run_matrix.py --models gemma4:12b --data-root data --results-dir results
```

(or both at once with the default `--models qwen3.5:9b,gemma4:12b`). Each (model, dataset) pair goes to
`results/<dataset>__<model>/`, e.g. `results/tabfact__qwen3.5-9b/`. The command is resumable: re-run it
after any interruption. If the Ollama server crashes, the run stops without writing the unfinished
question; restart Ollama and re-run. If time is short, add `--n-tables 10` (WTQ/TabFact use the first 10
tables of the default sample; say so in the report) or run one dataset at a time with `--datasets`.
Note that `--n-tables` applies to every dataset in the command, including TableBench (it would keep only
10 of its tables); to shrink only WTQ/TabFact, run `--datasets wtq,tabfact --n-tables 10` and
`--datasets tablebench` as two commands.

## 4. Ablation (optional): qwen3.5:9b on WikiTQ

```bash
python3 scripts/run_matrix.py --models qwen3.5:9b --datasets wtq --ablation \
    --data-root data --results-dir results
```

This adds `naive`, `exact` and `prepmem_noconflict` to `results/wtq__qwen3.5-9b/`; the finished `none`
and `prepmem` lines are skipped.

Further optional studies from the original plan still work on any run: order sensitivity
(`--order-seeds 0,1,2`) and the hand-checked WikiTQ conflict set
(`scripts/build_conflicts.py --out results/conflict_candidates.csv --all-test`, then
`scripts/run_experiment.py --conflict-csv results/conflict_checked.csv --dataset wtq --run-name conflict ...`).

## 5. Analysis and the combined table

`run_matrix.py` already does this at the end; to redo it:

```bash
for d in results/*/; do
  [ -f "$d/run_config.json" ] && python3 scripts/analyze.py --run-dir "$d" --embed-backend ollama --embed-model nomic-embed-text
done
python3 scripts/compare_runs.py --results-dir results
```

To show the AutoPrep paper's numbers as reference rows, first fill `paper_reference.csv`
(`model,dataset,accuracy,source`; accuracy in %, source = table/page of the paper).
Analysis needs no LLM calls (`--embed-backend ollama` only affects the RQ1 semantic-repeat count).

| result | file |
|---|---|
| accuracy and mean LLM calls, model x condition x dataset | `results/summary_all.md`, `summary_all.csv` |
| reuse rate, calls saved, harm/help vs `none` per model and dataset | `results/summary_all.md` ("Memory conditions vs `none`") |
| AutoPrep paper reference rows (quoted) | `results/summary_all.md` ("Reference") |
| per-run metrics: calls by role, tokens, LLM latency, conflicts | `results/<run>/report/summary.md`, `metrics.csv` |
| paired comparison vs `none` (bootstrap CI, McNemar) | `results/<run>/report/summary.md` |
| RQ1 reuse potential | `results/<run>/report/summary.md` |
| figures (accuracy vs calls, reuse by op type, harm/help) | `results/<run>/report/*.png` |
| ablation (naive / exact / no conflict check) | not run in this study (implemented; see notebook section 12) |

## 6. What to submit

- This whole repository (code, `results/` including `llm_cache.sqlite`, `paper/`, notebooks). `data/` is
  not included: WikiTQ and TableBench are downloaded by `scripts/download_data.py`.
- For every run folder: `run_config.json`, `sample.json`, all `*__order*.jsonl` files and `report/`.
- `results/summary_all.md`, `results/summary_all.csv` and the filled `paper_reference.csv`.
- The run logs (`logs/` in the notebook's work folder), useful but optional.
- Optional: `results/llm_cache.sqlite`. With it, anyone can re-run every command above without new LLM
  calls. Ollama is still needed for the `nomic-embed-text` embeddings (not cached), but a CPU is enough.

The notebook's last section zips all of this.
