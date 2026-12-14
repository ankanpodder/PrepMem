# SPEC2 — Multi-dataset + new models extension (source of truth)

Goal: run PrepMem on THREE public datasets (WikiTQ, TabFact, TableBench) with TWO free
models served by Ollama on a free Colab/Kaggle T4: `qwen3.5:9b` and `gemma4:12b`.
Main comparison per (model, dataset): condition `none` (no memory, AutoPrep-style)
vs `prepmem` (with memory). The other three conditions stay available (ablations).
Everything remains $0. Existing behaviour on WikiTQ must not change (all existing tests
must keep passing; update a test only if the spec below deliberately changes it).

## 1. Datasets package `prepmem/datasets/` [owner E]

```
prepmem/datasets/__init__.py   get_dataset(name, data_root) ; DATASETS = ("wtq","tabfact","tablebench")
prepmem/datasets/base.py       class Dataset (abstract)
prepmem/datasets/wtq.py        WTQDataset   (wraps prepmem.data + evaluator; unchanged semantics)
prepmem/datasets/tabfact.py    TabFactDataset
prepmem/datasets/tablebench.py TableBenchDataset
scripts/download_data.py       download/prepare any or all datasets into data_root
scripts/dataset_stats.py       print stats: #examples, #tables, questions-per-table histogram, sample size
tests/test_datasets.py
```

`Dataset` interface (all methods required):
* `name: str`; `task: str` — `"qa"` (WikiTQ, TableBench) or `"verify"` (TabFact).
* `__init__(self, data_root: str)`; data lives in `data_root/<subdir>`:
  `WikiTableQuestions/`, `tabfact/`, `tablebench/`.
* `download(self) -> None` — fetch into data_root (idempotent, skip if present). Network on
  Colab is open; implement with `requests` (or urllib) + zipfile.
* `available(self) -> bool`.
* `load(self) -> list[Example]` — the full evaluation set, deterministic order.
  `Example.table_id` must identify the table uniquely (questions on the same table share it).
* `read_table(self, table_id) -> pandas.DataFrame` — all cells `str`, empty -> "",
  deduplicated, non-empty, newline-free headers (reuse `prepmem.data._clean_header`).
  Cache tables in memory.
* `check(self, predicted: list[str], ex: Example) -> bool` — correctness.
* `default_sample(self) -> dict` with keys n_tables, q_per_table, min_q (see below).

Sampling is generic: `prepmem.data.sample_tables(examples, n_tables, q_per_table, min_q, seed)`
(already groups by table_id, deterministic). If a dataset has fewer eligible tables than
n_tables, use all eligible (sample_tables must not crash — verify).

### WikiTQ (`wtq`)
Wrap existing code: load_split(root,"test"), read_table, check with
`evaluator.check(pred, ex.answers, gold_canon.get(ex.id))` (load_gold_canon once).
download -> `prepmem.data.download_wtq(data_root)` (must produce data_root/WikiTableQuestions).
task "qa"; default_sample n_tables=25, q_per_table=8, min_q=8.

### TabFact (`tabfact`)
Source (GitHub raw, reachable): repo wenhuchen/Table-Fact-Checking, branch master:
* statements: `collected_data/r1_training_all.json` and `collected_data/r2_training_all.json`
  (each: {table_file: [[statements], [labels 1/0], caption]}).
* the paper's evaluation subset: `data/small_test_id.json` (list of 298 table files; 2,024 statements
  when r1 and r2 are merged — verify the exact count).
* tables: `data/all_csv/<table_file>` — '#'-delimited CSV, first row is the header.
download: fetch the two json files and small_test_id.json, then ONLY the 298 csv files of the
small test (not the whole repo). Store under data_root/tabfact/{r1_training_all.json,
r2_training_all.json, small_test_id.json, all_csv/*.csv}.
load: for each table in small_test_id (in file order), for each statement i (r1 entries then r2),
Example(id=f"{table_file}#{k}" with k a running index per table, question=statement,
table_id=table_file, answers=["true"] if label==1 else ["false"]).
The caption is useful context: store a dict table_id->caption and expose
`caption(table_id) -> str` (agents do not need it; keep for analysis/prompts later).
check: normalize prediction: first element lowercased/stripped; true if in
{"true","1","yes","entailed","supported"} or a number != 0; false if in {"false","0","no",
"refuted"} or number == 0; anything else/empty -> wrong. Compare to gold.
task "verify"; default_sample n_tables=25, q_per_table=8, min_q=8.
Local copies for tests: /home/claude/feas2/dl/{r1.json,r2.json,small_test_id.json} (r1/r2 are
the *_training_all files renamed). Download the 298 CSVs NOW into
/home/claude/prepmem/data_bundle/tabfact/ (the workspace can reach raw.githubusercontent.com)
so the bundle can be shipped and tests can run on real data.

### TableBench (`tablebench`)
Source: Hugging Face dataset Multilingual-Multimodal-NLP/TableBench, file `TableBench.jsonl`
(cleaned version), URL
https://huggingface.co/datasets/Multilingual-Multimodal-NLP/TableBench/resolve/main/TableBench.jsonl
Hugging Face is NOT reachable from this workspace (works on Colab/Kaggle). For tests use the
54-line sample with the same schema at /tmp/tbdl/ex.jsonl (copy it to tests/fixtures/
tablebench_sample.jsonl; it is Apache-2.0 data from the official GitHub repo
TableBench/TableBench eval_examples). Fields: id, qtype, qsubtype, table, question, answer,
instruction_type, instruction (+ others; ignore). `table` may be a dict, a JSON string, or a
Python-repr string ("{'columns': [...], 'data': [[...]]}") — handle all three (json.loads, then
ast.literal_eval). Cells may be numbers/None -> str ("" for None; ints without ".0"; keep floats
as Python str()).
Filter: qtype in {"FactChecking","NumericalReasoning"} (the AutoPrep paper uses FC and NR).
Deduplicate by id (the file has one row per question; if instruction_type variants appear,
keep the first per id).
table_id: "tb_" + sha1 of the canonical JSON of (columns, data) [:16] — so questions on the same
table share the id. Store tables in a dict.
check: TableBench uses exact match for FC and NR. Use WikiTQ's official denotation matcher
(`evaluator.check(pred, [answer])`) which does normalized exact match with numeric equality;
additionally accept a numeric prediction within relative 1e-2 of a numeric gold if the gold has
decimals (rounding differences, e.g. 2472.33 vs 2472.3333). Gold answers containing ", " that
are lists: split on ", " only if the answer has >1 comma-separated items AND the prediction has
the same number of items (try both whole-string and split; correct if either matches). Document
this in the module docstring.
task "qa"; default_sample n_tables=1000, q_per_table=8, min_q=1 (i.e. all FC+NR questions,
grouped by table; memory can only help on tables with >=2 questions — dataset_stats must report
how many questions sit on tables with >=2 questions).

## 2. Models + task-aware agents [owner F]

Files: prepmem/llm.py, prepmem/config.py, prepmem/agents/prompts.py, planner.py, analyzer.py,
tests/test_llm_models.py (new), tests/test_task_verify.py (new). Keep public signatures backward
compatible (new params optional with defaults that reproduce current behaviour).

### llm.py — OllamaClient
* New params: `think: bool | None = False`, `num_predict: int | None = 2048`.
  Payload: if think is not None: top-level `"think": think`; options gets
  `num_predict` when set. Recent Ollama accepts `think` for thinking-capable models
  (qwen3.5, gemma4). If the server returns HTTP 400 whose text mentions "think"/"thinking"
  (model does not support it), retry once WITHOUT the field and remember (`self._think_supported
  = False`) — this is a model-capability fallback, not an infra error.
* Strip any `<think>...</think>` block (and a leading unterminated `<think>` up to `</think>`)
  from `message.content` before returning. Ignore `message.thinking`.
* model_id must include think + num_predict so cache keys differ when they change:
  `f"ollama:{model}|think={think}|np={num_predict}"` — BUT keep the old id format exactly when
  think is None and num_predict is None (backward compat for existing caches/tests).
* `num_ctx` stays (default 8192).
* HTTP 4xx other than the think case = LLMError after retries (as today).

### config.py
New fields (with env PREPMEM_* + CLI flags, argparse `--dataset`, `--data-root`, `--think`
(bool: accept true/false/1/0), `--num-predict`):
* `dataset: str = "wtq"` (one of datasets.DATASETS; validate lazily by name tuple
  ("wtq","tabfact","tablebench") to avoid import cycles).
* `data_root: str = "data"`.
* `think: bool = False`; `num_predict: int = 2048`.
* default `model` becomes `"qwen3.5:9b"`.
* `n_tables`, `q_per_table`, `min_q`: default None meaning "use the dataset's default_sample";
  CLI still accepts ints. (Resolution happens in experiment.py; config just stores None.)
* `wtq_root` stays for backward compatibility: if user sets --wtq-root explicitly it wins for wtq;
  otherwise wtq root = os.path.join(data_root, "WikiTableQuestions").
  Provide `Config.dataset_root()` helper? No: experiment uses get_dataset(cfg.dataset, cfg.data_root);
  WTQDataset accepts an optional `root_override` = cfg.wtq_root if explicitly set. Implement:
  Config keeps a private flag `_wtq_root_explicit` (not in to_dict output... include it harmlessly).
* make_llm passes think/num_predict to OllamaClient.
* run_name default: if left "default", experiment sets it to f"{dataset}__{model_slug}" where
  model_slug = model with ":" and "/" replaced by "-". (Implement helper `default_run_name(cfg)`
  in config.py; experiment calls it.)

### Task-aware prompts (planner + analyzer)
* `Planner(llm, tracker, task="qa")`, `Analyzer(llm, tracker, max_retries=1, task="qa")`.
  task "qa": prompts byte-identical to today (existing tests prove this; cache stays valid).
  task "verify": the input text is a STATEMENT to be verified true/false against the table.
  - Planner: same system prompt plus one extra paragraph saying the "question" is a statement
    to verify; the sketch should be an SQL that checks the statement (e.g. SELECT CASE WHEN ...
    THEN 1 ELSE 0 END). The user message labels it "Statement:" instead of "Question:".
    Add one short worked example for verify.
  - Analyzer: ask for ONE SQLite query returning a single value: 1 if the statement is supported
    by the table, else 0 (e.g. SELECT CASE WHEN (...) THEN 1 ELSE 0 END). After running:
    if the query succeeded: first cell truthy (non-zero number, "1", "true", "yes") -> ["true"];
    no rows / NULL / zero / anything else -> ["false"]. If every attempt failed -> [] (wrong).
* The memory judge / programmer prompts do not change.
* Planner prompt must remain identical across conditions for a given (task, question, table)
  (it already is; do not add anything condition-dependent).

## 3. Integration [owner G, after E and F]
experiment.py, pipeline.py (only if needed), analysis.py, scripts/*.py, notebooks/colab_run.ipynb,
README.md, REPRODUCE.md, Makefile, requirements.txt, tests/test_experiment*.py:
* experiment: dataset = get_dataset(cfg.dataset, cfg.data_root[, wtq override]); sample from
  dataset.load() with cfg values or dataset.default_sample(); table_loader=dataset.read_table;
  check=lambda p,g,ex: dataset.check(p, ex); Components built with task=dataset.task.
  run_config.json records dataset, model, think, num_predict, resolved sample sizes.
  Mock backend must work for all three datasets (mock responder must answer verify prompts
  with a valid SQL returning 1).
* analysis: report title shows dataset + model; add `scripts/compare_runs.py` that reads several
  run dirs and writes one combined table (rows: model × condition, columns: dataset; cells:
  accuracy % and mean LLM calls) + a markdown file `results/summary_all.md`, plus a CSV
  `paper_reference.csv` template the student fills with the AutoPrep paper's reported numbers
  (columns: model, dataset, accuracy, source) shown as reference rows when present.
* scripts/run_matrix.py: runs the main matrix sequentially, resumable:
  models [qwen3.5:9b, gemma4:12b] × datasets [wtq, tabfact, tablebench] × conditions
  [none, prepmem]; flags --models --datasets --conditions --n-tables etc.; optional
  --ablation adds naive, exact, prepmem_noconflict for (qwen3.5:9b, wtq) only.
* Notebook: works on BOTH Google Colab (Drive for persistence) and Kaggle (/kaggle/working;
  Kaggle gives ~30 free GPU hours/week). Steps: GPU check; install Ollama; start server;
  pull qwen3.5:9b, gemma4:12b, nomic-embed-text; download the 3 datasets (download_data.py;
  if a bundled data zip was uploaded, unzip instead); dataset stats; smoke test (2 tables × 2
  questions, both conditions, both models) that prints seconds per question and an ETA for
  the full matrix; main matrix (one cell per model so a session can do one model); optional
  ablation; analysis + compare_runs; show tables/figures; zip results.

## 4. Conventions
Python 3.10+; only pandas, numpy, requests, matplotlib, pytest; logging not print in library
code; tests never need network or a real LLM; run `python3 -m pytest -q` (all green).
Only edit files you own.
