# PrepMem — build specification (source of truth for all contributors)

PrepMem extends AutoPrep (Fan et al., PVLDB 2025) with a cross-question memory of
data-prep operations, and measures when reuse is safe. Everything must run at $0:
real runs use a local Ollama server (Colab T4 or laptop); tests use a mock LLM.

Python 3.10+ compatible code (tests run here on 3.13). Dependencies allowed:
pandas, numpy, requests, matplotlib, pytest. Standard library `sqlite3` is the SQL
engine. No other third-party packages.

## Package layout (owner in brackets)

```
prepmem/
  __init__.py              [lead]  version only
  types.py                 [lead]  shared dataclasses — DO NOT CHANGE SIGNATURES
  config.py                [A]     Config dataclass + load from env/CLI
  llm.py                   [lead]  LLM clients, disk cache, call tracker (DONE — read it, do not edit)
  embed.py                 [A]     embedding clients (Ollama + offline fallback)
  data.py                  [A]     WTQ loading, table reading, sampling
  evaluator.py             [A]     WTQ official denotation matcher (py3)
  tableio.py               [A]     column-name sanitizing, DataFrame <-> sqlite
  functions.py             [B]     the function pool (deterministic, no LLM)
  agents/__init__.py       [B]
  agents/planner.py        [B]     Chain-of-Clauses planner
  agents/programmer.py     [B]     picks a pool function + arguments for one op
  agents/executor.py       [B]     runs a step, retry loop with error feedback
  agents/analyzer.py       [B]     NL2SQL over the prepared table
  agents/prompts.py        [B]     all prompt templates
  memory.py                [C]     MemoryStore + MemoryAgent (reuse decisions, safety)
  pipeline.py              [C]     answer one question under one condition
  experiment.py            [C]     run conditions over a sample, resumable, JSONL out
  analysis.py              [C]     metrics, tables, figures
  conflicts.py             [C]     build the conflict set (candidates for hand check)
scripts/                   [C]     CLI entry points (run_experiment.py, analyze.py, build_conflicts.py, sample_tables.py)
tests/                     [each]  pytest; test_<module>.py for own modules
notebooks/colab_run.ipynb  [D]     Colab: install Ollama, pull models, run, download results
README.md, requirements.txt [D]
```

Only edit files you own. If you need a change in another owner's file, write it
in your final report instead.

## Shared types (prepmem/types.py) — summary

* `Op`: one logical operation from the Planner.
  `op_type` in {"derive","normalize","filter"}; `source_columns: list[str]`
  (original column names as in the table); `intent: str` (short natural-language
  description, e.g. "format date as %Y-%m-%d"); `output_column: str | None`
  (for derive: new column name; for normalize: same as the single source column;
  for filter: None); `keep_columns: list[str]` (filter only).
* `Step`: an executed op = `op` + `function` (pool function name) + `args: dict`
  + `output_values: list` (one per row, the produced column) + `value_mapping:
  dict[str, str]` (raw-string -> output-string, for normalize/derive on a single
  source column; may be empty) + `code_repr: str` (human-readable call) +
  `ok: bool` + `error: str | None` + `n_llm_calls: int`.
* `MemoryRecord`: a stored step: `table_id`, `source_columns`, `op_type`,
  `intent`, `intent_norm` (normalized string key), `function`, `args`,
  `output_column`, `output_values`, `value_mapping`, `question_id` that created it,
  `created_order: int`, `embedding: list[float] | None`.
* `ReuseDecision`: `op` (planned), `action` in {"reuse","build","conflict_rebuild"},
  `record` (MemoryRecord | None), `match_kind` in {"exact","semantic","judge",None},
  `similarity: float | None`, `reason: str`.
* `QAResult`: one (question, condition) outcome: ids, question, gold, predicted
  answer list, correct bool, plan (list[Op] as dicts), steps summary, decisions,
  `llm_calls: int` (logical calls), `llm_calls_by_role: dict[str,int]`,
  `prompt_tokens`, `completion_tokens`, `wall_time_s`, `error`.

## LLM layer (llm.py) [lead — implemented]

Actual API: `client.chat(messages, role=..., tracker=tracker) -> str`; `chat_json(client, messages, role, tracker)`; `CachedLLM(inner, path)`; `MockLLM(responder)`; `CallTracker().begin_question()/snapshot()`.

* `class LLMClient` (abstract): `chat(messages: list[dict], role: str, **kw) -> str`.
  `role` is one of "planner","programmer","executor_fix","analyzer","memory_judge".
* Implementations: `OllamaClient(base_url, model, temperature=0.0, seed=0,
  num_ctx=8192, timeout=300)` calling POST {base_url}/api/chat with
  `stream=false`, `options={temperature, seed, num_ctx}`; reads
  `message.content`, `prompt_eval_count`, `eval_count`.
  `OpenAICompatClient(base_url, model, api_key)` for /v1/chat/completions
  (backup: Gemini OpenAI-compatible endpoint, Groq, local vLLM).
  `MockLLM(responder: Callable[[list[dict], str], str])` for tests.
* `CachedLLM(inner, cache_path)`: sqlite cache keyed by sha256 of
  (model id, messages JSON, temperature, seed). Cache hit returns stored text and
  stored token counts. Thread-safe enough for single process.
* `CallTracker`: context object; every `chat` call records role, prompt tokens,
  completion tokens, latency, cached flag. `begin_question()` / `snapshot()`
  give per-question counts. IMPORTANT: logical calls are counted whether or not
  they hit the cache (metrics are about the method, not our cache).
  Latency for cached calls = the originally recorded latency.
* `chat_json(client, messages, role, tracker) -> dict|list`: calls chat, extracts
  the first JSON object/array from the reply (handles ```json fences and
  surrounding prose); on parse failure retries once with a "Return only valid
  JSON" reminder; raises `LLMParseError` if still invalid.

## Embeddings (embed.py) [A]

* `Embedder.embed(texts) -> list[list[float]]`, `cosine(a,b)`.
* `OllamaEmbedder(base_url, model="nomic-embed-text")` via POST /api/embed.
* `HashingEmbedder(dim=512)`: offline char 3-gram hashing vectors (deterministic),
  used in tests and as fallback.

## Data (data.py, evaluator.py, tableio.py) [A]

* WTQ root default: env `WTQ_ROOT` or `data/WikiTableQuestions`. Provide
  `scripts`-free helper `download_wtq(dest)` that fetches
  https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip
* `load_split(root, split="test") -> list[Example]` where test =
  data/pristine-unseen-tables.tsv. Example fields: `id`, `question`,
  `table_id` (context path e.g. "csv/204-csv/803.csv"), `answers: list[str]`
  (targetValue split on '|').
* `read_table(root, table_id) -> pandas.DataFrame` of strings (all cells str,
  NaN -> ""), header from first row; dedupe duplicate/empty header names
  ("col", "col_2", ...). Newlines in headers replaced with space.
* `sample_tables(examples, n_tables, q_per_table, min_q, seed) -> list[Example]`:
  pick tables with >= min_q questions, random choice with seed, take the first
  q_per_table questions of each table in a seeded shuffled order; return
  examples grouped by table in that order (order matters for memory).
* `evaluator.check(predicted: list[str], gold: list[str]) -> bool` using the
  official WTQ matcher (port /home/claude/feas/scripts/wtq_eval.py; verify it).
* `tableio.sql_name(col) -> str` (lowercase, non-alnum -> "_", prefix "c_" if
  starts with digit or empty, ensure uniqueness via `sql_names(cols)`),
  `to_sqlite(df, conn, name="t")` storing everything as TEXT except columns whose
  values all parse as numbers (store REAL). `run_sql(conn, sql) -> list[list]`.

## Function pool (functions.py) [B]

Deterministic, no LLM. Each function takes `df: pd.DataFrame` + args and returns
`(output_values: list, value_mapping: dict[str,str])`; must not mutate df.
* `extract(df, column, pattern, group=1)` — regex search; no match -> fallback
  arg `default` (default "").
* `calculate(df, columns, expression)` — safe arithmetic over named columns
  (parse numbers with `to_number`); expression uses `col("name")` or `x["name"]`;
  evaluate with a restricted AST evaluator (no exec/eval of arbitrary code).
* `map_to_boolean(df, column, true_values=None, pattern=None)`.
* `concatenate(df, columns, sep=" ")`.
* `to_numerical(df, column, mode="first_number"|"fraction"|"strip")` — robust
  number parsing (commas, %, currency, "1-1/8" -> 1.125, trailing marks like
  "2*"). Unparseable -> "" (empty).
* `format_datetime(df, column, out_format="%Y-%m-%d")` — robust date parsing of
  mixed formats (e.g. "September 1", "11-24", "December 1, 2013", "Jan. 1st",
  "02/22", "1994"), year may be missing -> keep "xxxx" placeholder as in WTQ
  ("xx-11-24" style is NOT needed; output e.g. "1994-10-15" or "????-11-24" —
  choose and document one convention; SQL sorting must still work).
* `clean_string(df, column, mapping: dict[str,str])` — exact-value replacement;
  unmapped values unchanged.
* `custom_code(df, column, code)` — restricted: a single Python lambda body over
  `x` (the cell string) evaluated by the same safe AST evaluator with a whitelist
  (str methods, re.search/re.sub via helper, int/float/len/round). If unsafe ->
  raise `UnsafeCode`.
* `filter_columns(df, keep_columns) -> pd.DataFrame`.
* `REGISTRY: dict[str, callable]` and `POOL_DOC: str` (text description of every
  function and its args for prompts).
* `value_mapping` for single-source-column functions: map each distinct raw cell
  string -> output string.

## Agents [B]

All agents take an `LLMClient` + `CallTracker`. Prompts in prompts.py.
* `Planner.plan(question, df) -> list[Op]` — Chain-of-Clauses: one LLM call that
  (1) writes an SQL-like analysis sketch, (2) lists operations as JSON with
  fields op_type/source_columns/intent/output_column/keep_columns. Show the model
  the column names and up to 5 distinct sample values per column (truncate long
  cells to 60 chars). Validate: drop ops whose source columns don't exist; ensure
  at most one filter, placed last; if none, add a filter keeping all columns used.
  Normalize output_column = its source column.
* `Programmer.write(op, df) -> (function_name, args)` — one LLM call per op,
  showing POOL_DOC and up to 15 distinct values of the source column(s).
* `Executor.run(op, df, programmer) -> Step` — call programmer, run the pool
  function; on exception or if >50% outputs empty for a derive/normalize, send the
  error/diagnosis back (role "executor_fix") for at most `max_retries=1` new
  attempt. Records n_llm_calls.
* `apply_step(df, step) -> df` — normalize: overwrite source column with outputs
  (AutoPrep behaviour); derive: add output_column. Filter handled by
  `functions.filter_columns`.
* `Analyzer.answer(question, df) -> list[str]` — one LLM call: given schema with
  SQL-safe names (mapping shown) and 3 sample rows, write ONE SQLite query; run
  it; on SQL error retry once with the error (role "analyzer"). Answer = all
  values of the result (flattened, row-major), stringified; numbers that are
  whole floats printed as ints. Store the final SQL in `self.last_sql` and the
  last error (or None) in `self.last_error`.

## Memory + pipeline [C]

Conditions (string ids):
* `none` — AutoPrep-style: plan, build every derive/normalize, filter, analyze.
* `naive` — if a prepared table from an earlier question on the same table
  exists, skip planning/building and analyze that table as-is (incl. its earlier
  filter); else behave like `none` and store the prepared table.
* `exact` — operation cache: reuse a stored step only on exact key match
  (table_id, op_type, tuple(source_columns), intent_norm); no conflict check.
  Filter never reused.
* `prepmem` — exact match, else semantic match (cosine >= tau_high=0.90 ->
  reuse; tau_low=0.75 <= cos < tau_high -> one LLM judge call "same operation?")
  restricted to same table_id, op_type, source_columns; then the conflict check
  below before any reuse. Filter never reused.
* `prepmem_noconflict` — prepmem without the conflict check (ablation).

Conflict check (normalize/derive records with a value_mapping): find merged
groups (>=2 distinct raw values mapping to the same output). If any merged group
exists and (a) a raw value of a merged group (lowercased) appears as a substring
of the question, or a question token appears in a raw value but not in its
mapped output, -> conflict; else (b) ask the LLM judge once (role
"memory_judge"): "Does answering this question require distinguishing these raw
values: ...?" yes -> conflict. Conflict -> action "conflict_rebuild" (build the
op fresh from the original table, store as a new record version).

The planner runs for every question in every condition except naive-with-hit
(memory decisions need the plan). Reused steps cost 0 programmer/executor calls.
Every question always starts from the ORIGINAL table; reused steps are applied
to it by re-applying stored `output_values` (same table, same rows).

`experiment.py`: for each condition, process the sample in order with a fresh
MemoryStore per table (memory is per table; reset between tables). Write one
JSON line per (condition, question) to results/<run_name>/<condition>.jsonl;
skip already-done (resumable). Option to run question-order shuffles: seeds
list; order seed included in output.

`analysis.py`: per condition: accuracy, mean logical LLM calls (total and by
role), tokens, wall time, reuse rate (reused ops / planned derive+normalize
ops), conflicts flagged, harm rate (correct in `none` but wrong in condition,
over questions present in both), help rate (reverse). RQ1 "reuse potential"
from `none` logs: share of planned derive/normalize ops on a table whose
(op_type, source_columns, intent_norm) already appeared earlier on that table;
also by semantic similarity >= tau_high using the embedder. Outputs: markdown
tables + PNG figures (accuracy vs calls scatter, reuse by op type, harm
breakdown, order sensitivity) into results/<run_name>/report/.

`conflicts.py`: scan the sample for tables with a column whose values contain
parenthetical/qualifier variants (e.g. "hard" vs "hard (i)", "won" vs
"won (pen.)") and emit candidate question PAIRS (one existing WTQ question +
a template for a distinguishing question) to a CSV for hand-checking; plus a
small loader that reads the hand-checked CSV into Examples for a separate run.

## Conventions

* Logging via `logging`; no prints in library code.
* Every LLM call goes through `CachedLLM` + `CallTracker`.
* Seeds everywhere; temperature 0.
* Tests must not need network or an LLM: use MockLLM with scripted responses.
