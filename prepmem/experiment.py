"""Run conditions over a dataset sample (wtq / tabfact / tablebench); resumable JSONL output.

Output layout (``cfg.run_dir`` = ``{results_dir}/{run_name}``)::

    run_config.json                 the Config (api key redacted)
    sample.json                     {"tables": {table_id: [example ids in sample order]}, ...}
    {condition}__order{seed}.jsonl  one QAResult per line

Resumability: example ids already present in a JSONL file are not written again.
Because memory is per table and built up question by question, a table that is
only *partially* done is replayed from its first question (the already-written
questions are re-run silently to rebuild memory / the naive cache; with the LLM
disk cache this costs no new LLM calls) and only the missing lines are written.
Fully-done tables are skipped entirely.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Callable, Optional

from .llm import CallTracker
from .memory import MemoryAgent, MemoryStore
from .pipeline import MEMORY_CONDITIONS, PipelineContext, run_question
from .types import Example

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- mock backend

def _columns_from_prompt(text: str) -> list[str]:
    """Best-effort: column names from a planner prompt (lines ``- "Col": [...]`` after
    the last "Columns" header)."""
    idx = text.rfind("Now the real task")
    part = text[idx:] if idx >= 0 else text
    cols = []
    for m in re.finditer(r'^- ("(?:[^"\\]|\\.)*"):', part, re.MULTILINE):
        try:
            cols.append(json.loads(m.group(1)))
        except Exception:
            pass
    return cols


def _sql_first_column(text: str) -> Optional[str]:
    """Best-effort: first SQL column name in an analyzer prompt
    (``sql_name | original name | type`` lines)."""
    m = re.search(r"\(sql_name \| original name[^\n]*\n\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|", text)
    return m.group(1) if m else None


def mock_responder(messages: list[dict], role: str) -> str:
    """Deterministic stand-in for an LLM (smoke runs only).

    planner -> normalize the first column (intent "normalize values"; a no-op mapping)
    then a filter keeping all columns -- so memory reuse is exercised;
    programmer -> clean_string with an empty mapping (identity);
    analyzer -> SELECT of the first column LIMIT 1 (verify task: ``SELECT 1``, i.e. "true");
    memory_judge -> no distinction needed / same operation.
    """
    text = "\n".join(str(m.get("content", "")) for m in messages)
    if role == "planner":
        cols = _columns_from_prompt(text)
        ops = []
        if cols:
            ops.append({"op_type": "normalize", "source_columns": [cols[0]],
                        "intent": "normalize values", "output_column": cols[0],
                        "keep_columns": []})
        ops.append({"op_type": "filter", "source_columns": [], "intent": "keep all columns",
                    "output_column": None, "keep_columns": cols})
        return json.dumps({"sketch": "SELECT * FROM t", "operations": ops})
    if role == "analyzer":
        if "STATEMENT" in text or "Statement:" in text:  # verify task (TabFact)
            return json.dumps({"sql": "SELECT 1"})
        col = _sql_first_column(text)
        sql = f'SELECT "{col}" FROM t LIMIT 1' if col else "SELECT * FROM t LIMIT 1"
        return json.dumps({"sql": sql})
    if role in ("programmer", "executor_fix"):
        m = re.search(r"source column\(s\): (\[.*\])", text)
        col = None
        if m:
            try:
                col = (json.loads(m.group(1)) or [None])[0]
            except Exception:
                col = None
        return json.dumps({"function": "clean_string", "args": {"column": col, "mapping": {}}})
    if role == "memory_judge":
        return json.dumps({"needs_distinction": False, "same_operation": True,
                           "reason": "mock"})
    return "{}"


# --------------------------------------------------------------------------- helpers

def jsonl_path(run_dir: str, condition: str, order_seed: int) -> str:
    return os.path.join(run_dir, f"{condition}__order{order_seed}.jsonl")


def done_ids(path: str) -> set:
    ids = set()
    if not os.path.exists(path):
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["example_id"])
            except Exception:
                log.warning("skipping corrupt line in %s", path)
    return ids


def result_record(res) -> dict:
    """The JSONL line for a QAResult: ``to_dict()`` plus ``llm_latency_s`` (sum of LLM
    latencies; cached calls count with their originally recorded latency, so this is
    the cache-independent time metric) and ``cache_hits``."""
    d = res.to_dict()
    d["llm_latency_s"] = getattr(res, "llm_latency_s", None)
    d["cache_hits"] = getattr(res, "cache_hits", None)
    return d


def _terminate_last_line(path: str) -> None:
    """If a crash left a partial last line (no trailing newline), end it so that new
    results appended on resume are not glued onto the corrupt fragment (and lost)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")


def group_by_table(examples: list[Example]) -> "OrderedDict[str, list[Example]]":
    g: "OrderedDict[str, list[Example]]" = OrderedDict()
    for ex in examples:
        g.setdefault(ex.table_id, []).append(ex)
    return g


def reorder(sample: list[Example], order_seed: int) -> list[Example]:
    from .data import reorder_within_tables
    return reorder_within_tables(sample, order_seed)


class Components:
    """Builds the agents; injectable for tests (``factory`` attributes)."""

    def __init__(self, llm, tracker, max_retries: int = 1, task: str = "qa"):
        from .agents.analyzer import Analyzer
        from .agents.executor import Executor
        from .agents.planner import Planner
        from .agents.programmer import Programmer
        self.planner = Planner(llm, tracker, task=task)
        self.programmer = Programmer(llm, tracker)
        try:
            self.executor = Executor(self.programmer, max_retries=max_retries)
        except TypeError:
            self.executor = Executor(self.programmer)
        self.analyzer = Analyzer(llm, tracker, task=task)


def _fmt_eta(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:d}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


# --------------------------------------------------------------------------- core loop

def run_condition(sample: list[Example], condition: str, order_seed: int, out_path: str,
                  table_loader: Callable[[str], object], components, tracker: CallTracker,
                  check: Callable, embedder=None, llm=None, tau_high: float = 0.90,
                  tau_low: float = 0.75, progress: Optional[dict] = None) -> int:
    """Process one (condition, order seed). Returns number of lines written."""
    done = done_ids(out_path)
    written = 0
    progress = progress if progress is not None else {"done": 0, "total": len(sample),
                                                       "t0": time.time(), "new": 0}
    _terminate_last_line(out_path)
    with open(out_path, "a", encoding="utf-8") as fout:
        for table_id, exs in group_by_table(sample).items():
            todo = [e for e in exs if e.id not in done]
            if not todo:
                progress["done"] += len(exs)
                continue
            df = table_loader(table_id)
            store = MemoryStore(table_id)
            agent = None
            if condition in MEMORY_CONDITIONS:
                agent = MemoryAgent(store, embedder, llm, tracker, mode=condition,
                                    tau_high=tau_high, tau_low=tau_low)
            naive_cache: dict = {}
            for pos, ex in enumerate(exs):
                ctx = PipelineContext(planner=components.planner, executor=components.executor,
                                      analyzer=components.analyzer, tracker=tracker,
                                      check=lambda p, g, _ex=ex: check(p, g, _ex),
                                      memory=store if agent else None, memory_agent=agent,
                                      naive_cache=naive_cache, position=pos,
                                      order_seed=order_seed)
                # run_question re-raises infrastructure failures (llm.is_infra_error):
                # they abort the whole run here, before this question's line is written,
                # so a resume re-runs it.
                res = run_question(ex, df, condition, ctx)
                progress["done"] += 1
                if ex.id in done:
                    continue  # replayed only to rebuild memory state
                fout.write(json.dumps(result_record(res), ensure_ascii=False, default=str) + "\n")
                fout.flush()
                written += 1
                progress["new"] += 1
                el = time.time() - progress["t0"]
                remaining = progress["total"] - progress["done"]
                eta = el / max(1, progress["new"]) * remaining
                log.info("[%s order%d] %d/%d %s correct=%s calls=%d ETA %s", condition,
                         order_seed, progress["done"], progress["total"], ex.id, res.correct,
                         res.llm_calls, _fmt_eta(eta))
    return written


def get_dataset_for(cfg):
    """The Dataset named by ``cfg.dataset`` under ``cfg.data_root`` (an explicitly set
    ``wtq_root`` overrides the WTQ location)."""
    from .datasets import get_dataset
    kw = {}
    override = getattr(cfg, "wtq_root_override", None)
    if cfg.dataset == "wtq" and override:
        kw["root_override"] = override
    return get_dataset(cfg.dataset, cfg.data_root, **kw)


def resolve_sample_sizes(cfg, dataset) -> dict:
    """Fill ``cfg.n_tables/q_per_table/min_q`` left as None from ``dataset.default_sample()``
    (in place) and return the resolved values."""
    defaults = dataset.default_sample()
    for k in ("n_tables", "q_per_table", "min_q"):
        if getattr(cfg, k, None) is None:
            setattr(cfg, k, int(defaults[k]))
    return {k: getattr(cfg, k) for k in ("n_tables", "q_per_table", "min_q")}


def load_sample(cfg, dataset=None):
    from . import data
    dataset = dataset or get_dataset_for(cfg)
    resolve_sample_sizes(cfg, dataset)
    return data.sample_tables(dataset.load(), n_tables=cfg.n_tables,
                              q_per_table=cfg.q_per_table, min_q=cfg.min_q,
                              seed=cfg.sample_seed)


def write_meta(cfg, sample: list[Example], task: Optional[str] = None) -> None:
    os.makedirs(cfg.run_dir, exist_ok=True)
    cfgd = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
    if task:
        cfgd["task"] = task
    cfgd["n_sample_questions"] = len(sample)
    cfgd["n_sample_tables"] = len(group_by_table(sample))
    with open(os.path.join(cfg.run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfgd, f, indent=2, default=str)
    tables = OrderedDict((t, [e.id for e in exs]) for t, exs in group_by_table(sample).items())
    with open(os.path.join(cfg.run_dir, "sample.json"), "w", encoding="utf-8") as f:
        json.dump({"n_tables": len(tables), "n_questions": len(sample), "tables": tables,
                   "examples": [{"id": e.id, "table_id": e.table_id, "question": e.question,
                                 "answers": e.answers} for e in sample]},
                  f, indent=2, ensure_ascii=False)


def run_experiment(cfg, sample: Optional[list[Example]] = None, llm=None, embedder=None,
                   components=None, table_loader=None, check=None) -> dict:
    """Run every (order seed, condition). Optional args allow injection for tests or for
    a separate conflict-set run (pass ``sample``)."""
    from . import config as config_mod
    if getattr(cfg, "run_name", None) == "default" and hasattr(config_mod, "default_run_name"):
        cfg.run_name = config_mod.default_run_name(cfg)
    dataset = get_dataset_for(cfg)
    if sample is None:
        sample = load_sample(cfg, dataset)
    write_meta(cfg, sample, task=dataset.task)
    if llm is None:
        llm = config_mod.make_llm(cfg, mock_responder if cfg.backend == "mock" else None)
    if embedder is None:
        embedder = config_mod.make_embedder(cfg)
    tracker = CallTracker()
    if components is None:
        components = Components(llm, tracker, max_retries=getattr(cfg, "max_retries", 1),
                                task=dataset.task)
    if table_loader is None:
        table_loader = dataset.read_table
    if check is None:
        if dataset.name == "wtq":
            try:  # CoreNLP canonical gold values; absent (e.g. custom samples) -> raw gold
                dataset.gold_canon()
            except Exception:
                dataset._gold_canon = {}
        check = lambda p, g, ex: dataset.check(p, ex)  # noqa: E731

    total = len(sample) * len(cfg.order_seeds) * len(cfg.conditions)
    progress = {"done": 0, "total": total, "t0": time.time(), "new": 0}
    summary = {}
    log.info("run %s (dataset %s, model %s): %d tables, %d questions, conditions=%s, "
             "order seeds=%s", cfg.run_name, dataset.name, getattr(cfg, "model", "?"), len(group_by_table(sample)), len(sample), cfg.conditions,
             cfg.order_seeds)
    for seed in cfg.order_seeds:
        ordered = reorder(sample, seed)
        for cond in cfg.conditions:
            path = jsonl_path(cfg.run_dir, cond, seed)
            n = run_condition(ordered, cond, seed, path, table_loader, components, tracker,
                              check, embedder=embedder, llm=llm, tau_high=cfg.tau_high,
                              tau_low=cfg.tau_low, progress=progress)
            summary[os.path.basename(path)] = n
            tracker.records.clear()  # keep memory bounded; per-question snapshots are logged
            tracker.begin_question()
    log.info("done: %s", summary)
    return summary
