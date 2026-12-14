"""Combine several run directories into one table (rows: model x condition, columns:
dataset) plus optional reference rows from ``paper_reference.csv``.

Used by ``scripts/compare_runs.py`` and ``scripts/run_matrix.py``.
"""
from __future__ import annotations

import csv
import glob
import logging
import os
from collections import OrderedDict
from typing import Optional

from .analysis import (COND_ORDER, condition_metrics, load_results, load_run_config,
                       paired_vs_none)

log = logging.getLogger(__name__)

DATASET_ORDER = ["wtq", "tabfact", "tablebench"]
MODEL_ORDER = ["qwen3.5:9b", "gemma4:12b"]
CSV_FIELDS = ["model", "dataset", "condition", "run_dir", "n", "accuracy", "mean_llm_calls",
              "mean_llm_latency_s", "reuse_rate", "conflicts_flagged", "errors",
              "calls_saved_vs_none", "n_paired", "harm", "help", "net_delta", "mcnemar_p"]


def find_run_dirs(results_dir: str) -> list[str]:
    """Sub-directories of ``results_dir`` that hold a run_config.json and result JSONL."""
    out = []
    for cfg in sorted(glob.glob(os.path.join(results_dir, "*", "run_config.json"))):
        d = os.path.dirname(cfg)
        if glob.glob(os.path.join(d, "*__order*.jsonl")):
            out.append(d)
    return out


def _order(items, ref):
    return sorted(items, key=lambda x: (ref.index(x) if x in ref else len(ref), x))


def collect(run_dirs: list[str]) -> list[dict]:
    """One record per (model, dataset, condition) with metrics on the primary order seed."""
    recs: "OrderedDict[tuple, dict]" = OrderedDict()
    for d in run_dirs:
        cfg = load_run_config(d)
        rows = load_results(d)
        if not rows:
            continue
        model = cfg.get("model", "?")
        if cfg.get("backend") == "mock":
            model = f"{model} (mock)"
        dataset = cfg.get("dataset", "wtq")
        primary = min(r["order_seed"] for r in rows)
        prim = [r for r in rows if r["order_seed"] == primary]
        by_cond: dict = {}
        for r in prim:
            by_cond.setdefault(r["condition"], []).append(r)
        base = by_cond.get("none")
        for cond, rr in by_cond.items():
            m = condition_metrics(rr)
            rec = OrderedDict((k, "") for k in CSV_FIELDS)
            rec.update(model=model, dataset=dataset, condition=cond, run_dir=d, n=m["n"],
                       accuracy=m["accuracy"], mean_llm_calls=m["mean_llm_calls"],
                       mean_llm_latency_s=m["mean_llm_latency_s"], reuse_rate=m["reuse_rate"],
                       conflicts_flagged=m["conflicts_flagged"], errors=m["errors"])
            if base and cond != "none":
                p = paired_vs_none(base, rr, n_resamples=200)
                none_calls = condition_metrics(base)["mean_llm_calls"]
                rec.update(n_paired=p["n_paired"], harm=p["harm"], help=p["help"],
                           net_delta=p["net_delta"], mcnemar_p=p["mcnemar_p"],
                           calls_saved_vs_none=(1 - m["mean_llm_calls"] / none_calls
                                                if none_calls else ""))
            key = (model, dataset, cond)
            if key in recs and recs[key]["n"] >= rec["n"]:
                log.warning("duplicate %s in %s; keeping %s", key, d, recs[key]["run_dir"])
                continue
            recs[key] = rec
    return list(recs.values())


def read_paper_reference(path: Optional[str]) -> list[dict]:
    """Rows of paper_reference.csv (model, dataset, accuracy, source); '#' lines ignored."""
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    out = []
    for r in csv.DictReader(lines):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        if r.get("model") and r.get("dataset") and r.get("accuracy"):
            out.append(r)
    return out


def _model_key(m: str):
    base = m.replace(" (mock)", "")
    return (MODEL_ORDER.index(base) if base in MODEL_ORDER else len(MODEL_ORDER), m)


def _ds_key(d: str):
    return (DATASET_ORDER.index(d) if d in DATASET_ORDER else len(DATASET_ORDER), d)


def _pct(v) -> str:
    try:
        return f"{100 * float(v):.1f}%"
    except (TypeError, ValueError):
        return "-"


def _ref_acc(v: str) -> str:
    try:
        v = v.strip().rstrip('%')
        float(v)
        return f"{v}%"  # keep the paper's own precision (e.g. 66.09, 55.5)
    except ValueError:
        return v


def render_markdown(recs: list[dict], refs: list[dict]) -> str:
    datasets = _order({r["dataset"] for r in recs} | {r["dataset"] for r in refs},
                      DATASET_ORDER)
    models = sorted(OrderedDict.fromkeys(r["model"] for r in recs), key=_model_key)
    by = {(r["model"], r["dataset"], r["condition"]): r for r in recs}
    md = ["# PrepMem: all runs", "",
          "Cells: accuracy (mean logical LLM calls per question). Main order seed only. "
          "`none` = AutoPrep-style baseline without memory; `prepmem` = with memory.", ""]
    if recs:
        md.append("| model | condition | " + " | ".join(datasets) + " |")
        md.append("|---|---|" + "---|" * len(datasets))
        for m in models:
            conds = _order({r["condition"] for r in recs if r["model"] == m}, COND_ORDER)
            for c in conds:
                cells = []
                for d in datasets:
                    r = by.get((m, d, c))
                    cells.append(f"{_pct(r['accuracy'])} ({r['mean_llm_calls']:.2f}) "
                                 f"n={r['n']}" if r else "-")
                md.append(f"| {m} | {c} | " + " | ".join(cells) + " |")
        mem = [r for r in recs if r["condition"] != "none" and r["condition"] in
               ("exact", "prepmem", "prepmem_noconflict")]
        if mem:
            md += ["", "## Memory conditions vs `none`", "",
                   "Reuse rate = reused / planned derive+normalize steps. Calls saved = 1 - "
                   "calls / calls(none). Harm = right in none, wrong here; help = reverse "
                   "(paired, same questions).", ""]
            md.append("| model | condition | dataset | reuse rate | calls saved | harm | help "
                      "| net acc change | McNemar p |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for r in sorted(mem, key=lambda r: (models.index(r["model"]),
                                                COND_ORDER.index(r["condition"]),
                                                _ds_key(r["dataset"]))):
                def f(k, fmt):
                    return fmt(r[k]) if r[k] != "" else "-"
                md.append(f"| {r['model']} | {r['condition']} | {r['dataset']} | "
                          f"{_pct(r['reuse_rate'])} | {f('calls_saved_vs_none', _pct)} | "
                          f"{f('harm', str)} | {f('help', str)} | "
                          f"{f('net_delta', lambda v: f'{100 * v:+.1f} pts')} | "
                          f"{f('mcnemar_p', lambda v: f'{v:.3f}')} |")
    else:
        md.append("No runs with results found.")
    md += ["", "## Reference: numbers reported in the AutoPrep paper", ""]
    if refs:
        md += ["Quoted from the paper (larger models, full test sets); not re-run here, so "
               "they are not directly comparable with the sampled runs above.", ""]
        rmodels = list(OrderedDict.fromkeys(r["model"] for r in refs))
        rby = {(r["model"], r["dataset"]): r for r in refs}
        md.append("| model | " + " | ".join(datasets) + " | source |")
        md.append("|---|" + "---|" * (len(datasets) + 1))
        for m in rmodels:
            cells = [_ref_acc(rby[(m, d)]["accuracy"]) if (m, d) in rby else "-"
                     for d in datasets]
            srcs = "; ".join(OrderedDict.fromkeys(
                r.get("source", "") for r in refs if r["model"] == m and r.get("source")))
            md.append(f"| {m} | " + " | ".join(cells) + f" | {srcs} |")
    else:
        md.append("(none: fill `paper_reference.csv` with the AutoPrep paper's numbers to "
                  "show them here)")
    return "\n".join(md) + "\n"


def write_csv(recs: list[dict], refs: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS + ["source"])
        w.writeheader()
        for r in recs:
            w.writerow({**r, "source": "this study"})
        for r in refs:
            try:
                acc = float(r["accuracy"].rstrip("%")) / 100
            except ValueError:
                acc = r["accuracy"]
            w.writerow({"model": r["model"], "dataset": r["dataset"],
                        "condition": "paper_reported", "accuracy": acc,
                        "source": r.get("source", "")})


def compare_runs(run_dirs: list[str], out_md: str, out_csv: str,
                 paper_ref: Optional[str] = None) -> dict:
    recs = collect(run_dirs)
    refs = read_paper_reference(paper_ref)
    for p in (out_md, out_csv):
        if os.path.dirname(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(render_markdown(recs, refs))
    write_csv(recs, refs, out_csv)
    log.info("wrote %s and %s (%d rows, %d reference rows)", out_md, out_csv, len(recs),
             len(refs))
    return {"records": recs, "references": refs, "md": out_md, "csv": out_csv}
