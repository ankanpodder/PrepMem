#!/usr/bin/env python3
"""Print dataset statistics: #examples, #tables, questions-per-table histogram,
#questions on tables with >= 2 questions, and what the default sample yields.

Usage:
  python scripts/dataset_stats.py wtq --data-root data
  python scripts/dataset_stats.py tablebench --file tests/fixtures/tablebench_sample.jsonl
  python scripts/dataset_stats.py all --data-root data
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.data import sample_tables  # noqa: E402
from prepmem.datasets import DATASETS, get_dataset  # noqa: E402


def stats(ds, n_tables=None, q_per_table=None, min_q=None, seed=0) -> dict:
    """Compute the statistics dict for a dataset (used by the CLI and tests)."""
    exs = ds.load()
    per = Counter(e.table_id for e in exs)
    hist = Counter(per.values())
    samp = dict(ds.default_sample())
    for k, v in (("n_tables", n_tables), ("q_per_table", q_per_table), ("min_q", min_q)):
        if v is not None:
            samp[k] = v
    sample = sample_tables(exs, samp["n_tables"], samp["q_per_table"], samp["min_q"], seed)
    sper = Counter(e.table_id for e in sample)
    return {
        "dataset": ds.name,
        "task": ds.task,
        "n_examples": len(exs),
        "n_tables": len(per),
        "hist": dict(sorted(hist.items())),
        "q_on_multi_tables": sum(n for n in per.values() if n >= 2),
        "n_multi_tables": sum(1 for n in per.values() if n >= 2),
        "eligible_tables": sum(1 for n in per.values() if n >= samp["min_q"]),
        "sample_params": samp,
        "sample_tables": len(sper),
        "sample_questions": len(sample),
        "sample_q_on_multi_tables": sum(n for n in sper.values() if n >= 2),
    }


def print_stats(s: dict) -> None:
    print(f"== {s['dataset']} (task {s['task']})")
    print(f"examples: {s['n_examples']}   tables: {s['n_tables']}")
    print("questions per table (count: #tables):")
    for k, v in s["hist"].items():
        print(f"  {k:>4}: {v}")
    print(f"questions on tables with >= 2 questions: {s['q_on_multi_tables']} "
          f"({s['n_multi_tables']} tables)")
    p = s["sample_params"]
    print(f"sample n_tables={p['n_tables']} q_per_table={p['q_per_table']} min_q={p['min_q']}: "
          f"{s['eligible_tables']} eligible tables -> {s['sample_tables']} tables, "
          f"{s['sample_questions']} questions "
          f"({s['sample_q_on_multi_tables']} on tables with >= 2 sampled questions)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=DATASETS + ("all",))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--wtq-root", default=None, help="explicit WikiTableQuestions root")
    ap.add_argument("--file", default=None, help="TableBench jsonl override")
    ap.add_argument("--n-tables", type=int, default=None)
    ap.add_argument("--q-per-table", type=int, default=None)
    ap.add_argument("--min-q", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    names = DATASETS if a.dataset == "all" else (a.dataset,)
    rc = 0
    for name in names:
        kw = {}
        if name == "wtq" and a.wtq_root:
            kw["root_override"] = a.wtq_root
        if name == "tablebench" and a.file:
            kw["file"] = a.file
        ds = get_dataset(name, a.data_root, **kw)
        if not ds.available():
            print(f"== {name}: not available under {a.data_root} (run scripts/download_data.py)")
            rc = 1
            continue
        print_stats(stats(ds, a.n_tables, a.q_per_table, a.min_q, a.seed))
    return rc


if __name__ == "__main__":
    sys.exit(main())
