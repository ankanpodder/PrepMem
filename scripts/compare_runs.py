#!/usr/bin/env python3
"""Combine run folders into one table: rows model x condition, columns dataset; cells
accuracy and mean LLM calls per question; plus reuse / calls saved / harm for the memory
conditions and the AutoPrep paper's numbers from paper_reference.csv (when filled).

  python3 scripts/compare_runs.py --results-dir results          # every run folder in it
  python3 scripts/compare_runs.py --run-dirs results/wtq__qwen3.5-9b results/tabfact__qwen3.5-9b
Writes <results-dir>/summary_all.md and <results-dir>/summary_all.csv (or --out-md/--out-csv).
"""
import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prepmem.compare import compare_runs, find_run_dirs  # noqa: E402

DEFAULT_PAPER_REF = os.path.join(ROOT, "paper_reference.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results",
                    help="scan every run folder in it (default: results)")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="explicit run folders (instead of scanning --results-dir)")
    ap.add_argument("--paper-ref", default=DEFAULT_PAPER_REF,
                    help="CSV with columns model,dataset,accuracy,source")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-csv", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_dirs = a.run_dirs if a.run_dirs else find_run_dirs(a.results_dir)
    out_md = a.out_md or os.path.join(a.results_dir, "summary_all.md")
    out_csv = a.out_csv or os.path.join(a.results_dir, "summary_all.csv")
    res = compare_runs(run_dirs, out_md, out_csv, a.paper_ref)
    print(f"{len(run_dirs)} run folders, {len(res['records'])} rows, "
          f"{len(res['references'])} paper reference rows -> {out_md}, {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
