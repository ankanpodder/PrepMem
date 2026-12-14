#!/usr/bin/env python3
"""Run PrepMem conditions over one dataset sample (resumable). All flags: prepmem/config.py.

Example (offline smoke run):
  python3 scripts/run_experiment.py --backend mock --embed-backend hashing \
      --dataset wtq --data-root data --n-tables 3 --q-per-table 4 --min-q 4
The run folder defaults to <results-dir>/<dataset>__<model> (override with --run-name).
Extra flag: --conflict-csv PATH runs on a hand-checked WikiTQ conflict set instead.
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.config import Config  # noqa: E402
from prepmem.experiment import get_dataset_for, run_experiment  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--conflict-csv", default="")
    extra.add_argument("--log-level", default="INFO")
    ns, rest = extra.parse_known_args(argv)
    logging.basicConfig(level=getattr(logging, ns.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env_and_args(rest, parents=[extra])
    sample = None
    if ns.conflict_csv:
        from prepmem.conflicts import load_conflict_set
        if cfg.dataset != "wtq":
            raise SystemExit("--conflict-csv needs --dataset wtq")
        sample = load_conflict_set(ns.conflict_csv, get_dataset_for(cfg).load())
        logging.info("conflict set: %d examples", len(sample))
    summary = run_experiment(cfg, sample=sample)
    print(f"results in {cfg.run_dir}: {summary}")


if __name__ == "__main__":
    main()
