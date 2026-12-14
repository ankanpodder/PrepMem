#!/usr/bin/env python3
"""Emit conflict candidate pairs (CSV for hand checking) from the configured sample.

  python3 scripts/build_conflicts.py --out results/conflict_candidates.csv \
      --n-tables 200 --q-per-table 8 --min-q 4 [--all-test]
--all-test scans every test table instead of the sample. WikiTQ only (the conflict
candidates use WTQ questions); sample sizes left unset use the WTQ default sample.
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.config import Config  # noqa: E402
from prepmem.conflicts import build_candidates, write_candidates_csv  # noqa: E402
from prepmem.data import sample_tables  # noqa: E402
from prepmem.experiment import get_dataset_for, resolve_sample_sizes  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--out", default="")
    extra.add_argument("--all-test", action="store_true")
    extra.add_argument("--max-per-table", type=int, default=3)
    ns, rest = extra.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env_and_args(rest, parents=[extra])
    if cfg.dataset != "wtq":
        logging.warning("build_conflicts supports WikiTQ only; ignoring --dataset %s",
                        cfg.dataset)
        cfg.dataset = "wtq"
    ds = get_dataset_for(cfg)
    if not ds.available():
        print(f"WikiTQ not found under {ds.root} (run scripts/download_data.py --datasets wtq)")
        return 1
    exs = ds.load()
    if not ns.all_test:
        resolve_sample_sizes(cfg, ds)
        exs = sample_tables(exs, cfg.n_tables, cfg.q_per_table, cfg.min_q, cfg.sample_seed)
    rows = build_candidates(exs, ds.read_table, ns.max_per_table)
    out = ns.out or os.path.join(cfg.results_dir, "conflict_candidates.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    write_candidates_csv(rows, out)
    print(f"{len(rows)} candidate pairs from {len({r['table_id'] for r in rows})} tables -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
