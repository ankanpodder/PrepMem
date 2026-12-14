#!/usr/bin/env python3
"""Print statistics of the configured sample (tables, questions, questions per table).

  python3 scripts/sample_tables.py --dataset tabfact --data-root data
Sample sizes left unset use the dataset's default sample.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.config import Config  # noqa: E402
from prepmem.data import sample_tables  # noqa: E402
from prepmem.experiment import get_dataset_for, resolve_sample_sizes  # noqa: E402


def main(argv=None):
    cfg = Config.from_env_and_args(argv)
    ds = get_dataset_for(cfg)
    if not ds.available():
        print(f"{cfg.dataset}: data not found under {ds.root} (run scripts/download_data.py)")
        return 1
    resolve_sample_sizes(cfg, ds)
    exs = ds.load()
    per_all = Counter(e.table_id for e in exs)
    eligible = sum(1 for n in per_all.values() if n >= cfg.min_q)
    sample = sample_tables(exs, cfg.n_tables, cfg.q_per_table, cfg.min_q, cfg.sample_seed)
    per = Counter(e.table_id for e in sample)
    print(f"{cfg.dataset}: {len(exs)} questions on {len(per_all)} tables; "
          f"{eligible} tables have >= {cfg.min_q} questions")
    print(f"sample (n_tables={cfg.n_tables}, q_per_table={cfg.q_per_table}, min_q={cfg.min_q}, "
          f"seed {cfg.sample_seed}): {len(per)} tables, {len(sample)} questions")
    if per:
        counts = sorted(per.values())
        print(f"questions per table: min {counts[0]}, max {counts[-1]}, "
              f"mean {sum(counts) / len(counts):.2f}")
    for tid, n in per.items():
        try:
            df = ds.read_table(tid)
            shape = f"{df.shape[0]} rows x {df.shape[1]} cols"
        except Exception as e:  # pragma: no cover
            shape = f"unreadable ({e})"
        print(f"  {tid}: {n} questions, {shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
