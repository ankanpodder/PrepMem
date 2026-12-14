#!/usr/bin/env python3
"""Build the report (summary.md, metrics.csv, PNG figures) for a run directory.

  python3 scripts/analyze.py --run-dir results/smoke [--embed-backend hashing|ollama]
Without --run-dir, uses {results_dir}/{run_name} from the usual config flags.
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.analysis import analyze  # noqa: E402
from prepmem.config import Config, make_embedder  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--run-dir", default="")
    extra.add_argument("--out-dir", default="")
    ns, rest = extra.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if "--embed-backend" not in rest:
        rest = rest + ["--embed-backend", "hashing"]
    cfg = Config.from_env_and_args(rest, parents=[extra])
    run_dir = ns.run_dir or cfg.run_dir
    res = analyze(run_dir, embedder=make_embedder(cfg), tau_high=cfg.tau_high,
                  out_dir=ns.out_dir or None)
    out = ns.out_dir or os.path.join(run_dir, "report")
    print(f"report: {os.path.join(out, 'summary.md')} ({len(res.get('figures', []))} figures)")


if __name__ == "__main__":
    main()
