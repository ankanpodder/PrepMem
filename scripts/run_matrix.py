#!/usr/bin/env python3
"""Run the main matrix: models x datasets x conditions, sequentially and resumably.

  python3 scripts/run_matrix.py --data-root data --results-dir results
  python3 scripts/run_matrix.py --models qwen3.5:9b                 # one model per session
  python3 scripts/run_matrix.py --models qwen3.5:9b --datasets wtq --ablation
  python3 scripts/run_matrix.py --backend mock --embed-backend hashing \\
      --data-root /tmp/data --results-dir /tmp/res --n-tables 2 --q-per-table 2   # smoke

Defaults: models qwen3.5:9b,gemma4:12b; datasets wtq,tabfact,tablebench; conditions
none,prepmem. --ablation adds naive,exact,prepmem_noconflict for (qwen3.5:9b, wtq) only
(change with --ablation-model / --ablation-dataset). Models are the OUTER loop, so Ollama
keeps one model loaded. Each (model, dataset) goes to <results-dir>/<dataset>__<model>;
finished questions are skipped, so re-running the same command resumes. Every other flag
(--data-root, --results-dir, --n-tables, --q-per-table, --min-q, --backend,
--embed-backend, --think, --num-predict, ...) is passed to each run's Config; --run-name
is ignored. At the end: scripts/analyze.py for each run folder, then compare_runs.
"""
import argparse
import dataclasses
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prepmem.config import Config, default_run_name, make_embedder  # noqa: E402
from prepmem.types import CONDITIONS  # noqa: E402

DEFAULT_MODELS = "qwen3.5:9b,gemma4:12b"
DEFAULT_DATASETS = "wtq,tabfact,tablebench"
DEFAULT_CONDITIONS = "none,prepmem"
ABLATION_CONDITIONS = ("naive", "exact", "prepmem_noconflict")


def _csv(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def plan_runs(models, datasets, conditions, ablation=False, ablation_model="qwen3.5:9b",
              ablation_dataset="wtq") -> list[tuple[str, str, list[str]]]:
    """[(model, dataset, conditions)] in run order: models outer, datasets inner."""
    runs = []
    for m in models:
        for d in datasets:
            conds = list(conditions)
            if ablation and m == ablation_model and d == ablation_dataset:
                conds += [c for c in ABLATION_CONDITIONS if c not in conds]
            conds = [c for c in CONDITIONS if c in conds] + [c for c in conds
                                                            if c not in CONDITIONS]
            runs.append((m, d, conds))
    return runs


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_matrix.py", add_help=False, allow_abbrev=False,
                                usage="%(prog)s [matrix flags] [Config flags]",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated Ollama models")
    p.add_argument("--datasets", default=DEFAULT_DATASETS,
                   help="comma-separated subset of wtq,tabfact,tablebench")
    p.add_argument("--conditions", default=DEFAULT_CONDITIONS,
                   help="main conditions (comma-separated)")
    p.add_argument("--ablation", action="store_true",
                   help="add naive,exact,prepmem_noconflict for the ablation pair")
    p.add_argument("--ablation-model", default="qwen3.5:9b")
    p.add_argument("--ablation-dataset", default="wtq")
    p.add_argument("--skip-analysis", action="store_true",
                   help="do not run analyze/compare_runs at the end")
    p.add_argument("--log-level", default="INFO",
                   help="INFO logs every question with an ETA; WARNING keeps it quiet")
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    extra = make_parser()
    if "-h" in argv or "--help" in argv:
        print(extra.format_help())
        print("Config flags (passed to every run; --model/--dataset/--run-name/--conditions "
              "are set by the matrix):\n")
        Config.from_env_and_args(["--help"])  # prints the Config flags and exits
    ns, rest = extra.parse_known_args(argv)
    logging.basicConfig(level=getattr(logging, ns.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if any(a == "--run-name" or a.startswith("--run-name=") for a in rest):
        print("note: --run-name is ignored; each run uses <dataset>__<model>")
    base = Config.from_env_and_args(rest)
    models, datasets = _csv(ns.models), _csv(ns.datasets)
    conditions = _csv(ns.conditions)
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        extra.error(f"unknown conditions {bad}; valid: {CONDITIONS}")
    runs = plan_runs(models, datasets, conditions, ns.ablation, ns.ablation_model,
                     ns.ablation_dataset)
    if ns.ablation and not any(m == ns.ablation_model and d == ns.ablation_dataset
                               for m, d, _ in runs):
        print(f"warning: --ablation needs model {ns.ablation_model} and dataset "
              f"{ns.ablation_dataset} in the matrix; no ablation run added")

    from prepmem.experiment import get_dataset_for, run_experiment
    missing = []
    for d in dict.fromkeys(d for _, d, _ in runs):  # fail fast, not hours into the matrix
        ds = get_dataset_for(dataclasses.replace(base, dataset=d))
        if not ds.available():
            missing.append(f"{d} (expected under {ds.root})")
    if missing:
        print("error: dataset(s) not available: " + "; ".join(missing) +
              ". Run scripts/download_data.py (or upload the files), or drop them from --datasets.",
              flush=True)
        return 2
    run_dirs = []
    t_all = time.time()
    for i, (model, dataset, conds) in enumerate(runs, 1):
        cfg = dataclasses.replace(base, model=model, dataset=dataset, conditions=conds,
                                  run_name="default")
        cfg.run_name = default_run_name(cfg)
        print(f"[{i}/{len(runs)}] model={model} dataset={dataset} conditions="
              f"{','.join(conds)} -> {cfg.run_dir}", flush=True)
        t0 = time.time()
        try:
            summary = run_experiment(cfg)
        except Exception as e:
            print(f"[{i}/{len(runs)}] FAILED {type(e).__name__}: {e}\n"
                  "Fix the problem (e.g. restart `ollama serve`, pull the model) and re-run "
                  "the same command: finished questions are skipped.", flush=True)
            raise
        new = sum(summary.values())
        print(f"[{i}/{len(runs)}] done: {new} new result lines, {cfg.n_tables} tables x "
              f"<= {cfg.q_per_table} q (min_q {cfg.min_q}), {time.time() - t0:.0f}s",
              flush=True)
        run_dirs.append(cfg.run_dir)
    print(f"matrix finished in {time.time() - t_all:.0f}s ({len(runs)} runs)", flush=True)

    if not ns.skip_analysis:
        from prepmem.analysis import analyze
        from prepmem.compare import compare_runs, find_run_dirs
        embedder = make_embedder(base)
        for d in run_dirs:
            analyze(d, embedder=embedder, tau_high=base.tau_high)
            print(f"report: {os.path.join(d, 'report', 'summary.md')}")
        all_dirs = find_run_dirs(base.results_dir)
        res = compare_runs(all_dirs, os.path.join(base.results_dir, "summary_all.md"),
                           os.path.join(base.results_dir, "summary_all.csv"),
                           os.path.join(ROOT, "paper_reference.csv"))
        print(f"summary: {res['md']} ({len(all_dirs)} run folders)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
