"""Metrics, paired comparisons, RQ1 reuse potential, report (markdown + PNG).

Main metrics use the primary order seed (the smallest present); an
order-sensitivity table reports accuracy per order seed when several exist.
"""
from __future__ import annotations

import csv
import glob
import json
import logging
import math
import os
import random
import re
from collections import OrderedDict, defaultdict
from typing import Optional

from .memory import normalize_intent

log = logging.getLogger(__name__)

PREP_TYPES = ("derive", "normalize")
COND_ORDER = ["none", "naive", "exact", "prepmem", "prepmem_noconflict"]


# --------------------------------------------------------------------------- loading

def load_results(run_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*__order*.jsonl"))):
        m = re.match(r"(.+)__order(-?\d+)\.jsonl$", os.path.basename(path))
        cond, seed = m.group(1), int(m.group(2))
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                r.setdefault("condition", cond)
                if r.get("order_seed") is None:
                    r["order_seed"] = seed
                rows.append(r)
    return rows


def load_run_config(run_dir: str) -> dict:
    """``run_config.json`` of a run directory ({} if missing or unreadable)."""
    try:
        with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def run_label(run_dir: str, cfg: Optional[dict] = None) -> str:
    """"dataset <d>, model <m>" from run_config.json (old runs: dataset wtq)."""
    cfg = load_run_config(run_dir) if cfg is None else cfg
    if not cfg:
        return ""
    return f"dataset {cfg.get('dataset', 'wtq')}, model {cfg.get('model', '?')}"


def _by(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k) for k in keys)].append(r)
    return out


def _sorted_conds(conds):
    return sorted(conds, key=lambda c: (COND_ORDER.index(c) if c in COND_ORDER else 99, c))


# --------------------------------------------------------------------------- statistics

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of min(b,c) with n=b+c, p=0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(base: list[int], cond: list[int], n_resamples: int = 1000,
                        seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of (cond - base) and its percentile bootstrap CI (paired resampling)."""
    n = len(base)
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = [c - b for b, c in zip(base, cond)]
    mean = sum(diffs) / n
    rng = random.Random(seed)
    stats = []
    for _ in range(n_resamples):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        stats.append(s / n)
    stats.sort()
    lo = stats[int(math.floor(alpha / 2 * n_resamples))]
    hi = stats[min(n_resamples - 1, int(math.ceil((1 - alpha / 2) * n_resamples)) - 1)]
    return mean, lo, hi


# --------------------------------------------------------------------------- per-condition

def condition_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    planned = reused = conflicts = 0
    by_type_planned = defaultdict(int)
    by_type_reused = defaultdict(int)
    match_kinds = defaultdict(int)
    naive_hits = 0
    roles = defaultdict(int)
    for r in rows:
        for op in r.get("plan") or []:
            if op.get("op_type") in PREP_TYPES:
                planned += 1
                by_type_planned[op["op_type"]] += 1
        for d in r.get("decisions") or []:
            a = d.get("action")
            if a == "naive_reuse":
                naive_hits += 1
                continue
            t = (d.get("op") or {}).get("op_type")
            if a == "reuse":
                reused += 1
                by_type_reused[t] += 1
                match_kinds[d.get("match_kind") or "?"] += 1
            elif a == "conflict_rebuild":
                conflicts += 1
        for k, v in (r.get("llm_calls_by_role") or {}).items():
            roles[k] += v
    m = OrderedDict()
    m["n"] = n
    m["accuracy"] = sum(1 for r in rows if r.get("correct")) / n
    m["mean_llm_calls"] = sum(r.get("llm_calls", 0) for r in rows) / n
    for role in ("planner", "programmer", "executor_fix", "analyzer", "memory_judge"):
        m[f"calls_{role}"] = roles.get(role, 0) / n
    m["mean_prompt_tokens"] = sum(r.get("prompt_tokens", 0) for r in rows) / n
    m["mean_completion_tokens"] = sum(r.get("completion_tokens", 0) for r in rows) / n
    lat = [r["llm_latency_s"] for r in rows if r.get("llm_latency_s") is not None]
    # Primary time metric: summed LLM latency (cached calls use their originally recorded
    # latency). Wall time is NOT comparable across conditions: later conditions hit the
    # shared disk cache (e.g. the planner call) and look artificially fast.
    m["mean_llm_latency_s"] = sum(lat) / len(lat) if lat else float("nan")
    m["mean_wall_s"] = sum(r.get("wall_time_s", 0.0) for r in rows) / n
    m["planned_prep_ops"] = planned
    m["reused_ops"] = reused
    m["reuse_rate"] = reused / planned if planned else 0.0
    for t in PREP_TYPES:
        m[f"reuse_rate_{t}"] = (by_type_reused[t] / by_type_planned[t]
                                if by_type_planned[t] else 0.0)
    m["reuse_exact"] = match_kinds.get("exact", 0)
    m["reuse_semantic"] = match_kinds.get("semantic", 0)
    m["reuse_judge"] = match_kinds.get("judge", 0)
    m["conflicts_flagged"] = conflicts
    m["naive_hits"] = naive_hits
    m["errors"] = sum(1 for r in rows if r.get("error"))
    return m


def paired_vs_none(base_rows: list[dict], cond_rows: list[dict], n_resamples: int = 1000,
                   seed: int = 0) -> dict:
    b = {r["example_id"]: r for r in base_rows}
    c = {r["example_id"]: r for r in cond_rows}
    ids = sorted(set(b) & set(c))
    bv = [int(bool(b[i].get("correct"))) for i in ids]
    cv = [int(bool(c[i].get("correct"))) for i in ids]
    harm = sum(1 for x, y in zip(bv, cv) if x == 1 and y == 0)
    help_ = sum(1 for x, y in zip(bv, cv) if x == 0 and y == 1)
    n = len(ids)
    mean, lo, hi = paired_bootstrap_ci(bv, cv, n_resamples, seed)
    harmed = [c[i] for i, x, y in zip(ids, bv, cv) if x == 1 and y == 0]
    return OrderedDict(
        n_paired=n, harm=harm, help=help_,
        harm_rate=harm / n if n else 0.0, help_rate=help_ / n if n else 0.0,
        net_delta=mean, ci_low=lo, ci_high=hi, mcnemar_p=mcnemar_exact(harm, help_),
        harmed_with_reuse=sum(1 for r in harmed if any(
            d.get("action") in ("reuse", "naive_reuse") for d in r.get("decisions") or [])),
        harmed_with_conflict=sum(1 for r in harmed if any(
            d.get("action") == "conflict_rebuild" for d in r.get("decisions") or [])),
        harmed_with_error=sum(1 for r in harmed if r.get("error")),
    )


# --------------------------------------------------------------------------- RQ1

def reuse_potential(none_rows: list[dict], embedder=None, tau_high: float = 0.90) -> dict:
    """Share of planned derive/normalize ops whose key already appeared earlier on the
    same table (exact) or with cosine >= tau_high on same op_type+source_columns."""
    if embedder is None:
        from .embed import HashingEmbedder
        embedder = HashingEmbedder(512)
    from .embed import cosine
    out = {"total": 0, "exact": 0, "semantic": 0,
           "by_type": {t: {"total": 0, "exact": 0, "semantic": 0} for t in PREP_TYPES}}
    for (tid,), rows in _by(none_rows, "table_id").items():
        rows = sorted(rows, key=lambda r: r.get("position", 0))
        seen_keys = set()
        seen_ops = []  # (op_type, tuple(cols), text)
        for r in rows:
            cur = []
            for op in r.get("plan") or []:
                t = op.get("op_type")
                if t not in PREP_TYPES:
                    continue
                cols = tuple(op.get("source_columns") or [])
                norm = normalize_intent(op.get("intent", ""))
                key = (t, cols, norm)
                out["total"] += 1
                out["by_type"][t]["total"] += 1
                ex = key in seen_keys
                sem = ex
                if not ex:
                    prev = [p for p in seen_ops if p[0] == t and p[1] == cols]
                    if prev:
                        v = embedder.embed([norm or op.get("intent", "")])[0]
                        pv = embedder.embed([p[2] for p in prev])
                        sem = max(cosine(v, x) for x in pv) >= tau_high
                if ex:
                    out["exact"] += 1
                    out["by_type"][t]["exact"] += 1
                if sem:
                    out["semantic"] += 1
                    out["by_type"][t]["semantic"] += 1
                cur.append((key, (t, cols, norm or op.get("intent", ""))))
            for key, sop in cur:  # only earlier questions count
                seen_keys.add(key)
                seen_ops.append(sop)
    tot = out["total"]
    out["exact_share"] = out["exact"] / tot if tot else 0.0
    out["semantic_share"] = out["semantic"] / tot if tot else 0.0
    return out


# --------------------------------------------------------------------------- report

def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(x) for x in r) + " |")
    return "\n".join(lines)


def analyze(run_dir: str, embedder=None, tau_high: float = 0.90, out_dir: Optional[str] = None,
            n_resamples: int = 1000) -> dict:
    rows = load_results(run_dir)
    out_dir = out_dir or os.path.join(run_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    if not rows:
        with open(os.path.join(out_dir, "summary.md"), "w") as f:
            f.write("# PrepMem report\n\nNo results found.\n")
        return {"metrics": {}, "paired": {}, "rq1": None, "order": {}}
    seeds = sorted({r["order_seed"] for r in rows})
    primary = seeds[0]
    prim = [r for r in rows if r["order_seed"] == primary]
    by_cond = _by(prim, "condition")
    conds = _sorted_conds([k[0] for k in by_cond])
    metrics = OrderedDict((c, condition_metrics(by_cond[(c,)])) for c in conds)
    paired = OrderedDict()
    if ("none",) in by_cond:
        for c in conds:
            if c != "none":
                paired[c] = paired_vs_none(by_cond[("none",)], by_cond[(c,)], n_resamples)
    rq1 = reuse_potential(by_cond[("none",)], embedder, tau_high) if ("none",) in by_cond else None
    order = OrderedDict()
    if len(seeds) > 1:
        for c in conds:
            accs = []
            for s in seeds:
                rr = [r for r in rows if r["condition"] == c and r["order_seed"] == s]
                accs.append(sum(1 for r in rr if r.get("correct")) / len(rr) if rr else float("nan"))
            valid = [a for a in accs if not math.isnan(a)]
            mu = sum(valid) / len(valid) if valid else float("nan")
            sd = (math.sqrt(sum((a - mu) ** 2 for a in valid) / (len(valid) - 1))
                  if len(valid) > 1 else 0.0)
            order[c] = {"seeds": seeds, "acc": accs, "mean": mu, "std": sd,
                        "range": (max(valid) - min(valid)) if valid else 0.0}

    # metrics.csv
    keys = []
    for m in metrics.values():
        for k in m:
            if k not in keys:
                keys.append(k)
    pkeys = list(next(iter(paired.values())).keys()) if paired else []
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "order_seed"] + keys + [f"vs_none_{k}" for k in pkeys])
        for c, m in metrics.items():
            p = paired.get(c, {})
            w.writerow([c, primary] + [m.get(k, "") for k in keys] + [p.get(k, "") for k in pkeys])

    figs = _figures(out_dir, metrics, paired, order)

    # summary.md
    rcfg = load_run_config(run_dir)
    label = run_label(run_dir, rcfg)
    title = os.path.basename(os.path.normpath(run_dir))
    md = [f"# PrepMem report: {title}" + (f" ({label})" if label else ""), ""]
    if rcfg:
        md += [f"Dataset: `{rcfg.get('dataset', 'wtq')}` (task {rcfg.get('task', '?')}). "
               f"Model: `{rcfg.get('model', '?')}` (backend {rcfg.get('backend', '?')}, "
               f"think={rcfg.get('think', '?')}, num_predict={rcfg.get('num_predict', '?')}). "
               f"Sample: n_tables={rcfg.get('n_tables')}, q_per_table={rcfg.get('q_per_table')}, "
               f"min_q={rcfg.get('min_q')}, sample seed {rcfg.get('sample_seed')}.", ""]
    md += [f"Order seeds present: {seeds} (main tables use seed {primary}).", "",
          "## Per-condition metrics", ""]
    md.append(_md_table(
        ["condition", "n", "acc", "calls", "planner", "programmer", "exec_fix", "analyzer",
         "judge", "prompt tok", "compl tok", "LLM latency s", "wall s*", "reuse rate", "reused (ex/sem/judge)",
         "conflicts", "naive hits", "errors"],
        [[c, m["n"], m["accuracy"], m["mean_llm_calls"], m["calls_planner"],
          m["calls_programmer"], m["calls_executor_fix"], m["calls_analyzer"],
          m["calls_memory_judge"], m["mean_prompt_tokens"], m["mean_completion_tokens"],
          m["mean_llm_latency_s"], m["mean_wall_s"], m["reuse_rate"],
          f'{m["reuse_exact"]}/{m["reuse_semantic"]}/{m["reuse_judge"]}',
          m["conflicts_flagged"], m["naive_hits"], m["errors"]] for c, m in metrics.items()]))
    md += ["", "Time: **LLM latency s** (mean summed LLM latency per question; cached calls "
           "count with their originally recorded latency) is the time metric. *wall s is "
           "not comparable across conditions (shared LLM cache makes later conditions "
           "faster); reported for reference only."]
    if paired:
        md += ["", "## Paired comparison vs `none`", "",
               "Harm = correct in none but wrong in condition; help = reverse. "
               "CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.", ""]
        md.append(_md_table(
            ["condition", "paired n", "harm", "help", "harm rate", "help rate", "net delta",
             "95% CI", "McNemar p", "harmed w/ reuse", "harmed w/ conflict", "harmed w/ error"],
            [[c, p["n_paired"], p["harm"], p["help"], p["harm_rate"], p["help_rate"],
              p["net_delta"], f'[{p["ci_low"]:.3f}, {p["ci_high"]:.3f}]', p["mcnemar_p"],
              p["harmed_with_reuse"], p["harmed_with_conflict"], p["harmed_with_error"]]
             for c, p in paired.items()]))
    if rq1:
        md += ["", "## RQ1: reuse potential (from `none` logs)", "",
               f"Planned derive/normalize ops: {rq1['total']}. Exact repeats: {rq1['exact']} "
               f"({rq1['exact_share']:.1%}). Exact-or-semantic (cos >= {tau_high}) repeats: "
               f"{rq1['semantic']} ({rq1['semantic_share']:.1%}).", ""]
        md.append(_md_table(["op type", "planned", "exact repeats", "semantic repeats"],
                            [[t, v["total"], v["exact"], v["semantic"]]
                             for t, v in rq1["by_type"].items()]))
    if order:
        md += ["", "## Order sensitivity", ""]
        md.append(_md_table(["condition"] + [f"acc seed {s}" for s in seeds] +
                            ["mean", "std", "range"],
                            [[c] + o["acc"] + [o["mean"], o["std"], o["range"]]
                             for c, o in order.items()]))
    md += ["", "## Figures", ""] + [f"![{os.path.basename(p)}]({os.path.basename(p)})"
                                     for p in figs]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log.info("report written to %s", out_dir)
    return {"metrics": metrics, "paired": paired, "rq1": rq1, "order": order, "figures": figs}


def _figures(out_dir, metrics, paired, order) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    conds = list(metrics)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for c in conds:
        m = metrics[c]
        ax.scatter(m["mean_llm_calls"], m["accuracy"], s=60)
        ax.annotate(c, (m["mean_llm_calls"], m["accuracy"]), textcoords="offset points",
                    xytext=(5, 4), fontsize=9)
    ax.set_xlabel("Mean logical LLM calls per question")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs LLM calls")
    ax.grid(alpha=0.3)
    paths.append(_save(fig, out_dir, "accuracy_vs_calls.png"))

    mem = [c for c in conds if c in ("exact", "prepmem", "prepmem_noconflict")] or conds
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.38
    xs = range(len(mem))
    ax.bar([x - w / 2 for x in xs], [metrics[c]["reuse_rate_derive"] for c in mem], w,
           label="derive")
    ax.bar([x + w / 2 for x in xs], [metrics[c]["reuse_rate_normalize"] for c in mem], w,
           label="normalize")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(mem)
    ax.set_ylabel("Reused / planned ops")
    ax.set_title("Reuse rate by op type")
    ax.legend(frameon=False)
    paths.append(_save(fig, out_dir, "reuse_by_op_type.png"))

    if paired:
        pc = list(paired)
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = range(len(pc))
        ax.bar([x - w / 2 for x in xs], [paired[c]["harm_rate"] for c in pc], w, label="harm")
        ax.bar([x + w / 2 for x in xs], [paired[c]["help_rate"] for c in pc], w, label="help")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(pc)
        ax.set_ylabel("Share of paired questions")
        ax.set_title("Harm / help vs none")
        ax.legend(frameon=False)
        paths.append(_save(fig, out_dir, "harm_breakdown.png"))

    if order:
        fig, ax = plt.subplots(figsize=(6, 4))
        for c, o in order.items():
            ax.plot(o["seeds"], o["acc"], marker="o", label=c)
        ax.set_xlabel("Order seed")
        ax.set_ylabel("Accuracy")
        ax.set_title("Order sensitivity")
        ax.legend(frameon=False, fontsize=8)
        paths.append(_save(fig, out_dir, "order_sensitivity.png"))
    return paths


def _save(fig, out_dir, name):
    import matplotlib.pyplot as plt
    p = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p
