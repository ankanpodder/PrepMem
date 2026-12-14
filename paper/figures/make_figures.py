#!/usr/bin/env python3
"""Reproducible figure generation for the PrepMem paper (IEEE two-column).

Reads ONLY the raw per-question JSONL logs in
    results/<dataset>__<model>/{none,prepmem}__order0.jsonl
(plus the fixed questions-per-table histograms for fig_qpt, which come from the
full datasets via dataset_stats on Colab) and writes vector PDFs next to this file.

Usage:  python3 make_figures.py [--results DIR] [--out DIR] [--only {all,new,old}]

Old (single-figure) set : fig_accuracy, fig_calls_breakdown, fig_prep_savings, fig_position,
                          fig_position_by_run, fig_reuse_decisions, fig_qpt, fig_tokens
New (7-page merged) set : fig_reuse (qpt + decisions + position), fig_cost (calls by role +
                          relative change), fig_acc (accuracy with AutoPrep-paper ranges)
"""
import argparse, collections, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "..", "results"))
ap.add_argument("--out", default=HERE)
ap.add_argument("--only", choices=["all", "new", "old"], default="new",
                help="'new' builds only the merged 7-page figures (fig_reuse, fig_cost, fig_acc)")
ARGS = ap.parse_args()

# ----------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes",
                   "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dddddd",
    "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.4,
    "legend.columnspacing": 1.0, "legend.handletextpad": 0.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
SINGLE, DOUBLE = 3.5, 7.16
C_NONE, C_MEM, C_JUDGE, C_REUSE = "#8c8c8c", "#1f77b4", "#ff7f0e", "#2ca02c"
C_PLAN, C_ANA = "#c9c9c9", "#e4e4e4"
EDGE = dict(edgecolor="white", linewidth=0.5)

DATASETS = [("wtq", "WikiTQ"), ("tabfact", "TabFact"), ("tablebench", "TableBench")]
MODELS = [("qwen3.5-9b", "Qwen3.5-9B"), ("gemma4-12b", "Gemma-4-12B")]
RUNS = [(d, m) for d, _ in DATASETS for m, _ in MODELS]
DNAME, MNAME = dict(DATASETS), dict(MODELS)
SHORT_M = {"qwen3.5-9b": "Qwen", "gemma4-12b": "Gemma"}


# ----------------------------------------------------------------- data
def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


DATA = {}
for d, m in RUNS:
    base = os.path.join(ARGS.results, f"{d}__{m}")
    DATA[(d, m)] = {c: load(os.path.join(base, f"{c}__order0.jsonl")) for c in ("none", "prepmem")}


def role(r, k):
    return r["llm_calls_by_role"].get(k, 0)


def prep_calls(r):
    return role(r, "programmer") + role(r, "executor_fix")


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def plans_differ(d, m):
    a = {r["example_id"]: r["plan"] for r in DATA[(d, m)]["none"]}
    b = {r["example_id"]: r["plan"] for r in DATA[(d, m)]["prepmem"]}
    return sum(1 for k in a if k in b and a[k] != b[k])


# runs whose none/prepmem plans differ (planner cache not shared) get a dagger
DIFF = {k: plans_differ(*k) for k in RUNS}
DAG = {k: ("$^\\dagger$" if DIFF[k] > 0 else "") for k in RUNS}


def run_label(d, m, sep="\n"):
    return f"{DNAME[d]}{sep}{SHORT_M[m]}{DAG[(d, m)]}"


def save(fig, name):
    p = os.path.join(ARGS.out, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


def pct(new, old):
    return 100.0 * (new - old) / old


SUMMARY = {}

# ======================================================= 1. accuracy
def fig_accuracy():
    fig, ax = plt.subplots(figsize=(SINGLE, 2.05))
    w, gap = 0.36, 0.12
    xs, xt_major = [], []
    pos = 0.0
    accs = {}
    for d, dn in DATASETS:
        centers = []
        for m, mn in MODELS:
            for j, c in enumerate(("none", "prepmem")):
                L = DATA[(d, m)][c]
                acc = 100 * mean(r["correct"] for r in L)
                accs[(d, m, c)] = acc
                x = pos + (j - 0.5) * w
                ax.bar(x, acc, w, color=C_NONE if c == "none" else C_MEM, **EDGE)
                ax.text(x, acc + 1.2, f"{acc:.1f}", ha="center", va="bottom",
                        fontsize=6.3, rotation=90)
            centers.append(pos)
            xs.append((pos, SHORT_M[m]))
            pos += 2 * w + gap
        xt_major.append((mean(centers), dn))
        pos += 0.35
    ax.set_xticks([p for p, _ in xs])
    ax.set_xticklabels([l for _, l in xs], fontsize=7)
    for p, dn in xt_major:
        ax.text(p, -0.2, dn, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(handles=[Patch(color=C_NONE, label="none (AutoPrep-style)"),
                       Patch(color=C_MEM, label="PrepMem")],
              loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.08))
    SUMMARY["accuracy"] = {f"{d}/{m}/{c}": round(v, 1) for (d, m, c), v in accs.items()}
    save(fig, "fig_accuracy.pdf")


# ======================================================= 2. calls breakdown
def fig_calls_breakdown():
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.15))
    w = 0.38
    out = {}
    ticks, labels = [], []
    for i, (d, m) in enumerate(RUNS):
        for j, c in enumerate(("none", "prepmem")):
            L = DATA[(d, m)][c]
            seg = [("planner", mean(role(r, "planner") for r in L), C_PLAN, None),
                   ("analyzer", mean(role(r, "analyzer") for r in L), C_ANA, None),
                   ("prep", mean(prep_calls(r) for r in L), C_MEM, None),
                   ("judge", mean(role(r, "memory_judge") for r in L), C_JUDGE, None)]
            x = i + (j - 0.5) * (w + 0.04)
            bottom = 0
            for _, v, col, _h in seg:
                if v > 0:
                    ax.bar(x, v, w, bottom=bottom, color=col, **EDGE)
                bottom += v
            ax.text(x, bottom + 0.04, f"{bottom:.2f}", ha="center", va="bottom", fontsize=6.3)
            ax.text(x, -0.025, "none" if c == "none" else "PrepMem", ha="center", va="top",
                    fontsize=6.3, transform=ax.get_xaxis_transform())
            out[f"{d}/{m}/{c}"] = {k: round(v, 3) for k, v, _, _ in seg} | {"total": round(bottom, 3)}
        ticks.append(i)
        labels.append(f"{DNAME[d]}\n{MNAME[m]}{DAG[(d, m)]}")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.tick_params(axis="x", length=0, pad=10)
    # fixed-cost band: planner + analyzer ~= 2 calls / question everywhere
    ax.axhline(2.0, color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=3)
    ax.text(len(RUNS) - 0.45, 2.0, "fixed cost\n(planner+analyzer)", ha="left", va="center",
            fontsize=6.5, color="#333333")
    ax.set_xlim(-0.55, len(RUNS) - 0.45)
    ax.set_ylim(0, 3.35)
    ax.set_ylabel("LLM calls / question")
    ax.legend(handles=[Patch(color=C_PLAN, label="planner (fixed)"),
                       Patch(color=C_ANA, label="analyzer (fixed)"),
                       Patch(color=C_MEM, label="prep (programmer+fix)"),
                       Patch(color=C_JUDGE, label="memory judge (overhead)")],
              loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
    SUMMARY["calls_breakdown"] = out
    save(fig, "fig_calls_breakdown.pdf")


# ======================================================= 3. prep savings
def fig_prep_savings():
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    w = 0.36
    out = {}
    for i, (d, m) in enumerate(RUNS):
        n0 = sum(prep_calls(r) for r in DATA[(d, m)]["none"])
        n1 = sum(prep_calls(r) for r in DATA[(d, m)]["prepmem"])
        jd = sum(role(r, "memory_judge") for r in DATA[(d, m)]["prepmem"])
        ax.bar(i - w / 2 - 0.02, n0, w, color=C_NONE, **EDGE)
        ax.bar(i + w / 2 + 0.02, n1, w, color=C_MEM, **EDGE)
        ax.bar(i + w / 2 + 0.02, jd, w, bottom=n1, color=C_JUDGE, **EDGE)
        ch = pct(n1, n0)
        net = pct(n1 + jd, n0)
        top = max(n0, n1 + jd)
        ax.annotate(f"{ch:+.0f}%".replace("-", "\u2212"), (i, top), xytext=(0, 9.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, fontweight="bold")
        ax.annotate(f"({net:+.0f}%)".replace("-", "\u2212"), (i, top), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.2, color="#444444")
        out[f"{d}/{m}"] = dict(none=n0, prepmem=n1, judge=jd, prep_change_pct=round(ch, 1),
                               net_with_judge_pct=round(net, 1))
    ax.set_xticks(range(len(RUNS)))
    ax.set_xticklabels([SHORT_M[m] + DAG[(d, m)] for d, m in RUNS], fontsize=7)
    ax.tick_params(axis="x", length=0)
    for k, (d, dn) in enumerate(DATASETS):
        ax.text(2 * k + 0.5, -0.13, dn, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8)
    ymax = max(max(v["none"], v["prepmem"] + v["judge"]) for v in out.values())
    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel("Prep-stage LLM calls (total)")
    ax.legend(handles=[Patch(color=C_NONE, label="none"), Patch(color=C_MEM, label="PrepMem prep"),
                       Patch(color=C_JUDGE, label="PrepMem judge")],
              loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.1))
    SUMMARY["prep_savings"] = out
    save(fig, "fig_prep_savings.pdf")


# ======================================================= 4. position
def fig_position_by_run():
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 2.9), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.12, wspace=0.28))
    ls = {"qwen3.5-9b": "-", "gemma4-12b": (0, (3, 1.5))}
    mk = {"qwen3.5-9b": "o", "gemma4-12b": "s"}
    out = {}
    for col, d in enumerate(("wtq", "tabfact")):
        a1, a2 = axes[0, col], axes[1, col]
        for m, _ in MODELS:
            for c, colr in (("none", C_NONE), ("prepmem", C_MEM)):
                byp = collections.defaultdict(list)
                for r in DATA[(d, m)][c]:
                    byp[r["position"]].append(prep_calls(r))
                ps = sorted(byp)
                ys = [mean(byp[p]) for p in ps]
                a1.plot([p + 1 for p in ps], ys, color=colr, ls=ls[m], marker=mk[m], ms=2.8,
                        lw=1.1, mew=0)
                out[f"{d}/{m}/{c}"] = [round(y, 2) for y in ys]
            # reuse rate (% of derive/normalize steps reused) in prepmem
            num, den = collections.Counter(), collections.Counter()
            for r in DATA[(d, m)]["prepmem"]:
                for s in r["steps"]:
                    if s["op"]["op_type"] in ("derive", "normalize"):
                        den[r["position"]] += 1
                        num[r["position"]] += bool(s.get("reused"))
            ps = sorted(den)
            rr = [100 * num[p] / den[p] for p in ps]
            a2.plot([p + 1 for p in ps], rr, color=C_REUSE, ls=ls[m], marker=mk[m], ms=2.8,
                    lw=1.1, mew=0)
            out[f"{d}/{m}/reuse_pct"] = [round(v, 1) for v in rr]
        a1.text(0.97, 0.95, DNAME[d], transform=a1.transAxes, ha="right", va="top", fontsize=8)
        a1.set_ylim(0, None)
        a2.set_ylim(0, 75)
        a2.set_xticks(range(1, 9))
        a2.set_xlabel("Question position in table")
    axes[0, 0].set_ylabel("Prep calls / question")
    axes[1, 0].set_ylabel("Steps reused (%)")
    top = max(axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1])
    for a in axes[0]:
        a.set_ylim(0, top * 1.05)
    handles = [Line2D([], [], color=C_NONE, lw=1.4, label="none"),
               Line2D([], [], color=C_MEM, lw=1.4, label="PrepMem"),
               Line2D([], [], color=C_REUSE, lw=1.4, label="reuse rate"),
               Line2D([], [], color="k", lw=1.0, ls="-", marker="o", ms=2.8, label="Qwen"),
               Line2D([], [], color="k", lw=1.0, ls=(0, (3, 1.5)), marker="s", ms=2.8, label="Gemma")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.965),
               fontsize=6.6, handlelength=2.0, columnspacing=0.8)
    SUMMARY["position_by_run"] = out
    save(fig, "fig_position_by_run.pdf")


# ======================================================= 4. position (pooled)
POS_RUNS = [(d, m) for d in ("wtq", "tabfact") for m, _ in MODELS]


def fig_position():
    P = range(8)
    agg = {k: [0] * 8 for k in ("none", "prep", "judge", "reused", "steps", "nq")}
    for key in POS_RUNS:
        for r in DATA[key]["none"]:
            agg["none"][r["position"]] += prep_calls(r)
        for r in DATA[key]["prepmem"]:
            p = r["position"]
            agg["prep"][p] += prep_calls(r)
            agg["judge"][p] += role(r, "memory_judge")
            agg["nq"][p] += 1
            for s_ in r["steps"]:
                if s_["op"]["op_type"] in ("derive", "normalize"):
                    agg["steps"][p] += 1
                    agg["reused"][p] += bool(s_.get("reused"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(SINGLE, 2.75), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.75, 1], hspace=0.1))
    w = 0.38
    x = np.arange(1, 9)
    a1.bar(x - w / 2 - 0.015, agg["none"], w, color=C_NONE, **EDGE)
    a1.bar(x + w / 2 + 0.015, agg["prep"], w, color=C_MEM, **EDGE)
    a1.bar(x + w / 2 + 0.015, agg["judge"], w, bottom=agg["prep"], color=C_JUDGE, **EDGE)
    chg = []
    for i in P:
        c = pct(agg["prep"][i], agg["none"][i])
        chg.append(round(c, 1))
        top = max(agg["none"][i], agg["prep"][i] + agg["judge"][i])
        lab = f"{c:+.0f}%".replace("-", "\u2212") + ("$^\\dagger$" if i == 0 else "")
        a1.annotate(lab, (i + 1, top), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    a1.set_ylim(0, 100)
    a1.set_ylabel("Prep-stage LLM calls\n(total, 4 runs)")
    a1.legend(handles=[Patch(color=C_NONE, label="none"), Patch(color=C_MEM, label="PrepMem prep"),
                       Patch(color=C_JUDGE, label="PrepMem judge")],
              loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.13))
    rr = [100 * agg["reused"][i] / agg["steps"][i] for i in P]
    a2.bar(x, rr, 0.55, color=C_REUSE, **EDGE)
    for i in P:
        a2.annotate(f"{rr[i]:.0f}", (i + 1, rr[i]), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.3)
    a2.set_ylim(0, 50)
    a2.set_yticks([0, 20, 40])
    a2.set_ylabel("Steps reused\n(%)")
    a2.set_xticks(x)
    a2.tick_params(axis="x", length=0)
    a2.set_xlabel("Question position in table (WikiTQ + TabFact, both models)")
    SUMMARY["position"] = {"none_prep": agg["none"], "prepmem_prep": agg["prep"],
                           "judge": agg["judge"], "reused_steps": agg["reused"],
                           "derive_normalize_steps": agg["steps"], "questions": agg["nq"],
                           "reuse_pct": [round(v, 1) for v in rr], "prep_change_pct": chg,
                           "net_change_pct": [round(pct(agg["prep"][i] + agg["judge"][i],
                                                        agg["none"][i]), 1) for i in P]}
    save(fig, "fig_position.pdf")


# ======================================================= 5. reuse decisions
DEC_CATS = [("reuse (exact)", "#1b7a1b"), ("reuse (semantic)", "#4cbb4c"),
            ("reuse (judge-confirmed)", "#a6dba0"), ("conflict rebuild", "#9467bd"),
            ("build (no candidate)", "#8c8c8c"), ("build (judge rejected / below $\\tau_{low}$)", "#cfcfcf")]


def classify(dd):
    a, mk, reason = dd["action"], str(dd.get("match_kind")), dd.get("reason", "")
    if a == "reuse":
        return {"exact": 0, "semantic": 1, "judge": 2}[mk]
    if a == "conflict_rebuild":
        return 3
    if "no candidate" in reason:
        return 4
    return 5   # "judge said differ" or "best cosine < tau_low"


def fig_reuse_decisions():
    fig, ax = plt.subplots(figsize=(SINGLE, 2.25))
    out = {}
    order = RUNS[::-1]
    for i, (d, m) in enumerate(order):
        cnt = [0] * 6
        for r in DATA[(d, m)]["prepmem"]:
            for dd in r["decisions"]:
                cnt[classify(dd)] += 1
        n = sum(cnt)
        left = 0
        for k, (lab, col) in enumerate(DEC_CATS):
            v = 100 * cnt[k] / n
            ax.barh(i, v, 0.66, left=left, color=col, **EDGE)
            if v >= 7:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.3,
                        color="white" if k in (0, 3, 4) else "black")
            left += v
        ax.text(101, i, f"n={n}", va="center", ha="left", fontsize=6.3)
        out[f"{d}/{m}"] = dict(zip([c for c, _ in DEC_CATS], cnt)) | {"n": n,
                               "reuse_pct": round(100 * sum(cnt[:3]) / n, 1)}
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([run_label(d, m, sep=" / ") for d, m in order], fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of derive/normalize memory decisions (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=c, label=l) for l, c in DEC_CATS], loc="upper center",
              ncol=2, bbox_to_anchor=(0.38, 1.33), fontsize=6.5)
    SUMMARY["reuse_decisions"] = out
    save(fig, "fig_reuse_decisions.pdf")


# ======================================================= 6. questions per table
QPT = {
    "WikiTQ": {1: 5, 2: 14, 3: 22, 4: 11, 5: 10, 6: 15, 7: 16, 8: 14, 9: 24, 10: 38, 11: 42, 12: 75,
               13: 55, 14: 45, 15: 27, 16: 7, 17: 1},
    "TabFact": {1: 13, 2: 33, 3: 21, 4: 39, 5: 18, 6: 12, 7: 17, 8: 17, 9: 17, 10: 96, 11: 5, 12: 5,
                14: 1, 15: 2, 17: 1, 20: 1},
    "TableBench": {1: 291, 2: 65, 3: 21, 4: 2},
}
QPT_LABEL = {"WikiTQ": "WikiTQ test", "TabFact": "TabFact small test",
             "TableBench": "TableBench FC+NR"}


def fig_qpt():
    fig, ax = plt.subplots(figsize=(SINGLE, 1.95))
    cols = {"WikiTQ": "#1f77b4", "TabFact": "#ff7f0e", "TableBench": "#2ca02c"}
    lss = {"WikiTQ": "-", "TabFact": (0, (4, 1.5)), "TableBench": "-"}
    out = {}
    K = 20
    for name, h in QPT.items():
        nq = sum(k * v for k, v in h.items())
        nt = sum(h.values())
        cdf = []
        acc = 0
        for k in range(1, K + 1):
            acc += k * h.get(k, 0)
            cdf.append(100 * acc / nq)
        ax.step(range(1, K + 1), cdf, where="post", color=cols[name], ls=lss[name],
                lw=1.4 if name == "TableBench" else 1.1,
                label=f"{name} ({nq:,} / {nt})")
        first_q = 100 * nt / nq  # questions with no earlier question on their table
        out[name] = dict(questions=nq, tables=nt, q_per_table=round(nq / nt, 2),
                         pct_q_on_single_q_tables=round(100 * h.get(1, 0) / nq, 1),
                         pct_q_with_earlier_same_table=round(100 - first_q, 1))
    tb = out["TableBench"]
    ax.annotate(f"{tb['pct_q_on_single_q_tables']:.0f}% of TableBench questions\nare alone on their table",
                xy=(1.0, tb["pct_q_on_single_q_tables"]), xytext=(4.6, 56), fontsize=6.6,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444"))
    ax.set_xlim(1, K)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax.set_ylim(0, 102)
    ax.set_xlabel("Questions per table, $k$")
    ax.set_ylabel("Questions on tables\nwith $\\leq k$ questions (%)")
    ax.legend(loc="lower right", fontsize=6.5, title="questions / tables", title_fontsize=6.5)
    SUMMARY["qpt"] = out
    save(fig, "fig_qpt.pdf")


# ======================================================= 7. tokens / relative change
def fig_tokens():
    metrics = [("Total LLM calls", lambda r: r["llm_calls"], "#4d4d4d"),
               ("Prep-stage calls", prep_calls, C_MEM),
               ("Prompt tokens", lambda r: r["prompt_tokens"], "#56b4e9"),
               ("Completion tokens", lambda r: r["completion_tokens"], "#e69f00")]
    fig, ax = plt.subplots(figsize=(SINGLE, 3.45))
    h = 0.2
    out = {}
    order = RUNS[::-1]
    for i, (d, m) in enumerate(order):
        vals = {}
        for j, (lab, f, col) in enumerate(metrics):
            a = sum(f(r) for r in DATA[(d, m)]["none"])
            b = sum(f(r) for r in DATA[(d, m)]["prepmem"])
            v = pct(b, a)
            vals[lab] = round(v, 1)
            y = i + (1.5 - j) * h
            ax.barh(y, v, h * 0.92, color=col, edgecolor="none")
            ax.text(v + (0.6 if v >= 0 else -0.6), y, f"{v:+.1f}".replace("-", "\u2212"), va="center",
                    ha="left" if v >= 0 else "right", fontsize=5.6)
        out[f"{d}/{m}"] = vals
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([run_label(d, m) for d, m in order], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    lo = min(v for r in out.values() for v in r.values())
    hi = max(v for r in out.values() for v in r.values())
    ax.set_xlim(lo - 6, hi + 6)
    ax.set_xlabel("Change of PrepMem vs. none (%)  [negative = saving]")
    ax.legend(handles=[Patch(color=c, label=l) for l, _, c in metrics], loc="upper center",
              ncol=2, bbox_to_anchor=(0.45, 1.11), fontsize=6.6)
    SUMMARY["tokens"] = out
    save(fig, "fig_tokens.pdf")


# =====================================================================
# NEW merged figures for the 7-page IEEE version (fig_reuse, fig_cost, fig_acc)
# Built at final size (no rescaling in LaTeX); every font >= 7 pt.
# =====================================================================
FS = 7                       # minimum / default font size for the merged figures
L_NONE, L_MEM = "no memory", "with memory"
C_TOT, C_PROMPT, C_COMPL = "#4d4d4d", "#56b4e9", "#e69f00"
MINUS = "−"
SHORT_D = {"wtq": "WikiTQ", "tabfact": "TabFact", "tablebench": "TableBench"}
# AutoPrep paper: NL2SQL + AutoPrep with large models (reported accuracy range, %)
AUTOPREP_RANGE = {"wtq": (63.72, 68.72), "tabfact": (84.19, 87.85), "tablebench": (50.10, 50.10)}


def sgn(v, fmt="{:+.0f}"):
    s = fmt.format(v)
    if s.lstrip("+-") .strip("0.%") == "":      # +0 / -0 -> 0
        s = s.lstrip("+-")
    return s.replace("-", MINUS)


DAGI = {k: ("\u2020" if DIFF[k] > 0 else "") for k in RUNS}   # inline dagger, full label size
H_JUDGE, H_CONFLICT = "////", "\\\\\\"                         # grayscale-safe hatches
plt.rcParams["hatch.linewidth"] = 0.5


def short_run(d, m):
    return f"{SHORT_D[d]}/{SHORT_M[m]}{DAGI[(d, m)]}"


def save_exact(fig, name):
    """Save at exactly the figsize (no tight bbox) so the PDF is the final print size."""
    p = os.path.join(ARGS.out, name)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(p)
    # warn if any text/artist sticks out of the page (it would be clipped)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        print(f"WARNING {name}: content bbox {bb.bounds} exceeds page {w}x{h} in")
    plt.close(fig)
    print("wrote", p)


# ----------------------------------------------------------- shared computations
def calc_qpt():
    out = {}
    for name, h in QPT.items():
        nq = sum(k * v for k, v in h.items())
        nt = sum(h.values())
        cdf, acc = [], 0
        for k in range(1, 22):
            acc += k * h.get(k, 0)
            cdf.append(100 * acc / nq)
        out[name] = dict(questions=nq, tables=nt, q_per_table=round(nq / nt, 2),
                         pct_q_on_single_q_tables=round(100 * h.get(1, 0) / nq, 1), cdf=cdf)
    return out


def calc_decisions(d, m):
    cnt = [0] * 6
    for r in DATA[(d, m)]["prepmem"]:
        for dd in r["decisions"]:
            cnt[classify(dd)] += 1
    return cnt


def calc_position():
    agg = {k: [0] * 8 for k in ("none", "prep", "judge", "reused", "steps", "nq")}
    for key in POS_RUNS:
        for r in DATA[key]["none"]:
            agg["none"][r["position"]] += prep_calls(r)
        for r in DATA[key]["prepmem"]:
            p = r["position"]
            agg["prep"][p] += prep_calls(r)
            agg["judge"][p] += role(r, "memory_judge")
            agg["nq"][p] += 1
            for s_ in r["steps"]:
                if s_["op"]["op_type"] in ("derive", "normalize"):
                    agg["steps"][p] += 1
                    agg["reused"][p] += bool(s_.get("reused"))
    return agg


def calc_roles(d, m, c):
    L = DATA[(d, m)][c]
    return dict(planner=mean(role(r, "planner") for r in L),
                prep=mean(prep_calls(r) for r in L),
                analyzer=mean(role(r, "analyzer") for r in L),
                judge=mean(role(r, "memory_judge") for r in L),
                total=mean(r["llm_calls"] for r in L))


def calc_prep_savings(d, m):
    n0 = sum(prep_calls(r) for r in DATA[(d, m)]["none"])
    n1 = sum(prep_calls(r) for r in DATA[(d, m)]["prepmem"])
    jd = sum(role(r, "memory_judge") for r in DATA[(d, m)]["prepmem"])
    return dict(none=n0, prepmem=n1, judge=jd, prep_change_pct=round(pct(n1, n0), 1),
                net_with_judge_pct=round(pct(n1 + jd, n0), 1),
                _prep=pct(n1, n0), _net=pct(n1 + jd, n0))   # unrounded, for labels


REL_METRICS = [("Total LLM calls", lambda r: r["llm_calls"], C_TOT),
               ("Prompt tokens", lambda r: r["prompt_tokens"], C_PROMPT),
               ("Completion tokens", lambda r: r["completion_tokens"], C_COMPL)]


def calc_rel(d, m):
    return {lab: round(pct(sum(f(r) for r in DATA[(d, m)]["prepmem"]),
                           sum(f(r) for r in DATA[(d, m)]["none"])), 1)
            for lab, f, _ in REL_METRICS}


# ======================================================= N1. fig_reuse
DEC_SHORT = ["reuse: exact", "reuse: semantic", "reuse: judge-confirmed", "conflict rebuild",
             "build: no candidate", "build: judge rejected / < $\\tau_{low}$"]


def fig_reuse():
    W, H = DOUBLE, 2.3
    fig = plt.figure(figsize=(W, H))
    # panel boxes in inches -> figure fractions (left, bottom, width, height)
    def box(l, b, w, h):
        return [l / W, b / H, w / W, h / H]
    bot, top = 0.36, 1.70          # plot area (inches from bottom)
    ax_a = fig.add_axes(box(0.48, bot, 1.40, top - bot))
    ax_b = fig.add_axes(box(2.78, bot, 1.28, top - bot))
    hc = top - bot
    ax_c1 = fig.add_axes(box(4.96, bot + hc * 0.37, 2.16, hc * 0.63))
    ax_c2 = fig.add_axes(box(4.96, bot, 2.16, hc * 0.30), sharex=ax_c1)
    out = {}

    # ---- (a) questions per table CDF
    q = calc_qpt()
    cols = {"WikiTQ": "#000000", "TabFact": "#555555", "TableBench": "#8c8c8c"}
    lss = {"WikiTQ": "-", "TabFact": (0, (4, 1.5)), "TableBench": (0, (1, 1))}
    mks = {"WikiTQ": "o", "TabFact": "s", "TableBench": "^"}
    labs = {"WikiTQ": f"WikiTQ ({q['WikiTQ']['q_per_table']:.1f} q/table)",
            "TabFact": f"TabFact ({q['TabFact']['q_per_table']:.1f})",
            "TableBench": f"TableBench ({q['TableBench']['q_per_table']:.1f})"}
    for name in QPT:
        ax_a.plot(range(1, 22), q[name]["cdf"], drawstyle="steps-post", color=cols[name],
                  ls=lss[name], lw=1.3 if name == "TableBench" else 1.1, label=labs[name],
                  marker=mks[name], ms=3, mew=0, markevery=[0, 4, 9, 14, 19])
    tb1 = q["TableBench"]["pct_q_on_single_q_tables"]
    ax_a.annotate(f"{tb1:.0f}% alone", xy=(1.0, tb1), xytext=(3.2, 66), fontsize=FS,
                  va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444",
                                               shrinkA=0, shrinkB=1))
    ax_a.set_xlim(0, 21)
    ax_a.set_xticks([1, 5, 10, 15, 20])
    ax_a.set_ylim(0, 102)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Questions per table, $k$", fontsize=FS, labelpad=1.5)
    ax_a.set_ylabel("Questions on tables with\n$\\leq k$ questions (%)", fontsize=FS, labelpad=2)
    ax_a.tick_params(labelsize=FS)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), bbox_transform=fig.transFigure, borderpad=0.0,
                fontsize=FS, handlelength=1.8, borderaxespad=0.15, labelspacing=0.2)
    ax_a.set_title("(a) Questions per table", fontsize=FS + 0.5, pad=3)
    out["a_qpt"] = {k: {kk: vv for kk, vv in v.items() if kk != "cdf"} for k, v in q.items()}

    # ---- (b) memory decisions per run
    order = RUNS[::-1]
    ob = {}
    for i, (d, m) in enumerate(order):
        cnt = calc_decisions(d, m)
        n = sum(cnt)
        left = 0
        for k, (_, col) in enumerate(DEC_CATS):
            v = 100 * cnt[k] / n
            ax_b.barh(i, v, 0.7, left=left, color=col, hatch=H_CONFLICT if k == 3 else None, **EDGE)
            if v >= 10:
                ax_b.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=FS,
                          color="white" if k in (0, 3, 4) else "black")
            left += v
        ax_b.text(101.5, i, f"n={n}", va="center", ha="left", fontsize=FS)
        ob[f"{d}/{m}"] = dict(zip(DEC_SHORT, cnt)) | {
            "n": n, "pct": [round(100 * c / n, 1) for c in cnt],
            "reuse_pct": round(100 * sum(cnt[:3]) / n, 1),
            "no_candidate_pct": round(100 * cnt[4] / n, 1)}
    ax_b.set_yticks(range(len(order)))
    ax_b.set_yticklabels([short_run(d, m) for d, m in order], fontsize=FS)
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.5, len(order) - 0.5)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Share of Derive/Normalize decisions (%)", fontsize=FS, labelpad=1.5)
    ax_b.grid(axis="y", visible=False)
    ax_b.grid(axis="x", visible=True)
    ax_b.tick_params(axis="y", length=0, pad=2)
    ax_b.tick_params(axis="x", labelsize=FS)
    ax_b.set_title("(b) Memory decision per step", fontsize=FS + 0.5, pad=3)
    fig.legend(handles=[Patch(facecolor=c, edgecolor="white", hatch=H_CONFLICT if k == 3 else None,
                              label=l) for k, (l, (_, c)) in enumerate(zip(DEC_SHORT, DEC_CATS))],
               loc="upper left", bbox_to_anchor=(2.0 / W, 1.0), ncol=3, fontsize=FS,
               handlelength=1.1, columnspacing=0.8, labelspacing=0.2, borderaxespad=0.15)
    out["b_decisions"] = ob

    # ---- (c) pooled by question position
    agg = calc_position()
    x = np.arange(1, 9)
    w = 0.38
    ax_c1.bar(x - w / 2 - 0.015, agg["none"], w, color=C_NONE, **EDGE)
    ax_c1.bar(x + w / 2 + 0.015, agg["prep"], w, color=C_MEM, **EDGE)
    ax_c1.bar(x + w / 2 + 0.015, agg["judge"], w, bottom=agg["prep"], color=C_JUDGE, hatch=H_JUDGE,
              **EDGE)
    chg = [pct(agg["prep"][i], agg["none"][i]) for i in range(8)]
    net = [pct(agg["prep"][i] + agg["judge"][i], agg["none"][i]) for i in range(8)]
    for i in range(8):
        t = max(agg["none"][i], agg["prep"][i] + agg["judge"][i])
        lab = sgn(chg[i]) + "%" + ("\u2020" if i == 0 else "")
        ax_c1.annotate(lab, (i + 1, t), xytext=(0, 1.5), textcoords="offset points",
                       ha="center", va="bottom", fontsize=FS)
    ax_c1.set_ylim(0, 100)
    ax_c1.set_yticks([0, 50, 100])
    ax_c1.set_ylabel("Prep-stage\ncalls (total)", fontsize=FS, labelpad=2)
    ax_c1.tick_params(labelsize=FS)
    ax_c1.tick_params(axis="x", length=0, labelbottom=False)
    ax_c1.set_title("(c) By question position (WikiTQ + TabFact)", fontsize=FS + 0.5, pad=3)
    rr = [100 * agg["reused"][i] / agg["steps"][i] for i in range(8)]
    ax_c2.bar(x, rr, 0.55, color=C_REUSE, **EDGE)
    for i in range(8):
        ax_c2.annotate(f"{rr[i]:.0f}", (i + 1, rr[i]), xytext=(0, 1), textcoords="offset points",
                       ha="center", va="bottom", fontsize=FS)
    ax_c2.set_ylim(0, 60)
    ax_c2.set_yticks([0, 25, 50])
    ax_c2.set_ylabel("Reused\n(%)", fontsize=FS, labelpad=2)
    ax_c2.set_xticks(x)
    ax_c2.set_xlim(0.45, 8.55)
    ax_c2.tick_params(labelsize=FS)
    ax_c2.tick_params(axis="x", length=0, pad=1.5)
    ax_c2.set_xlabel("Question position in table", fontsize=FS, labelpad=1.5)
    fig.legend(handles=[Patch(color=C_NONE, label=L_NONE), Patch(color=C_MEM, label=L_MEM),
                        Patch(facecolor=C_JUDGE, edgecolor="white", hatch=H_JUDGE, label="judge"),
                        Patch(color=C_REUSE, label="reused")],
               loc="upper right", bbox_to_anchor=(1.0, 1.0), borderpad=0.0, ncol=2, fontsize=FS,
               handlelength=1.1, columnspacing=0.8, labelspacing=0.2, borderaxespad=0.15)
    out["c_position"] = {"none_prep": agg["none"], "with_memory_prep": agg["prep"],
                         "judge": agg["judge"], "reused_steps": agg["reused"],
                         "derive_normalize_steps": agg["steps"], "questions": agg["nq"],
                         "reuse_pct": [round(v, 1) for v in rr],
                         "prep_change_pct": [round(v, 1) for v in chg],
                         "net_change_pct": [round(v, 1) for v in net]}
    SUMMARY["fig_reuse"] = out
    save_exact(fig, "fig_reuse.pdf")


# ======================================================= N2. fig_cost
def fig_cost():
    W, H = DOUBLE, 2.3
    fig = plt.figure(figsize=(W, H))
    bot, top = 0.66, 1.86
    ax = fig.add_axes([0.40 / W, bot / H, 3.72 / W, (top - bot) / H])
    bx = fig.add_axes([5.14 / W, bot / H, 1.02 / W, (top - bot) / H])
    out = {}
    # ---- (a) calls per question by role
    w = 0.40
    segs = [("planner", C_PLAN), ("analyzer", C_ANA), ("prep", C_MEM), ("judge", C_JUDGE)]
    xt = ax.get_xaxis_transform()
    for i, (d, m) in enumerate(RUNS):
        for j, c in enumerate(("none", "prepmem")):
            rl = calc_roles(d, m, c)
            xx = i + (j - 0.5) * (w + 0.03)
            b = 0
            for k, col in segs:
                if rl[k] > 0:
                    ax.bar(xx, rl[k], w, bottom=b, color=col, hatch=H_JUDGE if k == "judge" else None,
                           **EDGE)
                b += rl[k]
            assert abs(b - rl["total"]) < 1e-9
            ax.text(xx, b + 0.03, f"{b:.2f}", ha="center", va="bottom", fontsize=FS)
            ax.text(xx, 0.07, "no" if c == "none" else "with", ha="center", va="bottom",
                    fontsize=FS, color="#222222")
            out[f"{d}/{m}/{L_NONE if c == 'none' else L_MEM}"] = {k: round(v, 3) for k, v in rl.items()}
        ps = calc_prep_savings(d, m)
        out[f"{d}/{m}/prep_savings"] = {k: v for k, v in ps.items() if not k.startswith("_")}
        ax.text(i, -0.03, f"{SHORT_D[d]}\n{SHORT_M[m]}{DAGI[(d, m)]}", ha="center", va="top",
                fontsize=FS, transform=xt, linespacing=1.1)
        ax.text(i, -0.265, f"prep {sgn(ps['_prep'])}%", ha="center", va="top",
                fontsize=FS, fontweight="bold", transform=xt)
        ax.text(i, -0.375, f"net {sgn(ps['_net'])}%", ha="center", va="top",
                fontsize=FS, color="#444444", transform=xt)
    ax.set_xticks([])
    ax.axhline(2.0, color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(-0.55, len(RUNS) - 0.45)
    ax.set_ylim(0, 3.2)
    ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(labelsize=FS)
    ax.set_ylabel("LLM calls / question", fontsize=FS, labelpad=2)
    ax.set_title("(a) LLM calls per question by role, without (no) / with memory", fontsize=FS + 0.5, pad=12)
    fig.legend(handles=[Patch(color=C_PLAN, label="planner"), Patch(color=C_ANA, label="analyzer"),
                        Patch(color=C_MEM, label="prep stage (programmer + fix)"),
                        Patch(facecolor=C_JUDGE, edgecolor="white", hatch=H_JUDGE, label="memory judge"),
                        Line2D([], [], color="#555555", lw=0.6, ls=(0, (3, 2)),
                               label="fixed cost (planner + analyzer)")],
               loc="upper left", bbox_to_anchor=(0.0, 1.0), borderpad=0.0, ncol=5, fontsize=FS,
               handlelength=1.2, columnspacing=0.8, borderaxespad=0.15)
    # ---- (b) relative change: bars + a 3-column value table at the right
    order = RUNS[::-1]
    h = 0.27
    ob = {}
    col_x = [1.28, 1.59, 1.90]          # value columns (axes fraction, right-aligned)
    for i, (d, m) in enumerate(order):
        vals = calc_rel(d, m)
        for j, (lab, _, col) in enumerate(REL_METRICS):
            v = vals[lab]
            bx.barh(i + (1 - j) * h, v, h * 0.92, color=col, edgecolor="none")
            bx.text(col_x[j], i, sgn(v, "{:+.1f}"), transform=bx.get_yaxis_transform(),
                    ha="right", va="center", fontsize=FS)
        ob[f"{d}/{m}"] = vals
    for j, (lab, _, col) in enumerate(REL_METRICS):
        hd = ["calls", "prompt", "compl."][j]
        bx.text(col_x[j], len(order) - 0.5 + 0.08, hd, transform=bx.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=FS)
    bx.axvline(0, color="black", lw=0.6)
    bx.set_yticks(range(len(order)))
    bx.set_yticklabels([short_run(d, m) for d, m in order], fontsize=FS)
    bx.set_ylim(-0.5, len(order) - 0.5)
    bx.tick_params(axis="y", length=0, pad=2)
    bx.tick_params(axis="x", labelsize=FS)
    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", visible=True)
    bx.set_xlim(-11, 8)
    bx.set_xticks([-10, -5, 0, 5])
    bx.set_xticklabels([sgn(v) for v in (-10, -5, 0, 5)])
    bx.set_xlabel("Change with vs. without\nmemory (%)", fontsize=FS, labelpad=1.5,
                  linespacing=1.0)
    bx.set_title("(b) End-to-end change (%)", fontsize=FS + 0.5, pad=12, x=0.95)
    fig.legend(handles=[Patch(color=c, label=l) for l, c in
                        zip(["calls", "prompt tokens", "compl. tokens"], [c for *_, c in REL_METRICS])],
               loc="upper right", bbox_to_anchor=(1.0, 1.0), borderpad=0.0, ncol=3, fontsize=FS,
               handlelength=1.0, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.15)
    out["b_relative_change_pct"] = ob
    SUMMARY["fig_cost"] = out
    save_exact(fig, "fig_cost.pdf")


# ======================================================= N3. fig_acc
def fig_acc():
    W, H = SINGLE, 2.1
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.40 / W, 0.25 / H, 3.05 / W, 1.40 / H])
    w = 0.2
    out = {}
    HATCH = {"qwen3.5-9b": None, "gemma4-12b": "////"}
    centers = []
    for g, (d, dn) in enumerate(DATASETS):
        bars_x = []
        for mi, (m, mn) in enumerate(MODELS):
            for j, c in enumerate(("none", "prepmem")):
                acc = 100 * mean(r["correct"] for r in DATA[(d, m)][c])
                xx = g + (mi * 2 + j - 1.5) * w + (mi - 0.5) * 0.04
                bars_x.append(xx)
                ax.bar(xx, acc, w, color=C_NONE if c == "none" else C_MEM, hatch=HATCH[m],
                       edgecolor="white", linewidth=0.4, zorder=2)
                # label inside the bar top, white on a solid patch of the bar colour
                ax.text(xx, acc - 3.0, f"{acc:.1f}", ha="center", va="top", fontsize=FS,
                        rotation=90, zorder=5, color="white",
                        bbox=dict(boxstyle="square,pad=0.25", lw=0,
                                  fc=C_NONE if c == "none" else C_MEM))
                out[f"{d}/{m}/{L_NONE if c == 'none' else L_MEM}"] = round(acc, 1)
        lo, hi = AUTOPREP_RANGE[d]
        x0, x1 = min(bars_x) - w / 2 - 0.09, max(bars_x) + w / 2 + 0.09
        if hi - lo > 0.01:
            ax.fill_between([x0, x1], lo, hi, color="#d9d9d9", lw=0, zorder=1)
        else:
            ax.plot([x0, x1], [lo, lo], color="#7f7f7f", lw=1.6, solid_capstyle="butt",
                    zorder=1)   # behind the bars; visible in the gaps and at both ends
        centers.append(g)
        out[f"{d}/autoprep_paper_large"] = [lo, hi] if hi > lo else lo
    ax.set_xticks(centers)
    ax.set_xticklabels([dn for _, dn in DATASETS], fontsize=FS + 0.5)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=FS)
    ax.set_ylabel("Accuracy (%)", fontsize=FS, labelpad=2)
    ax.legend(handles=[Patch(color=C_NONE, label=L_NONE), Patch(color=C_MEM, label=L_MEM),
                       Patch(facecolor="white", edgecolor="#555555", lw=0.5, label="Qwen3.5-9B"),
                       Patch(facecolor="white", edgecolor="#555555", lw=0.5, hatch="////",
                             label="Gemma-4-12B"),
                       Patch(facecolor="#d9d9d9", edgecolor="#7f7f7f", lw=0.5,
                             label="AutoPrep paper\n(large models)")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=FS,
              handlelength=1.2, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.1)
    SUMMARY["fig_acc"] = out
    save_exact(fig, "fig_acc.pdf")


OLD_FIGS = [fig_accuracy, fig_calls_breakdown, fig_prep_savings, fig_position, fig_position_by_run,
            fig_reuse_decisions, fig_qpt, fig_tokens]
NEW_FIGS = [fig_reuse, fig_cost, fig_acc]

if __name__ == "__main__":
    print("plans differing none vs prepmem:", {f"{d}/{m}": v for (d, m), v in DIFF.items()})
    todo = {"all": OLD_FIGS + NEW_FIGS, "new": NEW_FIGS, "old": OLD_FIGS}[ARGS.only]
    for fn in todo:
        fn()
    SUMMARY["plans_differing"] = {f"{d}/{m}": v for (d, m), v in DIFF.items()}
    jp = os.path.join(ARGS.out, "figure_numbers.json")
    merged = {}
    if os.path.exists(jp):          # keep keys of figures not rebuilt in this run
        with open(jp) as f:
            merged = json.load(f)
    merged.update(SUMMARY)
    with open(jp, "w") as f:
        json.dump(merged, f, indent=1)
    print(json.dumps(SUMMARY, indent=1))
