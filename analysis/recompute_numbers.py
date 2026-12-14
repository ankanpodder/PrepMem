#!/usr/bin/env python3
"""Independent recomputation of PrepMem results from raw JSONL files.

Reads results/<dataset>__<model>/{none,prepmem}__order0.jsonl
and sample.json; writes numbers.json and numbers.md to analysis/outputs/; compares
against summary_all.csv and report/metrics.csv.
"""
import csv
import glob
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "outputs")
ROLES = ["planner", "programmer", "executor_fix", "analyzer", "memory_judge"]
PREP_OPS = ("derive", "normalize")
COND = ["none", "prepmem"]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(diffs, B=10000, seed=0):
    n = len(diffs)
    rng = random.Random(seed)
    st = []
    for _ in range(B):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        st.append(s / n)
    st.sort()
    return (100 * st[int(0.025 * B)], 100 * st[int(math.ceil(0.975 * B)) - 1])


def calls(r, role):
    return (r.get("llm_calls_by_role") or {}).get(role, 0)


def prep(r):
    return calls(r, "programmer") + calls(r, "executor_fix")


def plan_prep_ops(r):
    return [o for o in (r.get("plan") or []) if o.get("op_type") in PREP_OPS]


def is_empty_pred(p):
    if p is None:
        return True
    if isinstance(p, list):
        return len(p) == 0 or all(str(x).strip() == "" for x in p)
    return str(p).strip() == ""


def cond_stats(rows):
    n = len(rows)
    k = sum(bool(r["correct"]) for r in rows)
    s = {"n": n, "correct": k, "accuracy": 100 * k / n, "acc_wilson95": wilson(k, n)}
    s["mean_calls"] = sum(r["llm_calls"] for r in rows) / n
    s["total_calls"] = sum(r["llm_calls"] for r in rows)
    s["role_sum_mismatch"] = sum(1 for r in rows
                                 if sum((r.get("llm_calls_by_role") or {}).values()) != r["llm_calls"])
    s["unknown_roles"] = sorted({k2 for r in rows for k2 in (r.get("llm_calls_by_role") or {}) if k2 not in ROLES})
    s["mean_calls_by_role"] = {ro: sum(calls(r, ro) for r in rows) / n for ro in ROLES}
    s["total_calls_by_role"] = {ro: sum(calls(r, ro) for r in rows) for ro in ROLES}
    s["prep_calls_total"] = sum(prep(r) for r in rows)
    s["prep_calls_per_q"] = s["prep_calls_total"] / n
    s["judge_total"] = s["total_calls_by_role"]["memory_judge"]
    s["mean_prompt_tokens"] = sum(r.get("prompt_tokens") or 0 for r in rows) / n
    s["mean_completion_tokens"] = sum(r.get("completion_tokens") or 0 for r in rows) / n
    s["total_prompt_tokens"] = sum(r.get("prompt_tokens") or 0 for r in rows)
    s["total_completion_tokens"] = sum(r.get("completion_tokens") or 0 for r in rows)
    s["mean_llm_latency_s"] = sum(r.get("llm_latency_s") or 0 for r in rows) / n
    s["total_llm_latency_s"] = sum(r.get("llm_latency_s") or 0 for r in rows)
    s["n_error"] = sum(1 for r in rows if r.get("error"))
    s["n_empty_pred"] = sum(1 for r in rows if is_empty_pred(r.get("predicted")))
    s["n_empty_pred_and_correct"] = sum(1 for r in rows if is_empty_pred(r.get("predicted")) and r["correct"])
    ops = [plan_prep_ops(r) for r in rows]
    s["frac_q_with_prep_op"] = sum(1 for o in ops if o) / n
    s["mean_prep_ops_per_q"] = sum(len(o) for o in ops) / n
    s["planned_prep_ops"] = sum(len(o) for o in ops)
    s["plan_op_counts"] = dict(Counter(o.get("op_type") for r in rows for o in (r.get("plan") or [])))
    s["step_op_counts"] = dict(Counter(st["op"].get("op_type") for r in rows for st in (r.get("steps") or [])))
    s["function_counts"] = dict(Counter(st.get("function") for r in rows for st in (r.get("steps") or [])).most_common())
    s["failed_steps"] = sum(1 for r in rows for st in (r.get("steps") or []) if not st.get("ok"))
    return s


def classify_reason(reason):
    reason = reason or ""
    if "rule_a" in reason:
        return "rule_a"
    if "rule_b: judge says distinction needed" in reason:
        return "rule_b_judge"
    return "other"


def memory_stats(rows):
    m = {}
    dec = [d for r in rows for d in (r.get("decisions") or [])]
    m["n_decisions"] = len(dec)
    m["decisions_by_action"] = dict(Counter(d["action"] for d in dec))
    m["decisions_by_action_matchkind"] = {f"{a}|{k}": v for (a, k), v in
                                          Counter((d["action"], d.get("match_kind")) for d in dec).items()}
    # reason categories
    rc = Counter()
    for d in dec:
        r = d.get("reason") or ""
        tags = []
        if "no candidate records" in r: tags.append("no_candidate_records")
        if "< tau_low" in r: tags.append("below_tau_low")
        if "judge said different" in r: tags.append("judge_band_said_different")
        if "judge said same" in r: tags.append("judge_band_said_same")
        if "rule_a" in r: tags.append("rule_a")
        if "rule_b: judge says distinction needed" in r: tags.append("rule_b_distinction_needed")
        if "rule_b: judge says no distinction needed" in r: tags.append("rule_b_no_distinction")
        if "no merged groups" in r: tags.append("no_merged_groups")
        for t in tags:
            rc[t] += 1
    m["reason_tags"] = dict(rc)
    conf = [d for d in dec if d["action"] == "conflict_rebuild"]
    m["conflict_rebuild"] = len(conf)
    m["conflict_by_trigger"] = dict(Counter(classify_reason(d.get("reason")) for d in conf))
    m["conflict_by_matchkind"] = dict(Counter(d.get("match_kind") for d in conf))
    m["judge_band_rejected_build"] = sum(1 for d in dec if d["action"] == "build" and "judge said different" in (d.get("reason") or ""))
    # expected number of judge invocations implied by reasons
    m["implied_judge_invocations"] = sum(("judge said" in (d.get("reason") or "")) + ("rule_b:" in (d.get("reason") or "")) for d in dec)
    # steps
    psteps = [st for r in rows for st in (r.get("steps") or []) if st["op"].get("op_type") in PREP_OPS]
    m["prep_steps"] = len(psteps)
    m["reused_prep_steps"] = sum(1 for st in psteps if st.get("reused"))
    m["reuse_rate"] = m["reused_prep_steps"] / len(psteps) if psteps else 0.0
    planned = sum(len(plan_prep_ops(r)) for r in rows)
    m["reuse_rate_vs_planned"] = m["reused_prep_steps"] / planned if planned else 0.0
    m["reused_by_op"] = dict(Counter(st["op"]["op_type"] for st in psteps if st.get("reused")))
    m["prep_steps_by_op"] = dict(Counter(st["op"]["op_type"] for st in psteps))
    m["reuse_rate_by_op"] = {o: m["reused_by_op"].get(o, 0) / m["prep_steps_by_op"][o] for o in m["prep_steps_by_op"]}
    m["step_action_counts"] = dict(Counter(st.get("action") for st in psteps))
    m["q_with_reuse"] = sum(1 for r in rows if any(st.get("reused") for st in (r.get("steps") or [])))
    m["q_with_conflict"] = sum(1 for r in rows if any(d["action"] == "conflict_rebuild" for d in (r.get("decisions") or [])))
    m["self_reuse_same_question"] = sum(1 for r in rows for d in (r.get("decisions") or [])
                                        if d["action"] == "reuse" and d.get("record_question_id") == r["example_id"])
    m["q_judge_calls_ne_implied"] = sum(1 for r in rows if calls(r, "memory_judge") != sum(
        ("judge said" in (d.get("reason") or "")) + ("rule_b:" in (d.get("reason") or "")) for d in (r.get("decisions") or [])))
    m["reused_steps_not_ok"] =sum(1 for st in psteps if st.get("reused") and not st.get("ok"))
    return m


def pkey(p):
    return json.dumps(p, sort_keys=True)


def paired_stats(a, b):
    A = {r["example_id"]: r for r in a}
    Bm = {r["example_id"]: r for r in b}
    ids = sorted(set(A) & set(Bm))
    p = {"n_paired": len(ids), "only_none": len(set(A) - set(Bm)), "only_prepmem": len(set(Bm) - set(A))}
    harm = [i for i in ids if A[i]["correct"] and not Bm[i]["correct"]]
    hlp = [i for i in ids if not A[i]["correct"] and Bm[i]["correct"]]
    p["harm"], p["help"] = len(harm), len(hlp)
    p["mcnemar_p"] = mcnemar(len(harm), len(hlp))
    diffs = [int(bool(Bm[i]["correct"])) - int(bool(A[i]["correct"])) for i in ids]
    p["acc_diff_pp"] = 100 * sum(diffs) / len(ids)
    p["acc_diff_boot95_pp"] = boot_ci(diffs)
    p["identical_predictions"] = sum(1 for i in ids if pkey(A[i]["predicted"]) == pkey(Bm[i]["predicted"]))
    p["identical_plans"] = sum(1 for i in ids if pkey(A[i]["plan"]) == pkey(Bm[i]["plan"]))
    p["identical_sql"] = sum(1 for i in ids if A[i].get("sql") == Bm[i].get("sql"))

    def disc(lst, kind):
        out = []
        for i in lst:
            r = Bm[i]
            out.append({"example_id": i, "kind": kind, "table_id": r["table_id"], "position": r.get("position"),
                        "plan_identical": pkey(A[i]["plan"]) == pkey(r["plan"]),
                        "sql_identical": A[i].get("sql") == r.get("sql"),
                        "prepmem_reused": any(st.get("reused") for st in r.get("steps") or []),
                        "prepmem_conflict": any(d["action"] == "conflict_rebuild" for d in r.get("decisions") or []),
                        "pred_none": A[i]["predicted"], "pred_prepmem": r["predicted"], "gold": r["gold"]})
        return out
    p["discordant"] = disc(harm, "harm") + disc(hlp, "help")
    p["discordant_plan_identical"] = sum(d["plan_identical"] for d in p["discordant"])
    p["discordant_with_reuse"] = sum(d["prepmem_reused"] for d in p["discordant"])
    # paired restricted to identical plans
    same = [i for i in ids if pkey(A[i]["plan"]) == pkey(Bm[i]["plan"])]
    p["harm_same_plan"] = sum(1 for i in same if A[i]["correct"] and not Bm[i]["correct"])
    p["help_same_plan"] = sum(1 for i in same if not A[i]["correct"] and Bm[i]["correct"])
    return p


def by_position(a, b):
    out = defaultdict(lambda: {"n": 0, "prep_none": 0, "prep_prepmem": 0, "judge": 0, "pm_prep_steps": 0, "pm_reused": 0})
    for r in a:
        o = out[r.get("position")]
        o["n"] += 1
        o["prep_none"] += prep(r)
    for r in b:
        o = out[r.get("position")]
        o["prep_prepmem"] += prep(r)
        o["judge"] += calls(r, "memory_judge")
        for st in r.get("steps") or []:
            if st["op"].get("op_type") in PREP_OPS:
                o["pm_prep_steps"] += 1
                o["pm_reused"] += bool(st.get("reused"))
    res = {}
    for pos in sorted(out, key=lambda x: (x is None, x)):
        o = out[pos]
        res[str(pos)] = {"n": o["n"], "mean_prep_none": o["prep_none"] / o["n"],
                         "mean_prep_prepmem": o["prep_prepmem"] / o["n"],
                         "mean_judge_prepmem": o["judge"] / o["n"],
                         "prep_steps_prepmem": o["pm_prep_steps"],
                         "reuse_rate_prepmem": (o["pm_reused"] / o["pm_prep_steps"]) if o["pm_prep_steps"] else None}
    return res


def rel(new, old):
    return (new - old) / old if old else None


def savings(sn, sp):
    s = {}
    s["total_calls"] = rel(sp["total_calls"], sn["total_calls"])
    s["prep_calls"] = rel(sp["prep_calls_total"], sn["prep_calls_total"])
    s["prep_calls_net_of_judge"] = rel(sp["prep_calls_total"] + sp["judge_total"], sn["prep_calls_total"])
    s["prep_calls_saved_abs"] = sn["prep_calls_total"] - sp["prep_calls_total"]
    s["prep_calls_saved_net_judge_abs"] = sn["prep_calls_total"] - sp["prep_calls_total"] - sp["judge_total"]
    s["prompt_tokens"] = rel(sp["total_prompt_tokens"], sn["total_prompt_tokens"])
    s["completion_tokens"] = rel(sp["total_completion_tokens"], sn["total_completion_tokens"])
    s["latency"] = rel(sp["total_llm_latency_s"], sn["total_llm_latency_s"])
    s["programmer_calls"] = rel(sp["total_calls_by_role"]["programmer"], sn["total_calls_by_role"]["programmer"])
    s["executor_fix_calls"] = rel(sp["total_calls_by_role"]["executor_fix"], sn["total_calls_by_role"]["executor_fix"])
    return s


def dataset_stats(run_dir, rows):
    sm = json.load(open(os.path.join(run_dir, "sample.json")))
    tabs = sm.get("tables", {})
    qpt = Counter(len(v) for v in tabs.values())
    rt = Counter(r["table_id"] for r in rows)
    return {"sample_n_tables": sm.get("n_tables"), "sample_n_questions": sm.get("n_questions"),
            "tables_in_dict": len(tabs), "questions_in_dict": sum(len(v) for v in tabs.values()),
            "q_per_table_dist": {str(k): v for k, v in sorted(qpt.items())},
            "jsonl_tables": len(rt), "jsonl_questions": len(rows),
            "jsonl_q_per_table_dist": {str(k): v for k, v in sorted(Counter(rt.values()).items())},
            "sample_ids_match_jsonl": set(i for v in tabs.values() for i in v) == set(r["example_id"] for r in rows)}


def split_by_multi(a, b):
    """TableBench: split by whether question's table has >=2 questions in the sample."""
    cnt = Counter(r["table_id"] for r in a)
    out = {}
    for name, pred in [("single_q_table", lambda t: cnt[t] == 1), ("multi_q_table", lambda t: cnt[t] >= 2)]:
        aa = [r for r in a if pred(r["table_id"])]
        bb = [r for r in b if pred(r["table_id"])]
        sn, sp = cond_stats(aa), cond_stats(bb)
        mm = memory_stats(bb)
        pp = paired_stats(aa, bb)
        out[name] = {"n": len(aa), "n_tables": len({r['table_id'] for r in aa}),
                     "acc_none": sn["accuracy"], "acc_prepmem": sp["accuracy"],
                     "prep_none": sn["prep_calls_total"], "prep_prepmem": sp["prep_calls_total"],
                     "judge": sp["judge_total"], "reuse_rate": mm["reuse_rate"], "reused": mm["reused_prep_steps"],
                     "conflicts": mm["conflict_rebuild"], "harm": pp["harm"], "help": pp["help"],
                     "mcnemar_p": pp["mcnemar_p"], "identical_plans": pp["identical_plans"]}
    return out


def main():
    runs = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "*__*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        ds, model = name.split("__")
        a = load(os.path.join(d, "none__order0.jsonl"))
        b = load(os.path.join(d, "prepmem__order0.jsonl"))
        sn, sp = cond_stats(a), cond_stats(b)
        run = {"dataset": ds, "model": model, "none": sn, "prepmem": sp,
               "memory": memory_stats(b), "paired": paired_stats(a, b),
               "by_position": by_position(a, b), "savings": savings(sn, sp),
               "dataset_stats": dataset_stats(d, a)}
        run["memory"]["judge_calls_vs_implied"] = [sp["judge_total"], run["memory"]["implied_judge_invocations"]]
        if ds == "tablebench":
            run["tablebench_by_table_multiplicity"] = split_by_multi(a, b)
        runs[name] = run

    def pool(names):
        P = Counter()
        for n in names:
            r = runs[n]
            P["n"] += r["none"]["n"]
            P["prep_none"] += r["none"]["prep_calls_total"]
            P["prep_prepmem"] += r["prepmem"]["prep_calls_total"]
            P["prep_saved"] += r["none"]["prep_calls_total"] - r["prepmem"]["prep_calls_total"]
            P["judge"] += r["prepmem"]["judge_total"]
            P["calls_none"] += r["none"]["total_calls"]
            P["calls_prepmem"] += r["prepmem"]["total_calls"]
            P["reuses"] += r["memory"]["reused_prep_steps"]
            P["prep_steps"] += r["memory"]["prep_steps"]
            P["conflicts"] += r["memory"]["conflict_rebuild"]
            P["harm"] += r["paired"]["harm"]
            P["help"] += r["paired"]["help"]
            P["correct_none"] += r["none"]["correct"]
            P["correct_prepmem"] += r["prepmem"]["correct"]
        P = dict(P)
        P["prep_saved_net_judge"] = P["prep_saved"] - P["judge"]
        P["reuse_rate"] = P["reuses"] / P["prep_steps"] if P["prep_steps"] else 0
        P["rel_prep_change"] = rel(P["prep_prepmem"], P["prep_none"])
        P["rel_prep_change_net_judge"] = rel(P["prep_prepmem"] + P["judge"], P["prep_none"])
        P["rel_total_calls_change"] = rel(P["calls_prepmem"], P["calls_none"])
        P["mcnemar_p"] = mcnemar(P["harm"], P["help"])
        return P

    pooled = {"all": pool(list(runs))}
    for ds in sorted({r["dataset"] for r in runs.values()}):
        pooled[ds] = pool([n for n in runs if runs[n]["dataset"] == ds])

    disc = compare(runs)
    out = {"runs": runs, "pooled": pooled, "discrepancies": disc,
           "notes": ["TableBench qtype breakdown skipped: dataset file with qtype not available "
                     "(only a 54-row partial TableBench.jsonl in /tmp, covering 30/492 sampled ids)."]}
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(out, f, indent=1, default=list)
    write_md(out)


# --------------------------------------------------------------------------- comparison

def close(a, b, tol=1e-6):
    try:
        return abs(float(a) - float(b)) <= tol * max(1, abs(float(b)))
    except (TypeError, ValueError):
        return str(a) == str(b)


def compare(runs):
    disc = []
    # summary_all.csv
    with open(os.path.join(ROOT, "summary_all.csv")) as f:
        for row in csv.DictReader(f):
            name = f'{row["dataset"]}__{row["model"].replace(":", "-")}'
            if name not in runs:  # paper reference rows (AutoPrep numbers) have no run folder
                continue
            r = runs[name]
            c = row["condition"]
            s = r[c]
            chk = {"n": s["n"], "accuracy": s["accuracy"] / 100, "mean_llm_calls": s["mean_calls"],
                   "mean_llm_latency_s": s["mean_llm_latency_s"], "errors": s["n_error"]}
            if c == "prepmem":
                m, p = r["memory"], r["paired"]
                chk.update({"reuse_rate": m["reuse_rate"], "conflicts_flagged": m["conflict_rebuild"],
                            "n_paired": p["n_paired"], "harm": p["harm"], "help": p["help"],
                            "net_delta": p["acc_diff_pp"] / 100, "mcnemar_p": p["mcnemar_p"],
                            "calls_saved_vs_none": -r["savings"]["total_calls"]})
            for k, v in chk.items():
                if row.get(k, "") == "":
                    continue
                if not close(row[k], v):
                    disc.append({"file": "summary_all.csv", "run": name, "cond": c, "field": k,
                                 "reported": row[k], "recomputed": v})
    # per-run metrics.csv
    for name, r in runs.items():
        path = os.path.join(ROOT, name, "report", "metrics.csv")
        with open(path) as f:
            for row in csv.DictReader(f):
                c = row["condition"]
                s = r[c]
                chk = {"n": s["n"], "accuracy": s["accuracy"] / 100, "mean_llm_calls": s["mean_calls"],
                       "mean_prompt_tokens": s["mean_prompt_tokens"],
                       "mean_completion_tokens": s["mean_completion_tokens"],
                       "mean_llm_latency_s": s["mean_llm_latency_s"], "errors": s["n_error"],
                       "planned_prep_ops": s["planned_prep_ops"]}
                for ro in ROLES:
                    chk[f"calls_{ro}"] = s["mean_calls_by_role"][ro]
                if c == "prepmem":
                    m, p = r["memory"], r["paired"]
                    mk = m["decisions_by_action_matchkind"]
                    chk.update({"reused_ops": m["reused_prep_steps"], "reuse_rate": m["reuse_rate"],
                                "reuse_rate_derive": m["reuse_rate_by_op"].get("derive", 0.0),
                                "reuse_rate_normalize": m["reuse_rate_by_op"].get("normalize", 0.0),
                                "reuse_exact": mk.get("reuse|exact", 0), "reuse_semantic": mk.get("reuse|semantic", 0),
                                "reuse_judge": mk.get("reuse|judge", 0), "conflicts_flagged": m["conflict_rebuild"],
                                "vs_none_n_paired": p["n_paired"], "vs_none_harm": p["harm"], "vs_none_help": p["help"],
                                "vs_none_harm_rate": p["harm"] / p["n_paired"], "vs_none_help_rate": p["help"] / p["n_paired"],
                                "vs_none_net_delta": p["acc_diff_pp"] / 100, "vs_none_mcnemar_p": p["mcnemar_p"],
                                "vs_none_harmed_with_reuse": sum(1 for d in p["discordant"] if d["kind"] == "harm" and d["prepmem_reused"]),
                                "vs_none_harmed_with_conflict": sum(1 for d in p["discordant"] if d["kind"] == "harm" and d["prepmem_conflict"]),
                                })
                for k, v in chk.items():
                    if k not in row or row[k] == "":
                        continue
                    if not close(row[k], v):
                        disc.append({"file": f"{name}/report/metrics.csv", "run": name, "cond": c, "field": k,
                                     "reported": row[k], "recomputed": v})
                # note bootstrap CI (theirs 1000 resamples, ours 10000) separately
                if c == "prepmem" and row.get("vs_none_ci_low"):
                    lo, hi = r["paired"]["acc_diff_boot95_pp"]
                    if not (close(row["vs_none_ci_low"], lo / 100, 1e-9) and close(row["vs_none_ci_high"], hi / 100, 1e-9)):
                        disc.append({"file": f"{name}/report/metrics.csv", "run": name, "cond": c,
                                     "field": "vs_none_ci (expected diff: 1000 vs 10000 resamples)",
                                     "reported": [row["vs_none_ci_low"], row["vs_none_ci_high"]],
                                     "recomputed": [lo / 100, hi / 100]})
    return disc


# --------------------------------------------------------------------------- markdown

def f(x, d=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def pct(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def write_md(out):
    runs, L = out["runs"], []
    L.append("# PrepMem independent recomputation\n")
    L.append("Generated by verify/recompute.py from raw JSONL. Prep-stage calls = programmer + executor_fix.\n")
    L.append("## Key numbers\n")
    L.append("| run | acc none | acc prepmem | calls/q none | calls/q pm | prep none | prep pm | judge | reuse rate | conflicts | harm/help | McNemar p | diff pp [95% boot] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in runs.items():
        sn, sp, m, p = r["none"], r["prepmem"], r["memory"], r["paired"]
        L.append(f"| {n} | {sn['accuracy']:.1f} | {sp['accuracy']:.1f} | {sn['mean_calls']:.3f} | {sp['mean_calls']:.3f} | "
                 f"{sn['prep_calls_total']} | {sp['prep_calls_total']} | {sp['judge_total']} | "
                 f"{m['reused_prep_steps']}/{m['prep_steps']} = {100 * m['reuse_rate']:.1f}% | {m['conflict_rebuild']} | "
                 f"{p['harm']}/{p['help']} | {p['mcnemar_p']:.3f} | {p['acc_diff_pp']:+.2f} [{p['acc_diff_boot95_pp'][0]:+.2f}, {p['acc_diff_boot95_pp'][1]:+.2f}] |")
    L.append("\n## Pooled\n")
    L.append("| pool | n | prep none | prep pm | saved | judge | saved net of judge | rel prep | rel prep net judge | rel total calls | reuses/steps | conflicts | harm/help | p |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, P in out["pooled"].items():
        L.append(f"| {k} | {P['n']} | {P['prep_none']} | {P['prep_prepmem']} | {P['prep_saved']} | {P['judge']} | {P['prep_saved_net_judge']} | "
                 f"{pct(P['rel_prep_change'])} | {pct(P['rel_prep_change_net_judge'])} | {pct(P['rel_total_calls_change'])} | "
                 f"{P['reuses']}/{P['prep_steps']} ({100 * P['reuse_rate']:.1f}%) | {P['conflicts']} | {P['harm']}/{P['help']} | {P['mcnemar_p']:.3f} |")
    for n, r in runs.items():
        sn, sp, m, p, sv = r["none"], r["prepmem"], r["memory"], r["paired"], r["savings"]
        L.append(f"\n## {n}\n")
        ds = r["dataset_stats"]
        L.append(f"Dataset: sample {ds['sample_n_tables']} tables / {ds['sample_n_questions']} questions; "
                 f"questions-per-table distribution {ds['q_per_table_dist']}; sample ids match jsonl: {ds['sample_ids_match_jsonl']}\n")
        L.append("| metric | none | prepmem |")
        L.append("|---|---|---|")
        rowsdef = [("n", "n"), ("accuracy %", "accuracy"), ("mean calls/q", "mean_calls"), ("total calls", "total_calls"),
                   ("prep calls total", "prep_calls_total"), ("prep calls/q", "prep_calls_per_q"),
                   ("judge total", "judge_total"), ("mean prompt tok", "mean_prompt_tokens"),
                   ("mean completion tok", "mean_completion_tokens"), ("mean llm_latency_s", "mean_llm_latency_s"),
                   ("#error", "n_error"), ("#empty pred", "n_empty_pred"), ("#empty pred but correct", "n_empty_pred_and_correct"),
                   ("frac q with derive/normalize", "frac_q_with_prep_op"),
                   ("mean derive/normalize ops/q", "mean_prep_ops_per_q"), ("failed steps", "failed_steps")]
        for lab, k in rowsdef:
            L.append(f"| {lab} | {f(sn[k], 3)} | {f(sp[k], 3)} |")
        L.append(f"| acc Wilson 95% | [{sn['acc_wilson95'][0]:.1f}, {sn['acc_wilson95'][1]:.1f}] | [{sp['acc_wilson95'][0]:.1f}, {sp['acc_wilson95'][1]:.1f}] |")
        for ro in ROLES:
            L.append(f"| calls/q {ro} | {sn['mean_calls_by_role'][ro]:.3f} | {sp['mean_calls_by_role'][ro]:.3f} |")
        L.append(f"| plan op counts | {sn['plan_op_counts']} | {sp['plan_op_counts']} |")
        L.append(f"| functions | {sn['function_counts']} | {sp['function_counts']} |")
        L.append("\nMemory (prepmem):")
        for k in ["decisions_by_action", "decisions_by_action_matchkind", "reason_tags", "conflict_rebuild",
                  "conflict_by_trigger", "conflict_by_matchkind", "judge_band_rejected_build", "judge_calls_vs_implied",
                  "prep_steps", "reused_prep_steps", "reuse_rate", "reuse_rate_vs_planned", "reused_by_op",
                  "reuse_rate_by_op", "q_with_reuse", "q_with_conflict", "reused_steps_not_ok",
                  "self_reuse_same_question", "q_judge_calls_ne_implied"]:
            L.append(f"- {k}: {m[k]}")
        L.append("\nPaired:")
        for k in ["n_paired", "harm", "help", "mcnemar_p", "acc_diff_pp", "acc_diff_boot95_pp", "identical_predictions",
                  "identical_plans", "identical_sql", "discordant_plan_identical", "discordant_with_reuse",
                  "harm_same_plan", "help_same_plan"]:
            L.append(f"- {k}: {p[k]}")
        for d in p["discordant"]:
            L.append(f"  - {d['kind']} {d['example_id']} pos={d['position']} plan_identical={d['plan_identical']} "
                     f"sql_identical={d['sql_identical']} reused={d['prepmem_reused']} conflict={d['prepmem_conflict']} "
                     f"none={d['pred_none']} pm={d['pred_prepmem']} gold={d['gold']}")
        L.append("\nSavings (relative change prepmem vs none): " + ", ".join(f"{k}={pct(v) if 'abs' not in k else v}" for k, v in sv.items()))
        L.append("\nBy position: | pos | n | prep/q none | prep/q pm | judge/q pm | reuse rate pm |")
        L.append("|---|---|---|---|---|---|")
        for pos, o in r["by_position"].items():
            L.append(f"| {pos} | {o['n']} | {o['mean_prep_none']:.3f} | {o['mean_prep_prepmem']:.3f} | {o['mean_judge_prepmem']:.3f} | "
                     f"{'-' if o['reuse_rate_prepmem'] is None else f'{100 * o['reuse_rate_prepmem']:.1f}% ({o['prep_steps_prepmem']})'} |")
        if "tablebench_by_table_multiplicity" in r:
            L.append("\nTableBench by table multiplicity:")
            for k, v in r["tablebench_by_table_multiplicity"].items():
                L.append(f"- {k}: {v}")
    L.append("\n## Discrepancies vs reported CSVs\n")
    if not out["discrepancies"]:
        L.append("None.")
    for d in out["discrepancies"]:
        L.append(f"- {d['file']} [{d['cond']}] {d['field']}: reported {d['reported']} vs recomputed {d['recomputed']}")
    L.append("\n## Notes\n")
    for n in out["notes"]:
        L.append(f"- {n}")
    with open(os.path.join(OUT, "numbers.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
