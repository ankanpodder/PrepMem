import csv
import json
import math
import os

from prepmem.analysis import (analyze, condition_metrics, load_results, mcnemar_exact,
                              paired_bootstrap_ci, paired_vs_none, reuse_potential)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    # b=0, c=6: p = 2 * 0.5^6
    assert math.isclose(mcnemar_exact(0, 6), 2 / 64)
    assert math.isclose(mcnemar_exact(6, 0), 2 / 64)
    assert mcnemar_exact(5, 5) == 1.0
    # b=1, c=9: 2*(1+10)/1024
    assert math.isclose(mcnemar_exact(1, 9), 22 / 1024)


def test_bootstrap_sanity():
    m, lo, hi = paired_bootstrap_ci([1] * 50, [1] * 50)
    assert (m, lo, hi) == (0.0, 0.0, 0.0)
    base = [1] * 20 + [0] * 80
    cond = [1] * 60 + [0] * 40
    m, lo, hi = paired_bootstrap_ci(base, cond)
    assert math.isclose(m, 0.4)
    assert lo < 0.4 < hi and lo > 0.2
    assert paired_bootstrap_ci(base, cond) == (m, lo, hi)  # deterministic (seed 0)
    assert paired_bootstrap_ci([], []) == (0.0, 0.0, 0.0)


def norm_op(intent, col="Surface", t="normalize"):
    return {"op_type": t, "source_columns": [col], "intent": intent, "output_column": col,
            "keep_columns": []}


def row(cond, eid, correct, pos, plan=(), decisions=(), calls=3, tid="t1", seed=0, err=None):
    return {"condition": cond, "example_id": eid, "table_id": tid, "question": "q",
            "gold": ["1"], "predicted": ["1"], "correct": correct, "plan": list(plan),
            "steps": [], "decisions": list(decisions), "llm_calls": calls,
            "llm_calls_by_role": {"planner": 1, "analyzer": 1, "programmer": calls - 2},
            "prompt_tokens": 100, "completion_tokens": 10, "wall_time_s": 0.5,
            "order_seed": seed, "position": pos, "sql": None, "error": err}


def write_run(d):
    p1 = norm_op("normalize surface")
    none = [row("none", "a", True, 0, [p1]), row("none", "b", True, 1, [p1]),
            row("none", "c", False, 2, [norm_op("Normalize the surface!")]),
            row("none", "d", True, 3, [norm_op("map year", "Year", "derive")])]
    reuse = {"action": "reuse", "match_kind": "exact", "op": p1}
    conflict = {"action": "conflict_rebuild", "match_kind": "exact", "op": p1}
    pm = [row("prepmem", "a", True, 0, [p1], calls=3),
          row("prepmem", "b", False, 1, [p1], [reuse], calls=2),
          row("prepmem", "c", True, 2, [p1], [conflict], calls=4),
          row("prepmem", "d", True, 3, [norm_op("map year", "Year", "derive")])]
    pm1 = [dict(r, order_seed=1, correct=True) for r in pm]
    for name, rows in (("none__order0", none), ("prepmem__order0", pm),
                       ("prepmem__order1", pm1), ("none__order1", none)):
        with open(os.path.join(d, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(dict(r, order_seed=int(name[-1]))) + "\n")
    return none, pm


def test_metrics_and_paired(tmp_path):
    none, pm = write_run(tmp_path)
    m = condition_metrics(pm)
    assert m["n"] == 4 and m["accuracy"] == 0.75
    assert m["planned_prep_ops"] == 4 and m["reused_ops"] == 1
    assert m["reuse_rate"] == 0.25 and m["conflicts_flagged"] == 1
    assert math.isclose(m["reuse_rate_normalize"], 1 / 3)
    assert m["mean_llm_calls"] == 3.0
    p = paired_vs_none(none, pm)
    assert p["harm"] == 1 and p["help"] == 1 and p["n_paired"] == 4
    assert p["net_delta"] == 0.0 and p["mcnemar_p"] == 1.0
    assert p["harmed_with_reuse"] == 1


def test_reuse_potential():
    none = [row("none", "a", True, 0, [norm_op("normalize surface")]),
            row("none", "b", True, 1, [norm_op("Normalize the surface!")]),  # exact after norm
            row("none", "c", True, 2, [norm_op("normalize surfaces col")]),  # semantic
            row("none", "d", True, 3, [norm_op("normalize surface", "Other")]),
            row("none", "e", True, 0, [norm_op("normalize surface")], tid="t2")]
    r = reuse_potential(none, tau_high=0.8)
    assert r["total"] == 5 and r["exact"] == 1
    assert r["semantic"] == 2
    assert r["by_type"]["normalize"]["total"] == 5


def test_reuse_potential_same_question_not_counted():
    # two identical ops in the same question do not count as repeats ("earlier" only)
    none = [row("none", "a", True, 0, [norm_op("x"), norm_op("x")])]
    assert reuse_potential(none)["exact"] == 0


def test_analyze_writes_report(tmp_path):
    write_run(tmp_path)
    rows = load_results(str(tmp_path))
    assert len(rows) == 16
    res = analyze(str(tmp_path))
    rep = tmp_path / "report"
    assert (rep / "summary.md").exists() and (rep / "metrics.csv").exists()
    for f in ("accuracy_vs_calls.png", "reuse_by_op_type.png", "harm_breakdown.png",
              "order_sensitivity.png"):
        assert (rep / f).exists(), f
    text = (rep / "summary.md").read_text()
    assert "Paired comparison" in text and "Order sensitivity" in text and "RQ1" in text
    with open(rep / "metrics.csv") as f:
        rr = list(csv.DictReader(f))
    assert [r["condition"] for r in rr] == ["none", "prepmem"]
    assert res["order"]["prepmem"]["acc"] == [0.75, 1.0]


def test_analyze_empty(tmp_path):
    res = analyze(str(tmp_path))
    assert res["metrics"] == {} and (tmp_path / "report" / "summary.md").exists()
