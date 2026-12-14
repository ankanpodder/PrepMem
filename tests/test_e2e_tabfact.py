"""Realistic end-to-end mock on REAL TabFact tables (data_bundle/tabfact), verify task,
conditions none vs prepmem via run_experiment with the real TabFactDataset.

A scripted MockLLM returns plausible plans / programs / CASE-WHEN SQL per statement
(some replies wrapped in prose or fences). The scripted SQL is right, so every
statement must get its gold label in both conditions, and prepmem must reuse the
normalize/derive steps of earlier statements on the same table.
"""
import json
import os
import re

import pytest

from prepmem.config import Config
from prepmem.datasets import get_dataset
from prepmem.embed import HashingEmbedder
from prepmem.experiment import jsonl_path, run_experiment
from prepmem.llm import CachedLLM, MockLLM

BUNDLE = os.path.join(os.path.dirname(__file__), "..", "data_bundle")
T1 = "1-24560733-1.html.csv"  # 1947 kentucky wildcats: "wildcats points", "opponents"
T2 = "2-12523044-5.html.csv"  # 2006 us open golf: score "70 + 69 = 139"
IDS = [f"{T1}#0", f"{T1}#5", f"{T1}#1", f"{T1}#6",
       f"{T2}#0", f"{T2}#8", f"{T2}#4", f"{T2}#1"]

pytestmark = pytest.mark.skipif(
    not get_dataset("tabfact", BUNDLE).available(), reason="TabFact bundle not available")


def _filt(cols):
    return {"op_type": "filter", "source_columns": [], "intent": "keep needed columns",
            "output_column": None, "keep_columns": cols}


def _norm(col, intent):
    return {"op_type": "normalize", "source_columns": [col], "intent": intent,
            "output_column": col}


TOTAL = {"op_type": "derive", "source_columns": ["score"],
         "intent": "extract total after equals sign", "output_column": "total"}
TOTAL2 = dict(TOTAL, intent="Extract the total after the equals sign")  # same exact key

PLANS = {  # statement prefix -> operations
    "the wildcats kept the opposing team scoreless in four games":
        [_norm("opponents", "convert to number"), _filt(["opponents"])],
    "the wildcats kept the opposing team scoreless in ten games":
        [_norm("opponents", "Convert to numeric."), _filt(["opponents"])],
    "the wildcats never scored more than 7 in any game they lost":
        [_norm("wildcats points", "convert to number"), _filt(["result", "wildcats points"])],
    "the wildcats never scored more than 7 points in any game they won":
        [_norm("wildcats points", "convert to number"), _filt(["result", "wildcats points"])],
    "steve stricker had a score lower than phil mickelson":
        [TOTAL, _filt(["player", "total"])],
    "steve stricker of united states has the lowest score":
        [TOTAL2, _filt(["player", "country", "total"])],
    "there are 5 players that are from the united states": [_filt(["country"])],
    "pádraig harrington is the only player from northern ireland":
        [_filt(["player", "country"])],
}

PROGRAMS = {  # normalized intent prefix -> reply
    "convert to num": '{"function": "to_numerical", "args": {"column": "%s"}}',
    "extract the total": json.dumps({"function": "extract", "args": {
        "column": "score", "pattern": "=\\s*(\\d+)", "group": 1}}),
    "extract total": json.dumps({"function": "extract", "args": {
        "column": "score", "pattern": "=\\s*(\\d+)", "group": 1}}),
}

SQL = {  # statement prefix -> reply
    "the wildcats kept the opposing team scoreless in four games":
        '{"sql": "SELECT CASE WHEN COUNT(*) = 4 THEN 1 ELSE 0 END FROM t WHERE opponents = 0"}',
    "the wildcats kept the opposing team scoreless in ten games":
        "```sql\nSELECT CASE WHEN COUNT(*) = 10 THEN 1 ELSE 0 END FROM t WHERE opponents = 0;\n```",
    "the wildcats never scored more than 7 in any game they lost":
        '{"sql": "SELECT CASE WHEN MAX(wildcats_points) <= 7 THEN 1 ELSE 0 END FROM t '
        'WHERE result = \'loss\'"}',
    "the wildcats never scored more than 7 points in any game they won":
        'Here is the query:\n{"sql": "SELECT CASE WHEN MAX(wildcats_points) <= 7 THEN 1 ELSE 0 '
        'END FROM t WHERE LOWER(result) = \'win\'"}',
    "steve stricker had a score lower than phil mickelson":
        '{"sql": "SELECT CASE WHEN (SELECT total FROM t WHERE player = \'steve stricker\') < '
        '(SELECT total FROM t WHERE player = \'phil mickelson\') THEN 1 ELSE 0 END"}',
    "steve stricker of united states has the lowest score":
        '{"sql": "SELECT CASE WHEN (SELECT player FROM t ORDER BY total ASC LIMIT 1) = '
        '\'steve stricker\' THEN 1 ELSE 0 END"}',
    "there are 5 players that are from the united states":
        '{"sql": "SELECT COUNT(*) = 5 FROM t WHERE country = \'united states\'"}',
    "pádraig harrington is the only player from northern ireland":
        '{"sql": "SELECT CASE WHEN (SELECT COUNT(*) FROM t WHERE country = \'northern ireland\') '
        '= 1 AND (SELECT country FROM t WHERE player = \'pádraig harrington\') = '
        '\'northern ireland\' THEN 1 ELSE 0 END"}',
}


def _statement(text):
    i = text.rfind("Statement:")
    s = text[i + len("Statement:"):].strip() if i >= 0 else ""
    return s.split("\n")[0].strip()


def _lookup(table, s):
    for k, v in table.items():
        if s.startswith(k):
            return v
    raise KeyError(s)


def responder(messages, role):
    text = "\n".join(m.get("content", "") for m in messages)
    if role == "planner":
        assert "STATEMENT" in messages[0]["content"] or "statement" in messages[0]["content"]
        ops = _lookup(PLANS, _statement(messages[-1]["content"]))
        return json.dumps({"sketch": "SELECT CASE WHEN ... THEN 1 ELSE 0 END", "operations": ops})
    if role in ("programmer", "executor_fix"):
        intent = re.search(r"^- intent: (.*)$", text, re.MULTILINE).group(1).strip().lower()
        col = json.loads(re.search(r"source column\(s\): (\[.*\])", text).group(1))[0]
        reply = _lookup(PROGRAMS, intent)
        return reply % col if "%s" in reply else reply
    if role == "analyzer":
        assert "1 if the statement is supported" in messages[0]["content"]
        return _lookup(SQL, _statement(messages[1]["content"]))
    if role == "memory_judge":
        return json.dumps({"needs_distinction": False, "same_operation": True, "reason": "ok"})
    return "{}"


def test_realistic_tabfact_none_vs_prepmem(tmp_path):
    ds = get_dataset("tabfact", BUNDLE)
    by_id = {e.id: e for e in ds.load()}
    sample = [by_id[i] for i in IDS]
    golds = {i: by_id[i].answers for i in IDS}
    assert sorted(g[0] for g in golds.values()) == ["false"] * 3 + ["true"] * 5

    conds = ["none", "prepmem"]
    cfg = Config(dataset="tabfact", data_root=BUNDLE, results_dir=str(tmp_path),
                 run_name="tf", backend="mock", embed_backend="hashing", conditions=conds,
                 order_seeds=[0])
    inner = MockLLM(responder)
    llm = CachedLLM(inner, str(tmp_path / "cache.sqlite"))
    run_experiment(cfg, sample=sample, llm=llm, embedder=HashingEmbedder())
    with open(os.path.join(cfg.run_dir, "run_config.json")) as f:
        assert json.load(f)["task"] == "verify"

    rows = {}
    for c in conds:
        with open(jsonl_path(cfg.run_dir, c, 0)) as f:
            rows[c] = {r["example_id"]: r for r in map(json.loads, f)}
        assert list(rows[c]) == IDS  # same sample, same order
    for c in conds:
        for i, r in rows[c].items():
            assert r["predicted"] == golds[i], (c, i, r["predicted"], r["sql"], r["error"])
            assert r["correct"], (c, i)
            assert r["llm_calls_by_role"]["planner"] == 1

    pm, none = rows["prepmem"], rows["none"]
    reused = {i: [s["op"]["source_columns"] for s in r["steps"] if s["reused"]]
              for i, r in pm.items()}
    assert reused[f"{T1}#5"] == [["opponents"]]
    assert reused[f"{T1}#6"] == [["wildcats points"]]
    assert reused[f"{T2}#8"] == [["score"]]
    assert not any(s["reused"] for r in none.values() for s in r["steps"])
    prog = {c: sum(r["llm_calls_by_role"].get("programmer", 0) for r in rows[c].values())
            for c in conds}
    assert prog["none"] == 6 and prog["prepmem"] == 3
    # the planner prompt is identical across conditions: prepmem's planner calls are cache hits
    assert sum(1 for role, _ in inner.calls if role == "planner") == len(IDS)
    for i in IDS:
        assert pm[i]["llm_calls"] <= none[i]["llm_calls"]

    from prepmem.analysis import analyze
    out = analyze(cfg.run_dir)
    assert out["paired"]["prepmem"]["n_paired"] == 8
    assert out["paired"]["prepmem"]["harm"] == 0
