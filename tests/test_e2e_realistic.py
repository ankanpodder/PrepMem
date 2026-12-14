"""Realistic end-to-end mock on REAL WTQ tables, all 5 conditions via run_experiment.

A scripted MockLLM returns hand-written, plausible (and deliberately messy) plans,
programs and SQL per question: prose around JSON, capitalized op types, string
source_columns, aliased function/argument names, flattened args, plain-SQL replies
in fences, and SQL quoting ORIGINAL column names. Skipped if WTQ is not available.
"""
import json
import os
import re

import pytest

from prepmem.config import Config
from prepmem.embed import HashingEmbedder
from prepmem.experiment import jsonl_path, run_experiment
from prepmem.llm import CachedLLM, MockLLM

WTQ = os.environ.get("WTQ_ROOT", "/home/claude/feas/data/wtq/WikiTableQuestions")
T1 = "csv/203-csv/62.csv"   # 1994 Alabama football: Attendance "82,109", Result "W 42–13"
T2 = "csv/204-csv/797.csv"  # shipwrecks: Lives lost "25 lost" / "all hands"
IDS = ["nu-388", "nu-2759", "nu-487", "nu-15", "nu-2877", "nu-2970", "nu-1688", "nu-1787"]

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(WTQ, "csv")),
                                reason="WTQ data not available")


def _filt(cols):
    return {"op_type": "filter", "source_columns": [], "intent": "keep needed columns",
            "output_column": None, "keep_columns": cols}


ATT = {"op_type": "Normalize", "source_columns": "Attendance", "intent": "convert to number",
       "output_column": "Attendance"}

PLANS = {  # question prefix -> (reply style, operations)
    "how many games where there at least 70,000": ("fence", [ATT, _filt(["Attendance"])]),
    "which stadium had the highest attendance": ("plain", [
        ATT, {"op_type": "derive", "source_columns": ["Site"],
              "intent": "extract stadium name before the bullet", "output_column": "Stadium"},
        _filt(["Stadium", "Attendance"])]),
    "how many wins did the tide have by 7 points": ("plain", [
        {"op_type": "Derive", "source_columns": ["Result"],
         "intent": "compute point margin of the score", "output_column": "Margin"},
        _filt(["Result", "Margin"])]),
    "what was the total number of points scored by the tide": ("plain", [
        {"op_type": "derive", "source_columns": ["Result"],
         "intent": "extract the first number (points scored by the tide)",
         "output_column": "Tide_Points"}, _filt(["Tide_Points"])]),
    "what is the total amount of lives lost": ("plain", [
        {"op_type": "normalize", "source_columns": ["Lives lost"],
         "intent": "extract number of lives lost"}, _filt(["Ship", "Lives lost"])]),
    "what are the number of lives lost on the hydrus": ("prose_brackets", [
        {"op_type": "normalize", "source_columns": ["Lives lost"],
         "intent": "Extract the number of lives lost"}, _filt(["Ship", "Lives lost"])]),
    "which ship had a greater amount of lives lost": ("plain", [
        {"type": "normalize", "source_column": "Lives lost", "intent": "extract lives lost number",
         "output_column": None}, _filt(["Ship", "Lives lost"])]),
    "how many ships were wrecked in lake superior": ("plain", [_filt(["Lake"])]),
}

MARGIN_CODE = ("abs(int(re_search(r'(\\d+)\\D+(\\d+)', x, 1)) - "
               "int(re_search(r'(\\d+)\\D+(\\d+)', x, 2)))")
PROGRAMS = {  # intent -> reply
    "convert to number": '{"function": "to_numeric", "args": {"col": "Attendance"}}',
    "extract stadium name before the bullet": json.dumps(
        {"function": "custom_code", "args": {"column": "Site", "code": "x.split('•')[0].strip()"}}),
    "compute point margin of the score": json.dumps(
        {"function": "custom_code", "args": {"column": "Result", "code": MARGIN_CODE}}),
    "extract the first number (points scored by the tide)": json.dumps(
        {"function": "extract", "args": {"column": "Result", "regex": "(\\d+)", "group": "1"}}),
    "extract number of lives lost": '{"function": "to_numerical", "column": "Lives lost", '
                                    '"mode": "first_number"}',
    "Extract the number of lives lost": '{"function": "to_numerical()", '
                                        '"args": {"column": "Lives lost"}}',
    "extract lives lost number": '{"function": "to_numerical", "args": {"column": "Lives lost"}}',
}

SQL = {  # question prefix -> reply
    "how many games where there at least 70,000":
        "```sql\nSELECT COUNT(*) FROM t WHERE attendance >= 70000;\n```",
    "which stadium had the highest attendance":
        '{"sql": "SELECT stadium FROM t ORDER BY attendance DESC LIMIT 1"}',
    "how many wins did the tide have by 7 points":
        '{"sql": "SELECT COUNT(*) FROM t WHERE result LIKE \'W%\' AND margin = 7"}',
    "what was the total number of points scored by the tide":
        '{"sql": "SELECT SUM(tide_points) FROM (SELECT tide_points FROM t ORDER BY rowid DESC '
        'LIMIT 3)"}',
    # quotes the ORIGINAL column name: SQLite would silently treat it as a string literal
    "what is the total amount of lives lost":
        '{"sql": "SELECT SUM(\\"Lives lost\\") FROM t WHERE ship IN '
        '(\'Argus\', \'James Carruthers\', \'Hydrus\')"}',
    "what are the number of lives lost on the hydrus":
        'Here is the query:\n{"sql": "SELECT lives_lost FROM t WHERE ship = \'Hydrus\'"}',
    "which ship had a greater amount of lives lost":
        '{"sql": "SELECT ship FROM t WHERE ship IN (\'Charles S. Price\', \'Plymouth\') '
        'ORDER BY lives_lost DESC LIMIT 1"}',
    "how many ships were wrecked in lake superior":
        '{"sql": "SELECT COUNT(*) FROM t WHERE lake = \'Lake Superior\'"}',
}


def _question(text):
    i = text.rfind("Question:")
    q = text[i + len("Question:"):].strip() if i >= 0 else ""
    return q.split("\n")[0].strip().lower()


def _lookup(table, q):
    for k, v in table.items():
        if q.startswith(k):
            return v
    raise KeyError(q)


def responder(messages, role):
    text = "\n".join(m.get("content", "") for m in messages)
    if role == "planner":
        style, ops = _lookup(PLANS, _question(messages[-1]["content"]))
        body = json.dumps({"sketch": "SELECT ... FROM t", "operations": ops})
        if style == "fence":
            return "Sure! Here is the plan.\n```json\n" + body + "\n```\nHope this helps."
        if style == "prose_brackets":
            return "Step [1]: find the column. Step [2]: clean it.\n" + body
        return body
    if role in ("programmer", "executor_fix"):
        m = re.search(r"^- intent: (.*)$", text, re.MULTILINE)
        return PROGRAMS[m.group(1).strip()]
    if role == "analyzer":
        return _lookup(SQL, _question(messages[1]["content"]))  # [-1] may be the fix turn
    if role == "memory_judge":
        return json.dumps({"needs_distinction": False, "same_operation": True, "reason": "ok"})
    return "{}"


def _sample():
    from prepmem.data import load_split
    by_id = {e.id: e for e in load_split(WTQ, "test")}
    return [by_id[i] for i in IDS]


def _run(tmp_path, run_name, cache):
    conds = ["none", "naive", "exact", "prepmem", "prepmem_noconflict"]
    cfg = Config(wtq_root=WTQ, results_dir=str(tmp_path), run_name=run_name, backend="mock",
                 embed_backend="hashing", conditions=conds, order_seeds=[0])
    inner = MockLLM(responder)
    llm = CachedLLM(inner, cache)
    run_experiment(cfg, sample=_sample(), llm=llm, embedder=HashingEmbedder())
    rows = {}
    for c in conds:
        with open(jsonl_path(cfg.run_dir, c, 0)) as f:
            rows[c] = {r["example_id"]: r for r in map(json.loads, f)}
    return cfg, rows, inner


def test_realistic_pipeline_on_real_wtq(tmp_path):
    cache = str(tmp_path / "cache.sqlite")
    cfg, rows, inner = _run(tmp_path, "r1", cache)
    for c, rs in rows.items():
        assert sorted(rs) == sorted(IDS), c
    # the scripted SQL is right, so every non-naive condition answers everything correctly
    for c in ("none", "exact", "prepmem", "prepmem_noconflict"):
        bad = {i: (r["predicted"], r["gold"], r["error"]) for i, r in rows[c].items()
               if not r["correct"]}
        assert not bad, (c, bad)
    none, ex, pm = rows["none"], rows["exact"], rows["prepmem"]
    # quoted original column name was mapped to its SQL name
    assert '"lives_lost"' in none["nu-2877"]["sql"]

    def acts(r):
        return [(d["op"]["op_type"], d["action"], d["match_kind"]) for d in r["decisions"]]

    assert acts(pm["nu-2759"])[0] == ("normalize", "reuse", "exact")
    assert acts(pm["nu-2759"])[1] == ("derive", "build", None)
    assert acts(pm["nu-2970"]) == [("normalize", "reuse", "exact")]
    assert acts(pm["nu-1688"]) == [("normalize", "reuse", "semantic")]
    assert acts(ex["nu-1688"]) == [("normalize", "build", None)]
    # different derive on the same column (margin vs first number) is NOT reused
    assert acts(pm["nu-15"]) == [("derive", "build", None)]
    # reused steps cost 0 programmer calls
    for r in pm.values():
        for s in r["steps"]:
            if s["reused"]:
                assert s["n_llm_calls"] == 0
    # call accounting: planner identical across conditions; memory never costs more
    for i in IDS:
        for c in ("none", "exact", "prepmem", "prepmem_noconflict"):
            assert rows[c][i]["llm_calls_by_role"]["planner"] == 1
            assert rows[c][i]["llm_calls"] == sum(rows[c][i]["llm_calls_by_role"].values())
        assert pm[i]["llm_calls"] <= none[i]["llm_calls"]
        assert ex[i]["llm_calls"] <= none[i]["llm_calls"]
    prog = {c: sum(r["llm_calls_by_role"].get("programmer", 0) for r in rows[c].values())
            for c in rows}
    assert prog["prepmem"] < prog["exact"] < prog["none"]
    # naive: second question on T1 analyzes the first question's (filtered) table
    nv = rows["naive"]
    assert nv["nu-2759"]["decisions"][0]["action"] == "naive_reuse"
    assert not nv["nu-2759"]["correct"]
    assert "planner" not in nv["nu-2759"]["llm_calls_by_role"]
    assert nv["nu-2759"]["llm_calls_by_role"] == {"analyzer": 2}  # SQL error + one retry
    assert nv["nu-2970"]["correct"]  # T2's first prepared table still has Ship/Lives lost

    # analysis on real logs
    from prepmem.analysis import analyze
    out = analyze(cfg.run_dir)
    assert out["paired"]["prepmem"]["n_paired"] == 8
    assert out["paired"]["prepmem"]["harm"] == 0
    assert out["metrics"]["prepmem"]["reused_ops"] == 3

    # re-run with the same disk cache: no new inner calls, identical LOGICAL call counts
    n_inner = len(inner.calls)
    assert n_inner > 0
    _, rows2, inner2 = _run(tmp_path, "r2", cache)
    assert len(inner2.calls) == 0
    for c in rows:
        for i in IDS:
            assert rows2[c][i]["llm_calls"] == rows[c][i]["llm_calls"], (c, i)
            assert rows2[c][i]["predicted"] == rows[c][i]["predicted"]
