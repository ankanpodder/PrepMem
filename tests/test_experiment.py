import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from prepmem.config import Config
from prepmem.conflicts import (CSV_COLUMNS, base_form, build_candidates, has_qualifier,
                               load_conflict_set, qualifier_groups, write_candidates_csv)
from prepmem.embed import HashingEmbedder
from prepmem.experiment import done_ids, jsonl_path, mock_responder, run_experiment
from prepmem.llm import CallTracker, LLMReply, MockLLM
from prepmem.types import Example, Op, Step

# ----------------------------------------------------------------------------- fakes

TABLES = {
    "csv/a.csv": pd.DataFrame({"Surface": ["hard", "hard (i)", "clay"],
                               "Year": ["1990", "1991", "1992"]}, dtype=object),
    "csv/b.csv": pd.DataFrame({"Surface": ["grass", "grass (i)", "clay"],
                               "Year": ["2000", "2001", "2002"]}, dtype=object),
}


class Comp:
    """Fake components sharing one tracker: every question normalizes Surface."""

    def __init__(self, tracker, fail_on=None):
        self.tracker = tracker
        self.fail_on = fail_on
        outer = self

        class P:
            def plan(self, q, df):
                outer.tracker.add("planner", LLMReply(""))
                if outer.fail_on and outer.fail_on in q:
                    raise RuntimeError("planner died")
                return [Op("normalize", ["Surface"], "normalize surface", "Surface"),
                        Op("filter", [], "keep", None, ["Surface", "Year"])]

        class E:
            n = 0

            def run(self, op, df, feedback=None):
                E.n += 1
                outer.tracker.add("programmer", LLMReply(""))
                vals = [v.split(" (")[0] for v in df["Surface"]]
                return Step(op, "clean_string", {}, vals, dict(zip(df["Surface"], vals)),
                            "x", True, None, 1)

        class A:
            last_sql = None
            last_error = None

            def answer(self, q, df):
                outer.tracker.add("analyzer", LLMReply(""))
                return [str(len(df))]

        self.planner, self.executor, self.analyzer = P(), E(), A()


def sample():
    out = []
    for t in TABLES:
        for i in range(3):
            out.append(Example(id=f"{t[-5]}{i}", question=f"q{i} about {t}", table_id=t,
                               answers=["3"]))
    return out


def cfg_for(tmp_path, **kw):
    base = dict(results_dir=str(tmp_path), run_name="r", backend="mock",
                embed_backend="hashing", conditions=["none", "naive", "exact", "prepmem"],
                order_seeds=[0])
    base.update(kw)
    return Config(**base)


def run(tmp_path, comp=None, smp=None, **kw):
    cfg = cfg_for(tmp_path, **kw)
    tr = CallTracker()
    comp = comp or Comp(tr)
    comp.tracker = tr
    judge = MockLLM(mock_responder)
    res = run_experiment(cfg, sample=smp or sample(), llm=judge, embedder=HashingEmbedder(),
                         components=comp, table_loader=lambda t: TABLES[t].copy(),
                         check=lambda p, g, ex: p == g)
    return cfg, res, comp


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ----------------------------------------------------------------------------- tests

def test_outputs_and_meta(tmp_path):
    cfg, res, _ = run(tmp_path)
    for c in cfg.conditions:
        rows = read(jsonl_path(cfg.run_dir, c, 0))
        assert len(rows) == 6 and all(r["correct"] for r in rows)
        assert [r["position"] for r in rows] == [0, 1, 2, 0, 1, 2]
    meta = json.load(open(os.path.join(cfg.run_dir, "sample.json")))
    assert meta["tables"]["csv/a.csv"] == ["a0", "a1", "a2"]
    assert json.load(open(os.path.join(cfg.run_dir, "run_config.json")))["run_name"] == "r"


def test_memory_reset_per_table(tmp_path):
    cfg, _, _ = run(tmp_path)
    rows = read(jsonl_path(cfg.run_dir, "exact", 0))
    # first question of each table builds, later ones reuse -> memory is per table
    acts = [[d["action"] for d in r["decisions"]] for r in rows]
    assert acts == [["build"], ["reuse"], ["reuse"], ["build"], ["reuse"], ["reuse"]]
    assert rows[1]["decisions"][0]["record_question_id"] == "a0"
    assert rows[4]["decisions"][0]["record_question_id"] == "b0"
    naive = read(jsonl_path(cfg.run_dir, "naive", 0))
    assert [bool(r["decisions"]) for r in naive] == [False, True, True, False, True, True]


def test_resumable_and_replay(tmp_path):
    cfg, _, comp = run(tmp_path, conditions=["exact"])
    path = jsonl_path(cfg.run_dir, "exact", 0)
    lines = open(path).read().splitlines()
    # drop the last question of table b and all of nothing else -> partial table
    with open(path, "w") as f:
        f.write("\n".join(lines[:5]) + "\n")
    cfg2, res2, comp2 = run(tmp_path, conditions=["exact"])
    rows = read(path)
    assert [r["example_id"] for r in rows] == ["a0", "a1", "a2", "b0", "b1", "b2"]
    assert res2 == {"exact__order0.jsonl": 1}
    # the replayed table rebuilt memory, so b2 still reuses b0's record
    assert rows[-1]["decisions"][0]["action"] == "reuse"
    assert done_ids(path) == {"a0", "a1", "a2", "b0", "b1", "b2"}
    # nothing left to do -> nothing written
    _, res3, _ = run(tmp_path, conditions=["exact"])
    assert res3 == {"exact__order0.jsonl": 0}


def test_order_seeds_and_errors(tmp_path):
    tr = CallTracker()
    comp = Comp(tr, fail_on="q1")
    cfg, _, _ = run(tmp_path, comp=comp, conditions=["none"], order_seeds=[0, 3])
    r0 = read(jsonl_path(cfg.run_dir, "none", 0))
    r3 = read(jsonl_path(cfg.run_dir, "none", 3))
    assert sorted(r["example_id"] for r in r0) == sorted(r["example_id"] for r in r3)
    assert all(r["order_seed"] == 3 for r in r3)
    bad = [r for r in r0 if r["question"].startswith("q1")]
    assert bad and all((not r["correct"]) and "planner died" in r["error"] for r in bad)


def test_mock_responder_shapes():
    assert json.loads(mock_responder([{"content": "x"}], "memory_judge"))["needs_distinction"] is False
    assert "sql" in json.loads(mock_responder([{"content": "x"}], "analyzer"))


# ----------------------------------------------------------------------------- conflicts

def test_qualifier_groups():
    assert base_form("Hard (i)") == "hard" and base_form("2*") == "2"
    assert has_qualifier("won (pen.)") and has_qualifier("1st*") and not has_qualifier("won")
    g = qualifier_groups(["hard", "hard (i)", "clay", "clay", "won", "won (pen.)", "x"])
    assert ["hard", "hard (i)"] in g and ["won", "won (pen.)"] in g and len(g) == 2


def test_build_and_load_conflicts(tmp_path):
    exs = [Example("e1", "how many matches on hard surface?", "csv/a.csv", ["2"]),
           Example("e2", "what year?", "csv/a.csv", ["1990"]),
           Example("e3", "anything", "csv/c.csv", ["x"])]
    tables = dict(TABLES)
    tables["csv/c.csv"] = pd.DataFrame({"A": ["x", "y"]}, dtype=object)
    rows = build_candidates(exs, lambda t: tables[t])
    assert len(rows) == 1
    r = rows[0]
    assert r["column"] == "Surface" and r["merged_values"] == "hard | hard (i)"
    assert r["base_question_id"] == "e1" and "hard (i)" in r["new_question_template"]
    p = tmp_path / "c.csv"
    write_candidates_csv(rows, str(p))
    import csv
    with open(p) as f:
        got = list(csv.DictReader(f))
    assert list(got[0].keys()) == CSV_COLUMNS
    got[0]["keep(y/n)"] = "y"
    got[0]["gold"] = "1"
    got.append(dict(got[0], **{"keep(y/n)": "n"}))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(got)
    loaded = load_conflict_set(str(p), exs)
    assert [e.id for e in loaded] == ["e1", "conflict-0"]
    assert loaded[1].answers == ["1"] and loaded[1].table_id == "csv/a.csv"


# ----------------------------------------------------------------------------- integration

def _have_real_agents():
    try:
        import prepmem.agents.analyzer  # noqa: F401
        import prepmem.agents.executor  # noqa: F401
        import prepmem.agents.planner  # noqa: F401
        import prepmem.agents.programmer  # noqa: F401
        import prepmem.functions  # noqa: F401
        return True
    except Exception:
        return False


def scripted_llm():
    """MockLLM scripted for the real agents on the tiny Surface/Year table."""

    def responder(messages, role):
        text = "\n".join(m.get("content", "") for m in messages)
        q = text[text.rfind("Question:"):] if "Question:" in text else ""
        if role == "planner":
            if "indoor" in q or "hard (i)" in q or "on hard" in q:
                ops = [{"op_type": "normalize", "source_columns": ["Surface"],
                        "intent": "normalize surface names", "output_column": "Surface"},
                       {"op_type": "filter", "keep_columns": ["Surface"]}]
            else:
                ops = [{"op_type": "filter", "keep_columns": ["Year"]}]
            return json.dumps({"sketch": "", "operations": ops})
        if role in ("programmer", "executor_fix"):
            if "Note:" in text:  # conflict hint -> keep raw values distinct
                return json.dumps({"function": "clean_string",
                                   "args": {"column": "Surface", "mapping": {}}})
            return json.dumps({"function": "clean_string",
                               "args": {"column": "Surface", "mapping": {"hard (i)": "hard"}}})
        if role == "memory_judge":
            needs = "indoor" in text
            return json.dumps({"needs_distinction": needs, "same_operation": True, "reason": ""})
        if role == "analyzer":
            if "indoor" in q or "hard (i)" in q:
                return json.dumps({"sql": "SELECT COUNT(*) FROM t WHERE surface = 'hard (i)'"})
            if "on hard" in q:
                return json.dumps({"sql": "SELECT COUNT(*) FROM t WHERE surface = 'hard'"})
            if "latest year" in q:
                return json.dumps({"sql": "SELECT MAX(year) FROM t"})
            return json.dumps({"sql": "SELECT 1"})
        return "{}"

    return MockLLM(responder)


@pytest.mark.skipif(not _have_real_agents(), reason="contributor B modules not available")
def test_integration_real_agents_mockllm(tmp_path):
    df = pd.DataFrame({"Player": ["a", "b", "c", "d"],
                       "Surface": ["hard", "hard (i)", "clay", "hard (i)"],
                       "Year": ["1990", "1991", "1992", "1993"]}, dtype=object)
    smp = [Example("q0", "How many matches on hard courts?", "csv/x.csv", ["3"]),
           Example("q1", "How many indoor courts are there?", "csv/x.csv", ["2"]),
           Example("q2", "What is the latest year?", "csv/x.csv", ["1993"]),
           Example("q3", "How many matches on hard courts again?", "csv/x.csv", ["3"])]
    cfg = cfg_for(tmp_path, conditions=["none", "naive", "exact", "prepmem",
                                        "prepmem_noconflict"])
    from prepmem.evaluator import check
    run_experiment(cfg, sample=smp, llm=scripted_llm(), embedder=HashingEmbedder(),
                   table_loader=lambda t: df.copy(), check=lambda p, g, ex: check(p, g))
    res = {c: {r["example_id"]: r for r in read(jsonl_path(cfg.run_dir, c, 0))}
           for c in cfg.conditions}
    # none: q1 rebuilt with the merging mapping -> 0 'hard (i)' rows -> wrong
    assert res["none"]["q0"]["correct"] and not res["none"]["q1"]["correct"]
    assert res["none"]["q2"]["correct"]
    # exact: q1 reuses q0's merged step -> wrong; q3 reuses -> right, no programmer call
    assert res["exact"]["q1"]["decisions"][0]["action"] == "reuse"
    assert res["exact"]["q3"]["llm_calls_by_role"].get("programmer", 0) == 0
    assert res["exact"]["q3"]["correct"]
    # prepmem: judge flags q1 -> conflict_rebuild with hint -> correct
    d = res["prepmem"]["q1"]["decisions"][0]
    assert d["action"] == "conflict_rebuild" and "rule_b" in d["reason"]
    assert res["prepmem"]["q1"]["correct"]
    assert res["prepmem"]["q1"]["llm_calls_by_role"]["memory_judge"] == 1
    # noconflict ablation reuses the merge -> wrong
    assert not res["prepmem_noconflict"]["q1"]["correct"]
    # naive: q2 analyzes q0's filtered table (only Surface) -> wrong
    assert res["naive"]["q2"]["decisions"][0]["action"] == "naive_reuse"
    assert not res["naive"]["q2"]["correct"]
    assert res["naive"]["q2"]["llm_calls_by_role"] == {"analyzer": 2}  # SQL error + retry
    # analysis runs on these logs
    from prepmem.analysis import analyze
    out = analyze(cfg.run_dir)
    assert out["paired"]["prepmem"]["n_paired"] == 4
    assert os.path.exists(os.path.join(cfg.run_dir, "report", "summary.md"))
