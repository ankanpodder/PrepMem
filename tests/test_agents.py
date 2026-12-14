import json

import pandas as pd
import pytest

from prepmem.agents import (Analyzer, Executor, Planner, Programmer, ProgrammerError, apply_step,
                            validate_plan)
from prepmem.agents import prompts
from prepmem.agents.analyzer import format_result
from prepmem.agents.programmer import validate_choice
from prepmem.llm import CallTracker, MockLLM
from prepmem.types import Op


def scripted(**by_role):
    """MockLLM returning successive scripted replies per role (last one repeats)."""
    queues = {r: list(v) if isinstance(v, list) else [v] for r, v in by_role.items()}

    def responder(messages, role):
        q = queues[role]
        r = q.pop(0) if len(q) > 1 else q[0]
        return r if isinstance(r, str) else json.dumps(r)
    return MockLLM(responder)


def cyclist_df():
    return pd.DataFrame({
        "Date": ["02-11", "02-18", "Feb 25", "03-04", "03-11", "02-26"],
        "Cyclist": ["Alejandro Valverde (ESP)", "Paolo Bettini (ITA)", "Davide Rebellin (ITA)",
                    "Oscar Freire (ESP)", "Samuel Sanchez (ESP)", "Damiano Cunego (ITA)"],
        "Medal": ["1", '"2*"', "3", "5", "4", "1*"],
        "Team": ["A", "B", "C", "D", "E", "F"],
    })


# ----------------------------------------------------------------------- prompts

def test_planner_prompt_shows_samples_and_truncates():
    df = pd.DataFrame({"a": [str(i) for i in range(10)], "long": ["x" * 100] * 10})
    msgs = prompts.planner_messages("q?", df)
    user = msgs[-1]["content"]
    assert '["0", "1", "2", "3", "4"]' in user
    assert "x" * 61 not in user and "x" * 57 + "..." in user
    assert "Question: q?" in user
    assert "Cyclist" in user  # worked example present
    assert '"sketch"' in msgs[0]["content"]


# ----------------------------------------------------------------------- planner

def test_planner_full_flow_and_sketch():
    df = cyclist_df()
    reply = {"sketch": "SELECT f(Cyclist) AS Country ...", "operations": [
        {"op_type": "derive", "source_columns": ["Cyclist"], "intent": "extract country",
         "output_column": "Country", "keep_columns": []},
        {"op_type": "normalize", "source_columns": ["Medal"], "intent": "extract number",
         "output_column": "whatever"},
        {"op_type": "normalize", "source_columns": ["Country"], "intent": "uppercase",
         "output_column": "Country"},  # derived column as later source: allowed
        {"op_type": "filter", "keep_columns": ["Country", "Medal", "Date", "Ghost"]},
    ]}
    tr = CallTracker()
    p = Planner(scripted(planner=reply), tr)
    ops = p.plan("which country won the most medals in February?", df)
    assert p.last_sketch.startswith("SELECT f(Cyclist)")
    assert [o.op_type for o in ops] == ["derive", "normalize", "normalize", "filter"]
    assert ops[1].output_column == "Medal"
    assert ops[2].source_columns == ["Country"]
    assert ops[-1].keep_columns == ["Country", "Medal", "Date"]
    assert [r.role for r in tr.records] == ["planner"]


def test_validate_plan_drops_unknown_and_moves_filter():
    cols = ["Date", "Medal", "Team"]
    raw = [
        {"op_type": "filter", "keep_columns": ["Team"]},
        {"op_type": "normalize", "source_columns": ["Nope"], "intent": "x"},
        {"op_type": "explode", "source_columns": ["Team"]},
        {"op_type": "normalize", "source_columns": ["medal"], "intent": "extract number"},
        "garbage",
        {"op_type": "filter", "keep_columns": ["Date", "Medal"]},
    ]
    ops = validate_plan(raw, cols)
    assert [o.op_type for o in ops] == ["normalize", "filter"]
    assert ops[0].source_columns == ["Medal"] and ops[0].output_column == "Medal"
    assert ops[-1].keep_columns == ["Date", "Medal"]


def test_validate_plan_adds_missing_filter():
    ops = validate_plan([{"op_type": "derive", "source_columns": ["Cyclist"], "intent": "c",
                          "output_column": "Country"},
                         {"op_type": "normalize", "source_columns": ["Medal"], "intent": "n"}],
                        ["Cyclist", "Medal", "Date"])
    assert ops[-1].op_type == "filter"
    assert ops[-1].keep_columns == ["Cyclist", "Country", "Medal"]


def test_validate_plan_empty_keep_means_all():
    ops = validate_plan([{"op_type": "filter", "keep_columns": ["Ghost"]}], ["a", "b"])
    assert len(ops) == 1 and ops[0].keep_columns == ["a", "b"]
    assert validate_plan([], ["a", "b"])[0].keep_columns == ["a", "b"]


def test_validate_plan_derive_source_must_exist_before():
    raw = [{"op_type": "normalize", "source_columns": ["Country"], "intent": "x"},
           {"op_type": "derive", "source_columns": ["Cyclist"], "intent": "c",
            "output_column": "Country"}]
    ops = validate_plan(raw, ["Cyclist"])
    assert [o.op_type for o in ops] == ["derive", "filter"]
    assert "Country" in ops[-1].keep_columns


def test_planner_bad_json_falls_back():
    tr = CallTracker()
    p = Planner(scripted(planner="no json here"), tr)
    ops = p.plan("q", cyclist_df())
    assert len(ops) == 1 and ops[0].op_type == "filter"
    assert len(tr.records) == 2  # chat_json retry counted


# -------------------------------------------------------------------- programmer

def test_programmer_prompt_and_validation():
    df = pd.DataFrame({"Medal": [str(i) for i in range(30)]})
    op = Op("normalize", ["Medal"], "extract number", "Medal")
    llm = scripted(programmer={"function": "to_numerical", "args": {"column": "medal", "bogus": 1}})
    tr = CallTracker()
    fn, args = Programmer(llm, tr).write(op, df)
    assert fn == "to_numerical"
    assert args == {"column": "Medal"}  # bad column repaired, unknown arg dropped
    user = llm.calls[0][1][1]["content"]
    assert '"14"' in user and '"15"' not in user  # up to 15 distinct values
    assert "format_datetime" in llm.calls[0][1][0]["content"]  # POOL_DOC shown
    assert tr.records[0].role == "programmer"


def test_programmer_rejects_bad_functions():
    df = pd.DataFrame({"a": ["1"]})
    norm = Op("normalize", ["a"], "x", "a")
    with pytest.raises(ProgrammerError):
        validate_choice({"function": "filter_columns", "args": {"keep_columns": ["a"]}}, norm, df)
    with pytest.raises(ProgrammerError):
        validate_choice({"function": "rm_rf", "args": {}}, norm, df)
    with pytest.raises(ProgrammerError):
        validate_choice({"function": "extract", "args": "notadict"}, norm, df)
    fn, args = validate_choice({"function": "calculate", "args": {"expression": "col('a')+1"}},
                               Op("derive", ["a"], "x", "b"), df)
    assert args["columns"] == ["a"]


def test_programmer_feedback_uses_executor_fix_role():
    df = pd.DataFrame({"a": ["1"]})
    llm = scripted(executor_fix={"function": "to_numerical", "args": {"column": "a"}})
    tr = CallTracker()
    Programmer(llm, tr).write(Op("normalize", ["a"], "x", "a"), df, feedback="it broke")
    assert tr.records[0].role == "executor_fix"
    assert "it broke" in llm.calls[0][1][-1]["content"]


# ---------------------------------------------------------------------- executor

def test_executor_success_first_try():
    df = cyclist_df()
    tr = CallTracker()
    llm = scripted(programmer={"function": "to_numerical", "args": {"column": "Medal"}})
    step = Executor(Programmer(llm, tr)).run(Op("normalize", ["Medal"], "extract number", "Medal"), df)
    assert step.ok and step.error is None and step.n_llm_calls == 1
    assert step.output_values == ["1", "2", "3", "5", "4", "1"]
    assert step.value_mapping['"2*"'] == "2"
    assert step.code_repr == "to_numerical(df, column='Medal')"


def test_executor_retry_after_exception():
    df = cyclist_df()
    tr = CallTracker()
    llm = scripted(
        programmer={"function": "extract", "args": {"column": "Cyclist", "pattern": "(unclosed"}},
        executor_fix={"function": "extract", "args": {"column": "Cyclist",
                                                      "pattern": r"\(([A-Z]{3})\)"}})
    step = Executor(Programmer(llm, tr), max_retries=1).run(
        Op("derive", ["Cyclist"], "extract country", "Country"), df)
    assert step.ok
    assert step.output_values[:2] == ["ESP", "ITA"]
    assert step.n_llm_calls == 2
    assert [r.role for r in tr.records] == ["programmer", "executor_fix"]
    fix_prompt = llm.calls[1][1][-1]["content"]
    assert "error" in fix_prompt.lower() and "(unclosed" in fix_prompt


def test_executor_empty_diagnosis_then_fail_keeps_originals():
    df = pd.DataFrame({"d": ["a", "b", "c", "2013-01-01"]})
    tr = CallTracker()
    llm = scripted(programmer={"function": "format_datetime", "args": {"column": "d"}},
                   executor_fix={"function": "format_datetime", "args": {"column": "d"}})
    step = Executor(Programmer(llm, tr)).run(Op("normalize", ["d"], "format date", "d"), df)
    assert not step.ok
    assert "75% of outputs are empty" in step.error and "'a'" in step.error
    assert step.output_values == ["a", "b", "c", "2013-01-01"]
    assert step.n_llm_calls == 2
    assert "75% of outputs are empty; values that failed: ['a', 'b', 'c']" in \
        llm.calls[1][1][-1]["content"]


def test_executor_all_invalid_counts_json_retries():
    df = pd.DataFrame({"a": ["x", "y"]})
    tr = CallTracker()
    llm = scripted(programmer="not json", executor_fix="still not json")
    step = Executor(Programmer(llm, tr)).run(Op("derive", ["a"], "x", "b"), df)
    assert not step.ok
    assert step.output_values == ["", ""]
    assert step.n_llm_calls == 4  # 2 attempts x (call + JSON reminder)
    step2 = Executor(Programmer(scripted(programmer="nope", executor_fix="nope"), CallTracker())).run(
        Op("normalize", ["a"], "x", "a"), df)
    assert step2.output_values == ["x", "y"]


def test_executor_unsafe_code_is_retried():
    df = pd.DataFrame({"a": ["x1", "y2"]})
    tr = CallTracker()
    llm = scripted(programmer={"function": "custom_code",
                               "args": {"column": "a", "code": "__import__('os')"}},
                   executor_fix={"function": "custom_code", "args": {"column": "a", "code": "x[-1]"}})
    step = Executor(Programmer(llm, tr)).run(Op("derive", ["a"], "last char", "n"), df)
    assert step.ok and step.output_values == ["1", "2"]
    assert "UnsafeCode" in llm.calls[1][1][-1]["content"]


def test_executor_hint_keeps_programmer_role():
    df = pd.DataFrame({"a": ["1"]})
    tr = CallTracker()
    llm = scripted(programmer={"function": "to_numerical", "args": {"column": "a"}})
    step = Executor(Programmer(llm, tr)).run(Op("normalize", ["a"], "x", "a"), df,
                                             feedback="do not merge values")
    assert step.ok and [r.role for r in tr.records] == ["programmer"]
    assert "do not merge values" in llm.calls[0][1][-1]["content"]


def test_executor_filter_needs_no_llm():
    step = Executor(None).run(Op("filter", [], "keep", None, ["a"]), pd.DataFrame({"a": [1]}))
    assert step.ok and step.function == "filter_columns" and step.n_llm_calls == 0


def test_apply_step_does_not_mutate():
    df = cyclist_df()
    snap = df.copy()
    tr = CallTracker()
    llm = scripted(programmer={"function": "to_numerical", "args": {"column": "Medal"}})
    step = Executor(Programmer(llm, tr)).run(Op("normalize", ["Medal"], "n", "Medal"), df)
    out = apply_step(df, step)
    pd.testing.assert_frame_equal(df, snap)
    assert out["Medal"].tolist() == ["1", "2", "3", "5", "4", "1"]
    fstep = Executor(None).run(Op("filter", [], "k", None, ["Medal"]), out)
    assert list(apply_step(out, fstep).columns) == ["Medal"]


# ---------------------------------------------------------------------- analyzer

def test_format_result():
    assert format_result([[3.0, None], [3.5, "ITA"], [7, 1e20]]) == ["3", "3.5", "ITA", "7", "1e+20"]


def test_end_to_end_cyclist():
    """Plan -> build derive/normalize -> filter -> SQL; ITA wins February."""
    df = cyclist_df()
    plan_reply = {"sketch": "SELECT f(Cyclist) AS Country, SUM(Medal) ...", "operations": [
        {"op_type": "derive", "source_columns": ["Cyclist"], "intent": "extract country code",
         "output_column": "Country"},
        {"op_type": "normalize", "source_columns": ["Medal"], "intent": "extract number"},
        {"op_type": "normalize", "source_columns": ["Date"], "intent": "format date as %Y-%m-%d"},
        {"op_type": "filter", "keep_columns": ["Country", "Medal", "Date"]},
    ]}
    prog_replies = [
        {"function": "extract", "args": {"column": "Cyclist", "pattern": r"\(([A-Z]{3})\)"}},
        {"function": "to_numerical", "args": {"column": "Medal"}},
        {"function": "format_datetime", "args": {"column": "Date"}},
    ]
    sql = ("SELECT country FROM t WHERE date LIKE '%-02-%' GROUP BY country "
           "ORDER BY SUM(medal) DESC LIMIT 1;")
    llm = scripted(planner=plan_reply, programmer=prog_replies,
                   analyzer=["```json\n" + json.dumps({"sql": "SELECT nope FROM t"}) + "\n```",
                             {"sql": sql}])
    tr = CallTracker()
    tr.begin_question()
    ops = Planner(llm, tr).plan("which country won the most medals in February?", df)
    ex = Executor(Programmer(llm, tr))
    work = df.copy()
    for op in ops:
        step = ex.run(op, work)
        assert step.ok, step.error
        work = apply_step(work, step)
    assert list(work.columns) == ["Country", "Medal", "Date"]
    assert work["Date"].tolist()[:3] == ["XXXX-02-11", "XXXX-02-18", "XXXX-02-25"]
    an = Analyzer(llm, tr)
    ans = an.answer("which country won the most medals in February?", work)
    # Feb: ESP 1; ITA 2+3+1 = 6
    assert ans == ["ITA"]
    assert an.last_sql == sql.rstrip(";")
    assert an.last_error is None
    snap = tr.snapshot()
    assert snap["llm_calls_by_role"] == {"planner": 1, "programmer": 3, "analyzer": 2}
    # the retry prompt carried the SQL error
    assert "no such column" in llm.calls[-1][1][-1]["content"]


def test_analyzer_both_fail_returns_empty():
    df = pd.DataFrame({"a": ["1", "2"]})
    an = Analyzer(scripted(analyzer={"sql": "SELECT b FROM t"}), CallTracker())
    assert an.answer("q", df) == []
    assert an.last_sql == "SELECT b FROM t"
    assert "no such column" in an.last_error


def test_analyzer_numeric_and_multi_rows():
    df = pd.DataFrame({"Team Name": ["A", "B", "C"], "Pts": ["1", "2.5", "3"]})
    llm = scripted(analyzer={"sql": "SELECT team_name, pts FROM t WHERE pts > 1 ORDER BY pts"})
    an = Analyzer(llm, CallTracker())
    assert an.answer("q", df) == ["B", "2.5", "C", "3"]
    schema_prompt = llm.calls[0][1][-1]["content"]
    assert "team_name" in schema_prompt and "Team Name" in schema_prompt
