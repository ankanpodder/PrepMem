"""Task-aware agents: qa prompts are byte-identical to the pre-SPEC2 code (snapshot below,
generated from the code BEFORE task support was added), and task="verify" (TabFact) works."""
import hashlib
import json
import sqlite3

import pandas as pd
import pytest

from prepmem.agents import Analyzer, Planner, prompts
from prepmem.llm import CallTracker, MockLLM
from prepmem.tableio import schema_text, to_sqlite

# ---------------------------------------------------------------- qa snapshot (pre-SPEC2)

QA_SNAPSHOT_SHA256 = "462cb95de177f4871b30f819d900c242a2de3b6e94a41ba46b8f65c5b9e05eeb"
QA_SNAPSHOT = '{\n "agent_calls": [\n  [\n   "planner",\n   [\n    {\n     "content": "You are a data-preparation planner for table question answering. Before a question is answered with SQL over a table, the table may need preparation. Plan it with Chain-of-Clauses:\\n1. Write an SQL-like analysis sketch that would answer the question over the table. In the sketch you may use f(...) for a value that must first be derived from existing columns.\\n2. Turn the clauses of the sketch into logical operations:\\n   - \\"derive\\": create a NEW column from existing column(s) (e.g. extract the country code from \\"Alejandro Valverde (ESP)\\"). output_column = a new short name.\\n   - \\"normalize\\": convert ONE column\'s format/type in place (e.g. \\"1-1/8\\" -> 1.125, mixed date formats -> one format, \\"\\\\\\"2*\\\\\\"\\" -> 2). output_column = its source column.\\n   - \\"filter\\": keep only the columns the final SQL needs. Exactly one filter, always LAST. keep_columns must include every column the final SQL uses, including derived ones.\\nRules:\\n- Only plan derive/normalize when the column\'s values actually need it to answer THIS question (e.g. numbers stored with symbols/notes that must be compared or summed, dates in mixed formats that must be compared, information packed inside a cell). Clean columns need no operation.\\n- source_columns must be exact column names from the table (or a column derived by an earlier operation).\\n- intent is a short description of the transformation, e.g. \\"format date as %Y-%m-%d\\", \\"extract number\\", \\"extract country code in parentheses\\".\\nReply with ONLY a JSON object:\\n{\\"sketch\\": \\"...\\", \\"operations\\": [{\\"op_type\\": \\"...\\", \\"source_columns\\": [\\"...\\"], \\"intent\\": \\"...\\", \\"output_column\\": \\"...\\" or null, \\"keep_columns\\": [\\"...\\"]}]}",\n     "role": "system"\n    },\n    {\n     "content": "Example 1\\nColumns (with sample values):\\n- \\"Date\\": [\\"02-11\\", \\"02-25\\", \\"03-04\\", \\"Feb 18\\"]\\n- \\"Cyclist\\": [\\"Alejandro Valverde (ESP)\\", \\"Paolo Bettini (ITA)\\", \\"Davide Rebellin (ITA)\\"]\\n- \\"Medal\\": [\\"1\\", \\"\\\\\\"2*\\\\\\"\\", \\"3\\"]\\nQuestion: which country won the most medals in February?\\nAnswer:\\n{\\"sketch\\": \\"SELECT f(Cyclist) AS Country, SUM(Medal) FROM t WHERE Date LIKE \'%-02-%\' GROUP BY Country ORDER BY SUM(Medal) DESC LIMIT 1\\",\\n \\"operations\\": [\\n  {\\"op_type\\": \\"derive\\", \\"source_columns\\": [\\"Cyclist\\"], \\"intent\\": \\"extract country code in parentheses\\", \\"output_column\\": \\"Country\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"normalize\\", \\"source_columns\\": [\\"Medal\\"], \\"intent\\": \\"extract number\\", \\"output_column\\": \\"Medal\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"normalize\\", \\"source_columns\\": [\\"Date\\"], \\"intent\\": \\"format date as %Y-%m-%d\\", \\"output_column\\": \\"Date\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"filter\\", \\"source_columns\\": [], \\"intent\\": \\"keep columns needed by the query\\", \\"output_column\\": null, \\"keep_columns\\": [\\"Country\\", \\"Medal\\", \\"Date\\"]}]}\\n\\nExample 2\\nColumns (with sample values):\\n- \\"Year\\": [\\"2004\\", \\"2005\\", \\"2006\\"]\\n- \\"Team\\": [\\"Lions\\", \\"Tigers\\", \\"Bears\\"]\\n- \\"Coach\\": [\\"Smith\\", \\"Jones\\", \\"Brown\\"]\\n- \\"Stadium\\": [\\"Arena A\\", \\"Field B\\"]\\nQuestion: who was the coach of the Tigers?\\nAnswer:\\n{\\"sketch\\": \\"SELECT Coach FROM t WHERE Team = \'Tigers\'\\",\\n \\"operations\\": [\\n  {\\"op_type\\": \\"filter\\", \\"source_columns\\": [], \\"intent\\": \\"keep columns needed by the query\\", \\"output_column\\": null, \\"keep_columns\\": [\\"Team\\", \\"Coach\\"]}]}\\n\\nNow the real task.\\nThe table has 3 rows.\\nColumns (with up to 5 distinct sample values each):\\n- \\"Year\\": [\\"2004\\", \\"2005\\", \\"2006\\"]\\n- \\"Team\\": [\\"Lions\\", \\"Tigers (II)\\", \\"Bears\\"]\\n- \\"Wins\\": [\\"10\\", \\"7*\\"]\\n- \\"Notes\\": [\\"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx...\\", \\"a b\\", \\"c\\"]\\nQuestion: how many wins did the Tigers have?\\nAnswer:",\n     "role": "user"\n    }\n   ]\n  ],\n  [\n   "analyzer",\n   [\n    {\n     "content": "You are an expert at SQLite. Write ONE SQLite query over table \\"t\\" that answers the question. Use the SQL column names exactly as given (the mapping shows the original names). The query result should contain only the answer value(s) (no extra columns). Text comparisons are case-sensitive; use LOWER() or LIKE when unsure. Numeric-looking columns may be stored as REAL; use CAST(... AS REAL) for TEXT columns that hold numbers.\\nReply with ONLY a JSON object: {\\"sql\\": \\"SELECT ...\\"}",\n     "role": "system"\n    },\n    {\n     "content": "Table \\"t\\" (3 rows).\\nTable t columns (sql_name | original name | type):\\n  year | Year | REAL\\n  team | Team | TEXT\\n  wins | Wins | TEXT\\n  notes | Notes | TEXT\\nFirst 3 rows:\\nyear | team | wins | notes\\n2004 | Lions | 10 | xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx...\\n2005 | Tigers (II) | 7* | a b\\n2006 | Bears |  | c\\nQuestion: how many wins did the Tigers have?",\n     "role": "user"\n    }\n   ]\n  ],\n  [\n   "analyzer",\n   [\n    {\n     "content": "You are an expert at SQLite. Write ONE SQLite query over table \\"t\\" that answers the question. Use the SQL column names exactly as given (the mapping shows the original names). The query result should contain only the answer value(s) (no extra columns). Text comparisons are case-sensitive; use LOWER() or LIKE when unsure. Numeric-looking columns may be stored as REAL; use CAST(... AS REAL) for TEXT columns that hold numbers.\\nReply with ONLY a JSON object: {\\"sql\\": \\"SELECT ...\\"}",\n     "role": "system"\n    },\n    {\n     "content": "Table \\"t\\" (3 rows).\\nTable t columns (sql_name | original name | type):\\n  year | Year | REAL\\n  team | Team | TEXT\\n  wins | Wins | TEXT\\n  notes | Notes | TEXT\\nFirst 3 rows:\\nyear | team | wins | notes\\n2004 | Lions | 10 | xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx...\\n2005 | Tigers (II) | 7* | a b\\n2006 | Bears |  | c\\nQuestion: how many wins did the Tigers have?",\n     "role": "user"\n    },\n    {\n     "content": "not sql at all",\n     "role": "assistant"\n    },\n    {\n     "content": "Running that query failed with this error:\\nValueError: no SQL found; reply with a JSON object {\\"sql\\": \\"SELECT ...\\"}\\nWrite a corrected query. Reply with ONLY {\\"sql\\": \\"...\\"}.",\n     "role": "user"\n    }\n   ]\n  ]\n ],\n "analyzer": [\n  {\n   "content": "You are an expert at SQLite. Write ONE SQLite query over table \\"t\\" that answers the question. Use the SQL column names exactly as given (the mapping shows the original names). The query result should contain only the answer value(s) (no extra columns). Text comparisons are case-sensitive; use LOWER() or LIKE when unsure. Numeric-looking columns may be stored as REAL; use CAST(... AS REAL) for TEXT columns that hold numbers.\\nReply with ONLY a JSON object: {\\"sql\\": \\"SELECT ...\\"}",\n   "role": "system"\n  },\n  {\n   "content": "Table \\"t\\" (3 rows).\\nTable t columns (sql_name | original name | type):\\n  year | Year | REAL\\n  team | Team | TEXT\\n  wins | Wins | TEXT\\n  notes | Notes | TEXT\\nFirst 3 rows:\\nyear | team | wins | notes\\n2004 | Lions | 10 | xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx...\\n2005 | Tigers (II) | 7* | a b\\n2006 | Bears |  | c\\nQuestion: how many wins did the Tigers have?",\n   "role": "user"\n  }\n ],\n "analyzer_fix": "Running that query failed with this error:\\nOperationalError: no such column: x\\nWrite a corrected query. Reply with ONLY {\\"sql\\": \\"...\\"}.",\n "planner": [\n  {\n   "content": "You are a data-preparation planner for table question answering. Before a question is answered with SQL over a table, the table may need preparation. Plan it with Chain-of-Clauses:\\n1. Write an SQL-like analysis sketch that would answer the question over the table. In the sketch you may use f(...) for a value that must first be derived from existing columns.\\n2. Turn the clauses of the sketch into logical operations:\\n   - \\"derive\\": create a NEW column from existing column(s) (e.g. extract the country code from \\"Alejandro Valverde (ESP)\\"). output_column = a new short name.\\n   - \\"normalize\\": convert ONE column\'s format/type in place (e.g. \\"1-1/8\\" -> 1.125, mixed date formats -> one format, \\"\\\\\\"2*\\\\\\"\\" -> 2). output_column = its source column.\\n   - \\"filter\\": keep only the columns the final SQL needs. Exactly one filter, always LAST. keep_columns must include every column the final SQL uses, including derived ones.\\nRules:\\n- Only plan derive/normalize when the column\'s values actually need it to answer THIS question (e.g. numbers stored with symbols/notes that must be compared or summed, dates in mixed formats that must be compared, information packed inside a cell). Clean columns need no operation.\\n- source_columns must be exact column names from the table (or a column derived by an earlier operation).\\n- intent is a short description of the transformation, e.g. \\"format date as %Y-%m-%d\\", \\"extract number\\", \\"extract country code in parentheses\\".\\nReply with ONLY a JSON object:\\n{\\"sketch\\": \\"...\\", \\"operations\\": [{\\"op_type\\": \\"...\\", \\"source_columns\\": [\\"...\\"], \\"intent\\": \\"...\\", \\"output_column\\": \\"...\\" or null, \\"keep_columns\\": [\\"...\\"]}]}",\n   "role": "system"\n  },\n  {\n   "content": "Example 1\\nColumns (with sample values):\\n- \\"Date\\": [\\"02-11\\", \\"02-25\\", \\"03-04\\", \\"Feb 18\\"]\\n- \\"Cyclist\\": [\\"Alejandro Valverde (ESP)\\", \\"Paolo Bettini (ITA)\\", \\"Davide Rebellin (ITA)\\"]\\n- \\"Medal\\": [\\"1\\", \\"\\\\\\"2*\\\\\\"\\", \\"3\\"]\\nQuestion: which country won the most medals in February?\\nAnswer:\\n{\\"sketch\\": \\"SELECT f(Cyclist) AS Country, SUM(Medal) FROM t WHERE Date LIKE \'%-02-%\' GROUP BY Country ORDER BY SUM(Medal) DESC LIMIT 1\\",\\n \\"operations\\": [\\n  {\\"op_type\\": \\"derive\\", \\"source_columns\\": [\\"Cyclist\\"], \\"intent\\": \\"extract country code in parentheses\\", \\"output_column\\": \\"Country\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"normalize\\", \\"source_columns\\": [\\"Medal\\"], \\"intent\\": \\"extract number\\", \\"output_column\\": \\"Medal\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"normalize\\", \\"source_columns\\": [\\"Date\\"], \\"intent\\": \\"format date as %Y-%m-%d\\", \\"output_column\\": \\"Date\\", \\"keep_columns\\": []},\\n  {\\"op_type\\": \\"filter\\", \\"source_columns\\": [], \\"intent\\": \\"keep columns needed by the query\\", \\"output_column\\": null, \\"keep_columns\\": [\\"Country\\", \\"Medal\\", \\"Date\\"]}]}\\n\\nExample 2\\nColumns (with sample values):\\n- \\"Year\\": [\\"2004\\", \\"2005\\", \\"2006\\"]\\n- \\"Team\\": [\\"Lions\\", \\"Tigers\\", \\"Bears\\"]\\n- \\"Coach\\": [\\"Smith\\", \\"Jones\\", \\"Brown\\"]\\n- \\"Stadium\\": [\\"Arena A\\", \\"Field B\\"]\\nQuestion: who was the coach of the Tigers?\\nAnswer:\\n{\\"sketch\\": \\"SELECT Coach FROM t WHERE Team = \'Tigers\'\\",\\n \\"operations\\": [\\n  {\\"op_type\\": \\"filter\\", \\"source_columns\\": [], \\"intent\\": \\"keep columns needed by the query\\", \\"output_column\\": null, \\"keep_columns\\": [\\"Team\\", \\"Coach\\"]}]}\\n\\nNow the real task.\\nThe table has 3 rows.\\nColumns (with up to 5 distinct sample values each):\\n- \\"Year\\": [\\"2004\\", \\"2005\\", \\"2006\\"]\\n- \\"Team\\": [\\"Lions\\", \\"Tigers (II)\\", \\"Bears\\"]\\n- \\"Wins\\": [\\"10\\", \\"7*\\"]\\n- \\"Notes\\": [\\"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx...\\", \\"a b\\", \\"c\\"]\\nQuestion: how many wins did the Tigers have?\\nAnswer:",\n   "role": "user"\n  }\n ]\n}'


def _snap_df():
    return pd.DataFrame({"Year": ["2004", "2005", "2006"], "Team": ["Lions", "Tigers (II)", "Bears"],
                         "Wins": ["10", "7*", ""], "Notes": ["x" * 80, "a\nb", "c"]})


def _generate_qa(**task_kw):
    """Same generation as used to produce QA_SNAPSHOT (task_kw empty = legacy call style)."""
    df = _snap_df()
    q = "how many wins did the Tigers have?"
    out = {}
    out["planner"] = prompts.planner_messages(q, df, **task_kw)
    conn = sqlite3.connect(":memory:")
    m = to_sqlite(df, conn, "t")
    out["analyzer"] = prompts.analyzer_messages(q, schema_text(df, m, n_rows=3), len(df), **task_kw)
    out["analyzer_fix"] = prompts.ANALYZER_FIX.format(error="OperationalError: no such column: x")

    def resp(msgs, role):
        if role == "planner":
            return '{"sketch": "s", "operations": []}'
        n_user = len([x for x in msgs if x["role"] == "user"])
        return "not sql at all" if n_user == 1 else '{"sql": "SELECT team FROM t"}'
    llm = MockLLM(resp)
    Planner(llm, CallTracker(), **task_kw).plan(q, df)
    Analyzer(llm, CallTracker(), **task_kw).answer(q, df)
    out["agent_calls"] = [[r, msgs] for r, msgs in llm.calls]
    return json.dumps(out, sort_keys=True, ensure_ascii=False, indent=1)


def test_snapshot_constant_intact():
    assert hashlib.sha256(QA_SNAPSHOT.encode()).hexdigest() == QA_SNAPSHOT_SHA256


@pytest.mark.parametrize("task_kw", [{}, {"task": "qa"}])
def test_qa_prompts_byte_identical(task_kw):
    assert _generate_qa(**task_kw) == QA_SNAPSHOT


# ------------------------------------------------------------------- task="verify"

def sports_df():
    return pd.DataFrame({
        "Team": ["Lions", "Tigers", "Bears", "Eagles"],
        "Wins": ["10", "7", "3", "7"],
        "Losses": ["2", "5", "9", "5"],
        "Coach": ["Smith", "Jones", "Brown", "Lee"],
    })


def scripted_sql(*sqls, planner_reply='{"sketch": "s", "operations": []}'):
    """MockLLM: analyzer returns the given SQL replies in turn (last repeats)."""
    q = list(sqls)

    def responder(messages, role):
        if role == "planner":
            return planner_reply
        r = q.pop(0) if len(q) > 1 else q[0]
        return r if r.startswith("{") or not r.upper().startswith(("SELECT", "WITH")) \
            else json.dumps({"sql": r})
    return MockLLM(responder)


def verify(sql_or_sqls, df=None, statement="the tigers won 7 games"):
    sqls = sql_or_sqls if isinstance(sql_or_sqls, (list, tuple)) else [sql_or_sqls]
    llm = scripted_sql(*sqls)
    tr = CallTracker()
    an = Analyzer(llm, tr, task="verify")
    return an.answer(statement, sports_df() if df is None else df), an, llm, tr


def test_verify_true_and_false_statements():
    true_sql = ("SELECT CASE WHEN (SELECT CAST(wins AS REAL) FROM t WHERE team = 'Tigers') = 7 "
                "THEN 1 ELSE 0 END")
    assert verify(true_sql)[0] == ["true"]
    false_sql = ("SELECT CASE WHEN (SELECT CAST(wins AS REAL) FROM t WHERE team = 'Bears') > "
                 "(SELECT CAST(wins AS REAL) FROM t WHERE team = 'Lions') THEN 1 ELSE 0 END")
    assert verify(false_sql, statement="the bears won more games than the lions")[0] == ["false"]
    # a COUNT-style check: two teams have 7 wins -> true; three -> false
    assert verify("SELECT COUNT(*) = 2 FROM t WHERE wins = 7")[0] == ["true"]
    assert verify("SELECT COUNT(*) = 3 FROM t WHERE wins = 7")[0] == ["false"]


@pytest.mark.parametrize("sql,expected", [
    ("SELECT coach FROM t WHERE team = 'Nobody'", ["false"]),  # no rows
    ("SELECT NULL", ["false"]),
    ("SELECT 0", ["false"]),
    ("SELECT 0.0", ["false"]),
    ("SELECT '0'", ["false"]),
    ("SELECT '1'", ["true"]),
    ("SELECT 1", ["true"]),
    ("SELECT 2.5", ["true"]),
    ("SELECT 'TRUE'", ["true"]),
    ("SELECT 'yes'", ["true"]),
    ("SELECT 'no'", ["false"]),
    ("SELECT 'Smith'", ["false"]),  # anything else
    ("SELECT ''", ["false"]),
    ("SELECT 1, 0", ["true"]),  # only the first cell counts
    ("SELECT 0 UNION ALL SELECT 1", ["false"]),  # only the first row counts
])
def test_verify_result_mapping(sql, expected):
    assert verify(sql)[0] == expected


def test_verify_sql_error_then_success():
    out, an, llm, tr = verify(["SELECT nope FROM t", "SELECT CASE WHEN 1 THEN 1 ELSE 0 END"])
    assert out == ["true"]
    assert an.last_error is None and "CASE WHEN" in an.last_sql
    assert [r.role for r in tr.records] == ["analyzer", "analyzer"]
    assert "no such column" in llm.calls[1][1][-1]["content"]


def test_verify_all_attempts_fail_returns_empty():
    out, an, _, tr = verify(["SELECT nope FROM t", "SELECT still_nope FROM t"])
    assert out == [] and an.last_error and len(tr.records) == 2
    out, an, _, _ = verify("I cannot answer")  # no SQL at all
    assert out == []


def test_verify_analyzer_prompt():
    _, _, llm, _ = verify("SELECT 1", statement="the lions had 10 wins")
    role, msgs = llm.calls[0]
    assert role == "analyzer"
    assert "STATEMENT" in msgs[0]["content"] and "1 if the statement is" in msgs[0]["content"]
    assert "CASE WHEN" in msgs[0]["content"]
    assert msgs[1]["content"].endswith("Statement: the lions had 10 wins")
    assert "Question:" not in msgs[1]["content"]


def test_verify_planner_prompt_and_plan():
    reply = json.dumps({"sketch": "SELECT CASE WHEN ... THEN 1 ELSE 0 END", "operations": [
        {"op_type": "normalize", "source_columns": ["Wins"], "intent": "extract number"},
        {"op_type": "filter", "keep_columns": ["Team", "Wins"]}]})
    llm = MockLLM(lambda m, r: reply)
    p = Planner(llm, CallTracker(), task="verify")
    ops = p.plan("the tigers won 7 games", sports_df())
    assert [o.op_type for o in ops] == ["normalize", "filter"]
    assert p.last_sketch.startswith("SELECT CASE WHEN")
    sys_msg, user = llm.calls[0][1][0]["content"], llm.calls[0][1][1]["content"]
    qa = prompts.planner_messages("the tigers won 7 games", sports_df())
    assert sys_msg.startswith(qa[0]["content"]) and "STATEMENT" in sys_msg[len(qa[0]["content"]):]
    assert "ELSE 0 END" in sys_msg
    assert user.endswith("Statement: the tigers won 7 games\nAnswer:")
    assert "Example 3 (statement verification)" in user and "Example 1" in user
    assert "Question: the tigers" not in user


def test_verify_planner_prompt_is_deterministic():
    a = prompts.planner_messages("s", sports_df(), task="verify")
    b = prompts.planner_messages("s", sports_df(), task="verify")
    assert a == b


def test_unknown_task_rejected():
    with pytest.raises(ValueError):
        Planner(MockLLM(lambda m, r: "{}"), CallTracker(), task="bogus")
    with pytest.raises(ValueError):
        Analyzer(MockLLM(lambda m, r: "{}"), CallTracker(), task="bogus")


def test_qa_still_returns_raw_values():
    llm = scripted_sql("SELECT COUNT(*) FROM t WHERE wins = 7")
    assert Analyzer(llm, CallTracker()).answer("how many teams won 7?", sports_df()) == ["2"]
