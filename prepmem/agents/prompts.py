"""All prompt templates used by the agents (Planner, Programmer, Executor fix, Analyzer)."""
from __future__ import annotations

import json
from typing import Iterable

import pandas as pd

CELL_MAX = 60


def _trunc(s: str, n: int = CELL_MAX) -> str:
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def distinct_values(df: pd.DataFrame, column: str, k: int, truncate: int = CELL_MAX) -> list[str]:
    """Up to k distinct non-empty cell strings of a column, in order of appearance, truncated."""
    out: list[str] = []
    seen: set[str] = set()
    for v in df[column].tolist():
        s = "" if v is None or (isinstance(v, float) and v != v) else str(v)
        if not s.strip() or s in seen:
            continue
        seen.add(s)
        out.append(_trunc(s, truncate))
        if len(out) >= k:
            break
    return out


def columns_block(df: pd.DataFrame, columns: Iterable[str] | None = None, k: int = 5) -> str:
    cols = list(df.columns) if columns is None else [c for c in columns if c in df.columns]
    lines = []
    for c in cols:
        vals = distinct_values(df, c, k)
        lines.append(f"- {json.dumps(str(c), ensure_ascii=False)}: {json.dumps(vals, ensure_ascii=False)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------- planner

PLANNER_SYSTEM = """\
You are a data-preparation planner for table question answering. Before a question is answered with \
SQL over a table, the table may need preparation. Plan it with Chain-of-Clauses:
1. Write an SQL-like analysis sketch that would answer the question over the table. In the sketch you \
may use f(...) for a value that must first be derived from existing columns.
2. Turn the clauses of the sketch into logical operations:
   - "derive": create a NEW column from existing column(s) (e.g. extract the country code from \
"Alejandro Valverde (ESP)"). output_column = a new short name.
   - "normalize": convert ONE column's format/type in place (e.g. "1-1/8" -> 1.125, mixed date formats \
-> one format, "\\"2*\\"" -> 2). output_column = its source column.
   - "filter": keep only the columns the final SQL needs. Exactly one filter, always LAST. keep_columns \
must include every column the final SQL uses, including derived ones.
Rules:
- Only plan derive/normalize when the column's values actually need it to answer THIS question \
(e.g. numbers stored with symbols/notes that must be compared or summed, dates in mixed formats that \
must be compared, information packed inside a cell). Clean columns need no operation.
- source_columns must be exact column names from the table (or a column derived by an earlier operation).
- intent is a short description of the transformation, e.g. "format date as %Y-%m-%d", \
"extract number", "extract country code in parentheses".
Reply with ONLY a JSON object:
{"sketch": "...", "operations": [{"op_type": "...", "source_columns": ["..."], "intent": "...", \
"output_column": "..." or null, "keep_columns": ["..."]}]}"""

PLANNER_EXAMPLES = """\
Example 1
Columns (with sample values):
- "Date": ["02-11", "02-25", "03-04", "Feb 18"]
- "Cyclist": ["Alejandro Valverde (ESP)", "Paolo Bettini (ITA)", "Davide Rebellin (ITA)"]
- "Medal": ["1", "\\"2*\\"", "3"]
Question: which country won the most medals in February?
Answer:
{"sketch": "SELECT f(Cyclist) AS Country, SUM(Medal) FROM t WHERE Date LIKE '%-02-%' GROUP BY Country ORDER BY SUM(Medal) DESC LIMIT 1",
 "operations": [
  {"op_type": "derive", "source_columns": ["Cyclist"], "intent": "extract country code in parentheses", "output_column": "Country", "keep_columns": []},
  {"op_type": "normalize", "source_columns": ["Medal"], "intent": "extract number", "output_column": "Medal", "keep_columns": []},
  {"op_type": "normalize", "source_columns": ["Date"], "intent": "format date as %Y-%m-%d", "output_column": "Date", "keep_columns": []},
  {"op_type": "filter", "source_columns": [], "intent": "keep columns needed by the query", "output_column": null, "keep_columns": ["Country", "Medal", "Date"]}]}

Example 2
Columns (with sample values):
- "Year": ["2004", "2005", "2006"]
- "Team": ["Lions", "Tigers", "Bears"]
- "Coach": ["Smith", "Jones", "Brown"]
- "Stadium": ["Arena A", "Field B"]
Question: who was the coach of the Tigers?
Answer:
{"sketch": "SELECT Coach FROM t WHERE Team = 'Tigers'",
 "operations": [
  {"op_type": "filter", "source_columns": [], "intent": "keep columns needed by the query", "output_column": null, "keep_columns": ["Team", "Coach"]}]}"""

PLANNER_USER = """\
{examples}

Now the real task.
The table has {n_rows} rows.
Columns (with up to 5 distinct sample values each):
{columns}
Question: {question}
Answer:"""


TASKS = ("qa", "verify")


def check_task(task: str) -> str:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    return task


# task "verify" (statement verification, e.g. TabFact): the input text is a STATEMENT.
PLANNER_VERIFY_NOTE = """This task is statement verification: the "question" is a STATEMENT about the table that must be \
verified as true or false. The sketch should be an SQL query that checks the statement and returns \
1 if the table supports it, else 0 (e.g. SELECT CASE WHEN ... THEN 1 ELSE 0 END FROM t). Plan \
derive/normalize operations only for the columns this check needs, exactly as for a question."""

PLANNER_SYSTEM_VERIFY = PLANNER_SYSTEM + "\n" + PLANNER_VERIFY_NOTE

PLANNER_EXAMPLE_VERIFY = """\

Example 3 (statement verification)
Columns (with sample values):
- "Player": ["John Smith", "Ali Khan", "Tom Lee"]
- "Goals": ["12", "7 (2 pen.)", "9"]
- "Club": ["Rovers", "United", "City"]
Statement: ali khan scored more goals than tom lee
Answer:
{"sketch": "SELECT CASE WHEN (SELECT f(Goals) FROM t WHERE Player = 'Ali Khan') > (SELECT f(Goals) FROM t WHERE Player = 'Tom Lee') THEN 1 ELSE 0 END",
 "operations": [
  {"op_type": "normalize", "source_columns": ["Goals"], "intent": "extract number", "output_column": "Goals", "keep_columns": []},
  {"op_type": "filter", "source_columns": [], "intent": "keep columns needed by the query", "output_column": null, "keep_columns": ["Player", "Goals"]}]}"""

PLANNER_USER_VERIFY = PLANNER_USER.replace("Question: {question}", "Statement: {question}")


def planner_messages(question: str, df: pd.DataFrame, task: str = "qa") -> list[dict]:
    """Planner messages. task "qa": the original prompt (unchanged, cache-compatible);
    task "verify": ``question`` is a statement to verify against the table."""
    if check_task(task) == "verify":
        user = PLANNER_USER_VERIFY.format(examples=PLANNER_EXAMPLES + PLANNER_EXAMPLE_VERIFY,
                                          n_rows=len(df), columns=columns_block(df, k=5),
                                          question=question)
        return [{"role": "system", "content": PLANNER_SYSTEM_VERIFY},
                {"role": "user", "content": user}]
    user = PLANNER_USER.format(examples=PLANNER_EXAMPLES, n_rows=len(df),
                               columns=columns_block(df, k=5), question=question)
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


# -------------------------------------------------------------------- programmer

PROGRAMMER_SYSTEM = """\
You are a data-preparation programmer. You implement ONE logical operation on a table by choosing \
exactly one function from the function pool below and filling in its arguments.

{pool_doc}
Reply with ONLY a JSON object: {{"function": "<name>", "args": {{...}}}}"""

PROGRAMMER_USER = """\
Operation:
- type: {op_type}
- source column(s): {sources}
- intent: {intent}
- output column: {output}
{hint}
Distinct values of the source column(s) (up to 15 each):
{values}
The function must produce a correct output for EVERY value above (and similar ones). \
Use the source column name(s) exactly as given."""

OP_HINTS = {
    "normalize": "- this is a normalize: the output replaces the source column's values, so convert "
                 "every value to one consistent format/type.",
    "derive": "- this is a derive: the output becomes a new column.",
}

EXECUTOR_FIX = """\
Your previous choice did not work.
{feedback}
Choose again (you may change the function or its arguments). Reply with ONLY the JSON object."""


def programmer_messages(op, df: pd.DataFrame, pool_doc: str, feedback: str | None = None,
                        hint: str | None = None) -> list[dict]:
    sources = [c for c in op.source_columns if c in df.columns]
    values = "\n".join(
        f"- {json.dumps(str(c), ensure_ascii=False)}: "
        f"{json.dumps(distinct_values(df, c, 15), ensure_ascii=False)}" for c in sources)
    user = PROGRAMMER_USER.format(
        op_type=op.op_type, sources=json.dumps(op.source_columns, ensure_ascii=False),
        intent=op.intent, output=op.output_column, hint=OP_HINTS.get(op.op_type, ""),
        values=values or "(none)")
    if hint:
        user += f"\nNote: {hint}"
    msgs = [{"role": "system", "content": PROGRAMMER_SYSTEM.format(pool_doc=pool_doc)},
            {"role": "user", "content": user}]
    if feedback:
        msgs.append({"role": "user", "content": EXECUTOR_FIX.format(feedback=feedback)})
    return msgs


# ---------------------------------------------------------------------- analyzer

ANALYZER_SYSTEM = """\
You are an expert at SQLite. Write ONE SQLite query over table "t" that answers the question. \
Use the SQL column names exactly as given (the mapping shows the original names). The query result \
should contain only the answer value(s) (no extra columns). Text comparisons are case-sensitive; \
use LOWER() or LIKE when unsure. Numeric-looking columns may be stored as REAL; use CAST(... AS REAL) \
for TEXT columns that hold numbers.
Reply with ONLY a JSON object: {"sql": "SELECT ..."}"""

ANALYZER_USER = """\
Table "t" ({n_rows} rows).
{schema}
Question: {question}"""

ANALYZER_FIX = """\
Running that query failed with this error:
{error}
Write a corrected query. Reply with ONLY {{"sql": "..."}}."""


ANALYZER_SYSTEM_VERIFY = """\
You are an expert at SQLite. The input is a STATEMENT about table "t" that must be verified as true \
or false. Write ONE SQLite query over table "t" that returns a single value: 1 if the statement is \
supported by the table, else 0, e.g. SELECT CASE WHEN (...) THEN 1 ELSE 0 END. \
Use the SQL column names exactly as given (the mapping shows the original names). Text comparisons \
are case-sensitive; use LOWER() or LIKE when unsure. Numeric-looking columns may be stored as REAL; \
use CAST(... AS REAL) for TEXT columns that hold numbers.
Reply with ONLY a JSON object: {"sql": "SELECT CASE WHEN ... THEN 1 ELSE 0 END"}"""

ANALYZER_USER_VERIFY = ANALYZER_USER.replace("Question: {question}", "Statement: {question}")


def analyzer_messages(question: str, schema: str, n_rows: int, task: str = "qa") -> list[dict]:
    if check_task(task) == "verify":
        return [{"role": "system", "content": ANALYZER_SYSTEM_VERIFY},
                {"role": "user", "content": ANALYZER_USER_VERIFY.format(
                    n_rows=n_rows, schema=schema, question=question)}]
    return [{"role": "system", "content": ANALYZER_SYSTEM},
            {"role": "user", "content": ANALYZER_USER.format(n_rows=n_rows, schema=schema,
                                                             question=question)}]
