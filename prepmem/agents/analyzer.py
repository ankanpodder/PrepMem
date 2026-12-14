"""Analyzer: NL2SQL over the prepared table (sqlite3 in-memory, table "t")."""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from typing import Any, Optional

import pandas as pd

import re

from ..llm import CallTracker, LLMClient, LLMError, LLMParseError, chat_json, extract_json
from . import prompts

log = logging.getLogger(__name__)

try:
    from ..tableio import run_sql, schema_text, to_sqlite
except ImportError:  # pragma: no cover - fallback only if tableio is unavailable
    import re as _re

    def _sql_names(cols):
        out, used = [], set()
        for c in cols:
            b = _re.sub(r"[^0-9a-z]+", "_", str(c).lower()).strip("_") or "c"
            if b[0].isdigit():
                b = "c_" + b
            n, k = b, 1
            while n in used:
                k += 1
                n = f"{b}_{k}"
            used.add(n)
            out.append(n)
        return out

    def to_sqlite(df, conn, name="t"):
        cols = [str(c) for c in df.columns]
        names = _sql_names(cols)
        conn.execute(f'DROP TABLE IF EXISTS "{name}"')
        conn.execute(f'CREATE TABLE "{name}" ({", ".join(chr(34) + n + chr(34) + " TEXT" for n in names)})')
        rows = [["" if v is None else str(v) for v in r] for r in df.itertuples(index=False, name=None)]
        if rows:
            conn.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" * len(names))})', rows)
        return dict(zip(cols, names))

    def run_sql(conn, sql):
        return [list(r) for r in conn.execute(sql).fetchall()]

    def schema_text(df, mapping=None, n_rows=3):
        mapping = mapping or {}
        lines = ["Columns (sql_name | original name):"]
        lines += [f"  {mapping.get(str(c), c)} | {c}" for c in df.columns]
        lines.append(" | ".join(mapping.get(str(c), str(c)) for c in df.columns))
        for i in range(min(n_rows, len(df))):
            lines.append(" | ".join(str(v)[:60] for v in df.iloc[i].tolist()))
        return "\n".join(lines)


def format_value(v: Any) -> Optional[str]:
    """SQL result cell -> answer string (None -> None)."""
    if v is None:
        return None
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return repr(round(v, 10))
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


def format_result(rows: list) -> list[str]:
    out: list[str] = []
    for row in rows:
        cells = row if isinstance(row, (list, tuple)) else [row]
        for v in cells:
            s = format_value(v)
            if s is not None:
                out.append(s)
    return out


def _clean_sql(sql: str) -> str:
    s = sql.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("sql"):
            s = s[3:]
    s = s.strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def _sql_from_reply(reply: Any) -> str:
    if isinstance(reply, dict):
        for k in ("sql", "query", "SQL"):
            if isinstance(reply.get(k), str) and reply[k].strip():
                return reply[k]
    if isinstance(reply, list) and reply:
        return _sql_from_reply(reply[0])
    raise ValueError('reply must be a JSON object {"sql": "SELECT ..."}')


_SQL_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)
_SQL_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SQL_KEY = re.compile(r'"(?:sql|query)"\s*:\s*"(.*)"\s*\}?\s*$', re.DOTALL | re.IGNORECASE)


def sql_from_text(text: str) -> str:
    """Extract one SQL query from a model reply: a JSON {"sql": ...} object (also when
    the JSON is broken by unescaped quotes), a ```sql fence, or bare SQL in prose.
    Raises ValueError if none is found."""
    text = text or ""
    try:
        return _sql_from_reply(extract_json(text))
    except (LLMParseError, ValueError):
        pass
    m = _SQL_KEY.search(text.strip().rstrip("`").strip())
    if m and _SQL_START.search(m.group(1)):
        return m.group(1)
    for m in _SQL_FENCE.finditer(text):
        if _SQL_START.search(m.group(1)):
            return m.group(1)
    m = _SQL_START.search(text)
    if m:
        sql = text[m.start():]
        sql = sql.split(";")[0] if ";" in sql else sql.split("\n\n")[0]
        return sql
    raise ValueError('no SQL found; reply with a JSON object {"sql": "SELECT ..."}')


def map_column_names(sql: str, mapping: dict) -> str:
    """Replace quoted ORIGINAL column names ("Medal Count", `Medal Count`, [Medal Count])
    by their SQL names. SQLite silently treats an unknown double-quoted identifier as a
    string literal, so an unmapped "Medal Count" would give wrong answers, not errors."""
    pairs = sorted(((str(o), n) for o, n in (mapping or {}).items() if str(o) != n),
                   key=lambda p: -len(p[0]))
    for orig, name in pairs:
        if orig.lower() == name.lower():
            continue
        esc = re.escape(orig)
        pat = r'"%s"|`%s`|\[%s\]' % (esc, esc, esc)
        sql = re.sub(pat, '"' + name + '"', sql, flags=re.IGNORECASE)
    return sql


_TRUE_STRINGS = {"1", "true", "yes"}


def is_truthy(v: Any) -> bool:
    """Verify-task cell truthiness: non-zero number, "1", "true", "yes" (case-insensitive,
    numeric strings included). None/NULL, zero, empty and any other text -> False."""
    if v is None or isinstance(v, bytes):
        return False
    if isinstance(v, (bool, int, float)):
        return not (isinstance(v, float) and math.isnan(v)) and v != 0
    s = str(v).strip().lower()
    if s in _TRUE_STRINGS:
        return True
    try:
        f = float(s)
    except ValueError:
        return False
    return not math.isnan(f) and f != 0


def verify_result(rows: list) -> list[str]:
    """Result of a successful verify query -> ["true"] if the first cell is truthy, else ["false"]
    (no rows / NULL / zero / anything else)."""
    if not rows:
        return ["false"]
    first = rows[0]
    cells = first if isinstance(first, (list, tuple)) else [first]
    return ["true"] if cells and is_truthy(cells[0]) else ["false"]


class Analyzer:
    def __init__(self, llm: LLMClient, tracker: Optional[CallTracker] = None, max_retries: int = 1,
                 task: str = "qa"):
        self.llm = llm
        self.tracker = tracker
        self.max_retries = max_retries
        self.task = prompts.check_task(task)
        self.last_sql: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_mapping: dict = {}

    def answer(self, question: str, df: pd.DataFrame) -> list[str]:
        self.last_sql = None
        self.last_error = None
        conn = sqlite3.connect(":memory:")
        try:
            mapping = to_sqlite(df, conn, "t")
            self.last_mapping = dict(mapping)
            schema = schema_text(df, mapping, n_rows=3)
            msgs = prompts.analyzer_messages(question, schema, len(df), task=self.task)
            for attempt in range(1 + max(0, self.max_retries)):
                sql: Optional[str] = None
                reply: Any = None
                try:
                    reply = self.llm.chat(msgs, role="analyzer", tracker=self.tracker)
                    sql = map_column_names(_clean_sql(sql_from_text(reply)), mapping)
                    self.last_sql = sql
                    rows = run_sql(conn, sql)
                    self.last_error = None
                    if self.task == "verify":
                        return verify_result(rows)
                    return format_result(rows)
                except (sqlite3.Error, sqlite3.Warning, ValueError, LLMParseError) as e:
                    # infra LLMError (server down) is NOT caught: it must abort the run
                    self.last_error = f"{type(e).__name__}: {e}"
                    log.info("analyzer attempt %d failed: %s", attempt + 1, self.last_error)
                    if sql is not None:
                        prev = json.dumps({"sql": sql}, ensure_ascii=False)
                    elif reply is not None:
                        prev = str(reply)[:2000]
                    else:
                        prev = "(invalid reply)"
                    msgs = msgs + [
                        {"role": "assistant", "content": prev},
                        {"role": "user", "content": prompts.ANALYZER_FIX.format(error=self.last_error)},
                    ]
            return []
        finally:
            conn.close()
