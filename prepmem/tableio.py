"""Column-name sanitizing and DataFrame <-> sqlite helpers."""
from __future__ import annotations

import logging
import re
import sqlite3

import pandas as pd

log = logging.getLogger(__name__)

_SQL_KEYWORDS = {
    "abort", "action", "add", "after", "all", "alter", "analyze", "and", "as", "asc", "attach",
    "autoincrement", "before", "begin", "between", "by", "cascade", "case", "cast", "check",
    "collate", "column", "commit", "conflict", "constraint", "create", "cross", "current",
    "current_date", "current_time", "current_timestamp", "database", "default", "deferrable",
    "deferred", "delete", "desc", "detach", "distinct", "do", "drop", "each", "else", "end",
    "escape", "except", "exclusive", "exists", "explain", "fail", "filter", "for", "foreign",
    "from", "full", "glob", "group", "having", "if", "ignore", "immediate", "in", "index",
    "indexed", "initially", "inner", "insert", "instead", "intersect", "into", "is", "isnull",
    "join", "key", "left", "like", "limit", "match", "natural", "no", "not", "notnull", "null",
    "of", "offset", "on", "or", "order", "outer", "over", "partition", "plan", "pragma",
    "primary", "query", "raise", "range", "recursive", "references", "regexp", "reindex",
    "release", "rename", "replace", "restrict", "right", "rollback", "row", "rows", "savepoint",
    "select", "set", "table", "temp", "temporary", "then", "to", "transaction", "trigger",
    "union", "unique", "update", "using", "vacuum", "values", "view", "virtual", "when",
    "where", "window", "with", "without", "rowid", "oid",
}


def sql_name(col) -> str:
    """Lowercase, non-alnum runs -> "_", strip "_"; prefix "c_" if empty, starting with
    a digit, or an SQL keyword."""
    s = re.sub(r"[^0-9a-z]+", "_", str(col).lower()).strip("_")
    if not s or s[0].isdigit() or s in _SQL_KEYWORDS:
        s = "c_" + s if s else "c_"
    return s


def sql_names(cols) -> list[str]:
    """Unique, deterministic SQL names for ``cols`` (suffixes _2, _3, ... on clashes)."""
    base = [sql_name(c) for c in cols]
    used: set[str] = set()
    counts: dict[str, int] = {}
    out = []
    for b in base:
        name = b
        if name in used:
            k = counts.get(b, 1)
            while True:
                k += 1
                name = f"{b}_{k}"
                if name not in used and name not in base:
                    break
            counts[b] = k
        used.add(name)
        out.append(name)
    return out


def parse_number(s):
    """Parse a cell as a float after removing commas/whitespace; None if not numeric."""
    if s is None:
        return None
    t = str(s).replace(",", "").strip()
    if not t:
        return None
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", t):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _cell_str(v) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def column_types(df: pd.DataFrame) -> list[str]:
    """"REAL" for columns whose non-empty cells all parse as numbers (and at least one
    non-empty cell), else "TEXT"."""
    types = []
    for j in range(df.shape[1]):
        vals = [_cell_str(v).strip() for v in df.iloc[:, j].tolist()]
        nonempty = [v for v in vals if v]
        if nonempty and all(parse_number(v) is not None for v in nonempty):
            types.append("REAL")
        else:
            types.append("TEXT")
    return types


def to_sqlite(df: pd.DataFrame, conn: sqlite3.Connection, name: str = "t") -> dict:
    """Write ``df`` to table ``name`` (replacing it). Returns {original col: sql name}.

    Numeric-only columns are REAL (empty -> NULL); other columns TEXT (empty -> "").
    Duplicate original names map to the last occurrence's sql name; use
    ``sql_names(df.columns)`` for positional names.
    """
    cols = [str(c) for c in df.columns]
    names = sql_names(cols)
    types = column_types(df)
    qname = '"' + name.replace('"', '""') + '"'
    conn.execute(f"DROP TABLE IF EXISTS {qname}")
    if names:
        coldefs = ", ".join(f'"{n}" {t}' for n, t in zip(names, types))
    else:
        coldefs = '"c_" TEXT'
    conn.execute(f"CREATE TABLE {qname} ({coldefs})")
    rows = []
    for rec in df.itertuples(index=False, name=None):
        row = []
        for v, t in zip(rec, types):
            s = _cell_str(v)
            if t == "REAL":
                row.append(parse_number(s))
            else:
                row.append(s)
        rows.append(row)
    if rows and names:
        ph = ", ".join("?" for _ in names)
        conn.executemany(f"INSERT INTO {qname} VALUES ({ph})", rows)
    conn.commit()
    return dict(zip(cols, names))


def run_sql(conn: sqlite3.Connection, sql: str) -> list[list]:
    """Execute one SQL statement and return all rows as lists (raises sqlite3.Error)."""
    cur = conn.execute(sql)
    return [list(r) for r in cur.fetchall()]


def _trunc(s: str, n: int = 60) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def schema_text(df: pd.DataFrame, mapping: dict | None = None, n_rows: int = 3,
                table_name: str = "t", max_cell: int = 60) -> str:
    """Render the SQL schema (sql name, original name, type) and sample rows for prompts."""
    cols = [str(c) for c in df.columns]
    names = sql_names(cols)
    if mapping:
        names = [mapping.get(c, n) for c, n in zip(cols, names)]
    types = column_types(df)
    lines = [f"Table {table_name} columns (sql_name | original name | type):"]
    for n, c, t in zip(names, cols, types):
        lines.append(f"  {n} | {c} | {t}")
    k = min(n_rows, len(df))
    if k > 0:
        lines.append(f"First {k} rows:")
        lines.append(" | ".join(names))
        for i in range(k):
            lines.append(" | ".join(_trunc(_cell_str(v), max_cell) for v in df.iloc[i].tolist()))
    return "\n".join(lines)
