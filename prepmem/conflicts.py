"""Conflict set construction (candidates for hand checking) and loader.

A *qualifier variant* group is a set of >= 2 distinct cell values in one column that
share a base form after removing parenthetical / bracketed qualifiers and trailing
marks (e.g. "hard" / "hard (i)", "won" / "won (pen.)", "1st" / "1st*"), where at least
one value carries a qualifier. Each group yields one candidate PAIR: an existing WTQ
question on that table (the base question; preferably one mentioning the column or
base value) plus a template for a distinguishing question.

CSV columns: table_id, column, merged_values, base_question_id, base_question,
new_question_template, notes, keep(y/n), new_question, gold.
The hand checker sets keep(y/n)=y, optionally edits new_question, and fills gold
(answers separated by '|').
"""
from __future__ import annotations

import csv
import logging
import re
from collections import OrderedDict
from typing import Callable, Optional

from .types import Example

log = logging.getLogger(__name__)

CSV_COLUMNS = ["table_id", "column", "merged_values", "base_question_id", "base_question",
               "new_question_template", "notes", "keep(y/n)", "new_question", "gold"]

_PAREN = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]\s*")
_TRAIL = re.compile(r"[\s\*†‡#§¹²³]+$")


def base_form(value: str) -> str:
    v = _PAREN.sub(" ", str(value))
    v = _TRAIL.sub("", v)
    return " ".join(v.split()).lower()


def has_qualifier(value: str) -> bool:
    v = str(value).strip()
    return bool(_PAREN.search(v)) or _TRAIL.sub("", v) != v


def qualifier_groups(values, max_groups: int = 10) -> list[list[str]]:
    """Groups of distinct raw values sharing a base form, at least one qualified."""
    groups: "OrderedDict[str, set]" = OrderedDict()
    for v in values:
        v = str(v).strip()
        if not v:
            continue
        b = base_form(v)
        if not b:
            continue
        groups.setdefault(b, set()).add(v)
    out = []
    for b, vs in groups.items():
        if len(vs) >= 2 and any(has_qualifier(v) for v in vs):
            out.append(sorted(vs, key=lambda x: (len(x), x)))
    return out[:max_groups]


def find_candidate_columns(df) -> dict[str, list[list[str]]]:
    out = OrderedDict()
    for col in df.columns:
        g = qualifier_groups(df[col].tolist())
        if g:
            out[col] = g
    return out


def _pick_base_question(exs: list[Example], column: str, base: str) -> Example:
    col_l, base_l = column.lower(), base.lower()
    for e in exs:
        if base_l and base_l in e.question.lower():
            return e
    for e in exs:
        if col_l in e.question.lower():
            return e
    return exs[0]


def build_candidates(examples: list[Example], table_loader: Callable[[str], object],
                     max_per_table: int = 3) -> list[dict]:
    """Scan tables of ``examples`` and return candidate rows (dicts with CSV_COLUMNS)."""
    by_table: "OrderedDict[str, list[Example]]" = OrderedDict()
    for e in examples:
        by_table.setdefault(e.table_id, []).append(e)
    rows = []
    for tid, exs in by_table.items():
        try:
            df = table_loader(tid)
        except Exception as e:  # pragma: no cover
            log.warning("cannot read %s: %s", tid, e)
            continue
        n = 0
        for col, groups in find_candidate_columns(df).items():
            for g in groups:
                if n >= max_per_table:
                    break
                plain = min(g, key=len)
                qualified = [v for v in g if v != plain]
                q = qualified[0]
                base_ex = _pick_base_question(exs, col, base_form(plain))
                counts = {v: int((df[col].astype(str).str.strip() == v).sum()) for v in g}
                rows.append({
                    "table_id": tid, "column": col, "merged_values": " | ".join(g),
                    "base_question_id": base_ex.id, "base_question": base_ex.question,
                    "new_question_template":
                        f'How many rows have {col} "{q}" (as opposed to "{plain}")?',
                    "notes": "counts: " + "; ".join(f"{v}={c}" for v, c in counts.items()),
                    "keep(y/n)": "", "new_question": "", "gold": "",
                })
                n += 1
    return rows


def write_candidates_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})


def load_conflict_set(path: str, base_examples: Optional[list[Example]] = None,
                      include_base: bool = True) -> list[Example]:
    """Read a hand-checked CSV (keep=y rows with non-empty gold) into Examples.

    Per kept row: the base WTQ question first (if ``include_base`` and found in
    ``base_examples``; so memory gets a record before the distinguishing question),
    then the new question with id ``conflict-<row#>`` and gold from the "gold" column
    ('|'-separated). Rows are grouped by table so memory works per table.
    """
    base_by_id = {e.id: e for e in (base_examples or [])}
    by_table: "OrderedDict[str, list[Example]]" = OrderedDict()
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            keep = (r.get("keep(y/n)") or r.get("keep") or "").strip().lower()
            gold = (r.get("gold") or "").strip()
            if keep not in ("y", "yes", "1", "true") or not gold:
                continue
            tid = r["table_id"]
            lst = by_table.setdefault(tid, [])
            bid = (r.get("base_question_id") or "").strip()
            if include_base and bid in base_by_id and all(e.id != bid for e in lst):
                lst.append(base_by_id[bid])
            q = (r.get("new_question") or "").strip() or r["new_question_template"]
            lst.append(Example(id=f"conflict-{i}", question=q, table_id=tid,
                               answers=[g.strip() for g in gold.split("|")]))
    return [e for exs in by_table.values() for e in exs]
