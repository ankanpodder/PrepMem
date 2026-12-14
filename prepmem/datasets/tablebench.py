"""TableBench (Wu et al., AAAI 2025) — FactChecking + NumericalReasoning questions.

Source: Hugging Face dataset ``Multilingual-Multimodal-NLP/TableBench``, file
``TableBench.jsonl`` (the cleaned April-2025 release), stored as
``data_root/tablebench/TableBench.jsonl``. Each line has id, qtype, qsubtype, table,
question, answer, instruction_type, instruction (other fields ignored). ``table`` may be
a dict, a JSON string or a Python-repr string of ``{"columns": [...], "data": [[...]]}``.
Cells: None -> "", other values -> ``str()`` (so ints have no ".0"; floats keep Python's
repr, e.g. 68.0 -> "68.0").

Selection: qtype in {"FactChecking", "NumericalReasoning"} (as in the AutoPrep paper),
deduplicated by id (first occurrence kept, e.g. across instruction_type variants),
in file order; lines with an empty/None answer are skipped (unscorable). A JSON list
answer is joined as "a, b". ``table_id`` = "tb_" + sha1(canonical JSON of [columns, data])[:16], so
questions on the same table share it. Task "qa".

check() (TableBench scores FC and NR by exact match):
1. the official WikiTQ denotation matcher ``evaluator.check(pred, [answer])``
   (normalized string match, numeric equality: "68" == "68.0");
2. a numeric prediction within relative 1e-2 of a numeric gold that has decimals
   (rounding differences such as 2472.33 vs 2472.3333);
3. list answers: if the gold contains ", " and splits into >1 items, the split list is
   also tried, matched against the prediction list (or the single predicted string split
   on ", ") when both have the same number of items; each gold item must match some
   predicted item under rules 1-2. Correct if the whole string or the split matches.
4. percentages: if the gold or a predicted value ends with "%", rules 1-3 are also tried
   with the trailing "%" stripped from gold and predictions ("12.5%" == "12.5").

Default sample: every FC+NR question (n_tables=1000, q_per_table=1000, min_q=1), grouped
by table; memory can only help on tables with >= 2 questions.
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os

import pandas as pd

from prepmem import evaluator
from prepmem.datasets.base import Dataset, download_file, make_frame
from prepmem.tableio import parse_number
from prepmem.types import Example

log = logging.getLogger(__name__)

HF_URL = ("https://huggingface.co/datasets/Multilingual-Multimodal-NLP/TableBench/"
          "resolve/main/TableBench.jsonl")
FILE_NAME = "TableBench.jsonl"
QTYPES = ("FactChecking", "NumericalReasoning")
REL_TOL = 1e-2


def parse_table_field(t) -> dict:
    """Return {"columns": [...], "data": [[...]]} from a dict, JSON string or Python repr."""
    if isinstance(t, dict):
        return t
    if isinstance(t, str):
        try:
            v = json.loads(t)
        except ValueError:
            v = ast.literal_eval(t)
        if isinstance(v, str):  # doubly encoded
            return parse_table_field(v)
        if isinstance(v, dict):
            return v
    raise ValueError(f"cannot parse TableBench table field of type {type(t).__name__}")


def cell_str(v) -> str:
    if v is None or (isinstance(v, float) and v != v):  # None / NaN -> ""
        return ""
    return str(v)


def answer_str(v) -> str:
    """Gold answer as a string; a JSON list answer becomes "a, b" (list-answer convention)."""
    if isinstance(v, (list, tuple)):
        return ", ".join(cell_str(x) for x in v)
    return cell_str(v).strip()


def table_key(columns: list, data: list[list]) -> str:
    cols = [cell_str(c) for c in columns]
    rows = [[cell_str(c) for c in r] for r in data]
    blob = json.dumps([cols, rows], ensure_ascii=False, separators=(",", ":"))
    return "tb_" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _item_match(pred, gold: str) -> bool:
    if evaluator.check([pred], [gold]):
        return True
    g = parse_number(gold)
    p = parse_number(cell_str(pred))
    if g is None or p is None or "." not in gold:
        return False
    return abs(p - g) <= REL_TOL * abs(g)


def _list_match(pred: list, gold: list[str]) -> bool:
    if len(pred) != len(gold):
        return False
    if evaluator.check(pred, gold):
        return True
    return all(any(_item_match(p, g) for p in pred) for g in gold)


def _strip_pct(v):
    if isinstance(v, str):
        t = v.strip()
        return t[:-1].strip() if t.endswith("%") else v
    return v


def check_answer(predicted: list, gold: str) -> bool:
    """TableBench correctness of ``predicted`` (list of values) against gold string."""
    pred = ["" if p is None else p for p in (predicted or [])]
    gold = cell_str(gold)
    if not pred or not gold.strip():
        return False
    if _check_answer(pred, gold):
        return True
    has_pct = gold.strip().endswith("%") or any(
        isinstance(p, str) and p.strip().endswith("%") for p in pred)
    if has_pct:
        return _check_answer([_strip_pct(p) for p in pred], _strip_pct(gold))
    return False


def _check_answer(pred: list, gold: str) -> bool:
    gold_variants = [[gold]]
    parts = [x.strip() for x in gold.split(", ")]
    if len(parts) > 1:
        gold_variants.append(parts)
    pred_variants = [pred]
    if len(pred) == 1 and isinstance(pred[0], str) and ", " in pred[0]:
        pred_variants.append([x.strip() for x in pred[0].split(", ")])
    return any(_list_match(p, g) for g in gold_variants for p in pred_variants)


class TableBenchDataset(Dataset):
    name = "tablebench"
    task = "qa"
    subdir = "tablebench"

    def __init__(self, data_root: str = "data", file: str | None = None):
        super().__init__(data_root)
        self.file = file or os.path.join(self.root, FILE_NAME)
        self._raw_tables: dict[str, tuple[list, list]] = {}
        self._meta: dict[str, dict] = {}

    def download(self) -> None:
        if self.available():
            log.info("TableBench already present at %s", self.file)
            return
        try:
            download_file(HF_URL, self.file, timeout=600)
        except Exception as e:  # noqa: BLE001 - re-raised with guidance
            raise RuntimeError(
                f"Could not download TableBench from {HF_URL} ({type(e).__name__}: {e}). "
                f"Download {FILE_NAME} manually from the Hugging Face dataset "
                f"Multilingual-Multimodal-NLP/TableBench and upload it to "
                f"{os.path.dirname(os.path.abspath(self.file))}/") from e

    def available(self) -> bool:
        return os.path.isfile(self.file) and os.path.getsize(self.file) > 0

    def load(self) -> list[Example]:
        if self._examples is not None:
            return list(self._examples)
        out: list[Example] = []
        seen: set[str] = set()
        with open(self.file, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("qtype") not in QTYPES:
                    continue
                qid = str(r["id"])
                if qid in seen:
                    continue
                seen.add(qid)
                gold = answer_str(r.get("answer"))
                if not gold:  # unscorable: any empty prediction would count as correct
                    log.warning("TableBench line %d (id %s): empty answer; skipped", lineno, qid)
                    continue
                tab = parse_table_field(r["table"])
                cols, data = list(tab.get("columns") or []), list(tab.get("data") or [])
                tid = table_key(cols, data)
                self._raw_tables.setdefault(tid, (cols, data))
                self._meta[qid] = {"qtype": r.get("qtype"), "qsubtype": r.get("qsubtype")}
                out.append(Example(id=qid, question=str(r["question"]), table_id=tid,
                                   answers=[gold]))
        log.info("loaded %d TableBench FC+NR questions on %d tables", len(out),
                 len(self._raw_tables))
        self._examples = out
        return list(out)

    def meta(self, example_id: str) -> dict:
        """{"qtype", "qsubtype"} of a loaded example (for per-type analysis)."""
        if self._examples is None:
            self.load()
        return dict(self._meta.get(example_id, {}))

    def _read_table_uncached(self, table_id: str) -> pd.DataFrame:
        if self._examples is None:
            self.load()
        if table_id not in self._raw_tables:
            raise KeyError(f"unknown TableBench table {table_id}")
        cols, data = self._raw_tables[table_id]
        return make_frame(cols, data)

    def check(self, predicted: list[str], ex: Example) -> bool:
        return check_answer(predicted, ex.answers[0] if ex.answers else "")

    def default_sample(self) -> dict:
        # all FC+NR questions: q_per_table is a cap far above any table's question count
        return {"n_tables": 1000, "q_per_table": 1000, "min_q": 1}
