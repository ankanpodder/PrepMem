"""TabFact (Chen et al., ICLR 2020) — the "small test" subset (298 tables, 2,024 statements).

Files (repo wenhuchen/Table-Fact-Checking, branch master), stored under data_root/tabfact/:
* ``r1_training_all.json``, ``r2_training_all.json`` (from ``collected_data/``):
  {table_file: [[statements], [labels 1/0], caption]}
* ``small_test_id.json`` (from ``data/``): list of table files of the small test set
* ``all_csv/<table_file>`` (from ``data/all_csv/``): '#'-delimited, first row = header,
  no quoting (a literal '"' is an ordinary character; lines are split on '#').

Examples: for each table in small_test_id order, its r1 statements then its r2
statements; id ``f"{table_file}#{k}"`` (k = running index per table), answers
["true"] (label 1) or ["false"] (label 0). Task "verify".

check(): the first predicted element, lowercased/stripped, counts as TRUE if it is one
of {"true","1","yes","entailed","supported"} or a number != 0, FALSE if one of
{"false","0","no","refuted"} or a number == 0; anything else (or empty) is wrong.
"""
from __future__ import annotations

import json
import logging
import math
import os

import pandas as pd

from prepmem.datasets.base import Dataset, download_file, make_frame
from prepmem.tableio import parse_number
from prepmem.types import Example

log = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/master/"
JSON_FILES = {
    "r1_training_all.json": "collected_data/r1_training_all.json",
    "r2_training_all.json": "collected_data/r2_training_all.json",
    "small_test_id.json": "data/small_test_id.json",
}
CSV_URL = BASE_URL + "data/all_csv/{}"

TRUE_WORDS = {"true", "1", "yes", "entailed", "supported"}
FALSE_WORDS = {"false", "0", "no", "refuted"}


def normalize_verdict(predicted) -> bool | None:
    """Map a prediction (list; first element used) to True/False, or None if invalid."""
    if not predicted:
        return None
    p = predicted[0]
    if p is None:
        return None
    s = str(p).strip().lower()
    if not s:
        return None
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    x = parse_number(s)
    if x is None or math.isnan(x) or math.isinf(x):
        return None
    return x != 0


def parse_tabfact_csv(text: str) -> pd.DataFrame:
    """Parse TabFact '#'-delimited CSV text (header row first) into a DataFrame of str."""
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    lines = [ln for ln in lines if ln.strip() != ""]
    if not lines:
        return pd.DataFrame()
    rows = [ln.split("#") for ln in lines]
    return make_frame(rows[0], rows[1:])


class TabFactDataset(Dataset):
    name = "tabfact"
    task = "verify"
    subdir = "tabfact"

    def __init__(self, data_root: str = "data"):
        super().__init__(data_root)
        self._captions: dict[str, str] = {}

    def _path(self, *parts) -> str:
        return os.path.join(self.root, *parts)

    def table_files(self) -> list[str]:
        with open(self._path("small_test_id.json"), encoding="utf-8") as f:
            return list(json.load(f))

    def download(self) -> None:
        os.makedirs(self._path("all_csv"), exist_ok=True)
        for local, remote in JSON_FILES.items():
            if not os.path.exists(self._path(local)):
                log.info("downloading %s", remote)
                download_file(BASE_URL + remote, self._path(local))
        missing = [t for t in self.table_files()
                   if not os.path.exists(self._path("all_csv", t))]
        if missing:
            log.info("downloading %d TabFact tables", len(missing))
        for t in missing:
            download_file(CSV_URL.format(t), self._path("all_csv", t), timeout=60)

    def available(self) -> bool:
        if not all(os.path.exists(self._path(f)) for f in JSON_FILES):
            return False
        try:
            return all(os.path.exists(self._path("all_csv", t)) for t in self.table_files())
        except (OSError, ValueError):
            return False

    def load(self) -> list[Example]:
        if self._examples is not None:
            return list(self._examples)
        stmts = {}
        for fn in ("r1_training_all.json", "r2_training_all.json"):
            with open(self._path(fn), encoding="utf-8") as f:
                stmts[fn] = json.load(f)
        out: list[Example] = []
        for t in self.table_files():
            k = 0
            found = False
            for fn in ("r1_training_all.json", "r2_training_all.json"):
                entry = stmts[fn].get(t)
                if not entry:
                    continue
                found = True
                statements, labels = entry[0], entry[1]
                if len(entry) > 2 and t not in self._captions:
                    self._captions[t] = str(entry[2])
                if len(statements) != len(labels):
                    raise ValueError(f"{fn}: {t} has {len(statements)} statements "
                                     f"but {len(labels)} labels")
                for s, lab in zip(statements, labels):
                    out.append(Example(id=f"{t}#{k}", question=str(s), table_id=t,
                                       answers=["true"] if int(lab) == 1 else ["false"]))
                    k += 1
            if not found:
                log.warning("TabFact table %s has no statements", t)
        log.info("loaded %d TabFact statements on %d tables", len(out), len(self._captions))
        self._examples = out
        return list(out)

    def caption(self, table_id: str) -> str:
        if self._examples is None:
            self.load()
        return self._captions.get(table_id, "")

    def _read_table_uncached(self, table_id: str) -> pd.DataFrame:
        with open(self._path("all_csv", table_id), encoding="utf-8", newline="") as f:
            return parse_tabfact_csv(f.read())

    def check(self, predicted: list[str], ex: Example) -> bool:
        verdict = normalize_verdict(predicted)
        if verdict is None:
            return False
        gold = str(ex.answers[0]).strip().lower() == "true" if ex.answers else None
        return verdict == gold

    def default_sample(self) -> dict:
        return {"n_tables": 25, "q_per_table": 8, "min_q": 8}
