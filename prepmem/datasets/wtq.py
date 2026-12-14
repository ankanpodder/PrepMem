"""WikiTableQuestions (pristine-unseen-tables test split), wrapping prepmem.data/evaluator.

Semantics are unchanged from the original WTQ-only code: examples come from
``load_split(root, "test")``, tables from ``read_table`` and correctness from the
official matcher ``evaluator.check`` with CoreNLP canonical gold values.
"""
from __future__ import annotations

import logging
import os

import pandas as pd

from prepmem import data as wtq_data
from prepmem import evaluator
from prepmem.datasets.base import Dataset
from prepmem.types import Example

log = logging.getLogger(__name__)


class WTQDataset(Dataset):
    name = "wtq"
    task = "qa"
    subdir = "WikiTableQuestions"

    def __init__(self, data_root: str = "data", root_override: str | None = None):
        super().__init__(data_root)
        self.root_override = root_override
        self._gold_canon: dict[str, list[str]] | None = None

    @property
    def root(self) -> str:
        return self.root_override or os.path.join(self.data_root, self.subdir)

    def download(self) -> None:
        if self.available():
            log.info("WTQ already present at %s", self.root)
            return
        parent = os.path.dirname(os.path.abspath(self.root))
        got = wtq_data.download_wtq(parent)
        if os.path.abspath(got) != os.path.abspath(self.root):
            raise FileNotFoundError(
                f"WTQ was extracted to {got}, but the configured root is {self.root}")

    def available(self) -> bool:
        return os.path.exists(os.path.join(self.root, wtq_data.SPLIT_FILES["test"]))

    def load(self) -> list[Example]:
        if self._examples is None:
            self._examples = wtq_data.load_split(self.root, "test")
        return list(self._examples)

    def _read_table_uncached(self, table_id: str) -> pd.DataFrame:
        return wtq_data.read_table(self.root, table_id)

    def gold_canon(self) -> dict[str, list[str]]:
        if self._gold_canon is None:
            self._gold_canon = wtq_data.load_gold_canon(self.root, "test")
        return self._gold_canon

    def check(self, predicted: list[str], ex: Example) -> bool:
        return evaluator.check(predicted, ex.answers, self.gold_canon().get(ex.id))

    def default_sample(self) -> dict:
        return {"n_tables": 25, "q_per_table": 8, "min_q": 8}
