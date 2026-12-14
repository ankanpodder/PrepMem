"""Abstract dataset interface shared by WikiTQ, TabFact and TableBench (see SPEC2 §1)."""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from abc import ABC, abstractmethod

import pandas as pd

from prepmem.data import _clean_header
from prepmem.types import Example

log = logging.getLogger(__name__)


class Dataset(ABC):
    """A table-reasoning evaluation set stored under ``data_root/<subdir>``.

    Subclasses set ``name``, ``task`` ("qa" | "verify") and ``subdir``.
    """

    name: str = ""
    task: str = "qa"
    subdir: str = ""

    def __init__(self, data_root: str = "data"):
        self.data_root = data_root
        self._tables: dict[str, pd.DataFrame] = {}
        self._examples: list[Example] | None = None

    @property
    def root(self) -> str:
        return os.path.join(self.data_root, self.subdir)

    # ------------------------------------------------------------ interface
    @abstractmethod
    def download(self) -> None:
        """Fetch the data into ``data_root`` (idempotent; skip if present)."""

    @abstractmethod
    def available(self) -> bool:
        """True if the data needed by :meth:`load` is on disk."""

    @abstractmethod
    def load(self) -> list[Example]:
        """The full evaluation set, in deterministic order."""

    @abstractmethod
    def _read_table_uncached(self, table_id: str) -> pd.DataFrame:
        """Read one table from disk/memory (no caching)."""

    @abstractmethod
    def check(self, predicted: list[str], ex: Example) -> bool:
        """True if ``predicted`` is a correct answer for ``ex``."""

    @abstractmethod
    def default_sample(self) -> dict:
        """Default sampling parameters: keys n_tables, q_per_table, min_q."""

    # ------------------------------------------------------------ shared
    def read_table(self, table_id: str) -> pd.DataFrame:
        """Table as a DataFrame of str (cached; returns a fresh copy each call)."""
        df = self._tables.get(table_id)
        if df is None:
            df = self._read_table_uncached(table_id)
            self._tables[table_id] = df
        return df.copy()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(data_root={self.data_root!r})"


def make_frame(header: list, rows: list[list]) -> pd.DataFrame:
    """Build a DataFrame of str: cleaned/deduplicated header, rows padded/truncated
    to the header width, None/NaN -> "".
    """
    cols = _clean_header(["" if h is None else str(h) for h in header])
    width = len(cols)
    body = []
    for r in rows:
        r = ["" if c is None or (isinstance(c, float) and c != c) else str(c) for c in r]
        if len(r) < width:
            r = r + [""] * (width - len(r))
        elif len(r) > width:
            log.warning("row longer than header (%d > %d); truncating", len(r), width)
            r = r[:width]
        body.append(r)
    return pd.DataFrame(body, columns=cols, dtype=object)


def download_file(url: str, dest: str, timeout: int = 300) -> None:
    """Stream ``url`` to a temp file next to ``dest`` and rename it atomically."""
    import requests

    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".dl_", dir=os.path.dirname(os.path.abspath(dest)))
    try:
        with os.fdopen(fd, "wb") as f:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                r.raw.decode_content = True
                shutil.copyfileobj(r.raw, f)
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
