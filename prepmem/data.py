"""WikiTableQuestions loading, table reading and table/question sampling."""
from __future__ import annotations

import csv
import io
import logging
import os
import random
import shutil
import zipfile
from collections import OrderedDict
from functools import lru_cache

import pandas as pd

from prepmem.evaluator import tsv_unescape, tsv_unescape_list
from prepmem.types import Example

log = logging.getLogger(__name__)

WTQ_URL = ("https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/"
           "WikiTableQuestions-1.0.2-compact.zip")

SPLIT_FILES = {
    "test": "data/pristine-unseen-tables.tsv",
    "train": "data/training.tsv",
    "dev": "data/random-split-1-dev.tsv",
}
TAGGED_FILES = {
    "test": "tagged/data/pristine-unseen-tables.tagged",
    "train": "tagged/data/training.tagged",
}


def default_root() -> str:
    """WTQ root from env ``WTQ_ROOT`` or ``data/WikiTableQuestions``."""
    return os.environ.get("WTQ_ROOT", os.path.join("data", "WikiTableQuestions"))


def download_wtq(dest: str, url: str = WTQ_URL, timeout: int = 600) -> str:
    """Download and extract the WTQ compact release into ``dest``; return the WTQ root.

    No-op if ``dest/WikiTableQuestions/data`` already exists.
    """
    import requests

    root = os.path.join(dest, "WikiTableQuestions")
    if os.path.isdir(os.path.join(root, "data")):
        log.info("WTQ already present at %s", root)
        return root
    os.makedirs(dest, exist_ok=True)
    zpath = os.path.join(dest, "wtq.zip")
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    with zipfile.ZipFile(zpath) as zf:
        dest_abs = os.path.abspath(dest)
        for m in zf.namelist():  # guard against path traversal
            target = os.path.abspath(os.path.join(dest, m))
            if not target.startswith(dest_abs + os.sep) and target != dest_abs:
                raise ValueError(f"unsafe path in zip: {m}")
        zf.extractall(dest)
    os.remove(zpath)
    if not os.path.isdir(os.path.join(root, "data")):
        raise FileNotFoundError(f"unexpected archive layout under {dest}")
    return root


def _read_tsv_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    header = lines[0].rstrip("\r").split("\t")
    rows = []
    for line in lines[1:]:
        line = line.rstrip("\r")
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != len(header):
            log.warning("skipping malformed line in %s: %r", path, line[:100])
            continue
        rows.append(dict(zip(header, parts)))
    return rows


def load_split(root: str | None = None, split: str = "test") -> list[Example]:
    """Load a WTQ split ("test" | "train" | "dev") as Examples (file order)."""
    root = root or default_root()
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; choose from {list(SPLIT_FILES)}")
    path = os.path.join(root, SPLIT_FILES[split])
    out = []
    for r in _read_tsv_rows(path):
        out.append(Example(
            id=r["id"],
            question=tsv_unescape(r["utterance"]),
            table_id=r["context"],
            answers=tsv_unescape_list(r["targetValue"]),
        ))
    log.info("loaded %d examples from %s", len(out), path)
    return out


def load_gold_canon(root: str | None = None, split: str = "test") -> dict[str, list[str]]:
    """Map example id -> CoreNLP canonical gold values (``targetCanon``), as used by
    the official evaluator. Available for "test" and "train" only; {} otherwise."""
    root = root or default_root()
    rel = TAGGED_FILES.get(split)
    if rel is None or not os.path.exists(os.path.join(root, rel)):
        return {}
    out = {}
    for r in _read_tsv_rows(os.path.join(root, rel)):
        out[r["id"]] = tsv_unescape_list(r.get("targetCanon", ""))
    return out


def _clean_header(cols: list[str]) -> list[str]:
    """Replace newlines by spaces, strip, and dedupe empty/duplicate names."""
    base = [" ".join(str(c).replace("\r", " ").replace("\n", " ").split()) for c in cols]
    base = [b if b else "col" for b in base]
    seen: dict[str, int] = {}
    used = set(base)
    out = []
    for b in base:
        if b not in seen:
            seen[b] = 1
            out.append(b)
            continue
        k = seen[b] + 1
        while f"{b}_{k}" in used:
            k += 1
        seen[b] = k
        name = f"{b}_{k}"
        used.add(name)
        out.append(name)
    return out


def parse_table_csv(text: str) -> pd.DataFrame:
    """Parse WTQ CSV text (quoted, backslash-escaped) into a DataFrame of str."""
    reader = csv.reader(io.StringIO(text, newline=""), escapechar="\\", doublequote=False)
    rows = [list(r) for r in reader]
    if not rows:
        return pd.DataFrame()
    header = _clean_header(rows[0])
    width = len(header)
    body = []
    for r in rows[1:]:
        r = ["" if c is None else str(c) for c in r]
        if len(r) < width:
            r = r + [""] * (width - len(r))
        elif len(r) > width:
            log.warning("row longer than header (%d > %d); truncating", len(r), width)
            r = r[:width]
        body.append(r)
    return pd.DataFrame(body, columns=header, dtype=object)


@lru_cache(maxsize=256)
def _read_table_cached(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8", newline="") as f:
        return parse_table_csv(f.read())


def read_table(root: str | None, table_id: str) -> pd.DataFrame:
    """Read ``root/table_id`` (e.g. "csv/204-csv/803.csv") as a DataFrame of strings.

    Returns a fresh copy each call (callers may mutate it).
    """
    root = root or default_root()
    path = os.path.join(root, table_id)
    return _read_table_cached(os.path.abspath(path)).copy()


def group_by_table(examples: list[Example]) -> "OrderedDict[str, list[Example]]":
    """Group examples by table_id, preserving first-appearance and file order."""
    groups: "OrderedDict[str, list[Example]]" = OrderedDict()
    for ex in examples:
        groups.setdefault(ex.table_id, []).append(ex)
    return groups


def sample_tables(examples: list[Example], n_tables: int = 50, q_per_table: int = 8,
                  min_q: int = 8, seed: int = 0) -> list[Example]:
    """Deterministic sample of tables and questions, grouped by table in processing order.

    Tables with >= ``min_q`` questions are eligible; ``n_tables`` are chosen with
    ``random.Random(seed)`` from the sorted eligible ids (in chosen order). Each
    table's questions are shuffled with a per-table seeded RNG and the first
    ``q_per_table`` are kept (in that shuffled order). If fewer tables are
    eligible than requested, all eligible ones are used.
    """
    groups = group_by_table(examples)
    eligible = sorted(t for t, exs in groups.items() if len(exs) >= min_q)
    rng = random.Random(seed)
    if n_tables >= len(eligible):
        if n_tables > len(eligible):
            log.warning("only %d eligible tables (requested %d)", len(eligible), n_tables)
        chosen = eligible[:]
        rng.shuffle(chosen)
    else:
        chosen = rng.sample(eligible, n_tables)
    out: list[Example] = []
    for t in chosen:
        exs = sorted(groups[t], key=lambda e: e.id)
        random.Random(f"{seed}:{t}").shuffle(exs)
        out.extend(exs[:q_per_table])
    return out


def reorder_within_tables(sample: list[Example], order_seed: int) -> list[Example]:
    """Shuffle question order inside each table (table order kept) for order-sensitivity
    runs. ``order_seed == 0`` returns the sample order unchanged."""
    if order_seed == 0:
        return list(sample)
    out: list[Example] = []
    for t, exs in group_by_table(sample).items():
        exs = list(exs)
        random.Random(f"order:{order_seed}:{t}").shuffle(exs)
        out.extend(exs)
    return out
