"""Chain-of-Clauses Planner: question + table -> validated list of logical operations."""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from ..llm import CallTracker, LLMClient, LLMParseError, chat_json
from ..types import OP_TYPES, Op
from . import prompts

log = logging.getLogger(__name__)


def _str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x is not None and str(x).strip()]
    return [str(v)]


_OP_ALIASES = {
    "derived": "derive", "derivation": "derive", "add_column": "derive", "new_column": "derive",
    "normalise": "normalize", "normalized": "normalize", "normalization": "normalize",
    "normalisation": "normalize", "standardize": "normalize", "clean": "normalize",
    "filtering": "filter", "select": "filter", "select_columns": "filter",
}


def _first_key(raw: dict, *keys):
    for k in keys:
        v = raw.get(k)
        if v is not None and v != "" and v != []:
            return v
    return None


class Planner:
    def __init__(self, llm: LLMClient, tracker: Optional[CallTracker] = None, task: str = "qa"):
        self.llm = llm
        self.tracker = tracker
        self.task = prompts.check_task(task)
        self.last_sketch: str = ""
        self.last_raw: Any = None

    def plan(self, question: str, df: pd.DataFrame) -> list[Op]:
        msgs = prompts.planner_messages(question, df, task=self.task)
        try:
            reply = chat_json(self.llm, msgs, role="planner", tracker=self.tracker)
        except LLMParseError as e:  # bad output only; infra LLMError propagates
            log.warning("planner reply unusable (%s); falling back to keep-all filter", e)
            reply = {}
        self.last_raw = reply
        if isinstance(reply, list):
            reply = {"operations": reply}
        if not isinstance(reply, dict):
            reply = {}
        self.last_sketch = str(reply.get("sketch") or "")
        raw_ops = (reply.get("operations") or reply.get("ops") or reply.get("steps")
                   or reply.get("plan") or [])
        if isinstance(raw_ops, dict):
            raw_ops = [raw_ops]
        if not isinstance(raw_ops, list):
            raw_ops = []
        if not raw_ops and any(k in reply for k in ("op_type", "type")):
            raw_ops = [reply]  # a single bare operation object
        return validate_plan(raw_ops, list(df.columns))


def validate_plan(raw_ops: list, columns: list[str]) -> list[Op]:
    """Validate/repair planner operations (see SPEC). Always returns a plan ending in one filter."""
    available: list[str] = [str(c) for c in columns]
    lower = {c.lower().strip(): c for c in available}

    def resolve(name: str) -> Optional[str]:
        if name in available:
            return name
        return lower.get(name.lower().strip())

    def add_available(name: str) -> None:
        if name not in available:
            available.append(name)
            lower.setdefault(name.lower().strip(), name)

    ops: list[Op] = []
    filters: list[Op] = []
    seen: set = set()
    for raw in raw_ops:
        if not isinstance(raw, dict):
            continue
        op_type = str(_first_key(raw, "op_type", "type", "operation", "op") or "")
        op_type = op_type.lower().strip().replace(" ", "_").replace("-", "_")
        op_type = _OP_ALIASES.get(op_type, op_type)
        if op_type not in OP_TYPES:
            log.info("dropping op with unknown type %r", op_type)
            continue
        intent = str(_first_key(raw, "intent", "description", "transformation") or "").strip()
        if op_type == "filter":
            filters.append(Op("filter", [], intent or "keep columns needed by the query", None,
                              _str_list(_first_key(raw, "keep_columns", "columns",
                                                   "source_columns"))))
            continue
        srcs_raw = _str_list(_first_key(raw, "source_columns", "source_column", "columns",
                                        "column", "source", "sources", "input_columns"))
        srcs = [resolve(s) for s in srcs_raw]
        if not srcs or any(s is None for s in srcs):
            log.info("dropping %s op with unknown source columns %r", op_type, srcs_raw)
            continue
        srcs = list(dict.fromkeys(srcs))  # type: ignore[arg-type]
        if op_type == "normalize":
            for s in srcs:  # one normalize per column
                key = ("normalize", s, intent.lower())
                if key in seen:
                    continue
                seen.add(key)
                ops.append(Op("normalize", [s], intent, s, []))
        else:
            out_raw = _first_key(raw, "output_column", "new_column", "output")
            if isinstance(out_raw, (list, tuple)):
                out_raw = out_raw[0] if out_raw else ""
            out = str(out_raw or "").strip()
            if not out:
                out = f"{srcs[0]}_derived"
            key = ("derive", tuple(srcs), out)
            if key in seen:
                continue
            seen.add(key)
            ops.append(Op("derive", srcs, intent, out, []))
            add_available(out)

    used: list[str] = []
    for op in ops:
        used.extend(op.source_columns)
        if op.output_column:
            used.append(op.output_column)
    if filters:
        keep = [resolve(k) for k in filters[-1].keep_columns]
        keep = [k for k in keep if k is not None]
        # Columns produced/normalized for the question are needed by the query.
        for op in ops:
            if op.output_column and op.output_column not in keep:
                keep.append(op.output_column)
        filt = Op("filter", [], filters[-1].intent, None, keep)
    else:
        filt = Op("filter", [], "keep columns used by the operations", None, list(used))
    filt.keep_columns = list(dict.fromkeys(filt.keep_columns))
    if not filt.keep_columns:
        filt.keep_columns = list(available)
    ops.append(filt)
    return ops
