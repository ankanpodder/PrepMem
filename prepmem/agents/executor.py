"""Executor: runs a Programmer's choice, feeds errors back for one fix attempt, applies steps."""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from ..functions import REGISTRY, filter_columns, _cell, _mapping
from ..llm import is_infra_error
from ..types import Op, Step

log = logging.getLogger(__name__)

EMPTY_THRESHOLD = 0.5
MAX_FAILED_SHOWN = 8


def code_repr(function: str, args: dict) -> str:
    inner = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{function}(df{', ' if inner else ''}{inner})"


def _source_rows(op: Op, df: pd.DataFrame) -> list[list[str]]:
    cols = [c for c in op.source_columns if c in df.columns]
    return [[_cell(v) for v in df[c].tolist()] for c in cols]


def empty_diagnosis(op: Op, df: pd.DataFrame, outputs: list) -> tuple[float, Optional[str]]:
    """Share of empty outputs among rows with a non-empty source value, plus a message
    if it exceeds EMPTY_THRESHOLD."""
    srcs = _source_rows(op, df)
    n = len(outputs)
    relevant = [i for i in range(n) if not srcs or any(s[i].strip() for s in srcs)]
    if not relevant:
        return 0.0, None
    failed = [i for i in relevant if str(outputs[i]).strip() == ""]
    frac = len(failed) / len(relevant)
    if frac <= EMPTY_THRESHOLD:
        return frac, None
    vals: list[str] = []
    for i in failed:
        v = " | ".join(s[i] for s in srcs) if srcs else ""
        if v not in vals:
            vals.append(v)
        if len(vals) >= MAX_FAILED_SHOWN:
            break
    return frac, f"{round(frac * 100)}% of outputs are empty; values that failed: {vals}"


class Executor:
    def __init__(self, programmer=None, max_retries: int = 1):
        self.programmer = programmer
        self.max_retries = max_retries

    def run(self, op: Op, df: pd.DataFrame, programmer=None, feedback: Optional[str] = None) -> Step:
        """Build one step. ``feedback`` (optional) is an extra instruction for the FIRST
        programmer call (role stays "programmer"); retry calls use role "executor_fix"."""
        prog = programmer or self.programmer
        hint = feedback
        if op.op_type == "filter":
            args = {"keep_columns": list(op.keep_columns)}
            return Step(op=op, function="filter_columns", args=args, output_values=[],
                        value_mapping={}, code_repr=code_repr("filter_columns", args), ok=True,
                        error=None, n_llm_calls=0)
        if prog is None:
            raise ValueError("Executor needs a Programmer")
        tracker = getattr(prog, "tracker", None)
        n0 = len(tracker.records) if tracker is not None else 0
        writes = 0
        feedback = None
        last_error: Optional[str] = None
        partial: Optional[tuple[str, dict, list]] = None  # ran, but too many empties
        for attempt in range(1 + max(0, self.max_retries)):
            writes += 1
            try:
                if hint and feedback is None:
                    fn, args = prog.write(op, df, feedback=None, hint=hint)
                else:
                    fb = f"{feedback}\nAlso remember: {hint}" if hint and feedback else feedback
                    fn, args = prog.write(op, df, feedback=fb)
            except Exception as e:  # LLMParseError, ProgrammerError
                if is_infra_error(e):
                    raise  # server/connection failure: abort, do not record a failed step
                last_error = f"invalid function choice: {type(e).__name__}: {e}"
                feedback = f"Problem: {last_error}"
                log.info("attempt %d: %s", attempt + 1, last_error)
                continue
            rep = code_repr(fn, args)
            try:
                outputs, _ = REGISTRY[fn](df, **args)
                if isinstance(outputs, pd.DataFrame):
                    raise ValueError(f"{fn} returns a table, not a column")
                outputs = ["" if v is None else str(v) for v in outputs]
                if len(outputs) != len(df):
                    raise ValueError(f"produced {len(outputs)} values for {len(df)} rows")
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                feedback = f"Previous attempt: {rep}\nIt raised an error: {last_error}"
                log.info("attempt %d failed: %s", attempt + 1, last_error)
                continue
            _, diag = empty_diagnosis(op, df, outputs)
            if diag is None:
                return self._step(op, df, fn, args, outputs, True, None, tracker, n0, writes)
            last_error = diag
            partial = (fn, args, outputs)
            feedback = f"Previous attempt: {rep}\nProblem: {diag}"
            log.info("attempt %d: %s", attempt + 1, diag)
        # every attempt failed
        srcs = _source_rows(op, df)
        if partial is not None:
            fn, args, outputs = partial
            if op.op_type == "normalize" and srcs:
                # keep the original value where the conversion produced nothing
                outputs = [o if o.strip() else srcs[0][i] for i, o in enumerate(outputs)]
            return self._step(op, df, fn, args, outputs, False, last_error, tracker, n0, writes)
        if op.op_type == "normalize" and srcs:
            outputs = list(srcs[0])
        else:
            outputs = [""] * len(df)
        return self._step(op, df, "", {}, outputs, False, last_error, tracker, n0, writes)

    @staticmethod
    def _step(op, df, fn, args, outputs, ok, error, tracker, n0, writes) -> Step:
        srcs = _source_rows(op, df)
        mapping = _mapping(srcs[0], outputs) if len(srcs) == 1 else {}
        n_calls = (len(tracker.records) - n0) if tracker is not None else writes
        return Step(op=op, function=fn, args=dict(args), output_values=list(outputs),
                    value_mapping=mapping, code_repr=code_repr(fn, args) if fn else "(failed)",
                    ok=ok, error=error, n_llm_calls=n_calls)


def apply_step(df: pd.DataFrame, step: Step) -> pd.DataFrame:
    """Apply an executed step to a table, returning a new DataFrame (input untouched).

    normalize: overwrite the source column; derive: add/overwrite output_column;
    filter: keep only keep_columns (functions.filter_columns).
    """
    op = step.op
    if op.op_type == "filter":
        keep = step.args.get("keep_columns") if step.args else None
        return filter_columns(df, keep if keep else op.keep_columns)
    if len(step.output_values) != len(df):
        raise ValueError(f"step has {len(step.output_values)} values for a table of {len(df)} rows")
    if op.op_type == "normalize":
        target = op.output_column or (op.source_columns[0] if op.source_columns else None)
    else:
        target = op.output_column
    if not target:
        raise ValueError(f"{op.op_type} step has no target column")
    out = df.copy()
    out[target] = [_cell(v) for v in step.output_values]
    return out
