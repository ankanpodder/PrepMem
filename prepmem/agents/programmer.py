"""Programmer: picks one pool function + arguments for a logical operation (tool-augmented)."""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from ..functions import MULTI_COLUMN, POOL_DOC, REGISTRY, function_params
from ..llm import CallTracker, LLMClient, chat_json
from ..types import Op
from . import prompts

log = logging.getLogger(__name__)


class ProgrammerError(ValueError):
    """The LLM's choice is unusable (unknown/forbidden function, bad args)."""


class Programmer:
    def __init__(self, llm: LLMClient, tracker: Optional[CallTracker] = None):
        self.llm = llm
        self.tracker = tracker
        self.last_raw: Any = None

    def write(self, op: Op, df: pd.DataFrame, feedback: Optional[str] = None,
              hint: Optional[str] = None) -> tuple[str, dict]:
        """One LLM call (role "programmer", or "executor_fix" when ``feedback`` -- the
        diagnosis of a failed attempt -- is given). ``hint`` is an extra instruction
        for a first attempt (e.g. from a memory conflict) and keeps role "programmer".

        Raises LLMParseError / ProgrammerError when the reply is unusable.
        """
        role = "executor_fix" if feedback else "programmer"
        msgs = prompts.programmer_messages(op, df, POOL_DOC, feedback, hint)
        reply = chat_json(self.llm, msgs, role=role, tracker=self.tracker)
        self.last_raw = reply
        return validate_choice(reply, op, df)


# Common LLM misnamings (tolerated silently).
FUNCTION_ALIASES = {
    "to_numeric": "to_numerical", "to_number": "to_numerical", "numerical": "to_numerical",
    "to_float": "to_numerical", "to_int": "to_numerical", "parse_number": "to_numerical",
    "format_date": "format_datetime", "to_datetime": "format_datetime",
    "parse_date": "format_datetime", "datetime": "format_datetime",
    "regex_extract": "extract", "extract_regex": "extract", "regex": "extract",
    "map_boolean": "map_to_boolean", "to_boolean": "map_to_boolean",
    "concat": "concatenate", "replace": "clean_string", "map_values": "clean_string",
    "code": "custom_code", "lambda": "custom_code", "calc": "calculate",
}
ARG_ALIASES = {
    "col": "column", "column_name": "column", "source_column": "column", "source": "column",
    "input_column": "column",
    "cols": "columns", "column_names": "columns", "source_columns": "columns",
    "regex": "pattern", "regex_pattern": "pattern", "group_index": "group",
    "format": "out_format", "output_format": "out_format", "date_format": "out_format",
    "fmt": "out_format",
    "values": "true_values", "true_value": "true_values",
    "separator": "sep", "delimiter": "sep",
    "expr": "expression", "formula": "expression",
    "lambda": "code", "python": "code", "expression_code": "code",
    "replacements": "mapping", "map": "mapping", "value_mapping": "mapping",
    "keep": "keep_columns", "columns_to_keep": "keep_columns",
}
_META_KEYS = {"function", "name", "args", "arguments", "reason", "explanation", "thought",
              "rationale", "output_column"}


def validate_choice(reply: Any, op: Op, df: pd.DataFrame) -> tuple[str, dict]:
    if isinstance(reply, list) and reply and isinstance(reply[0], dict):
        reply = reply[0]
    if not isinstance(reply, dict):
        raise ProgrammerError("reply must be a JSON object {\"function\": ..., \"args\": {...}}")
    name = str(reply.get("function") or reply.get("name") or reply.get("function_name")
               or "").strip()
    if "(" in name:
        name = name.split("(", 1)[0].strip()
    if name.startswith("functions."):
        name = name[len("functions."):]
    if name not in REGISTRY:
        name = FUNCTION_ALIASES.get(name.lower(), name.lower())
    if name not in REGISTRY:
        raise ProgrammerError(f"unknown function {name!r}; choose one of {sorted(REGISTRY)}")
    if op.op_type in ("derive", "normalize") and name == "filter_columns":
        raise ProgrammerError(f"filter_columns cannot implement a {op.op_type} operation")
    if op.op_type == "filter" and name != "filter_columns":
        raise ProgrammerError("a filter operation must use filter_columns")
    args = reply.get("args")
    if args is None:
        args = reply.get("arguments")
    if args is None:  # arguments given at top level next to "function"
        args = {k: v for k, v in reply.items() if k not in _META_KEYS}
    if isinstance(args, str):
        try:
            import json as _json
            args = _json.loads(args)
        except ValueError:
            pass
    if not isinstance(args, dict):
        raise ProgrammerError("args must be a JSON object")
    params = function_params(name)
    args = dict(args)
    for k in list(args):
        a = ARG_ALIASES.get(k)
        if k not in params and a in params and a not in args:
            args[a] = args.pop(k)
    unknown = [k for k in args if k not in params]
    if unknown:
        log.info("dropping unknown args %s for %s", unknown, name)
    args = {k: v for k, v in args.items() if k in params}
    cols = list(df.columns)
    srcs = [c for c in op.source_columns if c in cols]
    if "column" in params:
        col = args.get("column")
        if isinstance(col, list) and len(col) == 1:
            col = col[0]
        if not isinstance(col, str) or col not in cols:
            if not srcs:
                raise ProgrammerError(f"column {col!r} not found in table")
            col = srcs[0]
        args["column"] = col
    if "columns" in params:
        c = args.get("columns")
        if isinstance(c, str):
            c = [c]
        if not c and name in MULTI_COLUMN:
            c = list(srcs)
        if c is not None:
            args["columns"] = [str(x) for x in c]
    if name == "filter_columns" and not args.get("keep_columns"):
        args["keep_columns"] = list(op.keep_columns)
    return name, args
