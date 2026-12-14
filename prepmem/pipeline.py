"""Answer one question under one condition.

Conditions (see SPEC):
* none               -- plan, build every derive/normalize, filter, analyze.
* naive              -- reuse the whole prepared (filtered) table of an earlier question
                        on the same table, skipping planner/executor; else like none and
                        store the prepared table.
* exact              -- memory with exact-key reuse only.
* prepmem            -- exact + semantic (+judge) reuse with the conflict check.
* prepmem_noconflict -- prepmem without the conflict check.

Every question starts from the ORIGINAL table. Reused steps are re-applied by
building a ``Step`` from the stored record's ``output_values`` and calling
``apply_step``. Successfully built steps are stored in memory (memory conditions).
The filter is applied last; output columns created by derive steps of this
question are always kept (a filter dropping a column the question just derived is
treated as a planner slip).
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .llm import is_infra_error
from .memory import MemoryAgent, MemoryStore, input_signature, step_from_record
from .types import CONDITIONS, Example, Op, QAResult, Step

log = logging.getLogger(__name__)

MEMORY_CONDITIONS = ("exact", "prepmem", "prepmem_noconflict")


def _default_apply_step(df, step):
    from .agents.executor import apply_step
    return apply_step(df, step)


def _default_filter_columns(df, keep):
    from .functions import filter_columns
    return filter_columns(df, keep)


@dataclass
class PipelineContext:
    planner: Any
    executor: Any
    analyzer: Any
    tracker: Any
    check: Callable[[list, list], bool]
    memory: Optional[MemoryStore] = None
    memory_agent: Optional[MemoryAgent] = None
    naive_cache: dict = field(default_factory=dict)
    position: int = 0
    order_seed: Optional[int] = None
    apply_step: Callable = _default_apply_step
    filter_columns: Callable = _default_filter_columns


def _short_args(args: dict, limit: int = 1500) -> dict:
    try:
        s = json.dumps(args, ensure_ascii=False, default=str)
    except Exception:
        return {"repr": repr(args)[:limit]}
    if len(s) <= limit:
        return json.loads(s)
    return {"truncated_json": s[:limit] + "..."}


def step_summary(step: Step, reused: bool, action: str) -> dict:
    return {
        "op": step.op.to_dict(),
        "function": step.function,
        "args": _short_args(step.args or {}),
        "code_repr": (step.code_repr or "")[:500],
        "ok": bool(step.ok),
        "error": (str(step.error)[:500] if step.error else None),
        "n_llm_calls": int(step.n_llm_calls or 0),
        "reused": reused,
        "action": action,
        "n_merged_groups": _n_groups(step.value_mapping),
    }


def _n_groups(mapping) -> int:
    from .memory import merged_groups
    return len(merged_groups(mapping or {}))


def _run_executor(executor, op: Op, df, feedback: Optional[str]):
    if feedback:
        try:
            return executor.run(op, df, feedback=feedback)
        except TypeError:
            pass
    return executor.run(op, df)


def prepare_table(example: Example, df, condition: str, ctx: PipelineContext,
                  plan: list[Op], steps_out: list, decisions_out: list):
    """Apply the plan to a copy of the original df under the given condition."""
    work = df.copy()
    use_memory = condition in MEMORY_CONDITIONS and ctx.memory_agent is not None
    filters: list[Op] = []
    derived_cols: list[str] = []
    for op in plan:
        if op.op_type == "filter":
            filters.append(op)
            continue
        sig = input_signature(work, op.source_columns) if use_memory else None
        if use_memory:
            dec = ctx.memory_agent.decide(op, example.question, example.table_id,
                                          input_sig=sig)
        else:
            dec = None
        if dec is not None:
            decisions_out.append(dec.to_dict())
        if dec is not None and dec.action == "reuse" and dec.record is not None \
                and len(dec.record.output_values) == len(work):
            step = step_from_record(op, dec.record)
            work = ctx.apply_step(work, step)
            steps_out.append(step_summary(step, True, "reuse"))
            if op.op_type == "derive" and step.op.output_column:
                derived_cols.append(step.op.output_column)
            continue
        action = dec.action if dec is not None else "build"
        if dec is not None and dec.action == "reuse":  # row-count mismatch safeguard
            action = "build"
            decisions_out[-1]["action"] = "build"  # do not count as a reuse in the metrics
            decisions_out[-1]["note"] = "record row count mismatch; rebuilt"
        feedback = None
        if action == "conflict_rebuild" and dec is not None and dec.record is not None:
            feedback = ("Do not merge raw values that the question needs to distinguish; "
                        f"reason: {dec.reason}")
        step = _run_executor(ctx.executor, op, work, feedback)
        # Failed steps still carry best-effort outputs (original values / empties); apply
        # them so later SQL finds the column, but never store them in memory.
        if len(step.output_values) == len(work):
            work = ctx.apply_step(work, step)
            if op.op_type == "derive" and step.op.output_column:
                derived_cols.append(step.op.output_column)
        if step.ok and use_memory and ctx.memory is not None:
            ctx.memory.add_step(step, example.table_id, example.id, input_sig=sig)
        steps_out.append(step_summary(step, False, action))
    # filter last (at most one expected; use the last one if several)
    if filters:
        fop = filters[-1]
        keep = [c for c in fop.keep_columns if c in work.columns]
        for c in derived_cols:
            if c in work.columns and c not in keep:
                keep.append(c)
        if keep:
            work = ctx.filter_columns(work, keep)
        steps_out.append({"op": fop.to_dict(), "function": "filter_columns",
                          "args": {"keep_columns": keep}, "code_repr": f"filter_columns({keep})",
                          "ok": True, "error": None, "n_llm_calls": 0, "reused": False,
                          "action": "build", "n_merged_groups": 0})
    return work


def run_question(example: Example, df, condition: str, ctx: PipelineContext) -> QAResult:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    tracker = ctx.tracker
    tracker.begin_question()
    t0 = time.time()
    res = QAResult(condition=condition, example_id=example.id, table_id=example.table_id,
                   question=example.question, gold=list(example.answers), predicted=[],
                   correct=False, order_seed=ctx.order_seed, position=ctx.position)
    for attr in ("last_sql", "last_error"):  # avoid stale values from the previous question
        if hasattr(ctx.analyzer, attr):
            try:
                setattr(ctx.analyzer, attr, None)
            except Exception:
                pass
    try:
        if condition == "naive" and example.table_id in ctx.naive_cache:
            prepared = ctx.naive_cache[example.table_id]
            res.decisions.append({"action": "naive_reuse", "match_kind": None,
                                  "reason": "reused prepared table of an earlier question",
                                  "columns": list(prepared.columns)})
            pred = ctx.analyzer.answer(example.question, prepared.copy())
        else:
            plan = list(ctx.planner.plan(example.question, df))
            res.plan = [op.to_dict() for op in plan]
            prepared = prepare_table(example, df, condition, ctx, plan, res.steps, res.decisions)
            if condition == "naive":
                ctx.naive_cache[example.table_id] = prepared.copy()
            pred = ctx.analyzer.answer(example.question, prepared)
        res.predicted = [str(p) for p in (pred or [])]
        res.correct = bool(ctx.check(res.predicted, res.gold))
        err = getattr(ctx.analyzer, "last_error", None)
        if err:
            res.error = f"analyzer: {str(err)[:500]}"
    except Exception as e:  # never crash the run ... except on infrastructure failures
        if is_infra_error(e):
            log.error("question %s (%s): infrastructure failure, aborting: %s",
                      example.id, condition, e)
            raise
        log.warning("question %s (%s) failed: %s", example.id, condition, e)
        res.error = f"{type(e).__name__}: {e}"[:500] + "\n" + traceback.format_exc()[-1500:]
        res.predicted = []
        res.correct = False
    res.sql = getattr(ctx.analyzer, "last_sql", None)
    snap = tracker.snapshot()
    res.llm_calls = snap.get("llm_calls", 0)
    res.llm_calls_by_role = snap.get("llm_calls_by_role", {})
    res.prompt_tokens = snap.get("prompt_tokens", 0)
    res.completion_tokens = snap.get("completion_tokens", 0)
    # Not QAResult fields (types.py is frozen); experiment.py adds them to the JSONL line.
    res.llm_latency_s = snap.get("llm_latency_s", 0.0)  # type: ignore[attr-defined]
    res.cache_hits = snap.get("cache_hits", 0)  # type: ignore[attr-defined]
    res.wall_time_s = round(time.time() - t0, 4)
    return res
