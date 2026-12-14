"""Pipeline tests with small fakes (no LLM, no network)."""
import json
import os

import pandas as pd
import pytest

from prepmem.embed import HashingEmbedder
from prepmem.llm import CallTracker, LLMReply, MockLLM
from prepmem.memory import MemoryAgent, MemoryStore
from prepmem.pipeline import PipelineContext, run_question
from prepmem.types import Example, Op, Step

T = "csv/t.csv"


def table():
    return pd.DataFrame({"Player": ["a", "b", "c", "d"],
                         "Surface": ["hard", "hard (i)", "clay", "hard (i)"],
                         "Year": ["1990", "1991", "1992", "1993"]}, dtype=object)


def fake_apply(df, step):
    out = df.copy()
    col = step.op.output_column or step.op.source_columns[0]
    out[col] = step.output_values
    return out


def fake_filter(df, keep):
    return df[keep].copy()


class FakePlanner:
    def __init__(self, plans, tracker):
        self.plans, self.tracker, self.n = plans, tracker, 0

    def plan(self, question, df):
        self.n += 1
        self.tracker.add("planner", LLMReply(text=""))
        return [Op(**o) for o in self.plans[question]]


class FakeExecutor:
    """Normalize Surface: merges 'hard (i)' -> 'hard' unless feedback asks otherwise."""

    def __init__(self, tracker):
        self.tracker, self.n, self.feedbacks = tracker, 0, []

    def run(self, op, df, feedback=None):
        self.n += 1
        self.feedbacks.append(feedback)
        self.tracker.add("programmer", LLMReply(text=""))
        col = op.source_columns[0]
        if op.op_type == "normalize" and col == "Surface":
            m = {v: (v if feedback else v.replace(" (i)", "")) for v in df[col].unique()}
            vals = [m[v] for v in df[col]]
        elif op.op_type == "derive":
            vals = [str(int(v) + 1) for v in df[col]]
            m = {}
        else:
            vals, m = list(df[col]), {v: v for v in df[col]}
        return Step(op=op, function="clean_string", args={"column": col}, output_values=vals,
                    value_mapping=m, code_repr="fake", ok=True, n_llm_calls=1)


class FakeAnalyzer:
    """Scripted analyzer: computes answers with pandas from the given df."""

    def __init__(self, tracker):
        self.tracker, self.last_sql, self.last_error, self.seen = tracker, None, None, []

    def answer(self, question, df):
        self.tracker.add("analyzer", LLMReply(text=""))
        self.seen.append(list(df.columns))
        self.last_sql = "SELECT fake"
        if question.startswith("count hard (i)"):
            return [str(int((df["Surface"] == "hard (i)").sum()))]
        if question.startswith("count hard"):
            return [str(int((df["Surface"] == "hard").sum()))]
        if question.startswith("max year"):
            return [str(max(int(x) for x in df["Year"]))]
        if question == "boom":
            raise RuntimeError("analyzer exploded")
        return []


SURF = {"op_type": "normalize", "source_columns": ["Surface"], "intent": "normalize surface",
        "output_column": "Surface"}
YEARP1 = {"op_type": "derive", "source_columns": ["Year"], "intent": "year plus one",
          "output_column": "next_year"}


def filt(cols):
    return {"op_type": "filter", "source_columns": [], "intent": "keep", "keep_columns": cols}


PLANS = {
    "count hard": [SURF, filt(["Surface"])],
    "count hard (i)": [SURF, filt(["Surface"])],
    "count hard again": [SURF, filt(["Surface"])],
    "max year": [filt(["Year"])],
    "derive": [YEARP1, filt(["Player"])],
    "boom": [filt(["Player"])],
}


class Judge:
    def __init__(self, needs):
        self.needs, self.n = needs, 0

    def __call__(self, messages, role):
        self.n += 1
        return json.dumps({"needs_distinction": self.needs, "same_operation": True, "reason": ""})


def make_ctx(condition, judge_needs=False, store=None, naive=None):
    tr = CallTracker()
    store = store if store is not None else MemoryStore(T)
    judge = Judge(judge_needs)
    agent = None
    if condition in ("exact", "prepmem", "prepmem_noconflict"):
        agent = MemoryAgent(store, HashingEmbedder(), MockLLM(judge), tr, mode=condition)
    ctx = PipelineContext(planner=FakePlanner(PLANS, tr), executor=FakeExecutor(tr),
                          analyzer=FakeAnalyzer(tr), tracker=tr,
                          check=lambda p, g: p == g, memory=store if agent else None,
                          memory_agent=agent, naive_cache=naive if naive is not None else {},
                          apply_step=fake_apply, filter_columns=fake_filter)
    return ctx, judge


def ex(i, q, gold):
    return Example(id=f"e{i}", question=q, table_id=T, answers=gold)


def test_none_builds_everything_and_starts_from_original():
    df = table()
    ctx, _ = make_ctx("none")
    r1 = run_question(ex(1, "count hard", ["3"]), df, "none", ctx)
    r2 = run_question(ex(2, "count hard (i)", ["2"]), df, "none", ctx)
    assert r1.correct  # merged -> 3 hard
    assert not r2.correct  # merged again, 0 hard (i) (AutoPrep behaviour)
    assert ctx.executor.n == 2
    assert list(df["Surface"]) == ["hard", "hard (i)", "clay", "hard (i)"]  # original untouched
    assert r1.llm_calls_by_role == {"planner": 1, "programmer": 1, "analyzer": 1}
    assert r1.sql == "SELECT fake" and r1.steps[0]["reused"] is False
    assert r1.steps[-1]["function"] == "filter_columns"
    assert r1.plan[0]["op_type"] == "normalize"


def test_exact_reuse_costs_no_programmer_calls():
    df = table()
    ctx, _ = make_ctx("exact")
    run_question(ex(1, "count hard", ["3"]), df, "exact", ctx)
    r = run_question(ex(2, "count hard again", ["3"]), df, "exact", ctx)
    assert ctx.executor.n == 1
    assert r.correct and r.steps[0]["reused"] is True
    assert r.decisions[0]["action"] == "reuse"
    assert "programmer" not in r.llm_calls_by_role
    assert len(ctx.memory) == 1


def test_prepmem_rule_a_conflict_rebuilds_with_feedback_and_versions():
    df = table()
    ctx, judge = make_ctx("prepmem", judge_needs=False)
    run_question(ex(1, "count hard", ["3"]), df, "prepmem", ctx)
    r = run_question(ex(2, "count hard (i)", ["2"]), df, "prepmem", ctx)
    assert r.decisions[0]["action"] == "conflict_rebuild"
    assert r.correct  # rebuilt without merging
    assert ctx.executor.feedbacks[-1]
    assert len(ctx.memory) == 2  # new record version
    # a later "hard (i)" question finds the newest version, which has no merge -> reuse
    r3 = run_question(ex(3, "count hard (i)", ["2"]), df, "prepmem", ctx)
    assert r3.decisions[0]["action"] == "reuse" and r3.correct


def test_exact_mode_harm_when_merge_reused():
    df = table()
    ctx, _ = make_ctx("exact")
    run_question(ex(1, "count hard", ["3"]), df, "exact", ctx)
    r = run_question(ex(2, "count hard (i)", ["2"]), df, "exact", ctx)
    assert r.decisions[0]["action"] == "reuse" and not r.correct


def test_filter_never_reused_in_pipeline():
    df = table()
    ctx, _ = make_ctx("prepmem")
    run_question(ex(1, "max year", ["1993"]), df, "prepmem", ctx)
    r = run_question(ex(2, "max year", ["1993"]), df, "prepmem", ctx)
    assert r.decisions == []  # filters do not go through memory
    assert len(ctx.memory) == 0
    assert r.correct


def test_naive_reuses_filtered_table_and_breaks():
    df = table()
    ctx, _ = make_ctx("naive")
    r1 = run_question(ex(1, "count hard", ["3"]), df, "naive", ctx)
    assert r1.correct and T in ctx.naive_cache
    assert list(ctx.naive_cache[T].columns) == ["Surface"]
    r2 = run_question(ex(2, "max year", ["1993"]), df, "naive", ctx)
    assert ctx.planner.n == 1  # planner skipped on hit
    assert r2.decisions[0]["action"] == "naive_reuse"
    assert r2.llm_calls_by_role == {"analyzer": 1}
    assert not r2.correct and r2.error  # Year column was dropped by the first filter
    assert r2.predicted == []


def test_derived_column_kept_by_filter():
    df = table()
    ctx, _ = make_ctx("none")
    run_question(ex(1, "derive", []), df, "none", ctx)
    assert ctx.analyzer.seen[-1] == ["Player", "next_year"]


def test_exceptions_are_caught():
    ctx, _ = make_ctx("none")
    r = run_question(ex(1, "boom", ["x"]), table(), "none", ctx)
    assert r.correct is False and r.predicted == [] and "exploded" in r.error


def test_unknown_question_in_planner_is_caught():
    ctx, _ = make_ctx("prepmem")
    r = run_question(ex(1, "not in plans", ["x"]), table(), "prepmem", ctx)
    assert r.error and "KeyError" in r.error and r.wall_time_s >= 0
