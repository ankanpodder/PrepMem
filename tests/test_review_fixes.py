"""Regression tests for bugs found in review (one or more per fix)."""
import json
import os

import pandas as pd
import pytest

from prepmem.config import Config
from prepmem.embed import EmbedError, HashingEmbedder
from prepmem.experiment import jsonl_path, run_experiment
from prepmem.llm import (CallTracker, LLMError, LLMParseError, LLMReply, MockLLM,
                         extract_json, is_infra_error)
from prepmem.memory import MemoryAgent, MemoryStore, input_signature
from prepmem.pipeline import PipelineContext, run_question
from prepmem.types import Example, Op, Step

T = "csv/x.csv"


# --------------------------------------------------------------------------- JSON extraction

def test_extract_json_prefers_object_over_scalar_list():
    assert extract_json('Step [1]: plan\n{"operations": []}') == {"operations": []}
    assert extract_json("[1, 2]") == [1, 2]  # still returned when nothing better exists
    assert extract_json('x [{"op_type": "filter"}]') == [{"op_type": "filter"}]


# --------------------------------------------------------------------------- planner

def test_planner_tolerates_field_variants():
    from prepmem.agents.planner import Planner
    df = pd.DataFrame({"Year": ["1990"], "Team": ["a"]}, dtype=object)
    reply = ('Step [1]: think.\n{"operations": [{"op_type": "Derive", "source_column": "Year", '
             '"intent": null, "output_column": ["Decade"]}, {"type": "Normalise", '
             '"columns": "team", "description": "lowercase"}]}')
    p = Planner(MockLLM(lambda m, r: reply), CallTracker())
    ops = p.plan("q", df)
    assert [(o.op_type, o.source_columns, o.output_column) for o in ops[:2]] == [
        ("derive", ["Year"], "Decade"), ("normalize", ["Team"], "Team")]
    assert ops[1].intent == "lowercase" and ops[-1].op_type == "filter"
    single = '{"op_type": "normalize", "source_columns": ["Year"], "intent": "x"}'
    ops = Planner(MockLLM(lambda m, r: single), CallTracker()).plan("q", df)
    assert ops[0].op_type == "normalize"


def test_planner_infra_error_propagates_parse_error_does_not():
    from prepmem.agents.planner import Planner
    df = pd.DataFrame({"A": ["1"]}, dtype=object)

    def down(m, r):
        raise LLMError("connection refused")
    with pytest.raises(LLMError):
        Planner(MockLLM(down), CallTracker()).plan("q", df)
    ops = Planner(MockLLM(lambda m, r: "no json here"), CallTracker()).plan("q", df)
    assert ops[-1].op_type == "filter"


# --------------------------------------------------------------------------- programmer

def test_programmer_aliases_and_flat_args():
    from prepmem.agents.programmer import validate_choice
    df = pd.DataFrame({"Attendance": ["1,000"], "Site": ["a • b"]}, dtype=object)
    op = Op("normalize", ["Attendance"], "convert to number", "Attendance")
    assert validate_choice({"function": "to_numeric", "args": {"col": "Attendance"}}, op, df) == \
        ("to_numerical", {"column": "Attendance"})
    assert validate_choice({"function": "to_numerical()", "column": "Attendance",
                            "mode": "strip"}, op, df) == \
        ("to_numerical", {"column": "Attendance", "mode": "strip"})
    op2 = Op("derive", ["Site"], "x", "S")
    name, args = validate_choice({"function": "extract",
                                  "args": {"column": "Site", "regex": "(a)"}}, op2, df)
    assert name == "extract" and args["pattern"] == "(a)"


# --------------------------------------------------------------------------- analyzer

def _analyzer(reply):
    from prepmem.agents.analyzer import Analyzer
    tr = CallTracker()
    return Analyzer(MockLLM(lambda m, r: reply), tr), tr


def test_analyzer_maps_quoted_original_column_names():
    df = pd.DataFrame({"Lives lost": ["25", "3"], "Ship": ["a", "b"]}, dtype=object)
    a, _ = _analyzer('{"sql": "SELECT SUM(\\"Lives lost\\") FROM t"}')
    assert a.answer("q", df) == ["28"]  # unmapped, SQLite would sum the literal -> 0
    a, _ = _analyzer('{"sql": "SELECT [Lives lost] FROM t WHERE `Ship` = \'b\'"}')
    assert a.answer("q", df) == ["3"]


def test_analyzer_accepts_plain_sql_and_broken_json():
    df = pd.DataFrame({"Ship": ["a", "b"]}, dtype=object)
    a, tr = _analyzer("Here you go:\n```sql\nSELECT COUNT(*) FROM t;\n```")
    assert a.answer("q", df) == ["2"] and len(tr.records) == 1
    a, _ = _analyzer('{"sql": "SELECT ship FROM t WHERE ship = "b""}')
    assert a.answer("q", df) == ["b"]


def test_analyzer_infra_error_propagates():
    from prepmem.agents.analyzer import Analyzer

    def down(m, r):
        raise LLMError("500")
    with pytest.raises(LLMError):
        Analyzer(MockLLM(down), CallTracker()).answer("q", pd.DataFrame({"A": ["1"]}))


# --------------------------------------------------------------------------- executor

def test_executor_reraises_infra_error_but_not_parse_error():
    from prepmem.agents.executor import Executor
    from prepmem.agents.programmer import Programmer
    df = pd.DataFrame({"A": ["1"]}, dtype=object)
    op = Op("normalize", ["A"], "x", "A")

    def down(m, r):
        raise LLMError("timeout")
    with pytest.raises(LLMError):
        Executor(Programmer(MockLLM(down), CallTracker())).run(op, df)
    step = Executor(Programmer(MockLLM(lambda m, r: "prose"), CallTracker())).run(op, df)
    assert not step.ok


def test_infra_classification():
    assert is_infra_error(LLMError("x")) and is_infra_error(EmbedError("x"))
    assert not is_infra_error(LLMParseError("x")) and not is_infra_error(ValueError())


# --------------------------------------------------------------------------- memory input guard

class SigExec:
    """normalize: strip '*'; derive: length of the (current) source value."""

    def __init__(self, tr):
        self.tr, self.n = tr, 0

    def run(self, op, df, feedback=None):
        self.n += 1
        self.tr.add("programmer", LLMReply(""))
        src = list(df[op.source_columns[0]])
        vals = [v.rstrip("*") for v in src] if op.op_type == "normalize" else \
            [str(len(v)) for v in src]
        return Step(op, "custom_code", {}, vals, dict(zip(src, vals)), "x", True, None, 1)


class Plan:
    def __init__(self, plans, tr):
        self.plans, self.tr = plans, tr

    def plan(self, q, df):
        self.tr.add("planner", LLMReply(""))
        return list(self.plans[q])


class LastDf:
    last_sql = last_error = None

    def __init__(self, tr):
        self.tr, self.df = tr, None

    def answer(self, q, df):
        self.tr.add("analyzer", LLMReply(""))
        self.df = df
        return []


NORM = Op("normalize", ["Year"], "strip marks", "Year")
DER = Op("derive", ["Year"], "length of year", "L")
FILT = Op("filter", [], "keep", None, ["Year", "L"])


@pytest.mark.parametrize("mode", ["exact", "prepmem", "prepmem_noconflict"])
def test_derive_not_reused_when_source_was_normalized_differently(mode):
    df = pd.DataFrame({"Year": ["1990*", "1991"]}, dtype=object)
    tr = CallTracker()
    store = MemoryStore(T)
    plans = {"q1": [NORM, DER, FILT], "q2": [DER, FILT], "q3": [NORM, DER, FILT]}
    ctx = PipelineContext(planner=Plan(plans, tr), executor=SigExec(tr), analyzer=LastDf(tr),
                          tracker=tr, check=lambda p, g: False, memory=store,
                          memory_agent=MemoryAgent(store, HashingEmbedder(),
                                                   MockLLM(lambda m, r: "{}"), tr, mode=mode))
    run_question(Example("q1", "q1", T, []), df, mode, ctx)
    assert list(ctx.analyzer.df["L"]) == ["4", "4"]
    r2 = run_question(Example("q2", "q2", T, []), df, mode, ctx)
    # stored outputs came from the normalized Year; q2's Year is raw -> must rebuild
    assert r2.decisions[0]["action"] == "build"
    assert list(ctx.analyzer.df["L"]) == ["5", "4"]
    r3 = run_question(Example("q3", "q3", T, []), df, mode, ctx)
    assert [d["action"] for d in r3.decisions] == ["reuse", "reuse"]
    assert list(ctx.analyzer.df["L"]) == ["4", "4"]


def test_input_signature_and_empty_intent():
    df = pd.DataFrame({"A": ["1", "2"]}, dtype=object)
    assert input_signature(df, ["A"]) == input_signature(df.copy(), ["A"])
    assert input_signature(df, ["A"]) != input_signature(df.assign(A=["1", "3"]), ["A"])
    assert input_signature(df, ["missing"]) is None
    store = MemoryStore(T)
    op = Op("normalize", ["A"], "", "A")
    store.add_step(Step(op, "f", {}, ["1", "2"], {}, "x", True), T, "q1")
    agent = MemoryAgent(store, HashingEmbedder(), None, CallTracker(), mode="prepmem")
    assert agent.decide(op, "q", T).action == "build"


def test_row_mismatch_fallback_not_counted_as_reuse():
    df = pd.DataFrame({"Year": ["1990*", "1991"]}, dtype=object)
    tr = CallTracker()
    store = MemoryStore(T)
    store.add_step(Step(NORM, "f", {}, ["1990"], {}, "x", True), T, "q0")  # 1 row only
    ctx = PipelineContext(planner=Plan({"q": [NORM, FILT]}, tr), executor=SigExec(tr),
                          analyzer=LastDf(tr), tracker=tr, check=lambda p, g: False,
                          memory=store, memory_agent=MemoryAgent(store, None, None, tr,
                                                                 mode="exact"))
    r = run_question(Example("q", "q", T, []), df, "exact", ctx)
    assert r.decisions[0]["action"] == "build" and "note" in r.decisions[0]


# --------------------------------------------------------------------------- experiment

TABLE = pd.DataFrame({"A": ["1", "2"]}, dtype=object)


def _smp():
    words = ["zero", "one", "two"]
    return [Example(f"e{i}", f"question {words[i]}", T, ["2"]) for i in range(3)]


def _responder(fail_role=None, fail_q=None, exc=LLMError, fail_call=None):
    n = {"calls": 0}

    def r(messages, role):
        text = "\n".join(m["content"] for m in messages)
        if role == fail_role:
            n["calls"] += 1
            if (fail_call is None or n["calls"] == fail_call) and \
                    (fail_q is None or fail_q in text):
                raise exc("server down")
        if role == "planner":
            return json.dumps({"operations": [
                {"op_type": "normalize", "source_columns": ["A"], "intent": "to number"},
                {"op_type": "filter", "keep_columns": ["A"]}]})
        if role in ("programmer", "executor_fix"):
            return json.dumps({"function": "clean_string", "args": {"column": "A",
                                                                     "mapping": {"9": "1"}}})
        if role == "analyzer":
            return json.dumps({"sql": "SELECT COUNT(*) FROM t"})
        return json.dumps({"needs_distinction": False, "same_operation": True})
    return r


def _cfg(tmp_path, conds):
    return Config(results_dir=str(tmp_path), run_name="r", backend="mock",
                  embed_backend="hashing", conditions=conds, order_seeds=[0])


def _lines(cfg, cond):
    p = jsonl_path(cfg.run_dir, cond, 0)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


@pytest.mark.parametrize("role", ["planner", "programmer", "analyzer"])
def test_infra_failure_aborts_without_writing_and_resume_reruns(tmp_path, role):
    cfg = _cfg(tmp_path, ["none"])
    kw = dict(sample=_smp(), embedder=HashingEmbedder(), table_loader=lambda t: TABLE.copy())
    with pytest.raises(LLMError):
        # 2nd call of that role = question e1 (programmer prompts do not contain the question)
        run_experiment(cfg, llm=MockLLM(_responder(role, fail_call=2)), **kw)
    assert [r["example_id"] for r in _lines(cfg, "none")] == ["e0"]
    run_experiment(cfg, llm=MockLLM(_responder()), **kw)
    rows = _lines(cfg, "none")
    assert [r["example_id"] for r in rows] == ["e0", "e1", "e2"]
    assert all(r["correct"] and not r["error"] for r in rows)


def test_parse_error_stays_per_question(tmp_path):
    cfg = _cfg(tmp_path, ["none"])
    run_experiment(cfg, sample=_smp(), llm=MockLLM(_responder("analyzer", "question one",
                                                              LLMParseError)),
                   embedder=HashingEmbedder(), table_loader=lambda t: TABLE.copy())
    rows = _lines(cfg, "none")
    assert len(rows) == 3 and not rows[1]["correct"] and rows[1]["error"]


def test_memory_judge_and_embedder_failures_abort(tmp_path):
    # mapping {"1": "x", "2": "x"} creates a merged group -> the judge is consulted
    def resp(messages, role):
        if role == "programmer":
            return json.dumps({"function": "clean_string",
                               "args": {"column": "A", "mapping": {"1": "x", "2": "x"}}})
        return _responder("memory_judge")(messages, role)
    cfg = _cfg(tmp_path, ["prepmem"])
    kw = dict(sample=_smp(), table_loader=lambda t: TABLE.copy())
    with pytest.raises(LLMError):
        run_experiment(cfg, llm=MockLLM(resp), embedder=HashingEmbedder(), **kw)
    assert [r["example_id"] for r in _lines(cfg, "prepmem")] == ["e0"]

    class DeadEmbedder(HashingEmbedder):
        def _embed_batch(self, texts):
            raise EmbedError("ollama embed down")
    plans = {"n": 0}

    def resp2(messages, role):  # 2nd question uses a different intent -> semantic lookup
        if role == "planner":
            plans["n"] += 1
            return json.dumps({"operations": [{"op_type": "normalize", "source_columns": ["A"],
                                               "intent": f"variant {plans['n']}"}]})
        return _responder()(messages, role)
    cfg2 = Config(results_dir=str(tmp_path), run_name="r2", backend="mock",
                  embed_backend="hashing", conditions=["prepmem"], order_seeds=[0])
    with pytest.raises(EmbedError):
        run_experiment(cfg2, llm=MockLLM(resp2), embedder=DeadEmbedder(), **kw)
    assert [r["example_id"] for r in _lines(cfg2, "prepmem")] == ["e0"]


def test_partial_last_line_is_terminated_on_resume(tmp_path):
    cfg = _cfg(tmp_path, ["none"])
    kw = dict(sample=_smp(), llm=MockLLM(_responder()), embedder=HashingEmbedder(),
              table_loader=lambda t: TABLE.copy())
    run_experiment(cfg, **kw)
    p = jsonl_path(cfg.run_dir, "none", 0)
    lines = open(p).read().splitlines()
    with open(p, "w") as f:  # crash in the middle of writing e2
        f.write(lines[0] + "\n" + lines[1] + "\n" + lines[2][:30])
    run_experiment(cfg, **kw)
    ids = []
    for l in open(p):
        try:
            ids.append(json.loads(l)["example_id"])
        except ValueError:
            pass
    assert sorted(ids) == ["e0", "e1", "e2"]


def test_llm_latency_logged_and_reported(tmp_path):
    cfg = _cfg(tmp_path, ["none", "exact"])
    run_experiment(cfg, sample=_smp(), llm=MockLLM(_responder()), embedder=HashingEmbedder(),
                   table_loader=lambda t: TABLE.copy())
    rows = _lines(cfg, "none")
    assert all("llm_latency_s" in r and "cache_hits" in r for r in rows)
    from prepmem.analysis import analyze
    out = analyze(cfg.run_dir)
    assert "mean_llm_latency_s" in out["metrics"]["none"]
    md = open(os.path.join(cfg.run_dir, "report", "summary.md")).read()
    assert "LLM latency s" in md and "not comparable" in md


def test_config_help_lists_script_flags(capsys):
    import argparse
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--run-dir", default="")
    with pytest.raises(SystemExit):
        Config.from_env_and_args(["--help"], env={}, parents=[extra])
    assert "--run-dir" in capsys.readouterr().out
    cfg = Config.from_env_and_args(["--run-dir", "x", "--backend", "mock"], env={},
                                   parents=[extra])
    assert cfg.backend == "mock"
