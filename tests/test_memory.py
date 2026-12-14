import json

import pytest

from prepmem.embed import HashingEmbedder
from prepmem.llm import CallTracker, MockLLM
from prepmem.memory import (MemoryAgent, MemoryStore, merged_groups, normalize_intent, rule_a,
                            step_from_record)
from prepmem.types import Op, Step

T = "csv/1.csv"


def mk_step(op, values, mapping, function="clean_string"):
    return Step(op=op, function=function, args={"column": op.source_columns[0]},
                output_values=values, value_mapping=mapping, code_repr="x", ok=True)


def surface_store():
    store = MemoryStore(T)
    op = Op("normalize", ["Surface"], "Normalize surface names", "Surface")
    vals = ["hard", "hard", "clay", "grass"]
    mapping = {"hard": "hard", "hard (i)": "hard", "clay": "clay", "grass": "grass"}
    store.add_step(mk_step(op, vals, mapping), T, "q1")
    return store, op


class Judge:
    """Scripted MockLLM responder that counts calls per kind."""

    def __init__(self, needs=False, same=True):
        self.needs, self.same = needs, same
        self.n_conflict, self.n_same = 0, 0

    def __call__(self, messages, role):
        assert role == "memory_judge"
        text = messages[-1]["content"]
        if "needs_distinction" in text:
            self.n_conflict += 1
            return json.dumps({"needs_distinction": self.needs, "reason": "scripted"})
        self.n_same += 1
        return json.dumps({"same_operation": self.same})


def agent(store, mode="prepmem", judge=None, **kw):
    judge = judge or Judge()
    llm = MockLLM(judge)
    return MemoryAgent(store, HashingEmbedder(512), llm, CallTracker(), mode=mode, **kw), judge


def test_normalize_intent():
    assert normalize_intent("Convert the  Date-column to %Y-%m-%d!") == \
        normalize_intent("cast date to %Y-%m-%d")
    assert normalize_intent("Turn values into numbers") == "convert to number"
    assert normalize_intent("") == ""


def test_merged_groups():
    assert merged_groups({"a": "x", "b": "x", "c": "y"}) == [["a", "b"]]
    assert merged_groups({"a": "a"}) == []
    assert merged_groups({}) == []


def test_store_versions_newest_first():
    store, op = surface_store()
    store.add_step(mk_step(op, ["h"] * 4, {"hard": "h"}), T, "q2")
    recs = store.find_exact_all(T, "normalize", ["Surface"], normalize_intent(op.intent))
    assert [r.question_id for r in recs] == ["q2", "q1"]
    assert store.find_exact(T, "normalize", ["Surface"], normalize_intent(op.intent)).question_id == "q2"
    assert store.candidates(T, "normalize", ["Other"]) == []
    assert [r.created_order for r in store.records()] == [0, 1]


def test_filter_never_reused():
    store, _ = surface_store()
    a, _ = agent(store)
    d = a.decide(Op("filter", [], "keep", None, ["Surface"]), "q", T)
    assert d.action == "build"


def test_exact_mode_reuses_without_conflict_check():
    store, op = surface_store()
    a, j = agent(store, mode="exact")
    d = a.decide(Op("normalize", ["Surface"], "normalize the surface names", "Surface"),
                 "How many hard (i) matches?", T)
    assert d.action == "reuse" and d.match_kind == "exact"
    assert j.n_conflict == 0
    # different intent -> no reuse in exact mode
    d2 = a.decide(Op("normalize", ["Surface"], "map surfaces to court type", "Surface"), "q", T)
    assert d2.action == "build"


def test_rule_a_fires_on_literal_mention():
    store, op = surface_store()
    a, j = agent(store)
    d = a.decide(op, "How many matches were played on hard (i)?", T)
    assert d.action == "conflict_rebuild"
    assert "rule_a" in d.reason
    assert j.n_conflict == 0  # judge not needed


def test_rule_a_does_not_fire_on_output_value():
    mapping = {"hard": "hard", "hard (i)": "hard"}
    assert rule_a("How many hard courts?", mapping, merged_groups(mapping)) is None
    assert rule_a("How many indoor courts are there?", mapping, merged_groups(mapping)) is None
    m2 = {"Won (pen.)": "won", "won": "won"}
    assert rule_a("How many penalty games? pen", m2, merged_groups(m2)) is not None


def test_judge_called_for_indoor_question_and_yes_conflicts():
    store, op = surface_store()
    a, j = agent(store, judge=Judge(needs=True))
    d = a.decide(op, "How many indoor courts are there?", T)
    assert j.n_conflict == 1
    assert d.action == "conflict_rebuild" and "rule_b" in d.reason
    assert a.tracker.snapshot()["llm_calls_by_role"] == {"memory_judge": 1}


def test_judge_no_means_reuse():
    store, op = surface_store()
    a, j = agent(store, judge=Judge(needs=False))
    d = a.decide(op, "How many matches were on clay?", T)
    assert j.n_conflict == 1 and d.action == "reuse"


def test_noconflict_mode_skips_check():
    store, op = surface_store()
    a, j = agent(store, mode="prepmem_noconflict", judge=Judge(needs=True))
    d = a.decide(op, "How many matches were played on hard (i)?", T)
    assert d.action == "reuse" and j.n_conflict == 0


def test_no_merge_no_judge():
    store = MemoryStore(T)
    op = Op("normalize", ["Year"], "convert year to number", "Year")
    store.add_step(mk_step(op, ["1", "2"], {"1": "1", "2": "2"}), T, "q1")
    a, j = agent(store, judge=Judge(needs=True))
    assert a.decide(op, "anything", T).action == "reuse"
    assert j.n_conflict == 0


def test_semantic_high_reuse_and_embedding_cached():
    store = MemoryStore(T)
    op = Op("derive", ["Date"], "extract the year from date", "year")
    store.add_step(mk_step(op, ["1990", "1991"], {}, "extract"), T, "q1")
    a, j = agent(store)
    new2 = Op("derive", ["Date"], "extract year from date values!", "yr")
    d = a.decide(new2, "q", T)
    assert d.action == "reuse" and d.match_kind in ("exact", "semantic")
    new3 = Op("derive", ["Date"], "extract year from dates col", "yr")
    d3 = a.decide(new3, "q", T)
    assert d3.action == "reuse" and d3.match_kind == "semantic" and d3.similarity >= 0.9
    assert store.records()[0].embedding is not None
    assert j.n_same == 0


def test_semantic_judge_band(monkeypatch):
    store = MemoryStore(T)
    op = Op("derive", ["Date"], "extract the year", "year")
    store.add_step(mk_step(op, ["1990", "1991"], {}, "extract"), T, "q1")
    new = Op("derive", ["Date"], "get month name", "m")
    for same, expected in ((True, "reuse"), (False, "build")):
        a, j = agent(store, judge=Judge(same=same), tau_high=0.999, tau_low=-1.0)
        d = a.decide(new, "q", T)
        assert j.n_same == 1
        assert d.action == expected
        if same:
            assert d.match_kind == "judge"


def test_semantic_below_low_builds_and_scope():
    store = MemoryStore(T)
    op = Op("derive", ["Date"], "extract the year", "year")
    store.add_step(mk_step(op, ["1990", "1991"], {}, "extract"), T, "q1")
    a, j = agent(store, tau_high=2.0, tau_low=1.5)
    assert a.decide(Op("derive", ["Date"], "zzz qqq", "z"), "q", T).action == "build"
    # different source column / table -> no candidates
    a2, _ = agent(store, tau_high=-1, tau_low=-1)
    assert a2.decide(Op("derive", ["Other"], "extract the year", "y"), "q", T).action == "build"
    assert a2.decide(Op("derive", ["Date"], "extract the year", "y"), "q", "other.csv").action == "build"


def test_newest_nonconflicting_version_preferred():
    store, op = surface_store()  # v0 merges hard/hard (i)
    store.add_step(mk_step(op, ["hard", "hard (i)", "clay", "grass"],
                           {"hard": "hard", "hard (i)": "hard (i)", "clay": "clay",
                            "grass": "grass"}), T, "q2")  # v1 keeps them distinct
    a, j = agent(store, judge=Judge(needs=True))
    d = a.decide(op, "How many indoor courts are there?", T)
    assert d.action == "reuse" and d.record.question_id == "q2" and j.n_conflict == 0


def test_step_from_record():
    store, op = surface_store()
    rec = store.records()[0]
    s = step_from_record(op, rec)
    assert s.ok and s.n_llm_calls == 0 and s.output_values == rec.output_values
    assert s.op.output_column == "Surface"
