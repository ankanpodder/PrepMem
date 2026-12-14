"""Tests for prepmem.datasets (WikiTQ, TabFact, TableBench) and the data scripts."""
import importlib.util
import json
import os
import zipfile

import pandas as pd
import pytest

from prepmem import evaluator
from prepmem.data import sample_tables
from prepmem.datasets import DATASETS, TabFactDataset, TableBenchDataset, WTQDataset, get_dataset
from prepmem.datasets import tabfact as tf_mod
from prepmem.datasets import tablebench as tb_mod
from prepmem.datasets.tabfact import normalize_verdict, parse_tabfact_csv
from prepmem.datasets.tablebench import check_answer, cell_str, parse_table_field, table_key
from prepmem.types import Example

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIXTURE = os.path.join(HERE, "fixtures", "tablebench_sample.jsonl")
BUNDLE = os.path.join(REPO, "data_bundle")
WTQ_REAL = "/home/claude/feas/data/wtq/WikiTableQuestions"

has_bundle = pytest.mark.skipif(not TabFactDataset(BUNDLE).available(),
                                reason="TabFact data bundle missing")
has_wtq = pytest.mark.skipif(not os.path.isdir(os.path.join(WTQ_REAL, "data")),
                             reason="real WTQ data missing")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ registry

def test_registry():
    assert DATASETS == ("wtq", "tabfact", "tablebench")
    assert isinstance(get_dataset("wtq", "d"), WTQDataset)
    assert isinstance(get_dataset("TabFact", "d"), TabFactDataset)
    assert isinstance(get_dataset("tablebench", "d"), TableBenchDataset)
    with pytest.raises(ValueError):
        get_dataset("spider", "d")
    tasks = {n: get_dataset(n, "d").task for n in DATASETS}
    assert tasks == {"wtq": "qa", "tabfact": "verify", "tablebench": "qa"}
    for n in DATASETS:
        ds = get_dataset(n, "d")
        assert set(ds.default_sample()) == {"n_tables", "q_per_table", "min_q"}
    assert get_dataset("tabfact", "d").default_sample() == {"n_tables": 25, "q_per_table": 8,
                                                            "min_q": 8}
    assert get_dataset("tablebench", "d").default_sample() == {"n_tables": 1000,
                                                               "q_per_table": 1000, "min_q": 1}


def test_roots_and_unavailable(tmp_path):
    root = str(tmp_path)
    assert get_dataset("wtq", root).root == os.path.join(root, "WikiTableQuestions")
    assert get_dataset("wtq", root, root_override="/x/y").root == "/x/y"
    assert get_dataset("tabfact", root).root == os.path.join(root, "tabfact")
    tb = get_dataset("tablebench", root)
    assert tb.file == os.path.join(root, "tablebench", "TableBench.jsonl")
    for n in DATASETS:
        assert not get_dataset(n, root).available()


# ------------------------------------------------------------------ TabFact check

TF_TRUE = Example("t#0", "s", "t", ["true"])
TF_FALSE = Example("t#1", "s", "t", ["false"])


@pytest.mark.parametrize("pred,verdict", [
    (["True"], True), ([" 1 "], True), (["yes"], True), (["ENTAILED"], True),
    (["supported"], True), (["2"], True), ([1.0], True), ([True], True), (["-3.5"], True),
    (["false"], False), (["0"], False), (["No"], False), (["refuted"], False),
    ([0.0], False), ([0], False), (["0.0"], False), ([False], False),
    ([""], None), (["   "], None), ([], None), (None, None), ([None], None),
    (["garbage"], None), (["maybe"], None), (["nan"], None), (["inf"], None),
    (["true", "false"], True),  # first element only
])
def test_tabfact_verdict(pred, verdict):
    assert normalize_verdict(pred) is verdict
    ds = TabFactDataset("unused")
    assert ds.check(pred, TF_TRUE) is (verdict is True)
    assert ds.check(pred, TF_FALSE) is (verdict is False)


def test_tabfact_csv_parse():
    text = "a#b#a#\n1#x \"q\"#3#\n2##\n\n"
    df = parse_tabfact_csv(text)
    assert list(df.columns) == ["a", "b", "a_2", "col"]
    assert df.values.tolist() == [["1", 'x "q"', "3", ""], ["2", "", "", ""]]
    assert all(isinstance(v, str) for v in df.values.ravel())
    assert parse_tabfact_csv("").empty


def _make_tabfact(root):
    d = os.path.join(root, "tabfact")
    os.makedirs(os.path.join(d, "all_csv"))
    r1 = {"t1.csv": [["s1a", "s1b"], [1, 0], "cap one"], "other.csv": [["x"], [1], "c"]}
    r2 = {"t1.csv": [["s1c"], [0], "cap one"], "t2.csv": [["s2a", "s2b", "s2c"], [1, 1, 0], "cap two"]}
    json.dump(r1, open(os.path.join(d, "r1_training_all.json"), "w"))
    json.dump(r2, open(os.path.join(d, "r2_training_all.json"), "w"))
    json.dump(["t2.csv", "t1.csv"], open(os.path.join(d, "small_test_id.json"), "w"))
    open(os.path.join(d, "all_csv", "t1.csv"), "w").write("year#team\n2001#a\n2002#\n")
    open(os.path.join(d, "all_csv", "t2.csv"), "w").write("name#name#pts\r\nx#y#3\r\n")
    return d


def test_tabfact_synthetic(tmp_path):
    _make_tabfact(str(tmp_path))
    ds = get_dataset("tabfact", str(tmp_path))
    assert ds.available()
    exs = ds.load()
    assert [e.id for e in exs] == ["t2.csv#0", "t2.csv#1", "t2.csv#2",
                                   "t1.csv#0", "t1.csv#1", "t1.csv#2"]
    assert [e.question for e in exs] == ["s2a", "s2b", "s2c", "s1a", "s1b", "s1c"]
    assert [e.answers for e in exs] == [["true"], ["true"], ["false"],
                                        ["true"], ["false"], ["false"]]
    assert {e.table_id for e in exs} == {"t1.csv", "t2.csv"}
    assert ds.caption("t1.csv") == "cap one" and ds.caption("nope") == ""
    df = ds.read_table("t2.csv")
    assert list(df.columns) == ["name", "name_2", "pts"]
    assert df.values.tolist() == [["x", "y", "3"]]
    df.iloc[0, 0] = "mutated"
    assert ds.read_table("t2.csv").iloc[0, 0] == "x"  # cached copy is not mutated
    assert ds.read_table("t1.csv").values.tolist() == [["2001", "a"], ["2002", ""]]
    assert ds.load() == exs  # deterministic / cached
    # missing csv -> not available
    os.remove(os.path.join(str(tmp_path), "tabfact", "all_csv", "t1.csv"))
    assert not get_dataset("tabfact", str(tmp_path)).available()


def test_tabfact_download_uses_upstream_paths(tmp_path, monkeypatch):
    src = _make_tabfact(str(tmp_path / "src"))
    calls = []

    def fake(url, dest, timeout=300):
        calls.append(url)
        rel = url[len(tf_mod.BASE_URL):]
        local = {"collected_data/r1_training_all.json": "r1_training_all.json",
                 "collected_data/r2_training_all.json": "r2_training_all.json",
                 "data/small_test_id.json": "small_test_id.json"}.get(rel)
        if local is None:
            assert rel.startswith("data/all_csv/")
            local = os.path.join("all_csv", rel[len("data/all_csv/"):])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(os.path.join(src, local), "rb") as f, open(dest, "wb") as g:
            g.write(f.read())

    monkeypatch.setattr(tf_mod, "download_file", fake)
    ds = get_dataset("tabfact", str(tmp_path / "dst"))
    ds.download()
    assert ds.available() and len(ds.load()) == 6
    base = "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/master/"
    assert calls == [base + "collected_data/r1_training_all.json",
                     base + "collected_data/r2_training_all.json",
                     base + "data/small_test_id.json",
                     base + "data/all_csv/t2.csv", base + "data/all_csv/t1.csv"]
    calls.clear()
    ds.download()  # idempotent
    assert calls == []


@has_bundle
def test_tabfact_real_bundle():
    ds = get_dataset("tabfact", BUNDLE)
    exs = ds.load()
    assert len(exs) == 2024
    tables = {e.table_id for e in exs}
    assert len(tables) == 298
    assert tables == set(json.load(open(os.path.join(BUNDLE, "tabfact", "small_test_id.json"))))
    assert len({e.id for e in exs}) == 2024
    assert all(e.answers in (["true"], ["false"]) for e in exs)
    assert exs[0].id == "1-24560733-1.html.csv#0"
    assert ds.caption(exs[0].table_id)
    for t in tables:  # every table parses
        df = ds.read_table(t)
        assert df.shape[0] > 0 and df.shape[1] > 0
        assert all(c and "\n" not in c for c in df.columns)
        assert len(set(df.columns)) == df.shape[1]
        assert all(isinstance(v, str) for v in df.values.ravel())
    s = sample_tables(exs, **ds.default_sample(), seed=0)
    assert len(s) == 200 and len({e.table_id for e in s}) == 25
    assert s == sample_tables(exs, **ds.default_sample(), seed=0)
    few = sample_tables(exs, n_tables=100, q_per_table=8, min_q=15, seed=0)
    assert len({e.table_id for e in few}) == 4  # only 4 tables have >= 15 statements


# ------------------------------------------------------------------ TableBench check

@pytest.mark.parametrize("pred,gold,ok", [
    (["68"], "68", True), (["68.0"], "68", True), (["68"], "68.0", True), ([68], "68", True),
    ([68.0], "68", True), (["69"], "68", False),
    (["2472.3333"], "2472.33", True), (["2472.33"], "2472.3333", True),
    (["2472"], "2472.33", True),        # within 1e-2 relative of a decimal gold
    (["2600"], "2472.33", False),
    (["69"], "68", False),               # integer gold: exact numeric equality only
    (["1062.4"], "1062", False),
    (["-3.24"], "-3.24", True), (["-3.23"], "-3.24", True), (["-3.2"], "-3.24", False), (["3.24"], "-3.24", False),
    (["Yes"], "yes", True), (["YES"], "Yes", True), (["no"], "Yes", False),
    (["Jerel Myers"], "Jerel Myers", True), (["jerel myers."], "Jerel Myers", True),
    (["spain", "france", "united kingdom"], "spain, france, united kingdom", True),
    (["france", "spain", "united kingdom"], "spain, france, united kingdom", True),
    (["spain, france, united kingdom"], "spain, france, united kingdom", True),
    (["spain", "france"], "spain, france, united kingdom", False),
    (["9.34", "1.18"], "9.34, 1.18", True), (["9.3412", "1.18"], "9.34, 1.18", True),
    (["9.34, 1.18"], "9.34, 1.18", True), (["1909.67, 0.51"], "1909.67, 0.51", True),
    (["nicosia (cyp), 3 - 0"], "nicosia (cyp), 3 - 0", True),
    ([], "68", False), ([""], "68", False), (None, "68", False), (["garbage"], "68", False),
    # percent rule: a trailing "%" on gold or prediction is also compared stripped
    (["12.5%"], "12.5%", True), (["12.5"], "12.5%", True), (["12.5%"], "12.5", True),
    (["12.50"], "12.5%", True), ([12.5], "12.5%", True), (["12.53"], "12.5%", True),
    (["13.5"], "12.5%", False), (["12.5 %"], "12.5", True), (["-4.2%"], "-4.2", True),
    (["40%"], "40", True), (["41%"], "40", False), (["5%", "6%"], "5%, 6%", True),
])
def test_tablebench_check(pred, gold, ok):
    assert check_answer(pred, gold) is ok
    ds = TableBenchDataset("unused")
    assert ds.check(pred, Example("q", "?", "tb_x", [gold])) is ok


def test_tablebench_table_field_forms():
    d = {"columns": ["a", "b"], "data": [[1, None], [2.5, "x"]]}
    js = json.dumps(d)
    py = repr(d)  # "{'columns': ['a', 'b'], 'data': [[1, None], [2.5, 'x']]}"
    assert parse_table_field(d) == d
    assert parse_table_field(js) == d
    assert parse_table_field(py) == d
    assert parse_table_field(json.dumps(js)) == d  # doubly encoded
    with pytest.raises(ValueError):
        parse_table_field(42)
    assert cell_str(None) == "" and cell_str(3) == "3" and cell_str(68.0) == "68.0"
    k = table_key(d["columns"], d["data"])
    assert k.startswith("tb_") and len(k) == 19
    assert k == table_key(["a", "b"], [["1", ""], ["2.5", "x"]])
    assert k != table_key(["a", "b"], [["1", ""], ["2.5", "y"]])


def test_tablebench_fixture():
    ds = get_dataset("tablebench", "unused", file=FIXTURE)
    assert ds.available()
    exs = ds.load()
    raw = [json.loads(line) for line in open(FIXTURE)]
    want = [r for r in raw if r["qtype"] in ("FactChecking", "NumericalReasoning")]
    assert len(exs) == len(want) == 30
    assert [e.id for e in exs] == [r["id"] for r in want]
    assert all(e.answers == [str(r["answer"])] for e, r in zip(exs, want))
    assert {ds.meta(e.id)["qtype"] for e in exs} == {"FactChecking", "NumericalReasoning"}
    for e, r in zip(exs, want):
        df = ds.read_table(e.table_id)
        tab = parse_table_field(r["table"])
        assert df.shape == (len(tab["data"]), len(tab["columns"]))
        assert all(isinstance(v, str) for v in df.values.ravel())
        assert all(c and "\n" not in c for c in df.columns)
        assert len(set(df.columns)) == df.shape[1]
    with pytest.raises(KeyError):
        ds.read_table("tb_doesnotexist")
    s = sample_tables(exs, **ds.default_sample(), seed=0)  # fewer tables than n_tables
    assert sorted(e.id for e in s) == sorted(e.id for e in exs)


def test_tablebench_default_sample_keeps_all_questions_on_big_tables(tmp_path):
    # 12 questions on one table (more than the old cap of 8) -> all kept
    tab = {"columns": ["a"], "data": [[1], [2]]}
    os.makedirs(tmp_path / "tablebench")
    with open(tmp_path / "tablebench" / "TableBench.jsonl", "w") as f:
        for i in range(12):
            f.write(json.dumps({"id": f"q{i}", "qtype": "NumericalReasoning", "qsubtype": "x",
                                "table": tab, "question": f"q{i}?", "answer": "1"}) + "\n")
    ds = get_dataset("tablebench", str(tmp_path))
    s = sample_tables(ds.load(), **ds.default_sample(), seed=0)
    assert len(s) == 12


def test_tablebench_shared_tables_and_dedupe(tmp_path):
    t = {"columns": ["Year", "Pts", "Year"], "data": [[2001, 3.0, None], [2002, 4, "x"]]}
    rows = [
        {"id": "a", "qtype": "NumericalReasoning", "qsubtype": "Aggregation", "table": t,
         "question": "q1", "answer": 7, "instruction_type": "DP"},
        {"id": "a", "qtype": "NumericalReasoning", "qsubtype": "Aggregation", "table": t,
         "question": "q1 again", "answer": 7, "instruction_type": "PoT"},
        {"id": "b", "qtype": "FactChecking", "qsubtype": "MatchBased", "table": repr(t),
         "question": "q2", "answer": "Yes", "instruction_type": "DP"},
        {"id": "c", "qtype": "DataAnalysis", "qsubtype": "x", "table": t, "question": "q3",
         "answer": "z", "instruction_type": "DP"},
        {"id": "d", "qtype": "FactChecking", "qsubtype": "MatchBased", "table": json.dumps(
            {"columns": ["k"], "data": [["v"]]}), "question": "q4", "answer": "v",
         "instruction_type": "DP"},
    ]
    os.makedirs(tmp_path / "tablebench")
    with open(tmp_path / "tablebench" / "TableBench.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.write("\n")
    ds = get_dataset("tablebench", str(tmp_path))
    exs = ds.load()
    assert [e.id for e in exs] == ["a", "b", "d"]
    assert exs[0].question == "q1" and exs[0].answers == ["7"]
    assert exs[0].table_id == exs[1].table_id != exs[2].table_id
    df = ds.read_table(exs[0].table_id)
    assert list(df.columns) == ["Year", "Pts", "Year_2"]
    assert df.values.tolist() == [["2001", "3.0", ""], ["2002", "4", "x"]]
    s = sample_tables(exs, **ds.default_sample(), seed=0)
    assert len(s) == 3


def test_tablebench_download_failure_message(tmp_path, monkeypatch):
    def boom(url, dest, timeout=300):
        raise OSError("network unreachable")

    monkeypatch.setattr(tb_mod, "download_file", boom)
    ds = get_dataset("tablebench", str(tmp_path))
    with pytest.raises(RuntimeError) as ei:
        ds.download()
    msg = str(ei.value)
    assert "TableBench.jsonl" in msg and os.path.join(str(tmp_path), "tablebench") in msg
    assert not os.listdir(tmp_path) or not os.path.exists(ds.file)


def test_download_file_atomic(tmp_path, monkeypatch):
    import io

    from prepmem.datasets import base

    class Resp:
        def __init__(self, data, fail=False):
            self.raw = io.BytesIO(data)
            self.fail = fail

        def raise_for_status(self):
            if self.fail:
                raise OSError("404")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import requests
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp(b"hello"))
    dest = str(tmp_path / "sub" / "f.txt")
    base.download_file("http://x", dest)
    assert open(dest).read() == "hello"
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp(b"", fail=True))
    with pytest.raises(OSError):
        base.download_file("http://x", str(tmp_path / "sub" / "g.txt"))
    assert sorted(os.listdir(tmp_path / "sub")) == ["f.txt"]  # no temp left behind


# ------------------------------------------------------------------ WikiTQ

@has_wtq
def test_wtq_real():
    ds = get_dataset("wtq", "unused", root_override=WTQ_REAL)
    assert ds.available()
    exs = ds.load()
    assert len(exs) == 4344 and len({e.table_id for e in exs}) == 421
    canon = ds.gold_canon()
    for e in exs[:200]:
        assert ds.check(e.answers, e)
        assert ds.check(e.answers, e) == evaluator.check(e.answers, e.answers, canon.get(e.id))
    assert not ds.check(["definitely wrong answer"], exs[0])
    df = ds.read_table(exs[0].table_id)
    assert isinstance(df, pd.DataFrame) and all(isinstance(v, str) for v in df.values.ravel())
    s = sample_tables(exs, **ds.default_sample(), seed=0)
    assert len(s) == 200 and len({e.table_id for e in s}) == 25


def test_wtq_download_targets_parent(tmp_path, monkeypatch):
    from prepmem.datasets import wtq as wtq_mod
    seen = []

    def fake(dest):
        seen.append(dest)
        root = os.path.join(dest, "WikiTableQuestions")
        os.makedirs(os.path.join(root, "data"))
        open(os.path.join(root, "data", "pristine-unseen-tables.tsv"), "w").write(
            "id\tutterance\tcontext\ttargetValue\n")
        return root

    monkeypatch.setattr(wtq_mod.wtq_data, "download_wtq", fake)
    ds = get_dataset("wtq", str(tmp_path))
    ds.download()
    assert seen == [os.path.abspath(str(tmp_path))] and ds.available()
    ds.download()
    assert len(seen) == 1


# ------------------------------------------------------------------ scripts

def test_install_bundle_dir_and_zip(tmp_path):
    dl = _load_script("download_data")
    src = tmp_path / "bundle"
    _make_tabfact(str(src))
    out = tmp_path / "data1"
    assert dl.install_bundle(str(src), str(out)) == ["tabfact"]
    assert get_dataset("tabfact", str(out)).available()
    zp = tmp_path / "b.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for dirpath, _, files in os.walk(src):
            for fn in files:
                p = os.path.join(dirpath, fn)
                zf.write(p, os.path.join("prepmem_data", os.path.relpath(p, src)))
    out2 = tmp_path / "data2"
    assert dl.install_bundle(str(zp), str(out2)) == ["tabfact"]
    assert len(get_dataset("tabfact", str(out2)).load()) == 6
    assert dl.main(["--data-root", str(out2), "--datasets", "tabfact"]) == 0


def test_dataset_stats(tmp_path, capsys):
    st = _load_script("dataset_stats")
    _make_tabfact(str(tmp_path))
    s = st.stats(get_dataset("tabfact", str(tmp_path)), min_q=3)
    assert s["n_examples"] == 6 and s["n_tables"] == 2
    assert s["hist"] == {3: 2} and s["q_on_multi_tables"] == 6
    assert s["sample_tables"] == 2 and s["sample_questions"] == 6
    assert st.main(["tablebench", "--file", FIXTURE]) == 0
    out = capsys.readouterr().out
    assert "examples: 30" in out and "questions on tables with >= 2 questions: 0" in out
    assert st.main(["tablebench", "--data-root", str(tmp_path)]) == 1


def test_tablebench_messy_real_file_shapes(tmp_path):
    """Shapes the real HF TableBench.jsonl may contain: dict tables, numbers/None/bool/NaN
    cells, duplicate/empty/None column names, numeric/list/None answers, extra fields,
    ragged rows, empty tables, duplicate ids, non-FC/NR qtypes, blank lines."""
    from prepmem.datasets.tablebench import TableBenchDataset
    tab = {"columns": ["name", "", "score", "score", None],
           "data": [["x", 1, 2.5, None, True], ["y", float("nan"), 3, 4, False]]}
    lines = [
        {"id": "a1", "qtype": "NumericalReasoning", "table": tab, "question": "q1",
         "answer": 5.5, "instruction_type": "DP", "extra": {"k": 1}},
        {"id": "a2", "qtype": "FactChecking", "table": json.dumps(tab), "question": "q2",
         "answer": 3},
        {"id": "a3", "qtype": "Visualization", "table": tab, "question": "chart", "answer": "y"},
        {"id": "a4", "qtype": "NumericalReasoning", "table": tab, "question": "q4",
         "answer": None},
        {"id": "a5", "qtype": "NumericalReasoning", "table": {"columns": ["a"], "data": []},
         "question": "q5", "answer": [1, 2]},
        {"id": "a6", "qtype": "NumericalReasoning",
         "table": "{'columns': ['a', 'b\\nc'], 'data': [[1], [1, 2, 3]]}", "question": "q6",
         "answer": "12"},
        {"id": 7, "qtype": "FactChecking", "table": tab, "question": "q7", "answer": "Yes"},
        {"id": "a1", "qtype": "NumericalReasoning", "table": tab, "question": "dup",
         "answer": "0"},
    ]
    d = tmp_path / "tablebench"
    d.mkdir()
    text = "\n".join(json.dumps(x) for x in lines).replace('"NaN"', "NaN") + "\n\n"
    (d / "TableBench.jsonl").write_text(text)
    ds = TableBenchDataset(str(tmp_path))
    exs = ds.load()
    assert [e.id for e in exs] == ["a1", "a2", "a5", "a6", "7"]  # a3 qtype, a4 None answer, dup
    assert [e.answers for e in exs] == [["5.5"], ["3"], ["1, 2"], ["12"], ["Yes"]]
    assert exs[0].table_id == exs[1].table_id == exs[4].table_id
    df = ds.read_table(exs[0].table_id)
    assert list(df.columns) == ["name", "col", "score", "score_2", "col_2"]
    assert df.values.tolist() == [["x", "1", "2.5", "", "True"], ["y", "", "3", "4", "False"]]
    assert list(ds.read_table(exs[3].table_id).columns) == ["a", "b c"]
    assert ds.read_table(exs[2].table_id).shape == (0, 1)
    assert ds.check(["5.5"], exs[0]) and ds.check(["5.50"], exs[0]) and not ds.check([], exs[0])
    assert ds.check([3], exs[1]) and ds.check(["3.0"], exs[1])
    assert ds.check(["1", "2"], exs[2]) and ds.check(["1, 2"], exs[2])
    from prepmem.datasets.tablebench import check_answer
    assert not check_answer([""], "") and not check_answer([None], None)
