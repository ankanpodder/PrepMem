import os

import pytest

from prepmem.data import (load_split, read_table, sample_tables, parse_table_csv, group_by_table,
                          reorder_within_tables, load_gold_canon)
from prepmem.types import Example

REAL = "/home/claude/feas/data/wtq/WikiTableQuestions"
has_real = pytest.mark.skipif(not os.path.isdir(os.path.join(REAL, "data")),
                              reason="WTQ data not available")


@pytest.fixture
def fake_root(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "csv" / "200-csv").mkdir(parents=True)
    tsv = ("id\tutterance\tcontext\ttargetValue\n"
           "nu-0\twhich one?\tcsv/200-csv/0.csv\tItaly\n"
           "nu-1\tlist them\tcsv/200-csv/0.csv\ta|b\\pc|d\\\\e\n"
           "nu-2\tmultiline\\nq\tcsv/200-csv/1.csv\tx\\ny\n")
    (tmp_path / "data" / "pristine-unseen-tables.tsv").write_text(tsv, encoding="utf-8")
    csv0 = ('"Name","","Notes","Name","Line\nBreak"\n'
            '"A","1","Episode: \\"Pilot\\"","x","p"\n'
            '"B","","back\\\\slash","y","q"\n'
            '"C","3","multi\nline","z","r"\n')
    (tmp_path / "csv" / "200-csv" / "0.csv").write_text(csv0, encoding="utf-8")
    return str(tmp_path)


def test_load_split_escapes(fake_root):
    exs = load_split(fake_root, "test")
    assert [e.id for e in exs] == ["nu-0", "nu-1", "nu-2"]
    assert exs[0].table_id == "csv/200-csv/0.csv"
    assert exs[0].answers == ["Italy"]
    assert exs[1].answers == ["a", "b|c", "d\\e"]
    assert exs[2].question == "multiline\nq"
    assert exs[2].answers == ["x\ny"]
    with pytest.raises(ValueError):
        load_split(fake_root, "bogus")


def test_read_table_synthetic(fake_root):
    df = read_table(fake_root, "csv/200-csv/0.csv")
    assert list(df.columns) == ["Name", "col", "Notes", "Name_2", "Line Break"]
    assert df.shape == (3, 5)
    assert df.loc[0, "Notes"] == 'Episode: "Pilot"'
    assert df.loc[1, "Notes"] == "back\\slash"
    assert df.loc[2, "Notes"] == "multi\nline"
    assert df.loc[1, "col"] == ""
    assert all(isinstance(v, str) for v in df.values.ravel())
    df.loc[0, "Name"] = "changed"  # copies: cache must not be mutated
    assert read_table(fake_root, "csv/200-csv/0.csv").loc[0, "Name"] == "A"


def test_header_dedup_edge():
    df = parse_table_csv('"a","a","a_2","",""\n"1","2","3","4","5"\n')
    assert list(df.columns) == ["a", "a_3", "a_2", "col", "col_2"]
    assert len(set(df.columns)) == 5
    df2 = parse_table_csv('"x","y"\n"1"\n')
    assert df2.loc[0, "y"] == ""


def _mk(n_tables=6, per=None):
    per = per or [10, 3, 8, 12, 9, 7]
    exs = []
    for t in range(n_tables):
        for q in range(per[t]):
            exs.append(Example(f"nu-{t}-{q}", f"q{q}", f"csv/t{t}.csv", ["a"]))
    return exs


def test_sample_tables_deterministic_grouped():
    exs = _mk()
    s1 = sample_tables(exs, n_tables=3, q_per_table=4, min_q=8, seed=1)
    s2 = sample_tables(list(reversed(exs)), n_tables=3, q_per_table=4, min_q=8, seed=1)
    assert [e.id for e in s1] == [e.id for e in s2]
    groups = group_by_table(s1)
    assert len(groups) == 3 and all(len(v) == 4 for v in groups.values())
    # contiguous grouping
    tids = [e.table_id for e in s1]
    assert tids == sorted(tids, key=lambda t: list(groups).index(t))
    eligible = {"csv/t0.csv", "csv/t2.csv", "csv/t3.csv", "csv/t4.csv"}
    assert set(groups) <= eligible


def test_sample_tables_too_few():
    exs = _mk()
    s = sample_tables(exs, n_tables=100, q_per_table=20, min_q=8, seed=0)
    groups = group_by_table(s)
    assert len(groups) == 4
    assert sum(len(v) for v in groups.values()) == 10 + 8 + 12 + 9


def test_reorder_within_tables():
    s = sample_tables(_mk(), n_tables=3, q_per_table=8, min_q=8, seed=0)
    assert reorder_within_tables(s, 0) == s
    r = reorder_within_tables(s, 5)
    assert list(group_by_table(r)) == list(group_by_table(s))
    assert sorted(e.id for e in r) == sorted(e.id for e in s)
    assert [e.id for e in r] == [e.id for e in reorder_within_tables(s, 5)]


@has_real
def test_real_test_split_all_tables_readable():
    exs = load_split(REAL, "test")
    assert len(exs) == 4344
    tables = {e.table_id for e in exs}
    for t in tables:
        df = read_table(REAL, t)
        assert df.shape[1] > 0
        assert len(set(df.columns)) == df.shape[1]
        assert "\n" not in "".join(df.columns)
    canon = load_gold_canon(REAL, "test")
    assert len(canon) == 4344


@has_real
def test_real_sample():
    exs = load_split(REAL, "test")
    s = sample_tables(exs, n_tables=50, q_per_table=8, min_q=8, seed=0)
    assert len(s) == 400
    assert len(group_by_table(s)) == 50
    assert [e.id for e in s] == [e.id for e in sample_tables(exs, 50, 8, 8, 0)]


@has_real
def test_real_other_splits():
    assert len(load_split(REAL, "train")) > 10000
    assert len(load_split(REAL, "dev")) > 2000
