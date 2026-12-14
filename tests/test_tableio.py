import sqlite3

import pandas as pd

from prepmem.tableio import sql_name, sql_names, to_sqlite, run_sql, schema_text, parse_number


def test_sql_name():
    assert sql_name("Year") == "year"
    assert sql_name("No. of Votes") == "no_of_votes"
    assert sql_name("2010") == "c_2010"
    assert sql_name("") == "c_"
    assert sql_name("!!!") == "c_"
    assert sql_name("Order") == "c_order"
    assert sql_name("Pts (%)") == "pts"


def test_sql_names_unique_deterministic():
    cols = ["Name", "name", "NAME!", "", "", "name_2"]
    a = sql_names(cols)
    assert a == sql_names(cols)
    assert len(set(a)) == len(a)
    assert a[0] == "name" and a[-1] == "name_2"


def test_parse_number():
    assert parse_number("1,234") == 1234.0
    assert parse_number("-3.5") == -3.5
    assert parse_number("12%") is None
    assert parse_number("") is None


def test_to_sqlite_types_and_query():
    df = pd.DataFrame({"Team": ["A", "B", "C"], "Points": ["1,200", "", "30"],
                       "Rank": ["1", "2", "3rd"]}, dtype=object)
    conn = sqlite3.connect(":memory:")
    m = to_sqlite(df, conn)
    assert m == {"Team": "team", "Points": "points", "Rank": "rank"}
    info = {r[1]: r[2] for r in conn.execute("PRAGMA table_info(t)")}
    assert info == {"team": "TEXT", "points": "REAL", "rank": "TEXT"}
    assert run_sql(conn, "SELECT team FROM t WHERE points > 100") == [["A"]]
    assert run_sql(conn, "SELECT COUNT(*) FROM t WHERE points IS NULL") == [[1]]
    assert run_sql(conn, "SELECT SUM(points) FROM t") == [[1230.0]]
    # replace on re-write
    to_sqlite(df.head(1), conn)
    assert run_sql(conn, "SELECT COUNT(*) FROM t") == [[1]]


def test_all_empty_column_is_text():
    df = pd.DataFrame({"x": ["", ""], "1st": ["a", "b"]}, dtype=object)
    conn = sqlite3.connect(":memory:")
    m = to_sqlite(df, conn, name="tab")
    assert m["1st"] == "c_1st"
    info = {r[1]: r[2] for r in conn.execute("PRAGMA table_info(tab)")}
    assert info["x"] == "TEXT"


def test_schema_text():
    df = pd.DataFrame({"Team Name": ["A", "B", "C", "D"], "Pts": ["1", "2", "3", "4"]},
                      dtype=object)
    conn = sqlite3.connect(":memory:")
    m = to_sqlite(df, conn)
    s = schema_text(df, m, n_rows=2)
    assert "team_name | Team Name | TEXT" in s
    assert "pts | Pts | REAL" in s
    assert "First 2 rows" in s and "C" not in s.split("First 2 rows")[1]
