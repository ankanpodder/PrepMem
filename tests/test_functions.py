import pandas as pd
import pytest

from prepmem.functions import (POOL_DOC, REGISTRY, UnsafeCode, calculate, clean_string, concatenate,
                               custom_code, extract, filter_columns, format_datetime, format_number,
                               map_to_boolean, parse_date, to_number, to_numerical)


def frame(**cols):
    return pd.DataFrame({k: list(v) for k, v in cols.items()})


# ----------------------------------------------------------------------- numbers

@pytest.mark.parametrize("raw,expected", [
    ("1,234", "1234"), ("45%", "45"), ("$3.5", "3.5"), ("1-1/8", "1.125"), ("1 1/8", "1.125"),
    ('"2*"', "2"), ("2*", "2"), ("−3", "-3"), ("12th", "12"), ("5–7", "5"), ("5-7", "5"),
    ("1½", "1.5"), ("-4.25", "-4.25"), ("n/a", ""), ("", ""), ("—", ""), ("abc", ""),
    ("12,345,678", "12345678"), ("3.0", "3"), ("1[2]", "1"), ("approx. 7 km", "7"),
])
def test_to_numerical_first_number(raw, expected):
    out, mapping = to_numerical(frame(a=[raw]), "a")
    assert out == [expected]
    assert mapping == {raw: expected}


def test_to_numerical_modes():
    df = frame(a=["3/4", "$1,200.50 USD", "1-1/8"])
    assert to_numerical(df, "a", mode="fraction")[0] == ["0.75", "1200.5", "1.125"]
    assert to_numerical(df, "a", mode="first_number")[0] == ["3", "1200.5", "1.125"]
    assert to_numerical(df, "a", mode="strip")[0][1] == "1200.5"
    with pytest.raises(ValueError):
        to_numerical(df, "a", mode="bogus")


def test_format_number():
    assert format_number(3.0) == "3"
    assert format_number(1.125) == "1.125"
    assert format_number(0.1 + 0.2) == "0.3"
    assert format_number(7) == "7"


def test_to_number_none():
    assert to_number(None) is None
    assert to_number(float("nan")) is None
    assert to_number(4) == 4.0


# ------------------------------------------------------------------------- dates

@pytest.mark.parametrize("raw,expected", [
    ("December 1, 2013", "2013-12-01"),
    ("1 December 2013", "2013-12-01"),
    ("September 1", "XXXX-09-01"),
    ("11-24", "XXXX-11-24"),
    ("02/22", "XXXX-02-22"),
    ("Jan. 1st", "XXXX-01-01"),
    ("1994", "1994-XX-XX"),
    ("March 2010", "2010-03-XX"),
    ("2013-05-01", "2013-05-01"),
    ("2013/5/1", "2013-05-01"),
    ("5/1/2013", "2013-05-01"),
    ("25/12/1999", "1999-12-25"),
    ("15.03.2004", "2004-03-15"),
    ("Saturday, March 3, 2012", "2012-03-03"),
    ("October 15–17, 1994", "1994-10-15"),
    ("Sept. 9, 2001", "2001-09-09"),
    ("2013-14", "2013-XX-XX"),
    ("not a date", ""),
    ("", ""),
])
def test_format_datetime(raw, expected):
    out, mapping = format_datetime(frame(d=[raw]), "d")
    assert out == [expected]


def test_format_datetime_sorting_and_formats():
    df = frame(d=["11-24", "02-22", "Feb 3", "March 1"])
    out, _ = format_datetime(df, "d")
    assert sorted(out) == ["XXXX-02-03", "XXXX-02-22", "XXXX-03-01", "XXXX-11-24"]
    out2, _ = format_datetime(frame(d=["December 1, 2013", "May 4"]), "d", out_format="%d/%m/%Y")
    assert out2 == ["01/12/2013", "04/05/XXXX"]
    out3, _ = format_datetime(frame(d=["December 1, 2013"]), "d", out_format="%B %d, %Y (%a)")
    assert out3 == ["December 01, 2013 (Sun)"]
    with pytest.raises(ValueError):
        format_datetime(df, "d", out_format="nope")


def test_parse_date_invalid_day():
    assert parse_date("13/45") is None
    assert parse_date("February 30") == (None, 2, None)


# ------------------------------------------------------------------ other functions

def test_extract():
    df = frame(c=["Alejandro Valverde (ESP)", "Paolo Bettini (ITA)", "Nobody"])
    out, mapping = extract(df, "c", r"\(([A-Z]{3})\)")
    assert out == ["ESP", "ITA", ""]
    assert mapping["Nobody"] == ""
    out, _ = extract(df, "c", r"\(([A-Z]{3})\)", default="?")
    assert out[2] == "?"
    out, _ = extract(df, "c", r"[A-Z]{3}")  # no group -> whole match
    assert out[:2] == ["ESP", "ITA"]
    with pytest.raises(ValueError):
        extract(df, "c", r"(a)", group=3)
    with pytest.raises(KeyError):
        extract(df, "missing", r"x")


def test_calculate():
    df = frame(g=["1", "2,000", "n/a", "4"], s=["3", "4", "5", "0"])
    out, mapping = calculate(df, ["g", "s"], 'col("g") + x["s"]')
    assert out == ["4", "2004", "", "4"]
    assert mapping == {}
    out, _ = calculate(df, None, "g / s")
    assert out == ["0.3333333333", "500", "", ""]  # division by zero -> ""
    out, mapping = calculate(df, ["s"], 'round(col("s") * 1.5)')
    assert out == ["4", "6", "8", "0"]
    assert mapping["3"] == "4"
    with pytest.raises(KeyError):
        calculate(df, ["zzz"], 'col("zzz")')
    with pytest.raises(UnsafeCode):
        calculate(df, ["g"], '__import__("os").system("x")')
    with pytest.raises(UnsafeCode):
        calculate(df, ["g"], 'col("g").__class__')
    with pytest.raises(ValueError):
        calculate(df, ["g"], "col('g') ** 100000")


def test_map_to_boolean():
    df = frame(r=["Won", "Lost", "won (pen.)", ""])
    assert map_to_boolean(df, "r", true_values=["won"])[0] == ["1", "0", "0", "0"]
    assert map_to_boolean(df, "r", pattern=r"^won")[0] == ["1", "0", "1", "0"]
    assert map_to_boolean(frame(r=["yes", "no", "", "x"]), "r")[0] == ["1", "0", "0", "0"]


def test_concatenate_clean_string_filter():
    df = frame(a=["x", "y", ""], b=["1", "", "3"])
    assert concatenate(df, ["a", "b"], sep="-")[0] == ["x-1", "y", "3"]
    out, mapping = clean_string(df, "a", {"x": "X", "y ": "Y"})
    assert out == ["X", "Y", ""]
    assert mapping == {"x": "X", "y": "Y", "": ""}
    f = filter_columns(df, ["b", "nope"])
    assert list(f.columns) == ["b"]
    assert list(filter_columns(df, ["nope"]).columns) == ["a", "b"]


def test_custom_code_basic():
    df = frame(c=["Alejandro Valverde (ESP)", "Paolo Bettini (ITA)", "x"])
    assert custom_code(df, "c", "x.split('(')[0].strip().upper()")[0][0] == "ALEJANDRO VALVERDE"
    assert custom_code(df, "c", "lambda v: v[-4:-1]")[0][:2] == ["ESP", "ITA"]
    assert custom_code(df, "c", r"re_search(r'\((\w+)\)', x, 1)")[0] == ["ESP", "ITA", ""]
    assert custom_code(df, "c", r"re.search(r'\((\w+)\)', x).group(1)")[0] == ["ESP", "ITA", ""]
    assert custom_code(df, "c", r"re_sub(r'\s*\(.*\)', '', x)")[0] == [
        "Alejandro Valverde", "Paolo Bettini", "x"]
    assert custom_code(df, "c", "'yes' if 'ITA' in x else 'no'")[0] == ["no", "yes", "no"]
    assert custom_code(frame(n=["12", "7", "a"]), "n",
                       "int(x) * 2 if x.isdigit() else -1")[0] == ["24", "14", "-1"]
    assert custom_code(frame(n=["1,234"]), "n", "len(x) > 3 and x.startswith('1')")[0] == ["1"]


def test_custom_code_errors():
    df = frame(c=["a", "b"])
    with pytest.raises(ValueError):  # fails on every value
        custom_code(df, "c", "int(x)")
    out, _ = custom_code(frame(c=["1", "b"]), "c", "int(x) + 1")
    assert out == ["2", ""]
    with pytest.raises(ValueError):
        custom_code(df, "c", "x.split(")


@pytest.mark.parametrize("code", [
    "__import__('os')",
    "__import__('os').system('echo hi')",
    "x.__class__",
    "x.__class__.__mro__",
    "().__class__.__bases__[0].__subclasses__()",
    "open('/etc/passwd').read()",
    "eval('1+1')",
    "exec('import os')",
    "getattr(x, 'upper')()",
    "globals()",
    "[c for c in x]",
    "(lambda: 1)()",
    "x.format(1)",
    "re.compile('a')",
    "x.encode()",
    "f'{x}'",
    "x * 10**9",
    "lambda a, b: a",
])
def test_custom_code_rejects_unsafe(code):
    df = frame(c=["abc"])
    with pytest.raises((UnsafeCode, ValueError)) as ei:
        custom_code(df, "c", code)
    # name/attribute/syntax violations must be reported as UnsafeCode
    if "__" in code or "open" in code or "eval" in code or "exec" in code or "getattr" in code \
            or "globals" in code or "for" in code or "format" in code or "compile" in code:
        assert isinstance(ei.value, UnsafeCode)


def test_functions_do_not_mutate():
    df = frame(a=["1,000", "2"], b=["Jan 1", "Feb 2"])
    snap = df.copy()
    to_numerical(df, "a")
    format_datetime(df, "b")
    calculate(df, ["a"], "col('a') + 1")
    custom_code(df, "a", "x.replace(',', '')")
    filter_columns(df, ["a"])
    pd.testing.assert_frame_equal(df, snap)


def test_registry_and_doc():
    assert set(REGISTRY) == {"extract", "calculate", "map_to_boolean", "concatenate", "to_numerical",
                             "format_datetime", "clean_string", "custom_code", "filter_columns"}
    for name in REGISTRY:
        assert name in POOL_DOC
    assert "XXXX" in POOL_DOC
