from prepmem.evaluator import (check, normalize, to_value, NumberValue, DateValue, StringValue,
                               tsv_unescape, tsv_unescape_list)


def test_number_forms():
    assert check(["2"], ["2"])
    assert check(["2.0"], ["2"])
    assert check(["2"], ["2.0"])
    assert check([2], ["2"])
    assert check([2.0000001], ["2"])
    assert not check(["3"], ["2"])
    assert check(["0.5"], [".5"])


def test_commas_need_canon():
    # raw parse: "100,000" is a string, so the plain number does not match ...
    assert not check(["100000"], ["100,000"])
    assert check(["100,000"], ["100,000"])
    # ... but with the CoreNLP canonical value (official evaluator) it does
    assert check(["100000"], ["100,000"], gold_canon=["100000.0"])
    assert check(["100000.0"], ["100,000"], gold_canon=["100000.0"])


def test_dates():
    assert check(["1994-10-15"], ["1994-10-15"])
    assert isinstance(to_value("1994-10-15"), DateValue)
    assert not check(["1994-10-16"], ["1994-10-15"])
    assert check(["xx-01-12"], ["xx-01-12"])
    assert not check(["1990-01-12"], ["xx-01-12"])
    # year-only date becomes a number
    v = to_value("1994-xx-xx")
    assert isinstance(v, NumberValue) and v.amount == 1994
    assert check(["1994"], ["1994-xx-xx"])
    assert not isinstance(to_value("1994-13-01"), DateValue)


def test_string_normalization():
    assert check(["italy"], ["Italy"])
    assert check(["Cafe"], ["Café"])
    assert check(["it's"], ["it’s"])
    assert check(["1990-91"], ["1990–91"])
    assert check(["Smith"], ['"Smith"'])
    assert check(["Smith"], ["Smith[1]"])
    assert check(["Smith"], ["Smith*"])
    assert check(["Smith"], ["Smith."])
    assert check(["new   york"], [" New York "])
    assert normalize("Hello  World.") == "hello world"


def test_trailing_parenthetical():
    # trailing " (...)" is removed on both sides (needs a preceding space)
    assert check(["Italy"], ["Italy (country)"])
    assert check(["italy (country)"], ["Italy"])
    assert normalize("hard (i)") == "hard"
    # not removed without the space, nor when the whole string is parenthetical
    assert normalize("Italy(country)") == "italy(country)"
    assert normalize("(country)") == "(country)"
    # parenthetical in the middle stays
    assert normalize("a (b) c") == "a (b) c"


def test_lists():
    assert check(["b", "a"], ["a", "b"])
    assert not check(["a"], ["a", "b"])
    assert not check(["a", "b", "c"], ["a", "b"])
    assert not check([], ["a"])
    assert check([], [])
    # duplicates collapse (sets)
    assert check(["a", "a"], ["a"])
    # NumberValue equality is by amount, so "1" and "1.0" collapse to one value
    assert check(["1", "1.0"], ["1"])


def test_mixed_types():
    assert not check(["two"], ["2"])
    assert check(["2 (approx)"], ["2"])  # normalized strings equal: "2"
    assert StringValue("A").match(StringValue("a"))
    assert NumberValue(3).match(NumberValue(3.0))


def test_tsv_unescape():
    assert tsv_unescape(r"a\nb") == "a\nb"
    assert tsv_unescape(r"a\pb") == "a|b"
    assert tsv_unescape(r"a\\b") == "a\\b"
    # escaped backslash followed by n is a backslash + n, not a newline
    assert tsv_unescape(r"a\\nb") == "a\\nb"
    assert tsv_unescape_list(r"x|y\pz") == ["x", "y|z"]
