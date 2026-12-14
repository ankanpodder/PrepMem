"""Official WikiTableQuestions denotation matcher (v1.0.2), ported to Python 3.

Ported from the official ``evaluator.py`` shipped with WTQ (via SQUALL's copy).
Matching logic is unchanged; py2 constructs (``unicode``, ``basestring``,
``long``, ``__metaclass__``, ``ur""`` literals) were replaced. One upstream typo
in ``DateValue`` (``day != '-1'``) is fixed; it only affected the unused
display string for dates built without an original string. ``NumberValue`` uses
``int(round(x))`` instead of ``int(x)`` for near-integers (upstream would turn
2.9999999 into 2).

Rules (summary): sizes must be equal, and each gold item must match some
predicted item, where matching is (1) identical normalized strings, or
(2) both numbers and equal, or (3) both dates and equal (yyyy-mm-dd, "xx"
placeholders allowed). Normalization removes diacritics, unifies quotes and
dashes, strips trailing citations/footnote marks and trailing " (...)" details,
outer quotes, a final period, lowercases and collapses whitespace.
"""
from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from math import isinf, isnan

__all__ = ["normalize", "Value", "StringValue", "NumberValue", "DateValue", "to_value",
           "to_value_list", "check_denotation", "check", "tsv_unescape", "tsv_unescape_list"]


# ---------------------------------------------------------------- normalization

def normalize(x) -> str:
    """Official WTQ string normalization."""
    if isinstance(x, bytes):
        x = x.decode("utf8", errors="ignore")
    elif not isinstance(x, str):
        x = str(x)
    # Remove diacritics
    x = "".join(c for c in unicodedata.normalize("NFKD", x)
                if unicodedata.category(c) != "Mn")
    # Normalize quotes and dashes
    x = re.sub(r"[‘’´`]", "'", x)
    x = re.sub(r"[“”]", "\"", x)
    x = re.sub(r"[‐‑‒–—−]", "-", x)
    while True:
        old_x = x
        # Remove citations
        x = re.sub(r"((?<!^)\[[^\]]*\]|\[\d+\]|[•♦†‡*#+])*$", "", x.strip())
        # Remove details in parenthesis
        x = re.sub(r"(?<!^)( \([^)]*\))*$", "", x.strip())
        # Remove outermost quotation mark
        x = re.sub(r'^"([^"]*)"$', r"\1", x.strip())
        if x == old_x:
            break
    # Remove final '.'
    if x and x[-1] == ".":
        x = x[:-1]
    # Collapse whitespaces and convert to lower case
    x = re.sub(r"\s+", " ", x, flags=re.U).lower().strip()
    return x


# ---------------------------------------------------------------- value types

class Value(ABC):
    _normalized: str | None = None

    @abstractmethod
    def match(self, other: "Value") -> bool:
        """Return True if this value matches the other value."""

    @property
    def normalized(self):
        return self._normalized


class StringValue(Value):
    def __init__(self, content: str):
        assert isinstance(content, str)
        self._normalized = normalize(content)
        self._hash = hash(self._normalized)

    def __eq__(self, other):
        return isinstance(other, StringValue) and self.normalized == other.normalized

    def __hash__(self):
        return self._hash

    def __str__(self):
        return "S" + str([self.normalized])

    __repr__ = __str__

    def match(self, other):
        assert isinstance(other, Value)
        return self.normalized == other.normalized


class NumberValue(Value):
    def __init__(self, amount, original_string: str | None = None):
        assert isinstance(amount, (int, float))
        if abs(amount - round(amount)) < 1e-6:
            self._amount = int(round(amount))
        else:
            self._amount = float(amount)
        if not original_string:
            self._normalized = str(self._amount)
        else:
            self._normalized = normalize(original_string)
        self._hash = hash(self._amount)

    @property
    def amount(self):
        return self._amount

    def __eq__(self, other):
        return isinstance(other, NumberValue) and self.amount == other.amount

    def __hash__(self):
        return self._hash

    def __str__(self):
        return ("N(%f)" % self.amount) + str([self.normalized])

    __repr__ = __str__

    def match(self, other):
        assert isinstance(other, Value)
        if self.normalized == other.normalized:
            return True
        if isinstance(other, NumberValue):
            return abs(self.amount - other.amount) < 1e-6
        return False

    @staticmethod
    def parse(text):
        """Parse into int/float, or return None."""
        try:
            return int(text)
        except (ValueError, TypeError):
            try:
                amount = float(text)
            except (ValueError, TypeError):
                return None
            if isnan(amount) or isinf(amount):
                return None
            return amount


class DateValue(Value):
    def __init__(self, year: int, month: int, day: int, original_string: str | None = None):
        """Create a DateValue; placeholders are -1."""
        assert isinstance(year, int)
        assert isinstance(month, int) and (month == -1 or 1 <= month <= 12)
        assert isinstance(day, int) and (day == -1 or 1 <= day <= 31)
        assert not (year == month == day == -1)
        self._year = year
        self._month = month
        self._day = day
        if not original_string:
            self._normalized = "{}-{}-{}".format(
                year if year != -1 else "xx",
                month if month != -1 else "xx",
                day if day != -1 else "xx")
        else:
            self._normalized = normalize(original_string)
        self._hash = hash((self._year, self._month, self._day))

    @property
    def ymd(self):
        return (self._year, self._month, self._day)

    def __eq__(self, other):
        return isinstance(other, DateValue) and self.ymd == other.ymd

    def __hash__(self):
        return self._hash

    def __str__(self):
        return (("D(%d,%d,%d)" % (self._year, self._month, self._day))
                + str([self._normalized]))

    __repr__ = __str__

    def match(self, other):
        assert isinstance(other, Value)
        if self.normalized == other.normalized:
            return True
        if isinstance(other, DateValue):
            return self.ymd == other.ymd
        return False

    @staticmethod
    def parse(text):
        """Parse "yyyy-mm-dd" (with "xx" placeholders) into (y, m, d), or None."""
        try:
            ymd = text.lower().split("-")
            if len(ymd) != 3:
                return None
            year = -1 if ymd[0] in ("xx", "xxxx") else int(ymd[0])
            month = -1 if ymd[1] == "xx" else int(ymd[1])
            day = -1 if ymd[2] == "xx" else int(ymd[2])
        except (ValueError, AttributeError):
            return None
        if year == month == day == -1:
            return None
        if not (month == -1 or 1 <= month <= 12):
            return None
        if not (day == -1 or 1 <= day <= 31):
            return None
        return (year, month, day)


# ---------------------------------------------------------------- instantiation

def to_value(original_string, corenlp_value=None) -> Value:
    """Convert a string (or Value) to a Value object."""
    if isinstance(original_string, Value):
        return original_string
    if not corenlp_value:
        corenlp_value = original_string
    amount = NumberValue.parse(corenlp_value)
    if amount is not None:
        return NumberValue(amount, original_string)
    ymd = DateValue.parse(corenlp_value)
    if ymd is not None:
        if ymd[1] == ymd[2] == -1:
            return NumberValue(ymd[0], original_string)
        return DateValue(ymd[0], ymd[1], ymd[2], original_string)
    return StringValue(original_string)


def to_value_list(original_strings, corenlp_values=None) -> list:
    """Convert a list of strings to a de-duplicated list of Values."""
    assert isinstance(original_strings, (list, tuple, set))
    if corenlp_values is not None:
        assert isinstance(corenlp_values, (list, tuple, set))
        assert len(original_strings) == len(corenlp_values)
        return list(set(to_value(x, y) for (x, y) in zip(original_strings, corenlp_values)))
    return list(set(to_value(x) for x in original_strings))


def check_denotation(target_values, predicted_values) -> bool:
    """True if the predicted denotation is correct (official rule)."""
    if len(target_values) != len(predicted_values):
        return False
    for target in target_values:
        if not any(target.match(pred) for pred in predicted_values):
            return False
    return True


def check(predicted: list, gold: list, gold_canon: list | None = None) -> bool:
    """Official WTQ check of predicted strings against gold strings.

    ``gold_canon`` (optional) are the CoreNLP canonical values (``targetCanon``
    from tagged/data/*.tagged, see ``data.load_gold_canon``); the official
    script uses them, e.g. gold "100,000" -> 100000.0. Without them gold is
    parsed from the raw strings only. Predictions are stringified first.
    """
    pred = [p if isinstance(p, Value) else ("" if p is None else str(p))
            for p in (predicted or [])]
    gold_s = [str(g) for g in (gold or [])]
    if gold_canon is not None and len(gold_canon) == len(gold_s):
        targets = to_value_list(gold_s, [str(c) if c is not None else "" for c in gold_canon])
    else:
        targets = to_value_list(gold_s)
    return check_denotation(targets, to_value_list(pred))


# ---------------------------------------------------------------- TSV escapes

def tsv_unescape(x: str) -> str:
    r"""Unescape a WTQ TSV field: \n -> newline, \p -> |, \\ -> \ (single pass)."""
    out = []
    i = 0
    n = len(x)
    while i < n:
        c = x[i]
        if c == "\\" and i + 1 < n:
            nxt = x[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "p":
                out.append("|")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(c)
        i += 1
    return "".join(out)


def tsv_unescape_list(x: str) -> list:
    """Split a WTQ TSV list field on '|' and unescape each item."""
    return [tsv_unescape(y) for y in x.split("|")]
