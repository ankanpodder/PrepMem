"""The function pool: deterministic data-prep functions the Programmer chooses from.

Every pool function takes a DataFrame plus keyword arguments and returns
``(output_values, value_mapping)``:

* ``output_values`` -- a list of strings, one per row (``""`` = empty / unparseable);
* ``value_mapping`` -- for functions over a single source column, a dict mapping
  each distinct raw cell string to its output string (empty dict otherwise).

Functions never mutate the input DataFrame. ``filter_columns`` is the exception to
the return convention: it returns a new DataFrame.

``calculate`` and ``custom_code`` evaluate user/LLM-written expressions with a
restricted AST interpreter (``_SafeEval``): nothing is ever passed to Python's
``eval``/``exec``. Disallowed syntax, names, or attributes raise ``UnsafeCode``.
"""
from __future__ import annotations

import ast
import calendar
import datetime as _dt
import inspect
import logging
import math
import operator
import re
from typing import Any, Callable, Optional

import pandas as pd

log = logging.getLogger(__name__)

__all__ = [
    "UnsafeCode", "extract", "calculate", "map_to_boolean", "concatenate", "to_numerical",
    "format_datetime", "clean_string", "custom_code", "filter_columns", "REGISTRY",
    "POOL_DOC", "to_number", "parse_date", "format_number", "function_params",
]


class UnsafeCode(ValueError):
    """Raised when an expression uses syntax, names or attributes outside the whitelist."""


# --------------------------------------------------------------------------- helpers

def _cell(v: Any) -> str:
    """Cell value -> string ('' for None/NaN; integral floats without '.0')."""
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return format_number(v)
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def format_number(v: Any) -> str:
    """Format a number: integral -> '12', otherwise shortest repr (e.g. '1.125')."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f) or math.isinf(f):
        return ""
    if f.is_integer() and abs(f) < 1e15:
        return str(int(f))
    r = repr(round(f, 10))
    return r


def _out(v: Any) -> str:
    """Any produced value -> output string."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return format_number(v)
    if isinstance(v, (list, tuple)):
        return ", ".join(_out(x) for x in v)
    if isinstance(v, _SafeMatch):
        return v.group(0)
    return str(v)


def _col_values(df: pd.DataFrame, column: str) -> list[str]:
    if not isinstance(column, str):
        raise TypeError(f"column must be a string, got {type(column).__name__}")
    if column not in df.columns:
        raise KeyError(f"column {column!r} not found; available columns: {list(map(str, df.columns))}")
    return [_cell(v) for v in df[column].tolist()]


def _as_list(columns: Any) -> list[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        return [columns]
    return [str(c) for c in columns]


def _mapping(raw: list[str], out: list[str]) -> dict[str, str]:
    m: dict[str, str] = {}
    for r, o in zip(raw, out):
        if r not in m:
            m[r] = o
    return m


# ------------------------------------------------------------------ number parsing

_EMPTY_TOKENS = {"", "-", "--", "—", "–", "−", "n/a", "na", "none", "null", "nan", "?", "tbd", "tba", "x"}
_VULGAR = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125, "⅜": 0.375,
           "⅝": 0.625, "⅞": 0.875, "⅕": 0.2, "⅖": 0.4, "⅗": 0.6, "⅘": 0.8, "⅙": 1 / 6, "⅚": 5 / 6}
_NUM_RE = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?|(?<![\d])\.\d+")
_MIXED_RE = re.compile(r"(?<![\d./])(-?)(\d+)(?:\s+|-)(\d+)/(\d+)(?![\d/])")
_FRAC_RE = re.compile(r"(?<![\d./])(-?)(\d+)/(\d+)(?![\d/])")


def _clean_num_text(s: str) -> str:
    t = s.strip().replace("−", "-").replace(" ", " ").replace(" ", " ")
    t = re.sub(r"\[[^\]]*\]", "", t)              # footnote markers like [1]
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)  # thousands separators
    t = re.sub(r"(?<=\d) (?=\d{3}(?!\d)(?!\s*/))", "", t) if re.fullmatch(r"[\d ]+", t.strip()) else t
    return t


def to_number(s: Any, mode: str = "first_number") -> Optional[float]:
    """Parse a messy cell into a float, or None.

    Modes: ``first_number`` (first number in the text; ranges "5–7" -> 5),
    ``fraction`` (like first_number but "3/4" -> 0.75), ``strip`` (drop every
    non-numeric character, parse the rest). In every mode mixed fractions
    ("1-1/8", "1 1/8") -> 1.125 and vulgar fractions ("1½") are understood; the
    unicode minus "−" is a minus sign; "45%" -> 45 (percent sign dropped).
    """
    if s is None:
        return None
    if isinstance(s, bool):
        return float(s)
    if isinstance(s, (int, float)):
        return None if (isinstance(s, float) and math.isnan(s)) else float(s)
    raw = str(s)
    t = _clean_num_text(raw)
    if t.strip().strip('"\'').lower() in _EMPTY_TOKENS:
        return None
    # vulgar fractions: "1½" -> "1 1/2"-like value
    for ch, val in _VULGAR.items():
        if ch in t:
            m = re.search(r"(-?\d+)?\s*" + re.escape(ch), t)
            if m:
                whole = float(m.group(1)) if m.group(1) else 0.0
                return whole - val if whole < 0 else whole + val
    first = _NUM_RE.search(t)
    mixed = _MIXED_RE.search(t) if first is not None else None
    if mixed and mixed.start() == first.start():
        den = float(mixed.group(4))
        if den != 0:
            v = float(mixed.group(2)) + float(mixed.group(3)) / den
            return -v if mixed.group(1) else v
    if mode == "strip":
        neg = bool(re.match(r"^\s*[\"'(]?\s*-", t))
        digits = re.sub(r"[^\d.]", "", t)
        if digits.count(".") > 1:
            head, rest = digits.split(".", 1)
            digits = head + "." + rest.replace(".", "")
        if not digits or digits == ".":
            return None
        try:
            v = float(digits)
        except ValueError:
            return None
        return -v if neg else v
    if first is None:
        return None
    if mode == "fraction":
        fr = _FRAC_RE.search(t)
        if fr and fr.start() == first.start():
            den = float(fr.group(3))
            if den != 0:
                v = float(fr.group(2)) / den
                return -v if fr.group(1) else v
    try:
        return float(first.group(0))
    except ValueError:
        return None


# -------------------------------------------------------------------- date parsing

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}


def _valid(y: Optional[int], m: Optional[int], d: Optional[int]) -> bool:
    if m is not None and not 1 <= m <= 12:
        return False
    if d is not None:
        if m is None:
            return False
        maxd = calendar.monthrange(y if y else 2000, m)[1]  # unknown year: allow Feb 29
        if not 1 <= d <= maxd:
            return False
    return True


def _year4(y: str) -> int:
    v = int(y)
    if len(y) <= 2:
        v += 2000 if v < 50 else 1900
    return v


def parse_date(s: Any) -> Optional[tuple[Optional[int], Optional[int], Optional[int]]]:
    """Parse a messy date string into (year, month, day); unknown parts are None.

    Returns None if nothing date-like is found. Handles ISO dates, d/m/y and m/d/y
    (day-first when the first number is > 12 or the separator is '.'), "11-24",
    "02/22", "September 1", "December 1, 2013", "1 December 2013", "Jan. 1st",
    "March 2010", "1994", seasons like "2013-14" (-> year 2013).
    """
    t = _cell(s).strip().lower()
    if not t:
        return None
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = t.replace("−", "-").replace("–", "-").replace("—", "-").strip()
    m = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid(y, mo, d):
            return (y, mo, d)
    m = re.match(r"^(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})(?!\d)", t)
    if m:
        a, b, y = int(m.group(1)), int(m.group(3)), _year4(m.group(4))
        if m.group(2) == ".":
            d, mo = a, b
        else:
            mo, d = a, b
        if not _valid(y, mo, d):
            mo, d = d, mo
        if _valid(y, mo, d):
            return (y, mo, d)
    m = re.match(r"^(\d{1,2})[-/](\d{1,2})$", t)
    if m:
        mo, d = int(m.group(1)), int(m.group(2))
        if not _valid(None, mo, d):
            mo, d = d, mo
        if _valid(None, mo, d):
            return (None, mo, d)
        return None
    t2 = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    tokens = re.findall(r"[a-z]+|\d+", t2)
    month = None
    nums: list[str] = []
    for tok in tokens:
        if tok.isalpha():
            if month is None and tok in _MONTHS:
                month = _MONTHS[tok]
        else:
            nums.append(tok)
    year = None
    year_idx = None
    for i, n in enumerate(nums):
        if len(n) == 4 and 1000 <= int(n) <= 2999:
            year, year_idx = int(n), i
            break
    if month is not None:
        day = None
        for i, n in enumerate(nums):
            if i != year_idx and len(n) <= 2 and 1 <= int(n) <= 31:
                day = int(n)
                break
        if day is not None and not _valid(year, month, day):
            day = None
        if year is None and day is None:
            # e.g. "May '94" or "Sept 94": two-digit year after the month
            m2 = re.search(r"['\u2019](\d{2})(?!\d)", t2)
            if m2:
                year = _year4(m2.group(1))
        return (year, month, day)
    if year is not None and year_idx == 0:
        return (year, None, None)
    return None


def _fmt_date(y: Optional[int], m: Optional[int], d: Optional[int], fmt: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(fmt):
        ch = fmt[i]
        if ch == "%" and i + 1 < len(fmt):
            c = fmt[i + 1]
            if c == "Y":
                out.append(f"{y:04d}" if y else "XXXX")
            elif c == "y":
                out.append(f"{y % 100:02d}" if y else "XX")
            elif c == "m":
                out.append(f"{m:02d}" if m else "XX")
            elif c == "d":
                out.append(f"{d:02d}" if d else "XX")
            elif c == "B":
                out.append(calendar.month_name[m] if m else "XX")
            elif c == "b":
                out.append(calendar.month_abbr[m] if m else "XX")
            elif c == "%":
                out.append("%")
            elif y and m and d:
                out.append(_dt.date(y, m, d).strftime("%" + c))
            else:
                out.append("XX")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# ------------------------------------------------------------- safe AST evaluator

class _SafeMatch:
    """Minimal, attribute-safe stand-in for re.Match."""

    __slots__ = ("_m",)

    def __init__(self, m: re.Match):
        self._m = m

    def group(self, *g):
        r = self._m.group(*g) if g else self._m.group(0)
        if isinstance(r, tuple):
            return tuple("" if x is None else x for x in r)
        return "" if r is None else r

    def groups(self):
        return tuple("" if x is None else x for x in self._m.groups())

    def start(self, g=0):
        return self._m.start(g)

    def end(self, g=0):
        return self._m.end(g)

    def __bool__(self):
        return True


def _as_str(x: Any, what: str) -> str:
    if not isinstance(x, str):
        raise TypeError(f"{what} must be a string, got {type(x).__name__}")
    return x


def re_search(pattern: str, x: Any, group: Any = 0) -> str:
    """Return the requested group of the first regex match in x ('' if no match)."""
    m = re.search(_as_str(pattern, "pattern"), _cell(x))
    if not m:
        return ""
    r = m.group(group)
    return "" if r is None else r


def re_sub(pattern: str, repl: str, x: Any, count: int = 0) -> str:
    return re.sub(_as_str(pattern, "pattern"), _as_str(repl, "repl"), _cell(x), count=int(count))


class _SafeRe:
    """The ``re`` name inside custom_code: only a few functions, on strings only."""

    @staticmethod
    def search(p, s, flags=0):
        m = re.search(_as_str(p, "pattern"), _as_str(s, "string"), int(flags))
        return _SafeMatch(m) if m else None

    @staticmethod
    def match(p, s, flags=0):
        m = re.match(_as_str(p, "pattern"), _as_str(s, "string"), int(flags))
        return _SafeMatch(m) if m else None

    @staticmethod
    def fullmatch(p, s, flags=0):
        m = re.fullmatch(_as_str(p, "pattern"), _as_str(s, "string"), int(flags))
        return _SafeMatch(m) if m else None

    @staticmethod
    def sub(p, r, s, count=0, flags=0):
        return re.sub(_as_str(p, "pattern"), _as_str(r, "repl"), _as_str(s, "string"),
                      count=int(count), flags=int(flags))

    @staticmethod
    def findall(p, s, flags=0):
        return re.findall(_as_str(p, "pattern"), _as_str(s, "string"), int(flags))

    @staticmethod
    def split(p, s, maxsplit=0, flags=0):
        return re.split(_as_str(p, "pattern"), _as_str(s, "string"), maxsplit=int(maxsplit),
                        flags=int(flags))

    I = IGNORECASE = re.IGNORECASE


_SAFE_RE = _SafeRe()

_STR_METHODS = frozenset({
    "lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit", "replace", "startswith",
    "endswith", "find", "rfind", "index", "rindex", "isdigit", "isalpha", "isalnum", "isnumeric",
    "isdecimal", "isspace", "isupper", "islower", "title", "capitalize", "casefold", "count",
    "join", "zfill", "partition", "rpartition", "splitlines", "swapcase", "removeprefix",
    "removesuffix",
})
_MATCH_METHODS = frozenset({"group", "groups", "start", "end"})
_RE_ATTRS = frozenset({"search", "match", "fullmatch", "sub", "findall", "split", "I", "IGNORECASE"})
_LIST_METHODS = frozenset({"index", "count"})
_ALL_ATTRS = _STR_METHODS | _MATCH_METHODS | _RE_ATTRS | _LIST_METHODS

_BINOPS: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CMPOPS: dict[type, Callable] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b, ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
_ALLOWED_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.IfExp, ast.Subscript, ast.Slice, ast.Call, ast.Attribute, ast.Tuple,
    ast.List, ast.keyword, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    *tuple(_BINOPS), *tuple(_CMPOPS),
)
_MAX_SEQ = 100_000


class _SafeEval:
    """Restricted expression interpreter (no eval/exec).

    ``names`` are plain variables; ``funcs`` are callable names. Attribute access is
    allowed only as a method call whose name is whitelisted for the receiver's type.
    """

    def __init__(self, source: str, names: set[str], funcs: dict[str, Callable]):
        self.funcs = funcs
        self.allowed_names = set(names) | set(funcs)
        code = (source or "").strip()
        if code.startswith("return "):
            code = code[len("return "):]
        try:
            tree = ast.parse(code, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"syntax error in expression {code!r}: {e.msg}") from None
        self.arg_alias: Optional[str] = None
        body = tree.body
        if isinstance(body, ast.Lambda):
            a = body.args
            if len(a.args) != 1 or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
                raise UnsafeCode("lambda must take exactly one argument (the cell value)")
            self.arg_alias = a.args[0].arg
            body = body.body
        self.body = body
        self._check(body)

    def _check(self, node: ast.AST) -> None:
        for n in ast.walk(node):
            if not isinstance(n, _ALLOWED_NODES):
                raise UnsafeCode(f"disallowed syntax: {type(n).__name__}")
            if isinstance(n, ast.Name):
                if n.id.startswith("_") or (n.id not in self.allowed_names and n.id != self.arg_alias):
                    raise UnsafeCode(f"name {n.id!r} is not allowed")
            elif isinstance(n, ast.Attribute):
                if n.attr.startswith("_") or n.attr not in _ALL_ATTRS:
                    raise UnsafeCode(f"attribute {n.attr!r} is not allowed")
            elif isinstance(n, ast.Constant):
                if not isinstance(n.value, (str, int, float, bool, type(None))):
                    raise UnsafeCode(f"constant of type {type(n.value).__name__} is not allowed")
            elif isinstance(n, ast.Call):
                if not isinstance(n.func, (ast.Name, ast.Attribute)):
                    raise UnsafeCode("only direct calls of allowed functions/methods are allowed")
                if isinstance(n.func, ast.Name) and n.func.id not in self.funcs:
                    raise UnsafeCode(f"calling {n.func.id!r} is not allowed")
                for kw in n.keywords:
                    if kw.arg is None:
                        raise UnsafeCode("**kwargs is not allowed")

    def run(self, env: dict[str, Any]) -> Any:
        if self.arg_alias and self.arg_alias not in env and "x" in env:
            env = dict(env)
            env[self.arg_alias] = env["x"]
        return self._ev(self.body, env)

    # -- interpreter
    def _ev(self, n: ast.AST, env: dict) -> Any:
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            if n.id in self.funcs:
                raise UnsafeCode(f"function {n.id!r} can only be called")
            raise NameError(f"name {n.id!r} is not defined")
        if isinstance(n, ast.BinOp):
            a, b = self._ev(n.left, env), self._ev(n.right, env)
            op = type(n.op)
            if op is ast.Pow:
                self._check_pow(a, b)
            if op is ast.Mult:
                self._check_mul(a, b)
            if op in (ast.Add,) and isinstance(a, (str, list, tuple)) and isinstance(b, (str, list, tuple)):
                if len(a) + len(b) > _MAX_SEQ:
                    raise ValueError("result too large")
            if op is ast.Mod and isinstance(a, str):
                raise UnsafeCode("string %-formatting is not allowed")
            return _BINOPS[op](a, b)
        if isinstance(n, ast.UnaryOp):
            v = self._ev(n.operand, env)
            if isinstance(n.op, ast.Not):
                return not v
            if isinstance(n.op, ast.USub):
                return -v
            return +v
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                v: Any = True
                for e in n.values:
                    v = self._ev(e, env)
                    if not v:
                        return v
                return v
            v = False
            for e in n.values:
                v = self._ev(e, env)
                if v:
                    return v
            return v
        if isinstance(n, ast.Compare):
            left = self._ev(n.left, env)
            for op, comp in zip(n.ops, n.comparators):
                right = self._ev(comp, env)
                if not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return self._ev(n.body, env) if self._ev(n.test, env) else self._ev(n.orelse, env)
        if isinstance(n, ast.Subscript):
            obj = self._ev(n.value, env)
            if not isinstance(obj, (str, list, tuple, dict)):
                raise UnsafeCode(f"indexing {type(obj).__name__} is not allowed")
            sl = n.slice
            if isinstance(sl, ast.Slice):
                idx = slice(*(self._ev(p, env) if p is not None else None
                              for p in (sl.lower, sl.upper, sl.step)))
            else:
                idx = self._ev(sl, env)
            return obj[idx]
        if isinstance(n, (ast.Tuple, ast.List)):
            vals = [self._ev(e, env) for e in n.elts]
            return tuple(vals) if isinstance(n, ast.Tuple) else vals
        if isinstance(n, ast.Call):
            args = [self._ev(a, env) for a in n.args]
            kwargs = {kw.arg: self._ev(kw.value, env) for kw in n.keywords}
            if isinstance(n.func, ast.Name):
                return self.funcs[n.func.id](*args, **kwargs)
            recv = self._ev(n.func.value, env)
            return self._method(recv, n.func.attr)(*args, **kwargs)
        if isinstance(n, ast.Attribute):
            recv = self._ev(n.value, env)
            if isinstance(recv, _SafeRe) and n.attr in ("I", "IGNORECASE"):
                return re.IGNORECASE
            raise UnsafeCode(f"attribute {n.attr!r} can only be called as a method")
        raise UnsafeCode(f"disallowed syntax: {type(n).__name__}")

    @staticmethod
    def _method(recv: Any, attr: str) -> Callable:
        if attr.startswith("_"):
            raise UnsafeCode(f"attribute {attr!r} is not allowed")
        if isinstance(recv, str) and attr in _STR_METHODS:
            return getattr(recv, attr)
        if isinstance(recv, _SafeMatch) and attr in _MATCH_METHODS:
            return getattr(recv, attr)
        if isinstance(recv, _SafeRe) and attr in _RE_ATTRS - {"I", "IGNORECASE"}:
            return getattr(recv, attr)
        if isinstance(recv, (list, tuple)) and attr in _LIST_METHODS:
            return getattr(recv, attr)
        if recv is None:
            raise AttributeError(f"'NoneType' has no method {attr!r} (no regex match?)")
        raise UnsafeCode(f"method {attr!r} is not allowed on {type(recv).__name__}")

    @staticmethod
    def _check_pow(a: Any, b: Any) -> None:
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return
        if abs(b) > 1000:
            raise ValueError("exponent too large")
        if isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a).bit_length() * b > 100_000:
            raise ValueError("result too large")

    @staticmethod
    def _check_mul(a: Any, b: Any) -> None:
        for s, k in ((a, b), (b, a)):
            if isinstance(s, (str, list, tuple)) and isinstance(k, int) and len(s) * k > _MAX_SEQ:
                raise ValueError("result too large")


def _safe_round(v, nd=None):
    return round(float(v), int(nd)) if nd is not None else round(float(v))


_ARITH_FUNCS: dict[str, Callable] = {"abs": abs, "round": _safe_round, "min": min, "max": max}


def _to_int(v: Any, base: int = 10) -> int:
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        try:
            return int(s, base)
        except ValueError:
            return int(float(s))
    return int(v)


def _to_float(v: Any) -> float:
    if isinstance(v, str):
        return float(v.strip().replace(",", "").replace("−", "-"))
    return float(v)


def _safe_str(v: Any = "") -> str:
    if isinstance(v, float):
        return format_number(v)
    if isinstance(v, (str, int, bool, type(None))):
        return str(v)
    if isinstance(v, (list, tuple)):
        return str(v)
    return _out(v)


def _safe_len(v: Any) -> int:
    if not isinstance(v, (str, list, tuple, dict)):
        raise TypeError(f"len() of {type(v).__name__}")
    return len(v)


_CODE_FUNCS: dict[str, Callable] = {
    "int": _to_int, "float": _to_float, "str": _safe_str, "len": _safe_len, "round": _safe_round,
    "abs": abs, "min": min, "max": max, "bool": bool, "re_search": re_search, "re_sub": re_sub,
}


# ------------------------------------------------------------------ pool functions

def extract(df: pd.DataFrame, column: str, pattern: str, group: Any = 1,
            default: str = "", ignore_case: bool = False) -> tuple[list, dict]:
    """Regex search per cell; output = the requested group (stripped) or ``default``."""
    raw = _col_values(df, column)
    rx = re.compile(_as_str(pattern, "pattern"), re.IGNORECASE if ignore_case else 0)
    if isinstance(group, str) and group.isdigit():
        group = int(group)
    if isinstance(group, int) and group > rx.groups:
        if rx.groups == 0 and group == 1:
            group = 0  # lenient: no capture group in the pattern -> whole match
        else:
            raise ValueError(f"pattern {pattern!r} has only {rx.groups} group(s), asked for {group}")
    out = []
    for v in raw:
        m = rx.search(v)
        if m is None or m.group(group) is None:
            out.append(_cell(default))
        else:
            out.append(m.group(group).strip())
    return out, _mapping(raw, out)


def calculate(df: pd.DataFrame, columns: Any = None, expression: str = "") -> tuple[list, dict]:
    """Arithmetic over numeric columns, e.g. ``col("Gold") + col("Silver")``.

    Each referenced cell is parsed with ``to_number``; a row with an unparseable
    referenced value (or a math error) yields "". Bare names equal to column names
    are also accepted.
    """
    cols = _as_list(columns)
    tree_names = set()
    try:
        parsed = ast.parse((expression or "").strip(), mode="eval")
        for n in ast.walk(parsed):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "col" \
                    and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                tree_names.add(n.args[0].value)
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "x":
                sl = n.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    tree_names.add(sl.value)
            if isinstance(n, ast.Name) and n.id in df.columns:
                tree_names.add(n.id)
    except SyntaxError as e:
        raise ValueError(f"syntax error in expression {expression!r}: {e.msg}") from None
    used = list(dict.fromkeys(cols + sorted(tree_names)))
    missing = [c for c in used if c not in df.columns]
    if missing:
        raise KeyError(f"columns {missing} not found; available columns: {list(map(str, df.columns))}")
    bare = {c for c in used if c.isidentifier()}
    ev = _SafeEval(expression, names={"x"} | bare, funcs={**_ARITH_FUNCS, "col": lambda c: None})
    raws = {c: _col_values(df, c) for c in used}
    out = []
    first_err: Optional[str] = None
    n_err = n_eval = 0
    for i in range(len(df)):
        nums = {c: to_number(raws[c][i]) for c in used}
        if any(v is None for v in nums.values()):
            out.append("")
            continue

        def col(name, _nums=nums):
            if name not in _nums:
                raise KeyError(f"column {name!r} not found")
            return _nums[name]

        ev.funcs["col"] = col
        n_eval += 1
        env = {"x": nums, **{c: nums[c] for c in bare}}
        try:
            out.append(_out(ev.run(env)))
        except UnsafeCode:
            raise
        except Exception as e:  # per-row math error (e.g. division by zero)
            n_err += 1
            first_err = first_err or f"{type(e).__name__}: {e}"
            out.append("")
    if n_err and n_err == n_eval:
        raise ValueError(f"expression failed on every row: {first_err}")
    mapping = _mapping(raws[used[0]], out) if len(used) == 1 else {}
    return out, mapping


_FALSY = {"", "no", "n", "false", "f", "0", "-", "—", "–", "none", "x", "✗", "✘"}


def map_to_boolean(df: pd.DataFrame, column: str, true_values: Any = None,
                   pattern: Optional[str] = None) -> tuple[list, dict]:
    """Map cells to "1"/"0". True if the (case-insensitive, stripped) cell is in
    ``true_values``, or ``pattern`` regex-matches (case-insensitive); with neither
    given, true for any non-empty cell not like no/false/0/-."""
    raw = _col_values(df, column)
    tv = {str(v).strip().lower() for v in _as_list(true_values)} if true_values is not None else None
    rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    out = []
    for v in raw:
        s = v.strip().lower()
        if tv is None and rx is None:
            b = s not in _FALSY
        else:
            b = (tv is not None and s in tv) or (rx is not None and rx.search(v) is not None)
        out.append("1" if b else "0")
    return out, _mapping(raw, out)


def concatenate(df: pd.DataFrame, columns: Any, sep: str = " ") -> tuple[list, dict]:
    """Join the (stripped) values of several columns with ``sep`` (empty parts skipped)."""
    cols = _as_list(columns)
    if not cols:
        raise ValueError("concatenate needs at least one column")
    raws = [_col_values(df, c) for c in cols]
    out = [str(sep).join(p for p in (r[i].strip() for r in raws) if p) for i in range(len(df))]
    return out, (_mapping(raws[0], out) if len(cols) == 1 else {})


def to_numerical(df: pd.DataFrame, column: str, mode: str = "first_number") -> tuple[list, dict]:
    """Parse numbers robustly (see ``to_number``); unparseable -> ""."""
    if mode not in ("first_number", "fraction", "strip"):
        raise ValueError(f"mode must be 'first_number', 'fraction' or 'strip', got {mode!r}")
    raw = _col_values(df, column)
    out = []
    for v in raw:
        n = to_number(v, mode)
        out.append("" if n is None else format_number(n))
    return out, _mapping(raw, out)


def format_datetime(df: pd.DataFrame, column: str, out_format: str = "%Y-%m-%d") -> tuple[list, dict]:
    """Parse mixed date formats and re-format them. Unknown parts become X's
    (year -> "XXXX", month/day -> "XX"); unparseable cells -> ""."""
    if not isinstance(out_format, str) or "%" not in out_format:
        raise ValueError(f"out_format must be a strftime-style string, got {out_format!r}")
    raw = _col_values(df, column)
    cache: dict[str, str] = {}
    out = []
    for v in raw:
        if v not in cache:
            p = parse_date(v)
            cache[v] = "" if p is None else _fmt_date(*p, out_format)
        out.append(cache[v])
    return out, _mapping(raw, out)


def clean_string(df: pd.DataFrame, column: str, mapping: dict) -> tuple[list, dict]:
    """Exact-value replacement (a stripped-value match is also accepted); others unchanged."""
    if not isinstance(mapping, dict):
        raise TypeError("mapping must be a dict {raw value: replacement}")
    raw = _col_values(df, column)
    m = {str(k): _cell(v) for k, v in mapping.items()}
    ms = {k.strip(): v for k, v in m.items()}
    out = [m[v] if v in m else ms.get(v.strip(), v) for v in raw]
    return out, _mapping(raw, out)


def custom_code(df: pd.DataFrame, column: str, code: str) -> tuple[list, dict]:
    """Apply a restricted single-expression lambda body over ``x`` (the cell string).

    Raises UnsafeCode for anything outside the whitelist. Per-cell runtime errors
    give ""; if every non-empty cell errors, a ValueError with the first error is raised.
    """
    raw = _col_values(df, column)
    ev = _SafeEval(_as_str(code, "code"), names={"x", "re"}, funcs=_CODE_FUNCS)
    out = []
    n_err = n_nonempty = 0
    first_err: Optional[str] = None
    cache: dict[str, str] = {}
    for v in raw:
        if v.strip():
            n_nonempty += 1
        if v in cache:
            out.append(cache[v])
            continue
        try:
            r = _out(ev.run({"x": v, "re": _SAFE_RE}))
        except UnsafeCode:
            raise
        except Exception as e:
            if v.strip():
                n_err += 1
                first_err = first_err or f"{type(e).__name__}: {e} (on value {v!r})"
            r = ""
        cache[v] = r
        out.append(r)
    if n_nonempty and n_err >= n_nonempty:
        raise ValueError(f"code failed on every non-empty value: {first_err}")
    return out, _mapping(raw, out)


def filter_columns(df: pd.DataFrame, keep_columns: Any) -> pd.DataFrame:
    """Return a new DataFrame with only ``keep_columns`` (existing ones, in that order).
    If none of them exist, all columns are kept."""
    keep = [c for c in dict.fromkeys(_as_list(keep_columns)) if c in df.columns]
    if not keep:
        return df.copy()
    return df.loc[:, keep].copy()


REGISTRY: dict[str, Callable] = {
    "extract": extract,
    "calculate": calculate,
    "map_to_boolean": map_to_boolean,
    "concatenate": concatenate,
    "to_numerical": to_numerical,
    "format_datetime": format_datetime,
    "clean_string": clean_string,
    "custom_code": custom_code,
    "filter_columns": filter_columns,
}

# Functions whose output depends on several columns (the rest take one "column").
MULTI_COLUMN = frozenset({"calculate", "concatenate"})


def function_params(name: str) -> list[str]:
    """Names of a pool function's keyword arguments (excluding df)."""
    return [p for p in inspect.signature(REGISTRY[name]).parameters if p != "df"]


POOL_DOC = """\
Function pool (every function also receives the table; give only the arguments below).
All outputs are strings, one per row; "" means empty/unparseable.

1. extract(column, pattern, group=1, default="", ignore_case=false)
   Regex search in each cell of `column`; output the capture `group` (stripped), or `default` if no match.
   e.g. country code from "Alejandro Valverde (ESP)": pattern="\\\\(([A-Z]{3})\\\\)", group=1 -> "ESP".
2. calculate(columns, expression)
   Arithmetic over numeric columns. Refer to a column as col("Name") (or x["Name"]). Cells are parsed as
   numbers first ("1,234" -> 1234). Allowed: + - * / // % **, unary -, numbers, abs/round/min/max.
   e.g. columns=["Gold","Silver"], expression="col(\\"Gold\\") + col(\\"Silver\\")".
3. map_to_boolean(column, true_values=null, pattern=null)
   Output "1"/"0": "1" if the cell (case-insensitive) is in the list `true_values` or matches regex `pattern`.
4. concatenate(columns, sep=" ")
   Join the values of several columns with `sep`.
5. to_numerical(column, mode="first_number")
   Robust number parsing: "1,234"->1234, "45%"->45, "$3.5"->3.5, "2*"->2, "12th"->12, "−3"->-3,
   "1-1/8"->1.125, "1½"->1.5. mode="first_number": first number in the text (range "5–7" -> 5);
   mode="fraction": also "3/4" -> 0.75; mode="strip": delete every non-digit character then parse.
6. format_datetime(column, out_format="%Y-%m-%d")
   Parse mixed date formats ("December 1, 2013", "Jan. 1st", "02/22", "11-24", "1994", "2013-05-01")
   and output them as `out_format`. Unknown parts are filled with X: missing year -> "XXXX-11-24",
   missing day -> "2010-03-XX", year only -> "1994-XX-XX". This keeps text sorting chronological;
   to test a month use e.g. col LIKE '%-02-%' or substr(col, 6, 2) = '02'.
7. clean_string(column, mapping)
   Exact value replacement with a dict {"old value": "new value"}; unmapped values stay unchanged.
8. custom_code(column, code)
   A single Python expression over x (the cell string), like a lambda body, e.g. "x.split('(')[0].strip()".
   Allowed: string methods (lower, upper, strip, split, replace, startswith, endswith, find, isdigit, ...),
   indexing/slicing, int/float/str/len/round/abs/min/max, re_search(pattern, x, group) (returns "" if no
   match), re_sub(pattern, repl, x), comparisons, and/or/not, `in`, `a if cond else b`.
   No imports, loops, assignments or other functions.
9. filter_columns(keep_columns)
   Keep only the listed columns (used only for filter operations).
"""
