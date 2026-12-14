"""Cross-question memory of data-prep operations (PrepMem core).

* ``MemoryStore``  -- per-table list of ``MemoryRecord`` (one store per table; the
  experiment resets it between tables).
* ``normalize_intent`` -- the string key used for exact matching.
* ``merged_groups`` -- groups of raw values that a step mapped to the same output.
* ``MemoryAgent.decide`` -- reuse / build / conflict_rebuild decision for one op.

Record versioning
-----------------
Records are never overwritten. A ``conflict_rebuild`` (and any fresh build) appends
a new record with a higher ``created_order``. Lookups therefore walk matching
records **newest first**: for an exact match the agent reuses the newest record
that passes the conflict check (older versions are only tried if the newer ones
conflict; versions whose output values are identical to an already-checked newer
version are skipped). If every version conflicts, the decision is
``conflict_rebuild`` against the newest one.

Conflict rule (a) details (documented choice)
---------------------------------------------
For each merged group we only look at raw values that *differ* from their mapped
output (case-insensitive): e.g. for {"hard"->"hard", "hard (i)"->"hard"} the raw
value "hard" is the output itself, so a question about "hard courts" does not
trigger the rule, but a question mentioning "hard (i)" does. The substring test
uses word boundaries. The token test fires if a question token (alphanumeric,
len >= 2, not a stopword) is a token of such a raw value but not of its output.
If rule (a) does not fire, the LLM judge (rule (b), role "memory_judge") is asked
once. A judge reply that cannot be parsed counts as a conflict (conservative).

Input guard (all memory modes)
------------------------------
A record's ``output_values`` were computed from the *work table* of the question
that built it, i.e. after the earlier steps of that question's plan. If the same
source column was e.g. normalized earlier in that plan but not in the current one
(or a derived source column was produced differently), the stored outputs do not
correspond to the current inputs. Each record therefore carries ``input_sig``, a
hash of its source columns' values at build time (``input_signature``), and is
only eligible for reuse when the current work table's source values hash the
same. Records without a signature (``None``) are treated as compatible. Ops with
an empty intent are never reused (an empty key would match unrelated ops).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import string
from typing import Optional

from .llm import LLMParseError, chat_json
from .types import MemoryRecord, Op, ReuseDecision, Step

log = logging.getLogger(__name__)

MODES = ("exact", "prepmem", "prepmem_noconflict")

# --------------------------------------------------------------------------- intent key

# Simple synonym folding applied token-wise after lowercasing / punctuation removal.
# Kept deliberately small so that the "exact" condition stays an honest exact cache.
_SYNONYMS = {
    "convert": "convert", "converts": "convert", "converted": "convert", "converting": "convert",
    "cast": "convert", "casts": "convert", "turn": "convert", "turns": "convert",
    "transform": "convert", "transforms": "convert", "change": "convert", "parse": "convert",
    "parses": "convert",
    "numeric": "number", "numerical": "number", "numbers": "number", "integer": "number",
    "integers": "number", "int": "number", "float": "number",
    "extract": "extract", "extracts": "extract", "get": "extract", "pull": "extract",
    "standardize": "normalize", "standardise": "normalize", "normalise": "normalize",
    "normalizes": "normalize", "clean": "normalize", "unify": "normalize",
    "dates": "date", "datetime": "date", "years": "year", "values": "value",
    "columns": "column", "into": "to",
}
_FILLER = {"the", "a", "an", "of", "column", "value", "values"}
_PUNCT = re.compile(r"[%s]" % re.escape(string.punctuation.replace("%", "")))


def normalize_intent(text: str) -> str:
    """Lowercase, strip punctuation (keeps '%' so strftime codes survive),
    collapse whitespace, fold a few synonyms, drop filler words
    ("the", "a", "an", "of", "column", "value(s)")."""
    t = (text or "").lower()
    t = _PUNCT.sub(" ", t)
    toks = []
    for tok in t.split():
        tok = _SYNONYMS.get(tok, tok)
        if tok in _FILLER:
            continue
        toks.append(tok)
    return " ".join(toks)


def input_signature(df, columns) -> Optional[str]:
    """sha1 of the values of ``columns`` in ``df`` (cells stringified); None if a column
    is missing or ``df`` is None."""
    if df is None:
        return None
    cols = list(columns or [])
    if any(c not in df.columns for c in cols):
        return None
    from .functions import _cell
    blob = json.dumps([[str(c)] + [_cell(v) for v in df[c].tolist()] for c in cols],
                      ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _compatible(rec: MemoryRecord, input_sig: Optional[str]) -> bool:
    rs = getattr(rec, "input_sig", None)
    return input_sig is None or rs is None or rs == input_sig


def record_key(table_id: str, op_type: str, source_columns, intent_norm: str) -> tuple:
    return (table_id, op_type, tuple(source_columns), intent_norm)


# --------------------------------------------------------------------------- merged groups

def merged_groups(value_mapping: dict) -> list[list[str]]:
    """Groups (>= 2 distinct raw values) of raw values sharing the same output.
    Each group is sorted; groups are sorted by their output string."""
    by_out: dict[str, set] = {}
    for raw, out in (value_mapping or {}).items():
        by_out.setdefault(str(out), set()).add(str(raw))
    return [sorted(v) for k, v in sorted(by_out.items()) if len(v) >= 2]


# --------------------------------------------------------------------------- store

class MemoryStore:
    """Stores records for (normally) one table. Records are append-only."""

    def __init__(self, table_id: Optional[str] = None):
        self.table_id = table_id
        self._records: list[MemoryRecord] = []
        self._counter = 0

    def __len__(self) -> int:
        return len(self._records)

    def next_order(self) -> int:
        return self._counter

    def add(self, record: MemoryRecord) -> MemoryRecord:
        # created_order is assigned by the store so it is strictly increasing
        record.created_order = self._counter
        self._counter += 1
        self._records.append(record)
        return record

    def add_step(self, step: Step, table_id: str, question_id: str,
                 input_sig: Optional[str] = None) -> Optional[MemoryRecord]:
        """Store a successfully executed derive/normalize step; returns the record.
        ``input_sig``: ``input_signature`` of the source columns the step ran on."""
        op = step.op
        if not step.ok or op.op_type == "filter":
            return None
        rec = MemoryRecord(
            table_id=table_id,
            source_columns=list(op.source_columns),
            op_type=op.op_type,
            intent=op.intent,
            intent_norm=normalize_intent(op.intent),
            function=step.function,
            args=dict(step.args or {}),
            output_column=op.output_column or (op.source_columns[0] if op.source_columns else ""),
            output_values=list(step.output_values),
            value_mapping=dict(step.value_mapping or {}),
            question_id=question_id,
            created_order=-1,
        )
        rec.input_sig = input_sig  # type: ignore[attr-defined]  (see "Input guard")
        return self.add(rec)

    def records(self) -> list[MemoryRecord]:
        return list(self._records)

    def candidates(self, table_id: str, op_type: str, source_columns) -> list[MemoryRecord]:
        """Records with the same table, op type and source columns, newest first."""
        sc = tuple(source_columns)
        out = [r for r in self._records
               if r.table_id == table_id and r.op_type == op_type and tuple(r.source_columns) == sc]
        return sorted(out, key=lambda r: -r.created_order)

    def find_exact_all(self, table_id, op_type, source_columns, intent_norm) -> list[MemoryRecord]:
        return [r for r in self.candidates(table_id, op_type, source_columns)
                if r.intent_norm == intent_norm]

    def find_exact(self, table_id, op_type, source_columns, intent_norm) -> Optional[MemoryRecord]:
        """Newest record with the exact key, or None."""
        found = self.find_exact_all(table_id, op_type, source_columns, intent_norm)
        return found[0] if found else None


# --------------------------------------------------------------------------- conflict rule (a)

_STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "is", "are", "was", "were", "be",
    "how", "many", "much", "what", "which", "who", "whom", "when", "where", "did", "does", "do",
    "and", "or", "than", "that", "this", "there", "with", "by", "from", "as", "it", "its",
    "number", "total", "most", "least", "first", "last", "after", "before", "has", "have", "had",
}
_TOK = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set:
    return {t for t in _TOK.findall(s.lower()) if len(t) >= 2 and t not in _STOP}


def rule_a(question: str, value_mapping: dict, groups: list[list[str]]) -> Optional[str]:
    """Return a reason string if rule (a) fires, else None."""
    q = (question or "").lower()
    qtoks = _tokens(q)
    for g in groups:
        for raw in g:
            out = str(value_mapping.get(raw, ""))
            rl = raw.strip().lower()
            if not rl or rl == out.strip().lower():
                continue
            pat = r"(?<![a-z0-9])" + re.escape(rl) + r"(?![a-z0-9])"
            if re.search(pat, q):
                return f"rule_a: raw value {raw!r} (-> {out!r}) appears in question"
            extra = (_tokens(raw) - _tokens(out)) & qtoks
            if extra:
                return (f"rule_a: question token(s) {sorted(extra)} appear in raw value {raw!r} "
                        f"but not in its output {out!r}")
    return None


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ("true", "yes", "y", "1")


# --------------------------------------------------------------------------- agent

class MemoryAgent:
    """Decides, for each planned op, whether to reuse a stored step.

    mode: "exact" (exact key only, no conflict check), "prepmem" (exact, else semantic
    with tau thresholds + judge, then conflict check), "prepmem_noconflict" (prepmem
    without the conflict check). Filter ops are always built.
    """

    def __init__(self, store: MemoryStore, embedder=None, llm=None, tracker=None,
                 mode: str = "prepmem", tau_high: float = 0.90, tau_low: float = 0.75,
                 max_versions: int = 3, max_groups_in_prompt: int = 12):
        if mode not in MODES:
            raise ValueError(f"unknown memory mode {mode!r}")
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.tracker = tracker
        self.mode = mode
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.max_versions = max_versions
        self.max_groups_in_prompt = max_groups_in_prompt

    # ---- embeddings
    def _embed_text(self, intent: str) -> str:
        return normalize_intent(intent) or (intent or "")

    def _record_embedding(self, rec: MemoryRecord):
        if rec.embedding is None:
            rec.embedding = list(self.embedder.embed([self._embed_text(rec.intent)])[0])
        return rec.embedding

    @staticmethod
    def _cosine(a, b) -> float:
        try:
            from .embed import cosine  # A's implementation when available
            return float(cosine(a, b))
        except Exception:  # pragma: no cover - fallback
            import math
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            if na == 0 or nb == 0:
                return 0.0
            return sum(x * y for x, y in zip(a, b)) / (na * nb)

    # ---- LLM judges
    def judge_same_operation(self, op: Op, rec: MemoryRecord, question: str) -> bool:
        msgs = [
            {"role": "system", "content": "You compare two data-preparation operations on the same "
             "table column(s). Answer with JSON only."},
            {"role": "user", "content": (
                f"Column(s): {op.source_columns}\nOperation type: {op.op_type}\n"
                f"Stored operation intent: {rec.intent!r} (implemented as {rec.function} "
                f"with args {_short(rec.args)})\n"
                f"New operation intent: {op.intent!r}\nNew question: {question!r}\n\n"
                "Would the stored operation produce exactly the column the new operation needs? "
                'Return {"same_operation": true} or {"same_operation": false}.')},
        ]
        try:
            obj = chat_json(self.llm, msgs, role="memory_judge", tracker=self.tracker)
        except LLMParseError:
            return False
        return isinstance(obj, dict) and _as_bool(obj.get("same_operation", False))

    def judge_needs_distinction(self, question: str, rec: MemoryRecord,
                                groups: list[list[str]]) -> tuple[bool, str]:
        shown = groups[: self.max_groups_in_prompt]
        lines = []
        for g in shown:
            out = rec.value_mapping.get(g[0], "")
            vals = ", ".join(repr(v) for v in g[:10])
            lines.append(f"- {vals}  -> all became {out!r}")
        msgs = [
            {"role": "system", "content": "You check whether a cached data-cleaning step is safe "
             "to reuse for a question. Answer with JSON only."},
            {"role": "user", "content": (
                f"Question: {question}\nColumn(s): {rec.source_columns}\n"
                f"Cached step ({rec.intent!r}) merged these raw values into one output:\n"
                + "\n".join(lines) +
                "\n\nDoes answering this question require distinguishing these raw values "
                "(i.e. would merging them change the answer)? "
                'Return {"needs_distinction": true or false, "reason": "..."}.')},
        ]
        try:
            obj = chat_json(self.llm, msgs, role="memory_judge", tracker=self.tracker)
        except LLMParseError as e:
            return True, f"judge unparseable -> conservative conflict ({e})"
        if not isinstance(obj, dict):
            return True, "judge returned non-object -> conservative conflict"
        return _as_bool(obj.get("needs_distinction", False)), str(obj.get("reason", ""))

    # ---- conflict check
    def conflict_check(self, question: str, rec: MemoryRecord) -> tuple[bool, str]:
        """Return (is_conflict, reason)."""
        groups = merged_groups(rec.value_mapping)
        if not groups:
            return False, "no merged groups"
        r = rule_a(question, rec.value_mapping, groups)
        if r:
            return True, r
        if self.llm is None:
            return False, "merged groups present; no judge available"
        needs, why = self.judge_needs_distinction(question, rec, groups)
        return (True, f"rule_b: judge says distinction needed: {why}") if needs else \
            (False, f"rule_b: judge says no distinction needed: {why}")

    # ---- main entry
    def decide(self, op: Op, question: str, table_id: str,
               input_sig: Optional[str] = None) -> ReuseDecision:
        """``input_sig``: ``input_signature`` of the op's source columns in the current
        work table; records built from different source values are not reused."""
        if op.op_type == "filter":
            return ReuseDecision(op=op, action="build", reason="filter ops are never reused")
        norm = normalize_intent(op.intent)
        if not norm:
            return ReuseDecision(op=op, action="build", reason="empty intent; never reused")
        check = self.mode == "prepmem"

        exact_all = self.store.find_exact_all(table_id, op.op_type, op.source_columns, norm)
        exact = [r for r in exact_all if _compatible(r, input_sig)]
        if exact_all and not exact and self.mode == "exact":
            return ReuseDecision(op=op, action="build",
                                 reason="exact key match but source values differ")
        if exact:
            if not check:
                return ReuseDecision(op=op, action="reuse", record=exact[0], match_kind="exact",
                                     similarity=1.0, reason="exact key match")
            seen_outputs = []
            first_reason = None
            for rec in exact[: self.max_versions]:
                if any(rec.output_values == s for s in seen_outputs):
                    continue
                seen_outputs.append(rec.output_values)
                conflict, why = self.conflict_check(question, rec)
                if not conflict:
                    return ReuseDecision(op=op, action="reuse", record=rec, match_kind="exact",
                                         similarity=1.0, reason=f"exact key match; {why}")
                first_reason = first_reason or why
            return ReuseDecision(op=op, action="conflict_rebuild", record=exact[0],
                                 match_kind="exact", similarity=1.0,
                                 reason=f"exact key match but conflict: {first_reason}")

        if self.mode == "exact":
            return ReuseDecision(op=op, action="build", reason="no exact key match")

        # semantic match (prepmem modes)
        cands = [r for r in self.store.candidates(table_id, op.op_type, op.source_columns)
                 if r.intent_norm and _compatible(r, input_sig)]
        if not cands or self.embedder is None:
            return ReuseDecision(op=op, action="build", reason="no candidate records")
        qv = self.embedder.embed([self._embed_text(op.intent)])[0]
        scored = [(self._cosine(qv, self._record_embedding(r)), r) for r in cands]
        scored.sort(key=lambda t: (-t[0], -t[1].created_order))
        sim, rec = scored[0]
        sim = float(sim)
        if sim >= self.tau_high:
            kind, why_match = "semantic", f"cosine {sim:.3f} >= tau_high"
        elif sim >= self.tau_low:
            if self.llm is None or not self.judge_same_operation(op, rec, question):
                return ReuseDecision(op=op, action="build", record=None, match_kind=None,
                                     similarity=sim,
                                     reason=f"cosine {sim:.3f} in judge band; judge said different")
            kind, why_match = "judge", f"cosine {sim:.3f} in judge band; judge said same"
        else:
            return ReuseDecision(op=op, action="build", similarity=sim,
                                 reason=f"best cosine {sim:.3f} < tau_low")
        if check:
            conflict, why = self.conflict_check(question, rec)
            if conflict:
                return ReuseDecision(op=op, action="conflict_rebuild", record=rec, match_kind=kind,
                                     similarity=sim, reason=f"{why_match}; conflict: {why}")
            why_match += f"; {why}"
        return ReuseDecision(op=op, action="reuse", record=rec, match_kind=kind, similarity=sim,
                             reason=why_match)


def step_from_record(op: Op, rec: MemoryRecord) -> Step:
    """A Step that re-applies a stored record's output values for the planned op."""
    out_col = op.output_column
    if op.op_type == "normalize" or not out_col:
        out_col = op.output_column or rec.output_column
    new_op = Op(op_type=op.op_type, source_columns=list(op.source_columns), intent=op.intent,
                output_column=out_col, keep_columns=list(op.keep_columns))
    return Step(op=new_op, function=rec.function, args=dict(rec.args),
                output_values=list(rec.output_values), value_mapping=dict(rec.value_mapping),
                code_repr=f"[reused from {rec.question_id}#{rec.created_order}] {rec.function}"
                          f"({_short(rec.args)})",
                ok=True, error=None, n_llm_calls=0)


def _short(obj, limit: int = 300) -> str:
    s = repr(obj)
    return s if len(s) <= limit else s[: limit - 3] + "..."
