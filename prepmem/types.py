"""Shared dataclasses for PrepMem. Signatures are fixed; see SPEC.md."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

OP_TYPES = ("derive", "normalize", "filter")
CONDITIONS = ("none", "naive", "exact", "prepmem", "prepmem_noconflict")
ROLES = ("planner", "programmer", "executor_fix", "analyzer", "memory_judge")


@dataclass
class Example:
    id: str
    question: str
    table_id: str
    answers: list[str]


@dataclass
class Op:
    op_type: str
    source_columns: list[str]
    intent: str
    output_column: Optional[str] = None
    keep_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Op":
        return Op(
            op_type=str(d.get("op_type", "")).lower(),
            source_columns=list(d.get("source_columns") or []),
            intent=str(d.get("intent", "")),
            output_column=d.get("output_column"),
            keep_columns=list(d.get("keep_columns") or []),
        )


@dataclass
class Step:
    op: Op
    function: str
    args: dict
    output_values: list
    value_mapping: dict
    code_repr: str
    ok: bool
    error: Optional[str] = None
    n_llm_calls: int = 0


@dataclass
class MemoryRecord:
    table_id: str
    source_columns: list[str]
    op_type: str
    intent: str
    intent_norm: str
    function: str
    args: dict
    output_column: str
    output_values: list
    value_mapping: dict
    question_id: str
    created_order: int
    embedding: Optional[list[float]] = None


@dataclass
class ReuseDecision:
    op: Op
    action: str  # "reuse" | "build" | "conflict_rebuild"
    record: Optional[MemoryRecord] = None
    match_kind: Optional[str] = None  # "exact" | "semantic" | "judge" | None
    similarity: Optional[float] = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "op": self.op.to_dict(),
            "action": self.action,
            "match_kind": self.match_kind,
            "similarity": self.similarity,
            "reason": self.reason,
            "record_question_id": self.record.question_id if self.record else None,
            "record_intent": self.record.intent if self.record else None,
        }


@dataclass
class QAResult:
    condition: str
    example_id: str
    table_id: str
    question: str
    gold: list[str]
    predicted: list[str]
    correct: bool
    plan: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    llm_calls_by_role: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_s: float = 0.0
    order_seed: Optional[int] = None
    position: int = 0  # index of the question within its table's sequence
    sql: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
