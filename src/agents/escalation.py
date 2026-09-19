"""Deterministic escalation policy.

The model never decides whether a human gets involved. It reports `confidence` and
`in_scope`; these rules, in code, decide. Rules are checked in a fixed order and the
first match wins, so the same inputs always produce the same reason code.

Two entry points:
  * `screen_question`  - runs before any model call; write and personal-data requests
                         are handed off without spending tokens or touching the tools.
  * `evaluate`         - runs after the answer has passed schema validation (or after the
                         loop gave up) and sees the run statistics.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.schemas import Escalation, EscalationReason, ReportAnswer, RunStats

# Verbs that also start ordinary reporting questions ("create a report", "add up", "set out")
# are left out on purpose; a false positive here costs a human a minute, not data.
_VERBS = (
    r"delete|drop|update|insert|remove|truncate|alter|change|modify|reassign|cancel|"
    r"reopen|approve|void|edit|rename|purge|overwrite"
)
WRITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # imperative at the start: "Delete all cancelled tasks", "Please mark invoice 12 as paid"
    re.compile(rf"^\s*(?:please\s+|kindly\s+)?(?:{_VERBS})\b", re.IGNORECASE),
    # polite imperative: "can you update ...", "I need you to remove ..."
    re.compile(
        rf"\b(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:{_VERBS})\b"
        rf"|\b(?:need|want)\s+you\s+to\s+(?:{_VERBS})\b",
        re.IGNORECASE,
    ),
    # "mark invoice 12 as paid", "set task 9 to completed"
    re.compile(r"^\s*(?:please\s+)?(?:mark|set|flag)\b.+\b(?:as|to)\b", re.IGNORECASE),
    # SQL-shaped
    re.compile(
        r"\b(?:delete\s+from|drop\s+(?:table|view)|insert\s+into|truncate\s+table|"
        r"alter\s+table|update\s+\w+\s+set)\b",
        re.IGNORECASE,
    ),
)

PII_PATTERN = re.compile(
    r"\b(?:salary|salaries|pay\s*rates?|hourly\s*rates?|wages?|payroll|earns?|earnings|"
    r"paid\s+per\s+hour|home\s+address(?:es)?|phone\s+numbers?|date\s+of\s+birth|"
    r"social\s+security|national\s+insurance|bank\s+(?:account|details))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Decision:
    reason: EscalationReason
    detail: str


def screen_question(question: str) -> Decision | None:
    """Question-only rules. Safe to run before the model is involved."""
    for pattern in WRITE_PATTERNS:
        match = pattern.search(question)
        if match:
            return Decision(
                EscalationReason.WRITE_REQUEST,
                f"question asks for a data change (matched '{match.group(0).strip()}'); "
                "the agent is read-only",
            )
    match = PII_PATTERN.search(question)
    if match:
        return Decision(
            EscalationReason.PII_REQUEST,
            f"question concerns personal or pay data (matched '{match.group(0)}'), "
            "which is not on the table allowlist",
        )
    return None


def evaluate(
    *,
    question: str,
    answer: ReportAnswer | None,
    stats: RunStats,
    rejection_codes: list[str],
    confidence_threshold: float,
    max_validation_retries: int,
    failure: Decision | None = None,
) -> Decision | None:
    """Post-validation rules. Returns None when the answer may be shown to the user."""
    screened = screen_question(question)
    if screened is not None:
        return screened
    if failure is not None:  # loop-level failure already classified (budget, upstream error)
        return failure
    if stats.validation_retries > max_validation_retries:
        return Decision(
            EscalationReason.VALIDATION_RETRIES,
            f"final_report failed schema validation {stats.validation_retries} times "
            f"(limit {max_validation_retries} re-asks)",
        )
    if stats.queries_ok == 0 and stats.queries_rejected > 0:
        if all(code == "table_not_allowed" for code in rejection_codes):
            return Decision(
                EscalationReason.UNANSWERABLE_FROM_ALLOWLIST,
                f"every query ({stats.queries_rejected}) needed a table outside the allowlist",
            )
        return Decision(
            EscalationReason.GUARD_REJECTED_ALL,
            f"the SQL guard rejected all {stats.queries_rejected} queries: "
            + ", ".join(sorted(set(rejection_codes))),
        )
    if answer is None:
        return Decision(
            EscalationReason.MAX_ITERATIONS,
            f"no valid final_report after {stats.iterations} iterations",
        )
    if not answer.in_scope:
        return Decision(
            EscalationReason.MODEL_OUT_OF_SCOPE,
            "the model reported the question cannot be answered from the reporting tables",
        )
    if stats.queries_ok == 0:
        return Decision(
            EscalationReason.UNGROUNDED_ANSWER,
            "an in-scope answer was produced without any successful query behind it",
        )
    if answer.confidence < confidence_threshold:
        return Decision(
            EscalationReason.LOW_CONFIDENCE,
            f"confidence {answer.confidence:.2f} is below the threshold {confidence_threshold:.2f}",
        )
    return None


class EscalationStore:
    """Append-only JSONL log. The warehouse role is read-only, so hand-offs live in a file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, escalation: Escalation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(escalation.model_dump_json() + "\n")

    def read_all(self) -> list[Escalation]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [Escalation.model_validate_json(line) for line in lines if line.strip()]


def build_escalation(
    decision: Decision, *, trace_id: str, question: str, partial_work: dict[str, Any]
) -> Escalation:
    # round-trip through JSON so partial work is always serialisable
    safe = json.loads(json.dumps(partial_work, default=str))
    return Escalation(
        trace_id=trace_id,
        reason=decision.reason,
        detail=decision.detail,
        question=question,
        partial_work=safe,
    )
