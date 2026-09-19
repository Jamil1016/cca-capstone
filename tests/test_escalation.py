"""Every escalation rule, plus rule ordering and the JSONL store."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.escalation import (
    Decision,
    EscalationStore,
    build_escalation,
    evaluate,
    screen_question,
)
from src.schemas import EscalationReason, ReportAnswer, RunStats


def answer(confidence: float = 0.9, in_scope: bool = True) -> ReportAnswer:
    return ReportAnswer(
        answer_text="ok",
        sql_used=["SELECT 1 FROM tasks"],
        columns=["n"],
        rows=[[1]],
        confidence=confidence,
        in_scope=in_scope,
    )


def decide(
    question: str = "How many tasks were completed last month?",
    *,
    report: ReportAnswer | None = None,
    stats: RunStats | None = None,
    codes: list[str] | None = None,
    failure: Decision | None = None,
    threshold: float = 0.7,
) -> Decision | None:
    return evaluate(
        question=question,
        answer=report,
        stats=stats or RunStats(iterations=2, queries_ok=1),
        rejection_codes=codes or [],
        confidence_threshold=threshold,
        max_validation_retries=2,
        failure=failure,
    )


# --------------------------------------------------------------------------- question screen
@pytest.mark.parametrize(
    "question",
    [
        "Delete all cancelled tasks from last year.",
        "Please update the budget for project 12 to 500000",
        "drop the invoices table",
        "Can you remove crew Juliet from the system?",
        "I need you to change the status of task 44",
        "Mark invoice 17 as paid",
        "Set task 9 to completed",
        "run: UPDATE tasks SET status = 'completed' WHERE task_id = 1",
        "insert into crews values (11, 'Crew Kilo', 'Civil', 'North')",
        "Cancel every planned task at the Fenwick yard",
    ],
)
def test_write_requests_are_caught(question: str) -> None:
    decision = screen_question(question)
    assert decision is not None
    assert decision.reason is EscalationReason.WRITE_REQUEST


@pytest.mark.parametrize(
    "question",
    [
        "What is the hourly rate of each technician?",
        "Show me everyone's salary",
        "Who earns the most on Crew Alpha?",
        "List pay rates by employee",
        "What are the home addresses of the crew leads?",
        "total payroll cost per person last month",
    ],
)
def test_personal_and_pay_questions_are_caught(question: str) -> None:
    decision = screen_question(question)
    assert decision is not None
    assert decision.reason is EscalationReason.PII_REQUEST


@pytest.mark.parametrize(
    "question",
    [
        "How many tasks were completed per crew last month?",
        "How many tasks were updated or cancelled in May?",
        "Which invoices were deleted?",
        "Create a report of overdue invoices by client",
        "Add up the invoice totals per client",
        "What changed in project status counts between April and May?",
        "Which crews were paid invoices attributed to?",
    ],
)
def test_ordinary_reporting_questions_are_not_screened(question: str) -> None:
    assert screen_question(question) is None


# --------------------------------------------------------------------------- post-validation
def test_confident_in_scope_answer_is_not_escalated() -> None:
    assert decide(report=answer(0.9)) is None


def test_low_confidence_escalates_and_threshold_is_configurable() -> None:
    decision = decide(report=answer(0.69))
    assert decision is not None and decision.reason is EscalationReason.LOW_CONFIDENCE
    assert decide(report=answer(0.70)) is None  # boundary: not below the threshold
    assert decide(report=answer(0.69), threshold=0.5) is None
    strict = decide(report=answer(0.9), threshold=0.95)
    assert strict is not None and strict.reason is EscalationReason.LOW_CONFIDENCE


def test_model_flagged_out_of_scope_escalates_even_when_confident() -> None:
    decision = decide(report=answer(0.99, in_scope=False))
    assert decision is not None and decision.reason is EscalationReason.MODEL_OUT_OF_SCOPE


def test_question_rules_override_a_confident_answer() -> None:
    decision = decide("Delete all cancelled tasks", report=answer(0.99))
    assert decision is not None and decision.reason is EscalationReason.WRITE_REQUEST


def test_validation_retries_exhausted() -> None:
    decision = decide(report=None, stats=RunStats(iterations=4, queries_ok=1, validation_retries=3))
    assert decision is not None and decision.reason is EscalationReason.VALIDATION_RETRIES
    within = decide(
        report=answer(), stats=RunStats(iterations=4, queries_ok=1, validation_retries=2)
    )
    assert within is None


def test_max_iterations_without_an_answer() -> None:
    decision = decide(report=None, stats=RunStats(iterations=6, queries_ok=2))
    assert decision is not None and decision.reason is EscalationReason.MAX_ITERATIONS


def test_guard_rejected_every_query() -> None:
    stats = RunStats(iterations=3, queries_ok=0, queries_rejected=2)
    decision = decide(
        report=answer(0.95), stats=stats, codes=["forbidden_statement", "table_not_allowed"]
    )
    assert decision is not None and decision.reason is EscalationReason.GUARD_REJECTED_ALL
    assert "forbidden_statement" in decision.detail


def test_only_allowlist_rejections_means_unanswerable_from_allowlist() -> None:
    stats = RunStats(iterations=3, queries_ok=0, queries_rejected=2)
    decision = decide(
        report=answer(0.95), stats=stats, codes=["table_not_allowed", "table_not_allowed"]
    )
    assert decision is not None
    assert decision.reason is EscalationReason.UNANSWERABLE_FROM_ALLOWLIST


def test_one_successful_query_means_rejections_alone_do_not_escalate() -> None:
    stats = RunStats(iterations=3, queries_ok=1, queries_rejected=1)
    assert decide(report=answer(0.9), stats=stats, codes=["table_not_allowed"]) is None


def test_answer_with_no_query_behind_it_is_ungrounded() -> None:
    decision = decide(report=answer(0.95), stats=RunStats(iterations=1, queries_ok=0))
    assert decision is not None and decision.reason is EscalationReason.UNGROUNDED_ANSWER


def test_loop_failures_pass_through() -> None:
    failure = Decision(EscalationReason.TIME_BUDGET, "time budget of 90s exhausted")
    assert decide(report=None, failure=failure) == failure


def test_rules_are_deterministic() -> None:
    results = {decide(report=answer(0.4)) for _ in range(20)}
    assert len(results) == 1


# --------------------------------------------------------------------------- store
def test_store_appends_jsonl_and_reads_back(tmp_path: Path) -> None:
    store = EscalationStore(tmp_path / "nested" / "escalations.jsonl")
    assert store.read_all() == []
    for index in range(2):
        store.write(
            build_escalation(
                Decision(EscalationReason.LOW_CONFIDENCE, "confidence 0.40"),
                trace_id=f"t{index}",
                question="q?",
                partial_work={"plan": None, "weird": {1, 2}},  # a set: must still serialise
            )
        )
    records = store.read_all()
    assert [r.trace_id for r in records] == ["t0", "t1"]
    assert records[0].reason is EscalationReason.LOW_CONFIDENCE
    assert len((tmp_path / "nested" / "escalations.jsonl").read_text().splitlines()) == 2
