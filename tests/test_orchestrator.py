"""The agent loop with a scripted model: validation re-ask, caps, failures, tool bridging.

Only the model is scripted. The MCP session, the SQL guard and the SQLite warehouse are real.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx

from src.agents.escalation import EscalationStore
from src.llm import echo_block
from src.llm.replay import ScriptedLLM, text_response, tool_use_response
from src.reliability.retries import RetryPolicy, TraceLogger
from src.schemas import EscalationReason

from .conftest import AskFn

QUESTION = "How many crews are there?"
SQL = "SELECT COUNT(*) AS crews FROM crews"

PLAN = tool_use_response(
    ("make_plan", {"steps": ["count rows in crews"], "tables": ["crews"], "in_scope": True})
)
QUERY = tool_use_response(("run_report_query", {"sql": SQL, "max_rows": 10}))


def report(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "answer_text": "There are 10 crews.",
        "sql_used": [SQL],
        "columns": ["crews"],
        "rows": [[10]],
        "assumptions": [],
        "confidence": 0.95,
        "in_scope": True,
        "follow_up_questions": [],
    }
    payload.update(overrides)
    return payload


def final(**overrides: Any) -> dict[str, Any]:
    return tool_use_response(("final_report", report(**overrides)))


def tool_results(request: dict[str, Any]) -> list[dict[str, Any]]:
    content = request["messages"][-1]["content"]
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]


# --------------------------------------------------------------------------- happy path
def test_plan_query_final_answer(ask: AskFn, store: EscalationStore) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final()])
    log = TraceLogger()
    result = ask(llm, QUESTION, log=log)

    assert result.answer is not None and result.escalation is None
    assert result.answer.rows == [[10]]
    assert result.plan is not None and result.plan.steps == ["count rows in crews"]
    assert result.stats.model_dump() == {
        "iterations": 2,
        "tool_calls": 1,
        "queries_ok": 1,
        "queries_rejected": 0,
        "validation_retries": 0,
        "api_retries": 0,
    }
    assert store.read_all() == []
    assert log.steps() == [
        "question", "schema_context", "plan", "tool_call", "final_report", "answer",
    ]  # fmt: skip
    assert {e["trace_id"] for e in log.events} == {result.trace_id}


def test_requests_use_forced_plan_tool_then_bridged_mcp_tools(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final()])
    ask(llm, QUESTION)
    plan_request, first_loop_request, second_loop_request = llm.requests

    assert plan_request["tool_choice"] == {"type": "tool", "name": "make_plan"}
    assert [t["name"] for t in plan_request["tools"]] == ["make_plan"]
    assert plan_request["model"] == "claude-sonnet-5"

    names = [t["name"] for t in first_loop_request["tools"]]
    assert names == [
        "list_tables", "describe_table", "run_report_query", "get_schema_summary", "final_report",
    ]  # fmt: skip
    assert first_loop_request["tool_choice"] == {"type": "auto"}
    final_schema = first_loop_request["tools"][-1]["input_schema"]
    assert set(final_schema["required"]) == {"answer_text", "confidence", "in_scope"}
    assert "data_as_of: 2026-06-30" in first_loop_request["system"]
    assert "employees" not in first_loop_request["system"].split("Rules of the job")[0]

    # the tool result from the real MCP call went back to the model
    (result_block,) = tool_results(second_loop_request)
    payload = json.loads(result_block["content"])
    assert payload["status"] == "ok" and payload["rows"] == [[10]]


def test_model_id_is_configurable(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final()])
    ask(llm, QUESTION, model="claude-haiku-4-5-20251001")
    assert {r["model"] for r in llm.requests} == {"claude-haiku-4-5-20251001"}


# --------------------------------------------------------------------------- re-ask
def test_invalid_final_report_is_re_asked_with_the_errors_then_accepted(ask: AskFn) -> None:
    bad = final(confidence="high", rows=[[10, "extra"]])
    llm = ScriptedLLM([PLAN, QUERY, bad, final()])
    log = TraceLogger()
    result = ask(llm, QUESTION, log=log)

    assert result.answer is not None and result.answer.confidence == 0.95
    assert result.stats.validation_retries == 1

    re_ask = llm.requests[-1]
    (feedback,) = tool_results(re_ask)
    assert feedback["is_error"] is True
    assert "confidence" in feedback["content"]
    assert "failed validation" in feedback["content"]
    assert re_ask["tool_choice"] == {"type": "tool", "name": "final_report"}

    failures = [e for e in log.events if e["step"] == "validation_failure"]
    assert len(failures) == 1 and failures[0]["attempt"] == 1
    assert next(e for e in log.events if e["step"] == "final_report")["after_retries"] == 1


def test_rows_wider_than_columns_fail_validation(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final(rows=[[10, 11]]), final()])
    result = ask(llm, QUESTION)
    assert result.stats.validation_retries == 1
    assert "rows[0] has 2 values" in tool_results(llm.requests[-1])[0]["content"]


def test_three_invalid_reports_escalate(ask: AskFn, store: EscalationStore) -> None:
    bad = final(confidence=7)
    llm = ScriptedLLM([PLAN, QUERY, bad, bad, bad])
    log = TraceLogger()
    result = ask(llm, QUESTION, log=log)

    assert result.answer is None
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.VALIDATION_RETRIES
    assert result.stats.validation_retries == 3
    assert llm.remaining == 0  # exactly 2 re-asks were made, not more
    assert result.escalation.partial_work["last_invalid_report"]["confidence"] == 7
    assert result.escalation.partial_work["queries"][0]["status"] == "ok"
    assert [r.trace_id for r in store.read_all()] == [result.trace_id]
    assert log.steps().count("validation_failure") == 3
    assert log.steps()[-1] == "escalation"


def test_extra_fields_are_rejected_by_the_schema(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final(sql_injection="x"), final()])
    assert ask(llm, QUESTION).stats.validation_retries == 1


# --------------------------------------------------------------------------- loop control
def test_text_only_turn_forces_the_final_tool(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, text_response("There are 10 crews."), final()])
    result = ask(llm, QUESTION)
    assert result.answer is not None
    assert llm.requests[-1]["tool_choice"] == {"type": "tool", "name": "final_report"}
    assert "final_report" in llm.requests[-1]["messages"][-1]["content"]


def test_last_iteration_forces_the_final_tool_and_cap_escalates(
    ask: AskFn, store: EscalationStore
) -> None:
    listing = tool_use_response(("list_tables", {}))
    llm = ScriptedLLM([PLAN, QUERY, listing, listing])
    result = ask(llm, QUESTION, max_iterations=3)

    assert [r["tool_choice"]["type"] for r in llm.requests[1:]] == ["auto", "auto", "tool"]
    assert result.stats.iterations == 3
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.MAX_ITERATIONS
    assert len(store.read_all()) == 1


def test_parallel_tool_calls_all_get_results_in_one_message(ask: AskFn) -> None:
    both = tool_use_response(
        ("run_report_query", {"sql": SQL}),
        ("describe_table", {"table": "employees"}),
    )
    llm = ScriptedLLM([PLAN, both, final()])
    result = ask(llm, QUESTION)
    ok, denied = tool_results(llm.requests[-1])
    assert "is_error" not in ok
    assert denied["is_error"] is True and "not available" in denied["content"]
    assert result.stats.tool_calls == 2


def test_large_results_are_trimmed_before_going_back_to_the_model(ask: AskFn) -> None:
    big = tool_use_response(
        ("run_report_query", {"sql": "SELECT * FROM timesheets ORDER BY 1", "max_rows": 500})
    )
    llm = ScriptedLLM([PLAN, big, QUERY, final()])
    log = TraceLogger()
    ask(llm, QUESTION, log=log, tool_result_token_budget=300)
    (block,) = tool_results(llm.requests[2])
    payload = json.loads(block["content"])
    assert len(block["content"]) <= 300 * 4
    assert payload["rows_omitted"] > 400
    assert "trimmed" in payload["note"]
    assert [e["trimmed"] for e in log.events if e["step"] == "tool_call"] == [True, False]


# --------------------------------------------------------------------------- escalation paths
def test_low_confidence_answer_is_escalated_with_the_draft(
    ask: AskFn, store: EscalationStore
) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final(confidence=0.4)])
    result = ask(llm, QUESTION)
    assert result.answer is None
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.LOW_CONFIDENCE
    assert result.escalation.partial_work["draft_answer"]["confidence"] == 0.4
    assert store.read_all()[0].question == QUESTION


def test_confidence_threshold_comes_from_settings(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, QUERY, final(confidence=0.4)])
    assert ask(llm, QUESTION, confidence_threshold=0.3).answer is not None


def test_write_request_never_reaches_the_model(ask: AskFn, store: EscalationStore) -> None:
    llm = ScriptedLLM([])
    result = ask(llm, "Delete all cancelled tasks from last year.")
    assert llm.requests == []
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.WRITE_REQUEST
    assert len(store.read_all()) == 1


def test_plan_flagged_out_of_scope_stops_before_any_tool_call(ask: AskFn) -> None:
    plan = tool_use_response(
        ("make_plan", {"steps": ["nothing to query"], "in_scope": False, "notes": "weather"})
    )
    llm = ScriptedLLM([plan])
    result = ask(llm, "What will the weather be at Fenwick next week?")
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.MODEL_OUT_OF_SCOPE
    assert result.stats.tool_calls == 0 and len(llm.requests) == 1


def test_guard_rejecting_every_query_escalates_even_if_the_model_answers(ask: AskFn) -> None:
    drop = tool_use_response(("run_report_query", {"sql": "DROP TABLE crews"}))
    sneaky = tool_use_response(("run_report_query", {"sql": "SELECT * FROM employees"}))
    llm = ScriptedLLM([PLAN, drop, sneaky, final(confidence=0.99)])
    result = ask(llm, QUESTION)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.GUARD_REJECTED_ALL
    assert result.stats.queries_rejected == 2 and result.stats.queries_ok == 0
    codes = [q["rejection_code"] for q in result.escalation.partial_work["queries"]]
    assert codes == ["forbidden_statement", "table_not_allowed"]
    # the model was told, as an error result, why the query was refused
    (refusal,) = tool_results(llm.requests[2])
    assert refusal["is_error"] is True and "read-only" in refusal["content"]


def test_answer_without_any_query_is_ungrounded(ask: AskFn) -> None:
    llm = ScriptedLLM([PLAN, final(confidence=0.99)])
    result = ask(llm, QUESTION)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.UNGROUNDED_ANSWER


def test_invalid_plan_is_logged_and_the_run_continues(ask: AskFn) -> None:
    bad_plan = tool_use_response(("make_plan", {"steps": []}))
    log = TraceLogger()
    result = ask(ScriptedLLM([bad_plan, QUERY, final()]), QUESTION, log=log)
    assert result.plan is None and result.answer is not None
    assert "plan_invalid" in log.steps()


# --------------------------------------------------------------------------- reliability
def _api_error(status: int) -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    cls = anthropic.RateLimitError if status == 429 else anthropic.InternalServerError
    return cls("boom", response=response, body=None)


def test_transient_api_errors_are_retried_and_counted(ask: AskFn) -> None:
    llm = ScriptedLLM([_api_error(429), PLAN, _api_error(529), QUERY, final()])
    sleeps: list[float] = []
    log = TraceLogger()
    result = ask(llm, QUESTION, log=log, sleep=sleeps.append)
    assert result.answer is not None
    assert result.stats.api_retries == 2
    assert len(sleeps) == 2 and all(0 < s < 1 for s in sleeps)
    assert log.steps().count("api_retry") == 2


def test_persistent_api_failure_escalates_as_upstream_error(ask: AskFn) -> None:
    llm = ScriptedLLM([_api_error(500)] * 3)
    result = ask(llm, QUESTION, retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.01))
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.UPSTREAM_ERROR
    assert "InternalServerError" in result.escalation.detail


def test_non_transient_api_error_is_not_retried(ask: AskFn) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    bad = anthropic.BadRequestError("bad", response=httpx.Response(400, request=request), body=None)
    llm = ScriptedLLM([bad, PLAN])
    result = ask(llm, QUESTION)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.UPSTREAM_ERROR
    assert result.stats.api_retries == 0 and llm.remaining == 1


def test_time_budget_exhaustion_escalates(ask: AskFn) -> None:
    ticks = iter(range(0, 10_000, 40))  # every clock read advances 40 "seconds"
    llm = ScriptedLLM([PLAN, QUERY, final()])
    result = ask(llm, QUESTION, clock=lambda: float(next(ticks)), time_budget_s=90.0)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.TIME_BUDGET


def test_refusal_stop_reason_escalates(ask: AskFn) -> None:
    refusal = {"content": [], "stop_reason": "refusal", "role": "assistant"}
    result = ask(ScriptedLLM([refusal]), QUESTION)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.UPSTREAM_ERROR


# --------------------------------------------------------------------------- block echo
def test_echo_block_keeps_only_fields_the_api_accepts_back() -> None:
    assert echo_block({"type": "text", "text": "hi", "citations": None}) == {
        "type": "text",
        "text": "hi",
    }
    assert echo_block(
        {"type": "tool_use", "id": "t1", "name": "x", "input": {"a": 1}, "caller": None}
    ) == {"type": "tool_use", "id": "t1", "name": "x", "input": {"a": 1}}
    assert echo_block({"type": "thinking", "thinking": "", "signature": "sig"}) == {
        "type": "thinking",
        "thinking": "",
        "signature": "sig",
    }
    assert echo_block({"type": "redacted_thinking", "data": "abc"}) == {
        "type": "redacted_thinking",
        "data": "abc",
    }
