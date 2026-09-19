"""Prompt text and the two agent-side tool definitions (`make_plan`, `final_report`).

Prompts describe the task. They are not a safety mechanism: the SQL guard, the Pydantic
validation and the escalation rules all run in code regardless of what the model does.
"""

from __future__ import annotations

from typing import Any

from src.schemas import ANSWER_ROW_CAP, Plan, ReportAnswer

PLAN_TOOL = "make_plan"
FINAL_TOOL = "final_report"


def system_prompt(schema_text: str) -> str:
    return f"""You are DARA, a reporting agent for an operations warehouse. Staff ask questions in
plain English; you answer them from the database using the tools provided.

Warehouse schema (only these tables and views are readable):
{schema_text}

Rules of the job:
- Treat `data_as_of` as today's date when a question uses relative dates such as "last month".
- Write SQL in the dialect shown above. One SELECT per run_report_query call. Aggregate in
  SQL; do not pull raw rows to count them yourself. Always add ORDER BY for stable output.
- Compare dates with ISO strings, e.g. completed_on >= '2026-05-01' AND completed_on < '2026-06-01'.
- The tools are read-only. Requests to change data, and questions about individual people's
  pay or personal details, are out of scope: report in_scope=false rather than attempting them.
- If the data cannot answer the question, say so with in_scope=false. Do not guess.
- Finish by calling `{FINAL_TOOL}` exactly once. Put at most {ANSWER_ROW_CAP} rows in it, copy
  numbers from query results exactly, list every assumption you made, and set confidence
  honestly between 0 and 1: below 0.7 means a person should check the answer."""


def plan_tool() -> dict[str, Any]:
    return {
        "name": PLAN_TOOL,
        "description": (
            "Record a short plan before touching the data: the steps you will take, the tables "
            "you expect to use, and whether the question is in scope for read-only reporting."
        ),
        "input_schema": Plan.model_json_schema(),
    }


def final_tool() -> dict[str, Any]:
    return {
        "name": FINAL_TOOL,
        "description": (
            "Submit the final answer. The input is validated against a strict schema; if "
            "validation fails you will be shown the errors and must call this tool again."
        ),
        "input_schema": ReportAnswer.model_json_schema(),
    }


def plan_request_text(question: str) -> str:
    return f"Question: {question}\n\nCall `{PLAN_TOOL}` with your plan. Do not answer yet."


def loop_start_text(question: str, plan_text: str) -> str:
    return (
        f"Question: {question}\n\nYour plan:\n{plan_text}\n\n"
        f"Carry out the plan with the tools, then call `{FINAL_TOOL}`."
    )


def force_final_text() -> str:
    return f"Call `{FINAL_TOOL}` now with your answer based on the results so far."


def validation_feedback(errors: str) -> str:
    return (
        f"`{FINAL_TOOL}` input failed validation. Fix these problems and call "
        f"`{FINAL_TOOL}` again with the complete corrected input:\n{errors}"
    )
