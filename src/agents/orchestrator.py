"""Single-agent orchestrator.

Flow for one question:

  screen question (deterministic)            -> may escalate before any model call
  connect to the MCP server as an MCP client -> bridge its tools to Claude tool definitions
  plan step   (forced `make_plan` tool, validated against `Plan`)
  tool loop   (tool_choice auto, capped at max_iterations; results trimmed to a token budget)
  final step  (`final_report` tool, forced when the model stops calling tools or the cap is
               near; input validated against `ReportAnswer`; on failure the model is re-asked
               with the validation errors, at most max_validation_retries times)
  escalation rules (deterministic, after validation) -> answer or Escalation record
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import ValidationError

from src.agents.escalation import (
    Decision,
    EscalationStore,
    build_escalation,
    evaluate,
    screen_question,
)
from src.config.models import REPO_ROOT, Settings, load_settings
from src.context.manager import render_schema, trim_tool_result
from src.llm import LLMClient, Request, Response, echo_block
from src.llm.replay import ReplayMiss
from src.prompts import templates
from src.reliability.retries import (
    BudgetExceeded,
    RetryPolicy,
    TimeBudget,
    TraceLogger,
    retry_call,
)
from src.schemas import (
    AgentResult,
    EscalationReason,
    Plan,
    ReportAnswer,
    RunStats,
    SchemaSummary,
)

MAX_TOKENS = 16000
SCHEMA_TOOL = "get_schema_summary"
QUERY_TOOL = "run_report_query"


@asynccontextmanager
async def mcp_session(
    settings: Settings | None = None, transport: str = "memory"
) -> AsyncIterator[ClientSession]:
    """Open an MCP client session to the reporting server.

    `memory` runs the FastMCP server in this process over the SDK's in-memory transport;
    `stdio` spawns `python -m src.mcp_server` exactly as Claude Desktop would.
    Both go through the MCP protocol: initialize, tools/list, tools/call.
    """
    if transport == "stdio":
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(REPO_ROOT)
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session
        return

    from src.db.adapter import get_adapter
    from src.mcp_server.server import create_server

    settings = settings or load_settings()
    adapter = get_adapter(settings)
    try:
        server = create_server(settings, adapter)
        async with create_connected_server_and_client_session(server) as session:
            yield session
    finally:
        adapter.close()


def bridge_tools(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """MCP tool definitions -> Claude tool definitions."""
    return [
        {
            "name": tool.name,
            "description": (tool.description or "").strip(),
            "input_schema": tool.inputSchema,
        }
        for tool in mcp_tools
    ]


def format_validation_errors(error: ValidationError) -> str:
    lines = []
    for item in error.errors(include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "(root)"
        lines.append(f"- {location}: {item['msg']}")
    return "\n".join(lines)


@dataclass
class _Run:
    question: str
    log: TraceLogger
    budget: TimeBudget
    stats: RunStats = field(default_factory=RunStats)
    plan: Plan | None = None
    answer: ReportAnswer | None = None
    rejection_codes: list[str] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    last_invalid_report: dict[str, Any] | None = None
    failure: Decision | None = None


class Orchestrator:
    def __init__(
        self,
        llm: LLMClient,
        settings: Settings | None = None,
        *,
        store: EscalationStore | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = llm
        self.settings = settings or load_settings()
        self.store = store or EscalationStore(self.settings.escalations_path)
        self.retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._clock = clock

    # ------------------------------------------------------------------ public API
    async def ask(
        self, question: str, *, transport: str = "memory", log: TraceLogger | None = None
    ) -> AgentResult:
        log = log or TraceLogger()
        screened = screen_question(question)
        if screened is not None:  # do not even open the tools for write / personal-data requests
            run = _Run(question, log, TimeBudget(self.settings.time_budget_s, self._clock))
            log.log("question", question=question)
            return self._finish(run, screened)
        # A ReplayMiss raised inside the MCP session's task group would surface wrapped in an
        # ExceptionGroup, so carry it out of the context manager and raise it bare.
        miss: ReplayMiss | None = None
        async with mcp_session(self.settings, transport) as session:
            try:
                return await self.run(question, session, log=log)
            except ReplayMiss as exc:
                miss = exc
        raise miss

    async def run(
        self, question: str, session: ClientSession, *, log: TraceLogger | None = None
    ) -> AgentResult:
        log = log or TraceLogger()
        run = _Run(question, log, TimeBudget(self.settings.time_budget_s, self._clock))
        log.log("question", question=question, model=self.settings.model)

        screened = screen_question(question)
        if screened is not None:
            return self._finish(run, screened)

        try:
            schema_text, tools = await self._prepare(session, run)
            system = templates.system_prompt(schema_text)
            await self._plan(run, system)
            if run.plan is not None and not run.plan.in_scope:
                return self._finish(
                    run,
                    Decision(
                        EscalationReason.MODEL_OUT_OF_SCOPE,
                        "the plan step reported the question is out of scope: "
                        + (run.plan.notes or "no reason given"),
                    ),
                )
            await self._loop(run, session, system, tools)
        except BudgetExceeded as exc:
            run.failure = Decision(EscalationReason.TIME_BUDGET, str(exc))
        except ReplayMiss:
            raise
        except Exception as exc:  # API errors after retries, MCP transport failures
            log.log("error", error=type(exc).__name__, message=str(exc))
            run.failure = Decision(
                EscalationReason.UPSTREAM_ERROR, f"{type(exc).__name__}: {exc}"[:500]
            )

        decision = evaluate(
            question=question,
            answer=run.answer,
            stats=run.stats,
            rejection_codes=run.rejection_codes,
            confidence_threshold=self.settings.confidence_threshold,
            max_validation_retries=self.settings.max_validation_retries,
            failure=run.failure,
        )
        return self._finish(run, decision)

    # ------------------------------------------------------------------ steps
    async def _prepare(self, session: ClientSession, run: _Run) -> tuple[str, list[dict[str, Any]]]:
        listed = await session.list_tools()
        tools = [*bridge_tools(listed.tools), templates.final_tool()]
        result = await session.call_tool(SCHEMA_TOOL, {})
        if result.isError or not result.structuredContent:
            raise RuntimeError(f"{SCHEMA_TOOL} failed: {_tool_text(result)}")
        summary = SchemaSummary.model_validate(result.structuredContent)
        run.log.log(
            "schema_context",
            dialect=summary.dialect,
            tables=len(summary.tables),
            mcp_tools=[t.name for t in listed.tools],
        )
        return render_schema(summary), tools

    def _call_llm(self, run: _Run, request: Request) -> Response:
        def on_retry(attempt: int, delay: float, exc: BaseException) -> None:
            run.stats.api_retries += 1
            run.log.log(
                "api_retry", attempt=attempt, delay_s=round(delay, 3), error=type(exc).__name__
            )

        response = retry_call(
            lambda: self.llm.create(request),
            policy=self.retry_policy,
            sleep=self._sleep,
            budget=run.budget,
            on_retry=on_retry,
        )
        stop_reason = response.get("stop_reason")
        if stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"model stopped with stop_reason={stop_reason}")
        return response

    def _request(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        forced_tool: str | None,
    ) -> Request:
        choice: dict[str, Any] = (
            {"type": "tool", "name": forced_tool} if forced_tool else {"type": "auto"}
        )
        return {
            "model": self.settings.model,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": messages,
            "tools": tools,
            "tool_choice": choice,
        }

    async def _plan(self, run: _Run, system: str) -> None:
        messages = [{"role": "user", "content": templates.plan_request_text(run.question)}]
        request = self._request(system, messages, [templates.plan_tool()], templates.PLAN_TOOL)
        response = self._call_llm(run, request)
        for block in response.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == templates.PLAN_TOOL:
                try:
                    run.plan = Plan.model_validate(block.get("input") or {})
                except ValidationError as exc:
                    run.log.log("plan_invalid", errors=format_validation_errors(exc))
                else:
                    run.log.log("plan", **run.plan.model_dump())
                return
        run.log.log("plan_invalid", errors="model did not call make_plan")

    async def _loop(
        self, run: _Run, session: ClientSession, system: str, tools: list[dict[str, Any]]
    ) -> None:
        plan_text = (
            "\n".join(f"{i}. {step}" for i, step in enumerate(run.plan.steps, 1))
            if run.plan
            else "(no plan recorded)"
        )
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": templates.loop_start_text(run.question, plan_text)}
        ]
        settings = self.settings
        force_final = False

        while run.stats.iterations < settings.max_iterations + run.stats.validation_retries:
            run.budget.check()
            run.stats.iterations += 1
            last_turn = (
                run.stats.iterations >= settings.max_iterations + run.stats.validation_retries
            )
            forced = templates.FINAL_TOOL if (force_final or last_turn) else None
            response = self._call_llm(run, self._request(system, messages, tools, forced))
            blocks = response.get("content", [])
            messages.append({"role": "assistant", "content": [echo_block(b) for b in blocks]})
            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]

            if not tool_uses:
                run.log.log("no_tool_call", iteration=run.stats.iterations)
                messages.append({"role": "user", "content": templates.force_final_text()})
                force_final = True
                continue

            results: list[dict[str, Any]] = []
            for block in tool_uses:
                if block["name"] == templates.FINAL_TOOL:
                    results.append(self._handle_final(run, block))
                else:
                    results.append(await self._handle_mcp_tool(run, session, block))
            if run.answer is not None:
                return
            if run.stats.validation_retries > settings.max_validation_retries:
                return
            if run.last_invalid_report is not None:
                force_final = True
            messages.append({"role": "user", "content": results})

    def _handle_final(self, run: _Run, block: dict[str, Any]) -> dict[str, Any]:
        payload = block.get("input") or {}
        try:
            run.answer = ReportAnswer.model_validate(payload)
        except ValidationError as exc:
            run.stats.validation_retries += 1
            run.last_invalid_report = payload
            errors = format_validation_errors(exc)
            run.log.log(
                "validation_failure",
                attempt=run.stats.validation_retries,
                max_retries=self.settings.max_validation_retries,
                errors=errors,
            )
            return {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": templates.validation_feedback(errors),
                "is_error": True,
            }
        run.log.log(
            "final_report",
            confidence=run.answer.confidence,
            in_scope=run.answer.in_scope,
            rows=len(run.answer.rows),
            after_retries=run.stats.validation_retries,
        )
        return {"type": "tool_result", "tool_use_id": block["id"], "content": "accepted"}

    async def _handle_mcp_tool(
        self, run: _Run, session: ClientSession, block: dict[str, Any]
    ) -> dict[str, Any]:
        name, arguments = block["name"], block.get("input") or {}
        run.stats.tool_calls += 1
        started = self._clock()
        result = await session.call_tool(name, arguments)
        elapsed_ms = round((self._clock() - started) * 1000)
        structured = result.structuredContent
        is_error = bool(result.isError)

        if structured is not None and not is_error:
            if name == QUERY_TOOL:
                status = structured.get("status")
                if status == "ok":
                    run.stats.queries_ok += 1
                elif status == "rejected":
                    run.stats.queries_rejected += 1
                    run.rejection_codes.append(str(structured.get("rejection_code")))
                run.queries.append(
                    {
                        "sql": arguments.get("sql"),
                        "status": status,
                        "rejection_code": structured.get("rejection_code"),
                        "message": structured.get("message"),
                        "row_count": structured.get("row_count"),
                    }
                )
                is_error = status != "ok"
            text, trimmed = trim_tool_result(structured, self.settings.tool_result_token_budget)
        else:
            text, trimmed = _tool_text(result), False

        run.log.log(
            "tool_call",
            tool=name,
            arguments=arguments,
            is_error=is_error,
            trimmed=trimmed,
            elapsed_ms=elapsed_ms,
            status=(structured or {}).get("status") if name == QUERY_TOOL else None,
            rejection_code=(structured or {}).get("rejection_code"),
        )
        out: dict[str, Any] = {"type": "tool_result", "tool_use_id": block["id"], "content": text}
        if is_error:
            out["is_error"] = True
        return out

    # ------------------------------------------------------------------ finish
    def _finish(self, run: _Run, decision: Decision | None) -> AgentResult:
        result = AgentResult(
            trace_id=run.log.trace_id, question=run.question, plan=run.plan, stats=run.stats
        )
        if decision is None:
            result.answer = run.answer
            run.log.log("answer", confidence=run.answer.confidence if run.answer else None)
            return result

        partial: dict[str, Any] = {
            "plan": run.plan.model_dump() if run.plan else None,
            "queries": run.queries,
            "stats": run.stats.model_dump(),
        }
        if run.answer is not None:
            partial["draft_answer"] = run.answer.model_dump()
        elif run.last_invalid_report is not None:
            partial["last_invalid_report"] = run.last_invalid_report
        escalation = build_escalation(
            decision, trace_id=run.log.trace_id, question=run.question, partial_work=partial
        )
        self.store.write(escalation)
        run.log.log("escalation", reason=escalation.reason.value, detail=escalation.detail)
        result.escalation = escalation
        return result


def _tool_text(result: Any) -> str:
    parts = [getattr(item, "text", "") for item in getattr(result, "content", [])]
    return "\n".join(p for p in parts if p) or json.dumps({"error": "empty tool result"})
