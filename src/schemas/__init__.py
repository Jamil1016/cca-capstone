"""Pydantic models: the typed contract for MCP tool I/O and for agent output."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Scalar = str | int | float | bool | None

ANSWER_ROW_CAP = 50


# --------------------------------------------------------------------------- MCP tool I/O
class TableInfo(BaseModel):
    name: str
    kind: Literal["table", "view"]
    row_count: int


class TableList(BaseModel):
    dialect: str
    tables: list[TableInfo]


class DescribeTableInput(BaseModel):
    table: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class ColumnInfo(BaseModel):
    name: str
    type: str
    nullable: bool
    sample_values: list[Scalar] = Field(default_factory=list)


class TableDescription(BaseModel):
    name: str
    kind: Literal["table", "view"]
    row_count: int
    columns: list[ColumnInfo]


class RunReportQueryInput(BaseModel):
    sql: str = Field(min_length=1, max_length=8000)
    max_rows: int = Field(default=100, ge=1, le=500)


class QueryResult(BaseModel):
    """Result of run_report_query. `status` is 'rejected' when the SQL guard said no."""

    status: Literal["ok", "rejected", "error"]
    executed_sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Scalar]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    rejection_code: str | None = None
    message: str | None = None


class SchemaSummary(BaseModel):
    dialect: str
    data_as_of: str | None
    tables: list[TableDescription]


# --------------------------------------------------------------------------- agent output
class Plan(BaseModel):
    """Short structured plan produced before any tool is called."""

    model_config = ConfigDict(extra="forbid")

    steps: list[str] = Field(min_length=1, max_length=6)
    tables: list[str] = Field(default_factory=list, max_length=9)
    in_scope: bool = True
    notes: str = ""


class ReportAnswer(BaseModel):
    """Input schema of the forced `final_report` tool. Validated before anything is shown."""

    model_config = ConfigDict(extra="forbid")

    answer_text: str = Field(min_length=1, max_length=2000)
    sql_used: list[str] = Field(default_factory=list, max_length=10)
    columns: list[str] = Field(default_factory=list, max_length=30)
    rows: list[list[Scalar]] = Field(default_factory=list, max_length=ANSWER_ROW_CAP)
    assumptions: list[str] = Field(default_factory=list, max_length=10)
    confidence: float = Field(ge=0.0, le=1.0)
    in_scope: bool
    follow_up_questions: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def _rows_match_columns(self) -> ReportAnswer:
        width = len(self.columns)
        for index, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(
                    f"rows[{index}] has {len(row)} values but there are {width} columns"
                )
        if self.in_scope and self.rows and not self.sql_used:
            raise ValueError("sql_used must list the query that produced the rows")
        return self


class EscalationReason(StrEnum):
    LOW_CONFIDENCE = "low_confidence"
    UNGROUNDED_ANSWER = "ungrounded_answer"
    MODEL_OUT_OF_SCOPE = "model_flagged_out_of_scope"
    WRITE_REQUEST = "write_request"
    PII_REQUEST = "pii_request"
    UNANSWERABLE_FROM_ALLOWLIST = "unanswerable_from_allowlist"
    MAX_ITERATIONS = "max_iterations_exhausted"
    VALIDATION_RETRIES = "validation_retries_exhausted"
    GUARD_REJECTED_ALL = "sql_guard_rejected_all_queries"
    TIME_BUDGET = "time_budget_exhausted"
    UPSTREAM_ERROR = "upstream_error"


class Escalation(BaseModel):
    """Hand-off record written to the escalation log and returned instead of an answer."""

    trace_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    reason: EscalationReason
    detail: str
    question: str
    partial_work: dict[str, Any] = Field(default_factory=dict)


class RunStats(BaseModel):
    iterations: int = 0
    tool_calls: int = 0
    queries_ok: int = 0
    queries_rejected: int = 0
    validation_retries: int = 0
    api_retries: int = 0


class AgentResult(BaseModel):
    """What the orchestrator returns: exactly one of `answer` or `escalation`."""

    trace_id: str
    question: str
    plan: Plan | None = None
    answer: ReportAnswer | None = None
    escalation: Escalation | None = None
    stats: RunStats = Field(default_factory=RunStats)

    @property
    def escalated(self) -> bool:
        return self.escalation is not None
