"""Each reporting tool against the SQLite seed, directly and through a real MCP session."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import Any

import pytest
from pydantic import ValidationError

from src.agents.orchestrator import mcp_session
from src.config.models import ALLOWED_TABLES, Settings
from src.db.adapter import QueryTimeout, SQLiteAdapter, TransientDBError, to_scalar
from src.mcp_server.tools import ReportingTools, ToolInputError
from src.reliability.retries import RetryPolicy
from src.schemas import QueryResult, SchemaSummary, TableDescription, TableList


# --------------------------------------------------------------------------- direct
def test_list_tables_shows_only_the_allowlist(tools: ReportingTools) -> None:
    listing = tools.list_tables()
    names = {t.name for t in listing.tables}
    assert names == set(ALLOWED_TABLES)
    assert "employees" not in names
    counts = {t.name: t.row_count for t in listing.tables}
    assert counts["tasks"] == 1500
    assert counts["timesheets"] == 3000
    assert {t.name for t in listing.tables if t.kind == "view"} == {
        "v_crew_productivity",
        "v_project_financials",
    }


def test_describe_table_has_columns_types_and_two_samples(tools: ReportingTools) -> None:
    description = tools.describe_table("tasks")
    columns = {c.name: c for c in description.columns}
    assert list(columns) == [
        "task_id", "project_id", "crew_id", "task_type", "status",
        "planned_date", "completed_on", "estimated_hours",
    ]  # fmt: skip
    assert columns["completed_on"].type == "DATE"
    assert columns["completed_on"].nullable is True
    assert columns["task_id"].sample_values == [1, 2]
    assert all(len(c.sample_values) <= 2 for c in description.columns)
    assert description.row_count == 1500


def test_describe_table_refuses_non_allowlisted_and_malformed_names(
    tools: ReportingTools,
) -> None:
    with pytest.raises(ToolInputError):
        tools.describe_table("employees")
    with pytest.raises(ToolInputError):
        tools.describe_table("sqlite_master")
    with pytest.raises(ValidationError):
        tools.describe_table("tasks; DROP TABLE tasks")


def test_run_report_query_returns_rows(tools: ReportingTools) -> None:
    result = tools.run_report_query(
        "SELECT c.crew_name, COUNT(*) AS n FROM tasks t JOIN crews c ON c.crew_id = t.crew_id "
        "WHERE t.status = 'completed' AND t.completed_on >= '2026-05-01' "
        "AND t.completed_on < '2026-06-01' GROUP BY c.crew_name ORDER BY n DESC, c.crew_name"
    )
    assert result.status == "ok"
    assert result.columns == ["crew_name", "n"]
    assert result.rows[0] == ["Crew Golf", 7]
    assert result.row_count == 10
    assert result.truncated is False
    assert result.executed_sql is not None and result.executed_sql.endswith("LIMIT 100")


def test_run_report_query_enforces_max_rows_and_flags_truncation(tools: ReportingTools) -> None:
    result = tools.run_report_query("SELECT task_id FROM tasks ORDER BY task_id", max_rows=7)
    assert result.row_count == 7
    assert result.truncated is True
    assert [r[0] for r in result.rows] == list(range(1, 8))


def test_max_rows_is_capped_by_the_server_side_hard_limit(adapter: SQLiteAdapter) -> None:
    capped = ReportingTools(adapter=adapter, allowed_tables=ALLOWED_TABLES, hard_max_rows=3)
    result = capped.run_report_query("SELECT task_id FROM tasks", max_rows=500)
    assert result.row_count == 3
    with pytest.raises(ValidationError):
        capped.run_report_query("SELECT task_id FROM tasks", max_rows=0)


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("DROP TABLE tasks", "forbidden_statement"),
        ("SELECT * FROM employees", "table_not_allowed"),
        ("SELECT 1 FROM tasks; DELETE FROM tasks", "multiple_statements"),
    ],
)
def test_run_report_query_reports_guard_rejections(
    tools: ReportingTools, sql: str, code: str
) -> None:
    result = tools.run_report_query(sql)
    assert result.status == "rejected"
    assert result.rejection_code == code
    assert result.rows == []
    assert result.executed_sql is None
    assert tools.list_tables().tables  # and the data is still there


def test_database_errors_come_back_as_error_status(tools: ReportingTools) -> None:
    result = tools.run_report_query("SELECT no_such_column FROM tasks")
    assert result.status == "error"
    assert "no_such_column" in (result.message or "")


def test_schema_summary_includes_as_of_date_and_no_people_table(tools: ReportingTools) -> None:
    summary = tools.get_schema_summary()
    assert summary.dialect == "sqlite"
    assert summary.data_as_of == "2026-06-30"
    assert {t.name for t in summary.tables} == set(ALLOWED_TABLES)


# --------------------------------------------------------------------------- adapter safety
def test_sqlite_connection_is_read_only_even_without_the_guard(adapter: SQLiteAdapter) -> None:
    for sql in ("DELETE FROM tasks", "CREATE TABLE loot (a)", "DROP TABLE tasks"):
        with pytest.raises(sqlite3.OperationalError, match=r"readonly|read-only"):
            adapter.execute(sql, 10, 1000)
    assert adapter.execute("SELECT COUNT(*) FROM tasks", 1, 1000)[1] == [[1500]]


def test_statement_timeout_interrupts_runaway_query(adapter: SQLiteAdapter) -> None:
    runaway = "SELECT COUNT(*) FROM timesheets a, timesheets b, timesheets c"
    with pytest.raises(QueryTimeout):
        adapter.execute(runaway, 1, 50)


def test_timeout_surfaces_as_error_result(adapter: SQLiteAdapter) -> None:
    tools = ReportingTools(adapter=adapter, allowed_tables=ALLOWED_TABLES, statement_timeout_ms=50)
    result = tools.run_report_query("SELECT COUNT(*) FROM timesheets a, timesheets b, timesheets c")
    assert result.status == "error"
    assert "exceeded" in (result.message or "")


def test_transient_db_errors_are_retried() -> None:
    class Flaky:
        dialect = "sqlite"

        def __init__(self) -> None:
            self.calls = 0

        def execute(self, sql: str, max_rows: int, timeout_ms: int) -> Any:
            self.calls += 1
            if self.calls < 3:
                raise TransientDBError("connection reset")
            return ["n"], [[1]]

    flaky = Flaky()
    tools = ReportingTools(
        adapter=flaky,  # type: ignore[arg-type]
        allowed_tables=ALLOWED_TABLES,
        db_retry=RetryPolicy(max_attempts=3, base_delay_s=0.0),
    )
    result = tools.run_report_query("SELECT COUNT(*) AS n FROM tasks")
    assert result.status == "ok"
    assert flaky.calls == 3


def test_to_scalar_makes_driver_values_json_safe() -> None:
    from datetime import date
    from decimal import Decimal

    assert to_scalar(Decimal("12.3456789")) == 12.345679
    assert to_scalar(date(2026, 5, 1)) == "2026-05-01"
    assert to_scalar(None) is None
    assert to_scalar(b"x") == "b'x'"


# --------------------------------------------------------------------------- over MCP
def _call(settings: Settings, name: str, arguments: dict[str, Any]) -> Any:
    async def go() -> Any:
        async with mcp_session(settings) as session:
            return await session.call_tool(name, arguments)

    return asyncio.run(go())


def test_mcp_server_lists_four_typed_tools(settings: Settings) -> None:
    async def go() -> Any:
        async with mcp_session(settings) as session:
            return await session.list_tools()

    listed = {t.name: t for t in asyncio.run(go()).tools}
    assert set(listed) == {
        "list_tables",
        "describe_table",
        "run_report_query",
        "get_schema_summary",
    }
    query_schema = listed["run_report_query"].inputSchema
    assert query_schema["required"] == ["sql"]
    assert query_schema["properties"]["max_rows"]["type"] == "integer"
    assert listed["run_report_query"].outputSchema is not None


def test_mcp_tool_outputs_validate_against_the_pydantic_models(settings: Settings) -> None:
    TableList.model_validate(_call(settings, "list_tables", {}).structuredContent)
    TableDescription.model_validate(
        _call(settings, "describe_table", {"table": "crews"}).structuredContent
    )
    ok = QueryResult.model_validate(
        _call(
            settings, "run_report_query", {"sql": "SELECT COUNT(*) AS n FROM crews"}
        ).structuredContent
    )
    assert ok.rows == [[10]]


def test_mcp_rejection_is_structured_not_a_crash(settings: Settings) -> None:
    result = _call(settings, "run_report_query", {"sql": "UPDATE tasks SET status = 'x'"})
    assert result.isError is False
    payload = QueryResult.model_validate(result.structuredContent)
    assert payload.status == "rejected"
    assert payload.rejection_code == "forbidden_statement"


def test_mcp_describe_of_hidden_table_is_a_tool_error(settings: Settings) -> None:
    result = _call(settings, "describe_table", {"table": "employees"})
    assert result.isError is True
    assert "not available" in result.content[0].text


def test_mcp_schema_summary_is_cached_on_disk(settings: Settings) -> None:
    settings.schema_cache_path.unlink(missing_ok=True)
    first = SchemaSummary.model_validate(
        _call(settings, "get_schema_summary", {}).structuredContent
    )
    assert settings.schema_cache_path.exists()
    second = SchemaSummary.model_validate(
        _call(settings, "get_schema_summary", {}).structuredContent
    )
    assert first == second
