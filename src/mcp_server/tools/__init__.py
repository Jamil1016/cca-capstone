"""Typed reporting tools.

Plain functions over a `DBAdapter`; `src.mcp_server.server` registers them with FastMCP.
Keeping them transport-free means the same code is unit-tested directly, served over MCP,
and run against either SQLite or Postgres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.db.adapter import DBAdapter, QueryTimeout, RelationKind, TransientDBError
from src.mcp_server.sql_guard import GuardRejection, guard_sql
from src.reliability.retries import RetryPolicy, retry_call
from src.schemas import (
    ColumnInfo,
    DescribeTableInput,
    QueryResult,
    RunReportQueryInput,
    SchemaSummary,
    TableDescription,
    TableInfo,
    TableList,
)


class ToolInputError(ValueError):
    """The caller asked for something the tool will not do (e.g. a non-allowlisted table)."""


@dataclass
class ReportingTools:
    adapter: DBAdapter
    allowed_tables: frozenset[str]
    hard_max_rows: int = 500
    statement_timeout_ms: int = 5000
    db_retry: RetryPolicy = field(
        default_factory=lambda: RetryPolicy(max_attempts=3, base_delay_s=0.2, max_delay_s=1.0)
    )

    # ------------------------------------------------------------------ helpers
    def _relations(self) -> list[tuple[str, RelationKind]]:
        return [
            (n, k) for n, k in self.adapter.list_relations() if n.lower() in self.allowed_tables
        ]

    def _scalar_query(self, sql: str) -> list[list[object]]:
        guarded = guard_sql(
            sql,
            allowed_tables=self.allowed_tables,
            max_rows=self.hard_max_rows,
            dialect=self.adapter.dialect,
        )
        _, rows = self.adapter.execute(guarded.sql, guarded.limit, self.statement_timeout_ms)
        return [list(r) for r in rows]

    def _row_count(self, relation: str) -> int:
        value = self._scalar_query(f"SELECT COUNT(*) FROM {relation}")[0][0]
        return int(value) if isinstance(value, (int, float)) else 0

    # ------------------------------------------------------------------ tools
    def list_tables(self) -> TableList:
        tables = [
            TableInfo(name=name, kind=kind, row_count=self._row_count(name))
            for name, kind in self._relations()
        ]
        return TableList(dialect=self.adapter.dialect, tables=tables)

    def describe_table(self, table: str) -> TableDescription:
        name = DescribeTableInput(table=table).table.lower()
        kinds = {n.lower(): k for n, k in self._relations()}
        if name not in kinds:
            raise ToolInputError(
                f"table '{name}' is not available; allowed: {', '.join(sorted(kinds))}"
            )
        columns: list[ColumnInfo] = []
        for col_name, col_type, nullable in self.adapter.columns(name):
            samples = self._scalar_query(
                f"SELECT DISTINCT {col_name} FROM {name} "
                f"WHERE {col_name} IS NOT NULL ORDER BY {col_name} LIMIT 2"
            )
            columns.append(
                ColumnInfo(
                    name=col_name,
                    type=col_type,
                    nullable=nullable,
                    sample_values=[r[0] for r in samples],
                )
            )
        return TableDescription(
            name=name, kind=kinds[name], row_count=self._row_count(name), columns=columns
        )

    def run_report_query(self, sql: str, max_rows: int = 100) -> QueryResult:
        params = RunReportQueryInput(sql=sql, max_rows=min(max_rows, self.hard_max_rows))
        try:
            guarded = guard_sql(
                params.sql,
                allowed_tables=self.allowed_tables,
                max_rows=params.max_rows,
                dialect=self.adapter.dialect,
            )
        except GuardRejection as rejection:
            return QueryResult(
                status="rejected", rejection_code=rejection.code, message=rejection.message
            )
        try:
            columns, rows = retry_call(
                lambda: self.adapter.execute(guarded.sql, guarded.limit, self.statement_timeout_ms),
                policy=self.db_retry,
                retryable=lambda exc: isinstance(exc, TransientDBError),
            )
        except QueryTimeout as exc:
            return QueryResult(status="error", executed_sql=guarded.sql, message=str(exc))
        except Exception as exc:  # database said no: surface the message so the model can fix it
            return QueryResult(
                status="error", executed_sql=guarded.sql, message=f"{type(exc).__name__}: {exc}"
            )
        return QueryResult(
            status="ok",
            executed_sql=guarded.sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=guarded.limit_changed and len(rows) >= guarded.limit,
        )

    def get_schema_summary(self) -> SchemaSummary:
        tables = [self.describe_table(name) for name, _ in self._relations()]
        as_of = self._scalar_query("SELECT MAX(completed_on) FROM tasks")
        value = as_of[0][0] if as_of else None
        return SchemaSummary(
            dialect=self.adapter.dialect,
            data_as_of=str(value)[:10] if value is not None else None,
            tables=tables,
        )
