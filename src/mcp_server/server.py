"""MCP server exposing the typed reporting tools (FastMCP, official `mcp` SDK).

Run standalone over stdio:   python -m src.mcp_server
The orchestrator connects to the same server object through an MCP client session.
"""

from __future__ import annotations

import hashlib

from mcp.server.fastmcp import FastMCP

from src.config.models import ALLOWED_TABLES, Settings, load_settings
from src.context.manager import SchemaContext
from src.db.adapter import DBAdapter, get_adapter
from src.mcp_server.tools import ReportingTools
from src.schemas import QueryResult, SchemaSummary, TableDescription, TableList

INSTRUCTIONS = (
    "Read-only reporting tools over a fictional operations warehouse. "
    "Call get_schema_summary or list_tables/describe_table first, then run_report_query "
    "with a single SELECT. Writes, multiple statements and non-allowlisted tables are rejected."
)


def source_fingerprint(settings: Settings, dialect: str) -> str:
    """Identifies the data source for the schema cache without storing credentials."""
    if settings.database_url:
        source = hashlib.sha256(settings.database_url.encode()).hexdigest()[:16]
    else:
        source = hashlib.sha256(settings.seed_path.read_bytes()).hexdigest()[:16]
    return f"{dialect}:{source}:{','.join(sorted(ALLOWED_TABLES))}"


def create_server(settings: Settings | None = None, adapter: DBAdapter | None = None) -> FastMCP:
    settings = settings or load_settings()
    adapter = adapter or get_adapter(settings)
    tools = ReportingTools(
        adapter=adapter,
        allowed_tables=ALLOWED_TABLES,
        hard_max_rows=settings.hard_max_rows,
        statement_timeout_ms=settings.statement_timeout_ms,
    )
    schema_cache = SchemaContext(settings.schema_cache_path)
    fingerprint = source_fingerprint(settings, adapter.dialect)

    server = FastMCP("dara-reporting", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    def list_tables() -> TableList:
        """List the tables and views available for reporting, with row counts."""
        return tools.list_tables()

    @server.tool()
    def describe_table(table: str) -> TableDescription:
        """Describe one allowlisted table: columns, types, nullability, two sample values."""
        return tools.describe_table(table)

    @server.tool()
    def run_report_query(sql: str, max_rows: int = settings.default_max_rows) -> QueryResult:
        """Run ONE read-only SELECT against the allowlisted tables.

        The SQL is parsed and checked before execution; a LIMIT is added or lowered to
        max_rows (hard cap 500). status is 'ok', 'rejected' (guard refused, see
        rejection_code/message) or 'error' (database error or timeout).
        """
        return tools.run_report_query(sql, max_rows)

    @server.tool()
    def get_schema_summary() -> SchemaSummary:
        """Compact summary of every allowlisted table in one call (cached on disk)."""
        summary, _ = schema_cache.load_or_build(fingerprint, tools.get_schema_summary)
        return summary

    return server


def main() -> None:
    create_server().run(transport="stdio")
