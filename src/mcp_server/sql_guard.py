"""SQL guard: the hard safety boundary for `run_report_query`.

The model's SQL is never executed as written. It is parsed with sqlglot, checked
against the rules below, and the SQL that reaches the database is *re-generated from
the parsed tree* (so comments and anything the parser did not understand are gone).

Rules:
  1. exactly one statement
  2. the statement is a SELECT (or a set operation of SELECTs), optionally with CTEs
  3. no DML/DDL/utility node anywhere in the tree (covers CTE-wrapped DML)
  4. no SELECT ... INTO, no locking clauses
  5. every table reference resolves to a CTE or an allowlisted table; no schema-qualified names
  6. no denied functions; functions sqlglot does not recognise must be on a small allowlist
  7. a LIMIT is enforced on the outermost query (added when missing, clamped when too large)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# Functions sqlglot has no dedicated class for arrive as exp.Anonymous; only these pass.
SAFE_ANONYMOUS_FUNCTIONS: frozenset[str] = frozenset(
    {
        "strftime", "julianday", "date", "datetime", "time", "unixepoch", "printf", "format",
        "instr", "ifnull", "iif", "nullif", "total", "group_concat", "string_agg", "to_char",
        "date_part", "age", "make_date", "typeof", "trim", "ltrim", "rtrim", "replace", "substr",
        "justify_days", "percentile_cont", "percentile_disc", "width_bucket", "sign", "trunc",
    }
)  # fmt: skip

# Denied by name even if a sqlglot version starts modelling them as known functions.
DENIED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file", "pg_sleep",
        "pg_sleep_for", "pg_sleep_until", "pg_terminate_backend", "pg_cancel_backend",
        "pg_reload_conf", "lo_import", "lo_export", "lo_get", "lo_put", "dblink",
        "dblink_exec", "dblink_connect", "set_config", "current_setting", "nextval", "setval",
        "query_to_xml", "xpath", "copy", "load_extension", "readfile", "writefile", "edit",
        "fts3_tokenizer", "sqlite_compileoption_get", "randomblob", "zeroblob", "version",
    }
)  # fmt: skip

_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable",
    "TruncateTable", "Command", "Copy", "Set", "SetItem", "Transaction", "Commit", "Rollback",
    "Grant", "Revoke", "Pragma", "Attach", "Detach", "Use", "Into", "Lock", "LoadData",
    "Analyze", "Refresh", "Comment", "Kill", "Execute", "Describe", "Show", "Export",
    "Install", "Summarize",
)  # fmt: skip
_FORBIDDEN_NODES: tuple[type[exp.Expr], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)


logging.getLogger("sqlglot").setLevel(logging.ERROR)  # no parser chatter on stderr


class GuardRejection(Exception):
    """Raised when SQL violates a rule. `code` is stable and safe to log or count."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class GuardedQuery:
    sql: str  # the SQL to execute, regenerated from the parsed tree
    tables: tuple[str, ...]
    limit: int
    limit_changed: bool  # True when the guard added or lowered the LIMIT


def _root_query(statement: exp.Expr) -> exp.Query:
    if isinstance(statement, (exp.Select, exp.SetOperation)):
        return statement
    raise GuardRejection(
        "not_select", f"only SELECT statements are allowed, got {statement.key.upper()}"
    )


def _check_nodes(tree: exp.Expr) -> None:
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise GuardRejection(
                "forbidden_statement",
                f"{node.key.upper()} is not allowed; this tool is read-only",
            )
        if isinstance(node, exp.Select) and (node.args.get("into") or node.args.get("locks")):
            raise GuardRejection("forbidden_clause", "SELECT INTO / FOR UPDATE are not allowed")


def _check_functions(tree: exp.Expr) -> None:
    for func in tree.find_all(exp.Func):
        if isinstance(func, exp.Anonymous):
            name = str(func.this).lower()
            if name in DENIED_FUNCTIONS or name.startswith(("pg_", "lo_", "sqlite_", "dblink")):
                raise GuardRejection("denied_function", f"function {name}() is not allowed")
            if name not in SAFE_ANONYMOUS_FUNCTIONS:
                raise GuardRejection(
                    "unknown_function", f"function {name}() is not on the function allowlist"
                )
        else:
            name = func.sql_name().lower()
            if name in DENIED_FUNCTIONS:
                raise GuardRejection("denied_function", f"function {name}() is not allowed")


def _visible_ctes(table: exp.Table, root: exp.Expr) -> set[str]:
    """CTE names `table` may legitimately refer to.

    Only CTEs in the root WITH clause count, and inside the body of CTE number k only the
    CTEs defined before it. Anything looser lets `WITH employees AS (SELECT * FROM employees)`
    smuggle a real table past the allowlist, because a non-recursive CTE body still sees
    the real relation of the same name.
    """
    root_with = next((w for w in root.find_all(exp.With) if w.parent is root), None)
    if root_with is None:
        return set()
    names = [cte.alias_or_name.lower() for cte in root_with.expressions]
    node: exp.Expr | None = table
    while node is not None and node.parent is not root_with:
        node = node.parent
    if node is None:  # not inside the root WITH: the main query body sees every root CTE
        return set(names)
    return set(names[: root_with.expressions.index(node)])


def _check_tables(tree: exp.Expr, allowed: frozenset[str]) -> tuple[str, ...]:
    for with_ in tree.find_all(exp.With):
        if with_.args.get("recursive"):
            raise GuardRejection("recursive_cte", "WITH RECURSIVE is not allowed")
    seen: list[str] = []
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise GuardRejection("table_function", "table-valued functions are not allowed in FROM")
        if table.args.get("db") or table.args.get("catalog"):
            raise GuardRejection(
                "qualified_table",
                f"schema-qualified name {table.sql()} is not allowed; use bare table names",
            )
        name = table.name.lower()
        if name in allowed:
            if name not in seen:
                seen.append(name)
            continue
        if name in _visible_ctes(table, tree):
            continue
        raise GuardRejection(
            "table_not_allowed",
            f"table '{name}' is not on the allowlist ({', '.join(sorted(allowed))})",
        )
    return tuple(seen)


def _enforce_limit(query: exp.Query, max_rows: int) -> tuple[exp.Query, int, bool]:
    current = query.args.get("limit")
    if current is not None:
        value = current.expression if isinstance(current, exp.Limit) else None
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) <= max_rows:
            return query, int(value.this), False
    return query.limit(max_rows), max_rows, True


def guard_sql(
    sql: str, *, allowed_tables: frozenset[str], max_rows: int, dialect: str
) -> GuardedQuery:
    """Validate `sql` and return the statement that may be executed. Raises GuardRejection."""
    if max_rows < 1:
        raise GuardRejection("bad_max_rows", "max_rows must be >= 1")
    if "\x00" in sql:
        raise GuardRejection("parse_error", "NUL byte in SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as exc:
        raise GuardRejection("parse_error", f"could not parse SQL: {exc}") from exc
    if not statements:
        raise GuardRejection("empty", "no SQL statement found")
    if len(statements) > 1:
        raise GuardRejection(
            "multiple_statements", f"exactly one statement is allowed, got {len(statements)}"
        )

    statement = statements[0]
    _check_nodes(statement)
    query = _root_query(statement)
    _check_functions(query)
    tables = _check_tables(query, frozenset(t.lower() for t in allowed_tables))
    if not tables:
        raise GuardRejection("no_table", "query must read from at least one allowlisted table")
    query, limit, changed = _enforce_limit(query, max_rows)
    return GuardedQuery(
        sql=query.sql(dialect=dialect, comments=False),
        tables=tables,
        limit=limit,
        limit_changed=changed,
    )
