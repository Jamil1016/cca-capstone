"""Thin database adapters.

The MCP tools are written once against the `DBAdapter` protocol. Two adapters exist:

* `SQLiteAdapter`   - zero-Docker path; the file is built from infra/seed.sql on first use
                      and then opened read-only.
* `PostgresAdapter` - Docker/production-shaped path; connects as the read-only role with
                      `default_transaction_read_only=on` and a server-side statement timeout.

Adapters only know how to introspect and how to run one already-guarded SELECT.
All safety decisions live in `src.mcp_server.sql_guard`.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Protocol

from src.config.models import Settings
from src.schemas import Scalar

RelationKind = Literal["table", "view"]


class QueryTimeout(Exception):
    """The statement exceeded the configured timeout."""


class TransientDBError(ConnectionError):
    """Connection-level failure that is worth retrying."""


class DBAdapter(Protocol):
    dialect: str  # sqlglot dialect name

    def list_relations(self) -> list[tuple[str, RelationKind]]: ...

    def columns(self, relation: str) -> list[tuple[str, str, bool]]: ...

    def execute(
        self, sql: str, max_rows: int, timeout_ms: int
    ) -> tuple[list[str], list[list[Scalar]]]: ...

    def close(self) -> None: ...


def to_scalar(value: Any) -> Scalar:
    """Coerce driver values into JSON-safe scalars."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Decimal):
        return round(float(value), 6)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


# --------------------------------------------------------------------------- SQLite
def ensure_sqlite(db_path: Path, seed_path: Path) -> Path:
    """Build the SQLite warehouse from the seed if it is missing or the seed changed."""
    seed_sql = seed_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(seed_sql.encode("utf-8")).hexdigest()
    stamp = db_path.with_suffix(".seedhash")
    if db_path.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        return db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(seed_sql)
        conn.commit()
    finally:
        conn.close()
    tmp.replace(db_path)
    stamp.write_text(digest)
    return db_path


class SQLiteAdapter:
    dialect = "sqlite"

    def __init__(self, db_path: Path) -> None:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.execute("PRAGMA query_only = ON")

    def list_relations(self) -> list[tuple[str, RelationKind]]:
        rows = self._conn.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [(name, "view" if kind == "view" else "table") for name, kind in rows]

    def columns(self, relation: str) -> list[tuple[str, str, bool]]:
        # `relation` has already been checked against the allowlist by the caller.
        rows = self._conn.execute(f'PRAGMA table_info("{relation}")').fetchall()
        return [(r[1], (r[2] or "").upper() or "UNKNOWN", not r[3]) for r in rows]

    def execute(
        self, sql: str, max_rows: int, timeout_ms: int
    ) -> tuple[list[str], list[list[Scalar]]]:
        deadline = time.monotonic() + timeout_ms / 1000

        def _abort_if_late() -> int:
            return 1 if time.monotonic() > deadline else 0

        self._conn.set_progress_handler(_abort_if_late, 10_000)
        try:
            cursor = self._conn.execute(sql)
            names = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(max_rows)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                raise QueryTimeout(f"statement exceeded {timeout_ms} ms") from exc
            raise
        finally:
            self._conn.set_progress_handler(None, 0)
        return names, [[to_scalar(v) for v in row] for row in rows]

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------- Postgres
class PostgresAdapter:
    dialect = "postgres"

    def __init__(self, database_url: str, timeout_ms: int) -> None:
        import psycopg

        self._psycopg = psycopg
        self._url = database_url
        self._timeout_ms = timeout_ms
        self._conn = self._connect()

    def _connect(self) -> Any:
        options = f"-c default_transaction_read_only=on -c statement_timeout={self._timeout_ms}"
        try:
            return self._psycopg.connect(
                self._url, autocommit=True, connect_timeout=5, options=options
            )
        except self._psycopg.OperationalError as exc:
            raise TransientDBError(str(exc)) from exc

    def list_relations(self) -> list[tuple[str, RelationKind]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT table_name, table_type FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
            return [(n, "view" if t == "VIEW" else "table") for n, t in cur.fetchall()]

    def columns(self, relation: str) -> list[tuple[str, str, bool]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
                (relation,),
            )
            return [(n, t.upper(), nullable == "YES") for n, t, nullable in cur.fetchall()]

    def execute(
        self, sql: str, max_rows: int, timeout_ms: int
    ) -> tuple[list[str], list[list[Scalar]]]:
        psycopg = self._psycopg
        if self._conn.closed:  # a previous attempt lost the connection; retry_call re-enters here
            self._conn = self._connect()
        try:
            with self._conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
                cur.execute(sql)  # guarded SQL regenerated by sql_guard
                names = [d.name for d in cur.description or []]
                rows = cur.fetchmany(max_rows)
        except psycopg.errors.QueryCanceled as exc:
            raise QueryTimeout(f"statement exceeded {timeout_ms} ms") from exc
        except psycopg.OperationalError as exc:
            raise TransientDBError(str(exc)) from exc
        return names, [[to_scalar(v) for v in row] for row in rows]

    def close(self) -> None:
        self._conn.close()


def get_adapter(settings: Settings) -> DBAdapter:
    """Postgres when DATABASE_URL is set, otherwise the seeded SQLite file."""
    if settings.database_url:
        return PostgresAdapter(settings.database_url, settings.statement_timeout_ms)
    return SQLiteAdapter(ensure_sqlite(settings.sqlite_path, settings.seed_path))
