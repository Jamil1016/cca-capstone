"""Runtime settings and the model-selection table.

Everything is read from environment variables so the CLI, the MCP server and the
tests share one configuration path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL = "claude-sonnet-5"
CHEAP_MODEL = "claude-haiku-4-5-20251001"

# Short notes shown by `python -m src.cli models`.
MODEL_TABLE: dict[str, str] = {
    DEFAULT_MODEL: "default; stronger SQL planning on multi-join questions",
    CHEAP_MODEL: "cheap option; adequate for single-table aggregates",
}

# Tables and views the agent may read. `employees` exists in the warehouse but is
# deliberately absent: person-level pay data is out of scope.
ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "sites",
        "crews",
        "projects",
        "tasks",
        "timesheets",
        "invoices",
        "invoice_lines",
        "v_crew_productivity",
        "v_project_financials",
    }
)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    model: str
    database_url: str | None
    state_dir: Path
    seed_path: Path
    confidence_threshold: float
    max_iterations: int
    max_validation_retries: int
    time_budget_s: float
    default_max_rows: int
    hard_max_rows: int
    statement_timeout_ms: int
    tool_result_token_budget: int

    @property
    def sqlite_path(self) -> Path:
        return self.state_dir / "warehouse.sqlite"

    @property
    def escalations_path(self) -> Path:
        return self.state_dir / "escalations.jsonl"

    @property
    def schema_cache_path(self) -> Path:
        return self.state_dir / "schema_summary.json"


def load_settings() -> Settings:
    state_dir = Path(os.environ.get("DARA_STATE_DIR", REPO_ROOT / "var"))
    return Settings(
        model=os.environ.get("DARA_MODEL", DEFAULT_MODEL),
        database_url=os.environ.get("DATABASE_URL") or None,
        state_dir=state_dir,
        seed_path=Path(os.environ.get("DARA_SEED_PATH", REPO_ROOT / "infra" / "seed.sql")),
        confidence_threshold=_env_float("DARA_CONFIDENCE_THRESHOLD", 0.7),
        max_iterations=_env_int("DARA_MAX_ITERATIONS", 6),
        max_validation_retries=_env_int("DARA_MAX_VALIDATION_RETRIES", 2),
        time_budget_s=_env_float("DARA_TIME_BUDGET_S", 90.0),
        default_max_rows=_env_int("DARA_DEFAULT_MAX_ROWS", 100),
        hard_max_rows=_env_int("DARA_HARD_MAX_ROWS", 500),
        statement_timeout_ms=_env_int("DARA_STATEMENT_TIMEOUT_MS", 5000),
        tool_result_token_budget=_env_int("DARA_TOOL_RESULT_TOKENS", 1500),
    )
