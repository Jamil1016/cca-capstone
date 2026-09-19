"""Shared fixtures. Everything runs against the seeded SQLite file: no network, no Docker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.agents.escalation import EscalationStore
from src.agents.orchestrator import Orchestrator
from src.config.models import ALLOWED_TABLES, Settings, load_settings
from src.db.adapter import SQLiteAdapter, ensure_sqlite
from src.llm import LLMClient
from src.mcp_server.tools import ReportingTools
from src.schemas import AgentResult


@pytest.fixture(autouse=True)
def _no_live_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never reach the network or a developer's Postgres."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    state_dir = tmp_path_factory.mktemp("dara_state")
    base = replace(load_settings(), state_dir=state_dir, database_url=None)
    ensure_sqlite(base.sqlite_path, base.seed_path)
    return base


@pytest.fixture()
def adapter(settings: Settings) -> Iterator[SQLiteAdapter]:
    db = SQLiteAdapter(settings.sqlite_path)
    yield db
    db.close()


@pytest.fixture()
def tools(adapter: SQLiteAdapter) -> ReportingTools:
    return ReportingTools(adapter=adapter, allowed_tables=ALLOWED_TABLES)


@pytest.fixture()
def store(tmp_path: Path) -> EscalationStore:
    return EscalationStore(tmp_path / "escalations.jsonl")


AskFn = Callable[..., AgentResult]


@pytest.fixture()
def ask(settings: Settings, store: EscalationStore) -> AskFn:
    """Run one question through the real orchestrator + in-memory MCP session."""

    def _ask(llm: LLMClient, question: str, **overrides: Any) -> AgentResult:
        orchestrator_kwargs = {
            k: overrides.pop(k) for k in ("retry_policy", "sleep", "clock") if k in overrides
        }
        log = overrides.pop("log", None)
        run_settings = replace(settings, **overrides) if overrides else settings
        orchestrator = Orchestrator(
            llm,
            run_settings,
            store=store,
            **{"sleep": lambda _s: None, **orchestrator_kwargs},
        )
        return asyncio.run(orchestrator.ask(question, log=log))

    return _ask
