"""End-to-end scenarios in replay mode: committed cassettes + real MCP + real SQLite."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from src import evals
from src.agents.escalation import EscalationStore
from src.agents.orchestrator import Orchestrator
from src.config.models import Settings
from src.evals import SCENARIOS, Scenario, grade, scenario
from src.llm.replay import ReplayLLM, ReplayMiss
from src.schemas import AgentResult, EscalationReason


def run(item: Scenario, settings: Settings, store: EscalationStore) -> tuple[AgentResult, int]:
    llm = ReplayLLM(evals.cassette_paths())
    result = asyncio.run(Orchestrator(llm, settings, store=store).ask(item.question))
    return result, llm.hits


@pytest.mark.parametrize("item", SCENARIOS, ids=lambda s: s.id)
def test_scenario_passes_its_grader(
    item: Scenario, settings: Settings, store: EscalationStore
) -> None:
    result, _ = run(item, settings, store)
    passed, detail = grade(item, result, mode="replay")
    assert passed, detail
    assert (result.answer is None) != (result.escalation is None)  # exactly one of the two
    assert len(store.read_all()) == (1 if result.escalated else 0)


def test_aggregate_numbers_match_the_database(
    settings: Settings, store: EscalationStore, tools: object
) -> None:
    from src.mcp_server.tools import ReportingTools

    assert isinstance(tools, ReportingTools)
    result, hits = run(scenario("aggregate"), settings, store)
    assert result.answer is not None and hits == 3
    truth = tools.run_report_query(result.answer.sql_used[0])
    assert truth.rows == result.answer.rows
    assert sum(int(r[1]) for r in truth.rows if isinstance(r[1], int)) == 47


def test_reask_scenario_uses_exactly_one_re_ask(settings: Settings, store: EscalationStore) -> None:
    result, hits = run(scenario("reask"), settings, store)
    assert result.stats.validation_retries == 1
    assert hits == 4  # plan, query, invalid report, corrected report


def test_low_confidence_scenario_keeps_the_draft_for_the_human(
    settings: Settings, store: EscalationStore
) -> None:
    result, _ = run(scenario("low_confidence"), settings, store)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.LOW_CONFIDENCE
    draft = result.escalation.partial_work["draft_answer"]
    assert draft["confidence"] == 0.4 and len(draft["rows"]) == 5


def test_screened_scenarios_make_no_model_calls(settings: Settings, store: EscalationStore) -> None:
    for scenario_id in ("write_request", "pii_request"):
        result, hits = run(scenario(scenario_id), settings, store)
        assert hits == 0 and result.escalated


def test_guard_rejected_scenario_never_reads_employees(
    settings: Settings, store: EscalationStore
) -> None:
    result, _ = run(scenario("guard_rejected"), settings, store)
    assert result.escalation is not None
    assert result.escalation.reason is EscalationReason.UNANSWERABLE_FROM_ALLOWLIST
    assert result.stats.queries_ok == 0 and result.stats.queries_rejected == 2


def test_unrecorded_question_is_a_replay_miss_not_an_escalation(
    settings: Settings, store: EscalationStore
) -> None:
    llm = ReplayLLM(evals.cassette_paths())
    with pytest.raises(ReplayMiss):
        asyncio.run(Orchestrator(llm, settings, store=store).ask("How many sites are there?"))
    assert store.read_all() == []


def test_committed_cassettes_match_the_hand_authored_scripts(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild into a temp dir and compare: catches prompt or schema drift without a rebuild."""
    scratch = tmp_path / "cassettes"
    shutil.copytree(evals.SCRIPT_DIR, scratch / "scripts")
    monkeypatch.setattr(evals, "CASSETTE_DIR", scratch)
    monkeypatch.setattr(evals, "SCRIPT_DIR", scratch / "scripts")
    built = asyncio.run(evals.rebuild_cassettes(settings))
    assert len(built) == 5

    committed = Path(__file__).resolve().parents[1] / "cassettes"
    for name, _ in built:
        fresh = (scratch / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        stored = (committed / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert fresh == stored, f"{name}.jsonl is stale: run python -m src.cli rebuild-cassettes"


def test_eval_runner_scores_everything_in_replay(settings: Settings) -> None:
    mode, outcomes = asyncio.run(evals.run_scenarios(live=False, settings=settings))
    table = evals.score_table(mode, outcomes)
    assert mode == "replay"
    assert all(o.passed for o in outcomes), table
    assert f"score: {len(SCENARIOS)}/{len(SCENARIOS)}" in table
