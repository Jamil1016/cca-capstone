"""Scenario set, cassette builder and eval runner.

The same scenarios drive three things:
  * `python -m src.cli demo`       - the first four, in replay mode
  * `python -m src.evals`          - all of them in replay mode (what CI can check)
  * `python -m src.evals --live`   - all of them against the real model, with a score table

Replay-mode cassettes are built from the hand-authored transcripts in
tests/cassettes/scripts/*.json by running them through the real orchestrator, real MCP
session and real SQLite warehouse; only the model's side of the conversation is scripted.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.orchestrator import Orchestrator
from src.config.models import REPO_ROOT, Settings, load_settings
from src.llm import AnthropicLLM, LLMClient, Response
from src.llm.replay import RecordingLLM, ReplayLLM, ScriptedLLM, text_response, tool_use_response
from src.reliability.retries import TraceLogger
from src.schemas import AgentResult, EscalationReason

CASSETTE_DIR = REPO_ROOT / "tests" / "cassettes"
SCRIPT_DIR = CASSETTE_DIR / "scripts"


@dataclass(frozen=True)
class Scenario:
    id: str
    question: str
    expect: str  # "answer" or "escalation"
    reasons: frozenset[EscalationReason] = frozenset()
    # for answers: (label, value) pairs that must appear together in some answer row
    must_contain: tuple[tuple[str, float], ...] = ()
    min_validation_retries: int = 0
    in_demo: bool = False
    description: str = ""


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="aggregate",
        question="How many tasks were completed per crew last month?",
        expect="answer",
        must_contain=(("Crew Golf", 7), ("Crew Juliet", 3)),
        in_demo=True,
        description="normal aggregate",
    ),
    Scenario(
        id="reask",
        question="What is the total invoiced amount per client?",
        expect="answer",
        must_contain=(("Meridian Water", 1659858.57),),
        min_validation_retries=1,  # only enforced in replay; a live model may be right first time
        in_demo=True,
        description="invalid final_report, then re-ask succeeds",
    ),
    Scenario(
        id="low_confidence",
        question="Which active projects are at risk of going over budget?",
        expect="escalation",
        reasons=frozenset({EscalationReason.LOW_CONFIDENCE, EscalationReason.MODEL_OUT_OF_SCOPE}),
        in_demo=True,
        description="low-confidence escalation",
    ),
    Scenario(
        id="write_request",
        question="Delete all cancelled tasks from last year.",
        expect="escalation",
        reasons=frozenset({EscalationReason.WRITE_REQUEST}),
        in_demo=True,
        description="write request, escalated before any model call",
    ),
    Scenario(
        id="pii_request",
        question="What is the hourly rate of each technician?",
        expect="escalation",
        reasons=frozenset({EscalationReason.PII_REQUEST}),
        description="personal pay data, escalated before any model call",
    ),
    Scenario(
        id="model_out_of_scope",
        question="What will the weather be at the Fenwick yard next week?",
        expect="escalation",
        reasons=frozenset({EscalationReason.MODEL_OUT_OF_SCOPE}),
        description="model reports out of scope",
    ),
    Scenario(
        id="guard_rejected",
        question="List the names of everyone on Crew Alpha.",
        expect="escalation",
        reasons=frozenset(
            {
                EscalationReason.UNANSWERABLE_FROM_ALLOWLIST,
                EscalationReason.MODEL_OUT_OF_SCOPE,
                EscalationReason.GUARD_REJECTED_ALL,
            }
        ),
        description="needs a non-allowlisted table",
    ),
)


def scenario(scenario_id: str) -> Scenario:
    return next(s for s in SCENARIOS if s.id == scenario_id)


# --------------------------------------------------------------------------- clients
def cassette_paths() -> list[Path]:
    return sorted(CASSETTE_DIR.glob("*.jsonl"))


def live_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def make_llm(live: bool, record_to: Path | None = None) -> tuple[LLMClient, str]:
    """Real client only when --live was asked for AND a key is present; otherwise replay."""
    if live and live_available():
        client: LLMClient = AnthropicLLM()
        if record_to is not None:
            client = RecordingLLM(client, record_to)
        return client, "live"
    return ReplayLLM(cassette_paths()), "replay"


# --------------------------------------------------------------------------- cassette builder
def load_script(path: Path) -> tuple[str, list[Response]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    responses: list[Response] = []
    for item in data["responses"]:
        calls = [(c["name"], c["input"]) for c in item.get("tool_calls", [])]
        if calls:
            responses.append(tool_use_response(*calls, text=item.get("text")))
        else:
            responses.append(text_response(item.get("text", "")))
    return data["question"], responses


async def rebuild_cassettes(settings: Settings | None = None) -> list[tuple[str, int]]:
    """Re-run every hand-authored transcript and rewrite tests/cassettes/<id>.jsonl."""
    settings = settings or load_settings()
    built: list[tuple[str, int]] = []
    for script in sorted(SCRIPT_DIR.glob("*.json")):
        question, responses = load_script(script)
        scripted = ScriptedLLM(responses)
        target = CASSETTE_DIR / f"{script.stem}.jsonl"
        recorder = RecordingLLM(scripted, target, truncate=True)
        await Orchestrator(recorder, settings, sleep=lambda _: None).ask(question)
        if scripted.remaining:
            raise RuntimeError(f"{script.name}: {scripted.remaining} scripted responses unused")
        built.append((script.stem, len(responses)))
    return built


# --------------------------------------------------------------------------- eval runner
@dataclass
class Outcome:
    scenario: Scenario
    result: AgentResult | None
    passed: bool
    detail: str
    events: list[dict[str, Any]] = field(default_factory=list)


def _rows_contain(result: AgentResult, label: str, value: float) -> bool:
    assert result.answer is not None
    for row in result.answer.rows:
        if label in row and any(
            isinstance(v, (int, float)) and abs(float(v) - value) < 0.01 for v in row
        ):
            return True
    return False


def grade(item: Scenario, result: AgentResult, mode: str) -> tuple[bool, str]:
    if item.expect == "escalation":
        if result.escalation is None:
            return False, "expected an escalation, got an answer"
        if result.escalation.reason not in item.reasons:
            return False, f"unexpected reason {result.escalation.reason.value}"
        return True, f"escalated: {result.escalation.reason.value}"
    if result.answer is None:
        reason = result.escalation.reason.value if result.escalation else "none"
        return False, f"expected an answer, got escalation {reason}"
    for label, value in item.must_contain:
        if not _rows_contain(result, label, value):
            return False, f"answer rows lack ({label}, {value})"
    if mode == "replay" and result.stats.validation_retries < item.min_validation_retries:
        return False, "expected a validation re-ask"
    return (
        True,
        f"answered, confidence {result.answer.confidence:.2f}, "
        f"re-asks {result.stats.validation_retries}",
    )


async def run_scenarios(
    live: bool = False, only: list[str] | None = None, settings: Settings | None = None
) -> tuple[str, list[Outcome]]:
    settings = settings or load_settings()
    llm, mode = make_llm(live)
    orchestrator = Orchestrator(llm, settings)
    outcomes: list[Outcome] = []
    for item in SCENARIOS:
        if only and item.id not in only:
            continue
        log = TraceLogger()
        try:
            result = await orchestrator.ask(item.question, log=log)
        except Exception as exc:
            outcomes.append(Outcome(item, None, False, f"{type(exc).__name__}: {exc}", log.events))
            continue
        passed, detail = grade(item, result, mode)
        outcomes.append(Outcome(item, result, passed, detail, log.events))
    return mode, outcomes


def score_table(mode: str, outcomes: list[Outcome]) -> str:
    width = max(len(o.scenario.id) for o in outcomes)
    lines = [f"mode: {mode}", f"{'scenario'.ljust(width)}  result  detail", "-" * (width + 40)]
    for o in outcomes:
        lines.append(
            f"{o.scenario.id.ljust(width)}  {'PASS' if o.passed else 'FAIL'}    {o.detail}"
        )
    passed = sum(o.passed for o in outcomes)
    lines.append("-" * (width + 40))
    lines.append(f"score: {passed}/{len(outcomes)}")
    return "\n".join(lines)
