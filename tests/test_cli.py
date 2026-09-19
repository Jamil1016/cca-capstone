"""CLI smoke tests, in replay mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import cli
from src.evals.__main__ import main as evals_main


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DARA_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    return tmp_path / "state"


def test_demo_runs_all_four_scenarios(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "replay mode" in out
    for marker in ("[1] normal aggregate", "[2] invalid", "[3] low-confidence", "[4] write"):
        assert marker in out
    assert "| Crew Golf    |               7 |" in out
    assert "validation_re_asks=1" in out
    assert "ESCALATED to a human: low_confidence" in out
    assert "ESCALATED to a human: write_request" in out

    log = tmp_path / "state" / "escalations.jsonl"
    reasons = [json.loads(line)["reason"] for line in log.read_text().splitlines()]
    assert reasons == ["low_confidence", "write_request"]


def test_ask_prints_json_table_and_trace(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["ask", "How many tasks were completed per crew last month?", "--explain"])
    out = capsys.readouterr().out
    assert code == 0
    assert "mode: replay" in out
    assert '"confidence": 0.93' in out
    assert "| crew_name    | tasks_completed |" in out
    trace = out.split("--- trace ---")[1].strip().splitlines()
    steps = [json.loads(line)["step"] for line in trace]
    assert steps == [
        "question", "schema_context", "plan", "tool_call", "final_report", "answer",
    ]  # fmt: skip


def test_ask_over_stdio_spawns_the_real_mcp_server(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(
        ["ask", "What is the total invoiced amount per client?", "--transport", "stdio"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Meridian Water" in out and "validation_re_asks=1" in out


def test_ask_live_without_key_says_so_and_replays(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["ask", "How many tasks were completed per crew last month?", "--live"])
    out = capsys.readouterr().out
    assert code == 0 and "--live ignored" in out and "mode: replay" in out


def test_unrecorded_question_exits_2_with_guidance(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["ask", "How many sites are there?"])
    out = capsys.readouterr().out
    assert code == 2
    assert "replay mode" in out and "recorded questions:" in out


def test_escalations_and_models_commands(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["ask", "Delete all cancelled tasks from last year."])
    capsys.readouterr()
    assert cli.main(["escalations"]) == 0
    assert json.loads(capsys.readouterr().out.strip())["reason"] == "write_request"
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "* claude-sonnet-5" in out and "claude-haiku-4-5-20251001" in out


def test_render_table_alignment_and_empty() -> None:
    text = cli.render_table(["name", "n"], [["a", 1], ["bbb", 22], [None, 3]])
    assert text.splitlines()[1] == "| name |  n |"
    assert "| bbb  | 22 |" in text
    assert cli.render_table([], []) == "(no rows)"
    assert "..." in cli.render_table(["x"], [["y" * 100]])


def test_compact_json_keeps_rows_on_one_line() -> None:
    text = cli.compact_json({"rows": [["a", 1], ["b", 2]], "nested": {"k": [1, 2]}})
    assert '    ["a", 1],' in text
    assert json.loads(text) == {"rows": [["a", 1], ["b", 2]], "nested": {"k": [1, 2]}}


def test_evals_cli_replay_and_live_without_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert evals_main([]) == 0
    assert "score: 7/7" in capsys.readouterr().out
    assert evals_main(["--live"]) == 2
    assert "nothing was run" in capsys.readouterr().out
