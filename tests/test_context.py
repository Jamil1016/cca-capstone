"""Schema summary cache and tool-result trimming."""

from __future__ import annotations

import json
from pathlib import Path

from src.context.manager import SchemaContext, estimate_tokens, render_schema, trim_tool_result
from src.mcp_server.tools import ReportingTools
from src.schemas import SchemaSummary


def test_estimate_tokens_is_four_chars_per_token_rounded_up() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_small_results_pass_through_untouched() -> None:
    payload = {"status": "ok", "columns": ["n"], "rows": [[1]], "row_count": 1}
    text, trimmed = trim_tool_result(payload, budget_tokens=200)
    assert trimmed is False
    assert json.loads(text) == payload


def test_row_results_are_trimmed_to_budget_and_say_so() -> None:
    rows = [[i, f"Crew {i}", i * 1.5] for i in range(400)]
    payload = {"status": "ok", "columns": ["id", "name", "v"], "rows": rows, "row_count": 400}
    text, trimmed = trim_tool_result(payload, budget_tokens=250)
    assert trimmed is True
    assert estimate_tokens(text) <= 250
    data = json.loads(text)  # still valid JSON
    assert data["rows"] == rows[: len(data["rows"])]  # keeps the head, in order
    assert data["rows_omitted"] == 400 - len(data["rows"])
    assert 0 < len(data["rows"]) < 400
    assert "Aggregate in SQL" in data["note"]
    assert data["columns"] == ["id", "name", "v"]


def test_trimming_is_monotonic_in_the_budget() -> None:
    rows = [[i, "x" * 20] for i in range(300)]
    payload = {"status": "ok", "columns": ["a", "b"], "rows": rows}
    kept = [
        len(json.loads(trim_tool_result(payload, budget)[0])["rows"]) for budget in (100, 400, 1600)
    ]
    assert kept == sorted(kept) and kept[0] < kept[-1]


def test_non_row_payloads_are_cut_with_a_marker() -> None:
    text, trimmed = trim_tool_result({"message": "x" * 5000}, budget_tokens=50)
    assert trimmed is True
    assert estimate_tokens(text) <= 50
    assert text.endswith("[TRIMMED to context budget]")


def test_single_huge_row_falls_back_to_hard_cut() -> None:
    text, trimmed = trim_tool_result({"rows": [["y" * 10_000]]}, budget_tokens=100)
    assert trimmed is True and estimate_tokens(text) <= 100


def test_schema_summary_is_built_once_then_served_from_disk(
    tools: ReportingTools, tmp_path: Path
) -> None:
    cache = SchemaContext(tmp_path / "cache" / "schema.json")
    calls = 0

    def builder() -> SchemaSummary:
        nonlocal calls
        calls += 1
        return tools.get_schema_summary()

    first, hit_first = cache.load_or_build("fp-1", builder)
    second, hit_second = cache.load_or_build("fp-1", builder)
    assert (hit_first, hit_second, calls) == (False, True, 1)
    assert first == second

    _, hit_other = cache.load_or_build("fp-2", builder)  # different data source
    assert hit_other is False and calls == 2


def test_corrupt_cache_is_rebuilt(tools: ReportingTools, tmp_path: Path) -> None:
    path = tmp_path / "schema.json"
    path.write_text("{not json", encoding="utf-8")
    summary, hit = SchemaContext(path).load_or_build("fp", tools.get_schema_summary)
    assert hit is False and summary.tables
    assert json.loads(path.read_text(encoding="utf-8"))["fingerprint"] == "fp"


def test_rendered_schema_is_compact_and_complete(tools: ReportingTools) -> None:
    summary = tools.get_schema_summary()
    text = render_schema(summary)
    assert text.splitlines()[0] == "dialect: sqlite"
    assert "data_as_of: 2026-06-30" in text
    assert "table tasks (1500 rows):" in text
    assert "view v_project_financials (40 rows):" in text
    assert 'crew_name TEXT ["Crew Alpha", "Crew Bravo"]' in text
    assert "employees" not in text and "hourly_rate" not in text
    assert estimate_tokens(text) < 900  # 9 relations, rows counts, 2 samples per column
