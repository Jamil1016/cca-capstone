"""Record/replay layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.evals import live_available, make_llm
from src.llm.replay import (
    RecordingLLM,
    ReplayLLM,
    ReplayMiss,
    ScriptedLLM,
    request_key,
    text_response,
    tool_use_response,
)


def request(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model": "claude-sonnet-5",
        "max_tokens": 16000,
        "system": "You are DARA.",
        "messages": [{"role": "user", "content": "How many crews?"}],
        "tools": [{"name": "run_report_query", "description": "d", "input_schema": {}}],
        "tool_choice": {"type": "auto"},
    }
    base.update(overrides)
    return base


def test_key_is_stable_and_order_independent() -> None:
    a = request()
    b = dict(reversed(list(request().items())))
    assert request_key(a) == request_key(b)
    assert len(request_key(a)) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"system": "You are someone else."},
        {"messages": [{"role": "user", "content": "How many sites?"}]},
        {"tool_choice": {"type": "tool", "name": "final_report"}},
        {"tools": [{"name": "other_tool"}]},
    ],
)
def test_key_changes_with_anything_the_model_would_see(change: dict[str, Any]) -> None:
    assert request_key(request(**change)) != request_key(request())


def test_key_ignores_model_max_tokens_and_tool_schema_wording() -> None:
    assert request_key(request(model="claude-haiku-4-5-20251001", max_tokens=1)) == request_key(
        request()
    )
    reworded = [{"name": "run_report_query", "description": "different words"}]
    assert request_key(request(tools=reworded)) == request_key(request())


def test_record_then_replay_round_trip(tmp_path: Path) -> None:
    cassette = tmp_path / "c" / "demo.jsonl"
    first = tool_use_response(("run_report_query", {"sql": "SELECT 1 FROM tasks"}))
    second = text_response("done")
    recorder = RecordingLLM(ScriptedLLM([first, second]), cassette)
    follow_up = request(messages=[{"role": "user", "content": "and then?"}])
    assert recorder.create(request()) == first
    assert recorder.create(follow_up) == second
    assert len(cassette.read_text(encoding="utf-8").splitlines()) == 2

    replay = ReplayLLM([cassette])
    assert len(replay) == 2
    assert replay.create(follow_up) == second  # lookup is by content, not by order
    assert replay.create(request()) == first
    assert replay.hits == 2


def test_replayed_responses_are_copies(tmp_path: Path) -> None:
    cassette = tmp_path / "demo.jsonl"
    RecordingLLM(ScriptedLLM([text_response("hi")]), cassette).create(request())
    replay = ReplayLLM([cassette])
    replay.create(request())["content"].clear()
    assert replay.create(request())["content"] == [{"type": "text", "text": "hi"}]


def test_miss_raises_with_a_useful_message(tmp_path: Path) -> None:
    cassette = tmp_path / "empty.jsonl"
    cassette.write_text("", encoding="utf-8")
    with pytest.raises(ReplayMiss) as info:
        ReplayLLM([cassette]).create(request())
    message = str(info.value)
    assert "How many crews?" in message and "--live" in message


def test_recording_truncate_flag(tmp_path: Path) -> None:
    cassette = tmp_path / "demo.jsonl"
    RecordingLLM(ScriptedLLM([text_response("a")]), cassette).create(request())
    RecordingLLM(ScriptedLLM([text_response("b")]), cassette).create(request())
    assert len(cassette.read_text(encoding="utf-8").splitlines()) == 2  # appends by default
    RecordingLLM(ScriptedLLM([text_response("c")]), cassette, truncate=True).create(request())
    assert len(cassette.read_text(encoding="utf-8").splitlines()) == 1


def test_scripted_llm_raises_scripted_errors_and_detects_overrun() -> None:
    llm = ScriptedLLM([RuntimeError("boom"), text_response("ok")])
    with pytest.raises(RuntimeError, match="boom"):
        llm.create(request())
    assert llm.create(request())["content"][0]["text"] == "ok"
    with pytest.raises(AssertionError, match="ran out"):
        llm.create(request())
    assert len(llm.requests) == 3


def test_tool_use_ids_are_deterministic_and_distinct_within_a_response() -> None:
    a = tool_use_response(("x", {"q": 1}), ("x", {"q": 1}))
    b = tool_use_response(("x", {"q": 1}), ("x", {"q": 1}))
    assert a == b
    ids = [block["id"] for block in a["content"]]
    assert len(set(ids)) == 2 and all(i.startswith("toolu_") for i in ids)


def test_without_a_key_live_requests_fall_back_to_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert live_available() is False
    client, mode = make_llm(live=True)
    assert mode == "replay" and isinstance(client, ReplayLLM)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    client, mode = make_llm(live=False)  # a key alone is not enough; --live must be asked for
    assert mode == "replay"
    client, mode = make_llm(live=True)
    assert mode == "live" and type(client).__name__ == "AnthropicLLM"
