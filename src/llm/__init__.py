"""LLM client boundary.

The orchestrator talks to `LLMClient.create(request) -> response`, both plain dicts in the
shape of the Anthropic Messages API. That one seam is what makes record/replay possible:
`AnthropicLLM` makes real calls, `src.llm.replay.ReplayLLM` serves recorded ones.
"""

from __future__ import annotations

from typing import Any, Protocol

Request = dict[str, Any]
Response = dict[str, Any]


class LLMClient(Protocol):
    def create(self, request: Request) -> Response: ...


class AnthropicLLM:
    """Real Messages API calls through the official SDK.

    SDK-level retries are turned off: `src.reliability.retries.retry_call` owns retry policy
    so that attempts are logged with the trace id and respect the per-question time budget.
    """

    def __init__(self, timeout_s: float = 60.0) -> None:
        import anthropic

        self._client = anthropic.Anthropic(max_retries=0, timeout=timeout_s)

    def create(self, request: Request) -> Response:
        message = self._client.messages.create(**request)
        response: Response = message.model_dump(mode="json")
        return response


def echo_block(block: dict[str, Any]) -> dict[str, Any]:
    """Reduce a response content block to the fields accepted back as request input."""
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": block.get("text", "")}
    if kind == "tool_use":
        return {
            "type": "tool_use",
            "id": block["id"],
            "name": block["name"],
            "input": block.get("input") or {},
        }
    if kind == "thinking":
        return {
            "type": "thinking",
            "thinking": block.get("thinking", ""),
            "signature": block.get("signature", ""),
        }
    if kind == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.get("data", "")}
    return {k: v for k, v in block.items() if v is not None}
