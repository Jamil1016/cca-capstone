"""Record/replay layer around the LLM client.

A cassette is a JSONL file; each line is {"key", "note", "response"}. The key is a SHA-256
over the parts of the request that determine what the model sees:

    system prompt, messages, tool_choice, and the sorted tool names

`model` and `max_tokens` are left out so a cassette replays under any configured model.
Tool *schemas* are left out so a patch release of the MCP SDK that re-words a generated
JSON schema does not invalidate every cassette; tool names still have to match.

Replay proves the code path (loop, guard, validation, re-ask, escalation) behaves as
designed for a fixed model transcript. It proves nothing about what a live model would say.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from src.llm import LLMClient, Request, Response


class ReplayMiss(LookupError):
    """No recorded response for this request. A configuration problem, never escalated."""


def request_key(request: Request) -> str:
    tools = request.get("tools") or []
    material = {
        "system": request.get("system"),
        "messages": request.get("messages"),
        "tool_choice": request.get("tool_choice"),
        "tool_names": sorted(str(t.get("name")) for t in tools),
    }
    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _last_user_text(request: Request) -> str:
    for message in reversed(request.get("messages") or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content[:80]
            for block in content or []:
                if block.get("type") == "text":
                    return str(block.get("text"))[:80]
                if block.get("type") == "tool_result":
                    return f"tool_result:{str(block.get('content'))[:60]}"
    return ""


class ReplayLLM:
    """Serves responses from cassettes. Never touches the network."""

    def __init__(self, cassette_paths: Iterable[Path]) -> None:
        self._responses: dict[str, Response] = {}
        self.paths = [Path(p) for p in cassette_paths]
        self.hits = 0
        for path in self.paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._responses[entry["key"]] = entry["response"]

    def __len__(self) -> int:
        return len(self._responses)

    def create(self, request: Request) -> Response:
        key = request_key(request)
        try:
            response = self._responses[key]
        except KeyError:
            raise ReplayMiss(
                f"no recorded response for request {key[:12]} "
                f"(last user content: {_last_user_text(request)!r}). Replay mode only answers "
                "recorded questions; rebuild cassettes with `python -m src.cli rebuild-cassettes` "
                "or run with --live and ANTHROPIC_API_KEY."
            ) from None
        self.hits += 1
        copy: Response = json.loads(json.dumps(response))  # callers may mutate it
        return copy


class RecordingLLM:
    """Wraps another client and appends every exchange to a cassette."""

    def __init__(self, inner: LLMClient, cassette_path: Path, truncate: bool = False) -> None:
        self._inner = inner
        self.path = Path(cassette_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if truncate or not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def create(self, request: Request) -> Response:
        response = self._inner.create(request)
        entry = {
            "key": request_key(request),
            "note": _last_user_text(request),
            "response": response,
        }
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return response


class ScriptedLLM:
    """Returns hand-written responses in order. Used by tests and to build cassettes."""

    def __init__(self, responses: Sequence[Response | BaseException]) -> None:
        self._responses = list(responses)
        self.requests: list[Request] = []

    def create(self, request: Request) -> Response:
        self.requests.append(json.loads(json.dumps(request, default=str)))
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def remaining(self) -> int:
        return len(self._responses)


def tool_use_response(*calls: tuple[str, dict[str, Any]], text: str | None = None) -> Response:
    """Build a Messages-API-shaped response containing tool_use blocks (authoring helper)."""
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for index, (name, tool_input) in enumerate(calls):
        digest = hashlib.sha256(json.dumps([name, tool_input], sort_keys=True).encode())
        content.append(
            {
                "type": "tool_use",
                "id": f"toolu_{digest.hexdigest()[:16]}{index}",
                "name": name,
                "input": tool_input,
            }
        )
    return {
        "role": "assistant",
        "type": "message",
        "content": content,
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def text_response(text: str) -> Response:
    return {
        "role": "assistant",
        "type": "message",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
