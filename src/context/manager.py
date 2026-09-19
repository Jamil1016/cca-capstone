"""Schema-aware context management.

Two jobs:
  1. Build a compact schema summary (tables, columns, row counts, two sample values per
     column), cache it on disk, and render it as a few hundred tokens of prompt text.
  2. Trim tool results to a token budget before they are sent back to the model, in a way
     that tells the model what was dropped.

Token counts are estimated at 4 characters per token. That is deliberately crude: the
budget is a guard against a 500-row result flooding the context, not a billing figure.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.schemas import SchemaSummary

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


class SchemaContext:
    """Disk-cached schema summary keyed by a fingerprint of the data source."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path

    def load_or_build(
        self, fingerprint: str, builder: Callable[[], SchemaSummary]
    ) -> tuple[SchemaSummary, bool]:
        """Return (summary, cache_hit)."""
        cached = self._read(fingerprint)
        if cached is not None:
            return cached, True
        summary = builder()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fingerprint": fingerprint, "summary": summary.model_dump(mode="json")}
        self.cache_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return summary, False

    def _read(self, fingerprint: str) -> SchemaSummary | None:
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") != fingerprint:
                return None
            return SchemaSummary.model_validate(payload["summary"])
        except (OSError, ValueError, KeyError, ValidationError):
            return None


def render_schema(summary: SchemaSummary) -> str:
    """Compact prompt text: one line per relation, `column TYPE [sample, sample]`."""
    lines = [f"dialect: {summary.dialect}", f"data_as_of: {summary.data_as_of}"]
    for table in summary.tables:
        cols = "; ".join(
            f"{c.name} {c.type} {json.dumps(c.sample_values, default=str)}" for c in table.columns
        )
        lines.append(f"{table.kind} {table.name} ({table.row_count} rows): {cols}")
    return "\n".join(lines)


def trim_tool_result(payload: dict[str, Any], budget_tokens: int) -> tuple[str, bool]:
    """Serialise a tool result within `budget_tokens`. Returns (json_text, was_trimmed).

    Row-shaped results lose rows from the end and gain `rows_omitted` plus a note, so the
    model knows the data is partial. Anything else is cut with an explicit marker.
    """
    text = json.dumps(payload, default=str, separators=(",", ":"))
    if estimate_tokens(text) <= budget_tokens:
        return text, False

    rows = payload.get("rows")
    if isinstance(rows, list) and rows:
        kept = list(rows)
        trimmed = dict(payload)
        while kept:
            kept = kept[: len(kept) // 2] if len(kept) > 8 else kept[:-1]
            trimmed["rows"] = kept
            trimmed["rows_omitted"] = len(rows) - len(kept)
            trimmed["note"] = (
                f"result trimmed to fit the context budget: showing {len(kept)} of "
                f"{len(rows)} rows. Aggregate in SQL instead of reading raw rows."
            )
            text = json.dumps(trimmed, default=str, separators=(",", ":"))
            if estimate_tokens(text) <= budget_tokens:
                return text, True

    limit = max(0, budget_tokens * CHARS_PER_TOKEN - 40)
    return text[:limit] + '..."[TRIMMED to context budget]', True
