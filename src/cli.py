"""Command line interface.

  python -m src.cli ask "How many tasks were completed per crew last month?" [--explain] [--live]
  python -m src.cli demo [--explain]
  python -m src.cli rebuild-cassettes
  python -m src.cli escalations
  python -m src.cli models

Without `--live` (or without ANTHROPIC_API_KEY) every model call is served from the
cassettes in tests/cassettes/, so only the recorded questions can be asked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from typing import Any

from dotenv import load_dotenv

from src.agents.escalation import EscalationStore
from src.agents.orchestrator import Orchestrator
from src.config.models import MODEL_TABLE, load_settings
from src.evals import SCENARIOS, live_available, make_llm, rebuild_cassettes
from src.llm.replay import ReplayMiss
from src.reliability.retries import TraceLogger
from src.schemas import AgentResult


def render_table(columns: list[str], rows: list[list[Any]], max_width: int = 40) -> str:
    if not columns:
        return "(no rows)"
    cells = [[str(c) for c in columns]] + [
        ["" if v is None else str(v) for v in row] for row in rows
    ]
    cells = [[c if len(c) <= max_width else c[: max_width - 3] + "..." for c in r] for r in cells]
    widths = [max(len(r[i]) for r in cells) for i in range(len(columns))]
    numeric = [
        all(isinstance(row[i], (int, float)) for row in rows) and bool(rows)
        for i in range(len(columns))
    ]

    def fmt(row: list[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if numeric[i] else cell.ljust(widths[i])
            for i, cell in enumerate(row)
        ]
        return "| " + " | ".join(parts) + " |"

    rule = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    return "\n".join([rule, fmt(cells[0]), rule, *(fmt(r) for r in cells[1:]), rule])


_INNER_ARRAY = re.compile(r"\[\s*\n\s*([^\[\]{}]*?)\s*\n\s*\]")


def compact_json(data: dict[str, Any]) -> str:
    """Indented JSON with innermost arrays (table rows, column lists) kept on one line."""
    text = json.dumps(data, indent=2, default=str)
    return _INNER_ARRAY.sub(lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", text)


def render_result(result: AgentResult) -> str:
    out: list[str] = []
    if result.answer is not None:
        out.append(compact_json(result.answer.model_dump(mode="json")))
        out.append("")
        out.append(render_table(result.answer.columns, result.answer.rows))
        out.append(result.answer.answer_text)
    elif result.escalation is not None:
        out.append(compact_json(result.escalation.model_dump(mode="json")))
        out.append("")
        out.append(
            f"ESCALATED to a human: {result.escalation.reason.value} - {result.escalation.detail}"
        )
    stats = result.stats
    out.append(
        f"[trace {result.trace_id}] iterations={stats.iterations} tool_calls={stats.tool_calls} "
        f"queries_ok={stats.queries_ok} queries_rejected={stats.queries_rejected} "
        f"validation_re_asks={stats.validation_retries} api_retries={stats.api_retries}"
    )
    return "\n".join(out)


def render_trace(log: TraceLogger) -> str:
    return "\n".join(json.dumps(event, default=str) for event in log.events)


async def _ask(question: str, live: bool, explain: bool, transport: str) -> int:
    llm, mode = make_llm(live)
    if live and mode != "live":
        print("note: --live ignored because ANTHROPIC_API_KEY is not set; using replay.")
    log = TraceLogger()
    try:
        result = await Orchestrator(llm, load_settings()).ask(
            question, transport=transport, log=log
        )
    except ReplayMiss as miss:
        print(f"replay mode: {miss}")
        print("recorded questions:")
        for item in SCENARIOS:
            print(f"  - {item.question}")
        return 2
    print(f"mode: {mode}")
    print(render_result(result))
    if explain:
        print("\n--- trace ---")
        print(render_trace(log))
    return 0


async def _demo(explain: bool) -> int:
    llm, mode = make_llm(live=False)
    orchestrator = Orchestrator(llm, load_settings())
    print(f"DARA demo - {mode} mode, SQLite warehouse, no API key needed\n")
    for number, item in enumerate((s for s in SCENARIOS if s.in_demo), 1):
        log = TraceLogger()
        print("=" * 78)
        print(f"[{number}] {item.description}")
        print(f"Q: {item.question}")
        print("=" * 78)
        result = await orchestrator.ask(item.question, log=log)
        print(render_result(result))
        if explain:
            print("\n--- trace ---")
            print(render_trace(log))
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--live", action="store_true", help="call the real model (needs a key)")
    ask.add_argument("--explain", action="store_true", help="print the JSON trace")
    ask.add_argument(
        "--transport",
        choices=["memory", "stdio"],
        default="memory",
        help="how to reach the MCP server (stdio spawns `python -m src.mcp_server`)",
    )
    demo = sub.add_parser("demo", help="run four canned questions in replay mode")
    demo.add_argument("--explain", action="store_true")
    sub.add_parser("rebuild-cassettes", help="regenerate tests/cassettes/*.jsonl from scripts/")
    sub.add_parser("escalations", help="print the escalation log")
    sub.add_parser("models", help="show the model options")
    args = parser.parse_args(argv)

    if args.command == "ask":
        return asyncio.run(_ask(args.question, args.live, args.explain, args.transport))
    if args.command == "demo":
        return asyncio.run(_demo(args.explain))
    if args.command == "rebuild-cassettes":
        for name, count in asyncio.run(rebuild_cassettes()):
            print(f"rebuilt {name}.jsonl ({count} responses)")
        return 0
    if args.command == "escalations":
        for record in EscalationStore(load_settings().escalations_path).read_all():
            print(record.model_dump_json())
        return 0
    settings = load_settings()
    for model, note in MODEL_TABLE.items():
        marker = "*" if model == settings.model else " "
        print(f"{marker} {model}: {note}")
    print(f"live mode available: {live_available()}  (set DARA_MODEL to switch)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
