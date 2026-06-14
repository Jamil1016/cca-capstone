# cca-capstone

The build artifact for the **Claude Certified Architect — Foundations (CCA-F)** track.
Every Anthropic Academy course in Phase 0 of my roadmap adds one module here; a course
isn't "done" until it has produced a working, committed piece of this repo.

## Purpose

A **schema-aware reporting agent** (a DARA-style system): it answers natural-language
questions over a Supabase/Postgres warehouse by planning with Claude, calling **typed MCP
tools** for data access, returning **schema-validated JSON**, and escalating to a human
when confidence or policy requires it. It is intentionally small but exercises all five
CCA-F domains end to end.

## Architecture (textual diagram — 0a acceptance criterion)

```
            ┌────────────────────────────────────────────────────────┐
  user Q ──▶│  orchestrator (single-agent loop)                       │
            │   model ─▶ tool_use ─▶ tool_result ─▶ validate ─▶ answer │
            │     │            │                 │                     │
            │     │            ▼                 ▼                     │
            │     │     ┌────────────┐    ┌─────────────┐              │
            │     │     │ MCP server │    │ Pydantic     │ re-ask on   │
            │     │     │  typed     │    │ schemas      │ invalid     │
            │     │     │  tools ────┼──▶ │ (guardrails) │             │
            │     │     └─────┬──────┘    └─────────────┘              │
            │     │           ▼                                        │
            │     │     Supabase / Postgres (raw → staging → analytics)│
            │     ▼                                                    │
            │  subagents (isolated contexts) ◀─ context manager        │
            │     │  (token budget + summarization)                    │
            │     ▼                                                    │
            │  escalation policy ──▶ human-in-the-loop                 │
            └────────────────────────────────────────────────────────┘
   reliability layer (backoff, circuit breakers, prompt caching) wraps all tool calls
```

## Design Principles & Guardrails (0b acceptance criterion)

**Delegation vs discernment** — what the agent decides autonomously vs what it escalates:

| The agent MAY decide autonomously | The agent MUST escalate to a human |
|---|---|
| Which read-only tool to call for a question | Any write / mutating operation |
| Re-asking itself when output fails schema validation | Output still invalid after N re-asks |
| Summarizing context when the token budget is hit | A question outside the known schema/scope |
| Choosing the cost-appropriate model per task | Low-confidence answer on a high-stakes query |

**Guardrails:** all DB access is read-only and schema-scoped; every model output is
validated against a Pydantic schema before use; tool calls are wrapped in backoff +
circuit breakers; the context manager enforces a hard token budget.

## Build map — which course builds what

| Module | Course (Phase 0 item) |
|---|---|
| `README.md` (this) | 0a Claude 101 · 0b AI Fluency |
| `src/config/models.py`, `.env.example` | 0c Claude Platform 101 |
| `src/prompts/extraction.py`, `src/schemas/`, `src/agents/orchestrator.py` | 0d Building with the Claude API |
| `CLAUDE.md` | 0e Claude Code 101 |
| `.github/workflows/ci.yml` + a hook | 0f Claude Code in Action |
| `.claude/skills/` | 0g Introduction to Agent Skills |
| `src/mcp_server/` | 0h Introduction to MCP |
| `src/reliability/retries.py` (+ caching) | 0i MCP: Advanced Topics |
| `src/agents/subagents/`, `src/context/manager.py`, `src/agents/escalation.py` | 0j Introduction to Subagents |
| `infra/deploy/` (optional) | 0k Claude with Vertex AI |

Track progress on the dashboard (`/dashboard`): set the matching item to **In progress**,
do the build steps, meet the acceptance criterion, paste the commit/PR URL into the
item's **Artifact** field, then mark it **Done**.

## Getting started

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -e ".[dev]"
pytest                                                  # smoke test should pass
```
