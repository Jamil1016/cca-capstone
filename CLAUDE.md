# CLAUDE.md — cca-capstone

> Starter project memory. **Course 0e (Claude Code 101)** is where you flesh this out to
> meet its acceptance criterion (build/test commands, conventions, context boundaries).

## What this is
A schema-aware reporting agent (DARA-style) and the build artifact for the CCA-F cert.
See `README.md` for architecture and the build map.

## Commands
- Install: `pip install -e ".[dev]"`
- Test: `pytest`
- Lint: `ruff check . && ruff format --check .`

## Conventions
- Python 3.11+, type hints everywhere, Pydantic for all model I/O.
- All DB access is read-only and schema-scoped.
- Every Claude output is validated against a schema before use.
- Secrets live in `.env` (never commit); see `.env.example`.

## Context boundaries
- `src/agents/` — orchestration; `src/mcp_server/` — data tools; `src/schemas/` — guardrails.
- Don't put business logic in prompts; keep prompts in `src/prompts/`.

<!-- TODO(0e): add path-scoped rules, expand conventions, set tighter context boundaries. -->
