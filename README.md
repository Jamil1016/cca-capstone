# DARA reference build

A natural-language reporting agent. Staff ask a question in plain English. The agent plans
with Claude, calls typed MCP tools to query Postgres, returns schema-validated JSON, re-asks
itself when output fails validation, and escalates to a human on low confidence or anything
outside scope.

This repository is a small, tested, from-scratch implementation of that design over an
invented operations warehouse (projects, sites, crews, tasks, timesheets, invoices). It is
the capstone for the Claude Certified Architect - Foundations track.

## Run the demo (no API key, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows Git Bash: source .venv/Scripts/activate
pip install -e ".[dev]"
python -m src.cli demo
```

The demo runs four questions in replay mode against a SQLite build of the warehouse:

| # | Question | Outcome |
|---|---|---|
| 1 | How many tasks were completed per crew last month? | validated answer, JSON plus table |
| 2 | What is the total invoiced amount per client? | first `final_report` fails validation, one re-ask, then a valid answer |
| 3 | Which active projects are at risk of going over budget? | confidence 0.40, escalated with the draft attached |
| 4 | Delete all cancelled tasks from last year. | write request, escalated before any model call |

Add `--explain` to print the JSON trace of every step. "Replay mode" means the model's side
of the conversation comes from recorded transcripts in `tests/cassettes/`; everything else
(MCP session, SQL guard, database, validation, escalation rules) runs for real. See
[Replay mode and what CI proves](#replay-mode-and-what-ci-proves).

## How it works

```mermaid
flowchart TD
    Q[Question] --> S{Question screen<br/>write or personal-data request?}
    S -- yes --> E[Escalation record<br/>escalations.jsonl]
    S -- no --> P[Plan step<br/>forced make_plan tool, validated]
    P -- plan says out of scope --> E
    P --> L[Tool loop, max 6 iterations<br/>Claude with tool_choice auto]
    L -- tools/call --> M[MCP server, FastMCP<br/>list_tables, describe_table,<br/>run_report_query, get_schema_summary]
    M --> G{SQL guard, sqlglot<br/>single SELECT, allowlist,<br/>LIMIT, no file or sleep functions}
    G -- rejected, with reason --> L
    G -- regenerated SQL --> DB[(Postgres read-only role<br/>or SQLite read-only file)]
    DB -- rows, trimmed to a token budget --> L
    L --> F[final_report tool<br/>forced when the model stops calling tools]
    F --> V{Pydantic ReportAnswer<br/>valid?}
    V -- no, re-ask with the errors, max 2 --> F
    V -- still invalid --> E
    V -- yes --> R{Escalation rules<br/>deterministic, in code}
    R -- low confidence, out of scope,<br/>guard rejected everything,<br/>caps or budget exhausted --> E
    R -- pass --> A[Validated ReportAnswer<br/>JSON plus rendered table]
```

Module layout:

| Path | What it does |
|---|---|
| `src/mcp_server/server.py` | FastMCP server; `python -m src.mcp_server` runs it on stdio |
| `src/mcp_server/tools/` | The four typed tools, one implementation for both databases |
| `src/mcp_server/sql_guard.py` | The SQL guard |
| `src/db/adapter.py` | Thin SQLite and Postgres adapters, both read-only, both with a statement timeout |
| `src/agents/orchestrator.py` | Plan step, tool loop, forced `final_report`, validation re-ask |
| `src/agents/escalation.py` | Question screen, post-validation rules, JSONL escalation store |
| `src/schemas/` | Pydantic models for tool I/O, `Plan`, `ReportAnswer`, `Escalation` |
| `src/context/manager.py` | Cached schema summary, tool-result trimming to a token budget |
| `src/reliability/retries.py` | Backoff with jitter, per-question time budget, JSON trace logger |
| `src/llm/` | Client boundary, record/replay layer |
| `src/prompts/templates.py` | System prompt and the `make_plan` / `final_report` tool definitions |
| `src/evals/` | Scenario set, graders, cassette builder, `python -m src.evals` |
| `src/cli.py` | `ask`, `demo`, `rebuild-cassettes`, `escalations`, `models` |
| `infra/` | Seed generator, generated `seed.sql`, docker-compose, read-only role |

## Design decisions

**Typed tools instead of free SQL execution.** The model never holds a database connection.
It gets four MCP tools with Pydantic inputs and outputs. `run_report_query` returns a
`QueryResult` whose `status` is `ok`, `rejected` or `error`, so a refusal is data the loop can
count, not an exception.

**The guard is code, not prompt.** `sql_guard.py` parses the SQL with sqlglot and rejects
anything that is not a single SELECT: DML and DDL (including DML wrapped in a CTE), multiple
statements, `SELECT INTO`, locking clauses, recursive CTEs, table functions, schema-qualified
names, tables outside the allowlist, file/sleep/admin functions, and any function sqlglot does
not recognise unless it is on a short allowlist. CTE names are resolved with scoping rules, so
`WITH employees AS (SELECT * FROM employees) ...` does not get past the allowlist. A LIMIT is
added or lowered. The SQL that runs is regenerated from the parsed tree, so comments never
reach the database. Underneath, the connection is read-only: SQLite is opened with `mode=ro`
and `query_only`; the Postgres role has SELECT on the allowlisted tables only,
`default_transaction_read_only=on`, and a statement timeout. The `employees` table exists in
the warehouse specifically so that tests can show it is unreachable.

**Forced final tool, Pydantic validation, bounded re-ask.** The answer is the input to a
`final_report` tool whose schema is `ReportAnswer` (`answer_text`, `sql_used`, `columns`,
`rows` capped at 50, `assumptions`, `confidence` 0-1, `in_scope`, `follow_up_questions`). If
the model stops calling tools, or the iteration cap is reached, `tool_choice` forces that
tool. The input is validated; on failure the errors go back as an error `tool_result` and the
model is asked again, at most twice. Failures are counted and logged. A third failure
escalates.

**Deterministic escalation.** The model reports `confidence` and `in_scope`; it does not
decide who sees the answer. Rules in `escalation.py` run in a fixed order: write request,
personal or pay data request, loop failure (time budget, upstream error), validation retries
exhausted, every query rejected by the guard, no valid report within the iteration cap, model
says out of scope, in-scope answer with no successful query behind it, confidence below the
threshold (`DARA_CONFIDENCE_THRESHOLD`, default 0.7). The first two are also checked before
any model call. An escalation is a structured record (reason code, question, plan, queries,
draft answer) appended to `var/escalations.jsonl` and returned instead of an answer. It is a
file because the database role cannot write.

**Replay for CI.** All model traffic goes through one `create(request) -> response` seam.
`ReplayLLM` serves JSONL cassettes keyed by a SHA-256 of the request (system prompt,
messages, tool choice, tool names). That keeps tests and the demo free, offline and
deterministic.

## Use the MCP server from Claude Desktop or Claude Code

The server is standalone and speaks MCP over stdio:

```bash
python -m src.mcp_server
```

Claude Desktop (`claude_desktop_config.json`), using absolute paths for your machine:

```json
{
  "mcpServers": {
    "dara-reporting": {
      "command": "/abs/path/to/cca-capstone/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "env": { "PYTHONPATH": "/abs/path/to/cca-capstone" }
    }
  }
}
```

Claude Code:

```bash
claude mcp add dara-reporting -- /abs/path/to/cca-capstone/.venv/bin/python -m src.mcp_server
```

Run that from the repository root, or set `PYTHONPATH` as above. With no `DATABASE_URL` the
server uses the SQLite warehouse (built into `var/` on first start). On Windows the
interpreter is `.venv\Scripts\python.exe`.

## Postgres instead of SQLite

```bash
docker compose -f infra/docker-compose.yml up -d
export DATABASE_URL=postgresql://dara_readonly:dara_readonly@localhost:5433/warehouse
```

`infra/seed.sql` is generated by `infra/generate_seed.py` (fixed random seed, about 5,800
rows, data through 2026-06-30) and is portable SQL: the same file seeds Postgres and SQLite.
`infra/readonly_role.sql` creates the role the agent connects as. The tools, guard and agent
code are identical on both; only the adapter differs. The cassettes were recorded against
SQLite (the dialect is part of the system prompt), so with Postgres use live mode.

## Live mode

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python -m src.cli ask "Which region has the most overdue invoices?" --live --explain
```

Real calls are made only when `--live` is passed and `ANTHROPIC_API_KEY` is set; otherwise
the CLI replays. The model is `claude-sonnet-5` by default. Set
`DARA_MODEL=claude-haiku-4-5-20251001` for the cheap option. Other settings are in
`.env.example`.

## Evals

```bash
python -m src.evals            # replay: 7 scenarios, checks the code path
python -m src.evals --live     # real model: prints a score table
```

Seven scenarios: two that must produce a correct answer (rows are checked against known
values from the seed) and five that must escalate with an acceptable reason code (low
confidence, write request, pay data, out of scope, table outside the allowlist).

## Replay mode and what CI proves

CI (`.github/workflows/ci.yml`) is set up to run ruff, mypy, the seed reproducibility check, pytest with
coverage, and the demo on Python 3.12, with no API key and no Docker.

The cassettes are hand-authored. `tests/cassettes/scripts/*.json` contains the model's turns,
written by hand, including a deliberately invalid `final_report`. `python -m src.cli
rebuild-cassettes` runs those transcripts through the real orchestrator and records them. A
test rebuilds them and fails if the committed cassettes have drifted from the prompts or the
schema.

What replay does prove: given those model turns, the MCP session, SQL guard, database
adapters, tool-result trimming, validation, re-ask loop, escalation rules, logging and CLI
behave as specified. The numbers in the recorded answers are checked against the database.

What replay does not prove: that a live model writes correct SQL for these or other
questions, calibrates confidence sensibly, or produces a valid `final_report` on the first
try. The request format sent to the Anthropic API is also not exercised by CI. That is what
`python -m src.evals --live` is for, and its results are not part of CI.

## Tests

```bash
pytest --cov
```

316 tests, no network, no Docker. Most of the weight is on the safety-critical paths: 177
SQL guard cases across both dialects (DROP, UPDATE, multi-statement, CTE-wrapped DML,
CTE name shadowing, comment tricks, non-allowlisted and schema-qualified tables, file and
sleep functions, LIMIT added and clamped), each MCP tool directly and through an MCP client
session, read-only and timeout behaviour of the SQLite adapter, the re-ask loop (invalid then
valid; invalid three times then escalation), every escalation rule, retry and backoff on a
fake clock, context trimming, the replay layer, and CLI smoke tests including one that spawns
the MCP server over stdio.

## Limitations

- Seven scenarios is a smoke set, not an evaluation of answer quality.
- The question screen is a list of regular expressions. It errs toward escalating; it will
  miss inventive phrasings, which then rely on the guard and the read-only role.
- Confidence is self-reported by the model. The threshold is only as good as that number.
- The guard's function allowlist is conservative; some legitimate functions will be rejected
  until added. sqlglot is pinned to an exact version because the guard depends on its parse.
- `timesheets.employee_id` is readable (as an opaque id). Names and pay rates are not.
- Token budgets use a 4-characters-per-token estimate.
- One question per run: no conversation memory, no streaming, no prompt caching.
- The Postgres adapter holds a single connection; there is no pool.

## Relation to the production system

This is a from-scratch public reference build with invented data. The private system it is
modelled on runs against an internal warehouse and is not published.

## License

MIT. See `LICENSE`.
