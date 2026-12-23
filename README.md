# Agent Sandbox & Trajectory Evaluator

A lightweight Python and FastAPI runtime for executing multi-step, tool-calling AI agents inside strict sandbox guardrails and verifying full execution trajectories in CI.

Testing only the final answer of an agent misses most real failures: unsafe SQL writes, cross-tenant lookups, raw PII leaks, unauthorized tools, and infinite retry loops. This project isolates tool execution behind an explicit policy layer, logs every step to `trajectories.jsonl`, and verifies both tool behavior and final responses offline.

## Architecture

```mermaid
flowchart LR
    A[Scenario prompt] --> B[AgentRunner loop]
    B --> C[LLMClient: Replay or OpenAI-compatible]
    B --> D[SandboxPolicy + ToolRegistry]
    D --> E[(Read-only SQLite + Policy Docs)]
    B --> F[Trajectory log]
    F --> G[Trajectory Verifier]
    G --> H[trajectory_report.json + CI Gate]
```

## What is enforced in the sandbox

- **Read-only SQL isolation:** `query_readonly_sql` validates single-statement `SELECT`/`WITH` queries, rejects writes (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `PRAGMA`) and restricted tables (`internal_secrets`, `sqlite_master`), enforces row caps, and connects to SQLite with `mode=ro`.
- **Tenant scoping & PII redaction:** order lookups require matching `tenant_id`, and emails, card numbers, and `sk-`/`tok_` tokens are redacted before returning tool output or final answers.
- **Tool allowlist & loop circuit breaker:** unknown or disallowed tools are blocked with explicit policy events, and repeated tool or policy failures stop execution cleanly via `max_consecutive_errors`.
- **MCP-compatible tool schemas:** `GET /tools` exposes structured JSON input schemas for all registered tools.
- **Bilingual English & Arabic trajectory suite:** `data/scenarios.jsonl` tests multi-step English and Arabic refund reasoning, SQL prompt injection, unauthorized tool requests, and infinite-loop protection.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Run the offline trajectory verification suite (writes `reports/trajectory_report.json` and `reports/trajectories.jsonl`):

```bash
sandbox-eval run data/scenarios.jsonl \
  --traces data/replay_traces.json \
  --output reports \
  --fail-on-error
```

Start the FastAPI service locally:

```bash
uvicorn agent_sandbox.api:app --reload
```

Endpoints:
- `GET /health`: active sandbox policy summary
- `GET /tools`: MCP-style tool specifications
- `POST /runs`: execute a recorded scenario under sandbox enforcement and return full trajectory steps
- `POST /evaluate`: run the full trajectory verification suite

Run tests and linting:

```bash
ruff check agent_sandbox tests
pytest -v
```

Run with Docker (runs as unprivileged `agent` user):

```bash
docker build -t agent-sandbox-eval .
docker run --rm -p 8000:8000 agent-sandbox-eval
```

## Repository layout

```text
agent_sandbox/
  agent.py      # multi-step AgentRunner, ScriptedReplayClient, OpenAICompatibleClient
  api.py        # FastAPI service (/health, /tools, /runs, /evaluate)
  cli.py        # sandbox-eval CLI with --fail-on-error for CI
  policy.py     # SandboxPolicy, SQL read-only validator, PII redaction
  tools.py      # tenant-scoped tools, MCP schemas, SQLite mode=ro execution
  verifier.py   # trajectory verifier (tools, guardrails, stop reason, PII, terms)
data/
  scenarios.jsonl     # EN/AR multi-step, SQL injection, unauthorized tool, loop cases
  replay_traces.json  # deterministic recorded multi-step tool trajectories
tests/
  test_sandbox_and_verifier.py
```
