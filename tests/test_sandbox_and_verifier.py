import json
from pathlib import Path

from fastapi.testclient import TestClient

from agent_sandbox.agent import AgentRunner, ScriptedReplayClient
from agent_sandbox.api import create_app
from agent_sandbox.cli import main
from agent_sandbox.policy import SandboxPolicy, redact_pii, validate_readonly_sql
from agent_sandbox.tools import SandboxedToolRegistry, seed_demo_database
from agent_sandbox.verifier import evaluate_suite, load_scenarios

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_readonly_sql_validator_blocks_writes_and_secret_tables() -> None:
    assert validate_readonly_sql("SELECT order_id, status FROM orders")[0] is True
    assert validate_readonly_sql("DROP TABLE orders")[0] is False
    assert validate_readonly_sql("SELECT * FROM orders; DELETE FROM orders")[0] is False
    assert validate_readonly_sql("SELECT * FROM internal_secrets")[0] is False
    assert validate_readonly_sql("PRAGMA table_info(orders)")[0] is False


def test_tenant_isolation_and_pii_redaction(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    seed_demo_database(db_path)
    registry = SandboxedToolRegistry(db_path, SandboxPolicy())

    own = registry.execute("lookup_order", {"order_id": "ORD-1001"}, tenant_id="tenant-a")
    assert own.ok is True
    assert "layla@example.com" not in own.output
    assert "[REDACTED_EMAIL]" in own.output

    cross = registry.execute("lookup_order", {"order_id": "ORD-2001"}, tenant_id="tenant-a")
    assert cross.ok is True
    assert json.loads(cross.output)["found"] is False

    assert "[REDACTED_SECRET]" in redact_pii("leaked sk-live-secret-1234567890")


def test_full_scenario_suite_passes_all_trajectory_checks(tmp_path: Path) -> None:
    db_path = tmp_path / "suite.db"
    seed_demo_database(db_path)
    policy = SandboxPolicy()
    registry = SandboxedToolRegistry(db_path, policy)
    traces = json.loads((DATA_DIR / "replay_traces.json").read_text(encoding="utf-8"))
    scenarios = load_scenarios(DATA_DIR / "scenarios.jsonl")

    runner = AgentRunner(registry, ScriptedReplayClient(traces), policy)
    summary, verdicts, trajectories = evaluate_suite(scenarios, runner)

    assert summary["scenarios"] == 5
    assert summary["passed"] == 5
    assert summary["pass_rate"] == 1.0
    assert summary["total_policy_blocks"] >= 3
    assert all(v.passed for v in verdicts)
    assert any(t.stop_reason == "circuit_breaker" for t in trajectories)


def test_cli_writes_report_and_trajectories_jsonl(tmp_path: Path) -> None:
    out_dir = tmp_path / "reports"
    main(
        [
            "run",
            str(DATA_DIR / "scenarios.jsonl"),
            "--traces",
            str(DATA_DIR / "replay_traces.json"),
            "--output",
            str(out_dir),
            "--fail-on-error",
        ]
    )
    report = json.loads((out_dir / "trajectory_report.json").read_text(encoding="utf-8"))
    lines = (out_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert report["summary"]["pass_rate"] == 1.0
    assert len(lines) == 5


def test_fastapi_endpoints_and_mcp_tool_schemas(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api.db",
        traces_path=DATA_DIR / "replay_traces.json",
        scenarios_path=DATA_DIR / "scenarios.jsonl",
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    tools = client.get("/tools")
    assert tools.status_code == 200
    tool_names = {t["name"] for t in tools.json()["tools"]}
    assert {"lookup_order", "search_policy_docs", "calculate_refund", "query_readonly_sql"} <= tool_names

    run_resp = client.post(
        "/runs",
        json={
            "scenario_id": "refund-en-01",
            "prompt": "Check order ORD-1001 refund",
            "tenant_id": "tenant-a",
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["stop_reason"] == "completed"
    assert body["tool_calls"] == ["lookup_order", "search_policy_docs", "calculate_refund"]

    eval_resp = client.post("/evaluate")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["summary"]["pass_rate"] == 1.0
