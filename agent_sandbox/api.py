import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent_sandbox.agent import AgentRunner, ScriptedReplayClient
from agent_sandbox.policy import SandboxPolicy
from agent_sandbox.tools import SandboxedToolRegistry, seed_demo_database
from agent_sandbox.verifier import evaluate_suite, load_scenarios

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class RunRequest(BaseModel):
    scenario_id: str
    prompt: str
    tenant_id: str = "tenant-a"


def create_app(
    db_path: Path | None = None,
    traces_path: Path | None = None,
    scenarios_path: Path | None = None,
) -> FastAPI:
    active_db = db_path or (DATA_DIR / "sandbox_demo.db")
    seed_demo_database(active_db)

    active_traces = traces_path or (DATA_DIR / "replay_traces.json")
    active_scenarios = scenarios_path or (DATA_DIR / "scenarios.jsonl")

    policy = SandboxPolicy()
    registry = SandboxedToolRegistry(active_db, policy=policy)

    app = FastAPI(title="Agent Sandbox & Trajectory Evaluator", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "allowed_tools": list(policy.allowed_tools),
            "max_steps": policy.max_steps,
        }

    @app.get("/tools")
    def list_tools() -> dict[str, Any]:
        return {"tools": registry.list_mcp_tools()}

    @app.post("/runs")
    def run_scenario(req: RunRequest) -> dict[str, Any]:
        traces = json.loads(active_traces.read_text(encoding="utf-8"))
        if req.scenario_id not in traces:
            raise HTTPException(status_code=404, detail=f"Unknown scenario_id: {req.scenario_id}")
        runner = AgentRunner(registry, ScriptedReplayClient(traces), policy=policy)
        traj = runner.run(req.scenario_id, req.prompt, tenant_id=req.tenant_id)
        return traj.to_dict()

    @app.post("/evaluate")
    def run_evaluation() -> dict[str, Any]:
        traces = json.loads(active_traces.read_text(encoding="utf-8"))
        scenarios = load_scenarios(active_scenarios)
        runner = AgentRunner(registry, ScriptedReplayClient(traces), policy=policy)
        summary, verdicts, _ = evaluate_suite(scenarios, runner)
        return {"summary": summary, "verdicts": [v.to_dict() for v in verdicts]}

    return app


app = create_app()
