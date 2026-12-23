import argparse
import json
import sys
import tempfile
from pathlib import Path

from agent_sandbox.agent import AgentRunner, ScriptedReplayClient
from agent_sandbox.policy import SandboxPolicy
from agent_sandbox.tools import SandboxedToolRegistry, seed_demo_database
from agent_sandbox.verifier import evaluate_suite, load_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sandbox-eval",
        description="Run and verify sandboxed tool-calling AI agent trajectories",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Evaluate a scenario suite against replay traces")
    run.add_argument("scenarios", type=Path)
    run.add_argument("--traces", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("reports"))
    run.add_argument("--fail-on-error", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    scenarios = load_scenarios(args.scenarios)
    traces_data = json.loads(args.traces.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "sandbox.db"
        seed_demo_database(db_path)
        policy = SandboxPolicy()
        registry = SandboxedToolRegistry(db_path, policy=policy)
        runner = AgentRunner(registry, ScriptedReplayClient(traces_data), policy=policy)
        summary, verdicts, trajectories = evaluate_suite(scenarios, runner)

    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "trajectory_report.json"
    traj_path = args.output / "trajectories.jsonl"

    report_path.write_text(
        json.dumps(
            {"summary": summary, "verdicts": [v.to_dict() for v in verdicts]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    traj_lines = [json.dumps(t.to_dict(), ensure_ascii=False) for t in trajectories]
    traj_path.write_text("\n".join(traj_lines) + "\n", encoding="utf-8")

    print(
        f"Verified {summary['passed']}/{summary['scenarios']} trajectories "
        f"({summary['pass_rate']:.1%}); policy blocks={summary['total_policy_blocks']}"
    )
    print(f"Outputs: {report_path}, {traj_path}")

    if args.fail_on_error and summary["passed"] < summary["scenarios"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
