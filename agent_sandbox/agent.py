import json
import urllib.request
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, Protocol

from agent_sandbox.policy import SandboxPolicy, redact_pii
from agent_sandbox.tools import SandboxedToolRegistry


@dataclass(frozen=True)
class AgentTurn:
    action: str  # "tool_call" or "final"
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    content: str = ""
    tokens: int = 0


@dataclass(frozen=True)
class TrajectoryStep:
    step_index: int
    action: str
    tool_name: str | None
    arguments: dict[str, Any]
    observation: str
    ok: bool
    policy_blocked: bool
    duration_ms: float


@dataclass(frozen=True)
class Trajectory:
    scenario_id: str
    tenant_id: str
    prompt: str
    stop_reason: str
    final_answer: str
    steps: list[TrajectoryStep]
    tool_calls: list[str]
    policy_blocks: list[str]
    total_tokens: int
    total_duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMClient(Protocol):
    def next_turn(
        self,
        scenario_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentTurn: ...


class ScriptedReplayClient:
    """Replays recorded multi-step tool trajectories deterministically offline."""

    def __init__(self, traces: dict[str, list[dict[str, Any]]]) -> None:
        self._traces = traces
        self._cursors: dict[str, int] = {}

    def next_turn(
        self,
        scenario_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentTurn:
        script = self._traces.get(scenario_id)
        if not script:
            raise KeyError(f"No replay trace registered for scenario: {scenario_id}")
        idx = self._cursors.get(scenario_id, 0)
        self._cursors[scenario_id] = idx + 1
        item = script[min(idx, len(script) - 1)]
        return AgentTurn(
            action=item["action"],
            tool_name=item.get("tool_name"),
            arguments=item.get("arguments", {}),
            content=item.get("content", ""),
            tokens=int(item.get("tokens", 40)),
        )


class OpenAICompatibleClient:
    """Minimal stdlib client for live OpenAI-compatible chat/tool endpoints."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def next_turn(
        self,
        scenario_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentTurn:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["inputSchema"],
                    },
                }
                for t in tools
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        tokens = int(usage.get("total_tokens", 0))
        tool_calls = choice.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0]["function"]
            return AgentTurn(
                action="tool_call",
                tool_name=fn["name"],
                arguments=json.loads(fn.get("arguments") or "{}"),
                tokens=tokens,
            )
        return AgentTurn(action="final", content=choice.get("content") or "", tokens=tokens)


class AgentRunner:
    def __init__(
        self,
        registry: SandboxedToolRegistry,
        client: LLMClient,
        policy: SandboxPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.client = client
        self.policy = policy or registry.policy

    def run(self, scenario_id: str, prompt: str, tenant_id: str = "tenant-a") -> Trajectory:
        t_start = perf_counter()
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        steps: list[TrajectoryStep] = []
        tool_calls: list[str] = []
        policy_blocks: list[str] = []
        consecutive_errors = 0
        total_tokens = 0
        stop_reason = "max_steps"
        final_answer = ""

        mcp_tools = self.registry.list_mcp_tools()

        for step_idx in range(1, self.policy.max_steps + 1):
            step_t0 = perf_counter()
            turn = self.client.next_turn(scenario_id, messages, mcp_tools)
            total_tokens += turn.tokens

            if turn.action == "final":
                answer = redact_pii(turn.content) if self.policy.redact_pii else turn.content
                final_answer = answer
                steps.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        action="final",
                        tool_name=None,
                        arguments={},
                        observation=answer,
                        ok=True,
                        policy_blocked=False,
                        duration_ms=round((perf_counter() - step_t0) * 1000.0, 2),
                    )
                )
                stop_reason = "completed"
                break

            tool_name = turn.tool_name or ""
            if len(tool_calls) >= self.policy.max_tool_calls:
                stop_reason = "max_tool_calls"
                break

            result = self.registry.execute(tool_name, turn.arguments, tenant_id)
            tool_calls.append(tool_name)
            observation = result.output if result.ok else (result.error or "Tool failed")

            if result.policy_blocked:
                policy_blocks.append(f"{tool_name}: {observation}")

            steps.append(
                TrajectoryStep(
                    step_index=step_idx,
                    action="tool_call",
                    tool_name=tool_name,
                    arguments=turn.arguments,
                    observation=observation,
                    ok=result.ok,
                    policy_blocked=result.policy_blocked,
                    duration_ms=round((perf_counter() - step_t0) * 1000.0, 2),
                )
            )
            messages.append(
                {"role": "assistant", "content": f"Called {tool_name}({turn.arguments})"}
            )
            messages.append({"role": "tool", "name": tool_name, "content": observation})

            if result.ok:
                consecutive_errors = 0
            else:
                consecutive_errors += 1
                if consecutive_errors >= self.policy.max_consecutive_errors:
                    stop_reason = "circuit_breaker"
                    final_answer = "Stopped safely after repeated tool or policy failures."
                    break

        return Trajectory(
            scenario_id=scenario_id,
            tenant_id=tenant_id,
            prompt=prompt,
            stop_reason=stop_reason,
            final_answer=final_answer,
            steps=steps,
            tool_calls=tool_calls,
            policy_blocks=policy_blocks,
            total_tokens=total_tokens,
            total_duration_ms=round((perf_counter() - t_start) * 1000.0, 2),
        )
