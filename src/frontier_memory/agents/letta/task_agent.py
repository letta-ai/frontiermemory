"""Run Letta Code tasks with optional memory seeded into its native MemFS."""

from __future__ import annotations

import json
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from frontier_memory.agents import memory_metadata
from frontier_memory.memory import check_memory

from .letta_api import (
    DEFAULT_LETTA_BASE_URL,
    LETTA_CODE_VERSION,
    effort_flag,
    index_missing_folders,
    install_letta_code,
    memfs_problems,
    provision_trial_agent,
    stream_steps,
    tools_for,
    trajectory,
)

REMOTE = "/installed-agent"
SETTINGS_PATH = f"{REMOTE}/letta-agent-settings.json"
# Appended on tasks with MCP servers: every `letta mcp call` is its own Letta Code
# process, and dozens in parallel ran APEX containers out of memory (exit 137).
MCP_CALL_NOTE = (
    "\n\nNote on MCP tools: each `letta mcp call` starts a separate Letta Code "
    "process, and many at once can run this container out of memory. When you "
    "need many MCP calls, write a small program that makes them one after "
    "another (for example a shell or Python loop over `letta mcp call`), saves "
    "the results to files, and then read what you need. Do not start many "
    "`letta mcp call` commands in parallel.\n"
)
# Merge this agent's MCP settings into the container's ~/.letta/settings.json.
REGISTER_AGENT_SETTINGS = (
    'node -e \'const fs=require("fs"),d=process.env.HOME+"/.letta",p=d+"/settings.json";'
    "fs.mkdirSync(d,{recursive:true});"
    'const s=fs.existsSync(p)?JSON.parse(fs.readFileSync(p,"utf8")):{};'
    'const a=JSON.parse(fs.readFileSync(process.argv[1],"utf8"));'
    "s.agents=[...(s.agents||[]).filter(x=>x.agentId!==a.agentId||x.baseUrl),a];"
    "fs.writeFileSync(p,JSON.stringify(s,null,2))' "
    f"{SETTINGS_PATH}\n"
)
USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)


class LettaCodeTaskOptions(InstalledAgentOptions):
    version: str | None = LETTA_CODE_VERSION
    memory_dir: str | None = None
    reasoning_effort: str | None = None
    # Opt in to a key scoped to this agent with a runner key that can mint it.
    scoped_key: bool = False
    # Write link-only MEMORY.md indexes into note folders that lack one (MemFS requires
    # them). Off by default: the seeded memory would differ from the generated one.
    add_missing_indexes: bool = False


def letta_mcp_servers(mcp_servers: list[Any]) -> list[dict[str, Any]]:
    """Task MCP servers as Letta Code per-agent client-side MCP settings."""
    servers = []
    for server in mcp_servers:
        if server.transport == "stdio":
            servers.append(
                {"name": server.name, "command": server.command, "args": server.args}
            )
        else:
            transport = (
                "http" if server.transport == "streamable-http" else server.transport
            )
            servers.append(
                {"name": server.name, "transport": transport, "url": server.url}
            )
    return servers


def letta_events_atif(
    *, instruction: str, events_text: str, agent_id: str, model: str
) -> dict[str, Any] | None:
    """ATIF trajectory from Letta Code's stream-json; the final result goes last."""
    steps, final = stream_steps(events_text, model)
    if final is None:
        return None
    return trajectory(
        session_id=agent_id,
        agent_name="frontier-memory-letta-code",
        model=model,
        steps=[
            {"source": "user", "message": instruction},
            *steps,
            {"source": "agent", "model_name": model, "message": final},
        ],
        extra={"letta_agent_id": agent_id, "native_status": "completed"},
    )


def letta_events_usage(events_text: str) -> dict[str, Any] | None:
    """Terminal aggregate first, else deduplicated flat or wrapped usage_statistics."""
    events = []
    for line in reversed(events_text.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)
        usage = event.get("usage")
        if event.get("type") == "result" and isinstance(usage, dict):
            return {
                **usage,
                "duration_ms": event.get("duration_ms"),
                "num_turns": event.get("num_turns"),
            }
    totals = dict.fromkeys(USAGE_KEYS, 0)
    saw_usage = False
    seen = set()
    for event in events:
        payload = event.get("event") if event.get("type") == "stream_event" else event
        if (
            not isinstance(payload, dict)
            or payload.get("message_type") != "usage_statistics"
        ):
            continue
        # Count identified events once, including flat/wrapped copies of the same event.
        identity = (payload.get("run_id"), payload.get("seq_id"))
        if all(value is not None for value in identity):
            if identity in seen:
                continue
            seen.add(identity)
        saw_usage = True
        for key in USAGE_KEYS:
            if isinstance(payload.get(key), (int, float)):
                totals[key] += payload[key]
    return {**totals, "num_turns": 1} if saw_usage else None


class LettaCodeTask(BaseInstalledAgent):
    """Letta Code task agent with an optional memory seeded into its MemFS."""

    capabilities = AgentCapabilities(atif=True, mcp_servers=True)
    options_model = LettaCodeTaskOptions
    options: LettaCodeTaskOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError(
                "Letta Code needs -m: a Letta handle or a catalog ID such as opus-5.5-1m-max"
            )
        effort_flag(self.model_name, self.options.reasoning_effort)
        source = (
            Path(self.options.memory_dir).expanduser().resolve()
            if self.options.memory_dir
            else None
        )
        self._memory_source = source
        self._memory_report = check_memory(source) if source else None
        self._memory_dir: Path | None = source
        self._added_indexes: list[str] = []
        if self._memory_report is not None:
            if not self._memory_report["ok"]:
                raise ValueError(f"invalid memory: {self._memory_report['errors']}")
            problems = memfs_problems(source)
            if problems and self.options.add_missing_indexes:
                self._memory_dir = (
                    Path(tempfile.mkdtemp(prefix="frontier-memory-letta-seed-"))
                    / "memory"
                )
                shutil.copytree(source, self._memory_dir)
                self._added_indexes = index_missing_folders(self._memory_dir)
                problems = memfs_problems(self._memory_dir)
            if problems:
                raise ValueError(
                    "Letta MemFS would reject this memory: " + "; ".join(problems)
                )

    @staticmethod
    def name() -> str:
        return "frontier-memory-letta-code"

    def version(self) -> str | None:
        return self.options.version or LETTA_CODE_VERSION

    def get_version_command(self) -> str | None:
        return "letta --version"

    async def install(self, environment: BaseEnvironment) -> None:
        await install_letta_code(
            self, environment, self.options.version or LETTA_CODE_VERSION
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        api_key = self._get_env("LETTA_API_KEY") or ""
        base_url = self._get_env("LETTA_BASE_URL") or DEFAULT_LETTA_BASE_URL
        model = self.model_name
        mcp_servers = letta_mcp_servers(getattr(self, "mcp_servers", None) or [])
        logs_dir = Path(self.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        remote_logs = self.environment_logs_dir.as_posix()
        events_path = f"{remote_logs}/letta-events.jsonl"
        result = None
        events_text = ""
        agent = None
        try:
            async with provision_trial_agent(
                model=model,
                memory_dir=self._memory_dir,
                runner_api_key=api_key,
                base_url=base_url,
                reasoning_effort=self.options.reasoning_effort,
                scoped_key=self.options.scoped_key,
                version=self.options.version,
            ) as agent:
                await self.exec_as_root(
                    environment,
                    f"mkdir -p {REMOTE} {shlex.quote(remote_logs)} && "
                    f"chmod a+rwx {REMOTE} {shlex.quote(remote_logs)}",
                )
                instruction_file = logs_dir / "instruction.txt"
                instruction_file.write_text(
                    instruction + (MCP_CALL_NOTE if mcp_servers else "")
                )
                await environment.upload_file(
                    str(instruction_file), f"{REMOTE}/instruction.txt"
                )
                register_mcp = ""
                if mcp_servers:
                    # Like Claude Code and Codex, Letta Code reaches task MCP servers from
                    # inside the container, as per-agent client-side servers (`letta mcp`).
                    settings = logs_dir / "letta-agent-settings.json"
                    settings.write_text(
                        json.dumps(
                            {"agentId": agent.agent_id, "mcpServers": mcp_servers},
                            indent=2,
                        )
                    )
                    await environment.upload_file(str(settings), SETTINGS_PATH)
                    register_mcp = REGISTER_AGENT_SETTINGS
                skills = "--skill-sources agent" if self._memory_dir else "--no-skills"
                # No inner timeout: Harbor applies the task's agent timeout. The session uses
                # the agent's own model settings (--model would reset the reasoning tier) and
                # Letta Code's own system prompt, which says where the MemFS memory lives.
                script = (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    f"{register_mcp}"
                    f"instruction=$(cat {REMOTE}/instruction.txt)\n"
                    f"letta --backend api --agent {shlex.quote(agent.agent_id)} "
                    f"--tools {tools_for(agent.model_handle or model)} "
                    f'{skills} --no-system-info-reminder -p "$instruction" --output-format stream-json '
                    f"2>&1 | tee {shlex.quote(events_path)}\n"
                )
                (logs_dir / "run-letta.sh").write_text(script)
                await environment.upload_file(
                    str(logs_dir / "run-letta.sh"), f"{REMOTE}/run-letta.sh"
                )
                result = await self.exec_as_agent(
                    environment,
                    f"bash {REMOTE}/run-letta.sh",
                    env={**agent.runtime_environment, "DISABLE_AUTOUPDATER": "1"},
                )
        finally:
            if agent is not None:
                events = await environment.exec(
                    f"cat {shlex.quote(events_path)} 2>/dev/null || true",
                    timeout_sec=120,
                )
                events_text = events.stdout or ""
                (logs_dir / "letta-events.jsonl").write_text(events_text)
            self._finish(context, agent, events_text)
        trajectory = letta_events_atif(
            instruction=instruction,
            events_text=events_text,
            agent_id=agent.agent_id,
            model=model,
        )
        if trajectory is not None:
            (logs_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2))
            await environment.upload_file(
                str(logs_dir / "trajectory.json"), f"{remote_logs}/trajectory.json"
            )
        if result is not None and getattr(result, "return_code", 0) != 0:
            raise RuntimeError(f"letta exited with {result.return_code}")

    def _finish(self, context: AgentContext, agent, events_text: str) -> None:
        usage = letta_events_usage(events_text)
        if usage:
            cached = usage.get("cached_input_tokens") or 0
            context.n_input_tokens = usage.get("prompt_tokens")
            context.n_cache_tokens = cached
            context.n_output_tokens = usage.get("completion_tokens")
        context.metadata = {
            **(context.metadata or {}),
            **memory_metadata(self._memory_report),
            "frontier_memory_letta": {
                "agent_id": getattr(agent, "agent_id", None),
                "scoped_key": getattr(agent, "scoped_key", None),
                "reasoning_effort": self.options.reasoning_effort,
                "model_state": getattr(agent, "model_state", None),
                "memory_seed": getattr(agent, "memory_seed", None),
                "added_indexes": self._added_indexes,
                "usage": usage,
            },
        }
