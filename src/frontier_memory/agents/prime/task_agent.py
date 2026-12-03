"""Run Prime Agent tasks with optional native continual harness memory."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from frontier_memory.agents import memory_metadata
from frontier_memory.agents.prime import prime_refine, runtime
from frontier_memory.memory import check_memory

EVENTS_FILE = "prime-agent.txt"
STAGED_SKILLS = "/tmp/frontier-memory-prime-skills"


class PrimeTaskOptions(InstalledAgentOptions):
    memory_dir: str | None = None
    reasoning_effort: str | None = None


def memory_state(memory_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """The dream's validated global harness state and its skill package names."""
    state_path = memory_dir / "harness_state.json"
    if not state_path.is_file() or state_path.is_symlink():
        raise ValueError(
            f"{memory_dir} has no harness_state.json; the Prime task agent loads Prime dreams"
        )
    state = prime_refine.validate_state(json.loads(state_path.read_text()))
    packages = prime_refine.skill_packages(memory_dir / "skills")
    prime_refine.check_skill_references(state, packages, memory_dir / "skills")
    return state, sorted(packages)


def skill_install_command(skills: list[str]) -> str:
    """Agent user: move the skills into place and install each into the kernel venv, as Prime would."""
    commands = [
        f'{runtime.UV_PATH_EXPORT}set -eu; mkdir -p "{runtime.AGENT_DIR}"',
        f'rm -rf "{runtime.AGENT_DIR}/skills"; mv {STAGED_SKILLS} "{runtime.AGENT_DIR}/skills"',
    ]
    commands += [
        f'{runtime.UV_BIN_DIR}/uv pip install --python "{runtime.KERNEL_PYTHON}" '
        f'--editable "{runtime.AGENT_DIR}/skills/{name}"'
        for name in skills
    ]
    return "; ".join(commands)


class PrimeTask(BaseInstalledAgent):
    """Prime Agent with an optional Prime dream seeded as its global harness."""

    capabilities = AgentCapabilities(atif=True, mcp_servers=True)
    options_model = PrimeTaskOptions
    options: PrimeTaskOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.options.version not in (None, runtime.PRIME_VERSION):
            raise ValueError(
                f"the Prime task agent uses the pinned {runtime.PRIME_VERSION}, as the dreamer does"
            )
        self._model = self.model_name or ""
        self._provider, self._key_name = runtime.provider_key(self._model)
        self._thinking = runtime.thinking_level(self.options.reasoning_effort)
        models = runtime.model_catalog(self._model, self._thinking, required=True)
        assert models is not None  # Required catalogs raise when missing.
        self._models = models
        self._memory_dir = (
            Path(self.options.memory_dir).expanduser().resolve()
            if self.options.memory_dir
            else None
        )
        self._memory_report = (
            check_memory(self._memory_dir) if self._memory_dir else None
        )
        self._state: dict[str, Any] = prime_refine.EMPTY_STATE
        self._skills: list[str] = []
        if self._memory_dir is not None and self._memory_report is not None:
            if not self._memory_report["ok"]:
                raise ValueError(f"invalid memory: {self._memory_report['errors']}")
            self._state, self._skills = memory_state(self._memory_dir)

    @staticmethod
    def name() -> str:
        return "frontier-memory-prime"

    def version(self) -> str:
        return runtime.PRIME_VERSION

    def get_version_command(self) -> str:
        return f"{runtime.PRIME_BIN} --version"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    async def install(self, environment: BaseEnvironment) -> None:
        await runtime.install_prime(
            self,
            environment,
            models=self._models["catalog"],
            mcp_servers=self.mcp_servers,
        )
        # The dream's file byte for byte, so the seed's SHA-256 matches the memory job's.
        content = (
            (self._memory_dir / "harness_state.json").read_text()
            if self._memory_dir
            else json.dumps(self._state, indent=2) + "\n"
        )
        staged = "/tmp/frontier-memory-prime-harness_state.json"
        await self._upload_config_text(
            environment,
            content=content,
            remote_path=staged,
            filename="harness_state.json",
        )
        await self.exec_as_agent(
            environment,
            command=runtime.seed_file_command(staged, "harness/harness_state.json"),
        )
        if self._memory_dir is not None and self._skills:
            await self.exec_as_root(environment, command=f"rm -rf {STAGED_SKILLS}")
            await environment.upload_dir(self._memory_dir / "skills", STAGED_SKILLS)
            if environment.default_user is not None:
                await self.exec_as_root(
                    environment,
                    command=(
                        f"chown -R {shlex.quote(str(environment.default_user))} {STAGED_SKILLS}"
                    ),
                )
            await self.exec_as_agent(
                environment,
                command=skill_install_command(self._skills),
                env=runtime.agent_env(),
                timeout_sec=900,
            )

    @with_prompt_template
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        key = self._get_env(self._key_name)
        if not key:
            raise ValueError(f"{self._key_name} is required for the Prime task agent")
        model = self._model.split("/", 1)[1]
        logs = self.environment_logs_dir.as_posix()
        parts = [
            runtime.PRIME_BIN,
            "--print",
            "--mode",
            "json",
            "--offline",
            "--session-dir",
            f"{logs}/prime-agent/sessions",
            "--provider",
            self._provider,
            "--model",
            model,
            *(["--thinking", self._thinking] if self._thinking else []),
        ]
        # Streaming deltas are dropped; each message_end carries the whole message.
        command = (
            f'{shlex.join(parts)} -- "$HARBOR_INSTRUCTION" 2>&1 </dev/null | '
            f'grep --line-buffered -Ev \'"type": ?"message_update"\' | tee {shlex.quote(f"{logs}/{EVENTS_FILE}")}; '
            "exit ${PIPESTATUS[0]}"
        )
        env = runtime.agent_env(
            **{
                self._key_name: key,
                "UV_OFFLINE": "1",
                "HARBOR_INSTRUCTION": instruction,
            }
        )
        failed = False
        try:
            await self.exec_as_agent(
                environment,
                command=f"{runtime.UV_PATH_EXPORT}bash -c {shlex.quote(command)}",
                env=env,
            )
        except BaseException:
            failed = True
            raise
        finally:
            # Keep completed native messages even after a failure or timeout.
            try:
                events = await self._export_trajectory(instruction, environment)
            except Exception:
                if not failed:
                    raise
                self.logger.warning(
                    "Could not export Prime's trajectory", exc_info=True
                )
            try:  # rlm.spawn children log outside --session-dir; their usage is not in the root's
                await self.exec_as_agent(
                    environment,
                    command=(
                        f"mkdir -p {logs}/prime-agent/sessions/children; "
                        + runtime.copy_child_sessions_command(
                            f"{logs}/prime-agent/sessions"
                        )
                    ),
                    timeout_sec=300,
                )
            except Exception:
                self.logger.warning(
                    "Could not copy Prime's child session files", exc_info=True
                )
            try:
                await environment.download_dir(
                    f"{logs}/prime-agent/sessions",
                    self.logs_dir / "prime-agent" / "sessions",
                )
            except Exception:
                self.logger.warning(
                    "Could not download Prime's session files", exc_info=True
                )
        if error := prime_refine.final_error(events):
            raise RuntimeError(f"Prime's session ended in an error: {error}")
        if error := prime_refine.kernel_failure(events):
            raise RuntimeError(f"Prime's Python kernel did not start: {error}")

    async def _export_trajectory(
        self, instruction: str, environment: BaseEnvironment
    ) -> str:
        logs = self.environment_logs_dir.as_posix()
        result = await environment.exec(
            f"cat {shlex.quote(f'{logs}/{EVENTS_FILE}')} 2>/dev/null || true",
            timeout_sec=120,
        )
        events = result.stdout or ""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / EVENTS_FILE).write_text(events)
        try:
            trajectory = prime_refine.atif(
                instruction,
                events,
                model=self._model,
                version=runtime.PRIME_VERSION,
                agent_name=self.name(),
            )
        except ValueError:
            self.logger.warning(
                "Prime produced no completed messages; no trajectory exported"
            )
            return events
        (self.logs_dir / "trajectory.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2)
        )
        await environment.upload_file(
            self.logs_dir / "trajectory.json", f"{logs}/trajectory.json"
        )
        return events

    def populate_context_post_run(self, context: AgentContext) -> None:
        stats = prime_refine.session_stats(self.logs_dir / "prime-agent" / "sessions")
        usage = stats["usage"]
        if usage["messages"]:
            context.n_input_tokens = (
                usage["input"] + usage["cache_read"] + usage["cache_write"]
            )
            context.n_cache_tokens = usage["cache_read"]
            context.n_output_tokens = usage["output"]
            context.cost_usd = usage["cost"] or None
        context.metadata = {
            **(context.metadata or {}),
            **memory_metadata(self._memory_report),
            "frontier_memory_prime": {
                "prime_version": runtime.PRIME_VERSION,
                "thinking": self._thinking,
                "thinking_levels": stats["thinking_levels"],
                "sessions": stats["sessions"],
                "models_json": self._models["file"],
                "expected_wire_effort": self._models["expected_wire_effort"],
                "skill_packages": self._skills,
                "entry_counts": {
                    kind: len(self._state["entries"][kind])
                    for kind in prime_refine.HARNESS_KINDS
                },
                "usage": usage,
            },
        }
