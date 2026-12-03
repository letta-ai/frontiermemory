"""Generate FrontierMemory memory with Prime Agent and its native continual harness."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from frontier_memory.agents.prime import prime_refine, runtime

PROMPT = Path(__file__).parent / "prompts" / "prime_tool_refine.md"


class PrimeRefineOptions(InstalledAgentOptions):
    reasoning_effort: str | None = "max"


class PrimeRefine(BaseInstalledAgent):
    """One Prime session that writes global continual-harness entries from the corpus."""

    capabilities = AgentCapabilities(atif=True)
    options_model = PrimeRefineOptions
    options: PrimeRefineOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.options.version not in (None, runtime.PRIME_VERSION):
            raise ValueError(
                f"Prime dreaming uses the pinned {runtime.PRIME_VERSION}; version overrides are not supported"
            )
        self._model = self.model_name or ""
        self._provider, self._key_name = runtime.provider_key(self._model)
        self._thinking = runtime.thinking_level(self.options.reasoning_effort)
        self._models = runtime.model_catalog(
            self._model, self._thinking, required=False
        )

    @staticmethod
    def name() -> str:
        return "frontier-memory-prime-refine"

    def version(self) -> str:
        return runtime.PRIME_VERSION

    def get_version_command(self) -> str:
        return f"{runtime.PRIME_BIN} --version"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    async def install(self, environment: BaseEnvironment) -> None:
        await runtime.install_prime(
            self, environment, models=self._models and self._models["catalog"]
        )
        await environment.upload_file(
            Path(prime_refine.__file__ or ""), f"{runtime.REMOTE}/prime_refine.py"
        )
        await environment.upload_file(PROMPT, f"{runtime.REMOTE}/prime_tool_refine.md")
        await self.exec_as_root(
            environment,
            command=f"chmod a+r {runtime.REMOTE}/prime_refine.py "
            f"{runtime.REMOTE}/prime_tool_refine.md",
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        # The driver supplies a refinement request for the mounted corpus.
        key = self._get_env(self._key_name)
        if not key:
            raise ValueError(f"{self._key_name} is required for Prime dreaming")
        logs = str(self.environment_logs_dir)
        command = shlex.join(
            [
                "python3",
                f"{runtime.REMOTE}/prime_refine.py",
                "--prime",
                runtime.PRIME_BIN,
                "--version",
                runtime.PRIME_VERSION,
                "--model",
                self._model,
                "--prompt",
                f"{runtime.REMOTE}/prime_tool_refine.md",
                "--logs",
                logs,
                *(["--thinking", self._thinking] if self._thinking else []),
            ]
        )
        env = runtime.agent_env(**{self._key_name: key, "UV_OFFLINE": "1"})
        failed = False
        try:
            await self.exec_as_agent(
                environment,
                command=runtime.UV_PATH_EXPORT + command,
                cwd="/workspace",
                env=env,
            )
        except BaseException:
            failed = True
            raise
        finally:
            try:
                await environment.download_file(
                    f"{logs}/prime-result.json", self.logs_dir / "prime-result.json"
                )
                self.populate_context_post_run(context)
            except Exception:
                if not failed:
                    raise
                self.logger.warning(
                    "Could not collect Prime dream metadata", exc_info=True
                )

    def populate_context_post_run(self, context: AgentContext) -> None:
        path = self.logs_dir / "prime-result.json"
        if not path.is_file():
            return
        result = json.loads(path.read_text())
        usage = result.get("usage") or {}
        if usage.get("messages"):
            context.n_input_tokens = (
                usage["input"] + usage["cache_read"] + usage["cache_write"]
            )
            context.n_cache_tokens = usage["cache_read"]
            context.n_output_tokens = usage["output"]
            context.cost_usd = usage["cost"] or None
        context.metadata = {
            **(context.metadata or {}),
            "frontier_memory_prime": {
                **result,
                "models_json": self._models and self._models["file"],
                "expected_wire_effort": self._models
                and self._models["expected_wire_effort"],
            },
        }
