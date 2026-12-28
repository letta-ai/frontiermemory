"""Retry transient Modal Compose startup failures before an agent can run."""

import asyncio
import math
import tomllib
from pathlib import Path

from harbor.environments.modal import ModalEnvironment
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths


IDLE_TIMEOUT_SEC = 1800


def sandbox_lifetime(task: Path | None) -> int:
    # Allow an hour for setup, verification and collection beyond the agent budget.
    budget = 5400
    if task is not None and (task / "task.toml").is_file():
        config = tomllib.loads((task / "task.toml").read_text())
        budget = config.get("agent", {}).get("timeout_sec", budget)
    return math.ceil(budget) + 3600


class RetryingModalEnvironment(ModalEnvironment):
    def __init__(self, environment_dir: Path, environment_name: str, session_id: str,
                 trial_paths: TrialPaths, task_env_config: EnvironmentConfig, **kwargs):
        # Resume bypasses the CLI. Harbor compares the saved config with completed
        # trials, so supply missing settings here without rewriting that config.
        # Harbor 0.24 requires a numeric value for each resource in limit mode.
        for policy, value, override in (
            ("cpu_enforcement_policy", task_env_config.cpus, "override_cpus"),
            ("memory_enforcement_policy", task_env_config.memory_mb, "override_memory_mb"),
        ):
            if value is not None or kwargs.get(override) is not None:
                kwargs.setdefault(policy, "limit")
            elif kwargs.get(policy) == "limit":
                del kwargs[policy]
        kwargs.setdefault("sandbox_idle_timeout_secs", IDLE_TIMEOUT_SEC)
        if "sandbox_timeout_secs" not in kwargs:
            kwargs["sandbox_timeout_secs"] = sandbox_lifetime(environment_dir.parent)
        super().__init__(environment_dir, environment_name, session_id, trial_paths, task_env_config, **kwargs)

    async def start(self, force_build: bool) -> None:
        delays = (5, 15)
        for attempt in range(len(delays) + 1):
            try:
                await super().start(force_build)
                return
            except RuntimeError as error:
                message = str(error).lower()
                compose_failure = message.startswith(("docker compose up failed:", "docker compose build failed:"))
                transient = "toomanyrequests" in message or "failed to execute bake: read |0: file already closed" in message
                if not compose_failure or not transient or attempt == len(delays):
                    raise
                # Harbor logs and swallows some teardown errors. Verify the old
                # sandbox stopped before starting a replacement.
                sandbox = self._sandbox
                await super().stop(delete=True)
                if sandbox is not None and await sandbox.poll.aio() is None:
                    raise RuntimeError("Failed Modal sandbox is still running; refusing startup retry") from error
                self.logger.warning("Transient Modal container startup failure; retry %s/2 in %ss: %s",
                                    attempt + 1, delays[attempt], str(error)[:500])
                await asyncio.sleep(delays[attempt])
