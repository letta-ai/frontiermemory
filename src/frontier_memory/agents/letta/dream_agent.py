"""Generate FrontierMemory memory with Letta Code's native Workflow dream."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Literal

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import NetworkMode
from pydantic import AliasChoices, Field

from .dynamic_dream import WORKFLOWS_LOG, has_letta_dream, worker_models_list
from .letta_api import (
    DEFAULT_LETTA_BASE_URL,
    LETTA_CODE_VERSION,
    LOCAL_DREAM_VERSION,
    TSX_VERSION,
    api_host,
    effort_flag,
    install_letta_code,
    local_credentials,
    local_endpoints,
    local_providers,
)

REMOTE = "/opt/frontier-memory-letta"
RUNNER_PACKAGE = "frontier_memory.agents.letta"
TRAJECTORY_VERSION = "0.4.3"
WORK_DIR = "/workspace/letta-dream"
LETTA_CODE_TGZ = "/tmp/letta-code.tgz"


class LettaDreamOptions(InstalledAgentOptions):
    backend: Literal["cloud", "local"] = "cloud"
    version: str | None = LETTA_CODE_VERSION
    # An `npm pack` tarball on the Harbor runner, installed instead of the npm release (for
    # unreleased builds). `pkg_tgz` is accepted as another name.
    letta_code_tgz: str | None = Field(
        default=None, validation_alias=AliasChoices("letta_code_tgz", "pkg_tgz")
    )
    # Only for models whose ID has no effort tier: opus-5.5-1m-max already runs at max.
    reasoning_effort: str | None = None
    budget_usd: float | None = (
        None  # `letta dream --budget-usd`: a spending cap for the whole dream
    )
    # Letta handles the dream's Workflow workers may run on (a list, or comma-separated). Default: only the
    # dream's own model. Checked after the dream from each worker's conversation; any other model fails it.
    allowed_worker_models: list[str] | str | None = None
    # Harbor allows the memory agent 21600 s; leave time to export and collect.
    timeout_sec: float = 20700.0


class LettaDream(BaseInstalledAgent):
    """Run ``letta dream`` on the Harbor corpus with optional Workflow workers.

    Cloud needs LETTA_API_KEY and the Letta API host. With --ak backend=local,
    use provider/model handles, set their API keys on the runner and allow
    exactly their API hosts (e.g. -m openai/gpt-6.2-sol --allow-host api.openai.com).
    """

    capabilities = AgentCapabilities(atif=True)
    options_model = LettaDreamOptions
    options: LettaDreamOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError(
                "Letta Dream needs -m: a Letta handle or a catalog ID such as opus-5.5-1m-max"
            )
        effort_flag(self.model_name, self.options.reasoning_effort)
        if self.options.budget_usd is not None and self.options.budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        self.allowed_worker_models = worker_models_list(
            self.options.allowed_worker_models
        )
        if self.options.backend == "local":
            self.providers = local_providers(
                [self.model_name, *(self.allowed_worker_models or [])]
            )
            if not self.options.version:
                self.options.version = self._version = LOCAL_DREAM_VERSION
        tgz = self.options.letta_code_tgz
        if tgz is not None:
            if not tgz.endswith(".tgz") or not Path(tgz).expanduser().is_file():
                raise ValueError(
                    f"letta_code_tgz must be an npm pack .tgz on the Harbor runner: {tgz}"
                )
            self._version = None  # report what `letta --version` says the build is

    @staticmethod
    def name() -> str:
        # Keep the Harbor name used by existing workflow runs.
        return "frontier-memory-letta-dynamic-dream"

    def get_version_command(self) -> str | None:
        return "letta --version"

    def base_url(self) -> str:
        return self._get_env("LETTA_BASE_URL") or DEFAULT_LETTA_BASE_URL

    async def install(self, environment: BaseEnvironment) -> None:
        tgz = self.options.letta_code_tgz
        if tgz is not None:
            await environment.upload_file(str(Path(tgz).expanduser()), LETTA_CODE_TGZ)
        await install_letta_code(
            self,
            environment,
            self.options.version or LETTA_CODE_VERSION,
            tarball=LETTA_CODE_TGZ if tgz is not None else None,
        )
        # The dream's skill scripts run `npx tsx`; without it on PATH, npx would hang offline.
        tsx = f"npm install -g tsx@{TSX_VERSION} && tsx --version"
        await self.exec_as_root(
            environment,
            f"bash -lc {shlex.quote(tsx)}",
            env={"DISABLE_AUTOUPDATER": "1"},
            timeout_sec=600,
        )
        await self.install_trajectory(environment)
        usage = await environment.exec(
            "bash -lc 'letta dream --help 2>&1 || true'",
            env={"DISABLE_AUTOUPDATER": "1"},
            timeout_sec=60,
        )
        if not has_letta_dream(usage.stdout or ""):
            raise RuntimeError(
                "this Letta Code has no `letta dream`; "
                "pass a version that does or --ak letta_code_tgz=<npm pack build>"
            )
        # The runner uses only these two files and Python's standard library.
        # Stage them as a namespace package so it can start without Harbor installed.
        target = f"{REMOTE}/{RUNNER_PACKAGE.replace('.', '/')}"
        await self.exec_as_root(environment, f"mkdir -p {target}")
        for name in ("dynamic_dream.py", "letta_api.py"):
            await environment.upload_file(
                Path(__file__).with_name(name), f"{target}/{name}"
            )
        await self.exec_as_root(environment, f"chmod -R a+rX {REMOTE}")

    async def install_trajectory(self, environment: BaseEnvironment) -> str:
        """agent-trajectory for the dream agent's own ``python3`` (it runs no venv), while setup has the network.

        Installed with the image's system ``python3 -m pip``; on Ubuntu 24.04 (the dream task's image) that is
        /usr/local/lib/python3.12/dist-packages, on every user's ``python3`` path.
        ``PIP_BREAK_SYSTEM_PACKAGES`` lets pip write there despite PEP 668. Then the agent user imports it from a
        login shell, as the dream's own shell would, and setup fails if it cannot.
        """
        pip = f"python3 -m pip install --disable-pip-version-check -q agent-trajectory=={TRAJECTORY_VERSION}"
        await self.exec_as_root(
            environment,
            f"bash -lc {shlex.quote(pip)}",
            env={"PIP_BREAK_SYSTEM_PACKAGES": "1"},
            timeout_sec=600,
        )
        check = (
            "import importlib.metadata as m, sys, trajectory; "
            "print(sys.executable, m.version('agent-trajectory'), trajectory.__file__)"
        )
        try:
            found = await self.exec_as_agent(
                environment,
                f"bash -lc {shlex.quote(f'python3 -c {shlex.quote(check)}')}",
                timeout_sec=60,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"agent-trajectory is not importable by the dream agent's python3: {exc}"
            ) from exc
        where = (found.stdout or "").strip().splitlines()[-1:] or [""]
        if f" {TRAJECTORY_VERSION} " not in f" {where[0]} ":
            raise RuntimeError(
                f"the dream agent's python3 has the wrong agent-trajectory: {where[0]!r} "
                f"(want {TRAJECTORY_VERSION})"
            )
        self.logger.info("agent-trajectory for the dream agent: %s", where[0])
        return where[0]

    def check_network(self, environment: BaseEnvironment) -> str:
        """Check the exact set of hosts before forwarding any credentials."""
        if self.options.backend == "local":
            hosts, _ = local_endpoints(self.providers, self._get_env)
            policy = environment.network_policy
            allowed = {h.lower().rstrip(".") for h in policy.allowed_hosts}
            if policy.network_mode != NetworkMode.ALLOWLIST or allowed != hosts:
                flags = " ".join(f"--allow-host {host}" for host in sorted(hosts))
                raise RuntimeError(
                    f"Local Letta Dream needs network_mode allowlist with exactly {flags}"
                )
            return ",".join(sorted(hosts))
        host = api_host(self.base_url())
        policy = environment.network_policy
        if policy.network_mode != NetworkMode.ALLOWLIST:
            raise RuntimeError(
                f"Letta Dream needs network_mode allowlist in the agent phase, not "
                f"{policy.network_mode.value}; run the dream task with --allow-host {host}"
            )
        allowed = {h.lower().rstrip(".") for h in policy.allowed_hosts}
        if host not in allowed:
            raise RuntimeError(
                f"the agent phase does not allow the Letta API host; pass --allow-host {host}"
            )
        if extra := sorted(allowed - {host}):
            raise RuntimeError(
                f"the agent phase allows hosts besides {host}: {extra}; pass only --allow-host {host}"
            )
        return host

    def driver_command(self) -> str:
        o, logs = self.options, self.environment_logs_dir.as_posix()
        # Replace the shell and give Python an argv[0] that avoids workers' pkill patterns
        # for Python scripts. Pass the module and its arguments through without re-parsing them.
        return shlex.join(
            [
                "bash",
                "-c",
                'exec -a fm-dream-driver python3 "$@"',
                "fm-dream-driver",
                "-m",
                f"{RUNNER_PACKAGE}.dynamic_dream",
                "--model",
                self.model_name,
                *(["--backend", "local"] if o.backend == "local" else []),
                *(
                    ["--reasoning-effort", o.reasoning_effort]
                    if o.reasoning_effort
                    else []
                ),
                *(
                    ["--budget-usd", f"{o.budget_usd:g}"]
                    if o.budget_usd is not None
                    else []
                ),
                *(
                    ["--allowed-worker-models", ",".join(self.allowed_worker_models)]
                    if self.allowed_worker_models
                    else []
                ),
                "--work",
                WORK_DIR,
                "--logs",
                logs,
                "--result",
                f"{logs}/letta-dream-result.json",
                "--trajectory",
                f"{logs}/trajectory.json",
                "--timeout",
                str(o.timeout_sec),
            ]
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        host = self.check_network(environment)
        if self.options.backend == "local":
            _, overrides = local_endpoints(self.providers, self._get_env)
            credentials = {
                **overrides,
                **local_credentials(self.providers, self._get_env),
            }
        else:
            key = self._get_env("LETTA_API_KEY")
            if not key:
                raise RuntimeError("LETTA_API_KEY is required on the Harbor runner")
            credentials = {"LETTA_API_KEY": key, "LETTA_BASE_URL": self.base_url()}
        logs = self.environment_logs_dir.as_posix()
        local = Path(self.logs_dir)
        local.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {}
        try:
            await self.exec_as_root(
                environment,
                f"mkdir -p {shlex.quote(logs)} && chmod a+rwx {shlex.quote(logs)}",
            )
            await self.exec_as_agent(
                environment,
                self.driver_command(),
                cwd="/workspace",
                env={
                    "PYTHONPATH": REMOTE,
                    **credentials,
                    "DISABLE_AUTOUPDATER": "1",
                    "NO_COLOR": "1",
                    # Agent phase only: under the allowlist an uncached npm/npx fetch fails at once
                    # instead of retrying for a minute. Setup (public) installs without it.
                    "NPM_CONFIG_OFFLINE": "true",
                },
                timeout_sec=int(self.options.timeout_sec) + 600,
            )
        finally:
            for name in (
                "letta-dream-result.json",
                "letta-dream.json",
                "letta-dream.stderr",
                "trajectory.json",
            ):
                try:
                    await environment.download_file(f"{logs}/{name}", local / name)
                except Exception:  # noqa: BLE001 - a failed dream may not have written it
                    self.logger.warning("Could not collect %s", name)
            try:
                await environment.download_dir(
                    f"{logs}/{WORKFLOWS_LOG}", local / WORKFLOWS_LOG
                )
            except Exception:  # noqa: BLE001 - a dream that worked alone has no Workflow journals
                self.logger.debug("No Workflow journals to collect")
            if (local / "letta-dream-result.json").is_file():
                result = json.loads((local / "letta-dream-result.json").read_text())
            record_result(context, result, allowed_host=host)
        if not result.get("ok"):
            raise RuntimeError(
                f"Letta Dream failed: {result.get('error') or 'no result'}"
            )


def record_result(
    context: AgentContext, result: dict[str, Any], *, allowed_host: str
) -> None:
    """Record usage and cost in Harbor and summarize the exported files."""
    usage = result.get("usage") or {}
    if usage:
        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_cache_tokens = usage.get("cached_input_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
    if result.get("cost_usd") is not None:
        context.cost_usd = result["cost_usd"]
    context.metadata = {
        **(context.metadata or {}),
        "frontier_memory_letta_dream": {
            **{k: v for k, v in result.items() if k != "memory_files"},
            "n_memory_files": len(result.get("memory_files") or []),
            "allowed_host": allowed_host,
        },
    }
