import asyncio
import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.environments.modal import ModalEnvironment
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from frontier_memory.modal import RetryingModalEnvironment
from frontier_memory.cli import main
from frontier_memory.corpus import write_sums


PULL_ERROR = "docker compose up failed: main Error toomanyrequests: Data limit exceeded"
BAKE_ERROR = "docker compose up failed: failed to execute bake: read |0: file already closed"


class ScriptedStrategy:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = []

    async def start(self, force_build):
        self.calls.append(("start", force_build))
        if self.failures:
            raise self.failures.pop(0)

    async def stop(self, delete):
        self.calls.append(("stop", delete))


def environment(tmp_path, failures, cls=RetryingModalEnvironment):
    env = cls(
        environment_dir=tmp_path, environment_name="startup-test", session_id="startup-test__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="alpine:3.22"),
    )
    env._strategy = ScriptedStrategy(failures)
    return env


@pytest.mark.parametrize("message", [PULL_ERROR, BAKE_ERROR])
def test_transient_startup_recovers_before_agent_execution(tmp_path, monkeypatch, message):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    env = environment(tmp_path, [RuntimeError(message)])
    asyncio.run(env.start(force_build=True))
    assert env._strategy.calls == [("start", True), ("stop", True), ("start", True)]
    assert waits == [5]


def test_persistent_startup_failure_is_bounded(tmp_path, monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    final = RuntimeError(BAKE_ERROR)
    env = environment(tmp_path, [RuntimeError(PULL_ERROR), RuntimeError(BAKE_ERROR), final])
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(env.start(force_build=False))
    assert exc.value is final
    assert env._strategy.calls == [("start", False), ("stop", True), ("start", False), ("stop", True), ("start", False)]
    assert waits == [5, 15]


@pytest.mark.parametrize("error", [
    RuntimeError("docker compose up failed: manifest unknown"),
    RuntimeError("docker compose build failed: Dockerfile syntax error"),
    RuntimeError("docker compose up failed: unauthorized: authentication required"),
    RuntimeError("model execution failed: toomanyrequests"),
    RuntimeError("Unexpected stop reason: max_tokens_exceeded"),
    asyncio.CancelledError(),
])
def test_nontransient_errors_and_cancellation_are_not_retried(tmp_path, error):
    env = environment(tmp_path, [error])
    with pytest.raises(type(error)) as exc:
        asyncio.run(env.start(force_build=False))
    assert exc.value is error
    assert env._strategy.calls == [("start", False)]


def test_cleanup_failure_does_not_start_another_sandbox(tmp_path):
    env = environment(tmp_path, [RuntimeError(PULL_ERROR)])

    async def stop(delete):
        raise RuntimeError("sandbox termination failed")

    env._strategy.stop = stop
    with pytest.raises(RuntimeError, match="sandbox termination failed"):
        asyncio.run(env.start(force_build=False))
    assert env._strategy.calls == [("start", False)]


def test_swallowed_teardown_error_cannot_leak_a_live_sandbox(tmp_path):
    env = environment(tmp_path, [RuntimeError(PULL_ERROR)])
    env._sandbox = SimpleNamespace(poll=SimpleNamespace(aio=AsyncMock(return_value=None)))
    with pytest.raises(RuntimeError, match="still running; refusing startup retry"):
        asyncio.run(env.start(force_build=False))
    assert env._strategy.calls == [("start", False), ("stop", True)]


def test_execution_after_start_is_never_retried(tmp_path):
    env = environment(tmp_path, [])

    async def exec(*args, **kwargs):
        env._strategy.calls.append(("exec",))
        raise RuntimeError(PULL_ERROR)

    env._strategy.exec = exec

    async def run():
        await env.start(force_build=False)
        await env.exec("run-the-agent")

    with pytest.raises(RuntimeError, match="toomanyrequests"):
        asyncio.run(run())
    assert env._strategy.calls == [("start", False), ("exec",)]


@pytest.mark.parametrize("phase", ["generate-memory", "run-tasks"])
def test_cli_modal_path_recovers_startup_before_running_agent(tmp_path, monkeypatch, phase):
    async def sleep(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", sleep)
    started = []

    def harbor(command, dry_run):
        assert command[command.index("--cpus") + 1] == "limit"
        assert command[command.index("--memory") + 1] == "limit"
        lifetime = 25200 if phase == "generate-memory" else 15300
        assert [command[i + 1] for i, arg in enumerate(command) if arg == "--ek"] == [
            f"sandbox_timeout_secs={lifetime}", "sandbox_idle_timeout_secs=1800",
        ]
        assert command[-2:] == ["-n", "8"]
        name = command[command.index("-e") + 1]
        if ":" in name:
            module, cls = name.split(":")
            selected = getattr(importlib.import_module(module), cls)
        else:
            assert name == "modal"
            selected = ModalEnvironment
        env = environment(tmp_path, [RuntimeError(BAKE_ERROR)], selected)
        asyncio.run(env.start(force_build=False))
        started.append(env)
        return 0

    monkeypatch.setattr("frontier_memory.cli.run_harbor", harbor)
    args = [phase, "--harness", "claude-code", "-m", "anthropic/claude-opus-5-5", "-e", "modal", "--dry-run"]
    if phase == "generate-memory":
        corpus = tmp_path / "corpus"
        (corpus / "inputs").mkdir(parents=True)
        (corpus / "inputs/t0001.json").write_text("{}")
        write_sums(corpus)
        args += ["--corpus", str(corpus), "--build-dir", str(tmp_path / "build")]
    assert main([*args, "--", "-n", "8"]) == 0
    assert len(started) == 1
    assert started[0]._strategy.calls == [("start", False), ("stop", True), ("start", False)]


@pytest.mark.parametrize("budget,lifetime", [(5400, 9000), (11700, 15300), (20700, 24300)])
def test_resume_without_sandbox_settings(tmp_path, budget, lifetime):
    (tmp_path / "task.toml").write_text(f"[agent]\ntimeout_sec = {budget}.0\n")
    config = TrialEnvironmentConfig(import_path="frontier_memory.modal:RetryingModalEnvironment")
    env = EnvironmentFactory.create_environment_from_config(
        config=config, environment_dir=tmp_path / "environment", environment_name="resume",
        session_id="resume__env", trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="alpine:3.22", cpus=2, memory_mb=4096),
    )
    assert env._cpu_config() == (0.125, 2)
    assert env._memory_config() == (128, 4096)
    assert env._sandbox_timeout == lifetime
    assert env._sandbox_idle_timeout == 1800
    assert config.kwargs == {}


def test_docker_has_no_modal_settings(monkeypatch):
    commands = []
    monkeypatch.setattr("frontier_memory.cli.run_harbor", lambda command, dry_run: commands.append(command) or 0)
    assert main(["run-tasks", "--harness", "codex", "-m", "openai/test", "--dry-run"]) == 0
    command, = commands
    assert command[command.index("-e") + 1] == "frontier_memory.apex:TaskDockerEnvironment"
    assert not {"--cpus", "--memory", "--ek"}.intersection(command)


@pytest.mark.parametrize("override", [None, 4])
def test_limit_requires_a_declared_value_or_override(tmp_path, override):
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="frontier_memory.modal:RetryingModalEnvironment", override_cpus=override,
            cpu_enforcement_policy="limit", memory_enforcement_policy="limit",
            kwargs={"sandbox_timeout_secs": 7200, "sandbox_idle_timeout_secs": 600},
        ),
        environment_dir=tmp_path / "environment", environment_name="partial",
        session_id="partial__env", trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="alpine:3.22", memory_mb=4096),
    )
    assert env._cpu_config() == ((0.125, 4) if override else None)
    assert env._memory_config() == (128, 4096)
    assert env._sandbox_timeout == 7200
    assert env._sandbox_idle_timeout == 600


@pytest.mark.parametrize("memory,vm,outer", [
    (4096, False, (128, 32768)),
    (8192, False, (128, 32768)),
    (65536, False, (128, 65536)),
    (4096, True, (4096, 4096)),
])
def test_compose_storage_headroom_preserves_inner_limit(tmp_path, monkeypatch, memory, vm, outer):
    (tmp_path / "docker-compose.yaml").write_text("services:\n  main:\n    image: alpine:3.22\n")
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="frontier_memory.modal:RetryingModalEnvironment",
            cpu_enforcement_policy="limit", memory_enforcement_policy="limit",
            kwargs={"modal_vm_runtime": vm},
        ),
        environment_dir=tmp_path, environment_name="compose", session_id="compose__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=memory),
    )
    assert env._memory_config() == outer
    assert env._cpu_config() == (0.125, 2)
    assert env._sandbox_timeout == 15300
    assert env._sandbox_idle_timeout == 1800

    uploaded = []

    async def capture(local_path, remote_path):
        uploaded.append(json.loads(local_path.read_text())["services"]["main"])

    monkeypatch.setattr(env, "_sdk_upload_file", capture)
    asyncio.run(env._strategy._stage_resources_compose_file())
    assert uploaded == [{"cpus": 2.0, "mem_limit": f"{memory}m"}]
