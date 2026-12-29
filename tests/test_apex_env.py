import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from dirhash import dirhash
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import EnvironmentConfig as TrialConfig
from harbor.models.trial.paths import TrialPaths

from frontier_memory.cli import harbor_environment

KEYS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "FIREWORKS_API_KEY", "OPENROUTER_API_KEY"]
PROVIDERS = {key: "${" + key + ":-}" for key in KEYS}
AGENT = {"WORLD_TASK_ID": "task_example", **PROVIDERS}
COMPOSE = {"services": {"main": {"environment": dict(AGENT)}, "world": {"environment": {"PORT": "8000"}}}}


def test_export_apex(tmp_path):
    name = "apex-eurogrid-curtailment"
    task = tmp_path / "source" / name
    (task / "environment").mkdir(parents=True)
    (task / "environment/docker-compose.yaml").write_text(yaml.safe_dump(COMPOSE))
    variables = "".join(f'{k} = "{v}"\n' for k, v in PROVIDERS.items())
    (task / "task.toml").write_text(
        '[task]\nname = "upstream/example"\n[environment.env]\nWORLD_TASK_ID = "task_example"\n' + variables +
        '[verifier]\nenvironment_mode = "separate"\n[verifier.environment.env]\n' + variables
    )
    checksums = tmp_path / "tasks.json"
    checksums.write_text(json.dumps({"tasks": {name: dirhash(task, "sha256")}}))
    script = Path(__file__).parents[1] / "scripts/export_tasks.py"
    subprocess.run([sys.executable, script, task.parent, tmp_path / "out", "--checksums", checksums], check=True)
    out = tmp_path / "out" / name
    config = tomllib.loads((out / "task.toml").read_text())
    assert config["environment"]["env"] == {"WORLD_TASK_ID": "task_example"}
    assert config["verifier"]["environment"]["env"] == PROVIDERS
    services = yaml.safe_load((out / "environment/docker-compose.yaml").read_text())["services"]
    assert services["world"] == COMPOSE["services"]["world"]
    assert services["main"]["environment"] == {"WORLD_TASK_ID": "task_example"}


@pytest.mark.parametrize("backend", ["docker", "modal"])
def test_pinned_apex_compose(tmp_path, monkeypatch, backend):
    for key in KEYS:
        monkeypatch.setenv(key, "dummy")
    (tmp_path / "docker-compose.yaml").write_text(yaml.safe_dump(COMPOSE))
    config = EnvironmentConfig(docker_image="alpine:3.22", env=AGENT)
    path = harbor_environment(backend)[1]
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialConfig(import_path=path) if ":" in path else TrialConfig(type=path), environment_dir=tmp_path,
        environment_name="example", session_id="example__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"), task_env_config=config,
    )
    compose = env._strategy if backend == "modal" else env
    values = compose._compose_env_vars()
    assert values["WORLD_TASK_ID"] == "task_example"
    assert all(values.get(key) == "" for key in KEYS)
    assert config.env == AGENT


def test_grader_and_unrelated_tasks_keep_their_environment():
    from frontier_memory.apex import agent_config

    config = EnvironmentConfig(env={"GRADING_MODEL": "test", "OPENAI_API_KEY": "${OPENAI_API_KEY:-}"})
    assert agent_config(config) is config
