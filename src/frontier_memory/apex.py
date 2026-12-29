"""Keep provider credentials out of the APEX world and agent at startup."""

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import EnvironmentConfig


def agent_config(config: EnvironmentConfig) -> EnvironmentConfig:
    # The published tasks also interpolate host variables in Compose. Empty
    # overrides take precedence over those values on both Docker and Modal.
    if "WORLD_TASK_ID" not in config.env:
        return config
    env = {key: value if key == "WORLD_TASK_ID" else "" for key, value in config.env.items()}
    return config.model_copy(update={"env": env})


class TaskDockerEnvironment(DockerEnvironment):
    def __init__(self, *, task_env_config: EnvironmentConfig, **kwargs):
        super().__init__(task_env_config=agent_config(task_env_config), **kwargs)
