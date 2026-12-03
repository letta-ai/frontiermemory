import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from test_prime_refine import SKILL, entry, state, write_sessions, write_skill

from frontier_memory.agents.prime import runtime
from frontier_memory.agents.prime.dream_agent import PrimeRefine
from frontier_memory.agents.prime.task_agent import PrimeTask


def prime_memory(root: Path, *, skills: bool = True) -> Path:
    root.mkdir(parents=True)
    harness = state(prompt=[entry("prompt", "p")], skill=[SKILL] if skills else [])
    (root / "harness_state.json").write_text(json.dumps(harness))
    (root / "MEMORY.md").write_text("# index\n")
    if skills:
        write_skill(root / "skills", "word-count")
    return root


class FakeEnvironment:
    default_user = "agent"

    def __init__(self):
        self.calls = []

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        self.calls.append(("exec", user, command, env or {}))
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def upload_file(self, source, target):
        self.calls.append(
            ("upload", None, str(target), {"text": Path(source).read_text()})
        )

    async def download_dir(self, source, target):
        self.calls.append(("download_dir", None, str(source), {}))
        write_sessions(Path(target))

    async def upload_dir(self, source, target):
        self.calls.append(("upload_dir", None, str(target), {"source": str(source)}))


def agent(tmp_path, cls=PrimeTask, model="openai/gpt-6-sol", **kwargs):
    return cls(logs_dir=tmp_path / "logs", model_name=model, **kwargs)


def test_effort_maps_to_a_catalog_checked_thinking_level(tmp_path):
    task = agent(tmp_path, reasoning_effort="max")
    assert task._thinking == "max" and task._models["expected_wire_effort"] == "max"
    assert runtime.thinking_level("none") == "off"
    with pytest.raises(ValueError, match="no thinking level"):
        runtime.thinking_level("extreme")
    with pytest.raises(ValueError, match="no pinned Prime model catalog"):
        agent(tmp_path, model="openai/gpt-5.5")
    with pytest.raises(ValueError, match="anthropic/<model> or openai/<model>"):
        agent(tmp_path, model="deepseek/v4")
    with pytest.raises(ValueError, match=f"pinned {runtime.PRIME_VERSION}"):
        agent(tmp_path, version="0.10.0")
    assert agent(tmp_path, cls=PrimeRefine, model="openai/gpt-5.5")._models is None


@pytest.mark.parametrize(
    "setup, error",
    [
        (
            lambda d: (d.mkdir(), (d / "MEMORY.md").write_text("# notes\n")),
            "no harness_state.json",
        ),
        (lambda d: (d.mkdir(), (d / ".hidden").write_text("x")), "invalid memory"),
        (
            lambda d: (prime_memory(d), __import__("shutil").rmtree(d / "skills")),
            "no matching skill package",
        ),
    ],
)
def test_memory_that_prime_could_not_load_fails_before_any_container(
    tmp_path, setup, error
):
    setup(tmp_path / "memory")
    with pytest.raises(ValueError, match=error):
        agent(tmp_path, memory_dir=str(tmp_path / "memory"))


def test_install_seeds_the_harness_and_installs_skills_during_setup(tmp_path):
    task = agent(
        tmp_path,
        reasoning_effort="max",
        memory_dir=str(prime_memory(tmp_path / "memory")),
    )
    environment = FakeEnvironment()
    asyncio.run(task.install(environment))
    commands = [command for kind, _, command, _ in environment.calls if kind == "exec"]
    uploads = {
        target: extra
        for kind, _, target, extra in environment.calls
        if kind == "upload"
    }
    install = next(c for c in commands if "sha256sum -c" in c)
    assert (
        runtime.PRIME_SHA256["x64"] in install
        and f"uv/{runtime.UV_VERSION}/install.sh" in install
    )
    assert (
        f"releases/download/v{runtime.PRIME_VERSION}/prime-agent-{runtime.PRIME_VERSION}-linux-$arch.tar.gz"
        in install
    ) and "/nightly/" not in install
    bootstrap = next(c for c in commands if "--prime-agent-bootstrap" in c)
    assert f'ln -sf {runtime.UV_BIN_DIR}/uv "$HOME/.local/bin/uv"' in bootstrap
    assert bootstrap.index(
        f'export PATH="{runtime.UV_BIN_DIR}:$HOME/.local/bin:$PATH"; '
    ) < bootstrap.index("--prime-agent-bootstrap")
    bootstrap_env = next(
        extra
        for kind, _, c, extra in environment.calls
        if kind == "exec" and c == bootstrap
    )
    assert bootstrap_env["PRIME_AGENT_UV_BIN_DIR"] == runtime.UV_BIN_DIR
    assert next(
        i for i, c in enumerate(commands) if '/settings.json"' in c
    ) < commands.index(bootstrap)
    settings = json.loads(uploads["/tmp/frontier-memory-prime-settings.json"]["text"])
    assert settings == {
        "telemetry": {"enabled": False},
        "bundledSkills": {"websearch": False},
    }
    assert json.loads(uploads["/tmp/frontier-memory-prime-models.json"]["text"])[
        "providers"
    ]["openai"]
    assert (
        uploads["/tmp/frontier-memory-prime-harness_state.json"]["text"]
        == (tmp_path / "memory" / "harness_state.json").read_text()
    )
    assert any('"$HOME/.prime/agent/harness/harness_state.json"' in c for c in commands)
    skill_install = next(
        c for c in commands if "uv pip install" in c and "--editable " in c
    )
    assert '--editable "$HOME/.prime/agent/skills/word-count"' in skill_install
    assert skill_install.index(runtime.UV_PATH_EXPORT) < skill_install.index(
        "uv pip install"
    )
    assert (
        "upload_dir",
        None,
        "/tmp/frontier-memory-prime-skills",
        {"source": str(tmp_path / "memory" / "skills")},
    ) in environment.calls


def test_no_memory_starts_from_an_empty_harness(tmp_path):
    environment = FakeEnvironment()
    asyncio.run(agent(tmp_path).install(environment))
    state = json.loads(
        next(
            extra["text"]
            for kind, _, target, extra in environment.calls
            if target.endswith("harness_state.json")
        )
    )
    assert not any(state["entries"].values())
    assert not any(kind == "upload_dir" for kind, *_ in environment.calls)


def test_run_is_offline_and_exports_a_trajectory_even_after_failure(tmp_path):
    from test_prime_refine import EVENTS

    task = agent(tmp_path, reasoning_effort="max")
    task._get_env = lambda name: "sk-test" if name == "OPENAI_API_KEY" else None

    class Env(FakeEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            await super().exec(command, user, env, cwd, timeout_sec)
            if "--print" in command:
                return SimpleNamespace(return_code=1, stdout="", stderr="boom")
            return SimpleNamespace(
                return_code=0,
                stdout=EVENTS if command.startswith("cat ") else "",
                stderr="",
            )

    environment = Env()
    context = SimpleNamespace(metadata=None)
    with pytest.raises(NonZeroAgentExitCodeError, match="boom"):
        asyncio.run(task.run("Fix the bug.", environment, context))
    _, _, command, env = next(
        call for call in environment.calls if "--print" in call[2]
    )
    assert (
        "--offline" in command
        and "--thinking max" in command
        and '-- "$HARBOR_INSTRUCTION"' in command
    )
    assert (
        env["UV_OFFLINE"] == "1"
        and env["HARBOR_INSTRUCTION"] == "Fix the bug."
        and env["OPENAI_API_KEY"] == "sk-test"
    )
    assert command.index(runtime.UV_PATH_EXPORT) < command.index("--print")
    assert env["PRIME_AGENT_UV_BIN_DIR"] == runtime.UV_BIN_DIR
    commands = [call[2] for call in environment.calls]
    copy = next(i for i, c in enumerate(commands) if "session-artifacts" in c)
    assert copy < next(
        i for i, c in enumerate(commands) if c.endswith("/prime-agent/sessions")
    )
    assert (
        json.loads((tmp_path / "logs" / "trajectory.json").read_text())["steps"][-1][
            "message"
        ]
        == "Done."
    )
    context = SimpleNamespace(
        metadata=None,
        n_input_tokens=None,
        n_cache_tokens=None,
        n_output_tokens=None,
        cost_usd=None,
    )
    task.populate_context_post_run(context)
    assert context.n_input_tokens == 18 and context.metadata["frontier_memory_prime"][
        "thinking_levels"
    ] == ["max"]
    assert context.metadata["frontier_memory_prime"]["sessions"] == 2
    assert context.metadata["frontier_memory"] is None


def test_mcp_servers_become_prime_settings():
    servers = [
        SimpleNamespace(
            name="world",
            transport="streamable-http",
            url="http://mcp:8000/mcp",
            command=None,
            args=[],
        ),
        SimpleNamespace(
            name="local", transport="stdio", url=None, command="node", args=["s.js"]
        ),
    ]
    assert runtime.settings(servers)["mcpServers"] == {
        "world": {"type": "http", "url": "http://mcp:8000/mcp"},
        "local": {"type": "stdio", "command": "node", "args": ["s.js"]},
    }
    with pytest.raises(ValueError, match="duplicate"):
        runtime.settings(servers + servers[:1])


@pytest.mark.parametrize(
    ("model", "endpoint", "api"),
    [
        ("anthropic/claude-opus-5", "https://api.anthropic.com", "anthropic-messages"),
        (
            "anthropic/claude-opus-5-5",
            "https://api.anthropic.com",
            "anthropic-messages",
        ),
        ("openai/gpt-6-sol", "https://api.openai.com/v1", "openai-responses"),
        ("openai/gpt-6.1-sol", "https://api.openai.com/v1", "openai-responses"),
    ],
)
def test_catalog_seeds_the_requested_direct_provider_model(model, endpoint, api):
    provider, model_id = model.split("/")
    seed = runtime.model_catalog(model, "max", required=True)
    assert seed["expected_wire_effort"] == "max"
    providers = seed["catalog"]["providers"]
    assert list(providers) == [provider]
    (entry,) = providers[provider]["models"]
    assert (entry["id"], entry["baseUrl"], entry["api"], entry["reasoning"]) == (
        model_id,
        endpoint,
        api,
        True,
    )
