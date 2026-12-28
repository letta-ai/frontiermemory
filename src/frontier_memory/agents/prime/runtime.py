"""Install and configure Prime Agent and its Python kernel in a Harbor environment."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.task.config import MCPServerConfig

PRIME_VERSION = "0.10.7"  # stable release: Prime Agent, dream and actor
PRIME_SHA256 = {
    "x64": "a14141f82aebc88c98f0bc9c78a3def758c5c9d8851acdddcacae1ea337bd600",
    "arm64": "2fdaff57954552d3d638b6ca5fc832af7b336aed1b34a680758844cf93203167",
}
# Use the versioned release and verify the asset against its pinned digest.
PRIME_RELEASE = f"https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v{PRIME_VERSION}"
UV_VERSION = "0.11.21"
REMOTE = "/opt/frontier-memory-prime"
PRIME_BIN = f"{REMOTE}/prime-agent-{PRIME_VERSION}/prime-agent"
UV_BIN_DIR = f"{REMOTE}/bin"
AGENT_DIR = "$HOME/.prime/agent"
KERNEL_PYTHON = f"{AGENT_DIR}/kernel-venv/bin/python"
BUNDLED_KERNEL_SKILLS = (
    ("agent-message", "agent_message"),
    ("agent-observe", "agent_observe"),
    ("attach-image", "attach_image"),
    ("compact", "compact"),
    ("edit", "edit"),
    ("goal", "goal"),
    ("refine", "refine"),
    ("rlm-heartbeat", "rlm_heartbeat"),
)
MODELS_DIR = Path(__file__).parent / "models"
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
# Telemetry posts to api.primeintellect.ai; bundled web search is a hosted tool.
BASE_SETTINGS: dict[str, Any] = {
    "telemetry": {"enabled": False},
    "bundledSkills": {"websearch": False},
}


def thinking_level(effort: str | None) -> str | None:
    """FrontierMemory's reasoning effort as Prime's ``--thinking`` level (``none`` is ``off``)."""
    if effort is None:
        return None
    level = "off" if effort == "none" else effort
    if level not in THINKING_LEVELS:
        raise ValueError(
            f"Prime has no thinking level {effort!r}; use one of {', '.join(THINKING_LEVELS)}"
        )
    return level


def provider_key(model: str) -> tuple[str, str]:
    provider, _, model_id = (model or "").partition("/")
    if provider not in PROVIDER_KEYS or not model_id:
        raise ValueError("Prime needs anthropic/<model> or openai/<model>")
    return provider, PROVIDER_KEYS[provider]


def model_catalog(
    model: str, thinking: str | None, *, required: bool
) -> dict[str, Any] | None:
    """The pinned Prime ``models.json`` for ``model``, checked against ``thinking``.

    Without it, Prime 0.10.x can treat these models as non-reasoning and silently
    clamp a requested level to ``off``.
    """
    path = MODELS_DIR / f"{model.replace('/', '-')}.json"
    if not path.is_file():
        if required:
            raise ValueError(
                f"no pinned Prime model catalog for {model} (have: "
                f"{', '.join(sorted(p.stem for p in MODELS_DIR.glob('*.json')))})"
            )
        return None
    provider, model_id = model.split("/", 1)
    catalog = json.loads(path.read_text())
    entry = next(
        (
            item
            for item in catalog.get("providers", {}).get(provider, {}).get("models", [])
            if isinstance(item, dict) and item.get("id") == model_id
        ),
        None,
    )
    if (
        entry is None
        or entry.get("reasoning") is not True
        or not isinstance(entry.get("thinkingLevelMap"), dict)
    ):
        raise ValueError(f"Prime model catalog lacks reasoning metadata for {model}")
    mapping = entry["thinkingLevelMap"]
    if thinking is not None:
        if thinking in mapping:
            wire = mapping[thinking]
            if not isinstance(wire, str):
                raise ValueError(
                    f"{model} does not support Prime thinking level {thinking!r}"
                )
        elif thinking == "off":
            wire = None  # an absent off entry permits disabling reasoning
        elif thinking in {"minimal", "low", "medium", "high"}:
            wire = thinking
        else:
            raise ValueError(
                f"{model} does not support Prime thinking level {thinking!r}"
            )
    else:
        wire = None
    return {"catalog": catalog, "file": path.name, "expected_wire_effort": wire}


def settings(mcp_servers: list[MCPServerConfig] | None = None) -> dict[str, Any]:
    """Prime ``settings.json``: telemetry and web search off, plus the task's MCP servers."""
    servers: dict[str, Any] = {}
    for server in mcp_servers or []:
        if server.name in servers:
            raise ValueError(f"duplicate Prime MCP server: {server.name}")
        if server.transport == "streamable-http" and server.url:
            servers[server.name] = {"type": "http", "url": server.url}
        elif server.transport == "stdio" and server.command:
            servers[server.name] = {
                "type": "stdio",
                "command": server.command,
                "args": list(server.args),
            }
        else:
            raise ValueError(
                f"unsupported Prime MCP server transport: {server.transport}"
            )
    return {**BASE_SETTINGS, **({"mcpServers": servers} if servers else {})}


def install_command() -> str:
    """Root: download and verify the pinned release, and install the pinned uv."""
    return (
        "set -eu; "
        'case "$(uname -m)" in x86_64|amd64) arch=x64; sum='
        + PRIME_SHA256["x64"]
        + ";; "
        "aarch64|arm64) arch=arm64; sum=" + PRIME_SHA256["arm64"] + ";; "
        '*) echo "unsupported architecture: $(uname -m)" >&2; exit 1;; esac; '
        f"mkdir -p {REMOTE}/prime-agent-{PRIME_VERSION} {UV_BIN_DIR}; "
        f"tarball={REMOTE}/prime-agent-{PRIME_VERSION}-linux-$arch.tar.gz; "
        f'curl -fsSL {PRIME_RELEASE}/prime-agent-{PRIME_VERSION}-linux-$arch.tar.gz -o "$tarball"; '
        'echo "$sum  $tarball" | sha256sum -c -; '
        f'tar -xzf "$tarball" -C {REMOTE}/prime-agent-{PRIME_VERSION}; rm -f "$tarball"; '
        f"curl -fsSL https://astral.sh/uv/{UV_VERSION}/install.sh | "
        f"env UV_UNMANAGED_INSTALL={UV_BIN_DIR} INSTALLER_NO_MODIFY_PATH=1 sh; "
        f"chmod -R a+rX {REMOTE}; "
        f'test "$({PRIME_BIN} --version | tail -n 1)" = {PRIME_VERSION}'
    )


# Prime 0.10.7 looks for uv only on PATH or at PRIME_AGENT_UV_BIN_DIR, so a link in
# ~/.local/bin alone is not enough when that directory is off PATH. Exec env values are not
# shell-expanded, so PATH is extended by this prefix on each command instead of in agent_env().
UV_PATH_EXPORT = f'export PATH="{UV_BIN_DIR}:$HOME/.local/bin:$PATH"; '


def agent_env(**extra: str) -> dict[str, str]:
    """Environment for every Prime command run as the agent user."""
    return {"PI_SKIP_VERSION_CHECK": "1", "PRIME_AGENT_UV_BIN_DIR": UV_BIN_DIR, **extra}


def bootstrap_command() -> str:
    """Build the kernel and install its advertised native skills before going offline.

    Prime finds the pinned uv through ``PRIME_AGENT_UV_BIN_DIR`` and ``UV_PATH_EXPORT``; the
    ``~/.local/bin`` links cover tools that look only there.
    """
    packages = " ".join(
        shlex.quote(str(Path(PRIME_BIN).parent / "skills" / name))
        for name, _ in BUNDLED_KERNEL_SKILLS
    )
    imports = "import " + ", ".join(module for _, module in BUNDLED_KERNEL_SKILLS)
    return (
        f'{UV_PATH_EXPORT}set -eu; mkdir -p "$HOME/.local/bin"; ln -sf {UV_BIN_DIR}/uv "$HOME/.local/bin/uv"; '
        f'ln -sf {UV_BIN_DIR}/uvx "$HOME/.local/bin/uvx"; {PRIME_BIN} --prime-agent-bootstrap; '
        f'{UV_BIN_DIR}/uv pip install --python "{KERNEL_PYTHON}" {packages}; '
        f'"{KERNEL_PYTHON}" -c {shlex.quote(imports)}'
    )


def seed_file_command(staged: str, name: str) -> str:
    """Agent user: move a staged upload into the Prime agent dir and record its SHA-256."""
    return (
        f'set -eu; mkdir -p "{AGENT_DIR}/$(dirname {shlex.quote(name)})" /logs/agent/prime-agent; '
        f'mv {shlex.quote(staged)} "{AGENT_DIR}/{name}"; chmod 600 "{AGENT_DIR}/{name}"; '
        f'sha256sum "{AGENT_DIR}/{name}" | cut -d" " -f1 > '
        f"/logs/agent/prime-agent/{name.replace('/', '_')}.sha256"
    )


def copy_child_sessions_command(sessions_dir: str) -> str:
    """Agent user: ``prime_refine.copy_child_sessions`` in shell, for task images without Python."""
    # POSIX sh + find works with BSD cp and in images without Python or GNU tar.
    copy = (
        'set -e; dest=$1; shift; for src do '
        'mkdir -p "$dest/${src%/*}"; cp "$src" "$dest/$src"; done'
    )
    return (
        f'cd "{AGENT_DIR}/session-artifacts" 2>/dev/null || exit 0; '
        'find . -name "*.jsonl" ! -name semantic-edges.jsonl -type f '
        f"-exec sh -c {shlex.quote(copy)} sh {shlex.quote(sessions_dir + '/children')} {{}} +"
    )


async def install_prime(
    agent: BaseInstalledAgent,
    environment: BaseEnvironment,
    *,
    models: dict[str, Any] | None,
    mcp_servers: list[MCPServerConfig] | None = None,
) -> None:
    """Install Prime, build its kernel, and seed ``settings.json`` and ``models.json``."""
    await agent.ensure_system_dependencies(
        environment, ("curl", "ca_certificates", "tar", "coreutils")
    )
    await agent.exec_as_root(environment, command=install_command(), timeout_sec=600)
    files = {"settings.json": settings(mcp_servers)}
    if models is not None:
        files["models.json"] = models
    for name, content in files.items():
        staged = f"/tmp/frontier-memory-prime-{name}"
        await agent._upload_config_text(
            environment,
            content=json.dumps(content, indent=2),
            remote_path=staged,
            filename=name,
        )
        await agent.exec_as_agent(environment, command=seed_file_command(staged, name))
    await agent.exec_as_agent(
        environment, command=bootstrap_command(), env=agent_env(), timeout_sec=900
    )
