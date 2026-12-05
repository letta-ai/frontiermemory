import asyncio
import runpy
import shlex
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from frontier_memory.agents.hermes import REMOTE, HermesLearn, MemoryHermes


@pytest.mark.parametrize("adapter", [HermesLearn, MemoryHermes])
def test_gpt_62_sol_install_patches_hermes_registries(tmp_path, monkeypatch, adapter):
    agent = adapter(
        logs_dir=tmp_path / "logs",
        model_name="openai/gpt-6.2-sol",
        reasoning_effort="max",
    )
    exec_as_root = AsyncMock()
    monkeypatch.setattr(agent, "exec_as_root", exec_as_root)
    monkeypatch.setattr(agent, "ensure_system_dependencies", AsyncMock())
    environment = AsyncMock()
    asyncio.run(agent.install(environment))

    setup, patch = exec_as_root.await_args_list
    assert "checkout --detach FETCH_HEAD" in setup.kwargs["command"]
    python, flag, script, source = shlex.split(patch.kwargs["command"])
    assert (python, flag, source) == (
        f"{REMOTE}/venv/bin/python",
        "-c",
        f"{REMOTE}/source",
    )

    # Minimal copies of the affected declarations at the pinned revision.
    registry = tmp_path / "agent"
    registry.mkdir()
    effort_file = registry / "reasoning_effort.py"
    effort_file.write_text(
        'GPT6_TIER_PREFIXES: tuple[str, ...] = ("gpt-6-sol", "gpt-6-luna")\n'
        'NO_DISABLE_TIER_PREFIXES: tuple[str, ...] = ("gpt-6.1-sol",)\n'
    )
    context_file = registry / "model_metadata.py"
    context_file.write_text(
        'DEFAULT_CONTEXT_LENGTHS = {\n    "gpt-6.1-sol": 1050000,\n}\n'
    )
    for _ in range(2):
        subprocess.run([sys.executable, flag, script, str(tmp_path)], check=True)

    efforts = runpy.run_path(str(effort_file))
    assert efforts["GPT6_TIER_PREFIXES"] == ("gpt-6-sol", "gpt-6-luna")
    assert efforts["NO_DISABLE_TIER_PREFIXES"] == ("gpt-6.1-sol", "gpt-6.2-sol")
    assert runpy.run_path(str(context_file))["DEFAULT_CONTEXT_LENGTHS"] == {
        "gpt-6.1-sol": 1_050_000,
        "gpt-6.2-sol": 1_050_000,
    }
