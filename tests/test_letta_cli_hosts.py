import json
import shlex
from pathlib import Path

import pytest

from frontier_memory.cli import main


@pytest.mark.parametrize("options,base_url,expected", [
    ([], None, ["api.letta.com"]),
    (["--ak", "backend=local"], None, ["openrouter.ai"]),
    (["--ak", "backend=local", "--ak", "allowed_worker_models=anthropic/a,openrouter/b"],
     None, ["api.anthropic.com", "openrouter.ai"]),
    (["--ak", "backend=local", "--ak", 'allowed_worker_models=["anthropic/a"]'],
     "https://Proxy.example:8443/v1", ["api.anthropic.com", "proxy.example"]),
    (["--ak", "backend=local", "--allow-host", "explicit.example"], None, ["explicit.example"]),
])
def test_letta_dream_hosts(tmp_path, monkeypatch, capsys, options, base_url, expected):
    monkeypatch.delenv("LETTA_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    if base_url:
        monkeypatch.setenv("OPENROUTER_BASE_URL", base_url)
    corpus = Path(__file__).resolve().parents[1] / "smoke/corpus"
    assert main([
        "generate-memory", "--corpus", str(corpus), "--build-dir", str(tmp_path / "build"),
        "--harness", "letta", "-m", "openrouter/deepseek/deepseek-v4.1-flash",
        "--dry-run", *options,
    ]) == 0
    plan, command = capsys.readouterr().err.splitlines()
    assert json.loads(plan)["allowed_hosts"] == expected
    argv = shlex.split(command)
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--allow-agent-host"] == expected
