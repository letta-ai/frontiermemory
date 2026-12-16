import asyncio
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.trajectories import Trajectory

from frontier_memory.agents.letta import dynamic_dream, letta_api
from frontier_memory.agents.letta.dream_agent import (
    LETTA_CODE_TGZ,
    REMOTE,
    RUNNER_PACKAGE,
    TRAJECTORY_VERSION,
    LettaDream,
)
from frontier_memory.agents.letta.letta_api import (
    LETTA_CODE_VERSION,
    MAX_MEMORY_FILE_CHARACTERS,
    TSX_VERSION,
    api_host,
)
from frontier_memory.memory import check_memory

RUNNER_KEY = "runner-secret"
# A stand-in for `letta dream`: one agent that commits its memory and runs one Workflow.
FAKE_LETTA = r"""#!/usr/bin/env python3
import json, os, subprocess, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print("0.34.78 (Letta Code)"); sys.exit(0)
if args == ["dream", "--help"]:
    print(os.environ.get("FAKE_DREAM_HELP", "Usage: letta dream [options] <dir>")); sys.exit(0)
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"args": args, "autoupdater": os.environ.get("DISABLE_AUTOUPDATER"),
                          "key": os.environ.get("LETTA_API_KEY")}) + "\n")
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "hang":
    time.sleep(60)
if mode == "crash":
    print("Error: 401 Unauthorized", file=sys.stderr); sys.exit(1)
config = os.path.join(os.environ["HOME"], ".letta")
memory = os.path.join(config, "agents", "agent-dream", "memory")
os.makedirs(memory)
git = lambda *a: subprocess.run(["git", "-C", memory, *a], check=True, capture_output=True)
git("init", "-q")
files = {"MEMORY.md": "# Memory\n\nRun the tests before committing.\n", "notes/testing.md": "Use pytest -q.\n",
         "skills/review/SKILL.md": "---\nname: review\n---\n" + "x" * 25000, ".skills/stray/SKILL.md": "stray\n"}
for name, text in files.items():
    os.makedirs(os.path.dirname(os.path.join(memory, name)) or memory, exist_ok=True)
    open(os.path.join(memory, name), "w").write(text)
git("add", "-A"); git("-c", "user.name=d", "-c", "user.email=d@x", "commit", "-qm", "dream")
open(os.path.join(memory, "uncommitted.md"), "w").write("lost\n")
execution = os.path.join(config, "workflows", "executions", "wf-abc")
os.makedirs(execution)
with open(os.path.join(execution, "journal.jsonl"), "w") as journal:
    for entry in ({"kind": "agent_started", "callIndex": 0, "conversationId": "conv-w1"},
                  {"kind": "agent_started", "callIndex": 1, "conversationId": "conv-w2"},
                  {"callIndex": 0, "label": "a", "prompt": "p",
                   "outcome": {"conversationId": "conv-w1", "failed": False, "costUsd": 1.25, "totalTokens": 1000}},
                  {"callIndex": 1, "label": "b", "prompt": "p", "outcome": {"failed": True, "costUsd": 0.5, "totalTokens": 200}},
                  {"kind": "decision", "model": "m", "cost": 0.25, "calibrated": True, "valid": True, "totalTokens": 50}):
        journal.write(json.dumps(entry) + "\n")
    journal.write("not json\n")
if "--budget-usd" in args:
    with open(os.path.join(os.environ["TMPDIR"], f"letta-dream-spend-{os.getpid()}.json"), "w") as spend:
        json.dump({"spent_usd": 4.5, "limit_usd": 10, "agent_usd": 2.5, "workflow_usd": 2.0}, spend)
if mode == "budget":
    print("Run cost budget reached ($10.01 spent of $10)", file=sys.stderr); sys.exit(1)
print("warning: something on stdout first")
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "duration_ms": 1234, "num_turns": 7,
                  "result": "Memory written.", "agent_id": "agent-dream", "conversation_id": "conv-1",
                  "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cached_input_tokens": 80}}, indent=2))
"""


OPUS, DEEPSEEK, ASTRA = (
    "anthropic/claude-opus-5-5",
    "lc-openrouter/deepseek/deepseek-v4.1-flash",
    "openai/gpt-6.2-astra",
)
# The Letta API objects the driver reads: the dream's conversation and agent, and each worker's conversation.
SAME_MODEL_API = {
    "/v1/conversations/conv-1": {"model": OPUS},
    "/v1/agents/agent-dream": {"model": OPUS},
    "/v1/conversations/conv-w1": {"model": OPUS},
    "/v1/conversations/conv-w2": {"model": OPUS},
}


def run_driver(
    tmp_path,
    monkeypatch,
    *,
    mode="ok",
    model="anthropic/claude-opus-5-5",
    extra=(),
    timeout="600",
    api=SAME_MODEL_API,
):
    reads = []

    def get(path):
        reads.append(path)
        if path not in api:
            raise RuntimeError(f"Letta API GET {path} returned HTTP 404")
        return api[path]

    monkeypatch.setattr(dynamic_dream, "api_getter", lambda env: get)
    fake = tmp_path / "bin" / "letta"
    fake.parent.mkdir()
    fake.write_text(FAKE_LETTA.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LETTA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DISABLE_AUTOUPDATER", raising=False)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setenv("FAKE_MODE", mode)
    monkeypatch.setenv("LETTA_API_KEY", RUNNER_KEY)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "t0001.jsonl").write_text('{"type": "user_message", "text": "hi"}\n')
    output = tmp_path / "memory"
    output.mkdir()
    logs = tmp_path / "logs"
    code = dynamic_dream.main(
        [
            "--letta",
            str(fake),
            "--model",
            model,
            *extra,
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--work",
            str(tmp_path / "work"),
            "--logs",
            str(logs),
            "--result",
            str(logs / "result.json"),
            "--trajectory",
            str(logs / "trajectory.json"),
            "--timeout",
            timeout,
        ]
    )
    result = json.loads((logs / "result.json").read_text())
    log = tmp_path / "calls.jsonl"
    calls = (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )
    return code, result, calls, output, logs


# Command and effort ------------------------------------------------------------------


def test_command_is_dynamic_json_on_the_evidence_with_the_model():
    assert dynamic_dream.dream_command(
        letta="letta",
        inputs=Path("/evidence/inputs"),
        model="anthropic/claude-opus-5-5",
        reasoning_effort="max",
        budget_usd=150.0,
    ) == [
        "letta",
        "dream",
        "/evidence/inputs",
        "--model",
        "anthropic/claude-opus-5-5",
        "--output-format",
        "json",
        "--reasoning-effort",
        "max",
        "--budget-usd",
        "150",
    ]


@pytest.mark.parametrize(
    "model, effort, flag",
    [
        (
            "anthropic/claude-opus-5-5",
            "max",
            ["--reasoning-effort", "max"],
        ),  # handles carry no tier
        (
            "openrouter/qwen/qwen-model-max",
            "high",
            ["--reasoning-effort", "high"],
        ),  # "-max" is the model's name here
        (
            "sonnet-5.5",
            "xhigh",
            ["--reasoning-effort", "xhigh"],
        ),  # a catalog ID without a tier
        (
            "opus-5.5-1m-max",
            None,
            [],
        ),  # the tier is the effort: nothing that could downgrade it
        ("opus-5.5-1m-max", "max", []),
        ("anthropic/claude-opus-5-5", None, []),
    ],
)
def test_reasoning_effort_is_passed_only_where_the_model_has_no_tier(
    model, effort, flag
):
    assert dynamic_dream.effort_flag(model, effort) == flag
    command = dynamic_dream.dream_command(
        letta="letta", inputs=Path("/e"), model=model, reasoning_effort=effort
    )
    assert command == [
        "letta",
        "dream",
        "/e",
        "--model",
        model,
        "--output-format",
        "json",
        *flag,
    ]


def test_an_effort_that_contradicts_the_catalog_tier_is_refused():
    with pytest.raises(
        ValueError, match="opus-5.5-1m-max already sets max effort.*opus-5.5-1m-high"
    ):
        dynamic_dream.effort_flag("opus-5.5-1m-max", "high")


# The container driver -----------------------------------------------------------------


def test_driver_exports_committed_memory_and_records_usage_and_spend(
    tmp_path, monkeypatch
):
    code, result, calls, output, logs = run_driver(
        tmp_path, monkeypatch, extra=["--reasoning-effort", "max", "--budget-usd", "10"]
    )
    assert code == 0, result["error"]
    assert calls[0]["args"] == [
        "dream",
        str(tmp_path / "inputs"),
        "--model",
        "anthropic/claude-opus-5-5",
        "--output-format",
        "json",
        "--reasoning-effort",
        "max",
        "--budget-usd",
        "10",
    ]
    assert calls[0]["autoupdater"] == "1" and calls[0]["key"] == RUNNER_KEY
    # Committed HEAD only, no dot paths, and the folder index MemFS needs.
    assert result["memory_files"] == [
        "MEMORY.md",
        "notes/MEMORY.md",
        "notes/testing.md",
        "skills/review/SKILL.md",
    ]
    assert result["uncommitted"] == ["?? uncommitted.md"]
    assert result["dropped_dot_paths"] == [".skills/stray/SKILL.md"]
    assert result["generated_indexes"] == ["notes/MEMORY.md"]
    # skills/ is exempt from MemFS's per-file limit, as on main (#90).
    assert (
        len((output / "skills/review/SKILL.md").read_text())
        > MAX_MEMORY_FILE_CHARACTERS
    )
    assert result["memfs_problems"] == []
    assert check_memory(output)["ok"]
    assert (result["agent_id"], result["conversation_id"], result["num_turns"]) == (
        "agent-dream",
        "conv-1",
        7,
    )
    assert result["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_input_tokens": 80,
    }
    assert (
        result["letta_code"] == "0.34.78 (Letta Code)" and result["n_trajectories"] == 1
    )
    assert result["workflows"] == {
        "executions": 1,
        "agent_calls": 2,
        "failed_agent_calls": 1,
        "decisions": 1,
        "cost_usd": 2.0,
        "total_tokens": 1250,
    }
    assert (
        result["spend"]["spent_usd"] == 4.5
        and result["cost_usd"] == 4.5
        and result["worker_cost_usd"] == 2.0
    )
    assert (logs / dynamic_dream.WORKFLOWS_LOG / "wf-abc" / "journal.jsonl").is_file()
    # Workers inherited the dream's model; decide()'s fixed judge is reported, not checked.
    assert (
        result["worker_models"] == [OPUS] and result["disallowed_worker_models"] == []
    )
    assert result["allowed_worker_models"] == [OPUS] and result["decision_models"] == [
        "m"
    ]
    assert result["worker_conversation_models"] == {"conv-w1": OPUS, "conv-w2": OPUS}
    trajectory = Trajectory.model_validate(
        json.loads((logs / "trajectory.json").read_text())
    )
    assert trajectory.steps[-1].message == "Memory written."


@pytest.mark.parametrize(
    "help_text, ok",
    [
        (
            "Usage: letta dream <trajectories-dir> [options]\n  --budget-usd <n>  Optional spending limit",
            True,
        ),
        # What npm 0.34.77 prints for `letta dream --help`: the general help, exit 0.
        (
            "Letta Code is a general purpose CLI for interacting with Letta agents\n\nUSAGE\n  letta [options]",
            False,
        ),
        ("", False),
    ],
)
def test_letta_dream_is_recognized_by_its_usage_line(help_text, ok):
    assert dynamic_dream.has_letta_dream(help_text) is ok


def test_tiered_model_runs_without_an_effort_flag_and_cost_is_unknown_without_a_budget(
    tmp_path, monkeypatch
):
    code, result, calls, _, _ = run_driver(
        tmp_path, monkeypatch, model="opus-5.5-1m-max"
    )
    assert code == 0, result["error"]
    assert (
        "--reasoning-effort" not in calls[0]["args"] and result["model_tier"] == "max"
    )
    assert (
        result["spend"] is None
        and result["cost_usd"] is None
        and result["worker_cost_usd"] == 2.0
    )


# Worker models ---------------------------------------------------------------------------


def test_catalog_id_dream_allows_workers_on_the_handle_it_resolved_to(
    tmp_path, monkeypatch
):
    code, result, _, _, _ = run_driver(tmp_path, monkeypatch, model="opus-5.5-1m-max")
    assert code == 0, result["error"]
    assert result["dreamer_handle"] == OPUS
    assert result["allowed_worker_models"] == [OPUS, "opus-5.5-1m-max"]
    assert (
        result["worker_models"] == [OPUS] and result["disallowed_worker_models"] == []
    )


# A DeepSeek dream whose Workflow script put workers on Opus and Astra.
ROGUE_API = {
    "/v1/conversations/conv-1": {"model": DEEPSEEK},
    "/v1/conversations/conv-w1": {"model": OPUS},
    "/v1/conversations/conv-w2": {"model": ASTRA},
}


def test_workers_on_another_model_fail_the_dream(tmp_path, monkeypatch):
    code, result, _, output, _ = run_driver(
        tmp_path, monkeypatch, model="deepseek-v4-1-flash", api=ROGUE_API
    )
    assert code == 1 and not result["ok"]
    assert result["dreamer_handle"] == DEEPSEEK
    assert result["worker_models"] == [OPUS, ASTRA]
    assert result["disallowed_worker_models"] == [OPUS, ASTRA]
    assert (
        f"Workflow workers ran on models not allowed: {[OPUS, ASTRA]}"
        in result["error"]
    )
    assert (output / "MEMORY.md").is_file()  # still exported, for inspection


def test_allowed_worker_models_replaces_the_default_set(tmp_path, monkeypatch):
    allowed = f"{ASTRA}, {OPUS}"
    code, result, calls, _, _ = run_driver(
        tmp_path,
        monkeypatch,
        model="deepseek-v4-1-flash",
        api=ROGUE_API,
        extra=["--allowed-worker-models", allowed],
    )
    assert code == 0, result["error"]
    assert "--allowed-worker-models" not in calls[0]["args"]
    assert (
        result["allowed_worker_models"] == [OPUS, ASTRA]
        and result["disallowed_worker_models"] == []
    )
    # Exactly that set: the dream's own model is not added to it.
    (tmp_path / "again").mkdir()
    code, result, _, _, _ = run_driver(
        tmp_path / "again",
        monkeypatch,
        model=OPUS,
        extra=["--allowed-worker-models", ASTRA],
    )
    assert code == 1 and result["disallowed_worker_models"] == [OPUS]


def test_allowed_worker_models_forwarded_to_cli_only_when_supported(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(
        "FAKE_DREAM_HELP",
        "Usage: letta dream [options] <dir>\n  --allowed-worker-models <models>",
    )
    # Newer LC + explicit allowlist -> flag forwarded to `letta dream`.
    (tmp_path / "with_flag").mkdir()
    code, result, calls, _, _ = run_driver(
        tmp_path / "with_flag",
        monkeypatch,
        model="deepseek-v4-1-flash",
        api=ROGUE_API,
        extra=["--allowed-worker-models", f"{ASTRA}, {OPUS}"],
    )
    assert code == 0, result["error"]
    idx = calls[0]["args"].index("--allowed-worker-models")
    assert calls[0]["args"][idx + 1] == f"{OPUS},{ASTRA}"

    # Newer LC + default (omitted) -> flag not passed (LC applies its own same-model default).
    (tmp_path / "default").mkdir()
    code, result, calls, _, _ = run_driver(tmp_path / "default", monkeypatch)
    assert code == 0, result["error"]
    assert "--allowed-worker-models" not in calls[0]["args"]


def test_a_worker_model_that_cannot_be_read_fails_the_dream(tmp_path, monkeypatch):
    api = {k: v for k, v in SAME_MODEL_API.items() if k != "/v1/conversations/conv-w2"}
    code, result, _, _, _ = run_driver(tmp_path, monkeypatch, api=api)
    assert (
        code == 1
        and "could not verify Workflow worker models: worker conv-w2" in result["error"]
    )


def test_a_journal_that_records_worker_models_needs_no_lookup(tmp_path):
    journal = tmp_path / "workflows" / "executions" / "wf-1" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(
        "\n".join(
            json.dumps(e)
            for e in (
                {"kind": "agent_started", "callIndex": 0, "conversationId": "conv-a"},
                {
                    "callIndex": 0,
                    "label": "a",
                    "prompt": "p",
                    "model": ASTRA,
                    "outcome": {"conversationId": "conv-a"},
                },
                {
                    "kind": "tool_call",
                    "toolName": "Read",
                    "isError": False,
                    "durationMs": 1,
                },
                {
                    "kind": "decision",
                    "model": "judge/m",
                    "calibrated": True,
                    "valid": True,
                    "totalTokens": 1,
                },
            )
        )
    )
    workers, decisions = dynamic_dream.workflow_workers(tmp_path)
    assert workers == {"conv-a": ASTRA} and decisions == ["judge/m"]
    checked = dynamic_dream.check_worker_models(
        model=OPUS,
        allowed=None,
        workers=workers,
        agent_id=None,
        conversation_id=None,
        get=lambda path: pytest.fail(path),
    )
    assert checked["disallowed_worker_models"] == [ASTRA]


def test_a_dream_without_workers_reads_nothing():
    checked = dynamic_dream.check_worker_models(
        model="opus-5.5-1m-max",
        allowed=None,
        workers={},
        agent_id="a",
        conversation_id="c",
        get=lambda path: pytest.fail(path),
    )
    assert checked["worker_models"] == [] and checked["worker_model_problems"] == []


@pytest.mark.parametrize(
    "record, handle",
    [
        ({"model": OPUS}, OPUS),
        (
            {
                "model": "claude-opus-5-5",
                "model_settings": {"provider_type": "anthropic"},
            },
            OPUS,
        ),
        (
            {
                "model": None,
                "llm_config": {
                    "model_endpoint_type": "openai",
                    "model": "gpt-6.2-astra",
                },
            },
            ASTRA,
        ),
        ({}, None),
    ],
)
def test_model_handle_follows_letta_code(record, handle):
    assert dynamic_dream.model_handle(record) == handle


@pytest.mark.parametrize(
    "value, models",
    [
        (None, None),
        (f"{OPUS}, {ASTRA},", [OPUS, ASTRA]),
        ([ASTRA, OPUS, OPUS], [OPUS, ASTRA]),
    ],
)
def test_allowed_worker_models_parses_a_list_or_commas(value, models):
    assert dynamic_dream.worker_models_list(value) == models


@pytest.mark.parametrize(
    "value, error", [(" , ", "empty"), ("opus-5.5-1m-max", "handles")]
)
def test_allowed_worker_models_must_be_handles(value, error):
    with pytest.raises(ValueError, match=error):
        dynamic_dream.worker_models_list(value)


def test_budget_stop_with_committed_memory_is_a_finished_dream(tmp_path, monkeypatch):
    code, result, _, output, _ = run_driver(
        tmp_path, monkeypatch, mode="budget", extra=["--budget-usd", "10"]
    )
    assert code == 0, result["error"]
    assert (
        result["budget_stop"]
        and result["returncode"] == 1
        and (output / "MEMORY.md").is_file()
    )


def test_failed_dream_is_not_ok_and_says_why(tmp_path, monkeypatch):
    code, result, _, output, _ = run_driver(tmp_path, monkeypatch, mode="crash")
    assert code == 1 and not result["ok"]
    assert (
        "exited 1: Error: 401 Unauthorized" in result["error"]
        and "no MemFS checkout" in result["error"]
    )
    assert list(output.iterdir()) == []


def test_timeout_stops_the_dream(tmp_path, monkeypatch):
    code, result, _, _, _ = run_driver(tmp_path, monkeypatch, mode="hang", timeout="1")
    assert (
        code == 1 and result["timed_out"] and "timed out after 1 s" in result["error"]
    )


def test_config_dir_follows_letta_config_dir():
    assert dynamic_dream.config_dir({"HOME": "/home/a"}) == Path("/home/a/.letta")
    assert dynamic_dream.config_dir(
        {"HOME": "/home/a", "LETTA_CONFIG_DIR": "/cfg"}
    ) == Path("/cfg")


# The Harbor agent ----------------------------------------------------------------------


def make_agent(tmp_path, **kwargs):
    return LettaDream(
        logs_dir=tmp_path / "logs",
        model_name=kwargs.pop("model_name", "opus-5.5-1m-max"),
        **kwargs,
    )


DREAM_HELP = "Usage: letta dream <trajectories-dir> [options]\n  --budget-usd <n>  Optional spending limit"


def harbor_env(*hosts, mode=NetworkMode.ALLOWLIST, help_text=DREAM_HELP):
    return SimpleNamespace(
        network_policy=NetworkPolicy(network_mode=mode, allowed_hosts=list(hosts)),
        upload_file=AsyncMock(),
        upload_dir=AsyncMock(),
        download_dir=AsyncMock(),
        download_file=AsyncMock(side_effect=FileNotFoundError),
        exec=AsyncMock(return_value=SimpleNamespace(stdout=help_text, return_code=0)),
    )


TRAJECTORY_IMPORT = SimpleNamespace(
    return_code=0,
    stdout=(
        f"/usr/bin/python3 {TRAJECTORY_VERSION} /usr/local/lib/python3.12/dist-packages/trajectory/__init__.py\n"
    ),
)


def install(agent, environment, imported=TRAJECTORY_IMPORT):
    agent.exec_as_root = AsyncMock()
    agent.exec_as_agent = AsyncMock(
        side_effect=[imported] if not isinstance(imported, Exception) else imported
    )
    agent.ensure_system_dependencies = AsyncMock()
    asyncio.run(agent.install(environment))
    calls = agent.exec_as_root.call_args_list
    # agent-trajectory: installed once into the system python3 during setup (public network), then imported
    # by the agent user's own python3, before any agent phase.
    pip = [c for c in calls if f"agent-trajectory=={TRAJECTORY_VERSION}" in c.args[1]]
    assert (
        len(pip) == 1
        and "python3 -m pip install" in pip[0].args[1]
        and "venv" not in pip[0].args[1]
    )
    assert pip[0].kwargs["env"] == {"PIP_BREAK_SYSTEM_PACKAGES": "1"}
    (check,) = agent.exec_as_agent.call_args_list
    assert (
        "python3 -c" in check.args[1]
        and "import" in check.args[1]
        and "trajectory" in check.args[1]
    )
    assert not any(
        "NPM_CONFIG_OFFLINE" in (c.kwargs.get("env") or {})
        for c in agent.exec_as_agent.call_args_list
    )
    # tsx is on PATH before the allowlisted agent phase, where `npx tsx` could not download it.
    tsx = [c for c in calls if f"npm install -g tsx@{TSX_VERSION}" in c.args[1]]
    assert len(tsx) == 1 and tsx[0].kwargs["env"] == {"DISABLE_AUTOUPDATER": "1"}
    # Setup runs on the public network: npm must be allowed to download there.
    assert not any("NPM_CONFIG_OFFLINE" in (c.kwargs.get("env") or {}) for c in calls)
    assert not any(
        "NPM_CONFIG_OFFLINE" in (c.kwargs.get("env") or {})
        for c in environment.exec.call_args_list
    )
    return calls


def test_install_from_npm_pins_the_release_without_autoupdates(tmp_path):
    environment = harbor_env("api.letta.com")
    calls = install(make_agent(tmp_path), environment)
    npm = next(c for c in calls if "npm install -g" in c.args[1])
    assert f"@letta-ai/letta-code@{LETTA_CODE_VERSION}" in npm.args[1]
    assert npm.kwargs["env"] == {"DISABLE_AUTOUPDATER": "1"}
    assert [
        upload.args[0].name for upload in environment.upload_file.call_args_list
    ] == [
        "dynamic_dream.py",
        "letta_api.py",
    ]


def test_install_from_a_local_tarball_uploads_it_and_installs_it(tmp_path):
    tgz = tmp_path / "letta-ai-letta-code-0.34.78.tgz"
    tgz.write_bytes(b"tarball")
    agent = make_agent(
        tmp_path, pkg_tgz=str(tgz)
    )  # pkg_tgz is another name for letta_code_tgz
    assert agent.options.letta_code_tgz == str(tgz) and agent.version() is None
    environment = harbor_env("api.letta.com")
    calls = install(agent, environment)
    environment.upload_file.assert_any_call(str(tgz), LETTA_CODE_TGZ)
    npm = next(c for c in calls if "npm install -g" in c.args[1])
    assert LETTA_CODE_TGZ in npm.args[1] and "@letta-ai/letta-code@" not in npm.args[1]
    assert npm.kwargs["env"] == {"DISABLE_AUTOUPDATER": "1"}
    # A tarball is always installed: the version check that skips npm is not consulted.
    assert all(
        "letta --version" not in c.args[0] for c in environment.exec.call_args_list
    )


def test_install_checks_that_letta_dream_exists(tmp_path):
    environment = harbor_env("api.letta.com")
    install(make_agent(tmp_path), environment)
    assert any(
        "letta dream --help" in c.args[0] for c in environment.exec.call_args_list
    )
    assert environment.upload_file.await_count == 2


def test_installed_driver_starts_without_harbor(tmp_path):
    environment = harbor_env("api.letta.com")
    install(make_agent(tmp_path), environment)
    for upload in environment.upload_file.call_args_list:
        source, remote = upload.args
        dest = tmp_path / Path(remote).relative_to(REMOTE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, dest)
    result = subprocess.run(
        [sys.executable, "-S", "-m", f"{RUNNER_PACKAGE}.dynamic_dream", "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--trajectory" in result.stdout


@pytest.mark.parametrize(
    "imported, error",
    [
        (
            RuntimeError("ModuleNotFoundError: No module named 'trajectory'"),
            "not importable by the dream agent's python3",
        ),
        (
            SimpleNamespace(
                return_code=0,
                stdout="/usr/bin/python3 0.4.2 /x/trajectory/__init__.py\n",
            ),
            "wrong agent-trajectory",
        ),
    ],
)
def test_install_fails_if_the_agents_python3_cannot_import_agent_trajectory(
    tmp_path, imported, error
):
    with pytest.raises(RuntimeError, match=error):
        install(make_agent(tmp_path), harbor_env("api.letta.com"), imported=imported)


def test_install_fails_on_a_letta_code_without_letta_dream(tmp_path):
    # What npm 0.34.77 prints for `letta dream --help`: the general help, exit 0.
    old_help = "Letta Code is a general purpose CLI for interacting with Letta agents\n\nUSAGE\n  letta [options]"
    with pytest.raises(RuntimeError, match="no `letta dream`"):
        install(make_agent(tmp_path), harbor_env("api.letta.com", help_text=old_help))


@pytest.mark.parametrize(
    "bad",
    [
        {"letta_code_tgz": "/nonexistent/letta.tgz"},
        {"pkg_tgz": "README.md"},
        {"reasoning_effort": "high"},
        {"budget_usd": "0"},
    ],
)
def test_bad_options_fail_before_the_trial(tmp_path, bad):
    with pytest.raises(ValueError):
        make_agent(tmp_path, **bad)


@pytest.mark.parametrize(
    "base_url, host",
    [
        ("https://api.letta.com", "api.letta.com"),
        ("https://api.letta.com/", "api.letta.com"),
        ("https://Letta.Example:8443/v1", "letta.example"),
    ],
)
def test_allowlist_host_comes_from_letta_base_url(base_url, host):
    assert api_host(base_url) == host


def test_api_host_needs_a_url():
    with pytest.raises(ValueError):
        api_host("api.letta.com")


def test_agent_phase_must_allow_only_the_letta_host(tmp_path, monkeypatch):
    monkeypatch.delenv("LETTA_BASE_URL", raising=False)
    agent = make_agent(tmp_path)
    assert agent.check_network(harbor_env("api.letta.com")) == "api.letta.com"
    with pytest.raises(RuntimeError, match="not public"):
        agent.check_network(harbor_env(mode=NetworkMode.PUBLIC))
    with pytest.raises(RuntimeError, match="--allow-host api.letta.com"):
        agent.check_network(
            harbor_env("api.anthropic.com")
        )  # what generate-memory derives from anthropic/...
    with pytest.raises(RuntimeError, match=r"besides api.letta.com: \['pypi.org'\]"):
        agent.check_network(harbor_env("api.letta.com", "pypi.org"))
    monkeypatch.setenv("LETTA_BASE_URL", "https://letta.example")
    assert agent.check_network(harbor_env("letta.example")) == "letta.example"


def run_agent(tmp_path, monkeypatch, result, **kwargs):
    monkeypatch.setenv("LETTA_API_KEY", RUNNER_KEY)
    monkeypatch.delenv("LETTA_BASE_URL", raising=False)
    agent = make_agent(tmp_path, **kwargs)
    environment = harbor_env("api.letta.com")

    async def download(remote, local):
        if remote.endswith("/letta-dream-result.json"):
            Path(local).write_text(json.dumps(result))
        else:
            raise FileNotFoundError(remote)

    environment.download_file = AsyncMock(side_effect=download)
    agent.exec_as_root = AsyncMock()
    agent.exec_as_agent = AsyncMock(return_value=SimpleNamespace(return_code=0))
    context = SimpleNamespace(
        metadata={},
        n_input_tokens=None,
        n_cache_tokens=None,
        n_output_tokens=None,
        cost_usd=None,
    )
    try:
        asyncio.run(agent.run("write memory", environment, context))
    finally:
        call = agent.exec_as_agent.call_args
    return call, context


def test_run_drives_the_container_and_records_usage_cost_and_metadata(
    tmp_path, monkeypatch
):
    result = {
        "ok": True,
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cached_input_tokens": 80,
        },
        "cost_usd": 4.5,
        "worker_cost_usd": 2.0,
        "agent_id": "agent-dream",
        "memory_files": ["MEMORY.md"],
    }
    call, context = run_agent(
        tmp_path,
        monkeypatch,
        result,
        model_name="anthropic/claude-opus-5-5",
        reasoning_effort="max",
        budget_usd="150",
    )
    command = call.args[1]
    assert (
        "pip" not in command and "agent-trajectory" not in command
    )  # installed in setup, not the agent phase
    assert (
        " -m frontier_memory.agents.letta.dynamic_dream --model anthropic/claude-opus-5-5 "
        in command
    )
    assert " --reasoning-effort max --budget-usd 150 " in command
    assert call.kwargs["env"] == {
        "PYTHONPATH": "/opt/frontier-memory-letta",
        "LETTA_API_KEY": RUNNER_KEY,
        "LETTA_BASE_URL": "https://api.letta.com",
        "DISABLE_AUTOUPDATER": "1",
        "NO_COLOR": "1",
        "NPM_CONFIG_OFFLINE": "true",
    }
    assert (
        context.n_input_tokens,
        context.n_cache_tokens,
        context.n_output_tokens,
    ) == (100, 80, 20)
    assert context.cost_usd == 4.5
    meta = context.metadata["frontier_memory_letta_dream"]
    assert meta["agent_id"] == "agent-dream" and meta["allowed_host"] == "api.letta.com"
    assert meta["n_memory_files"] == 1 and "memory_files" not in meta


def test_run_driver_command_avoids_worker_pkill_patterns(tmp_path, monkeypatch):
    call, _ = run_agent(tmp_path, monkeypatch, {"ok": True})
    command = call.args[1]
    assert re.search(r"python3 -", command) is None
    assert re.search(r"python3 -m", command) is None


def test_run_with_a_tiered_model_never_passes_an_effort(tmp_path, monkeypatch):
    call, _ = run_agent(
        tmp_path, monkeypatch, {"ok": True}, model_name="opus-5.5-1m-max"
    )
    assert (
        "--reasoning-effort" not in call.args[1]
        and "--model opus-5.5-1m-max" in call.args[1]
    )


def test_run_passes_allowed_worker_models_to_the_driver_only(tmp_path, monkeypatch):
    call, _ = run_agent(
        tmp_path, monkeypatch, {"ok": True}, allowed_worker_models=f"{OPUS},{ASTRA}"
    )
    assert f" --allowed-worker-models {OPUS},{ASTRA} " in call.args[1]
    (tmp_path / "default").mkdir()
    call, _ = run_agent(tmp_path / "default", monkeypatch, {"ok": True})
    assert "--allowed-worker-models" not in call.args[1]
    with pytest.raises(ValueError, match="handles"):
        make_agent(tmp_path, allowed_worker_models="opus-5.5-1m-max")


def test_failed_dream_fails_the_trial_with_its_error(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="Letta Dream failed: no MemFS checkout"):
        run_agent(
            tmp_path,
            monkeypatch,
            {"ok": False, "error": "no MemFS checkout for the dream agent"},
        )


def test_run_refuses_open_internet_before_starting_anything(tmp_path, monkeypatch):
    monkeypatch.setenv("LETTA_API_KEY", RUNNER_KEY)
    agent = make_agent(tmp_path)
    agent.exec_as_agent = AsyncMock()
    with pytest.raises(RuntimeError, match="allowlist"):
        asyncio.run(
            agent.run(
                "x", harbor_env(mode=NetworkMode.PUBLIC), SimpleNamespace(metadata={})
            )
        )
    agent.exec_as_agent.assert_not_called()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_export_of_a_checkout_without_commits_fails_cleanly(tmp_path):
    checkout = tmp_path / "memory"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        dynamic_dream.export_committed(checkout, tmp_path / "out")


def test_local_options_and_command(tmp_path):
    kwargs = {"logs_dir": tmp_path, "model_name": "openai/gpt-6.2-sol"}
    cloud = LettaDream(**kwargs)
    assert cloud.options.backend == "cloud"
    assert "--backend" not in cloud.driver_command()
    with pytest.raises(ValueError, match="backend"):
        LettaDream(**kwargs, backend="invalid")
    for model in ("opus-5.5-1m-max", "unknown/model", "openai/"):
        with pytest.raises(ValueError, match="provider/model"):
            LettaDream(logs_dir=tmp_path, model_name=model, backend="local")
    with pytest.raises(ValueError, match="provider/model"):
        LettaDream(**kwargs, backend="local", allowed_worker_models="unknown/b")
    agent = LettaDream(**kwargs, backend="local")
    assert agent.version() == "0.34.103"
    assert "--backend local" in agent.driver_command()
    assert LettaDream(**kwargs, backend="local", version="0.35.0").version() == "0.35.0"
    command = dynamic_dream.dream_command(
        letta="letta",
        backend="local",
        inputs=tmp_path,
        model=agent.model_name,
        reasoning_effort="high",
        budget_usd=5,
        allowed_worker_models=["google_ai/gemini"],
    )
    assert command == [
        "letta",
        "dream",
        str(tmp_path),
        "--backend",
        "local",
        "--model",
        agent.model_name,
        "--output-format",
        "json",
        "--reasoning-effort",
        "high",
        "--budget-usd",
        "5",
        "--allowed-worker-models",
        "google_ai/gemini",
    ]


@pytest.mark.parametrize(
    "model,key,host,override",
    [
        ("anthropic/a", "ANTHROPIC_API_KEY", "api.anthropic.com", None),
        ("openai/a", "OPENAI_API_KEY", "api.openai.com", None),
        (
            "google_ai/a",
            "GOOGLE_GENERATIVE_AI_API_KEY",
            "generativelanguage.googleapis.com",
            "GOOGLE_GENERATIVE_AI_BASE_URL",
        ),
        (
            "google/a",
            "GEMINI_API_KEY",
            "generativelanguage.googleapis.com",
            "GOOGLE_GENERATIVE_AI_BASE_URL",
        ),
        ("google_vertex/a", "GOOGLE_CLOUD_API_KEY", "aiplatform.googleapis.com", None),
        ("xai/a", "XAI_API_KEY", "api.x.ai", None),
        (
            "openrouter/p/a",
            "OPENROUTER_API_KEY",
            "openrouter.ai",
            "OPENROUTER_BASE_URL",
        ),
        ("zai/a", "ZHIPU_API_KEY", "api.z.ai", "ZAI_CODING_BASE_URL"),
        ("moonshot/a", "MOONSHOT_API_KEY", "api.moonshot.ai", "MOONSHOT_BASE_URL"),
        ("deepseek/a", "DEEPSEEK_API_KEY", "api.deepseek.com", None),
    ],
)
def test_local_provider(model, key, host, override):
    providers = letta_api.local_providers([model])
    assert letta_api.local_endpoints(providers, {}.get) == ({host}, {})
    assert letta_api.local_credentials(providers, {key: "test"}.get) == {key: "test"}
    if override:
        env = {override: "https://Gateway.Example:443/api"}
        assert letta_api.local_endpoints(providers, env.get) == (
            {"gateway.example"},
            env,
        )
        with pytest.raises(ValueError, match=override) as exc:
            letta_api.local_endpoints(providers, {override: "https://secret@host"}.get)
        assert "secret" not in str(exc.value)


def test_local_runner_checks_exact_hosts_and_forwards_only_needed_keys(
    tmp_path, monkeypatch
):
    agent = LettaDream(
        logs_dir=tmp_path,
        model_name="anthropic/a",
        backend="local",
        allowed_worker_models="google_ai/b,openrouter/p/c,google_ai/d",
    )
    env = {
        "OPENROUTER_BASE_URL": "https://router.test/v1",
        "ANTHROPIC_API_KEY": "private",
        "OPENAI_API_KEY": "unused",
        "LETTA_BASE_URL": "https://unused.test",
    }
    monkeypatch.setattr(agent, "_get_env", env.get)
    environment = SimpleNamespace(download_dir=AsyncMock(), download_file=AsyncMock())
    hosts = ["api.anthropic.com", "generativelanguage.googleapis.com", "router.test"]
    for mode, allowed in [
        (NetworkMode.PUBLIC, []),
        (NetworkMode.NO_NETWORK, []),
        (NetworkMode.ALLOWLIST, hosts[:-1]),
        (NetworkMode.ALLOWLIST, hosts + ["api.letta.com"]),
    ]:
        environment.network_policy = NetworkPolicy(
            network_mode=mode, allowed_hosts=allowed
        )
        with pytest.raises(RuntimeError, match="allowlist") as exc:
            agent.check_network(environment)
        assert all(f"--allow-host {host}" in str(exc.value) for host in hosts)
    environment.network_policy = NetworkPolicy(
        network_mode=NetworkMode.ALLOWLIST, allowed_hosts=hosts
    )
    agent.exec_as_root = AsyncMock()
    agent.exec_as_agent = AsyncMock()
    context = SimpleNamespace(metadata={})
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(agent.run("", environment, context))
    assert "GEMINI_API_KEY" in str(exc.value) and "OPENROUTER_API_KEY" in str(exc.value)
    assert "private" not in str(exc.value)
    agent.exec_as_root.assert_not_called()
    env.update(
        GEMINI_API_KEY="g",
        GOOGLE_GENERATIVE_AI_API_KEY="unused",
        OPENROUTER_API_KEY="r",
    )
    (tmp_path / "letta-dream-result.json").write_text('{"ok": true}')
    asyncio.run(agent.run("", environment, context))
    passed = agent.exec_as_agent.call_args.kwargs["env"]
    assert {
        k: v for k, v in passed.items() if k.endswith(("_API_KEY", "_BASE_URL"))
    } == {
        "ANTHROPIC_API_KEY": "private",
        "GEMINI_API_KEY": "g",
        "OPENROUTER_API_KEY": "r",
        "OPENROUTER_BASE_URL": "https://router.test/v1",
    }


@pytest.mark.parametrize("version", ["0.34.98 (Letta Code)", "unknown", ""])
def test_old_or_unidentified_local_cli_rejected(version):
    with pytest.raises(RuntimeError, match="0.34.99"):
        dynamic_dream.require_local_dream(version)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "default",
        "missing",
        "unknown",
        "disallowed",
        "malformed",
        "unjournaled",
        "missing_id",
        "conflict",
        "solo",
    ],
)
def test_local_driver_verifies_workers_and_exports_head(tmp_path, monkeypatch, case):
    config = tmp_path / "config"
    store = config / "lc-local-backend" if case == "default" else tmp_path / "store"
    env = {
        "LETTA_CONFIG_DIR": str(config),
        "LETTA_API_KEY": "unused",
        "LETTA_BASE_URL": "unused",
    }
    env["OPENAI_API_KEY"] = "mock-provider-secret"
    if case != "default":
        env["LETTA_LOCAL_BACKEND_DIR"] = str(store)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    checkout = store / "memfs/agent-local-dream/memory"
    checkout.mkdir(parents=True)
    (checkout / "MEMORY.md").write_text("# Memory\ncommitted\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=d", "-c", "user.email=d@x", "commit", "-qm", "dream"],
    ):
        subprocess.run(["git", *args], cwd=checkout, check=True)
    (checkout / "MEMORY.md").write_text("uncommitted")
    journal = config / "workflows/executions/wf/journal.jsonl"
    journal.parent.mkdir(parents=True)
    worker = "local-conv-worker"
    entry = {"kind": "agent_started", "callIndex": 0, "conversationId": worker}
    if case == "missing_id":
        del entry["conversationId"]
    if case == "conflict":
        entry["model"] = "openai/a"
    journal.write_text("broken" if case == "malformed" else json.dumps(entry))
    if case in ("unjournaled", "solo"):
        journal.unlink()
    model = "openai/a" if case == "default" else "anthropic/b"
    if case in ("disallowed", "unjournaled"):
        model = "openai/a"
    if case not in ("missing", "solo"):
        record = store / "conversations/encoded/conversation.json"
        record.parent.mkdir(parents=True)
        record.write_text(
            json.dumps(
                {
                    "id": worker,
                    "agent_id": None,
                    "parent_agent_id": "agent-local-dream",
                    "model": None if case == "unknown" else model,
                }
            )
        )

    def fake_run(command, *, env, stdout, stderr, **kwargs):
        assert "LETTA_API_KEY" not in env and "LETTA_BASE_URL" not in env
        assert "--backend" in command
        stdout.write_text('{"agent_id":"agent-local-dream","subtype":"success"}')
        stderr.write_text("provider echoed mock-provider-secret")
        return 0, False

    monkeypatch.setattr(dynamic_dream, "_run", fake_run)
    monkeypatch.setattr(
        dynamic_dream, "api_getter", lambda _: pytest.fail("Cloud lookup")
    )
    cli = tmp_path / "letta"
    cli.write_text(
        "#!/bin/sh\necho '0.34.99 (Letta Code) --allowed-worker-models --prompt-file'\n"
    )
    cli.chmod(0o755)
    result = dynamic_dream.run(
        backend="local",
        inputs=inputs,
        work=tmp_path / "work",
        logs=tmp_path / "logs",
        output=tmp_path / "out",
        model="openai/a",
        timeout_sec=5,
        environ=env,
        letta=str(cli),
        allowed_worker_models=None if case == "default" else ["anthropic/b"],
    )
    assert (
        "mock-provider-secret" not in (tmp_path / "logs/letta-dream.stderr").read_text()
    )
    assert result["ok"] == (case in ("ok", "default", "solo")), result
    assert (tmp_path / "out/MEMORY.md").read_text() == "# Memory\ncommitted\n"
    assert not (tmp_path / "out/.git").exists()
    if case in ("disallowed", "unjournaled"):
        assert result["disallowed_worker_models"] == ["openai/a"]
    if case == "solo":
        assert result["worker_conversation_models"] == {}
    elif result["ok"]:
        assert result["worker_conversation_models"] == {worker: model}
