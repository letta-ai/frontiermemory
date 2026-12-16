import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from harbor.models.trajectories import Trajectory

from frontier_memory.agents.letta import letta_api
from frontier_memory.agents.letta.letta_api import (
    LETTA_CODE_VERSION,
    TrialAgent,
    TrialAgentProvisioner,
)
from frontier_memory.agents.letta.task_agent import (
    LettaCodeTask,
    LettaCodeTaskOptions,
    letta_events_usage,
)
from frontier_memory.memory import check_memory

AGENT_ID = "agent-12345678-1234-4123-8123-123456789abc"
RUNNER_KEY, SCOPED_KEY = "runner-secret", "scoped-secret"
# Flat wire shape from an error-ending Opus actor; identifiers are synthetic.
USAGE_FIRST = {
    "type": "message",
    "message_type": "usage_statistics",
    "run_id": "run-1",
    "seq_id": 20,
    "prompt_tokens": 25997,
    "completion_tokens": 228,
    "cached_input_tokens": 25993,
    "total_tokens": 26225,
    "reasoning_tokens": None,
}
USAGE_SECOND = {
    **USAGE_FIRST,
    "seq_id": 21,
    "prompt_tokens": 30000,
    "completion_tokens": 100,
    "cached_input_tokens": 29999,
    "total_tokens": 30100,
}
ERROR_EVENTS = "\n".join(
    json.dumps(e)
    for e in [
        USAGE_FIRST,
        USAGE_SECOND,
        {"type": "error", "stop_reason": "max_tokens_exceeded"},
    ]
)
EVENTS = "\n".join(
    json.dumps(e)
    for e in [
        {
            "message_type": "tool_call_message",
            "tool_call": {
                "name": "Bash",
                "tool_call_id": "c1",
                "arguments": '{"cmd": "ls',
            },
        },
        {
            "message_type": "tool_call_message",
            "tool_call": {"tool_call_id": "c1", "arguments": '"}'},
        },
        {
            "message_type": "tool_return_message",
            "tool_call_id": "c1",
            "status": "error",
            "tool_return": "boom",
        },
        {
            "type": "result",
            "subtype": "success",
            "result": "done",
            "num_turns": 2,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "cached_input_tokens": 4,
            },
        },
    ]
)


def test_host_model_setup_ignores_old_letta_on_path(tmp_path):
    scripts = {
        "letta": "raise SystemExit('old CLI does not support --model-settings')",
        "npx": f"import sys\nassert '--package=@letta-ai/letta-code@{LETTA_CODE_VERSION}' in sys.argv\n"
        "assert '--model-settings' in sys.argv\nprint('{\"ok\": true}')",
    }
    for name, body in scripts.items():
        executable = tmp_path / name
        executable.write_text(f"#!{sys.executable}\n{body}\n")
        executable.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
    }
    assert letta_api.model_command(
        ["set", "anthropic/claude-opus-5-5", "--model-settings", "{}"], env
    ) == {"ok": True}


@pytest.mark.parametrize(
    ("stderrs", "calls", "error"),
    [
        (["npm ERR! code ECONNRESET"], 2, None),
        (
            ["Error: boom", f"Error: boom {RUNNER_KEY}"],
            2,
            "exit 1: Error: boom <redacted>",
        ),
        (
            ["Error: HTTP 404 agent not found"],
            1,
            "exit 1: Error: HTTP 404 agent not found",
        ),
    ],
)
def test_model_command_retries_once_and_reports_stderr(stderrs, calls, error):
    results = [
        SimpleNamespace(returncode=1, stdout="", stderr=text) for text in stderrs
    ]
    results.append(SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr=""))
    env = {"LETTA_API_KEY": RUNNER_KEY}
    with (
        patch(
            "frontier_memory.agents.letta.letta_api.subprocess.run", side_effect=results
        ) as run,
        patch("frontier_memory.agents.letta.letta_api.time.sleep") as sleep,
    ):
        if error:
            with pytest.raises(
                RuntimeError, match=f"failed on the Harbor runner \\({error}\\)"
            ) as raised:
                letta_api.model_command(["get", "--agent", AGENT_ID], env, "letta")
            assert RUNNER_KEY not in str(raised.value)
        else:
            assert letta_api.model_command(
                ["get", "--agent", AGENT_ID], env, "letta"
            ) == {"ok": True}
    assert run.call_count == calls and sleep.call_count == calls - 1


def memory(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "memory"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


@pytest.mark.parametrize("options", [{}, {"scoped_key": "true"}])
def test_provisioner_mints_only_with_explicit_opt_in(options):
    scoped = LettaCodeTaskOptions.model_validate(options).scoped_key
    assert scoped is bool(options)
    created = SimpleNamespace(
        returncode=0, stdout="warning\n" + json.dumps({"id": AGENT_ID}), stderr=""
    )
    responses = [{}, {"api_key": SCOPED_KEY}, {}] if scoped else [{}]
    provisioner = TrialAgentProvisioner(
        model="openai/gpt-6-sol",
        memory_dir=None,
        runner_api_key=RUNNER_KEY,
        base_url="https://letta.test",
        scoped_key=scoped,
    )
    with (
        patch(
            "frontier_memory.agents.letta.letta_api.subprocess.run",
            return_value=created,
        ) as run,
        patch(
            "frontier_memory.agents.letta.letta_api.request_json", side_effect=responses
        ) as request,
    ):
        agent = asyncio.run(provisioner.provision())
        asyncio.run(provisioner.revoke())
    assert run.call_args.kwargs["env"]["LETTA_API_KEY"] == RUNNER_KEY
    calls = [
        (c.kwargs["method"], c.kwargs["path"], c.kwargs["body"])
        for c in request.call_args_list
    ]
    assert calls[0] == (
        "PATCH",
        f"/v1/agents/{AGENT_ID}",
        {"tool_ids": []},
    )  # server (web) tools stripped
    if scoped:
        assert agent.runtime_environment["LETTA_API_KEY"] == SCOPED_KEY
        assert calls[1][:2] == ("POST", f"/v1/internal/agents/{AGENT_ID}/api-key")
        assert calls[2] == ("DELETE", "/v1/api-keys", {"api_key": SCOPED_KEY})
    else:
        assert (
            agent.runtime_environment["LETTA_API_KEY"] == RUNNER_KEY and len(calls) == 1
        )


def test_create_retries_a_dropped_connection_then_succeeds():
    reset = SimpleNamespace(
        returncode=1,
        stdout="",
        stderr="ECONNRESET: The socket connection was closed unexpectedly",
    )
    created = SimpleNamespace(
        returncode=0, stdout=json.dumps({"id": AGENT_ID}), stderr=""
    )
    provisioner = TrialAgentProvisioner(
        model="openai/gpt-6-sol",
        memory_dir=None,
        runner_api_key=RUNNER_KEY,
        base_url="https://letta.test",
        scoped_key=False,
    )
    with (
        patch(
            "frontier_memory.agents.letta.letta_api.subprocess.run",
            side_effect=[reset, created],
        ) as run,
        patch("frontier_memory.agents.letta.letta_api.request_json", return_value={}),
        patch("frontier_memory.agents.letta.letta_api.time.sleep") as sleep,
    ):
        agent = asyncio.run(provisioner.provision())
        asyncio.run(provisioner.revoke())
    assert agent.agent_id == AGENT_ID and run.call_count == 2
    assert [c.args[0] for c in sleep.call_args_list] == [5]


def test_create_does_not_retry_a_rejected_request():
    rejected = SimpleNamespace(
        returncode=1, stdout="", stderr="Error: HTTP 422 unknown model openai/nope"
    )
    provisioner = TrialAgentProvisioner(
        model="openai/nope",
        memory_dir=None,
        runner_api_key=RUNNER_KEY,
        base_url="https://letta.test",
        scoped_key=False,
    )
    with (
        patch(
            "frontier_memory.agents.letta.letta_api.subprocess.run",
            return_value=rejected,
        ) as run,
        patch("frontier_memory.agents.letta.letta_api.time.sleep") as sleep,
        pytest.raises(RuntimeError, match="HTTP 422 unknown model"),
    ):
        asyncio.run(provisioner.provision())
    asyncio.run(provisioner.revoke())
    assert run.call_count == 1 and not sleep.called


@pytest.mark.parametrize("effort", [None, "max"])
def test_catalog_model_is_passed_to_create_with_its_tier(tmp_path, effort):
    model = "opus-5.5-1m-max"
    handle = "anthropic/claude-opus-5-5"
    task = LettaCodeTask(logs_dir=tmp_path, model_name=model, reasoning_effort=effort)
    created = SimpleNamespace(
        returncode=0, stdout=json.dumps({"id": AGENT_ID, "model": handle}), stderr=""
    )
    provisioner = TrialAgentProvisioner(
        model=task.model_name,
        memory_dir=None,
        runner_api_key=RUNNER_KEY,
        reasoning_effort=effort,
    )
    with (
        patch.object(letta_api.subprocess, "run", return_value=created) as cli,
        patch.object(letta_api, "request_json") as api,
    ):
        try:
            agent = asyncio.run(provisioner.provision())
        finally:
            asyncio.run(provisioner.revoke())
    (create,) = cli.call_args_list
    assert create.args[0][create.args[0].index("--model") + 1] == model
    assert agent.model_handle == handle
    assert api.call_count == 1


def test_conflicting_task_catalog_effort_fails_before_creating_an_agent(tmp_path):
    with pytest.raises(ValueError, match="already sets max effort"):
        LettaCodeTask(
            logs_dir=tmp_path, model_name="opus-5.5-1m-max", reasoning_effort="high"
        )


def test_memory_letta_would_reject_fails_before_any_agent_and_indexes_are_opt_in(
    tmp_path,
):
    root = memory(
        tmp_path,
        {
            "MEMORY.md": "# index\n",
            "notes/a.md": "x",
            "skills/s/SKILL.md": "y",
            "big.md": "z" * (letta_api.MAX_MEMORY_FILE_CHARACTERS + 1),
        },
    )
    with pytest.raises(ValueError, match="big.md.*notes/MEMORY.md is missing"):
        LettaCodeTask(
            logs_dir=tmp_path / "logs",
            model_name="openai/gpt-6-sol",
            memory_dir=str(root),
        )
    (root / "big.md").unlink()
    agent = LettaCodeTask(
        logs_dir=tmp_path / "logs",
        model_name="openai/gpt-6-sol",
        memory_dir=str(root),
        add_missing_indexes=True,
    )
    assert agent._added_indexes == ["notes/MEMORY.md"]
    assert not (
        root / "notes" / "MEMORY.md"
    ).exists()  # the generated memory is never changed


def test_memfs_character_limit_exempts_skills_like_letta_code(tmp_path):
    over = "z" * (letta_api.MAX_MEMORY_FILE_CHARACTERS + 1)
    root = memory(tmp_path, {"MEMORY.md": "# index\n", "skills/big/SKILL.md": over})
    assert letta_api.memfs_problems(root) == []
    (root / "human.md").write_text(over)
    assert letta_api.memfs_problems(root) == [
        f"human.md has {len(over)} characters (MemFS limit {letta_api.MAX_MEMORY_FILE_CHARACTERS})"
    ]


def test_run_uses_the_seeded_agent_without_web_tools_and_records_the_memory(
    tmp_path, monkeypatch
):
    root = memory(tmp_path, {"MEMORY.md": "# index\nkeep tests green\n"})
    monkeypatch.setenv("LETTA_API_KEY", RUNNER_KEY)
    agent = LettaCodeTask(
        logs_dir=tmp_path / "logs",
        model_name="anthropic/claude-opus-5-5",
        memory_dir=str(root),
        reasoning_effort="max",
    )
    seeded = TrialAgent(
        AGENT_ID,
        {"LETTA_API_KEY": SCOPED_KEY},
        scoped_key=True,
        memory_seed={"verified": True},
    )
    environment = SimpleNamespace(
        upload_file=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(stdout=EVENTS, return_code=0)),
    )
    agent.exec_as_root = AsyncMock()
    agent.exec_as_agent = AsyncMock(return_value=SimpleNamespace(return_code=0))
    context = SimpleNamespace(
        metadata={}, n_input_tokens=None, n_cache_tokens=None, n_output_tokens=None
    )
    with patch(
        "frontier_memory.agents.letta.task_agent.provision_trial_agent"
    ) as provision:
        provision.return_value.__aenter__.return_value = seeded
        asyncio.run(agent.run("solve it", environment, context))
    assert provision.call_args.kwargs["runner_api_key"] == RUNNER_KEY
    assert provision.call_args.kwargs["reasoning_effort"] == "max"
    assert provision.call_args.kwargs["scoped_key"] is False
    script = (tmp_path / "logs" / "run-letta.sh").read_text()
    assert (
        f"--agent {AGENT_ID}" in script
        and "--model" not in script
        and "--skill-sources agent" in script
    )
    tools = script.split("--tools ")[1].split()[0].split(",")
    assert {"Bash", "CodeMode"} <= set(tools)
    assert not {"WebSearch", "WebFetch", "Agent", "Workflow"} & set(tools)
    assert agent.exec_as_agent.call_args.kwargs["env"] == {
        "LETTA_API_KEY": SCOPED_KEY,
        "DISABLE_AUTOUPDATER": "1",
    }
    assert RUNNER_KEY not in json.dumps(
        [str(c) for c in environment.exec.call_args_list]
    )
    assert (
        context.metadata["frontier_memory"]["sha256"]
        == check_memory(root)["memory_sha256"]
    )
    assert context.metadata["frontier_memory_letta"]["agent_id"] == AGENT_ID
    assert (
        context.n_input_tokens,
        context.n_cache_tokens,
        context.n_output_tokens,
    ) == (10, 4, 3)
    trajectory = Trajectory.model_validate(
        json.loads((tmp_path / "logs" / "trajectory.json").read_text())
    )
    assert trajectory.steps[-1].message == "done"
    assert trajectory.steps[1].observation.results[0].extra["is_error"] is True


@pytest.mark.parametrize("shape", ["flat", "wrapped", "mixed", "no_ids"])
def test_usage_without_a_terminal_result(shape):
    events = [USAGE_FIRST, USAGE_SECOND]
    if shape == "wrapped":
        events = [{"type": "stream_event", "event": e} for e in events]
    elif shape == "mixed":
        # Replayed flat/wrapped copies of the same event must count only once.
        events = [
            USAGE_FIRST,
            {"type": "stream_event", "event": USAGE_FIRST},
            USAGE_SECOND,
            {**USAGE_SECOND, "run_id": "run-2"},
        ]
    elif shape == "no_ids":
        events = [
            {k: v for k, v in e.items() if k not in {"run_id", "seq_id"}}
            for e in events
        ]
    usage = letta_events_usage("\n".join(json.dumps(e) for e in events))
    assert usage is not None
    assert usage["prompt_tokens"] == 55997 + (30000 if shape == "mixed" else 0)
    assert usage["completion_tokens"] == 328 + (100 if shape == "mixed" else 0)
    assert usage["cached_input_tokens"] == 55992 + (29999 if shape == "mixed" else 0)
    assert usage["total_tokens"] == 56325 + (30100 if shape == "mixed" else 0)
    assert usage["reasoning_tokens"] == 0


def test_usage_ignores_non_event_lines_but_prefers_the_terminal_aggregate():
    noise = 'not json\nnull\n[]\n42\n{"type":"stream_event","event":null}\n'
    assert letta_events_usage(noise) is None
    assert letta_events_usage(noise + ERROR_EVENTS)["prompt_tokens"] == 55997
    usage = letta_events_usage(ERROR_EVENTS + "\n" + EVENTS)
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 3


@pytest.mark.parametrize("failure", ["nonzero_exit", "exception", "cancelled"])
def test_error_ending_run_keeps_usage_without_swallowing_failure(
    tmp_path, monkeypatch, failure
):
    root = memory(tmp_path, {"MEMORY.md": "# index\n"})
    monkeypatch.setenv("LETTA_API_KEY", RUNNER_KEY)
    agent = LettaCodeTask(
        logs_dir=tmp_path / "logs",
        model_name="anthropic/claude-opus-5-5",
        memory_dir=str(root),
        reasoning_effort="max",
    )
    seeded = TrialAgent(AGENT_ID, {"LETTA_API_KEY": SCOPED_KEY}, scoped_key=True)
    environment = SimpleNamespace(
        upload_file=AsyncMock(),
        exec=AsyncMock(
            return_value=SimpleNamespace(stdout=ERROR_EVENTS, return_code=0)
        ),
    )
    agent.exec_as_root = AsyncMock()
    agent.exec_as_agent = AsyncMock(return_value=SimpleNamespace(return_code=1))
    expected = RuntimeError
    if failure == "exception":
        agent.exec_as_agent.side_effect = RuntimeError("actor execution failed")
    elif failure == "cancelled":
        agent.exec_as_agent.side_effect = asyncio.CancelledError()
        expected = asyncio.CancelledError
    context = SimpleNamespace(
        metadata={}, n_input_tokens=None, n_cache_tokens=None, n_output_tokens=None
    )
    with patch(
        "frontier_memory.agents.letta.task_agent.provision_trial_agent"
    ) as provision:
        provision.return_value.__aenter__.return_value = seeded
        with pytest.raises(expected):
            asyncio.run(agent.run("solve it", environment, context))
        assert provision.return_value.__aexit__.await_count == 1
    assert (tmp_path / "logs" / "letta-events.jsonl").read_text() == ERROR_EVENTS
    assert (
        context.n_input_tokens,
        context.n_cache_tokens,
        context.n_output_tokens,
    ) == (55997, 55992, 328)
    assert context.metadata["frontier_memory_letta"]["usage"]["total_tokens"] == 56325


@pytest.mark.parametrize("exit_code, failures, attempts", [(100, 0, 1), (100, 1, 2), (100, 4, 3), (1, 1, 1)])
def test_install_retries_apt_mirror_failure_before_node(tmp_path, exit_code, failures, attempts):
    agent = LettaCodeTask(logs_dir=tmp_path, model_name="openai/gpt-6-sol")
    # Run Harbor's real package checks and error classifier against a fake container.
    installs = []

    async def execute(command, **kwargs):
        code = 0
        output = ""
        if command.startswith("command -v curl"):
            code = 1
        elif command.startswith("for manager"):
            output = "apt-get"
        elif "apt-get update" in command:
            installs.append(command)
            if len(installs) <= failures:
                code = exit_code
        return SimpleNamespace(return_code=code, stdout=output, stderr="Mirror sync in progress?")

    environment = SimpleNamespace(exec=AsyncMock(side_effect=execute))
    succeeds = attempts > failures
    with patch.object(asyncio, "sleep", new_callable=AsyncMock) as sleep:
        if succeeds:
            asyncio.run(letta_api.install_letta_code(agent, environment, LETTA_CODE_VERSION))
        else:
            with pytest.raises(RuntimeError, match=f"exit {exit_code}"):
                asyncio.run(letta_api.install_letta_code(agent, environment, LETTA_CODE_VERSION))
    assert len(installs) == attempts
    assert [c.args[0] for c in sleep.await_args_list] == [5, 15][:attempts - 1]
    commands = [c.kwargs.get("command", "") for c in environment.exec.await_args_list]
    assert any("curl -fsSL --retry 5 " in cmd for cmd in commands) is succeeds


def test_install_skips_dependencies_when_letta_is_already_pinned():
    environment = SimpleNamespace(exec=AsyncMock(return_value=SimpleNamespace(stdout=LETTA_CODE_VERSION)))
    agent = SimpleNamespace(ensure_system_dependencies=AsyncMock(), exec_as_root=AsyncMock())
    asyncio.run(letta_api.install_letta_code(agent, environment, LETTA_CODE_VERSION))
    agent.ensure_system_dependencies.assert_not_awaited()
    agent.exec_as_root.assert_not_awaited()
