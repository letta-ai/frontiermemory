import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from harbor.models.trajectories import Trajectory

from frontier_memory.agents.prime import prime_refine, runtime
from frontier_memory.memory import check_memory


def entry(kind, entry_id, **extra):
    return {
        "id": entry_id,
        "kind": kind,
        "title": f"Title {entry_id}",
        "content": f"Lesson {entry_id}.",
        "path": "",
        "scope": "global",
        "reference": {},
        "arguments": {},
        "metadata": {},
        **extra,
    }


def state(**entries):
    full = {kind: {} for kind in prime_refine.HARNESS_KINDS}
    for kind, items in entries.items():
        full[kind] = {item["id"]: item for item in items}
    return {"schema": 1, "entries": full, "refinements": []}


def write_skill(root: Path, name: str, *, extras: bool = False) -> None:
    package = root / name
    module = name.replace("-", "_")
    (package / "src" / module).mkdir(parents=True)
    (package / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Count words.\n---\n# {name}\n"
    )
    (package / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
    )
    (package / "src" / module / "__init__.py").write_text(
        "async def run(text):\n    return len(text.split())\n"
    )
    if extras:
        for derived in (".venv/bin", "src/__pycache__", f"src/{module}.egg-info"):
            (package / derived).mkdir(parents=True)
            (package / derived / "x").write_text("derived")
        (package / ".gitignore").write_text(".venv\n")


def agent_home(tmp_path: Path, harness: dict, skills=()) -> Path:
    home = tmp_path / "agent"
    (home / "harness").mkdir(parents=True)
    (home / "harness" / "harness_state.json").write_text(json.dumps(harness))
    for name in skills:
        write_skill(home / "skills", name, extras=True)
    return home


SKILL = entry(
    "skill",
    "count-words",
    reference={"type": "python", "import": "word_count", "callable": "run"},
)


def test_export_writes_state_skills_and_a_rendered_index(tmp_path):
    home = agent_home(
        tmp_path,
        state(
            prompt=[entry("prompt", "check-contract")],
            memory=[entry("memory", "dbt", path="tools/dbt")],
            skill=[SKILL],
        ),
        skills=["word-count"],
    )
    result = prime_refine.export_memory(home, tmp_path / "memory")
    report = check_memory(tmp_path / "memory")
    assert report["ok"], report["errors"]
    assert sorted(f["path"] for f in report["files"]) == [
        "MEMORY.md",
        "harness_state.json",
        "skills/word-count/SKILL.md",
        "skills/word-count/pyproject.toml",
        "skills/word-count/src/word_count/__init__.py",
    ]
    assert result["entry_counts"] == {
        "prompt": 1,
        "memory": 1,
        "skill": 1,
        "subagent": 0,
        "factory": 0,
    }
    index = (tmp_path / "memory" / "MEMORY.md").read_text()
    for text in (
        "## Prompt notes",
        "### Title check-contract (`check-contract`)",
        "Lesson dbt.",
        "Applies to: `tools/dbt`",
        "[skills/word-count](skills/word-count/SKILL.md)",
    ):
        assert text in index


def test_an_empty_dream_is_still_valid_memory(tmp_path):
    (tmp_path / "agent").mkdir()
    prime_refine.export_memory(tmp_path / "agent", tmp_path / "memory")
    assert check_memory(tmp_path / "memory")["ok"]
    assert "made no global entries" in (tmp_path / "memory" / "MEMORY.md").read_text()
    assert (
        json.loads((tmp_path / "memory" / "harness_state.json").read_text())
        == prime_refine.EMPTY_STATE
    )


@pytest.mark.parametrize(
    "harness, skills, error",
    [
        (state(memory=[entry("memory", "m", scope="local")]), [], "non-global memory"),
        (state(skill=[SKILL]), [], "no matching skill package"),
        (
            state(skill=[entry("skill", "s", reference={"type": "python"})]),
            [],
            "no Python callable",
        ),
        ({"schema": 2, "entries": {}, "refinements": []}, [], "schema 1"),
    ],
)
def test_export_rejects_what_the_task_agent_could_not_load(
    tmp_path, harness, skills, error
):
    with pytest.raises(ValueError, match=error):
        prime_refine.export_memory(
            agent_home(tmp_path, harness, skills), tmp_path / "memory"
        )


def test_skill_frontmatter_must_name_the_package(tmp_path):
    write_skill(tmp_path / "skills", "word-count")
    (tmp_path / "skills" / "word-count" / "SKILL.md").write_text(
        "---\nname: other\ndescription: x\n---\n"
    )
    with pytest.raises(ValueError, match="matching name"):
        prime_refine.skill_packages(tmp_path / "skills")


EVENTS = (
    "\n".join(
        json.dumps(event)
        for event in [
            {"type": "thinking_level_change", "thinkingLevel": "max"},
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "look first"},
                        {"type": "text", "text": "Listing."},
                        {
                            "type": "toolCall",
                            "id": "c1",
                            "name": "python",
                            "arguments": {"code": "ls"},
                        },
                    ],
                    "usage": {
                        "input": 10,
                        "output": 5,
                        "cacheRead": 4,
                        "cacheWrite": 1,
                        "cost": {"total": 0.25},
                    },
                },
            },
            {
                "type": "message_end",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c1",
                    "content": [{"type": "text", "text": "a b"}],
                    "isError": False,
                },
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": "Done.",
                    "usage": {"input": 3, "output": 2},
                },
            },
        ]
    )
    + "\nnot json\n"
)


def test_atif_follows_native_messages_and_validates():
    trajectory = prime_refine.atif(
        "refine",
        EVENTS,
        model="openai/gpt-6.1-sol",
        version="v",
        agent_name="frontier-memory-prime-refine",
    )
    Trajectory.model_validate(trajectory)
    steps = trajectory["steps"]
    assert [s["source"] for s in steps] == ["user", "agent", "agent"]
    assert steps[1]["reasoning_content"] == "look first"
    assert steps[1]["observation"]["results"][0]["content"] == [
        {"type": "text", "text": "a b"}
    ]
    assert steps[2]["message"] == "Done."
    assert prime_refine.final_error(EVENTS) is None
    failed = EVENTS + json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [],
                "stopReason": "error",
                "errorMessage": "401 Incorrect API key",
            },
        }
    )
    assert prime_refine.final_error(failed) == "401 Incorrect API key"
    assert prime_refine.kernel_failure(EVENTS) is None
    no_kernel = EVENTS + json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "toolResult",
                "toolCallId": "c2",
                "content": [
                    {
                        "type": "text",
                        "text": "kernel startup failed after 5ms: uv is required\nmore",
                    }
                ],
            },
        }
    )
    assert (
        prime_refine.kernel_failure(no_kernel)
        == "kernel startup failed after 5ms: uv is required"
    )
    with pytest.raises(ValueError, match="no completed assistant"):
        prime_refine.atif("refine", "", model="m", version="v", agent_name="a")


def write_sessions(root: Path) -> None:
    """A root session, and a child session as ``copy_child_sessions`` places it."""

    def record(kind, **fields):
        return json.dumps({"type": kind, **fields})

    assistant = {
        "role": "assistant",
        "content": [],
        "stopReason": "stop",
        "usage": {
            "input": 10,
            "output": 5,
            "cacheRead": 4,
            "cacheWrite": 1,
            "cost": {"total": 0.25},
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "root.jsonl").write_text(
        "\n".join(
            [
                record("session", rlmDepth=0),
                record("thinking_level_change", thinkingLevel="max"),
                record("message", message=assistant),
                record(
                    "message",
                    message={
                        "role": "assistant",
                        "stopReason": "error",
                        "usage": {"input": 99},
                    },
                ),
            ]
        )
    )
    (root / "children").mkdir(exist_ok=True)
    (root / "children" / "child.jsonl").write_text(
        "\n".join(
            [
                record("thinking_level_change", thinkingLevel="max"),
                record(
                    "message", message={**assistant, "usage": {"input": 3, "output": 2}}
                ),
                "not json",
            ]
        )
    )


def test_session_stats_cover_children_and_skip_failed_calls(tmp_path):
    write_sessions(tmp_path / "sessions")
    assert prime_refine.session_stats(tmp_path / "sessions") == {
        "sessions": 2,
        "thinking_levels": ["max"],
        "usage": {
            "input": 13,
            "output": 7,
            "cache_read": 4,
            "cache_write": 1,
            "cost": 0.25,
            "messages": 2,
        },
    }
    assert prime_refine.session_stats(tmp_path / "missing")["sessions"] == 0


def write_child(agent_dir: Path) -> None:
    """An rlm.spawn child as Prime logs it, outside --session-dir."""
    sub = agent_dir / "session-artifacts" / "root-id" / "sub-1"
    sub.mkdir(parents=True)
    (sub / "child-id.jsonl").write_text(
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "usage": {"input": 2, "output": 1, "cost": {"total": 0.5}},
                },
            }
        )
    )
    (sub / "semantic-edges.jsonl").write_text(
        json.dumps({"type": "session_registered"})
    )
    state = (
        agent_dir / "session-artifacts" / "root-id" / "session-artifacts" / "child-id"
    )
    state.mkdir(parents=True)
    (state / "kernel-state.json").write_text("{}")


def test_copy_child_sessions(tmp_path):
    write_child(tmp_path / "agent")
    prime_refine.copy_child_sessions(tmp_path / "agent", tmp_path / "sessions")
    assert sorted(
        p.relative_to(tmp_path / "sessions").as_posix()
        for p in (tmp_path / "sessions").rglob("*")
        if p.is_file()
    ) == ["children/root-id/sub-1/child-id.jsonl"]
    assert prime_refine.session_stats(tmp_path / "sessions")["usage"]["cost"] == 0.5
    prime_refine.copy_child_sessions(tmp_path / "none", tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


@pytest.mark.skipif(
    subprocess.run(["cp", "--parents", "--version"], capture_output=True).returncode != 0,
    reason="needs GNU cp (--parents), as in the Linux task images; BSD cp on macOS lacks it",
)
def test_copy_child_sessions_command_matches(tmp_path):
    home = tmp_path / "home"
    write_child(home / ".prime" / "agent")
    (tmp_path / "logs" / "children").mkdir(parents=True)
    command = runtime.copy_child_sessions_command(str(tmp_path / "logs"))
    subprocess.run(
        ["bash", "-c", command], check=True, env={**os.environ, "HOME": str(home)}
    )
    assert [
        p.relative_to(tmp_path / "logs").as_posix()
        for p in (tmp_path / "logs").rglob("*.jsonl")
    ] == ["children/root-id/sub-1/child-id.jsonl"]
    subprocess.run(
        ["bash", "-c", command],
        check=True,
        env={**os.environ, "HOME": str(tmp_path / "nobody")},
    )


FAKE_PRIME = """
import json, os, pathlib, sys
args = sys.argv[1:]
pathlib.Path(os.environ["ARGS_OUT"]).write_text(json.dumps(args))
home = pathlib.Path.home() / ".prime" / "agent"
(home / "harness").mkdir(parents=True)
entry = {"id": "p", "kind": "prompt", "title": "Read first", "content": "Read the README.", "scope": "global"}
entries = {k: {} for k in ("prompt", "memory", "skill", "subagent", "factory")}
entries["prompt"]["p"] = entry
(home / "harness" / "harness_state.json").write_text(json.dumps({"schema": 1, "entries": entries, "refinements": []}))
print(json.dumps({"type": "message_update", "delta": "Do"}))
print(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": "Done.", "usage": {"input": 1, "output": 1}}}))
sessions = pathlib.Path(args[args.index("--session-dir") + 1])
sessions.mkdir(parents=True)
sub = home / "session-artifacts" / "root" / "sub-1"
sub.mkdir(parents=True)
(sub / "c.jsonl").write_text(json.dumps({"type": "message", "message": {"role": "assistant", "stopReason": "stop",
    "usage": {"input": 1, "output": 1}}}))
(sessions / "s.jsonl").write_text(json.dumps({"type": "thinking_level_change", "thinkingLevel": "max"}) + "\\n" + json.dumps(
    {"type": "message", "message": {"role": "assistant", "stopReason": "stop", "usage": {"input": 1, "output": 1}}}))
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""


@pytest.mark.parametrize("exit_code", [0, 3])
def test_driver_runs_prime_and_exports(tmp_path, monkeypatch, exit_code):
    prime = tmp_path / "prime-agent"
    prime.write_text(f"#!{sys.executable}\n{FAKE_PRIME}")
    prime.chmod(0o755)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "t0001.json").write_text("{}")
    prompt = tmp_path / "policy.md"
    prompt.write_text("Improve the harness.\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ARGS_OUT", str(tmp_path / "args.json"))
    monkeypatch.setenv("FAKE_EXIT", str(exit_code))
    code = prime_refine.main(
        [
            "--prime",
            str(prime),
            "--version",
            runtime.PRIME_VERSION,
            "--model",
            "openai/gpt-6.1-sol",
            "--thinking",
            "max",
            "--prompt",
            str(prompt),
            "--inputs",
            str(inputs),
            "--cwd",
            str(tmp_path),
            "--logs",
            str(tmp_path / "logs"),
            "--output",
            str(tmp_path / "memory"),
        ]
    )
    result = json.loads((tmp_path / "logs" / "prime-result.json").read_text())
    args = json.loads((tmp_path / "args.json").read_text())
    assert args[:6] == [
        "--print",
        "--mode",
        "json",
        "--offline",
        "--session-dir",
        str(tmp_path / "logs" / "prime-sessions"),
    ]
    assert (
        args[args.index("--thinking") + 1] == "max"
        and args[-2:] == ["--", prime_refine.REFINE_REQUEST.format(source_dir=inputs)]
        and args[args.index("--append-system-prompt") + 1] == "Improve the harness."
    )
    assert (
        "message_update" not in (tmp_path / "logs" / "prime-events.jsonl").read_text()
    )
    Trajectory.model_validate(
        json.loads((tmp_path / "logs" / "trajectory.json").read_text())
    )
    assert (
        result["n_inputs"] == 1
        and result["usage"]["messages"] == 2
        and result["sessions"] == 2
        and result["thinking_levels"] == ["max"]
    )
    if exit_code:
        assert (
            code == 1
            and "exited with 3" in result["error"]
            and not (tmp_path / "memory").exists()
        )
    else:
        assert code == 0 and result["ok"] and result["entry_counts"]["prompt"] == 1
        assert check_memory(tmp_path / "memory")["ok"]
