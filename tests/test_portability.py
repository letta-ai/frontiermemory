"""Regression tests for POSIX/macOS portability, oracle solve.sh, and Harbor CLI defaults."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from frontier_memory.agents.prime.runtime import copy_child_sessions_command
from frontier_memory.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_oracle_handles_unlabelled_and_missing_inputs(tmp_path):
    evidence, memory = tmp_path / "evidence", tmp_path / "memory"
    (evidence / "inputs").mkdir(parents=True)
    memory.mkdir()
    script = (ROOT / "src/frontier_memory/dream_task/solution/solve.sh").read_text()
    script = script.replace("/evidence/", shlex.quote(str(evidence)) + "/")
    script = script.replace("/memory/", shlex.quote(str(memory)) + "/")
    env = dict(os.environ, LC_ALL="C")
    cmd = ["bash", "-c", script]
    assert subprocess.run(cmd, env=env).returncode != 0
    assert not (memory / "MEMORY.md").exists()
    for i, body in enumerate(("good", "Verifier result: PASS", "Verifier result: FAIL")):
        (evidence / "inputs" / f"sample {i}").write_text(body)
        subprocess.run(cmd, env=env, check=True)
        summary = " ".join((memory / "MEMORY.md").read_text().split())
        assert f"Trajectories: {i + 1}" in summary
        assert f"PASS: {int(i > 0)}" in summary
        assert f"FAIL: {int(i > 1)}" in summary


def test_posix_copy_preserves_nested_names_and_excludes_links(tmp_path):
    home = tmp_path / "a home"
    source = home / ".prime/agent/session-artifacts"
    sub = source / "nested' dir"
    sub.mkdir(parents=True)
    (source / "top.jsonl").write_text("top")
    (sub / "data\n1.jsonl").write_text("nested")
    (sub / "semantic-edges.jsonl").write_text("ignore")
    (source / "link.jsonl").symlink_to(source / "top.jsonl")
    dest = tmp_path / "log' folder"
    subprocess.run(
        ["sh", "-c", copy_child_sessions_command(str(dest))],
        env={**os.environ, "HOME": str(home)},
        check=True,
    )
    assert {str(p.relative_to(dest)): p.read_text() for p in dest.rglob("*.jsonl")} == {
        "children/nested' dir/data\n1.jsonl": "nested",
        "children/top.jsonl": "top",
    }


@pytest.mark.parametrize(
    "extra,want",
    [
        ([], "3.0"),
        (["-e", "modal"], None),
        (["--", "--timeout-multiplier", "4"], None),
        (["--", "--environment-build-timeout-multiplier", "5"], "5"),
    ],
)
def test_harbor_plan_paths_and_cold_build_timeout(tmp_path, monkeypatch, capsys, extra, want):
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "run-tasks",
                "--harness",
                "codex",
                "-m",
                "openai/gpt-6-sol",
                "--jobs-dir",
                "my jobs",
                "--dry-run",
                *extra,
            ]
        )
        == 0
    )
    args = shlex.split(capsys.readouterr().err.strip())
    assert args[args.index("--jobs-dir") + 1] == str(tmp_path.resolve() / "my jobs")
    option = "--environment-build-timeout-multiplier"
    assert args.count(option) == int(want is not None)
    if want is not None:
        assert args[args.index(option) + 1] == want
    assert not (tmp_path / "my jobs").exists()


def test_generate_memory_resolves_relative_jobs_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "generate-memory",
                "--corpus",
                str(ROOT / "smoke/corpus"),
                "--harness",
                "codex",
                "-m",
                "openai/gpt-6-sol",
                "--dry-run",
            ]
        )
        == 0
    )
    args = shlex.split(capsys.readouterr().err.splitlines()[-1])
    assert args[args.index("--jobs-dir") + 1] == str(tmp_path.resolve() / "jobs")
