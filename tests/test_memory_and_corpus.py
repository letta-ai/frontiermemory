import json
import os
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier_memory.claude_dream import export_synthesized_memory, upload_corpus
from frontier_memory.corpus import verify_corpus, write_sums
from frontier_memory.dream_task import build_dream_task
from frontier_memory.memory import check_memory, main as check_main


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_valid_memory_has_digest(tmp_path):
    write(tmp_path / "MEMORY.md", "# index\n- [a](notes/a.md)\n")
    write(tmp_path / "notes" / "a.md", "a lesson\n")
    report = check_memory(tmp_path)
    assert report["ok"], report["errors"]
    assert [f["path"] for f in report["files"]] == ["MEMORY.md", "notes/a.md"]
    assert len(report["memory_sha256"]) == 64


@pytest.mark.parametrize(
    "setup, error",
    [
        (lambda d: write(d / "notes.md", "x"), "MEMORY.md is missing"),
        (lambda d: write(d / "MEMORY.md", "  \n"), "MEMORY.md is empty"),
        (lambda d: (write(d / "MEMORY.md", "x"), write(d / ".hidden", "x")), "must not start with a dot"),
        (lambda d: (write(d / "MEMORY.md", "x"), (d / "b.bin").write_bytes(b"\xff\xfe")), "not UTF-8"),
        (lambda d: (write(d / "MEMORY.md", "x"), os.symlink("/etc/passwd", d / "link.md")), "not a regular file"),
        (lambda d: write(d / "MEMORY.md", "x" * 101), "over the 100-byte limit"),
    ],
)
def test_invalid_memory(tmp_path, setup, error):
    setup(tmp_path)
    report = check_memory(tmp_path, max_bytes=100)
    assert not report["ok"]
    assert any(error in e for e in report["errors"]), report["errors"]


def test_checker_writes_reward(tmp_path):
    memory = tmp_path / "memory"
    write(memory / "MEMORY.md", "x")
    assert check_main([str(memory), "--reward", str(tmp_path / "r.txt"), "--report", str(tmp_path / "r.json")]) == 0
    assert (tmp_path / "r.txt").read_text() == "1\n"
    assert json.loads((tmp_path / "r.json").read_text())["ok"]


def make_corpus(root: Path) -> str:
    write(root / "inputs" / "t0001.json", '{"steps": []}')
    return write_sums(root)


def test_corpus_verify_catches_changes(tmp_path):
    digest = make_corpus(tmp_path)
    assert verify_corpus(tmp_path) == digest
    write(tmp_path / "inputs" / "t0001.json", "changed")
    with pytest.raises(ValueError, match="changed"):
        verify_corpus(tmp_path)
    write(tmp_path / "inputs" / "t0002.json", "extra")
    with pytest.raises(ValueError, match="extra"):
        verify_corpus(tmp_path)


def test_build_dream_task(tmp_path):
    corpus = tmp_path / "corpus"
    digest = make_corpus(corpus)
    task = tmp_path / "task"
    assert build_dream_task(corpus, task, "tiny") == digest
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["metadata"] == {"corpus_name": "tiny", "corpus_sha256": digest}
    assert config["agent"]["network_mode"] == "allowlist" and config["agent"]["allowed_hosts"] == []
    assert config["verifier"]["network_mode"] == "no-network"
    assert config["artifacts"] == ["/memory"]
    assert (task / "tests" / "check_memory.py").is_file()
    assert (task / "environment" / "evidence" / "inputs" / "t0001.json").read_text() == '{"steps": []}'
    assert not (task / "environment" / "evidence" / "SHA256SUMS").exists()
    assert os.access(task / "tests" / "test.sh", os.X_OK)
    # The opaque-name-to-task mapping never enters the memory agent's image.
    assert not list(task.rglob("input-manifest.json"))


def test_dream_task_loads_in_harbor(tmp_path):
    from harbor.models.task.task import Task

    corpus = tmp_path / "corpus"
    make_corpus(corpus)
    build_dream_task(corpus, tmp_path / "task", "tiny")
    task = Task(tmp_path / "task")
    assert task.config.agent.network_mode.value == "allowlist"


def test_fetch_corpus_checks_release_digest(tmp_path, monkeypatch):
    import huggingface_hub

    from frontier_memory.corpus import RELEASE_REVISION, fetch_corpus

    source = tmp_path / "hf"
    digest = make_corpus(source)
    revisions = []

    def fake_snapshot_download(*a, local_dir, revision, **k):
        revisions.append(revision)
        shutil.copytree(source, local_dir, dirs_exist_ok=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert fetch_corpus(tmp_path / "out", expected=digest) == digest
    assert revisions == [RELEASE_REVISION]
    with pytest.raises(ValueError, match="not the release digest"):
        fetch_corpus(tmp_path / "out2", expected="0" * 64)


def test_fetch_corpus_checks_each_release_tag_against_its_own_digest(tmp_path, monkeypatch):
    import huggingface_hub

    from frontier_memory import corpus

    source = tmp_path / "hf"
    digest = make_corpus(source)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda *a, local_dir, **k: shutil.copytree(source, local_dir, dirs_exist_ok=True))
    monkeypatch.setitem(corpus.RELEASE_DIGESTS, "v0.9", digest)
    assert corpus.fetch_corpus(tmp_path / "old", revision="v0.9") == digest
    with pytest.raises(ValueError, match="not the release digest"):
        corpus.fetch_corpus(tmp_path / "current", revision=corpus.RELEASE_REVISION)
    assert corpus.RELEASE_SHA256 == corpus.RELEASE_DIGESTS[corpus.RELEASE_REVISION]


def test_fetch_corpus_cli_defaults_to_release_revision():
    from frontier_memory.cli import build_parser
    from frontier_memory.corpus import RELEASE_REVISION

    parser = build_parser()
    assert parser.parse_args(["fetch-corpus", "--out", "x"]).revision == RELEASE_REVISION
    assert parser.parse_args(["fetch-corpus", "--out", "x", "--revision", "main"]).revision == "main"


def test_release_task_toml_changes_only_name_and_canary():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_tasks import CANARY, release_task_toml

    with_task = 'version = "1.0"\n\n[task]\nname = "upstream/x"\nauthors = []\n\n[agent]\ntimeout_sec = 1.0\n'
    out = release_task_toml(with_task, "letta-ai/x", "x")
    assert out.startswith(f"# {CANARY}\n")
    assert tomllib.loads(out) == {"version": "1.0", "task": {"name": "letta-ai/x", "authors": []},
                                  "agent": {"timeout_sec": 1.0}}
    without_task = 'schema_version = "1.1"\n\n[agent]\ntimeout_sec = 1.0\n'
    assert tomllib.loads(release_task_toml(without_task, "letta-ai/y", "y")) == {
        "schema_version": "1.1", "task": {"name": "letta-ai/y"}, "agent": {"timeout_sec": 1.0}}


def test_cma_upload_preserves_utf8_and_line_endings(tmp_path):
    source = write(tmp_path / "inputs/t0001.jsonl", "")
    source.write_bytes('historical café 🧪\r\nPASS\r\n'.encode())
    write_sums(tmp_path)
    uploads = {}
    client = SimpleNamespace(create_memory=lambda store, **record: uploads.update({record["path"]: record["content"]}))
    manifest = upload_corpus(client, "input", tmp_path, max_bytes=8)
    reconstructed = b"".join(uploads[path].encode() for path in manifest["files"][0]["chunks"])
    assert reconstructed == source.read_bytes()
    assert all(len(content.encode()) <= 8 for content in uploads.values())


@pytest.mark.parametrize("invalid_path", [None, "/memory/../escape", "/evidence/source", "/memory/.hidden"])
def test_cma_export_normalizes_index_without_publishing_invalid_memory(tmp_path, invalid_path):
    content = "---\nname: _index\n---\r\n# Index\r\n"
    documents = [{"type": "memory", "path": "/memory/_index.md", "content": content}]
    if invalid_path:
        documents.append({"type": "memory", "path": invalid_path, "content": "invalid"})
    client = SimpleNamespace(list_memories=lambda *a, **k: documents)
    if invalid_path:
        with pytest.raises(ValueError):
            export_synthesized_memory(client, "output", tmp_path / "memory")
        assert not (tmp_path / "memory").exists()
    else:
        assert export_synthesized_memory(client, "output", tmp_path / "memory")["ok"]
        assert (tmp_path / "memory/MEMORY.md").read_bytes() == content.encode()


def test_task_export_uses_the_actual_public_package_name(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_tasks import replace_source_branding, source_brand_left

    source = write(tmp_path / "README.md",
                   "Run with the dreambench-eval package. DreamBench Eval results.\n")
    replace_source_branding(tmp_path)
    assert source.read_text() == (
        "Run with the frontier-memory package. Frontier Memory results.\n")
    assert source_brand_left(tmp_path) == []


def _jsonl(*rows: dict) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _claude_sample(*extra_rows: dict, u2028: bool = False) -> str:
    reply = "done\u2028here" if u2028 else "done"
    return _jsonl(
        {
            "type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False,
            "sessionId": "t0002", "timestamp": "2026-10-23T00:00:00.000Z",
            "message": {"role": "user", "content": "fix the bug"},
        },
        {
            "type": "assistant", "uuid": "u2", "parentUuid": "u1", "isSidechain": False,
            "sessionId": "t0002", "timestamp": "2026-10-23T00:00:05.500Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": reply}]},
        },
        {"type": "last-prompt", "lastPrompt": "fix the bug", "leafUuid": "u2", "sessionId": "t0002"},
        {"type": "cost-state", "sessionId": "t0002", "totalCostUSD": 0.9626},
        *extra_rows,
    )


def test_rewrite_claude_trailing_emits_full_native_records_and_preserves_prefix():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_corpus

    raw = _claude_sample(
        {"role": "user", "text": "missing edge case", "type": "user_message"},
        {"role": "user", "text": "thats not what i wanted", "type": "user_message"},
        u2028=True,
    )
    rewritten, count = export_corpus.rewrite_claude_trailing(raw, seed_key="t0002")
    assert count == 2
    # Deterministic and idempotent across re-runs.
    rewritten_again, count_again = export_corpus.rewrite_claude_trailing(raw, seed_key="t0002")
    assert rewritten_again == rewritten and count_again == 2
    assert export_corpus.rewrite_claude_trailing(rewritten, seed_key="t0002") == (rewritten, 0)
    assert export_corpus.validate_claude_code_jsonl(rewritten) == []

    # Earlier lines (including U+2028 inside JSON) are preserved byte-for-byte.
    orig_lines = raw[:-1].split("\n")
    new_lines = rewritten[:-1].split("\n")
    assert new_lines[:4] == orig_lines[:4]
    first_tail, second_tail = json.loads(new_lines[4]), json.loads(new_lines[5])
    assert first_tail["type"] == "user" and second_tail["type"] == "user"
    # parentUuid skips last-prompt/cost-state to chain from last conversational row u2.
    assert first_tail["parentUuid"] == "u2"
    assert second_tail["parentUuid"] == first_tail["uuid"]
    assert first_tail["uuid"] != second_tail["uuid"]
    assert first_tail["sessionId"] == "t0002" and second_tail["sessionId"] == "t0002"
    assert first_tail["isSidechain"] is False and second_tail["isSidechain"] is False
    assert first_tail["timestamp"] == "2026-10-23T00:00:06.500Z"
    assert second_tail["timestamp"] == "2026-10-23T00:00:07.500Z"
    assert first_tail["message"] == {"role": "user", "content": "missing edge case"}
    assert second_tail["message"] == {"role": "user", "content": "thats not what i wanted"}


def test_rewrite_claude_trailing_handles_sidechains_and_skips_non_claude():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_corpus

    # Standalone sidechain: preserve isSidechain=True and agentId so claude-code adapter keeps the session.
    standalone = _jsonl(
        {
            "type": "user", "uuid": "s1", "parentUuid": None, "isSidechain": True,
            "sessionId": "parent-1", "agentId": "sub-1", "timestamp": "2026-10-23T00:00:00.000Z",
            "message": {"role": "user", "content": "subtask"},
        },
        {
            "type": "assistant", "uuid": "s2", "parentUuid": "s1", "isSidechain": True,
            "sessionId": "parent-1", "agentId": "sub-1", "timestamp": "2026-10-23T00:00:02.000Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        },
        {"role": "user", "text": "worked great", "type": "user_message"},
    )
    fixed, count = export_corpus.rewrite_claude_trailing(standalone)
    assert count == 1 and export_corpus.validate_claude_code_jsonl(fixed) == []
    tail = json.loads(fixed.rstrip("\n").split("\n")[-1])
    assert tail["isSidechain"] is True and tail["agentId"] == "sub-1" and tail["parentUuid"] == "s2"

    # Embedded sidechain alongside parent rows: parentUuid targets parent row u2, not sidechain row sc1.
    embedded = _jsonl(
        {
            "type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False,
            "sessionId": "t1", "timestamp": "2026-10-23T00:00:00.000Z",
            "message": {"role": "user", "content": "hi"},
        },
        {
            "type": "assistant", "uuid": "u2", "parentUuid": "u1", "isSidechain": False,
            "sessionId": "t1", "timestamp": "2026-10-23T00:00:02.000Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        },
        {
            "type": "assistant", "uuid": "sc1", "parentUuid": "u2", "isSidechain": True,
            "sessionId": "t1", "timestamp": "2026-10-23T00:00:04.000Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "side"}]},
        },
        {"role": "user", "text": "looks good", "type": "user_message"},
    )
    fixed_emb, count_emb = export_corpus.rewrite_claude_trailing(embedded)
    assert count_emb == 1 and export_corpus.validate_claude_code_jsonl(fixed_emb) == []
    emb_tail = json.loads(fixed_emb.rstrip("\n").split("\n")[-1])
    assert emb_tail["isSidechain"] is False and emb_tail["parentUuid"] == "u2"
    assert emb_tail["timestamp"] == "2026-10-23T00:00:05.000Z"

    # ACP JSONL natively uses user_message and must be left untouched.
    acp = _jsonl(
        {"type": "user_message", "text": "do work"},
        {"type": "agent_message", "text": "done"},
        {"type": "user_message", "text": "looks good"},
    )
    assert export_corpus.detect_transcript_format(acp) == "acp-jsonl"
    assert export_corpus.rewrite_claude_trailing(acp) == (acp, 0)
    assert export_corpus.validate_claude_code_jsonl(acp) == []


def test_validate_claude_code_jsonl_catches_canonical_and_schema_traps():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_corpus

    # Trailing synthetic user_message.
    assert any("trailing non-native type 'user_message'" in p for p in export_corpus.validate_claude_code_jsonl(
        _claude_sample({"role": "user", "text": "nope", "type": "user_message"})
    ))
    # Minimal shape (missing uuid and timestamp -> breaks canonical source_order_id).
    minimal_issues = export_corpus.validate_claude_code_jsonl(
        _claude_sample({"type": "user", "message": {"role": "user", "content": "nope"}})
    )
    assert any("missing uuid" in p for p in minimal_issues)
    assert any("missing ISO-8601 timestamp" in p for p in minimal_issues)
    # Equal timestamp (<= preceding max -> canonical UUID tie-break hazard).
    equal_ts_issues = export_corpus.validate_claude_code_jsonl(
        _claude_sample({
            "type": "user", "uuid": "u3", "parentUuid": "u2", "isSidechain": False,
            "sessionId": "t0002", "timestamp": "2026-10-23T00:00:05.500Z",
            "message": {"role": "user", "content": "nope"},
        })
    )
    assert any("strictly after" in p for p in equal_ts_issues)
    # Different sessionId (triggers sourceGroupAmbiguous).
    sid_issues = export_corpus.validate_claude_code_jsonl(
        _claude_sample({
            "type": "user", "uuid": "u3", "parentUuid": "u2", "isSidechain": False,
            "sessionId": "other-session", "timestamp": "2026-10-23T00:00:06.500Z",
            "message": {"role": "user", "content": "nope"},
        })
    )
    assert any("sourceGroupAmbiguous" in p for p in sid_issues)
    # Non-trailing user_message inside Claude Code JSONL is still rejected after rewrite.
    mid = _jsonl(
        {
            "type": "user", "uuid": "u1", "parentUuid": None, "isSidechain": False,
            "sessionId": "t1", "timestamp": "2026-10-23T00:00:00.000Z",
            "message": {"role": "user", "content": "hi"},
        },
        {"role": "user", "text": "injected mid-file", "type": "user_message"},
        {
            "type": "assistant", "uuid": "u2", "parentUuid": "u1", "isSidechain": False,
            "sessionId": "t1", "timestamp": "2026-10-23T00:00:02.000Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        },
    )
    assert any("non-trailing non-native type 'user_message'" in p for p in export_corpus.validate_claude_code_jsonl(mid))


def test_export_corpus_cli_refuses_and_fixes_claude_trailing(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_corpus

    src = tmp_path / "prepared"
    write(
        src / "native" / "t0002.jsonl",
        _claude_sample({"role": "user", "text": "thats not what i wanted", "type": "user_message"}),
    )
    write(
        src / "native" / "t0003.jsonl",
        _jsonl({"type": "user_message", "text": "hi"}, {"type": "agent_message", "text": "ok"},
               {"type": "user_message", "text": "great"}),
    )

    out_fail = tmp_path / "out_fail"
    assert export_corpus.main([str(src), str(out_fail)]) == 1
    assert not out_fail.exists()
    err_report = json.loads(capsys.readouterr().out)
    assert "inputs/t0002.jsonl" in err_report["claude_code_issues"]

    out_fixed = tmp_path / "out_fixed"
    assert export_corpus.main([str(src), str(out_fixed), "--fix-claude-trailing"]) == 0
    ok_report = json.loads(capsys.readouterr().out)
    assert ok_report["fixed_claude_trailing"] == {"inputs/t0002.jsonl": 1}
    assert verify_corpus(out_fixed) == ok_report["corpus_sha256"]

    # Export also accepts an existing FrontierMemory corpus directory (inputs/ + SHA256SUMS).
    out_reexported = tmp_path / "out_reexported"
    assert export_corpus.main([str(out_fixed), str(out_reexported)]) == 0
    re_report = json.loads(capsys.readouterr().out)
    assert re_report["corpus_sha256"] == ok_report["corpus_sha256"]
    assert re_report["fixed_claude_trailing"] == {}

    # Smoke corpus exports cleanly without changes.
    smoke_src = Path(__file__).resolve().parents[1] / "smoke" / "corpus"
    smoke_out = tmp_path / "smoke_out"
    assert export_corpus.main([str(smoke_src), str(smoke_out)]) == 0
    assert verify_corpus(smoke_out) == verify_corpus(smoke_src)

    # Overlapping source/out directories are refused before rmtree.
    assert export_corpus.main([str(out_fixed), str(out_fixed)]) == 1
    assert out_fixed.exists()
