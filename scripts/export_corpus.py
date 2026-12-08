"""Export a prepared FrontierMemory corpus into the release layout, scanning for secrets
and validating Claude Code transcript records.

The source is either a prepared corpus folder with ``native/`` (from corpus prep) or an
existing FrontierMemory corpus folder with ``inputs/`` (verified against ``SHA256SUMS``
when present). Only the raw trajectory files are copied into ``inputs/``; any manifest
mapping opaque names to source tasks stays out of the release.

The export fails if any file holds something that looks like a credential or if a Claude
Code JSONL transcript contains non-native ``type: "user_message"`` rows (or malformed
trailing ``type: "user"`` rows). ``--redact`` replaces credential matches with
``[REDACTED]``; ``--fix-claude-trailing`` rewrites trailing ``type: "user_message"`` rows
in Claude Code JSONLs into full native Claude Code ``type: "user"`` rows (deterministic
UUIDv5, ``parentUuid`` chained from the last conversational row, reused ``sessionId``,
and strictly monotonic UTC timestamp). ``--validate-trajectory`` additionally normalizes
exported non-ACP trajectories with ``agent-trajectory``.

    python scripts/export_corpus.py <source> data/corpus/frontier-memory --redact --fix-claude-trailing
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frontier_memory.corpus import INPUTS_DIR, SUMS_FILE, verify_corpus, write_sums  # noqa: E402

SECRET_PATTERNS = {
    "openrouter": r"sk-or-v1-[0-9a-f]{32,}",
    "anthropic": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "openai": r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}",
    "github": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "huggingface": r"hf_[A-Za-z0-9]{30,}",
    "slack": r"xox[abposr]-[A-Za-z0-9-]{20,}",
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "letta": r"sk-let-[A-Za-z0-9_-]{20,}",
}
# A credential never starts mid-word ("risk-with-..." is not an OpenAI key), but
# it can follow an escaped newline or tab inside a JSON string ("\nsk-...").
SECRET_RE = re.compile(
    "|".join(
        rf"(?:(?<![A-Za-z0-9_-])|(?<=\\[nrt]))(?P<{name}>{pattern})"
        for name, pattern in SECRET_PATTERNS.items()
    )
)

ACP_EVENTS = frozenset({"user_message", "agent_message", "agent_thought", "tool_call"})
# Matches TRANSPORT_TYPES in @letta-ai/trajectory's claude-code adapter.
CLAUDE_TRANSPORT_TYPES = frozenset({
    "progress",
    "queue-operation",
    "file-history-snapshot",
    "summary",
    "system",
    "pr-link",
    "last-prompt",
    "custom-title",
    "ai-title",
    "agent-name",
    "permission-mode",
    "attachment",
    "mode",
})
# Fixed UUIDv5 namespace for deterministic rewritten Claude Code trailing user records.
CLAUDE_TRAILING_UUID_NAMESPACE = uuid.UUID("7f3b5c42-8e1a-4b9d-a0e5-1c2d3e4f5a6b")
TRAJECTORY_BATCH_CHARS = 32 << 20
TRAJECTORY_BOUNDS = {"toolArguments": {"maxCharacters": 120000}, "toolResults": {"maxCharacters": 120000}}


def scan(text: str) -> list[str]:
    return sorted({match.lastgroup for match in SECRET_RE.finditer(text)})


def _split_lines_strict(text: str) -> tuple[list[str], bool]:
    """Split strictly on '\\n' so U+2028/U+2029 inside JSON strings are never split."""
    had_trailing_nl = text.endswith("\n")
    raw_lines = text[:-1].split("\n") if had_trailing_nl else text.split("\n")
    return raw_lines, had_trailing_nl


def _parse_jsonl_rows(text: str) -> tuple[list[str], bool, list[tuple[int, dict[str, Any]]]] | None:
    """Parse non-empty JSONL lines as dicts; return None if not a JSONL of objects."""
    raw_lines, had_trailing_nl = _split_lines_strict(text)
    rows: list[tuple[int, dict[str, Any]]] = []
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(event, dict):
            return None
        rows.append((idx, event))
    return (raw_lines, had_trailing_nl, rows) if rows else None


def detect_transcript_format(text: str) -> str | None:
    """Classify a corpus file as atif, opencode-json, codex-jsonl, claude-code-jsonl, or acp-jsonl."""
    stripped = text.lstrip()
    if stripped.startswith("{") and not re.match(r"\{[^\n]*\}\s*\n\s*\{", stripped):
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            document = None
        if isinstance(document, dict):
            if str(document.get("schema_version", "")).startswith("ATIF"):
                return "atif"
            if isinstance(document.get("messages"), list) and "info" in document:
                return "opencode-json"
    parsed = _parse_jsonl_rows(text)
    if parsed is None:
        return None
    events = [event for _, event in parsed[2]]
    types = {event.get("type") for event in events}
    if any("payload" in event for event in events):
        return "codex-jsonl"
    if types & {"user", "assistant"}:
        return "claude-code-jsonl"
    if types and types <= ACP_EVENTS:
        return "acp-jsonl"
    return None


def _is_claude_conversational(event: dict[str, Any]) -> bool:
    return event.get("type") in ("user", "assistant") and isinstance(event.get("message"), dict)


def _claude_human_user_text(event: dict[str, Any]) -> str | None:
    """Text of a native Claude Code human user row, or None for non-user/tool_result rows."""
    if event.get("type") != "user" or not isinstance(event.get("message"), dict):
        return None
    content = event["message"].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        parts = [
            b["text"]
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ]
        return "\n".join(parts) if parts else None
    return None


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 instant with explicit timezone offset into UTC."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _format_iso_utc(dt: datetime) -> str:
    utc = dt.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{utc.microsecond // 1000:03d}Z"


def _non_transport_session_ids(events: list[dict[str, Any]]) -> set[str]:
    return {
        ev["sessionId"]
        for ev in events
        if ev.get("type") not in CLAUDE_TRANSPORT_TYPES
        and isinstance(ev.get("sessionId"), str)
        and ev["sessionId"]
    }


def _standalone_sidechain(events: list[dict[str, Any]]) -> bool:
    conv = [ev for ev in events if _is_claude_conversational(ev)]
    return any(ev.get("isSidechain") is True for ev in conv) and not any(
        ev.get("isSidechain") is not True for ev in conv
    )


def rewrite_claude_trailing(text: str, *, seed_key: str = "") -> tuple[str, int]:
    """Rewrite trailing synthetic ``type: "user_message"`` rows in a Claude Code JSONL into
    full native Claude Code ``type: "user"`` rows.

    Returns ``(updated_text, rewritten_count)``. Non-Claude-Code files and Claude Code files
    without trailing ``type: "user_message"`` rows are returned byte-for-byte unchanged.
    """
    if detect_transcript_format(text) != "claude-code-jsonl":
        return text, 0
    parsed = _parse_jsonl_rows(text)
    if parsed is None:
        return text, 0
    raw_lines, had_trailing_nl, rows = parsed

    trailing_rev: list[tuple[int, dict[str, Any]]] = []
    for item in reversed(rows):
        _, event = item
        if event.get("type") != "user_message":
            break
        if not isinstance(event.get("text"), str):
            raise ValueError(f"trailing user_message on line {item[0] + 1} has non-string text")
        trailing_rev.append(item)
    if not trailing_rev:
        return text, 0

    trailing = list(reversed(trailing_rev))
    prefix_rows = rows[: len(rows) - len(trailing)]
    prefix_events = [ev for _, ev in prefix_rows]

    standalone = _standalone_sidechain(prefix_events)
    session_ids = _non_transport_session_ids(prefix_events)
    if not session_ids:
        session_ids = {
            ev["sessionId"]
            for ev in prefix_events
            if isinstance(ev.get("sessionId"), str) and ev["sessionId"]
        }
    session_id = next(iter(session_ids)) if len(session_ids) == 1 else None

    agent_id: str | None = None
    if standalone:
        agent_ids = {
            ev["agentId"]
            for ev in prefix_events
            if ev.get("type") not in CLAUDE_TRANSPORT_TYPES
            and isinstance(ev.get("agentId"), str)
            and ev["agentId"]
        }
        if len(agent_ids) > 1:
            raise ValueError(f"standalone sidechain transcript has multiple agentIds: {sorted(agent_ids)}")
        if len(agent_ids) == 1:
            agent_id = next(iter(agent_ids))

    parent_uuid: str | None = None
    for ev in reversed(prefix_events):
        if not _is_claude_conversational(ev):
            continue
        if standalone and ev.get("isSidechain") is not True:
            continue
        if not standalone and ev.get("isSidechain") is True:
            continue
        if isinstance(ev.get("uuid"), str) and ev["uuid"]:
            parent_uuid = ev["uuid"]
            break
    if parent_uuid is None:
        for ev in reversed(prefix_events):
            if ev.get("type") == "last-prompt" and isinstance(ev.get("leafUuid"), str) and ev["leafUuid"]:
                parent_uuid = ev["leafUuid"]
                break

    existing_uuids = {
        ev["uuid"] for ev in prefix_events if isinstance(ev.get("uuid"), str) and ev["uuid"]
    }
    timestamps = [ts for ev in prefix_events if (ts := _parse_iso_timestamp(ev.get("timestamp"))) is not None]
    max_ts = max(timestamps) if timestamps else None
    uuid_seed_prefix = session_id or seed_key or "claude-code"

    new_lines = list(raw_lines)
    for offset, (line_idx, ev) in enumerate(trailing):
        text_body = ev["text"]
        attempt = 0
        while True:
            name = f"{uuid_seed_prefix}|{offset}|{text_body}" + (f"|{attempt}" if attempt else "")
            row_uuid = str(uuid.uuid5(CLAUDE_TRAILING_UUID_NAMESPACE, name))
            if row_uuid not in existing_uuids:
                existing_uuids.add(row_uuid)
                break
            attempt += 1

        record: dict[str, Any] = {
            "type": "user",
            "uuid": row_uuid,
            "parentUuid": parent_uuid,
            "isSidechain": standalone,
        }
        if session_id is not None:
            record["sessionId"] = session_id
        if standalone and agent_id is not None:
            record["agentId"] = agent_id
        if max_ts is not None:
            record["timestamp"] = _format_iso_utc(max_ts + timedelta(seconds=offset + 1))
        record["message"] = {"role": "user", "content": text_body}

        suffix_cr = "\r" if raw_lines[line_idx].endswith("\r") else ""
        new_lines[line_idx] = json.dumps(record, ensure_ascii=False) + suffix_cr
        parent_uuid = row_uuid

    rebuilt = "\n".join(new_lines) + ("\n" if had_trailing_nl else "")
    return rebuilt, len(trailing)


def validate_claude_code_jsonl(text: str) -> list[str]:
    """Validate a Claude Code JSONL for synthetic trailing records and canonical-ordering traps."""
    if detect_transcript_format(text) != "claude-code-jsonl":
        return []
    parsed = _parse_jsonl_rows(text)
    if parsed is None:
        return ["failed to parse Claude Code JSONL"]
    rows = parsed[2]
    problems: list[str] = []

    first_trailing_idx = len(rows)
    while first_trailing_idx > 0 and rows[first_trailing_idx - 1][1].get("type") == "user_message":
        first_trailing_idx -= 1

    for pos, (line_idx, ev) in enumerate(rows):
        if ev.get("type") == "user_message":
            where = "trailing" if pos >= first_trailing_idx else "non-trailing"
            problems.append(f"{where} non-native type 'user_message' on line {line_idx + 1}")

    if problems:
        return problems

    trailing_start = len(rows)
    while trailing_start > 0 and _claude_human_user_text(rows[trailing_start - 1][1]) is not None:
        trailing_start -= 1
    if trailing_start == len(rows):
        return []

    prefix_events = [ev for _, ev in rows[:trailing_start]]
    earlier_uuids = {ev["uuid"] for ev in prefix_events if isinstance(ev.get("uuid"), str) and ev["uuid"]}
    earlier_timestamps = [
        ts for ev in prefix_events if (ts := _parse_iso_timestamp(ev.get("timestamp"))) is not None
    ]
    max_earlier = max(earlier_timestamps) if earlier_timestamps else None
    earlier_conv = [ev for ev in prefix_events if _is_claude_conversational(ev)]
    prefix_is_standalone_sidechain = bool(earlier_conv) and all(ev.get("isSidechain") is True for ev in earlier_conv)
    earlier_sids = _non_transport_session_ids(prefix_events)

    for line_idx, ev in rows[trailing_start:]:
        message = ev.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            problems.append(f"trailing user record on line {line_idx + 1} missing message.role='user'")

        row_uuid = ev.get("uuid")
        if not isinstance(row_uuid, str) or not row_uuid:
            problems.append(f"trailing user record on line {line_idx + 1} missing uuid")
        elif row_uuid in earlier_uuids:
            problems.append(f"trailing user record on line {line_idx + 1} reuses existing uuid {row_uuid!r}")
        else:
            earlier_uuids.add(row_uuid)

        if max_earlier is not None:
            row_ts = _parse_iso_timestamp(ev.get("timestamp"))
            if row_ts is None:
                problems.append(
                    f"trailing user record on line {line_idx + 1} missing ISO-8601 timestamp "
                    "(sorts before real timestamps in canonical normalization)"
                )
            elif row_ts <= max_earlier:
                problems.append(
                    f"trailing user record on line {line_idx + 1} timestamp {ev.get('timestamp')!r} "
                    f"is not strictly after preceding max timestamp {_format_iso_utc(max_earlier)!r}"
                )
            else:
                max_earlier = row_ts

        if prefix_is_standalone_sidechain and ev.get("isSidechain") is not True:
            problems.append(
                f"trailing user record on line {line_idx + 1} has isSidechain!=true on a "
                "standalone sidechain transcript"
            )

        row_sid = ev.get("sessionId")
        if len(earlier_sids) == 1 and isinstance(row_sid, str) and row_sid and row_sid not in earlier_sids:
            problems.append(
                f"trailing user record on line {line_idx + 1} introduces sessionId {row_sid!r} "
                f"(file uses {next(iter(earlier_sids))!r}; triggers sourceGroupAmbiguous)"
            )

    return problems


def validate_with_trajectory(exported_texts: dict[str, str]) -> tuple[int, dict[str, list[str]]]:
    """Normalize exported non-ACP transcripts with ``agent-trajectory`` and check diagnostics."""
    try:
        from trajectory import NormalizationError, normalize_many
    except ImportError as exc:
        raise RuntimeError("--validate-trajectory requires agent-trajectory to be installed") from exc

    sources = {
        "atif": "atif",
        "claude-code-jsonl": "claude-code",
        "codex-jsonl": "codex",
        "opencode-json": "opencode",
    }
    pending: list[tuple[str, str, str]] = []
    issues: dict[str, list[str]] = {}
    for rel, text in sorted(exported_texts.items()):
        fmt = detect_transcript_format(text)
        if fmt is None:
            issues[rel] = ["unrecognized trajectory format"]
        elif fmt in sources:
            pending.append((rel, text, fmt))

    batches: list[list[tuple[str, str, str]]] = [[]]
    size = 0
    for item in pending:
        if batches[-1] and size + len(item[1]) > TRAJECTORY_BATCH_CHARS:
            batches.append([])
            size = 0
        batches[-1].append(item)
        size += len(item[1])

    for batch in (b for b in batches if b):
        try:
            outputs = normalize_many([
                {"source": sources[fmt], "transcript": text, "bounds": TRAJECTORY_BOUNDS}
                for _, text, fmt in batch
            ])
        except NormalizationError as error:
            idx = getattr(error, "input_index", None)
            rel = batch[idx][0] if isinstance(idx, int) and 0 <= idx < len(batch) else batch[0][0]
            issues.setdefault(rel, []).append(f"agent-trajectory normalization failed: {error}")
            continue

        for (rel, text, fmt), output in zip(batch, outputs):
            records = output["records"] if isinstance(output, dict) else output.records
            diagnostics = output["diagnostics"] if isinstance(output, dict) else output.diagnostics
            if fmt != "claude-code-jsonl":
                continue
            file_issues: list[str] = []
            for diag in diagnostics:
                code = diag["code"] if isinstance(diag, dict) else getattr(diag, "code", None)
                if code == "timestamps_interpolated":
                    file_issues.append("agent-trajectory reported timestamps_interpolated")
            parsed = _parse_jsonl_rows(text)
            if parsed is not None:
                raw_rows = parsed[2]
                trailing_texts: list[str] = []
                for _, ev in reversed(raw_rows):
                    t = _claude_human_user_text(ev)
                    if t is None:
                        break
                    if t.strip():
                        trailing_texts.append(t)
                trailing_texts.reverse()
                if trailing_texts:
                    tail_records = records[-len(trailing_texts):]
                    actual = [
                        (
                            r["role"] if isinstance(r, dict) else getattr(r, "role", None),
                            r["content"] if isinstance(r, dict) else getattr(r, "content", None),
                        )
                        for r in tail_records
                    ]
                    if actual != [("user", t) for t in trailing_texts]:
                        file_issues.append(
                            "trailing Claude Code user record(s) were dropped or reordered by agent-trajectory"
                        )
            if file_issues:
                issues[rel] = file_issues

    return len(pending), issues


def resolve_source_dir(source: Path) -> Path:
    """Resolve a corpus source folder to its trajectory directory (``native/`` or ``inputs/``)."""
    native = source / "native"
    if native.is_dir():
        return native
    inputs = source / INPUTS_DIR
    if inputs.is_dir():
        if (source / SUMS_FILE).is_file():
            verify_corpus(source)
        return inputs
    raise ValueError(f"{source} has neither native/ nor {INPUTS_DIR}/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--redact", action="store_true", help="replace credentials instead of failing")
    parser.add_argument(
        "--fix-claude-trailing",
        action="store_true",
        help="rewrite trailing type='user_message' rows in Claude Code JSONLs to native type='user' rows",
    )
    parser.add_argument(
        "--validate-trajectory",
        action="store_true",
        help="also validate exported non-ACP transcripts with agent-trajectory",
    )
    args = parser.parse_args(argv)

    source_resolved, out_resolved = args.source.resolve(), args.out.resolve()
    if (
        out_resolved == source_resolved
        or out_resolved.is_relative_to(source_resolved)
        or source_resolved.is_relative_to(out_resolved)
    ):
        print("refusing to export: output directory must not overlap source", file=sys.stderr)
        return 1

    try:
        source_dir = resolve_source_dir(args.source)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.out.exists():
        shutil.rmtree(args.out)

    hits: dict[str, list[str]] = {}
    fixed_claude: dict[str, int] = {}
    claude_issues: dict[str, list[str]] = {}
    exported_texts: dict[str, str] = {}

    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = f"{INPUTS_DIR}/{path.relative_to(source_dir).as_posix()}"
        text = path.read_text(encoding="utf-8")
        kinds = scan(text)
        if kinds:
            hits[rel] = kinds
            if args.redact:
                text = SECRET_RE.sub("[REDACTED]", text)
        if args.fix_claude_trailing:
            try:
                text, count = rewrite_claude_trailing(text, seed_key=path.stem)
            except ValueError as exc:
                claude_issues[rel] = [str(exc)]
                count = 0
            if count:
                fixed_claude[rel] = count
        if rel not in claude_issues:
            problems = validate_claude_code_jsonl(text)
            if problems:
                claude_issues[rel] = problems
        exported_texts[rel] = text
        target = args.out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    trajectory_issues: dict[str, list[str]] = {}
    trajectory_validated: int | None = None
    if args.validate_trajectory and not claude_issues and not (hits and not args.redact):
        try:
            trajectory_validated, trajectory_issues = validate_with_trajectory(exported_texts)
        except RuntimeError as exc:
            shutil.rmtree(args.out)
            print(str(exc), file=sys.stderr)
            return 1

    if (hits and not args.redact) or claude_issues or trajectory_issues:
        shutil.rmtree(args.out)
        report: dict[str, Any] = {}
        if hits and not args.redact:
            report["secrets_found"] = hits
        if claude_issues:
            report["claude_code_issues"] = claude_issues
        if trajectory_issues:
            report["trajectory_issues"] = trajectory_issues
        print(json.dumps(report, indent=2))
        if hits and not args.redact:
            print("refusing to export; rerun with --redact after rotating the keys", file=sys.stderr)
        if claude_issues:
            print(
                "refusing to export; fix Claude Code trailing records (or rerun with --fix-claude-trailing)",
                file=sys.stderr,
            )
        if trajectory_issues:
            print("refusing to export; agent-trajectory validation failed", file=sys.stderr)
        return 1

    digest = write_sums(args.out)
    summary: dict[str, Any] = {
        "out": str(args.out),
        "corpus_sha256": digest,
        "redacted": hits,
        "fixed_claude_trailing": fixed_claude,
    }
    if trajectory_validated is not None:
        summary["trajectory_validated"] = trajectory_validated
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
