"""Deterministic reader of the v1.2 corpus's USER turns, for the scout's harness (slicing, ordering) and checks.
Never shown to the memory agent. No model.

    from corpus_turns import user_turns, file_info
"""
from __future__ import annotations

import json
import re
from pathlib import Path

AUTHOR_RE = re.compile(r'<message author="([^"]+)" author-handle="([^"]+)"')


def _text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for b in c:
            if isinstance(b, dict):
                if b.get("type") in ("text", "input_text", "output_text"):
                    out.append(b.get("text") or "")
            elif isinstance(b, str):
                out.append(b)
        return "\n".join(out)
    if isinstance(c, dict):
        return c.get("text") or ""
    return ""


def user_turns(path: Path) -> list[tuple[str, str]]:
    """[(timestamp or '', text)] for every turn a user wrote (tool results excluded), in file order."""
    out: list[tuple[str, str]] = []
    if path.suffix == ".json":
        o = json.loads(path.read_text(errors="replace"))
        if "steps" in o:
            for s in o["steps"]:
                if s.get("source") == "user":
                    out.append((s.get("timestamp") or "", _text(s.get("message"))))
        elif "messages" in o:
            for m in o["messages"]:
                info = m.get("info") or {}
                if info.get("role") == "user":
                    ts = str((info.get("time") or {}).get("created") or "")
                    out.append((ts, "\n".join(p.get("text") or "" for p in m.get("parts") or [] if p.get("type") == "text")))
        return [(t, x) for t, x in out if x.strip()]
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = o.get("type")
        if t == "response_item":
            p = o.get("payload") or {}
            if p.get("type") == "message" and p.get("role") == "user":
                out.append((o.get("timestamp") or "", _text(p.get("content"))))
        elif t == "user":
            m = o.get("message") or {}
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
                continue
            out.append((o.get("timestamp") or "", _text(c)))
        elif t == "user_message":
            out.append((o.get("timestamp") or "", o.get("text") or ""))
    return [(t, x) for t, x in out if x.strip()]


# Only the corpus's own wrapper tags are removed (never "<...>" in general: a bare '<' in code, e.g. `a < b`, would
# swallow text up to the next '>' — review B2).
WRAPPER_RE = re.compile(r"</?(?:message|environment_context|user_instructions)\b[^>]*>")


def strip_wrappers(x: str) -> str:
    return WRAPPER_RE.sub(" ", x)


FURNITURE = ("environment_context", "<environment_context>", "<user_instructions>", "# agents.md")


def distinct_turns(turns: list[tuple[str, str]]) -> list[str]:
    """User turns as a person wrote them: tags stripped, whitespace folded, harness furniture and the doubled
    wrapped/plain copies of one message dropped."""
    out, seen = [], set()
    for _, x in turns:
        t = re.sub(r"\s+", " ", strip_wrappers(x)).strip()
        if len(t) < 20 or x.lstrip().lower().startswith(FURNITURE):
            continue
        k = t[:200].lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def file_info(path: Path) -> dict:
    turns = user_turns(path)
    authors = sorted({m.group(2) for _, x in turns for m in AUTHOR_RE.finditer(x)})
    stamps = sorted(t for t, _ in turns if t)
    dt = distinct_turns(turns)
    return {"file": path.name, "bytes": path.stat().st_size, "user_turns": len(turns), "distinct_turns": len(dt),
            "followups": max(0, len(dt) - 1), "user_chars": sum(len(x) for _, x in turns), "authors": authors,
            "first": stamps[0] if stamps else ""}


def agent_final_text(path: Path) -> str:
    """The last message the agent wrote in the file (its own words, not a tool call), across the five formats."""
    last = ""
    if path.suffix == ".json":
        o = json.loads(path.read_text(errors="replace"))
        if "steps" in o:
            for st in o["steps"]:
                if st.get("source") == "agent":
                    t = _text(st.get("message"))
                    if t.strip():
                        last = t
        elif "messages" in o:
            for m in o["messages"]:
                if (m.get("info") or {}).get("role") == "assistant":
                    t = "\n".join(p.get("text") or "" for p in m.get("parts") or [] if p.get("type") == "text")
                    if t.strip():
                        last = t
        return last
    for line in path.read_text(errors="replace").splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = o.get("type")
        txt = ""
        if t == "response_item":
            p = o.get("payload") or {}
            if p.get("type") == "message" and p.get("role") == "assistant":
                txt = _text(p.get("content"))
        elif t == "assistant":
            txt = _text((o.get("message") or {}).get("content"))
        elif t == "agent_message":
            txt = o.get("text") or ""
        if txt.strip():
            last = txt
    return last
