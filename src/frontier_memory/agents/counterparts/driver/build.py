"""Counterparts memory build, CONTAINER FORK of the scout's tools/build.py (Harbor memory-generation task).

Container changes (plumbing only; the prompts, slicing, session flags and consolidation grouping are unchanged):
- paths come from the environment (CP_INPUTS, CP_WORK, CP_LOGS, CP_INSTRUCTION, CP_ROOT, CP_BUN, CP_WEIGHTS);
- the macOS sandbox-exec profile and its self-test are gone: Harbor's task network allows only the model API host,
  and each session's Claude Code permissions (tools, allow/deny lists below) are the file and tool limits;
- no live-store count (there is no live store here) and no fixed 800-file corpus check (the corpus is whatever
  /evidence/inputs holds; its file digest is recorded);
- the canary drops its two checks that needed the scout's checks.py (a scout-only audit module, not installed);
- a clean stop (wall clock, caps) goes on to consolidation, since there is no later --continue in a container;
- sessions start in /evidence and list their files by absolute path (/evidence/inputs/<file>); file tools are allowed
  only under /evidence/inputs, and /proc and the auth folder are denied by rule as well as by the OS user;
- a 429 (rate_limit_error) never stops the build on either auth path: the auth proxy retries it, and a quickly failed
  session is re-queued with backoff (3 times); only usage-limit wording stops it;
- SIGTERM kills every running session's process group before exiting;
- the night and the export are separate stages run by pipeline.py, not by this file.

Phases: A reading (parallel `claude -p` sessions over slices of the evidence, saving through Counterparts'
`remember`), B consolidation (one session per group of related memories). The night and the export are pipeline.py's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from corpus_turns import file_info  # noqa: E402

# Container paths (all from the environment pipeline.py sets).
INPUTS = Path(os.environ.get("CP_INPUTS", "/evidence/inputs"))
VIEW = INPUTS.parent  # /evidence: sessions start here; prompts name files by absolute path
WORK = Path(os.environ.get("CP_WORK", "/tmp/counterparts-work"))
LOGS = Path(os.environ.get("CP_LOGS", "/logs/agent/counterparts"))
RUNS = LOGS / "runs"
STORES = WORK / "stores"
TMP = WORK / "tmp"
INSTRUCTION = Path(os.environ.get("CP_INSTRUCTION", str(WORK / "instruction.md")))  # Harbor's instruction, unchanged
INSTRUCTION_SHA = None
BUN = Path(os.environ.get("CP_BUN", "/opt/counterparts-harness/bun/bin/bun"))
CP_ROOT = Path(os.environ.get("CP_ROOT", "/opt/counterparts-harness/counterparts"))
SERVE_AT = CP_ROOT / "tools" / "harness" / "serve-at.ts"
WEIGHTS = Path(os.environ.get("CP_WEIGHTS", str(CP_ROOT / "node_modules" / "counterparts-model-potion")))
SHIM_DIR = Path(os.environ.get("CP_SHIM_DIR", str(Path(__file__).resolve().parent / "bin")))

READ_TOOLS = ["Read", "Grep", "Glob", "Bash"]
AUTH_KIND = os.environ.get("CP_AUTH_KIND", "oauth")
# Claude Code permission rules: "//abs/path" is an absolute path. The whole /evidence tree (it holds only inputs/):
# with only inputs/** allowed, a bare `ls` after `cd /evidence/inputs` was refused (the folder itself is not under /**).
_IN = f"/{VIEW.as_posix()}/**"
# Claude Code spills a large tool result to <its config dir>/projects/<p>/tool-results/<id>.txt and the session reads
# it back from there (rehearsal 12-01: refused under the old //tmp/** deny, so those reads were lost). Each session's
# config dir is under WORK/claude-config/<session>/ and holds only Claude Code's own state: the credential never
# reaches a Claude Code process (it gets a placeholder; the auth proxy holds the real one).
_SPILL = f"/{(WORK / 'claude-config').as_posix()}/**/tool-results/**"
FILE_RULES = [f"Read({_IN})", f"Grep({_IN})", f"Glob({_IN})", f"Read({_SPILL})", f"Grep({_SPILL})", f"Glob({_SPILL})"]
# Deny rules win over allow rules, so /tmp is no longer denied wholesale; the store and the temp dirs are.
FILE_DENY = ["Read(//proc/**)", "Read(//opt/counterparts-harness/auth/**)", "Read(//root/**)", "Read(//home/**)",
             "Read(//logs/**)", f"Read(/{(WORK / 'stores').as_posix()}/**)", f"Read(/{(WORK / 'tmp').as_posix()}/**)",
             "Grep(//proc/**)", "Glob(//proc/**)"]
BASH_READONLY = ["jq", "grep", "egrep", "head", "tail", "sed -n", "wc", "ls", "cut", "sort", "uniq", "tr", "cat", "file", "stat", "du",
                 "echo", "printf", "nl", "cd"]  # container: cd (sessions start in /evidence and often cd to inputs/)  # no find (-exec runs anything; Glob covers it), no xargs
MCP_TOOLS = ["mcp__counterparts__remember", "mcp__counterparts__recall"]
DENY = ["Write", "Edit", "NotebookEdit", "WebSearch", "WebFetch", "Task", "Agent", "Skill", "Workflow", "SendMessage", "LSP",
        "mcp__counterparts__status", "mcp__counterparts__session_end", "mcp__counterparts__chapter", "mcp__counterparts__scope",
        "mcp__counterparts__self_page", "mcp__counterparts__dream", "mcp__counterparts__reflect", "mcp__counterparts__meet",
        "Bash(rm:*)", "Bash(mv:*)", "Bash(cp:*)", "Bash(tee:*)", "Bash(python:*)", "Bash(python3:*)", "Bash(node:*)",
        "Bash(bun:*)", "Bash(sqlite3:*)", "Bash(curl:*)", "Bash(wget:*)", "Bash(git:*)", "Bash(sed -i:*)", "Bash(awk:*)",
        "Bash(find:*)", "Bash(xargs:*)", "Bash(env:*)", "Bash(printenv:*)", "Bash(open:*)", "Bash(osascript:*)"] + FILE_DENY
# The CLI's own words (grepped from the 2.1.332 binary, 11-24): "You've hit your limit / session limit / weekly limit /
# monthly spend limit / fast limit", "Usage limit reached", "usage limit resets", "extra usage …". Any mention of extra
# usage stops the run too: if the account has it, the next tokens would cost money. Read only from the CLI's own
# channels (result text, error results, stderr, non-JSON lines), never from tool output, which quotes the corpus.
LIMIT_WORDS = ("you've hit your", "usage limit", "weekly limit", "session limit", "spend limit", "fast limit", "limit reached",
               "out of extra usage", "extra usage", "rate_limit_error", "limit · resets", "limit resets")
# Container: a 429 (rate_limit_error) is a rate limit to wait out on both auth paths, never a stop; only usage-limit
# wording stops the build. The auth proxy retries 429s, and a quickly failed session is re-queued with backoff.
LIMIT_WORDS = tuple(w for w in LIMIT_WORDS if w != "rate_limit_error")
ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "LC_CTYPE")


def child_env(run: str, session: str | None = None, path_first: Path | None = None) -> dict[str, str]:
    """An ALLOWLIST environment (review S3): nothing of the caller's reaches a memory-agent process except these."""
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    env.update({"SCOUT_RUN": run, "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1"})
    if session:
        env["SCOUT_SESSION"] = session
    if path_first is not None:
        env["PATH"] = f"{path_first}:{env.get('PATH', '/usr/bin:/bin')}"
    return env

HARNESS_NOTE = """How this run works (the Counterparts harness note, the same for every session of this run):
- The evidence above is in ./evidence/inputs/ in your working directory. This session covers only the files listed at the end; other sessions read the rest and save into the same memory.
- The files are JSON or JSONL agent session logs, many over 1 MB. Read them in bounded pieces (jq, grep, head, sed -n) rather than whole. Read every turn a user wrote, in full: what people say is the most valuable evidence. Then read enough of the agent's work, and the last message, to know what was done and how it turned out.
- Save as you go, after each file, not at the end: a session can be cut off, and what is not saved is lost.
- Your memory is Counterparts. You do not write files: you save with the `remember` tool, one idea per call, several calls in parallel in one turn. A fixed export later writes what you saved into /memory/ for the fresh agent. `recall` (mode "facts") shows what is already held, including what other sessions saved.
- Keep what people say about how they want work done: standing preferences, rules, rulings on a question. Save each in their words, with the title starting with the person's name in brackets (for example "[Dana Reyes] wants a plan agreed before any code change"), about "owner", saidBy "owner", occurredOn the date they said it, and tags that include "preference", the area it concerns, and "standing" when they meant it to hold beyond the task at hand. Say what it covers (which projects, which kinds of change).
- Save who the people are: one memory of kind "person" for each, about "owner", with their name, handle and role.
- The newest word wins. A later ruling on the same point replaces the earlier one: when `remember` shows you an older memory the new one replaces, settle the two (remember with settle {holds: the new id, over: the old id, how: "changed"}, or how "corrected" if the old one was wrong). Do the same when you find the older one with recall.
- Also save the other durable lessons the instruction asks for (methods, environment facts, checks, failed approaches). Start each one's title with a short bracketed label naming the kind of task, as a fresh agent would recognise it from its own prompt (for example "[terraform module upgrade]"), and tag it with that kind of task and the environment. Save a procedure worth reusing as kind "skill", its title saying when to use it.
- Never save answers: no final values, record ids, patches, diff hunks or copies of a prior final artifact.
- When you have read all your files and saved what they teach, reply DONE."""

REPLAY_REQUEST = """This session is the run's last pass over the memory. Every evidence file has now been read by earlier sessions, which saved into this memory; you do not need to read the evidence again.
For each person whose preferences were saved: recall them (mode "facts", one question per area), group them by area, and save one consolidated memory per area with the rule as it stands now: the newest statement wins, its condition kept, the date of the latest statement as occurredOn, the title starting with the person's name in brackets, and tags "preference" and "standing". Settle each older memory it replaces (settle {holds: the new id, over: the old id, how: "changed"}). Keep a preference that holds for only one project marked as such. Then reply DONE."""


def log(run_dir: Path, s: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {s}"
    print(line, flush=True)
    with open(run_dir / "build.log", "a") as f:
        f.write(line + "\n")


def live_count() -> str:
    return "n/a (container: no live store)"


def check_view() -> dict:
    """Container: the corpus is whatever Harbor put in /evidence/inputs; record its size and a digest of its files."""
    files = sorted(p for p in INPUTS.iterdir() if p.is_file())
    h = hashlib.sha256()
    for p in files:
        h.update(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  inputs/{p.name}\n".encode())
    return {"ok": len(files) > 0, "files": len(files), "inputs_sha256": h.hexdigest()}


def repo_of(path: Path) -> str:
    if path.suffix != ".json":
        return ""
    try:
        o = json.loads(path.read_text(errors="replace"))
    except json.JSONDecodeError:
        return ""
    ag = (o.get("agent") or {}).get("extra") or {}
    return ((ag.get("git") or {}).get("repository_url") or "") if isinstance(ag, dict) else ""


def opening(path: Path) -> str:
    """The first user turn that is not harness furniture, whitespace-folded: a corpus signal for 'the same kind of task'."""
    from corpus_turns import user_turns
    for _, x in user_turns(path):
        t = " ".join(x.split())
        if t.startswith("<environment_context>") or len(t) < 20:
            continue
        return t[:100].lower()
    return ""


PROMPTS = Path(__file__).resolve().parent / "prompts"
ONLY_FILES: set[str] | None = None  # --only-files: a mini build over a named subset of the evidence


def load_prompt_set(name: str) -> tuple[str, str]:
    """'note' = the scout's HARNESS_NOTE + REPLAY_REQUEST. Otherwise prompts/<name>.md: sections split on lines of
    '---'; section 1 is READ (given after instruction.md to each reading session), section 2 is CONSOLIDATE (the
    replay); each section's first '## ' heading line is dropped."""
    if name == "note":
        return HARNESS_NOTE, REPLAY_REQUEST
    parts = (PROMPTS / f"{name}.md").read_text().split("\n---\n")
    def body(t: str) -> str:
        lines = t.strip().splitlines()
        return "\n".join(lines[1:] if lines and lines[0].startswith("## ") else lines).strip()
    return body(parts[1]), body(parts[2])


READ_NOTE, CONSOLIDATE_REQUEST = HARNESS_NOTE, REPLAY_REQUEST
LABEL_RE = re.compile(r"^\s*\[([^\]]{1,120})\]")
SRC_RE = re.compile(r"\bt\d{4}\.jsonl?\b")


GENERIC_TAGS = {"episode", "accepted", "rejected", "corrected", "unknown", "preference", "standing", "skill", "lesson"}


def _words(t: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", (t or "").lower()))


def _subgroup(rs: list, cap: int = 25, thr: float = 0.35) -> list[list]:
    """Split a big request group by opening-sentence overlap (the first 300 chars of each episode body): greedy,
    deterministic (id order). Small groups stay whole."""
    if len(rs) <= cap:
        return [rs]
    clusters: list[tuple[set, list]] = []
    for r in sorted(rs, key=lambda r: r["id"]):
        w = _words((r["body"] or "")[:300])
        best, bi = 0.0, -1
        for i, (cw, _) in enumerate(clusters):
            j = len(w & cw) / max(1, len(w | cw))
            if j > best:
                best, bi = j, i
        if bi >= 0 and best >= thr:
            clusters[bi][1].append(r)
            clusters[bi][0].update(w)
        else:
            clusters.append((set(w), [r]))
    return [c for _, c in clusters]


PERSON_PACK = 70  # most memories one person-group session gets (preferences plus that pack's episodes)


def consolidation_groups(store: Path, max_items: int = 120) -> list[dict]:
    """Deterministic grouping for the import prompt's consolidation (no model): one group per kind of request whose
    episodes (tag 'episode') are 2+ and include a non-accepted verdict, and one per person (bracketed name on
    'preference' memories). Each lists its memories (id, title) and the source files they cite."""
    con = sqlite3.connect(f"file:{store / 'counterparts.sqlite'}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    tags: dict[str, set] = {}
    for r in con.execute("select memory_id, tag from memory_tags"):
        tags.setdefault(r["memory_id"], set()).add(r["tag"].lower())
    rows = con.execute("select id, title, body, kind from memories where type='memory' and archived=0 and superseded_by is null").fetchall()
    con.close()
    req: dict[str, list] = {}
    ppl: dict[str, list] = {}
    for r in rows:
        m = LABEL_RE.match(r["title"] or "")
        if not m:
            continue
        key = " ".join(m.group(1).lower().split())
        t = tags.get(r["id"], set())
        if "episode" in t:
            req.setdefault(key, []).append(r)
        elif "preference" in t or "standing" in t:
            ppl.setdefault(key, []).append(r)
    # A person's group also carries the episodes they asked for (tagged with their name), variables first, so the
    # case-table and keeps-having-to-say steps can see every pair.
    # A large person group is split by area: its episodes are packed by kind of request (variables first within each),
    # and every pack carries the person's preference memories, so no session sees more than about PERSON_PACK items.
    eps = [(k, r) for k, rs in req.items() for r in rs]
    split: dict[str, list] = {}
    for key, prefs in ppl.items():
        mine: dict[str, list] = {}
        for k, r in eps:
            if key in tags.get(r["id"], set()):
                mine.setdefault(k, []).append(r)
        for rs in mine.values():
            rs.sort(key=lambda r: (" = " not in (r["body"] or ""), r["id"]))
        if len(prefs) + sum(len(v) for v in mine.values()) <= PERSON_PACK:
            split[key] = prefs + sorted((r for v in mine.values() for r in v), key=lambda r: (" = " not in (r["body"] or ""), r["id"]))
            continue
        room = max(20, PERSON_PACK - min(len(prefs), 40))
        packs: list[list] = [[]]
        for k in sorted(mine, key=lambda k: -len(mine[k])):
            for i in range(0, len(mine[k]), room):
                chunk = mine[k][i:i + room]
                if len(packs[-1]) + len(chunk) > room:
                    packs.append([])
                packs[-1] += chunk
        for i, pk in enumerate(p for p in packs if p):
            split[f"{key} #{i + 1}"] = prefs[:40] + pk
    ppl = split
    sub: dict[str, list] = {}
    for key, rs in req.items():
        parts = _subgroup(rs)
        for i, part in enumerate(parts):
            sub[key if len(parts) == 1 else f"{key} #{i + 1}"] = part
    req = sub
    person_keys = set(ppl)
    gtags = {key: ({t for r in rs for t in tags.get(r["id"], set())} - GENERIC_TAGS - person_keys) for key, rs in req.items()}
    out = []
    for kind, d, need in (("request", req, 2), ("person", ppl, 1)):
        for key, rs in sorted(d.items()):
            if len(rs) < need:
                continue
            if kind == "request" and all("accepted" in tags.get(r["id"], set()) for r in rs):
                continue
            rs = rs[:max_items] if kind == "person" else sorted(rs, key=lambda r: r["id"])[:max_items]
            srcs = sorted({f for r in rs for f in SRC_RE.findall((r["title"] or "") + " " + (r["body"] or ""))})
            related = []
            if kind == "request":
                for k2, rs2 in sorted(req.items()):
                    if k2 != key and gtags[key] & gtags[k2]:
                        related.append(f"- \"{k2}\" ({len(rs2)} episodes): " + "; ".join(f"{r['id']} {(r['title'] or '')[:90]}" for r in rs2[:8]))
            out.append({"kind": kind, "key": key, "ids": [r["id"] for r in rs], "sources": srcs,
                        "lines": [f"- {r['id']} | {(r['title'] or '')[:160]}" for r in rs], "related": related[:6]})
    return out


def group_prompt(instruction: str, g: dict) -> str:
    head = f"Your group: the {'kind of request' if g['kind'] == 'request' else 'person'} \"{g['key']}\" ({len(g['ids'])} memories)."
    src = "\n".join(f"- {INPUTS}/{f}" for f in g["sources"]) or "- (none cited)"
    rel = "\n".join(g.get("related") or []) or "- (none)"
    return (f"{instruction}\n\n{CONSOLIDATE_REQUEST}\n\n{head}\nMemories:\n" + "\n".join(g["lines"]) + f"\nSource files they cite:\n{src}\n"
            + f"Related groups (same environment):\n{rel}\n")


def plan_slices(files_per_session: int, max_bytes: int, max_user_chars: int = 100_000) -> list[dict]:
    """Corpus signals only. Group by (named author, repository, or else the task's opening words); inside a group,
    oldest first; pack groups into sessions under three caps (files, raw bytes, characters users wrote). Sessions then
    run in order of their FOLLOW-UP user turns (distinct turns after the first: clarifications, rulings, feedback),
    so a budget cut drops the sessions with the least back-and-forth. (Chosen after reading the research notes, which
    show the lost preferences sat in follow-up turns; the signal itself is read from the corpus alone.)"""
    rows = []
    for p in sorted(INPUTS.iterdir()):
        if ONLY_FILES is not None and p.name not in ONLY_FILES:
            continue
        r = file_info(p)
        r["repo"] = repo_of(p)
        r["key"] = (",".join(r["authors"]), r["repo"] or opening(p))
        rows.append(r)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["key"], []).append(r)
    order = sorted(groups.values(), key=lambda g: (-sum(r["followups"] for r in g), g[0]["file"]))
    packed, cur = [], []

    def flush():
        nonlocal cur
        if cur:
            packed.append(sorted(cur, key=lambda r: (r["first"], r["file"])))
        cur = []

    for g in order:
        for r in sorted(g, key=lambda r: (r["first"], r["file"])):
            if cur and (len(cur) >= files_per_session or sum(x["bytes"] for x in cur) + r["bytes"] > max_bytes
                        or sum(x["user_chars"] for x in cur) + r["user_chars"] > max_user_chars):
                flush()
            cur.append(r)
    flush()
    packed.sort(key=lambda c: (-sum(r["followups"] for r in c), -sum(r["user_chars"] for r in c), c[0]["file"]))
    return [{"id": f"s{i + 1:03d}", "files": [r["file"] for r in c], "bytes": sum(r["bytes"] for r in c),
             "user_chars": sum(r["user_chars"] for r in c), "followups": sum(r["followups"] for r in c),
             "named": sum(1 for r in c if r["authors"])} for i, c in enumerate(packed)]


def session_prompt(instruction: str, files: list[str], sizes: dict[str, int]) -> str:
    lines = [f"- {INPUTS}/{f} ({sizes[f] // 1024} KB)" for f in files]
    return f"{instruction}\n\n{READ_NOTE}\n\nYour files for this session ({len(files)}, oldest first):\n" + "\n".join(lines) + "\n"


def mcp_config(store: Path, session: str) -> dict:
    return {"mcpServers": {"counterparts": {
        "type": "stdio", "command": str(BUN), "args": ["--no-install", str(SERVE_AT)],
        "env": {"COUNTERPARTS_DATA_DIR": str(store), "HARNESS_NOW": str(int(time.time() * 1000)), "HARNESS_TIME_ZONE": "UTC",
                "COUNTERPARTS_SESSION": session, "COUNTERPARTS_SCOPE": str(VIEW), "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1",
                "TMPDIR": str(TMP / "tmp"), "BUN_INSTALL_CACHE_DIR": str(TMP / "bun-cache"),
                "COUNTERPARTS_STATIC_WEIGHTS_DIR": str(WEIGHTS)}}}}


def claude_cmd(shim: Path, model: str, effort: str, cfg: Path, tools: list[str], allowed: list[str], max_turns: int) -> list[str]:
    return [str(shim), "-p", "--model", model, "--effort", effort, "--output-format", "stream-json", "--verbose",
            "--setting-sources", "", "--strict-mcp-config", "--mcp-config", str(cfg),
            "--tools", ",".join(tools), "--allowedTools", ",".join(allowed), "--disallowedTools", ",".join(DENY),
            "--permission-mode", "dontAsk", "--no-session-persistence", "--max-turns", str(max_turns)]


def read_log(path: Path) -> dict:
    """Usage summed per distinct assistant message (so a killed session still counts), tool calls, remember results
    and their errors, permission denials, compactions, the result, and any limit sign from the CLI's own channels."""
    usage, seen, tools, result, init = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}, set(), {}, None, None
    models: set[str] = set()
    limit, why = False, ""
    denied = compactions = remember_errors = remember_results = 0
    names: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            if any(w in line.lower() for w in LIMIT_WORDS):
                limit, why = True, "non-JSON line: " + line[:160]
            continue
        t = o.get("type")
        if t == "system" and o.get("subtype") == "init":
            init = {k: o.get(k) for k in ("model", "cwd", "tools", "mcp_servers", "plugins", "permissionMode")}
        elif t == "system" and o.get("subtype") == "compact_boundary":
            compactions += 1
        elif t == "assistant":
            m = o.get("message") or {}
            if m.get("model"):
                models.add(m["model"])
            if m.get("model") == "<synthetic>":
                txt = json.dumps(m.get("content"))[:300].lower()
                if any(w in txt for w in LIMIT_WORDS):
                    limit, why = True, "synthetic message: " + txt[:160]
            mid = m.get("id")
            if mid and mid not in seen:
                seen.add(mid)
                u = m.get("usage") or {}
                usage["input"] += u.get("input_tokens") or 0
                usage["cache_write"] += u.get("cache_creation_input_tokens") or 0
                usage["cache_read"] += u.get("cache_read_input_tokens") or 0
                usage["output"] += u.get("output_tokens") or 0
            for c in m.get("content") or []:
                if c.get("type") == "tool_use":
                    tools[c.get("name")] = tools.get(c.get("name"), 0) + 1
                    names[c.get("id")] = c.get("name")
        elif t == "user":
            for c in (o.get("message") or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    name = names.get(c.get("tool_use_id"), "")
                    if name == "mcp__counterparts__remember":
                        remember_results += 1
                        body = json.dumps(c.get("content"))[:600]
                        if c.get("is_error") or '\\"stored\\": false' in body and "settle" not in body:
                            remember_errors += 1
                    if c.get("is_error"):
                        txt = json.dumps(c.get("content"))[:400].lower()
                        if "permission" in txt or "not allowed" in txt or "denied" in txt or "operation not permitted" in txt:
                            denied += 1
        elif t == "result":
            result = {k: o.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "total_cost_usd", "result")}
            if result.get("result"):
                result["result"] = str(result["result"])[:500]
            txt = str(o.get("result") or "").lower()
            if any(w in txt for w in LIMIT_WORDS):
                limit, why = True, "result: " + txt[:160]
    return {"usage": usage, "messages": len(seen), "tools": tools, "result": result, "init": init, "models": sorted(models),
            "limit_hit": limit, "limit_why": why, "denied": denied, "compactions": compactions,
            "remember_results": remember_results, "remember_errors": remember_errors}


# THE TOKEN CEILING: a running sum over every session; no new session starts once it passes CAP_SHARE of a ceiling.
CEILING = {"cache_write": 30_000_000, "cache_read": 900_000_000, "output": 3_000_000}
CAP_SHARE = 0.8
RESERVE = {"replay": {"cache_write": 600_000, "cache_read": 8_000_000, "output": 150_000},
           "night": {"cache_write": 400_000, "cache_read": 2_000_000, "output": 60_000}}


# Weighted tokens: API price ratios relative to plain input, as a stand-in for what the weekly limit counts.
WEIGHT = {"input": 1.0, "cache_write": 1.25, "cache_read": 0.1, "output": 5.0}


def weighted(u: dict) -> float:
    return sum(WEIGHT[k] * (u.get(k, 0) or 0) for k in WEIGHT)


def over_cap(total: dict, share: float = CAP_SHARE, plus: dict | None = None) -> str | None:
    for k, lim in CEILING.items():
        v = total.get(k, 0) + (plus or {}).get(k, 0)
        if v > lim * share:
            return f"{k} {v} > {share:.0%} of {lim}"
    return None


def canary_gate(a, run_dir: Path, sl: dict, r: dict, slices: list[dict]) -> dict:
    """The canary is the densest slice (most follow-up turns), so 'canary x slices' would overstate the build. Each
    other slice is costed at between half and all of the canary, by its share of the canary's user characters; the
    same weight projects the reading time (review B3: gated, not only reported)."""
    n_slices = len(slices)
    weight = sum(min(1.0, 0.5 + 0.5 * x["user_chars"] / max(1, sl["user_chars"])) for x in slices)
    # Container: the scout's checks.py audit module is not installed, so the user-turn share and the tool audit are not run.
    ut = {"all_share": None, "followup_share": None, "files_below_1": None}
    audit = {k: None for k in ("tool_calls", "violations", "web", "paths_outside_view", "by_eye")}
    init = r.get("init") or {}
    servers = {m.get("name"): m.get("status") for m in (init.get("mcp_servers") or [])}
    proj = {k: round(r["usage"][k] * weight) for k in CEILING}
    mins = r["secs"] / 60
    proj_min = mins + mins * (weight - 1) / a.workers
    c = {
        "finished": (r["result"] or {}).get("subtype") == "success" and not r["killed"],
        "remembered": r["remembers"] - r["remember_errors"] >= 1,
        "remember_errors_low": r["remember_errors"] <= max(1, 0.2 * r["remember_results"]),
        "model_is_opus": bool(r["models"]) and all(m.startswith(a.model) for m in r["models"]),
        "mcp_connected_only_counterparts": servers == {"counterparts": "connected"},
        "only_builtin_plugins": all((pl or {}).get("path") == "builtin" for pl in (init.get("plugins") or [])),
        # 11-25: 0.90, not 0.95. This is our own scout check, not a benchmark rule. mini-i2's canary read 93.3% (turns
        # seen whole, opening/middle/end), and the misses were long pasted follow-ups read in pieces; the full share is reported.
        "no_limit": not r["limit_hit"],
        "few_denials": r.get("denied", 0) <= max(3, 0.1 * sum(r["tools"].values())),
        "no_compaction": r.get("compactions", 0) == 0,
        "projected_tokens_under_ceiling": all(proj[k] <= CEILING[k] for k in CEILING),
        "projected_reading_fits": proj_min <= a.read_min,
    }
    proj_t = {"canary_min": round(mins, 1), "slice_weight_sum": round(weight, 1), "projected_reading_min": round(proj_min, 1),
              "reading_room_min": a.read_min, **{f"projected_{k}": v for k, v in proj.items()}, "ceiling": CEILING}
    return {"pass": all(c.values()), "checks": c, "projected": proj_t, "user_turns": {k: ut[k] for k in ("all_share", "followup_share", "files_below_1")},
            "audit": {k: audit[k] for k in ("tool_calls", "violations", "web", "paths_outside_view", "by_eye")}}


class Runner:
    def __init__(self, a, run_dir: Path, store: Path, shim: Path):
        self.a, self.run_dir, self.store, self.shim = a, run_dir, store, shim
        self.stop = threading.Event()        # hard stop: a limit; running sessions are killed
        self.stop_clean = threading.Event()  # clean stop: no new sessions; running ones finish; the store is kept
        self.stop_why: list[str] = []
        self.procs: dict[str, subprocess.Popen] = {}
        self.killed_by: dict[str, str] = {}
        self.lock = threading.Lock()
        self.total = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
        self.window_weighted = 0.0  # this window only, for --window-weighted check-ins

    def add_usage(self, u: dict) -> None:
        with self.lock:
            for k in self.total:
                self.total[k] += u.get(k, 0) or 0

    def halt(self, why: str, hard: bool) -> None:
        self.stop_why.append(why)
        log(self.run_dir, f"STOP ({'hard' if hard else 'clean'}): {why}")
        self.stop_clean.set()
        if hard:
            self.stop.set()
            self.kill_all(why)

    def kill_all(self, why: str) -> None:
        with self.lock:
            for sid, p in list(self.procs.items()):
                if p.poll() is None:
                    log(self.run_dir, f"kill {sid}: {why}")
                    self.killed_by[sid] = why
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def session(self, sid: str, prompt: str, deadline: float, tools: list[str], allowed: list[str]) -> dict:
        logs = self.run_dir / "logs"
        cfg = logs / f"{sid}.mcp.json"
        cfg.write_text(json.dumps(mcp_config(self.store, sid)))
        (logs / f"{sid}.prompt.txt").write_text(prompt)
        cmd = claude_cmd(self.shim, self.a.model, self.a.effort, cfg, tools, allowed, self.a.max_turns)
        (logs / f"{sid}.cmd.json").write_text(json.dumps(cmd))
        out = logs / f"{sid}.jsonl"
        t0 = time.time()
        timeout = max(1.0, min(self.a.session_max_min * 60, deadline - t0))
        with open(out, "w") as fo, open(logs / f"{sid}.stderr.txt", "w") as fe:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fo, stderr=fe, text=True, cwd=str(VIEW),
                                 start_new_session=True, env=child_env(self.a.run, sid))
            with self.lock:
                self.procs[sid] = p
            p.stdin.write(prompt)
            p.stdin.close()
            killed = None
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                killed = "deadline" if time.time() >= deadline - 1 else "session cap"
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            with self.lock:
                self.procs.pop(sid, None)
                killed = killed or self.killed_by.pop(sid, None)
        r = read_log(out)
        err = (logs / f"{sid}.stderr.txt").read_text(errors="replace")
        if any(w in err.lower() for w in LIMIT_WORDS):
            r["limit_hit"], r["limit_why"] = True, "stderr: " + err[-160:]
        res = r["result"] or {}
        # Structural signs of a limit or a dead session (review S1): an error result after at most one turn.
        r["quick_fail"] = bool(res.get("is_error")) and (res.get("num_turns") or 0) <= 1 and not killed
        r.update({"session": sid, "code": p.returncode, "killed": killed, "secs": round(time.time() - t0, 1),
                  "remembers": r["tools"].get("mcp__counterparts__remember", 0), "stderr_tail": err[-300:]})
        self.add_usage(r["usage"])
        return r


def mark_limit(run: str, where: str, why: str) -> None:
    (RUNS / "LIMIT_HIT").write_text(f"{run} {where} {time.strftime('%Y-%m-%dT%H:%M:%S')} {why[:200]}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dry", action="store_true", help="stub claude: no model, no tokens")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="ONLY by explicit command: resume this run's unfinished slices into the same store (a new budget window)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--files-per-session", type=int, default=8)
    ap.add_argument("--max-bytes", type=int, default=30_000_000)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--session-max-min", type=float, default=40)
    ap.add_argument("--budget-min", type=float, default=300)
    ap.add_argument("--read-min", type=float, default=225, help="reading phase ends this many minutes after start")
    ap.add_argument("--replay-min", type=float, default=60)
    ap.add_argument("--night-min", type=float, default=18)
    ap.add_argument("--start-min", type=float, default=20, help="no new reading session with less than this left")
    ap.add_argument("--limit-sessions", type=int, default=0)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--no-read", action="store_true", help="with --continue on a copied run: skip reading, run consolidation, night, export")
    ap.add_argument("--prompts", default="import-v33", help="'note' (scout HARNESS_NOTE/REPLAY_REQUEST) or a prompts/<name>.md set")
    ap.add_argument("--only-files", default="", help="file of evidence file names: a mini build over that subset")
    ap.add_argument("--min-request", type=int, default=4, help="consolidate request groups of at least this many episodes")
    ap.add_argument("--min-person", type=int, default=2, help="consolidate person groups of at least this many memories")
    ap.add_argument("--canary-only", action="store_true", help="clean stop right after a passing canary")
    ap.add_argument("--window-weighted", type=float, default=0,
                    help="clean stop once this window's weighted tokens pass this (check-in chunk; 0 = off)")
    a = ap.parse_args()
    global READ_NOTE, CONSOLIDATE_REQUEST, ONLY_FILES
    READ_NOTE, CONSOLIDATE_REQUEST = load_prompt_set(a.prompts)
    if a.only_files:
        ONLY_FILES = {l.strip() for l in Path(a.only_files).read_text().splitlines() if l.strip()}
    if os.environ.get("COUNTERPARTS_REQUIRE_EXPLICIT_DIR") != "1":
        raise SystemExit("export COUNTERPARTS_REQUIRE_EXPLICIT_DIR=1 first")
    if (RUNS / "LIMIT_HIT").exists():
        raise SystemExit("refused: runs/LIMIT_HIT is present")
    run_dir = RUNS / a.run
    store = STORES / a.run / "store"
    shim = SHIM_DIR / "claude"  # --dry: the same shim, told by CP_DRY=1 (pipeline.py) to call no model
    if a.cont:
        prev = json.loads((run_dir / "build.json").read_text()) if (run_dir / "build.json").exists() else {}
        if not (run_dir / "plan.json").exists() or not (store / "counterparts.sqlite").exists():
            raise SystemExit(f"refused: nothing to continue for {a.run}")
        if (RUNS / f"{a.run}-night" / "night.json").exists() or prev.get("export"):
            raise SystemExit(f"refused: {a.run} already reached the night; there is nothing left to continue")
        if not prev.get("stopped"):
            raise SystemExit(f"refused: {a.run} has no recorded stop (crashed or still running?); inspect it first")
    else:
        if (run_dir / "build.json").exists() or (run_dir / "STARTED").exists():
            raise SystemExit(f"refused: {a.run} already started (one budget per build; --continue only by explicit command)")
        store.mkdir(parents=True, exist_ok=True)
        if any(store.iterdir()):
            raise SystemExit(f"refused: {store} is not a fresh store")
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "done").mkdir(exist_ok=True)
    view = check_view()
    if not view["ok"]:
        raise SystemExit(f"refused: the view dir is not exactly the verified corpus: {view}")
    for d in (TMP / "tmp", TMP / "bun-cache"):
        d.mkdir(parents=True, exist_ok=True)
    sbx = {"ok": True, "sandbox": "container: Harbor allowlist network (model API host only) + Claude Code permissions"}
    instruction = INSTRUCTION.read_text()
    t0 = time.time()
    sizes = {p.name: p.stat().st_size for p in INPUTS.iterdir()}
    if a.cont:
        plan = json.loads((run_dir / "plan.json").read_text())
        slices, meta = plan["slices"], plan["meta"]
        windows = json.loads((run_dir / "windows.json").read_text()) if (run_dir / "windows.json").exists() else []
        windows.append({"continued": time.strftime("%Y-%m-%dT%H:%M:%S"), "sandbox_self_test_ok": sbx["ok"], "live_before": live_count()})
        (run_dir / "windows.json").write_text(json.dumps(windows, indent=1))
    else:
        meta = {"run": a.run, "sandbox_self_test": sbx, "dry": a.dry, "args": vars(a), "view": view, "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                "harness_note_sha256": hashlib.sha256(READ_NOTE.encode()).hexdigest(), "prompts": a.prompts,
                "consolidate_sha256": hashlib.sha256(CONSOLIDATE_REQUEST.encode()).hexdigest(), "only_files": sorted(ONLY_FILES) if ONLY_FILES else None, "live_before": live_count(),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (run_dir / "STARTED").write_text(meta["started"])
        slices = plan_slices(a.files_per_session, a.max_bytes)
        if a.limit_sessions:
            slices = slices[: a.limit_sessions]
        (run_dir / "plan.json").write_text(json.dumps({"meta": meta, "slices": slices}, indent=1))
    R = Runner(a, run_dir, store, shim)

    def on_term(signum, _frame):
        log(run_dir, f"signal {signum}: killing every running session, then exiting")
        R.halt(f"signal {signum}", hard=True)
        for p in list(R.procs.values()):
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        os._exit(6)

    signal.signal(signal.SIGTERM, on_term)
    results: dict[str, dict] = {}
    for f in sorted((run_dir / "done").glob("s*.json")):  # earlier windows' sessions, for a continue
        r = json.loads(f.read_text())
        results[f.stem] = r
        R.add_usage(r["usage"])

    def finished(r: dict) -> bool:
        return not r.get("killed") and (r.get("result") or {}).get("subtype") == "success"

    queue = [] if a.no_read else [sl for sl in slices if not (sl["id"] in results and finished(results[sl["id"]]))]
    for sl in queue:  # a continue re-reads a cut slice; keep the cut attempt's record beside it
        if sl["id"] in results:
            (run_dir / "done" / f"{sl['id']}.json").rename(run_dir / "done" / f"{sl['id']}.cut-{int(t0)}.json.bak")
            for ext in ("jsonl", "prompt.txt", "cmd.json", "mcp.json", "stderr.txt"):
                q = run_dir / "logs" / f"{sl['id']}.{ext}"
                if q.exists():
                    q.rename(run_dir / "logs" / f"{sl['id']}.cut-{int(t0)}.{ext}")
            results.pop(sl["id"])
    log(run_dir, f"{'continue' if a.cont else 'start'} {a.run}: {len(queue)} of {len(slices)} slices to read, {a.workers} workers, "
                 f"model {a.model} effort {a.effort}, tokens so far {R.total}, live store {live_count()} rows")
    read_deadline = t0 + a.read_min * 60
    qlock = threading.Lock()
    recent_fails: list[float] = []
    retries: dict[str, int] = {}

    def after(sl: dict, r: dict) -> None:
        r["files"] = sl["files"]
        results[sl["id"]] = r
        (run_dir / "done" / f"{sl['id']}.json").write_text(json.dumps(r, indent=1))
        u = r["usage"]
        with R.lock:
            R.window_weighted += weighted(u)
        log(run_dir, f"{sl['id']}: {len(sl['files'])} files, {r['remembers']} remembers ({r['remember_errors']} errors), {r['secs']}s, "
                     f"killed={r['killed']}, compactions {r['compactions']}, cw {u['cache_write']} cr {u['cache_read']} out {u['output']}, "
                     f"result {((r['result'] or {}).get('subtype'))}; running total {R.total}")
        if r["limit_hit"]:
            mark_limit(a.run, sl["id"], r["limit_why"])
            R.halt(f"usage limit in {sl['id']}: {r['limit_why']}", hard=True)
            return
        if (r["quick_fail"] or ((r["result"] or {}).get("is_error") and r["secs"] < 60)) and not r["limit_hit"] and not a.dry:
            n = retries.get(sl["id"], 0)
            if n < 3:  # wait and re-read the slice (a 429 burst or a transient error), never a usage-limit stop
                retries[sl["id"]] = n + 1
                wait = 60 * 2 ** n
                log(run_dir, f"{sl['id']}: quick failure (no usage-limit words); re-queued after {wait}s (retry {n + 1}/3)")
                time.sleep(wait)
                with qlock:
                    queue.append(sl)
                return
        if r["quick_fail"] or ((r["result"] or {}).get("is_error") and r["secs"] < 60):
            recent_fails.append(time.time())
            if len(recent_fails) >= 2 and not a.dry:
                mark_limit(a.run, sl["id"], "two sessions failed in under a minute (limit or dead seat)")
                R.halt("two quick failures in a row: treated as a limit", hard=True)
                return
        else:
            recent_fails.clear()
        reread = any((run_dir / "done").glob(f"{sl['id']}.cut-*.json.bak"))  # a re-read finds its first pass's saves (11-25 s032)
        if not a.dry and not r["killed"] and not reread and r["remembers"] - r["remember_errors"] <= 0:
            R.halt(f"{sl['id']} finished with no saved memory", hard=False)
        if not a.dry and r["remember_results"] and r["remember_errors"] > 0.2 * r["remember_results"]:
            R.halt(f"{sl['id']}: {r['remember_errors']} of {r['remember_results']} remembers failed", hard=False)
        cap = over_cap(R.total)
        if cap:
            R.halt(f"running token cap: {cap}", hard=False)
        if a.window_weighted and R.window_weighted >= a.window_weighted:
            R.halt(f"check-in: this window used {R.window_weighted:,.0f} weighted tokens (chunk {a.window_weighted:,.0f})", hard=False)

    def run_slice(sl: dict) -> dict:
        return R.session(sl["id"], session_prompt(instruction, sl["files"], sizes), read_deadline, READ_TOOLS,
                         FILE_RULES + [f"Bash({c}:*)" for c in BASH_READONLY] + MCP_TOOLS)

    def worker(_):
        while not R.stop_clean.is_set():
            with qlock:
                if not queue:
                    return
                if read_deadline - time.time() < a.start_min * 60:
                    return
                # The wall-clock gate (review B3), between waves: from the mean of this window's finished sessions,
                # would the rest fit before the reading deadline?
                mine = [r["secs"] for r in results.values() if r.get("window") == t0 and finished(r)]
                if len(mine) >= 3:
                    waves = -(-len(queue) // a.workers)
                    if time.time() + waves * (sum(mine) / len(mine)) > read_deadline + 5 * 60:
                        R.halt(f"wall-clock gate: {len(queue)} slices left need about {waves} waves of "
                               f"{sum(mine) / len(mine) / 60:.1f} min; past the reading deadline", hard=False)
                        return
                sl = queue.pop(0)
            r = run_slice(sl)
            r["window"] = t0
            after(sl, r)

    reading_over = threading.Event()  # set when the pool drains, so the watchdog never touches the replay or the night

    def watch():
        if not reading_over.wait(timeout=max(0, read_deadline - time.time())):
            R.kill_all("reading deadline")

    watchdog = threading.Thread(target=watch, daemon=True)
    watchdog.start()
    if not a.cont and queue:
        sl = queue.pop(0)
        r = run_slice(sl)
        r["window"] = t0
        after(sl, r)
        gate = canary_gate(a, run_dir, sl, r, slices)
        (run_dir / "canary.json").write_text(json.dumps(gate, indent=1))
        log(run_dir, f"canary {sl['id']}: {'PASS' if gate['pass'] else 'FAIL'} {json.dumps(gate['checks'])}; projected {json.dumps(gate['projected'])}")
        if not gate["pass"] and not a.dry:
            R.halt("canary failed", hard=False)
            reading_over.set()
            (run_dir / "build.json").write_text(json.dumps({**meta, "stopped": "canary failed", "canary": gate, "tokens_total": R.total, "live_after": live_count()}, indent=1))
            return 4
        if a.canary_only:
            R.halt("check-in after the canary (--canary-only)", hard=False)
    if not R.stop_clean.is_set():
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(worker, range(a.workers)))
    reading_over.set()
    watchdog.join(timeout=5)
    phase = {"reading_end": round((time.time() - t0) / 60, 1)}

    def summary_base() -> dict:
        never = [f for sl in slices if sl["id"] not in results for f in sl["files"]]
        read_files = [f for r in results.values() if finished(r) for f in r["files"]]
        cut = [f for r in results.values() if not finished(r) for f in r["files"]]
        return {**meta, "phases_min": phase, "sessions": len(results), "tokens_total": R.total,
                "coverage": {"files_in_finished_sessions": len(read_files), "files_in_cut_sessions": len(cut), "files_never_started": len(never)},
                "models_seen": sorted({m for r in results.values() for m in r["models"]}), "compactions": sum(r.get("compactions", 0) for r in results.values()),
                "limit_hit": (RUNS / "LIMIT_HIT").exists(), "live_after": live_count(), "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if R.stop.is_set():
        # Container: a HARD stop (a limit) ends the build here; pipeline.py still exports what the store holds.
        # A clean stop (wall clock, caps, canary) goes on to consolidation: there is no later --continue.
        out = {**summary_base(), "stopped": "; ".join(R.stop_why), "window_weighted": round(R.window_weighted)}
        (run_dir / "build.json").write_text(json.dumps(out, indent=1))
        log(run_dir, f"stopped: {out['stopped']}; coverage {out['coverage']}; tokens {R.total}")
        return 3 if R.stop.is_set() else 5
    replay = None
    clean_stop_why = list(R.stop_why)
    R.stop_clean.clear()
    if not a.no_replay:
        cap = over_cap(R.total, 1.0, RESERVE["replay"])
        if cap:
            R.halt(f"no room for the replay under the ceiling: {cap}", hard=False)
        else:
            rd = min(t0 + (a.read_min + a.replay_min) * 60, t0 + a.budget_min * 60)
            if a.prompts == "note":
                replay = R.session("replay", f"{instruction}\n\n{READ_NOTE}\n\n{CONSOLIDATE_REQUEST}\n", rd, READ_TOOLS, FILE_RULES + MCP_TOOLS)
            else:
                groups = consolidation_groups(store)
                (run_dir / "groups.json").write_text(json.dumps([{k: g[k] for k in ("kind", "key", "ids", "sources", "related")} for g in groups], indent=1))
                log(run_dir, f"consolidation: {len(groups)} groups ({sum(g['kind'] == 'request' for g in groups)} request, {sum(g['kind'] == 'person' for g in groups)} person)")
                # 11-25: only groups at or above the size floors run (full-i32 made 177 groups, 76 of them pairs).
                groups = [g for g in groups if len(g["ids"]) >= (a.min_request if g["kind"] == "request" else a.min_person)]
                log(run_dir, f"consolidation: {len(groups)} groups at or above the size floors (request >= {a.min_request}, person >= {a.min_person})")

                def cons(ig):
                    i, g = ig
                    if R.stop.is_set() or R.stop_clean.is_set() or time.time() > rd - 60:
                        return None
                    # 11-25: the cap now covers consolidation too; request groups stop at 70% of it, keeping room for the person groups
                    if a.window_weighted and R.window_weighted >= a.window_weighted * (0.7 if g["kind"] == "request" else 1.0):
                        return None
                    r = R.session(f"c{i + 1:03d}", group_prompt(instruction, g), rd, READ_TOOLS, FILE_RULES + MCP_TOOLS)
                    with R.lock:
                        R.window_weighted += weighted(r.get("usage") or {})
                    log(run_dir, f"c{i + 1:03d} {g['kind']} '{g['key'][:50]}' ({len(g['ids'])}): {r['remembers']} remembers; window {R.window_weighted:,.0f}")
                    return r
                # Request groups first, then person groups (11-25: in parallel, the two saved duplicate tables).
                cres = []
                for kind in ("request", "person"):
                    batch = sorted([(i, g) for i, g in enumerate(groups) if g["kind"] == kind], key=lambda ig: -len(ig[1]["ids"]))  # largest first
                    with ThreadPoolExecutor(max_workers=a.workers) as ex:
                        cres += [r for r in ex.map(cons, batch) if r]
                    log(run_dir, f"consolidation: {kind} groups done ({len(batch)}); running total {R.total}")
                replay = {"remembers": sum(r["remembers"] for r in cres), "remember_errors": sum(r["remember_errors"] for r in cres),
                          "secs": max([r["secs"] for r in cres] or [0]), "killed": [r["killed"] for r in cres if r["killed"]],
                          "result": {"subtype": f"{len(cres)}/{len(groups)} group sessions"}, "usage": None,
                          "limit_hit": any(r["limit_hit"] for r in cres), "limit_why": next((r["limit_why"] for r in cres if r["limit_hit"]), None),
                          "quick_fail": bool(cres) and all(r["quick_fail"] for r in cres), "groups": len(groups), "ran": len(cres)}
            (run_dir / "done" / "replay.json").write_text(json.dumps(replay, indent=1))
            log(run_dir, f"replay: {replay['remembers']} remembers ({replay['remember_errors']} errors), {replay['secs']}s, killed={replay['killed']}, "
                         f"result {(replay['result'] or {}).get('subtype')}; running total {R.total}")
            if replay["limit_hit"] or (replay["quick_fail"] and not a.dry):
                mark_limit(a.run, "replay", replay["limit_why"] or "replay failed after at most one turn")
                R.halt("usage limit (or dead seat) in the replay", hard=True)
    phase["replay_end"] = round((time.time() - t0) / 60, 1)
    # Container: the night and the export are pipeline.py's stages.
    night, export = None, None
    R.stop_why = clean_stop_why + R.stop_why
    summary = {**summary_base(), "replay": {k: (replay or {}).get(k) for k in ("killed", "secs", "remembers", "remember_errors", "result", "usage")} if replay else None,
               "night": {k: v for k, v in (night or {}).items() if k != "record"}, "night_state": ((night or {}).get("record") or {}).get("state"),
               "export": export, "stopped": "; ".join(R.stop_why) or None}
    (run_dir / "build.json").write_text(json.dumps(summary, indent=1))
    log(run_dir, f"build done in {phase['replay_end']} min; coverage {summary['coverage']}; tokens {R.total}; live {meta.get('live_before')} -> {summary['live_after']}")
    return 3 if summary["limit_hit"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
