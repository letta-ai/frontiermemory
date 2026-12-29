"""ATIF trajectory for a Counterparts memory build, from the logs the build left in the agent log folder.

The top-level trajectory is the pipeline: the instruction, then one orchestration step per stage (no model call,
``llm_call_count`` 0) whose observation names the Claude Code sessions that stage ran. Each session (every reading
and consolidation session's stream-json, and every night child's) is an embedded subagent trajectory with its
prompt (a night child's: its system prompt and the act's prompt from the night's prompts folder), its init event
(tools, permission mode, model, MCP servers), API retries, every user message, assistant messages with tool calls and
tool results, per-message token metrics, and its stderr. Model and effort on each step come from the session's own
command line (a night child with no --effort runs at Claude Code's default; the tags child runs a smaller model).
Tool results longer than OBS_MAX characters are cut here; the raw stream-json logs, uncut, are in the same agent
folder (agent/counterparts/), which the bundle carries.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OBS_MAX = 20_000


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                out.append(c.get("text") or "")
            else:
                out.append(json.dumps(c, ensure_ascii=False))
        return "\n".join(out)
    return json.dumps(content, ensure_ascii=False)


def argv_info(argv: list[str]) -> dict[str, Any]:
    def opt(name: str) -> str | None:
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None
    child = None
    cfg = opt("--mcp-config")
    if cfg and cfg.lstrip().startswith("{"):
        try:
            for srv in (json.loads(cfg).get("mcpServers") or {}).values():
                child = (srv.get("env") or {}).get("COUNTERPARTS_NIGHT_CHILD") or child
        except (json.JSONDecodeError, AttributeError):
            pass
    return {"model": opt("--model"), "effort": opt("--effort") or "default", "system_prompt": opt("--system-prompt"),
            "tools": opt("--tools"), "allowed": opt("--allowedTools"), "permission_mode": opt("--permission-mode"),
            "night_child": child}


def session_trajectory(log: Path, prompt: str | None, tid: str, model: str | None, effort: str | None,
                       system_prompt: str | None = None, stderr: str | None = None, argv: dict | None = None) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    if system_prompt:
        steps.append({"source": "system", "message": system_prompt})
    if prompt is not None:
        steps.append({"source": "user", "message": prompt})
    by_call: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    tot = {"prompt": 0, "completion": 0, "cached": 0}
    init_model = None
    result = None
    for line in log.read_text(errors="replace").splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = o.get("type")
        if t == "system" and o.get("subtype") == "init":
            init_model = o.get("model")
            steps.append({"source": "system", "message": "init: " + json.dumps(
                {k: o.get(k) for k in ("model", "permissionMode", "tools", "mcp_servers", "cwd", "plugins", "claude_code_version")})})
        elif t == "system" and o.get("subtype") not in (None, "thinking_tokens"):
            steps.append({"source": "system", "message": f"{o.get('subtype')}: " + json.dumps(
                {k: v for k, v in o.items() if k not in ("type", "subtype", "session_id", "uuid")})[:OBS_MAX]})
        elif t == "assistant":
            m = o.get("message") or {}
            texts, reasoning, calls = [], [], []
            for c in m.get("content") or []:
                if c.get("type") == "text":
                    texts.append(c.get("text") or "")
                elif c.get("type") == "thinking":
                    reasoning.append(c.get("thinking") or "")
                elif c.get("type") == "tool_use":
                    calls.append({"tool_call_id": str(c.get("id")), "function_name": str(c.get("name")),
                                  "arguments": c.get("input") if isinstance(c.get("input"), dict) else {"value": c.get("input")}})
            step: dict[str, Any] = {"source": "agent", "message": "\n".join(texts), "model_name": m.get("model") or init_model}
            if effort:
                step["reasoning_effort"] = effort
            if reasoning and any(reasoning):
                step["reasoning_content"] = "\n".join(reasoning)
            if calls:
                step["tool_calls"] = calls
            mid = m.get("id")
            if mid and mid not in seen_ids:
                seen_ids.add(mid)
                u = m.get("usage") or {}
                cr, cw = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
                pt = (u.get("input_tokens") or 0) + cr + cw
                step["metrics"] = {"prompt_tokens": pt, "completion_tokens": u.get("output_tokens") or 0, "cached_tokens": cr,
                                   "extra": {"cache_creation_input_tokens": cw}}
                tot["prompt"] += pt
                tot["completion"] += u.get("output_tokens") or 0
                tot["cached"] += cr
            steps.append(step)
            for c in calls:
                by_call[c["tool_call_id"]] = step
        elif t == "user":
            content = (o.get("message") or {}).get("content")
            if isinstance(content, str):
                steps.append({"source": "user", "message": content})
                continue
            texts = [c.get("text") or "" for c in content or [] if isinstance(c, dict) and c.get("type") == "text"]
            if texts:
                steps.append({"source": "user", "message": "\n".join(texts)})
            for c in content or []:
                if isinstance(c, dict) and c.get("type") == "tool_result" and str(c.get("tool_use_id")) not in by_call:
                    steps.append({"source": "user", "message": "tool result (no matching call): " + _text(c.get("content"))[:OBS_MAX]})
                if isinstance(c, dict) and c.get("type") == "tool_result" and str(c.get("tool_use_id")) in by_call:
                    txt = _text(c.get("content"))
                    res: dict[str, Any] = {"source_call_id": str(c.get("tool_use_id")), "content": txt[:OBS_MAX]}
                    extra = {}
                    if c.get("is_error"):
                        extra["is_error"] = True
                    if len(txt) > OBS_MAX:
                        extra["cut_from_chars"] = len(txt)
                    if extra:
                        res["extra"] = extra
                    by_call[str(c.get("tool_use_id"))].setdefault("observation", {"results": []})["results"].append(res)
        elif t == "result":
            result = {k: o.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "total_cost_usd")}
    if not steps:
        steps.append({"source": "system", "message": f"(no events in {log.name})"})
    for i, s in enumerate(steps, start=1):
        s["step_id"] = i
    return {"schema_version": "ATIF-v1.8", "trajectory_id": tid, "session_id": tid,
            "agent": {"name": "claude-code", "version": "headless -p", "model_name": init_model or model},
            "steps": steps,
            "final_metrics": {"total_prompt_tokens": tot["prompt"], "total_completion_tokens": tot["completion"],
                              "total_cached_tokens": tot["cached"], "total_steps": len(steps)},
            "extra": {"log": log.name, "result": result, "argv": {k: v for k, v in (argv or {}).items() if k != "system_prompt"},
                      "stderr": (stderr or "")[-OBS_MAX:]}}


def build_trajectory(logs: Path, instruction: str, model: str, effort: str, version: str) -> dict[str, Any]:
    """logs: the counterparts log folder (agent/counterparts)."""
    stages = json.loads((logs / "stages.json").read_text()) if (logs / "stages.json").exists() else {}
    build_logs = logs / "runs" / "build" / "logs"
    night_dir = logs / "claude-trace" / "night-children"
    subs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = [{"source": "user", "message": instruction}]

    def stage_step(name: str, logs_: list[Path], prompts: dict[str, str | None]) -> None:
        refs = []
        for lg in logs_:
            tid = f"{name}:{lg.stem}"
            argv_file = lg.with_name(f"{lg.stem}.cmd.json") if lg.with_name(f"{lg.stem}.cmd.json").exists() else lg.with_name(f"{lg.stem}.argv.json")
            info = argv_info(json.loads(argv_file.read_text())) if argv_file.exists() else {}
            err_file = next((f for f in (lg.with_name(f"{lg.stem}.stderr.txt"),) if f.exists()), None)
            prompt = prompts.get(lg.stem)
            if prompt is None and info.get("night_child"):
                pf = logs / "runs" / "build-night" / "prompts" / f"{info['night_child']}.prompt.txt"
                prompt = pf.read_text(errors="replace") if pf.exists() else None
            subs.append(session_trajectory(lg, prompt, tid, info.get("model") or model, info.get("effort") or effort,
                                           system_prompt=info.get("system_prompt"),
                                           stderr=err_file.read_text(errors="replace") if err_file else None, argv=info))
            refs.append({"trajectory_id": tid, "extra": {"log": str(lg.relative_to(logs))}})
        rec = stages.get(name, {})
        step: dict[str, Any] = {"source": "agent", "llm_call_count": 0,
                                "message": f"stage {name}: {json.dumps(rec)}; {len(logs_)} Claude Code sessions"}
        if refs:
            step["tool_calls"] = [{"tool_call_id": f"stage-{name}", "function_name": f"counterparts_{name}", "arguments": {}}]
            step["observation"] = {"results": [{"source_call_id": f"stage-{name}", "content": f"{len(refs)} sessions",
                                                "subagent_trajectory_ref": refs}]}
        steps.append(step)

    probe_dir = logs / "runs" / "probe"
    probe = sorted(probe_dir.glob("*.jsonl")) if probe_dir.is_dir() else []
    if probe:
        stage_step("probe", probe, {p.stem: (probe_dir / f"{p.stem}.prompt.txt").read_text() for p in probe
                                    if (probe_dir / f"{p.stem}.prompt.txt").exists()})
    reading = sorted(p for p in build_logs.glob("*.jsonl")) if build_logs.is_dir() else []
    prompts = {p.stem: (build_logs / f"{p.stem}.prompt.txt").read_text(errors="replace")
               for p in reading if (build_logs / f"{p.stem}.prompt.txt").exists()}
    stage_step("build", reading, prompts)
    night = sorted(night_dir.glob("*.jsonl")) if night_dir.is_dir() else []
    stage_step("night", night, {})
    stage_step("export", [], {})
    for i, s in enumerate(steps, start=1):
        s["step_id"] = i
    tp = sum((s["final_metrics"]["total_prompt_tokens"] for s in subs), 0)
    tc = sum((s["final_metrics"]["total_completion_tokens"] for s in subs), 0)
    tk = sum((s["final_metrics"]["total_cached_tokens"] for s in subs), 0)
    return {"schema_version": "ATIF-v1.8", "session_id": "counterparts-memory-build",
            "agent": {"name": "counterparts-memory", "version": version, "model_name": model,
                      "extra": {"reasoning_effort": effort}},
            "steps": steps, "subagent_trajectories": subs,
            "final_metrics": {"total_prompt_tokens": tp, "total_completion_tokens": tc, "total_cached_tokens": tk,
                              "total_steps": len(steps), "extra": {"sessions": len(subs), "stages": stages}},
            "extra": {"source": "Counterparts pipeline logs (agent/counterparts/)", "observation_max_chars": OBS_MAX}}
