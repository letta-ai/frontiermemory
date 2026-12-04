"""Counterparts memory generation inside Harbor's memory-generation task (Docker or Modal).

    MEMORY_HARNESS=frontier_memory.agents.counterparts.agent:MemoryAgent
    frontier-memory generate-memory --corpus <corpus> --harness "$MEMORY_HARNESS" \\
        -m anthropic/claude-opus-5-5 -e docker --allow-agent-host api.anthropic.com \\
        --ak reasoning_effort=medium

What runs (driver/pipeline.py, inside the container, as the task's agent user):
  1. build.py: parallel headless Claude Code sessions (`claude -p`) each read a slice of /evidence/inputs with
     Read/Grep/Glob and read-only Bash, and save through Counterparts' `remember` (MCP, a fresh store); the task's
     instruction.md goes first in every prompt, unchanged, then the fixed Counterparts import prompt
     (driver/prompts/import-v33.md). Then one consolidation session per group of related memories.
  2. night.ts: one Counterparts night (the product's own runNight: write-up, dream, reflection, tags) on a copy of
     the store, its children in the same headless Claude Code.
  3. export_h.sh: a fixed, model-free export of the store into /memory (MEMORY.md, topics, people, lessons).

Setup (internet; install only): bun, the Claude Code CLI, and the Counterparts source at a pinned commit of its public
repository (git fetch of one SHA, checked; then `bun install --production --frozen-lockfile` for its one runtime
dependency, the embedder's weights). The driver files are uploaded from this package.

Generation (network: only --allow-agent-host, the model API host): web tools are never offered (every session gets
an explicit --tools list without WebSearch/WebFetch; the driver's `claude` shim refuses any other call), and
non-essential Claude Code traffic is off. Every stage runs as an unprivileged user (cpagent); file tools are allowed
only under /evidence/inputs, Bash only for read-only commands.

Auth: one credential, read from the HOST environment of `frontier-memory generate-memory` (never put on a command
line, never passed with --ae, never printed). It is written to a root-only 0600 file in the container for the run and
removed afterwards. Only the pipeline's auth proxy (root, 127.0.0.1, driver/auth_proxy.py) holds it: Claude Code
processes run as the build user, talk to the proxy with a placeholder, and the proxy adds the credential on the way
to api.anthropic.com. With an API key the proxy retries 429/529 with backoff.
  - API key:        export ANTHROPIC_API_KEY=...            (auth=auto picks it when no OAuth token is set)
  - Claude OAuth:   export CLAUDE_CODE_OAUTH_TOKEN=...      (from `claude setup-token`; auth=auto prefers it)
  Force one with --ak auth=api_key or --ak auth=oauth.

Trace: everything the build writes goes to the agent log folder (agent/counterparts/): every session's stream-json,
prompt and command line, build.log/build.json, the night's log, prompts and children's stream-json, stages.json
(wall time per stage). agent/trajectory.json is an ATIF rendering of all of it (atif.py).
"""
from __future__ import annotations

import asyncio
import json
import shlex
import tempfile
from pathlib import Path
from typing import Any

from pydantic import Field
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.models.agent.context import AgentContext

from . import atif

REMOTE = "/opt/counterparts-harness"
CP_REPO = "https://github.com/mlapeter/counterparts.git"
CP_COMMIT = "e62a787e5f08bd3edcafdae26f5d2a4978acba1c"
BUN_VERSION = "1.3.10"
CLAUDE_CODE_VERSION = "2.1.333"
WORK = "/tmp/counterparts-work"
HARNESS_VERSION = f"counterparts@{CP_COMMIT[:8]}+harness-1201"


class CounterpartsOptions(InstalledAgentOptions):
    reasoning_effort: str = "medium"
    auth: str = Field(default="auto", description="auto | oauth | api_key")
    workers: int = Field(default=6, gt=0)
    files_per_session: int = Field(default=8, gt=0)
    max_turns: int = Field(default=150, gt=0)
    session_max_min: float = 40
    read_min: float = 225
    replay_min: float = 60
    night_min: float = 45
    total_min: float = 340
    start_min: float = 20
    min_request: int = 4
    min_person: int = 2
    limit_sessions: int = 0
    dry: bool = False
    allow_no_night: bool = False
    dry_sleep: int = 0
    dry_checkpoint_sleep: int = 0  # test hook, dry only
    checkpoint_min: float = 30
    # DEBUG ONLY, never official: a host path to a store snapshot (agent/counterparts/checkpoints/store/counterparts.sqlite
    # of an earlier trial). Skips reading; runs the night and the export on it. Refused unless debug=true.
    resume_from: str = ""
    debug: bool = False
    # PREFLIGHT ONLY (default off): the credential check and one sandbox self-test session, then exit; it builds no
    # memory, so an official run with it set produces only a preflight page (and its stages.json says mode=preflight).
    probe: bool = Field(default=False, description="preflight only: credential check + sandbox self-test, no build")


class MemoryAgent(BaseInstalledAgent):
    capabilities = AgentCapabilities(atif=True)
    options_model = CounterpartsOptions
    options: CounterpartsOptions
    DEFAULT_SETUP_TIMEOUT_SEC = 900.0

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if not (self.model_name or "").startswith("anthropic/"):
            raise ValueError("the Counterparts harness runs Claude Code: use -m anthropic/<model>")
        if self.options.auth not in ("auto", "oauth", "api_key"):
            raise ValueError("auth must be auto, oauth or api_key")
        if self.options.resume_from and not self.options.debug:
            raise ValueError("resume_from is a debug option, never official: it needs debug=true as well")

    @staticmethod
    def name() -> str:
        return "counterparts-memory"

    def version(self) -> str:
        return HARNESS_VERSION

    async def install(self, environment) -> None:
        setup = self.logs_dir / "setup"
        setup.mkdir(parents=True, exist_ok=True)
        steps = [
            ("apt", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
                    "unzip ca-certificates curl git python3 procps >/dev/null && "
                    "(id -u cpagent >/dev/null 2>&1 || useradd -m -s /bin/bash cpagent) && id cpagent"),
            ("bun", f"set -e; mkdir -p {REMOTE}/bun/bin; case $(uname -m) in x86_64) A=x64;; aarch64|arm64) A=aarch64;; esac; "
                    f"curl -fsSL -o /tmp/bun.zip https://github.com/oven-sh/bun/releases/download/bun-v{BUN_VERSION}/bun-linux-$A.zip && "
                    f"unzip -q -o /tmp/bun.zip -d /tmp/bun && mv /tmp/bun/bun-linux-$A/bun {REMOTE}/bun/bin/bun && rm -rf /tmp/bun /tmp/bun.zip && "
                    f"{REMOTE}/bun/bin/bun --version"),
            ("claude", f"set -e; curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- {CLAUDE_CODE_VERSION} && "
                       f"mkdir -p {REMOTE}/claude && cp \"$(readlink -f \"$HOME/.local/bin/claude\")\" {REMOTE}/claude/claude && "
                       f"chmod 755 {REMOTE}/claude/claude && {REMOTE}/claude/claude --version"),
            ("counterparts", f"set -e; rm -rf {REMOTE}/counterparts; mkdir -p {REMOTE}/counterparts; cd {REMOTE}/counterparts; "
                             f"git init -q && git remote add origin {CP_REPO} && git fetch -q --depth 1 origin {CP_COMMIT} && "
                             f"git checkout -q --detach FETCH_HEAD && test \"$(git rev-parse HEAD)\" = {CP_COMMIT} && "
                             f"{REMOTE}/bun/bin/bun install --production --frozen-lockfile --ignore-scripts && "
                             f"test -f node_modules/counterparts-model-potion/model.safetensors && git rev-parse HEAD && ls node_modules"),
        ]
        for name, cmd in steps:
            # A download can fail once (stoptest 12-01: the Claude Code bootstrap fetch failed and ended the trial in
            # setup). Each step is retried up to 3 times with backoff; the last failure is raised as before.
            for attempt in range(1, 4):
                try:
                    r = await self.exec_as_root(environment, command=cmd, timeout_sec=600)
                    break
                except Exception as e:  # noqa: BLE001
                    (setup / f"counterparts-{name}.attempt{attempt}.log").write_text(f"{type(e).__name__}: attempt {attempt} failed\n")
                    if attempt == 3:
                        raise
                    await asyncio.sleep(20 * attempt)
            (setup / f"counterparts-{name}.log").write_text((r.stdout or "") + (r.stderr or ""))
        driver = Path(__file__).with_name("driver")
        await self.exec_as_root(environment, command=f"rm -rf {REMOTE}/driver && mkdir -p {REMOTE}/driver")
        await environment.upload_dir(driver, f"{REMOTE}/driver")
        r = await self.exec_as_root(environment, command=(
            f"set -e; cd {REMOTE}/driver; rm -rf __pycache__ bin/shim.json; chmod 755 bin/claude export_h.sh; "
            f"find . -type f | sort | xargs sha256sum"))
        (setup / "counterparts-driver-files.txt").write_text(r.stdout or "")

    def _credential(self) -> dict[str, str]:
        oauth = (self._get_env("CLAUDE_CODE_OAUTH_TOKEN") or "").strip()
        key = (self._get_env("ANTHROPIC_API_KEY") or "").strip()
        mode = self.options.auth
        if mode == "oauth" or (mode == "auto" and oauth):
            if not oauth:
                raise ValueError("auth=oauth needs CLAUDE_CODE_OAUTH_TOKEN in the host environment")
            return {"kind": "oauth", "value": oauth}
        if not key:
            raise ValueError("set ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN in the host environment")
        return {"kind": "api_key", "value": key}

    async def run(self, instruction: str, environment, context: AgentContext) -> None:
        o = self.options
        cred = self._credential()
        cred_path = f"{REMOTE}/auth/credential.json"
        await self.exec_as_root(environment, command=f"mkdir -p {REMOTE}/auth {WORK} && chmod 700 {REMOTE}/auth")
        with tempfile.TemporaryDirectory(prefix="cp-harness-") as tmp:
            p = Path(tmp) / "credential.json"
            p.write_text(json.dumps(cred))
            p.chmod(0o600)
            await environment.upload_file(p, cred_path)
            q = Path(tmp) / "instruction.md"
            q.write_text(instruction)  # the task's instruction.md, unchanged
            await environment.upload_file(q, f"{WORK}/instruction.md")
        del cred
        # The credential stays root-only; the pipeline (root) reads it into its auth proxy and runs every stage as
        # the unprivileged build user, which cannot read it.
        await self.exec_as_root(environment, command=f"chown -R root:root {REMOTE}/auth && chmod 700 {REMOTE}/auth && chmod 600 {cred_path}")
        logs = (self.environment_logs_dir / "counterparts").as_posix()
        cmd = ["python3", "-I", f"{REMOTE}/driver/pipeline.py", "--instruction", f"{WORK}/instruction.md",
               "--logs", logs, "--work", WORK, "--out", "/memory",
               "--model", self.model_name.removeprefix("anthropic/"), "--effort", o.reasoning_effort,
               "--workers", str(o.workers), "--files-per-session", str(o.files_per_session), "--max-turns", str(o.max_turns),
               "--session-max-min", str(o.session_max_min), "--read-min", str(o.read_min), "--replay-min", str(o.replay_min),
               "--night-min", str(o.night_min), "--total-min", str(o.total_min), "--start-min", str(o.start_min),
               "--min-request", str(o.min_request), "--min-person", str(o.min_person)]
        if o.limit_sessions:
            cmd += ["--limit-sessions", str(o.limit_sessions)]
        if o.dry:
            cmd.append("--dry")
        if o.allow_no_night:
            cmd.append("--allow-no-night")
        if o.probe:
            cmd.append("--probe")
        if o.dry_sleep:
            cmd += ["--dry-sleep", str(o.dry_sleep)]
        if o.dry_checkpoint_sleep:
            cmd += ["--dry-checkpoint-sleep", str(o.dry_checkpoint_sleep)]
        cmd += ["--checkpoint-min", str(o.checkpoint_min)]
        if o.resume_from:
            await environment.upload_file(Path(o.resume_from).expanduser(), f"{WORK}/resume.sqlite")
            cmd += ["--resume-from", f"{WORK}/resume.sqlite"]
        failed = False
        try:
            await self.exec_as_root(environment, command=shlex.join(cmd), cwd="/")
        except BaseException:
            failed = True
            raise
        finally:
            try:
                await self.exec_as_root(environment, command=f"rm -f {cred_path}")
            except Exception:
                self.logger.warning("could not remove the credential file", exc_info=True)
            try:
                local = self.logs_dir / "counterparts"
                if not (local / "stages.json").exists():
                    await environment.download_dir(logs, local)
                self._write_trajectory(instruction)
                self.populate_context_post_run(context)
            except Exception:
                if not failed:
                    raise
                self.logger.warning("could not collect the Counterparts logs", exc_info=True)

    def _write_trajectory(self, instruction: str) -> None:
        local = self.logs_dir / "counterparts"
        traj = atif.build_trajectory(local, instruction, self.model_name, self.options.reasoning_effort, HARNESS_VERSION)
        try:
            from harbor.models.trajectories.trajectory import Trajectory
            Trajectory.model_validate(traj)
        except ImportError:
            pass
        (self.logs_dir / "trajectory.json").write_text(json.dumps(traj, indent=1, ensure_ascii=False))

    def populate_context_post_run(self, context: AgentContext) -> None:
        local = self.logs_dir / "counterparts"
        meta: dict[str, Any] = {}
        tot = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
        bj = local / "runs" / "build" / "build.json"
        if bj.exists():
            b = json.loads(bj.read_text())
            for k in tot:
                tot[k] += (b.get("tokens_total") or {}).get(k, 0) or 0
            meta["build"] = {k: b.get(k) for k in ("coverage", "phases_min", "tokens_total", "stopped", "sessions")}
        nj = local / "runs" / "build-night" / "night.json"
        if nj.exists():
            n = json.loads(nj.read_text())
            u = n.get("usage") or {}
            tot["input"] += u.get("input", 0) or 0
            tot["cache_write"] += u.get("cacheCreate", 0) or 0
            tot["cache_read"] += u.get("cacheRead", 0) or 0
            tot["output"] += u.get("output", 0) or 0
            meta["night"] = {"state": n.get("state"), "parts": n.get("parts"), "usage": u}
        sj = local / "stages.json"
        if sj.exists():
            meta["stages"] = json.loads(sj.read_text())
        context.n_input_tokens = tot["input"] + tot["cache_write"] + tot["cache_read"]
        context.n_cache_tokens = tot["cache_read"]
        context.n_output_tokens = tot["output"]
        context.metadata = {**(context.metadata or {}), "counterparts": meta}
