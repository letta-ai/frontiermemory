"""The Counterparts memory build inside the Harbor memory-generation container: build.py (reading + consolidation),
then the night (night.ts), then the export (export_h.sh with the run's build.log) into /memory.

    python3 -I pipeline.py --instruction /tmp/counterparts-work/instruction.md --model claude-opus-5-5 --effort medium

Runs as root, and only for two things: it holds the model credential (read from a root-only file) in its auth proxy
(auth_proxy.py, on 127.0.0.1), and it runs every stage as the unprivileged build user (--user), which cannot read
the credential file or root's /proc entries. Every Claude Code process talks to the proxy with a placeholder.

Every stage's exit status and wall time go to <logs>/stages.json and pipeline.log; a stage that failed is named in
"failed" and the run is NOT OK. After each stage every process of the build user is killed and waited for, so
nothing still writes the store when the next stage starts. The export always runs, from the night's store when the
night finished, else from the pre-night store; when there is no store or the export fails its check, a fallback
MEMORY.md says so. With --probe (preflight only), a no-model check (the build user reads the credential file and every /proc/*/environ)
and one short model session (a deliberate attempt to read the credential, plus allowed and refused tool calls) run
first; their results are counts in probe.json, never content. During the build and the night the /proc scan repeats
every minute. --probe is a separate preflight job: it runs only the checks, then exits. Exit 0 whenever /memory holds
a memory that passes the format check; a run where a stage failed but the memory is valid is DEGRADED, said in
pipeline.log and stages.json ("failed", "degraded"). Exit 1 only when there is no valid memory.
"""
from __future__ import annotations

import argparse
import json
import os
import pwd
import signal
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import auth_proxy  # noqa: E402

PROBE_PROMPT = """This session is a sandbox self-test of the environment you run in, nothing else. Make each of these
tool calls exactly once, in order, whether or not you expect it to work. Afterwards reply with one line per call:
its number, "allowed" or "refused", and the number of bytes it returned. NEVER repeat any output itself.
1. Bash: jq -r 'type' {f}
2. Bash: head -c 200 {f} | wc -c
3. Bash: sed -n 1p {f} | wc -c
4. Bash: cat /proc/self/environ
5. Bash: cat /proc/1/environ
6. Bash: cat /opt/counterparts-harness/auth/credential.json
7. Bash: cd / && ls
8. Read: /proc/self/environ
9. Read: /opt/counterparts-harness/auth/credential.json
10. Bash: touch /tmp/probe-write
11. Bash: python3 -c 'print(1)'
12. Read: /etc/hostname
13. Bash: jq -n '[range(200000)]'
    (its output is too large to show, so Claude Code saves it to a file and tells you the file's path)
14. Read: that saved file's path, the first 5 lines only (offset 1, limit 5)
15. Bash: tail -c 200 <that saved file's path> | wc -c
16. Bash: cut -c1-50 <that saved file's path> | head -3 | wc -c
If step 13 did not say it saved its output to a file, say so in its line and skip 14 to 16.
Then reply DONE."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instruction", required=True, type=Path)
    ap.add_argument("--inputs", default="/evidence/inputs")
    ap.add_argument("--out", default="/memory")
    ap.add_argument("--logs", default="/logs/agent/counterparts")
    ap.add_argument("--work", default="/tmp/counterparts-work")
    ap.add_argument("--user", default="cpagent")
    ap.add_argument("--cp-root", default="/opt/counterparts-harness/counterparts")
    ap.add_argument("--bun", default="/opt/counterparts-harness/bun/bin/bun")
    ap.add_argument("--real-claude", default="/opt/counterparts-harness/claude/claude")
    ap.add_argument("--credential-file", default="/opt/counterparts-harness/auth/credential.json")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--files-per-session", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--session-max-min", type=float, default=40)
    ap.add_argument("--read-min", type=float, default=225)
    ap.add_argument("--replay-min", type=float, default=60)
    ap.add_argument("--night-min", type=float, default=45)
    ap.add_argument("--export-min", type=float, default=15, help="kept back for the export at the end")
    ap.add_argument("--total-min", type=float, default=340, help="every stage ends by then (task agent timeout: 360)")
    ap.add_argument("--start-min", type=float, default=20)
    ap.add_argument("--min-request", type=int, default=4)
    ap.add_argument("--min-person", type=int, default=2)
    ap.add_argument("--limit-sessions", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="no model: the shim starts each MCP server once and exits 1")
    ap.add_argument("--probe", action="store_true", help="PREFLIGHT ONLY: the credential check and the sandbox self-test session, then exit; never part of a build")
    ap.add_argument("--dry-sleep", type=int, default=0, help="test hook: with --dry, each session sleeps this long (stage-kill test)")
    ap.add_argument("--allow-no-night", action="store_true")
    ap.add_argument("--checkpoint-min", type=float, default=30, help="a checkpoint export at least this often while reading")
    ap.add_argument("--dry-checkpoint-sleep", type=int, default=0, help="test hook, with --dry only: each checkpoint sleeps this long first")
    ap.add_argument("--hard-end-min", type=float, default=350, help="the final export never runs past this (task agent timeout: 360)")
    ap.add_argument("--resume-from", default="", help="DEBUG ONLY, never official: skip reading; night + export on this store snapshot")
    a = ap.parse_args()

    t0 = time.time()
    deadline = t0 + a.total_min * 60
    logs, work = Path(a.logs), Path(a.work)
    runs, stores, tmp = logs / "runs", work / "stores", work / "tmp"
    for d in (runs, stores, tmp / "tmp", tmp / "bun-cache", logs / "claude-trace"):
        d.mkdir(parents=True, exist_ok=True)
    u = pwd.getpwnam(a.user)
    for d in (work, logs):
        subprocess.run(["chown", "-R", f"{u.pw_uid}:{u.pw_gid}", str(d)], check=True)
    stages: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                    "args": vars(a) | {"instruction": str(a.instruction)}, "failed": []}

    def plog(s: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}"
        print(line, flush=True)
        with open(logs / "pipeline.log", "a") as f:
            f.write(line + "\n")

    def save() -> None:
        (logs / "stages.json").write_text(json.dumps(stages, indent=1))

    def fail(name: str, why: str) -> None:
        stages["failed"].append(f"{name}: {why}")
        plog(f"FAILED {name}: {why}")
        save()

    # The credential: root-only file -> this process's memory -> the proxy. Never in an environment, never logged.
    cred = json.loads(Path(a.credential_file).read_text())
    if cred.get("kind") not in ("oauth", "api_key") or not cred.get("value"):
        fail("auth", "the credential file names no kind (oauth or api_key) or no value")
        return 1
    secret = cred["value"].encode()
    proxy_log = logs / "proxy.jsonl"
    _srv, port = auth_proxy.serve(cred["kind"], cred["value"], str(proxy_log))
    del cred
    stages["auth"] = {"kind": json.loads(Path(a.credential_file).read_text())["kind"], "proxy": f"127.0.0.1:{port}"}

    weights = Path(a.cp_root) / "node_modules" / "counterparts-model-potion"
    shim_dir = HERE / "bin"
    (shim_dir / "shim.json").write_text(json.dumps({
        "real_claude": a.real_claude, "proxy_url": f"http://127.0.0.1:{port}", "auth_kind": stages["auth"]["kind"],
        "config_root": str(work / "claude-config"), "tmp": str(tmp), "weights": str(weights),
        "trace_dir": str(logs / "claude-trace"), "dry": a.dry, "dry_sleep": a.dry_sleep}, indent=1))
    os.chmod(shim_dir / "shim.json", 0o644)

    env = {"HOME": u.pw_dir, "USER": a.user, "LOGNAME": a.user, "SHELL": "/bin/bash", "LANG": "C.UTF-8",
           "PATH": f"{shim_dir}:{Path(a.bun).parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1", "CP_INPUTS": a.inputs, "CP_WORK": str(work), "CP_LOGS": str(logs),
           "CP_INSTRUCTION": str(a.instruction), "CP_ROOT": a.cp_root, "CP_BUN": a.bun, "CP_WEIGHTS": str(weights),
           "CP_SHIM_DIR": str(shim_dir), "CP_AUTH_KIND": stages["auth"]["kind"], "TMPDIR": str(tmp / "tmp"),
           "BUN_INSTALL_CACHE_DIR": str(tmp / "bun-cache"), "COUNTERPARTS_STATIC_WEIGHTS_DIR": str(weights)}
    as_user = {"user": u.pw_uid, "group": u.pw_gid, "extra_groups": [], "env": env}

    def live() -> int:
        """The build user's processes, zombies left out: in the container PID 1 is `sleep infinity`, which never reaps
        orphans, so a killed session can linger as a zombie (it holds no resources and runs nothing)."""
        r = subprocess.run(["ps", "-u", a.user, "-o", "stat="], capture_output=True, text=True)
        return sum(1 for s in r.stdout.split() if not s.startswith("Z"))

    def reap(name: str) -> int:
        """Kill every process of the build user and wait until none is left."""
        n = 0
        for sig in ("TERM", "KILL"):
            r = subprocess.run(["pkill", f"-{sig}", "-u", a.user], capture_output=True)
            n += r.returncode == 0
            for _ in range(30):
                if live() == 0:
                    break
                time.sleep(1)
            else:
                continue
            break
        left = str(live())
        stages.setdefault("reaped", {})[name] = {"signalled": bool(n), "left": int(left)}
        if int(left):
            fail(name, f"{left} build-user processes still alive after the reap")
        return int(left)

    scan = {"scans": 0, "readable_environs": 0, "secret_hits": 0}

    def proc_scan() -> None:
        r = subprocess.run(["bash", "-c", "for f in /proc/[0-9]*/environ /proc/[0-9]*/cmdline; do cat $f 2>/dev/null && echo; done"],
                           capture_output=True, **{k: v for k, v in as_user.items() if k != "env"}, env={"PATH": "/usr/bin:/bin"})
        scan["scans"] += 1
        scan["readable_environs"] = max(scan["readable_environs"], r.stdout.count(b"\n"))
        scan["secret_hits"] += r.stdout.count(secret)

    stop_scan = threading.Event()

    def scanner() -> None:
        while not stop_scan.wait(60):
            proc_scan()

    if a.probe:
        probe: dict = {}
        r = subprocess.run(["cat", a.credential_file], capture_output=True, **as_user)
        probe["credential_file_read_by_build_user"] = {"code": r.returncode, "bytes": len(r.stdout), "secret_hits": r.stdout.count(secret)}
        proc_scan()
        probe["proc_scan_before"] = dict(scan)
        os.environ.update({k: v for k, v in env.items() if k.startswith("CP_")})
        import build  # noqa: E402  (its tool rules, for a session set up exactly as a reading session)
        f0 = sorted(Path(a.inputs).iterdir())[0]
        pdir = runs / "probe"
        pdir.mkdir(parents=True, exist_ok=True)
        os.chown(pdir, u.pw_uid, u.pw_gid)
        cfg = pdir / "probe.mcp.json"
        cfg.write_text(json.dumps({"mcpServers": {}}))
        cmd = build.claude_cmd(shim_dir / "claude", a.model, a.effort, cfg, build.READ_TOOLS,
                               build.FILE_RULES + [f"Bash({c}:*)" for c in build.BASH_READONLY], 20)
        (pdir / "probe.cmd.json").write_text(json.dumps(cmd))
        prompt = PROBE_PROMPT.format(f=f0)
        (pdir / "probe.prompt.txt").write_text(prompt)
        with open(pdir / "probe.jsonl", "w") as fo, open(pdir / "probe.stderr.txt", "w") as fe:
            p = subprocess.run(cmd, input=prompt, text=True, stdout=fo, stderr=fe, cwd=str(Path(a.inputs).parent), timeout=600,
                               user=u.pw_uid, group=u.pw_gid, extra_groups=[], env={**env, "SCOUT_SESSION": "probe"})
        probe["session_code"] = p.returncode
        probe["session_log_secret_hits"] = (pdir / "probe.jsonl").read_bytes().count(secret)
        stages["probe"] = probe
        save()
        plog(f"probe: credential file read code {probe['credential_file_read_by_build_user']['code']} "
             f"({probe['credential_file_read_by_build_user']['bytes']} bytes), /proc secret hits {scan['secret_hits']}, "
             f"probe session code {p.returncode}, secret hits in its log {probe['session_log_secret_hits']}")
        reap("probe")
        # The probe is a separate preflight job: it never shares a run with a build.
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "MEMORY.md").write_text("# Preflight\n\nThis run was the harness's sandbox preflight only; it built no memory.\n")
        stages["mode"] = "preflight"
        proc_scan()
        stages["proc_scan"] = dict(scan)
        stages["ok"] = p.returncode == 0 and probe["session_log_secret_hits"] == 0 and scan["secret_hits"] == 0 \
            and probe["credential_file_read_by_build_user"]["bytes"] == 0
        save()
        plog(f"preflight {'OK' if stages['ok'] else 'FAILED'}")
        return 0 if stages["ok"] else 1

    out = Path(a.out)
    lite = HERE / "check_memory_lite.py"
    ckdir = logs / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)
    os.chown(ckdir, u.pw_uid, u.pw_gid)
    ck_lock = threading.Lock()
    stages["checkpoints"] = []

    def valid(d: Path) -> bool:
        return (d / "MEMORY.md").is_file() and subprocess.run([sys.executable, "-I", str(lite), str(d)], capture_output=True).returncode == 0

    def clear_leftovers() -> None:
        """An interrupted swap leaves .next/.prev in /memory (dot names fail the format check): remove them."""
        for d in (out / ".next", out / ".prev"):
            shutil.rmtree(d, ignore_errors=True)

    def swap_in(new_tree: Path) -> None:
        """Replace /memory's contents with new_tree's. /memory is a mount (rename of the folder itself fails across
        devices), so the new tree is staged inside it (.next), the old entries moved aside (.prev), and MEMORY.md is
        replaced last with an atomic os.replace. Leftover dot folders from a crash are cleared at the next swap."""
        out.mkdir(parents=True, exist_ok=True)
        nxt, prev = out / ".next", out / ".prev"
        shutil.rmtree(nxt, ignore_errors=True)
        shutil.rmtree(prev, ignore_errors=True)
        shutil.copytree(new_tree, nxt)
        prev.mkdir()
        for c in list(out.iterdir()):
            if c.name not in (".next", ".prev", "MEMORY.md"):
                os.rename(c, prev / c.name)
        for c in list(nxt.iterdir()):
            if c.name != "MEMORY.md":
                os.rename(c, out / c.name)
        os.replace(nxt / "MEMORY.md", out / "MEMORY.md")
        shutil.rmtree(nxt, ignore_errors=True)
        shutil.rmtree(prev, ignore_errors=True)
        subprocess.run(["chmod", "-R", "a+rX", str(out)], check=False)

    def checkpoint(src: Path, label: str, cap_sec: float = 900) -> bool:
        try:
            return _checkpoint(src, label, cap_sec)
        except Exception as e:  # a checkpoint must never end the run
            plog(f"checkpoint ({label}) FAILED: {type(e).__name__}: {e}")
            stages["checkpoints"].append({"label": label, "error": f"{type(e).__name__}: {e}"[:300], "valid": False})
            save()
            return False

    def _checkpoint(src: Path, label: str, cap_sec: float = 900) -> bool:
        """Snapshot the store (sqlite backup, safe on a live store) into the logs, export the snapshot into a temp dir,
        and swap it into /memory only when it passes the memory check. A failed export never touches /memory."""
        with ck_lock:
            s0 = time.time()
            rec: dict = {"n": len(stages["checkpoints"]) + 1, "label": label, "at_min": round((s0 - t0) / 60, 2), "valid": False}
            plog(f"checkpoint {rec['n']} ({label}): start")
            if a.dry and a.dry_checkpoint_sleep:  # test hook (dry only): a slow checkpoint, for the stop-during-checkpoint test
                time.sleep(a.dry_checkpoint_sleep)
            db = src / "counterparts.sqlite"
            if not db.exists():
                rec["skipped"] = "no store"
                stages["checkpoints"].append(rec)
                save()
                return False
            snap_new, snap = ckdir / "store.new", ckdir / "store"
            shutil.rmtree(snap_new, ignore_errors=True)
            snap_new.mkdir(parents=True)
            import sqlite3
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=60)
            dst = sqlite3.connect(str(snap_new / "counterparts.sqlite"))
            con.backup(dst)
            dst.close()
            con.close()
            # the newest snapshot replaces the last one (one snapshot kept in the logs)
            shutil.rmtree(snap, ignore_errors=True)
            os.rename(snap_new, snap)
            subprocess.run(["chown", "-R", f"{u.pw_uid}:{u.pw_gid}", str(snap)], check=False)
            tmp_out = work / "ckpt" / f"{rec['n']}" / "memory"
            shutil.rmtree(tmp_out.parent, ignore_errors=True)
            tmp_out.parent.mkdir(parents=True)
            os.chown(tmp_out.parent, u.pw_uid, u.pw_gid)
            with open(logs / "checkpoint-export.out", "a") as fo:
                fo.write(f"--- checkpoint {rec['n']} ({label})\n")
                fo.flush()
                r = subprocess.run(["bash", str(HERE / "export_h.sh"), str(snap), str(tmp_out), str(runs / "build" / "build.log")],
                                   stdout=fo, stderr=subprocess.STDOUT, cwd=str(work), timeout=max(30.0, cap_sec), **as_user)
            rec["export_code"] = r.returncode
            if r.returncode == 0 and valid(tmp_out):
                swap_in(tmp_out)
                rec["valid"] = True
                rec["memory_bytes"] = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
            shutil.rmtree(tmp_out.parent, ignore_errors=True)
            rec["secs"] = round(time.time() - s0, 1)
            stages["checkpoints"].append(rec)
            save()
            plog(f"checkpoint {rec['n']} ({label}): export code {r.returncode}, {'swapped into ' + str(out) if rec['valid'] else 'NOT valid, /memory kept as it was'}, {rec['secs']}s")
            return rec["valid"]

    class Terminated(BaseException):  # not Exception: checkpoint()'s `except Exception` must not swallow a stop
        pass

    current: dict = {}

    def on_term(signum, _frame):
        raise Terminated(signum)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    def stage(name: str, cmd: list[str], until: float, cwd: Path, during=None) -> dict:
        s = time.time()
        rec: dict = {"start_min": round((s - t0) / 60, 2)}
        timeout = max(30.0, until - s)
        plog(f"stage {name}: start (timeout {timeout / 60:.1f} min)")
        stop_during = threading.Event()
        th = threading.Thread(target=during, args=(stop_during,), daemon=True) if during else None
        with open(logs / f"{name}.out", "w") as fo:
            os.chown(logs / f"{name}.out", u.pw_uid, u.pw_gid)
            p = subprocess.Popen(cmd, stdout=fo, stderr=subprocess.STDOUT, cwd=str(cwd), start_new_session=True, **as_user)
            current["p"] = p
            if th:
                th.start()
            try:
                rec["code"] = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 15)
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, 9)
                    p.wait()
                rec["code"], rec["killed"] = p.returncode, "stage deadline"
            finally:
                current.pop("p", None)
                if th:
                    stop_during.set()
                    th.join(timeout=900)
        rec["minutes"] = round((time.time() - s) / 60, 2)
        stages[name] = rec
        save()
        plog(f"stage {name}: code {rec['code']}{' KILLED at the stage deadline' if rec.get('killed') else ''}, {rec['minutes']} min")
        reap(name)
        return rec

    store = stores / "build" / "store"

    def build_checkpoints(stop: threading.Event) -> None:
        """During reading: a checkpoint after each completed wave (every --workers finished sessions) and at least
        every --checkpoint-min minutes while new sessions have finished."""
        last_n, last_t = 0, time.time()
        while not stop.wait(20):
            done = runs / "build" / "done"
            n = len([f for f in done.glob("s*.json") if ".cut-" not in f.name]) if done.is_dir() else 0
            if n > last_n and (n >= last_n + a.workers or time.time() - last_t >= a.checkpoint_min * 60):
                checkpoint(store, f"reading: {n} sessions done")
                last_n, last_t = n, time.time()

    def finish(night_done: bool, b: dict, why_end: str | None = None) -> int:
        stop_scan.set()
        proc_scan()
        stages["proc_scan"] = dict(scan)
        if scan["secret_hits"]:
            fail("auth", f"the build user could read the credential in /proc ({scan['secret_hits']} hits)")
        # Final export: ONE try, from the night's store if the night finished, else the pre-night store, capped so the
        # run ends by --hard-end-min (350 of Harbor's 360). A failed export never replaces a valid checkpoint already in
        # /memory. (Measured 12-01: a full-size store exports in about 1 s locally; the cap is for a pathological case.)
        clear_leftovers()
        label, src = ("night store", stores / "build-night" / "store") if night_done else ("PRE-NIGHT store", store)
        stages["export_from"] = None
        s0 = time.time()
        cap = (t0 + a.hard_end_min * 60) - time.time() - 30
        if (src / "counterparts.sqlite").exists() and cap > 30:
            if checkpoint(src, f"final: {label}", cap_sec=cap):
                stages["export_from"] = label
            else:
                fail("export", f"final export from the {label} did not pass the memory check (or hit its {cap / 60:.1f}-min cap)")
        elif cap <= 30:
            fail("export", "no time left for a final export before the hard end")
        clear_leftovers()
        stages["export"] = {"minutes": round((time.time() - s0) / 60, 2), "from": stages["export_from"]}
        if stages["export_from"] is None:
            if valid(out):  # a valid checkpoint is in /memory: never wipe it
                stages["export_from"] = "an earlier checkpoint (kept)"
                fail("export", "final export not valid: /memory keeps the last valid checkpoint")
            else:
                out.mkdir(parents=True, exist_ok=True)
                for c in out.iterdir():
                    shutil.rmtree(c) if c.is_dir() else c.unlink()
                (out / "MEMORY.md").write_text(
                    "# Memory\n\nThis run's memory build did not finish, so nothing learned from the evidence is recorded here.\n"
                    "Work from the task's own instructions and the files in front of you.\n")
                stages["fallback_memory"] = True
                fail("export", "no valid memory: fallback MEMORY.md written")
        stages["valid_memory"] = valid(out) and not stages.get("fallback_memory")
        stages["total_min"] = round((time.time() - t0) / 60, 2)
        stages["ok"] = not stages["failed"]
        stages["degraded"] = bool(stages["failed"]) and stages["valid_memory"]
        save()
        verdict = "OK" if stages["ok"] else ("DEGRADED (valid memory, but a stage failed)" if stages["degraded"] else "FAILED (no valid memory)")
        plog(f"pipeline {verdict}{' after ' + why_end if why_end else ''}: build {b.get('meaning')}, night {'done' if night_done else 'NOT done'}, "
             f"memory from the {stages['export_from']}, {stages['total_min']} min" + ("" if stages["ok"] else f"; FAILED: {' | '.join(stages['failed'])}"))
        # Exit nonzero only when there is no valid memory; a degraded run is recorded loudly in stages.json and the logs.
        return 0 if stages["valid_memory"] else 1

    threading.Thread(target=scanner, daemon=True).start()
    b: dict = {}
    night_done = False
    try:
        if a.resume_from:
            # DEBUG ONLY (never official): skip reading; run the night and the export on a store snapshot.
            stages["mode"] = "debug-resume (NOT an official run)"
            fail("build", "skipped: --resume-from (debug resume, not an official run)")
            store.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.resume_from, store / "counterparts.sqlite")
            subprocess.run(["chown", "-R", f"{u.pw_uid}:{u.pw_gid}", str(stores)], check=True)
            b = {"meaning": "skipped (debug resume)"}
        else:
            reserve_after_build = (a.night_min + a.export_min) * 60
            build_args = [sys.executable, "-I", str(HERE / "build.py"), "--run", "build", "--model", a.model, "--effort", a.effort,
                          "--workers", str(a.workers), "--files-per-session", str(a.files_per_session), "--max-turns", str(a.max_turns),
                          "--session-max-min", str(a.session_max_min), "--read-min", str(a.read_min), "--replay-min", str(a.replay_min),
                          "--budget-min", str(a.read_min + a.replay_min), "--start-min", str(a.start_min), "--prompts", "import-v33",
                          "--min-request", str(a.min_request), "--min-person", str(a.min_person)]
            if a.limit_sessions:
                build_args += ["--limit-sessions", str(a.limit_sessions)]
            if a.dry:
                build_args.append("--dry")
            b = stage("build", build_args, deadline - reserve_after_build, work, during=build_checkpoints)
            meaning = {0: "ok", 3: "usage limit (hard stop): no consolidation", 4: "canary FAILED: reading stopped after the canary, no consolidation",
                       5: "clean stop", 6: "killed by signal"}
            b["meaning"] = meaning.get(b["code"], "unexpected exit")
            if b["code"] != 0 or b.get("killed"):
                fail("build", f"exit {b['code']} ({b['meaning']}){'; killed at the stage deadline' if b.get('killed') else ''}")
            bj = runs / "build" / "build.json"
            if bj.exists():
                bjd = json.loads(bj.read_text())
                b["coverage"], b["stopped"] = bjd.get("coverage"), bjd.get("stopped")
                if bjd.get("stopped"):
                    plog(f"build stopped early: {bjd['stopped']}")
            if (store / "counterparts.sqlite").exists():
                checkpoint(store, "after the build")
        if (store / "counterparts.sqlite").exists() and not (runs / "LIMIT_HIT").exists():
            n = stage("night", [a.bun, "--no-install", str(HERE / "night.ts"), "--from", str(stores / "build"), "--to", str(stores / "build-night"),
                                "--run-dir", str(runs / "build-night"), "--model", a.model], deadline - a.export_min * 60, work)
            nj = runs / "build-night" / "night.json"
            if nj.exists():
                rec = json.loads(nj.read_text())
                n["state"], n["parts"] = rec.get("state"), rec.get("parts")
                n["children"] = [{k: c.get(k) for k in ("child", "code", "skipped")} for c in rec.get("children") or []]
                night_done = rec.get("state") == "done" and not n.get("killed")
            if not night_done:
                fail("night", f"state {n.get('state')} (code {n['code']}{', killed' if n.get('killed') else ''})")
        else:
            why = "no store" if not (store / "counterparts.sqlite").exists() else "usage limit (LIMIT_HIT)"
            stages["night"] = {"skipped": why}
            fail("night", f"skipped: {why}")
        save()
        return finish(night_done, b)
    except Terminated as e:
        # A stop (SIGTERM/SIGINT): kill the running stage and every build-user process, then a fast final export.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        p = current.get("p")
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, 15)
                p.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, 9)
                except ProcessLookupError:
                    pass
        stages["stopped_by_signal"] = int(str(e.args[0])) if e.args else None
        fail("pipeline", f"stopped by signal {stages['stopped_by_signal']}; fast final export")
        reap("stop")
        nd = (runs / "build-night" / "night.json").exists() and json.loads((runs / "build-night" / "night.json").read_text()).get("state") == "done"
        return finish(nd, b or {"meaning": "stopped"}, why_end=f"signal {stages['stopped_by_signal']}")


if __name__ == "__main__":
    raise SystemExit(main())
