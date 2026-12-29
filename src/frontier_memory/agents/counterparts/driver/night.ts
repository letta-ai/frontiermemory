#!/usr/bin/env bun
/**
 * Stage 2 of the Counterparts memory build: one Counterparts night (the product's own `runNight`, kind night) on a
 * copy of the written store, with the harness's model seat (headless `claude -p`).
 *
 * CONTAINER FORK of the scout's night-e62a787e.ts. Changes (plumbing only):
 * - the Counterparts source is imported from $CP_ROOT (the pinned checkout setup installed), not a macOS worktree;
 * - the store, run and log folders are arguments, not the scout's fixed folders;
 * - the copy is a plain recursive copy (`cp -R`), not an APFS clone;
 * - the shim check reads $CP_SHIM_DIR: the night's children must start the harness's `claude` shim, which adds the
 *   credential (the product's seat drops every CLAUDE_* / ANTHROPIC_* variable before it starts a child).
 *
 *   bun night.ts --from <store dir> --to <night store dir> --run-dir <log dir> --model claude-opus-5-5
 *
 * Refuses to run twice on the same --run-dir (night.json present) or onto an existing store.
 */
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { basename, join } from "node:path";
import { parseArgs } from "node:util";

const v = parseArgs({
  args: process.argv.slice(2),
  options: { from: { type: "string" }, to: { type: "string" }, "run-dir": { type: "string" }, model: { type: "string", default: "claude-opus-5-5" } },
}).values;
const CP = process.env.CP_ROOT;
const shimDir = process.env.CP_SHIM_DIR;
if (!CP || !existsSync(join(CP, "src"))) throw new Error("set CP_ROOT to the pinned Counterparts checkout");
if (!shimDir || !(process.env.PATH ?? "").startsWith(shimDir + ":")) throw new Error(`put CP_SHIM_DIR (${shimDir}) first on PATH`);
if (process.env.COUNTERPARTS_REQUIRE_EXPLICIT_DIR !== "1") throw new Error("export COUNTERPARTS_REQUIRE_EXPLICIT_DIR=1");
if (!v.from || !v.to || !v["run-dir"]) throw new Error("--from, --to and --run-dir are required");

const { openEmbedder, runNight } = await import(join(CP, "src/adapters/claude-code/index.js"));
const { Counterpart } = await import(join(CP, "src/core/counterpart.js"));
const { modelSeat } = await import(join(CP, "tools/harness/model-seat.js"));
const { usageTally, usageByAct } = await import(join(CP, "tools/harness/usage.js"));
const { NEW_INSTALL_META } = await import(join(CP, "tools/harness/week.js"));

const src = String(v.from);
const dst = String(v.to);
const runDir = String(v["run-dir"]);
mkdirSync(join(runDir, "prompts"), { recursive: true });
if (existsSync(join(runDir, "night.json"))) throw new Error(`${runDir} already has a night; nothing to do`);
if (existsSync(join(dst, "store"))) throw new Error(`${dst}/store already exists: a night runs once, on a fresh copy`);
if (!existsSync(join(src, "store", "counterparts.sqlite"))) throw new Error(`${src}/store has no store to copy`);
mkdirSync(dst, { recursive: true });
execFileSync("cp", ["-R", join(src, "store"), join(dst, "store")]);
if (!existsSync(join(dst, "store", "counterparts.sqlite"))) throw new Error(`the copy of ${src} did not land at ${dst}/store`);
const dir = join(dst, "store");

const log = (s: string): void => {
  process.stdout.write(`${s}\n`);
  appendFileSync(join(runDir, "night.log"), `${new Date().toISOString()} ${s}\n`);
};
const timeZone = "UTC";
const now = (): number => Date.now();
const embedder = openEmbedder({ embedder: { enabled: true } });
// biome-ignore lint: the product's types are not imported in this fork
const open = (): any => Counterpart.open({ dir, timeZone, now, embed: embedder.embed, vectors: embedder } as never);
const today = new Date().toISOString().slice(0, 10);

{
  const c = open();
  try {
    c.store.setMetaMany(NEW_INSTALL_META.filter(([k]: [string, unknown]) => k !== "onboarding.meet"));
    await c.sessionEnd({ date: today, at: today, sweep: { skipped: "not-opted-in" } });
  } finally {
    c.close();
  }
  log(`boundary ${today} done`);
}

const configPath = join(dst, "harness-config.json");
writeFileSync(configPath, JSON.stringify({ dataDir: dir, injectionBudgetBytes: 9_000, timeZone }));
const inner = modelSeat({ dir, configPath, now, timeZone, budgetBytes: 9_000, env: process.env, model: String(v.model) });
const asks: unknown[] = [];
const seat = {
  name: inner.name,
  async answer(ask: { act: string; prompt: string }): Promise<{ ms: number; code: unknown; refused: unknown; timedOut: boolean; error: unknown }> {
    writeFileSync(join(runDir, "prompts", `${ask.act}.prompt.txt`), ask.prompt);
    log(`ask ${ask.act}: ${Buffer.byteLength(ask.prompt, "utf8")} bytes`);
    const out = await inner.answer(ask);
    asks.push({ act: ask.act, ms: out.ms, code: out.code, refused: out.refused, timedOut: out.timedOut, error: out.error });
    log(`  ${ask.act}: code ${String(out.code)}${out.refused === null ? "" : `, refused ${out.refused}`}${out.timedOut ? ", TIMED OUT" : ""}, ${Math.round(out.ms / 1000)}s`);
    return out;
  },
};
const night = await runNight({
  open,
  config: { dataDir: dir, injectionBudgetBytes: 9_000, timeZone },
  run: `nrn_fm_${basename(dst).replace(/[^a-z0-9]/gi, "")}_${today.replace(/-/g, "")}`,
  session: "fm-night",
  scope: dir,
  kind: { kind: "night" },
  seat,
  now,
});
writeFileSync(join(runDir, "night.json"), JSON.stringify({ state: night.state, reason: night.reason, detail: night.detail, parts: night.parts ?? [], children: night.children ?? [], dream: night.dream, reflection: night.reflection, asks, inits: inner.inits, usage: usageTally(), byAct: usageByAct() }, null, 2));
log(`night ${night.state} (${String(night.reason)}): parts ${(night.parts ?? []).join(",")}; children ${(night.children ?? []).map((c: { child: string; skipped?: string; code?: unknown }) => `${c.child}:${c.skipped ?? String(c.code)}`).join(" ")}`);
