// The `apegmsh-viewer` command (scripts/cli.mjs): what it hands Electron, and
// what it refuses before it builds or starts anything. A stub stands in for the
// Electron binary (the electron package's ELECTRON_OVERRIDE_DIST_PATH), so no
// window opens; the stub is a shell script, so those tests skip on Windows.

import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const app = fileURLToPath(new URL("..", import.meta.url));
const cli = join(app, "scripts", "cli.mjs");

function folder(): string {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), "agv-cli-")));
  writeFileSync(join(dir, "a model.h5"), "");
  mkdirSync(join(dir, "sub"));
  mkdirSync(join(dir, "electron-stub"));
  writeFileSync(join(dir, "electron-stub", "electron"), '#!/bin/sh\nprintf "argv:%s\\n" "$@"\nexit "${STUB_EXIT:-0}"\n', { mode: 0o755 });
  return dir;
}

function run(cwd: string, args: string[], o: { script?: string; stub?: string; exit?: number } = {}) {
  const env = { ...process.env, ELECTRON_OVERRIDE_DIST_PATH: o.stub ?? join(cwd, "electron-stub"), STUB_EXIT: String(o.exit ?? 0) };
  const r = spawnSync(process.execPath, [o.script ?? cli, ...args], { cwd, env, encoding: "utf8" });
  const argv = r.stdout.split("\n").filter((l) => l.startsWith("argv:")).map((l) => l.slice("argv:".length));
  return { status: r.status, out: r.stdout + r.stderr, argv };
}

const windows = process.platform === "win32" && "the Electron stub is a shell script";

test("a relative path means the caller's folder", { skip: windows }, () => {
  const dir = folder();
  const r = run(dir, ["a model.h5"]);
  assert.equal(r.status, 0, r.out);
  assert.ok(r.argv.includes("--mode=view"), r.out);
  assert.ok(r.argv.includes(`--file=${join(dir, "a model.h5")}`), r.out);

  const up = run(join(dir, "sub"), ["../a model.h5"], { stub: join(dir, "electron-stub") });
  assert.ok(up.argv.includes(`--file=${join(dir, "a model.h5")}`), up.out);
});

test("it runs through a link on PATH, as npm link and ln -s install it", { skip: windows }, () => {
  const dir = folder();
  const link = join(dir, "apegmsh-viewer");
  symlinkSync(cli, link);
  const r = run(dir, ["a model.h5"], { script: link });
  assert.equal(r.status, 0, r.out);
  assert.ok(r.argv.includes(`--file=${join(dir, "a model.h5")}`), r.out);
});

test("without a file it opens the app on none, and it exits with the app's code", { skip: windows }, () => {
  const dir = folder();
  const r = run(dir, [], { exit: 3 });
  assert.equal(r.status, 3, r.out);
  assert.ok(r.argv.includes("--mode=view"), r.out);
  assert.ok(!r.argv.some((a) => a.startsWith("--file=")), r.out);
});

for (const [what, args, why] of [
  ["a missing file", ["nope.h5"], /no such file: nope\.h5/],
  ["a folder", ["sub"], /not a file: sub/],
  ["two files", ["a model.h5", "a model.h5"], /one file at a time/],
  ["an unknown flag", ["--render", "a model.h5"], /unknown flag --render/],
] as const) {
  test(`${what} is refused with exit 2, and nothing starts`, () => {
    const r = run(folder(), [...args]);
    assert.equal(r.status, 2, r.out);
    assert.match(r.out, why);
    assert.match(r.out, /usage: apegmsh-viewer/);
    assert.deepEqual(r.argv, []);
  });
}

test("--help prints the usage and starts nothing", () => {
  const r = run(folder(), ["--help"]);
  assert.equal(r.status, 0, r.out);
  assert.match(r.out, /usage: apegmsh-viewer \[file\]/);
  assert.deepEqual(r.argv, []);
});

test("SIGTERM to apegmsh-viewer forwards to Electron's main PID in its own process group and exits cleanly", { skip: windows }, async () => {
  const dir = folder();
  const readyFile = join(dir, "ready");
  const sigFile = join(dir, "sig");
  writeFileSync(
    join(dir, "electron-stub", "electron"),
    [
      "#!/bin/sh",
      `trap 'printf "TERM" > "${sigFile}"; exit 0' TERM`,
      `printf "%s %s\\n" "$$" "$(ps -o pgid= -p $$ | tr -d " ")" > "${readyFile}"`,
      "while :; do sleep 0.1; done",
      "",
    ].join("\n"),
    { mode: 0o755 },
  );
  const env = { ...process.env, ELECTRON_OVERRIDE_DIST_PATH: join(dir, "electron-stub") };
  const child = spawn(process.execPath, [cli, "a model.h5"], { cwd: dir, env, stdio: "pipe", detached: true });
  try {
    const deadline = Date.now() + 10_000;
    while (!existsSync(readyFile) && Date.now() < deadline) await new Promise((r) => setTimeout(r, 25));
    assert.ok(existsSync(readyFile), "stub did not start in time");
    const [stubPid, stubPgid] = readFileSync(readyFile, "utf8").trim().split(/\s+/).map(Number);
    assert.equal(stubPgid, stubPid, "Electron runs in its own process group so process-group signals do not hit its children directly");
    assert.notEqual(stubPgid, child.pid, "Electron's process group is separate from the launcher's");
    const exited = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((r) => child.once("exit", (code, signal) => r({ code, signal })));
    child.kill("SIGTERM");
    const res = await exited;
    assert.equal(res.code, 0);
    assert.equal(readFileSync(sigFile, "utf8"), "TERM");
  } finally {
    if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
  }
});

test("package.json names the command", async () => {
  const pkg = (await import("../package.json", { with: { type: "json" } })).default;
  assert.deepEqual(pkg.bin, { "apegmsh-viewer": "scripts/cli.mjs" });
});
