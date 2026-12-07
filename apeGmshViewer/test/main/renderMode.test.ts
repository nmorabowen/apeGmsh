// VR5-t (#3301; plan row A7): direct tests for main/modes/render.ts, reached until now only through
// renderVariant.test.ts, which drives main.ts's `render:variant` door. The oracle is the module
// itself, run in a child Node process with `electron` stubbed (renderModeDriver.ts): args.ts reads
// argv when it loads, so each command line is one process. The stub's `app.exit` and `app.setPath`
// are recorders, so a refused start is judged on stderr, on the exit code and on `setPath` never
// being called (INV-1: nothing is written outside --out before the run is accepted).
//
// Planted mutations that turn each test red (each reverted before the push):
//   agentStartup refuses no --spec/--out ... delete the `needs --spec and --out` line (or `app.exit(2)`)
//   a non-empty --out is refused ........... delete the `outRefusal` check; or call `app.setPath` before it
//   userData/crashDumps under --out ........ point `profile` at `outDir` instead of `join(outDir, PROFILE_DIR)`
//   whereStopped, render ................... test `written.has` -> `unwritten.has` in the `find`
//   whereStopped, capture .................. drop `lastCaptured = path` in `capture:still`
//   abandonRender removes handed-out PNGs .. drop the `rmSync` in `abandonRender`
//   ... and names the whole stills ......... filter on `unwritten` instead of `written` for `drawn`
//   ... leaves an existing manifest ........ delete the `existsSync(... MANIFEST_FILE)) return`
//   render:png needs 8 bytes ............... change `png.length < 8` to `< 1`
//   render:png writes a name once .......... delete `unwritten.delete(name)` in `stillPath`

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";

const DRIVER = fileURLToPath(new URL("./renderModeDriver.ts", import.meta.url));

interface Ran {
  dir: string;
  stderr: string[];
  exits: number[];
  setPaths: [string, string][];
  [key: string]: unknown;
}

/** One driver process in a fresh scratch folder; `args(dir)` is the run's own command line. */
function run(name: string, args: (dir: string) => string[], prepare: (dir: string) => void = () => undefined): Ran {
  const dir = mkdtempSync(join(tmpdir(), "vr5t-render-"));
  after(() => rmSync(dir, { recursive: true, force: true }));
  prepare(dir);
  const stdout = execFileSync(process.execPath, [DRIVER, `--dir=${dir}`, `--case=${name}`, ...args(dir)], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 60_000 });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("RENDER_MODE "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  return { ...(JSON.parse(line.slice("RENDER_MODE ".length)) as Ran), dir };
}

const specRun = (name: string) => run(name, (d) => ["--mode=render", `--spec=${join(d, "spec.json")}`, `--out=${join(d, "out")}`]);
const startup = (r: Ran) => r["startup"] as { refused: boolean; job: unknown };

test("agentStartup with no --spec says so on stderr, exits 2 and never calls app.setPath", () => {
  const r = run("startup", (d) => ["--mode=render", `--out=${join(d, "out")}`]);
  assert.deepEqual(r.stderr, ["apeGmshViewer: --mode=render needs --spec and --out\n"]);
  assert.deepEqual(r.exits, [2]);
  assert.deepEqual(r.setPaths, []);
  assert.equal(startup(r).refused, true);
});

test("agentStartup with no --out says so on stderr, exits 2 and never calls app.setPath", () => {
  const r = run("startup", (d) => ["--mode=render", `--spec=${join(d, "spec.json")}`]);
  assert.deepEqual(r.stderr, ["apeGmshViewer: --mode=render needs --spec and --out\n"]);
  assert.deepEqual(r.exits, [2]);
  assert.deepEqual(r.setPaths, []);
});

test("agentStartup refuses a non-empty --out the same way: stderr, exit 2, no app.setPath", () => {
  const r = run(
    "startup",
    (d) => ["--mode=render", `--spec=${join(d, "spec.json")}`, `--out=${join(d, "out")}`],
    (d) => {
      writeFileSync(join(d, "spec.json"), "{}");
      mkdirSync(join(d, "out"));
      writeFileSync(join(d, "out", "old.png"), "x");
    },
  );
  assert.equal(r.stderr.length, 1);
  assert.match(r.stderr[0]!, /^apeGmshViewer: --out refused: /);
  assert.deepEqual(r.exits, [2]);
  assert.deepEqual(r.setPaths, []);
  assert.equal(startup(r).refused, true);
});

test("an accepted describe run sets userData and crashDumps under <out>/.chromium (INV-1)", () => {
  const r = run("describe", (d) => ["--mode=describe", `--file=${join(d, "m.h5")}`, `--out=${join(d, "out")}`]);
  const profile = join(r.dir, "out", ".chromium");
  assert.deepEqual(r.setPaths, [
    ["userData", profile],
    ["crashDumps", join(profile, "crashdumps")],
  ]);
  assert.deepEqual(r.exits, []);
  assert.deepEqual(r.stderr, []);
  assert.equal(startup(r).refused, false);
});

test("whereStopped in render mode names the shot in progress: the first before any still, the next mid-run, none once all are written", () => {
  const r = specRun("where-render");
  assert.equal(r["before"], "it stopped on shot a");
  assert.equal(r["mid"], "it stopped on shot b", "a is written whole; b is next");
  assert.equal(r["after"], "every still had been written");
});

test("whereStopped in capture mode names the last still written, or says none had been", () => {
  const r = run("where-capture", (d) => ["--mode=capture", `--out=${join(d, "s.png")}`]);
  assert.equal(r["before"], "no still had been written");
  assert.equal(r["after"], `the last still written was ${join(r.dir, "s.png")}`);
});

test("abandonRender removes every handed-out PNG, a capture in flight's included, and keeps a PNG no one was handed", () => {
  const r = specRun("abandon");
  assert.deepEqual(r["before"], [".chromium", "a.png", "b.png", "c.png"]);
  assert.deepEqual(r["after"], [".chromium", "c.png", "manifest.json"], "a (written) and b (handed out, in flight) go; c was never handed out");
});

test("abandonRender writes a refused manifest.json naming the whole stills and why the run did not finish", () => {
  const m = JSON.parse(String(specRun("abandon")["manifest"])) as { refused: { key: string; reason: string }; shots: unknown[] };
  assert.equal(m.refused.key, "render");
  assert.match(m.refused.reason, /^the run did not finish: the page crashed; 1 of 3 stills had been written \(a\); they are removed, because/);
  assert.deepEqual(m.shots, []);
});

test("abandonRender leaves an existing manifest.json, and the stills beside it, untouched", () => {
  const r = specRun("abandon-existing");
  assert.equal(r["manifest"], "SENTINEL");
  assert.deepEqual(r["after"], r["before"]);
});

test("render:png refuses fewer than 8 bytes, or what is not bytes, and the shot stays writable", () => {
  const r = specRun("png");
  assert.deepEqual(r["short"], { threw: "render:png needs the PNG bytes" });
  assert.deepEqual(r["notBytes"], { threw: "render:png needs the PNG bytes" });
  assert.deepEqual((r["first"] as { ok: { path: string } }).ok.path, join(r.dir, "out", "a.png"), "the refusals did not use up the shot a");
});

test("render:png refuses a second write of the same shot name, and a name the spec does not hold", () => {
  const r = specRun("png");
  assert.deepEqual(r["second"], { threw: "render: a is not a shot of the spec still to be written" });
  assert.deepEqual(r["stranger"], { threw: "render: zz is not a shot of the spec still to be written" });
  assert.deepEqual(r["listing"], [".chromium", "a.png"]);
});
