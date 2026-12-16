// VR5-t (#3301; plan row A7): direct tests for main/modes/measure.ts, which only the two failure
// exits of `measureResultsMode` had (measureMode.test.ts). The oracle is the module itself, run
// in a child Node process with `electron` stubbed (measureHandlersDriver.ts): args.ts reads argv
// when it loads, so each command line is one process. A case counts `app.quit()` (it exits 0
// whatever went wrong) and what reached `headlessEnd` (exit 1), and the test judges stdout and
// the file written to `--out`.
//
// Planted mutations that turn each test red (each reverted before the push):
//   measure:done writes --out ...... drop the writeFileSync in `measure:done`
//   one row per key, one skip ...... drop the `elementsDiscrete` key from the for-of list; print each skip twice
//   quits once ..................... add a second `app.quit()` after the try block
//   .ladruno read failure .......... delete the `return` after `headlessEnd(...)` in `measure:done` (one quit)
//   not registered ................. delete the `registered === null` throw
//   .mpco needs a dataset .......... delete the `!dataset` throw
//   .mpco result ................... drop `peakMemory` from `{ ...r, peakMemory }`
//   harness refusals ............... delete the `--output`, `--scrub-ms` or `--grid` check (each its own)
//   measure:cpu NaN ................ answer 0 for `d > 0 ? ... : NaN`

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";

const DRIVER = fileURLToPath(new URL("./measureHandlersDriver.ts", import.meta.url));

interface Ran {
  stdout: string;
  quits: number;
  closes: number;
  ended: string[];
  readRows: string[];
  [key: string]: unknown;
}

/** One driver process: a scratch folder holding `files`, the case, and the command line it runs under. */
function run(name: string, files: string[], args: (dir: string) => string[]): Ran & { dir: string } {
  const dir = mkdtempSync(join(tmpdir(), "vr5t-measure-"));
  after(() => rmSync(dir, { recursive: true, force: true }));
  for (const f of files) writeFileSync(join(dir, f), "");
  const stdout = execFileSync(process.execPath, [DRIVER, `--dir=${dir}`, `--case=${name}`, ...args(dir)], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 60_000 });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("MEASURE_HANDLERS "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  return { ...(JSON.parse(line.slice("MEASURE_HANDLERS ".length)) as Ran), stdout, dir };
}

const measureArgs = (dir: string) => ["--mode=measure", `--file=${join(dir, "m.h5")}`, `--out=${join(dir, "o.json")}`];

test("measure:done writes the result to --out as JSON with a 2-space indent, byte for byte", () => {
  const r = run("done", ["m.h5"], measureArgs);
  assert.equal(r["bytesEqual"], true);
});

test("measure:done prints one contour row per key the result holds, and one `measure: skipped:` line per skip", () => {
  const r = run("done", ["m.h5"], measureArgs);
  const rows = r.stdout.split(/\r?\n/).filter((l) => /^\| \S+\.h5 \|/.test(l) && !l.startsWith("| file "));
  assert.deepEqual(
    rows.map((l) => l.split(" | ")[0]!.slice(2)),
    ["contour.h5", "deform.h5", "elements.h5", "elementsDeform.h5", "elementsNode.h5", "elementsDiscrete.h5"],
    "a key whose row is null (elementsAveraged) prints nothing",
  );
  assert.deepEqual(
    r.stdout.split(/\r?\n/).filter((l) => l.startsWith("measure: skipped:")),
    ["measure: skipped: no gauss fields", "measure: skipped: no beam fields"],
  );
});

test("measure:done quits once, and ends no run through headlessEnd, when there is no .ladruno beside the model", () => {
  const r = run("done", ["m.h5"], measureArgs);
  assert.equal(r.quits, 1);
  assert.deepEqual(r.ended, []);
  assert.deepEqual(r.readRows, [], "no .ladruno: the loader times nothing");
});

test("measure:done with a .ladruno beside the model closes the results host, times the .ladruno, then quits once", () => {
  const r = run("done", ["m.h5", "m.ladruno"], measureArgs);
  assert.equal(r.closes, 1, "the window's results host is closed first, so the index is a fresh open");
  assert.deepEqual(r.readRows.map((p) => p.replace(/^.*[\\/]/, "")), ["m.ladruno"]);
  assert.equal(r.quits, 1);
});

test("measure:done: a .ladruno read row that rejects ends the run through headlessEnd and quits zero times", () => {
  const r = run("done-ladruno-rejects", ["m.h5", "m.ladruno"], measureArgs);
  assert.deepEqual(r.ended, ["the .ladruno read row: the loader died"]);
  assert.equal(r.quits, 0, "app.quit() exits 0 whatever happened: a failed read row must not reach it");
});

test("measureResultsMode before registerMeasure rejects with `registerMeasure has not run`", () => {
  const r = run("unregistered", [], () => ["--mode=measure-results"]);
  assert.match(String(r["rejected"]), /measure-results: registerMeasure has not run/);
  assert.equal(r.quits, 0);
});

test("measureResultsMode on an .mpco with no --dataset rejects, writes nothing and quits zero times", () => {
  const r = run("mpco", [], (dir) => ["--mode=measure-results", `--file=${join(dir, "x.mpco")}`, `--out=${join(dir, "p.json")}`]);
  assert.equal(r["rejected"], "an .mpco file needs --dataset=<path>");
  assert.equal(r["written"], null);
  assert.equal(r.quits, 0);
});

test("measureResultsMode on an .mpco with --dataset writes the loader's result plus peakMemory, and quits once", () => {
  const r = run("mpco", [], (dir) => ["--mode=measure-results", `--file=${join(dir, "x.mpco")}`, "--dataset=/MODEL/NODES", `--out=${join(dir, "p.json")}`]);
  assert.equal(r["rejected"], null);
  const written = JSON.parse(String(r["written"])) as Record<string, unknown>;
  assert.equal(written["kind"], "mpco");
  assert.equal(written["dataset"], "/MODEL/NODES", "the loader got the --dataset");
  assert.deepEqual(Object.keys(written["peakMemory"] as object).sort(), ["mainMB", "rendererMB", "sumMB"]);
  assert.equal(r.quits, 1);
});

/** `particles:harness` under a command line: a particle capture of `m.ladruno` plus `extra`. */
const harness = (extra: string) => run("harness", ["m.ladruno"], (dir) => ["--mode=measure", `--file=${join(dir, "m.ladruno")}`, `--out=${join(dir, "h.json")}`, extra]);

test("particles:harness answers a job for a well-formed particle run (the control the refusals differ from)", () => {
  const r = harness("--output=2");
  assert.equal(r["particleRun"], true);
  assert.deepEqual(r.ended, []);
  assert.deepEqual(r["job"], { op: "measure", set: { model: "m.h5" }, colour: null, output: 2, grid: false, byBody: false, hidden: [], picked: [], history: null, relative: false, series: null, t0: (r["job"] as { t0: number }).t0, scrubMs: 6000 });
});

test("particles:harness refuses a bad --output through headlessEnd and answers null", () => {
  const r = harness("--output=last");
  assert.deepEqual(r.ended, ["the particle run: --output=last: expected an output index"]);
  assert.equal(r["job"], null);
});

test("particles:harness refuses a bad --scrub-ms through headlessEnd and answers null", () => {
  const r = harness("--scrub-ms=0");
  assert.deepEqual(r.ended, ["the particle run: --scrub-ms=0: expected milliseconds above 0"]);
  assert.equal(r["job"], null);
});

test("particles:harness refuses a bad --grid through headlessEnd and answers null", () => {
  const r = harness("--grid=2");
  assert.deepEqual(r.ended, ["the particle run: --grid=2: expected 1"]);
  assert.equal(r["job"], null);
});

test("measure:cpu answers NaN when no tick has elapsed since the last call, and the busy percentage when some did", () => {
  const r = run("cpu", [], () => ["--mode=measure"]);
  assert.equal(r["first"], null, "NaN crosses the JSON line as null: no tick elapsed since registration");
  assert.equal(r["second"], 75, "100 ticks passed, 25 of them idle");
  assert.equal(r["third"], null, "the mark moved: nothing elapsed since the second call");
});
