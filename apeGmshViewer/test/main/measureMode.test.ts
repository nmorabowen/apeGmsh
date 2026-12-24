// VR3-c (#3188), review finding 1: `--mode=measure-results` ends a failed run through
// main.ts's `headlessEnd` (exit 1), never through `app.quit()`, which exits 0 whatever
// went wrong. The e2e oracle is test/spec/headless-exit.e2e.ts (`measure-results.bad`),
// which needs the Electron binary; this runs the same mode in plain Node over a stand-in
// loader (measureModeDriver.ts) and counts the `app.quit()` calls.
//
// Oracle: a run whose open fails, and one whose scrub fails, each reject to `headlessEnd`
// with the failure and call `app.quit()` zero times; the file the loader opened, and only
// it, is closed. At 0631c62a the open sat inside the `try`, whose `finally` quit: 1 quit.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const DRIVER = fileURLToPath(new URL("./measureModeDriver.ts", import.meta.url));

function run(which: "open" | "scrub"): { quits: number; rejected: string | null; ended: string[]; closed: string[] } {
  const stdout = execFileSync(process.execPath, [DRIVER, `--case=${which}`], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 60_000 });
  const line = stdout.split(/\r?\n/).find((l) => l.startsWith("MEASURE_MODE "));
  assert.ok(line, `the driver printed no answer:\n${stdout}`);
  return JSON.parse(line.slice("MEASURE_MODE ".length));
}

test("measure-results: a file the loader cannot open ends the run through headlessEnd, never app.quit, and closes nothing", () => {
  const r = run("open");
  assert.equal(r.quits, 0, "app.quit() exits 0: a failed open must not reach it");
  assert.match(r.rejected ?? "", /no-such\.results\.h5: file signature not found/);
  assert.deepEqual(r.ended, [r.rejected]);
  assert.deepEqual(r.closed, [], "nothing was opened, so nothing is closed");
});

test("measure-results: a scrub that fails after the open ends the run through headlessEnd, never app.quit, and closes the file it opened", () => {
  const r = run("scrub");
  assert.equal(r.quits, 0, "app.quit() exits 0: a failed scrub must not reach it");
  assert.match(r.rejected ?? "", /loadURL/);
  assert.equal(r.closed.length, 1);
  assert.match(r.closed[0]!, /no-such\.results\.h5$/);
});
