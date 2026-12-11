// The headless watchdog (src/main/watchdog.ts, VR4-h #3253) on fake timers and
// a fake window: a page that never answers ends the run once, after --hang-ms,
// with the line main.ts wrote before the move (origin/main 6252160bb); a late
// tick (main itself stalled) restarts the wait instead of counting toward it;
// only the first `end` counts; and a capture writes `<out>.error.txt`.
//
// VR5-l (#3278, closing #3261): the gaps the review of #3259 found. The exit
// is deferred out of `end`; a destroyed window stops being asked; a tick
// exactly two ticks late is on time; a render writes no `.error.txt`;
// `armWatchdog` hooks the failures and watches every window; and main.ts,
// loaded in a child against test/main/electronStub.ts, arms it only when
// headless, with `--hang-ms` defaulting to 60000, the windows destroyed before
// exit 1, and its render handlers refusing a still once the run is ending.
//
// VR5-u4 (#3350, closing #3282): three main.ts wiring mutations that survived
// are pinned. A capture run arms the watchdog too (not only measure), a
// `--hang-ms=<n>` is the wait main.ts gives it, and an agent mode's exit marks
// the run as ending through the watchdog's own `markEnding`.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import type { App } from "electron";
import { armWatchdog, createWatchdog, errText, type WatchedWindow, type WatchdogHost } from "../../src/main/watchdog.ts";

const HANG_MS = 5000;
/** The line main.ts's `watchPage` gave a hung page, word for word (origin/main 6252160bb, main.ts:185). */
const hungLine = (mode: string, hangMs: number) =>
  `apeGmshViewer: ${mode} failed: the renderer stopped responding: its page left main's question unanswered for ${hangMs} ms (--hang-ms)\n`;

const clocked = new WeakSet<TestContext>();
/** Fake setInterval, setImmediate and Date from t=0, once per test (the context restores them). */
function ensureClock(t: TestContext): void {
  if (clocked.has(t)) return;
  clocked.add(t);
  t.mock.timers.enable({ apis: ["setInterval", "setImmediate", "Date"], now: 0 });
}

function harness(t: TestContext, over: Partial<WatchdogHost> = {}) {
  ensureClock(t);
  const lines: string[] = [];
  const abandoned: string[] = [];
  let exits = 0;
  const wd = createWatchdog({
    mode: "measure",
    out: undefined,
    hangMs: HANG_MS,
    whereStopped: () => {
      throw new Error("no job yet");
    },
    abandonRender: (reason) => abandoned.push(reason),
    writeErr: (line) => lines.push(line),
    exit: () => {
      exits += 1;
    },
    ...over,
  });
  return { wd, lines, abandoned, exits: () => exits };
}

/** A window whose page never answers main's question; `asked` counts the questions. */
function silentWindow() {
  const w = {
    asked: 0,
    isDestroyed: () => false,
    webContents: {
      executeJavaScript: (_code: string) => {
        w.asked += 1;
        return new Promise<unknown>(() => undefined);
      },
    },
  };
  return w satisfies WatchedWindow;
}

/** Advance the fake clock one second at a time, letting the page's answers (microtasks) run between ticks. */
async function seconds(t: TestContext, n: number): Promise<void> {
  for (let i = 0; i < n; i++) {
    t.mock.timers.tick(1000);
    await Promise.resolve();
  }
}

test("a page that never answers ends the run once, just after --hang-ms, with the same line as before the move", async (t) => {
  const { wd, lines, exits } = harness(t);
  const w = silentWindow();
  wd.watch(w);
  // t=1 s: the question is sent. Through t=6 s it has waited 5000 ms, not more: no verdict.
  await seconds(t, 6);
  assert.equal(w.asked, 1, "one question, never answered");
  assert.deepEqual(lines, [], "no verdict at exactly hangMs");
  assert.equal(wd.isEnding(), false);
  // t=7 s: 6000 ms > 5000 ms.
  await seconds(t, 1);
  assert.deepEqual(lines, [hungLine("measure", HANG_MS)]);
  assert.equal(wd.isEnding(), true);
  // The exit runs out of the failing callback, once, and nothing follows it.
  await seconds(t, 30);
  assert.equal(exits(), 1);
  assert.equal(lines.length, 1);
  assert.equal(w.asked, 1);
});

test("a page that answers is asked every second and never ends the run", async (t) => {
  const { wd, lines, exits } = harness(t);
  const w = {
    asked: 0,
    isDestroyed: () => false,
    webContents: {
      executeJavaScript: (_code: string) => {
        w.asked += 1;
        return Promise.resolve(0);
      },
    },
  };
  wd.watch(w);
  await seconds(t, 60);
  assert.equal(w.asked, 60);
  assert.deepEqual(lines, []);
  assert.equal(exits(), 0);
});

test("a late tick (main stalled for more than two ticks) restarts the wait and does not count toward the hang", async (t) => {
  const { wd, lines } = harness(t);
  const w = silentWindow();
  wd.watch(w);
  // Asked at t=1 s; by t=5 s it has waited 4000 ms.
  await seconds(t, 5);
  assert.deepEqual(lines, []);
  // Main stalls 3 s: the fake clock fires the overdue ticks together at t=8 s, the first of them
  // 3000 ms after the last (> 2 ticks), so it is late. Counted from t=1 s the page would be at
  // 7000 ms > hangMs; the late tick restarts the wait at t=8 s instead.
  t.mock.timers.tick(3000);
  await Promise.resolve();
  assert.deepEqual(lines, [], "main's own stall is not blamed on the page");
  // Counted from t=8 s: 5000 ms at t=13 s is not yet more than hangMs ...
  await seconds(t, 5);
  assert.deepEqual(lines, [], "the wait restarted at the late tick");
  // ... and t=14 s is.
  await seconds(t, 1);
  assert.deepEqual(lines, [hungLine("measure", HANG_MS)]);
  assert.equal(w.asked, 1, "the late tick sends no second question");
});

test("only the first end counts: a second end, or an end after markEnding, is a no-op", async (t) => {
  const { wd, lines, exits } = harness(t);
  wd.end("the first failure");
  assert.equal(exits(), 0, "the exit is deferred out of the failing callback (setImmediate), never called inside end");
  wd.end("the second failure");
  await seconds(t, 1);
  assert.deepEqual(lines, ["apeGmshViewer: measure failed: the first failure\n"]);
  assert.equal(exits(), 1);

  const marked = harness(t);
  marked.wd.markEnding();
  assert.equal(marked.wd.isEnding(), true);
  marked.wd.end("a late event");
  await seconds(t, 1);
  assert.deepEqual(marked.lines, []);
  assert.equal(marked.exits(), 0);
});

test("a capture writes the failure line, with where it stopped, to <out>.error.txt", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "agv-watchdog-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const out = join(dir, "still.png");
  const { wd, lines, abandoned, exits } = harness(t, { mode: "capture", out, whereStopped: () => "at still 3 of 7" });
  wd.end("boom");
  const line = "apeGmshViewer: capture failed: boom; at still 3 of 7\n";
  assert.equal(readFileSync(`${out}.error.txt`, "utf8"), line);
  assert.deepEqual(lines, [line]);
  assert.deepEqual(abandoned, [], "only a render abandons its --out");
  await seconds(t, 1);
  assert.equal(exits(), 1);
});

test("a render leaves its --out to abandonRender; a capture whose --out cannot be written still ends once", async (t) => {
  // A render's --out is a folder that abandonRender answers for; the watchdog writes no `<out>.error.txt` beside it.
  // The relative --out resolves against a temporary cwd, so a stray write lands there and nowhere in the repository.
  const cwd = mkdtempSync(join(tmpdir(), "agv-watchdog-cwd-"));
  const home = process.cwd();
  process.chdir(cwd);
  t.after(() => {
    process.chdir(home);
    rmSync(cwd, { recursive: true, force: true });
  });
  const render = harness(t, { mode: "render", out: "rendered", whereStopped: () => "shot 'a' in progress" });
  render.wd.end("the page failed: x");
  assert.deepEqual(render.abandoned, ["the page failed: x; shot 'a' in progress"]);
  assert.deepEqual(render.lines, ["apeGmshViewer: render failed: the page failed: x; shot 'a' in progress\n"]);
  assert.deepEqual(readdirSync(cwd), [], "a render writes no <out>.error.txt (only a capture does)");

  const dir = mkdtempSync(join(tmpdir(), "agv-watchdog-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const capture = harness(t, { mode: "capture", out: join(dir, "missing", "still.png") });
  capture.wd.end("boom");
  assert.equal(capture.lines.length, 2);
  assert.equal(capture.lines[0], "apeGmshViewer: capture failed: boom\n");
  assert.match(capture.lines[1] ?? "", /^apeGmshViewer: capture: the failure could not be recorded in --out: /);
  await seconds(t, 1);
  assert.equal(render.exits(), 1);
  assert.equal(capture.exits(), 1);
});

test("a destroyed window stops being asked, and its unanswered question never ends the run", async (t) => {
  const { wd, lines, exits } = harness(t);
  let destroyed = false;
  const w = Object.assign(silentWindow(), { isDestroyed: () => destroyed });
  wd.watch(w);
  // A page that answers is asked every second while its window lives (VR5-u4: a silent page is never
  // asked twice anyway, so only an answering one shows that a gone window is not asked again).
  const answering = {
    asked: 0,
    isDestroyed: () => destroyed,
    webContents: {
      executeJavaScript: (_code: string) => {
        answering.asked += 1;
        return Promise.resolve(0);
      },
    },
  };
  wd.watch(answering);
  // Asked at t=1 s; the window is gone at t=3 s, well before the 5000 ms wait runs out at t=7 s.
  await seconds(t, 3);
  assert.equal(w.asked, 1);
  assert.equal(answering.asked, 3);
  destroyed = true;
  await seconds(t, 30);
  assert.deepEqual(lines, [], "a gone window's question is not a hung page");
  assert.equal(wd.isEnding(), false);
  assert.equal(exits(), 0);
  assert.equal(answering.asked, 3, "a gone window is never asked again");
});

test("a tick exactly two ticks after the last is on time and counts toward the hang; one a millisecond later is late", async (t) => {
  // On time: asked at t=1 s, 4000 ms waited by t=5 s; main's next tick comes 2000 ms later (t=7 s), which is
  // not more than two ticks, so it judges the wait: 6000 ms > hangMs.
  const onTime = harness(t);
  onTime.wd.watch(silentWindow());
  await seconds(t, 5);
  t.mock.timers.tick(2000);
  await Promise.resolve();
  assert.deepEqual(onTime.lines, [hungLine("measure", HANG_MS)], "a 2000 ms gap is not late (> 2 * TICK_MS, not >=)");

  // Late: the same, 2001 ms later. The late tick restarts the wait (from t=12.001 s), so no verdict yet.
  const late = harness(t);
  late.wd.watch(silentWindow());
  await seconds(t, 5);
  t.mock.timers.tick(2001);
  await Promise.resolve();
  assert.deepEqual(late.lines, [], "a 2001 ms gap is late: the wait restarts");
});

/** A fake Electron `app` that records its listeners, and a window as `browser-window-created` hands one over. */
function fakeApp() {
  const on = new Map<string, ((...args: unknown[]) => void)[]>();
  const app = {
    on: (event: string, fn: (...args: unknown[]) => void) => {
      on.set(event, [...(on.get(event) ?? []), fn]);
      return app;
    },
  };
  const emit = (event: string, ...args: unknown[]) => {
    for (const fn of on.get(event) ?? []) fn(...args);
  };
  return { app: app as unknown as App, on, emit };
}

function createdWindow() {
  const events = new Map<string, () => void>();
  return Object.assign(silentWindow(), { on: (event: string, fn: () => void) => void events.set(event, fn), events });
}

/** Arm a watchdog on the test process, and take its two process listeners off again when the test ends. */
function armed(t: TestContext, wd: ReturnType<typeof createWatchdog>, app: App) {
  const before = { uncaught: process.listeners("uncaughtException"), rejection: process.listeners("unhandledRejection") };
  armWatchdog(wd, app);
  const uncaught = process.listeners("uncaughtException").filter((l) => !before.uncaught.includes(l));
  const rejection = process.listeners("unhandledRejection").filter((l) => !before.rejection.includes(l));
  t.after(() => {
    for (const l of uncaught) process.removeListener("uncaughtException", l);
    for (const l of rejection) process.removeListener("unhandledRejection", l);
  });
  return { uncaught, rejection };
}

test("armWatchdog: every window created is watched, and its unresponsive ends the run", async (t) => {
  const { wd, lines, exits } = harness(t);
  const fake = fakeApp();
  armed(t, wd, fake.app);
  assert.deepEqual([...fake.on.keys()].sort(), ["browser-window-created", "render-process-gone"]);

  const w = createdWindow();
  fake.emit("browser-window-created", {}, w);
  assert.deepEqual([...w.events.keys()], ["unresponsive"]);
  // `watch` arms on creation: the page is asked at the first tick, and its silence ends the run after hangMs.
  await seconds(t, 1);
  assert.equal(w.asked, 1, "a created window is asked main's question");
  await seconds(t, 6);
  assert.deepEqual(lines, [hungLine("measure", HANG_MS)]);
  await seconds(t, 1);
  assert.equal(exits(), 1);

  const again = harness(t);
  const second = fakeApp();
  armed(t, again.wd, second.app);
  const v = createdWindow();
  second.emit("browser-window-created", {}, v);
  v.events.get("unresponsive")?.();
  assert.deepEqual(again.lines, ["apeGmshViewer: measure failed: the renderer stopped responding (Electron's unresponsive)\n"]);
});

test("armWatchdog: a gone renderer, an uncaught error and an unhandled rejection each end the run", (t) => {
  const gone = harness(t);
  const app = fakeApp();
  armed(t, gone.wd, app.app);
  app.emit("render-process-gone", {}, {}, { reason: "crashed", exitCode: 3 });
  assert.deepEqual(gone.lines, ["apeGmshViewer: measure failed: the renderer process is gone (crashed, exit code 3)\n"]);

  // The process listeners are called directly: emitting the events would reach the test runner's own.
  const err = new Error("kaput");
  const uncaught = harness(t);
  const u = armed(t, uncaught.wd, fakeApp().app);
  assert.equal(u.uncaught.length, 1);
  assert.equal(u.rejection.length, 1);
  u.uncaught[0]!(err, "uncaughtException");
  assert.deepEqual(uncaught.lines, [`apeGmshViewer: measure failed: an uncaught error in the main process: ${errText(err)}\n`]);

  const rejected = harness(t);
  const r = armed(t, rejected.wd, fakeApp().app);
  r.rejection[0]!("no reason", Promise.resolve());
  assert.deepEqual(rejected.lines, ["apeGmshViewer: measure failed: an unhandled rejection in the main process: no reason\n"]);
});

// main.ts's own wiring, which no unit reaches: it is loaded in a child process (it reads its mode
// from argv) with `electron` resolved to test/main/electronStub.ts, as the door drivers do. The
// child is plain JavaScript run with `node -e`, so this slice adds no driver file.
const STUB = new URL("./electronStub.ts", import.meta.url).href;
const MAIN = new URL("../../src/main/main.ts", import.meta.url).href;
const CHILD = `
import { registerHooks } from "node:module";
import { existsSync } from "node:fs";
const { AGV_STUB: STUB, AGV_MAIN: MAIN, AGV_CASE: which, AGV_OUT: out, AGV_HANG_S: hangS } = process.env;
registerHooks({ resolve: (s, c, next) => (s === "electron" ? { url: STUB, shortCircuit: true } : next(s, c)) });
const stub = await import(STUB);
const seq = [];
const failed = [];
const write = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk, ...rest) => {
  if (String(chunk).startsWith("apeGmshViewer: ")) failed.push(String(chunk));
  return write(chunk, ...rest);
};
stub.app.exit = (code) => void seq.push("exit " + code);
const count = () => ({ uncaught: process.listenerCount("uncaughtException"), rejection: process.listenerCount("unhandledRejection") });
const before = count();
await import(MAIN);
const after = count();
const report = { events: [...stub.appEvents.keys()].sort(), listeners: { uncaught: after.uncaught - before.uncaught, rejection: after.rejection - before.rejection } };
if (which === "hang") {
  const { mock } = await import("node:test");
  // setImmediate stays real: the exit it defers must not run inside the tick that ends the run.
  mock.timers.enable({ apis: ["setInterval", "Date"], now: 0 });
  stub.BrowserWindow.getAllWindows = () => ["a", "b"].map((name) => ({ destroy: () => void seq.push("destroy " + name) }));
  const w = { isDestroyed: () => false, on: () => undefined, webContents: { executeJavaScript: () => new Promise(() => undefined) } };
  for (const fn of stub.appEvents.get("browser-window-created") ?? []) fn({}, w);
  const second = async () => { mock.timers.tick(1000); await Promise.resolve(); };
  // Asked at t=1 s: at t=1+hang s it has waited exactly --hang-ms, one second later more.
  for (let s = 0; s < Number(hangS) + 1; s++) await second();
  report.atHang = [...failed];
  await second();
  report.pastHang = [...failed];
  report.exitInsideEnd = [...seq];
  await new Promise((r) => setImmediate(r));
  report.exited = [...seq];
}
if (which === "ending") {
  const img = { toBitmap: () => Buffer.from([1]), getSize: () => ({ width: 1, height: 1 }), isEmpty: () => false, toPNG: () => Buffer.from([137, 80, 78, 71]) };
  stub.BrowserWindow.fromWebContents = () => ({ webContents: { capturePage: async () => img } });
  await stub.handlers.get("app:fail")({}, "boom");
  report.failed = [...failed];
  try {
    report.still = await stub.handlers.get("capture:still")({ sender: {} });
  } catch (err) {
    report.refused = err instanceof Error ? err.message : String(err);
  }
  report.written = existsSync(out);
  report.errorTxt = existsSync(out + ".error.txt");
}
if (which === "agentExit") {
  // describe's render:done ends the run through agentExit, whose markEnding is main.ts's watchdog's:
  // a failure that arrives after it must change nothing (no line, no exit 1).
  await stub.handlers.get("render:done")({}, { describe: {} });
  report.ending = [...seq];
  await stub.handlers.get("app:fail")({}, "late");
  await new Promise((r) => setImmediate(r));
  report.failed = [...failed];
  report.exited = [...seq];
}
process.stdout.write("WATCHDOG_MAIN " + JSON.stringify(report) + "\\n");
process.exit(0);
`;

interface MainReport {
  events: string[];
  listeners: { uncaught: number; rejection: number };
  atHang?: string[];
  pastHang?: string[];
  exitInsideEnd?: string[];
  ending?: string[];
  exited?: string[];
  failed?: string[];
  still?: unknown;
  refused?: string;
  written?: boolean;
  errorTxt?: boolean;
}

/** Run main.ts in a child for one case; a "hang" case ticks until `hangS` seconds of waiting have passed, and one more. */
function runMain(t: TestContext, which: "view" | "hang" | "ending" | "agentExit", args: (dir: string) => string[], hangS = 60): { report: MainReport; dir: string } {
  const dir = mkdtempSync(join(tmpdir(), "agv-watchdog-main-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  // A child of `node --test` must not report to the runner (it imports node:test for its fake clock).
  const env: NodeJS.ProcessEnv = { ...process.env, AGV_STUB: STUB, AGV_MAIN: MAIN, AGV_CASE: which, AGV_OUT: join(dir, "still.png"), AGV_HANG_S: String(hangS) };
  delete env["NODE_TEST_CONTEXT"];
  const r = spawnSync(process.execPath, ["--input-type=module", "-e", CHILD, "--", ...args(dir)], { cwd: dir, env, encoding: "utf8", timeout: 60_000 });
  const line = (r.stdout ?? "").split(/\r?\n/).find((l) => l.startsWith("WATCHDOG_MAIN "));
  assert.ok(line, `main.ts's child printed no answer (status ${r.status}):\n${r.stdout}\n${r.stderr}`);
  return { report: JSON.parse(line.slice("WATCHDOG_MAIN ".length)) as MainReport, dir };
}

test("main.ts arms no watchdog in view mode", (t) => {
  const { report } = runMain(t, "view", () => []);
  assert.ok(!report.events.includes("render-process-gone"), `view mode armed the watchdog: ${report.events.join(", ")}`);
  assert.ok(!report.events.includes("browser-window-created"));
  assert.deepEqual(report.listeners, { uncaught: 0, rejection: 0 });
});

test("main.ts, headless: the watchdog is armed, --hang-ms defaults to 60000, and the windows are destroyed before exit 1, out of end", (t) => {
  const { report } = runMain(t, "hang", (dir) => ["--mode=measure", `--file=${join(dir, "m.h5")}`, `--out=${join(dir, "m.json")}`]);
  assert.ok(report.events.includes("render-process-gone") && report.events.includes("browser-window-created"), `headless main.ts did not arm the watchdog: ${report.events.join(", ")}`);
  assert.deepEqual(report.listeners, { uncaught: 1, rejection: 1 });
  // Asked at t=1 s: 60000 ms waited at t=61 s is not more than the default; t=62 s is.
  assert.deepEqual(report.atHang, [], "no verdict before the default --hang-ms runs out");
  assert.deepEqual(report.pastHang, [hungLine("measure", 60000)]);
  assert.deepEqual(report.exitInsideEnd, [], "main.ts's exit runs out of the failing callback");
  assert.deepEqual(report.exited, ["destroy a", "destroy b", "exit 1"], "every window destroyed, then exit 1");
});

test("main.ts, headless: --hang-ms=<n> is the wait the watchdog gives a page, not the default", (t) => {
  // VR5-u4 (#3350): main.ts reads the flag, so a page silent for 5000 ms ends the run at t=7 s, far before 60000.
  const { report } = runMain(t, "hang", (dir) => ["--mode=measure", `--file=${join(dir, "m.h5")}`, `--out=${join(dir, "m.json")}`, "--hang-ms=5000"], 5);
  assert.deepEqual(report.atHang, [], "no verdict at exactly --hang-ms");
  assert.deepEqual(report.pastHang, [hungLine("measure", 5000)], "the hang is reported at --hang-ms=5000");
});

test("main.ts, headless: once the run is ending, a capture's still is refused and only <out>.error.txt is written", (t) => {
  const { report } = runMain(t, "ending", (dir) => ["--mode=capture", `--file=${join(dir, "m.h5")}`, `--out=${join(dir, "still.png")}`]);
  // VR5-u4 (#3350): capture is headless too, so main.ts arms the watchdog there, not only in measure.
  assert.ok(report.events.includes("render-process-gone") && report.events.includes("browser-window-created"), `capture did not arm the watchdog: ${report.events.join(", ")}`);
  assert.deepEqual(report.listeners, { uncaught: 1, rejection: 1 });
  assert.deepEqual(report.failed, ["apeGmshViewer: capture failed: the page failed: boom; no still had been written\n"]);
  assert.equal(report.still, undefined, `a still was captured after the run ended: ${JSON.stringify(report.still)}`);
  assert.match(report.refused ?? "", /^capture: the run is ending; .*still\.png is not written$/);
  assert.equal(report.written, false, "no still beside the failure");
  assert.equal(report.errorTxt, true);
});

test("main.ts, headless: an agent mode's exit marks the run as ending through the watchdog, so a late failure changes nothing", (t) => {
  // VR5-u4 (#3350): render.ts's agentExit calls the markEnding main.ts hands it; it must be the watchdog's own.
  // --out is the child's own (empty) temporary folder: render:done writes describe.json into it.
  const { report } = runMain(t, "agentExit", (dir) => ["--mode=describe", `--file=${join(dir, "m.h5")}`, `--out=${dir}`]);
  assert.deepEqual(report.ending, ["exit 0"], "describe's render:done exits 0");
  assert.deepEqual(report.failed, [], "a failure after the agent's exit writes no line");
  assert.deepEqual(report.exited, ["exit 0"], "and no exit 1 follows the exit 0");
});
