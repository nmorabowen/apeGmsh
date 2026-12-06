// The headless watchdog (src/main/watchdog.ts, VR4-h #3253) on fake timers and
// a fake window: a page that never answers ends the run once, after --hang-ms,
// with the line main.ts wrote before the move (origin/main 6252160bb); a late
// tick (main itself stalled) restarts the wait instead of counting toward it;
// only the first `end` counts; and a capture writes `<out>.error.txt`.

import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { createWatchdog, type WatchedWindow, type WatchdogHost } from "../../src/main/watchdog.ts";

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
  const render = harness(t, { mode: "render", out: "unused", whereStopped: () => "shot 'a' in progress" });
  render.wd.end("the page failed: x");
  assert.deepEqual(render.abandoned, ["the page failed: x; shot 'a' in progress"]);
  assert.deepEqual(render.lines, ["apeGmshViewer: render failed: the page failed: x; shot 'a' in progress\n"]);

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
