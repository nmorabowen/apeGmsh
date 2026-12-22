// #3457: a tool tile follows the results file when a run rewrites it, with the same node kept.
//
// The whole path, in one process: a results file rewritten in a temp folder, main's `SetWatcher`, the real `Effects`
// and store, the model window's links (`mountToolLinks`) over a real MessageChannel, the tool window's page
// (src/tools/window.ts) with a Node history and a Step readout tile, `tool:request`'s guard, `ToolBroker` and
// `ResultsHost`. The oracle is the file: the recorded displacement read raw with h5wasm, against the axis labels the
// history's canvas is drawn with (`fmt`) and the step's range line.
//
// Planted bugs, each red (each reverted before the push):
//   history.ts, step.ts: the reading out of the tile's key ........ "rewritten", "before its re-read", "in flight", "hidden" (history.ts: "fewer steps" too)
//   toolBroker.ts: the reading out of the in-flight key ........... "in flight"
//   reduce.ts: `contour.reads` set back to 0 with the model ....... "hidden"
//   state/tools.ts: a constant reading (the bug as it was) ........ as history.ts
//   state/tools.ts: the step in the reading ....................... "ask nothing again"

import assert from "node:assert/strict";
import { copyFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { test, type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { MessageChannel } from "node:worker_threads";
import * as h5wasm from "h5wasm/node";
import { guarded, REQUEST_GUARDS } from "../../src/main/ipc.ts";
import { ToolBroker } from "../../src/main/toolBroker.ts";
import { SetWatcher } from "../../src/main/watch.ts";
import { mountToolLinks } from "../../src/renderer/tools.ts";
import type { ToolAnswer, ToolRequest } from "../../src/tools/contract.ts";
import { fmt } from "../../src/ui/chart.ts";
import { opened, until, withThemeTarget } from "../contour/harness.ts";
import { tempDir } from "../tmpdir.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const MODEL = fixture("ladruno_hinges2d.h5");
const RESULTS = fixture("ladruno_hinges2d.ladruno");
const DISP = "MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT";
await h5wasm.ready;

function editing<T>(path: string, mode: "r" | "a", body: (f: h5wasm.File) => T): T {
  const f = new h5wasm.File(path, mode);
  try {
    return body(f);
  } finally {
    f.close();
  }
}

/** The fixture as another run would leave it: every displacement times `scale`, `steps` recorded steps, node `from` recorded as `to`. */
function rerun(o: { scale?: number; steps?: number; renumber?: [from: number, to: number] }): string {
  const path = join(tempDir("agv-3457-"), "rerun.ladruno");
  copyFileSync(RESULTS, path);
  editing(path, "a", (f) => {
    const d = f.get(`${DISP}/DATA`) as h5wasm.Dataset;
    const [T, N, C] = d.shape as [number, number, number];
    d.write_slice([[0, T], [0, N], [0, C]], Float64Array.from(d.value as Float64Array, (v) => v * (o.scale ?? 1)));
    if (o.renumber) {
      const ids = f.get(`${DISP}/ID`) as h5wasm.Dataset;
      ids.write_slice([[0, N], [0, 1]], Int32Array.from(ids.value as Int32Array, (id) => (id === o.renumber![0] ? o.renumber![1] : id)));
    }
    if (o.steps !== undefined) {
      const walk = (g: h5wasm.Group) => {
        for (const k of g.keys()) {
          const x = g.get(k);
          if (x instanceof h5wasm.Group) walk(x);
          else if (x instanceof h5wasm.Dataset && ["DATA", "STEP", "TIME"].includes(k) && x.shape![0] === T) x.resize([o.steps!, ...x.shape!.slice(1)]);
        }
      };
      walk(f.get("MODEL_STAGE[1]/RESULTS") as h5wasm.Group);
    }
  });
  return path;
}

/** Ux as the file records it: its nodes, and each node's column. */
const recorded = (path: string) =>
  editing(path, "r", (f) => {
    const d = f.get(`${DISP}/DATA`) as h5wasm.Dataset;
    const [T, N, C] = d.shape as [number, number, number];
    const v = d.value as Float64Array;
    const ids = Array.from((f.get(`${DISP}/ID`) as h5wasm.Dataset).value as Int32Array);
    return { ids, column: (node: number) => Array.from({ length: T }, (_, t) => v[(t * N + ids.indexOf(node)) * C]!), row: (t: number) => Array.from({ length: N }, (_, j) => v[(t * N + j) * C]!) };
  });

const first = recorded(RESULTS);
/** The node charted: one that moves. */
const NODE = first.ids.find((n) => first.column(n).some((v) => v !== 0))!;
/** What the history draws of `path`: the y range, always spanning zero, and the last step. */
const curveOf = (path: string) => {
  const ys = recorded(path).column(NODE);
  return `${fmt(Math.max(0, ...ys))} ${fmt(Math.min(0, ...ys))} ${ys.length}`;
};
const rangeOf = (path: string, step: number) => {
  const r = recorded(path).row(step);
  return `At step ${step + 1}: DISPLACEMENT/Ux from ${fmt(Math.min(...r))} to ${fmt(Math.max(...r))} over ${r.length} nodes`;
};

// ---- a fake DOM: what the tool page, its two tiles and the chart touch ----

class El {
  children: El[] = [];
  parentElement: El | null = null;
  className = "";
  title = "";
  hidden = false;
  disabled = false;
  value = "";
  selectedIndex = 0;
  clientWidth = 520;
  clientHeight = 300;
  width = 0;
  height = 0;
  isConnected = true;
  readonly style: Record<string, string> = {};
  readonly dataset: Record<string, string> = {};
  readonly labels: string[] = [];
  private text = "";
  readonly ownerDocument: unknown;
  constructor(doc: unknown) {
    this.ownerDocument = doc;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(t: string) {
    this.text = t;
    this.children = [];
  }
  get options(): El[] {
    return this.children;
  }
  append(...xs: El[]): void {
    for (const x of xs) x.parentElement = this;
    this.children.push(...xs);
  }
  replaceChildren(...xs: El[]): void {
    this.children = [];
    this.append(...xs);
  }
  remove(): void {}
  addEventListener(): void {}
  setAttribute(): void {}
  find(cls: string): El | undefined {
    for (const c of this.children) {
      const at = c.className === cls ? c : c.find(cls);
      if (at) return at;
    }
    return undefined;
  }
  querySelectorAll(): El[] {
    return [];
  }
  /** The canvas: a context that keeps the labels drawn. */
  getContext() {
    this.labels.length = 0;
    const nothing = () => undefined;
    return new Proxy({}, { get: (_t, k) => (k === "fillText" ? (t: string) => void this.labels.push(t) : nothing), set: () => true });
  }
}

let page = 0;

/** The model, the results `dir/r.ladruno` and a tool window with both tiles, on step 5 of the results with `NODE` picked. */
async function setup(t: TestContext) {
  const dir = tempDir("agv-3457-");
  const model = join(dir, "m.h5"), results = join(dir, "r.ladruno");
  copyFileSync(MODEL, model);
  copyFileSync(RESULTS, results);
  const h = withThemeTarget(await opened(model, results));
  const pick = () => {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 5 } });
    h.store.dispatch({ type: "selectNodes", tags: [NODE], mode: "replace" });
  };
  pick();

  // Main: the request's guard, the broker and the read of main.ts.
  const answered: { q: ToolRequest; release(): void }[] = [];
  const gate = { held: false };
  const broker = new ToolBroker(async (path, q) => {
    const a = q.kind === "nodeHistory" ? h.host.readNodeHistory({ path, stage: q.stage, node: q.node, component: q.component }) : h.host.stepRange({ path, stage: q.stage, step: q.step, component: q.component });
    const answer = (a.ok ? { kind: q.kind, ...a } : { ok: false, error: a.error }) as ToolAnswer;
    // Held: the loader has read the file, and its answer has not arrived.
    await new Promise<void>((release) => {
      answered.push({ q, release });
      if (!gate.held) release();
    });
    return answer;
  });
  const sender = {};
  const ask = guarded("tool:request", REQUEST_GUARDS["tool:request"], (_e, q, seq, tile) => broker.request(sender, results, q as ToolRequest, seq as number, tile as number));

  // The tool window's page, over fakes of the DOM.
  const visibility: (() => void)[] = [];
  const listeners: ((ev: unknown) => void)[] = [];
  const doc: Record<string, unknown> = {
    visibilityState: "visible",
    createElement: () => new El(doc),
    getElementById: () => root,
    documentElement: { style: { setProperty: () => undefined } },
    addEventListener: (_: string, fn: () => void) => void visibility.push(fn),
  };
  const root = new El(doc);
  const draws = new Map<El, () => void>();
  Object.assign(globalThis, {
    document: doc,
    window: { toolHost: { ready: () => undefined, request: async (...a: unknown[]) => ask({} as never, ...structuredClone(a)) }, addEventListener: (_: string, fn: (ev: unknown) => void) => void listeners.push(fn) },
    addEventListener: () => undefined,
    requestAnimationFrame: (fn: () => void) => void setTimeout(fn, 0),
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    ResizeObserver: class {
      private readonly draw: () => void;
      constructor(draw: () => void) {
        this.draw = draw;
      }
      observe(el: El) { draws.set(el, this.draw); }
      disconnect() {}
    },
  });
  await import(`../../src/tools/window.ts?reread=${++page}`);
  const { port1, port2 } = new MessageChannel();
  const links: ((ev: unknown) => void)[] = [];
  const win = { addEventListener: (_: string, fn: (ev: unknown) => void) => void links.push(fn), removeEventListener: () => undefined };
  const off = mountToolLinks(h.store, {}, win as unknown as Window);
  listeners[0]!({ data: { toolPort: { window: "w1", tool: "history" } }, ports: [port2] });
  links[0]!({ data: { toolPort: { window: "w1", tool: "history" } }, ports: [port1], source: win });
  h.store.dispatch({ type: "openTool", tool: "step" });

  const watcher = new SetWatcher(results, { changed: (p) => h.store.dispatch({ type: "fileChanged", path: p }), reopened: () => assert.fail("the set did not change"), error: (m) => assert.fail(m) }, { stableMs: 40, pollMs: 10 }).start();
  t.after(() => {
    watcher.close();
    off();
    port2.close();
    h.effects.dispose();
    h.host.close();
  });

  const note = () => root.find("tool-history-note")!.textContent;
  /** The labels of the curve on screen, or null with none drawn. */
  const curve = () => {
    const canvas = root.find("tool-history-plot")!.children[0];
    if (!canvas) return null;
    draws.get(canvas)!();
    const [hi, lo, , last] = canvas.labels;
    return `${hi} ${lo} ${last}`;
  };
  const range = () => root.find("tool-range")!.textContent;
  const s = {
    ...h, note, curve, range, pick, model, results, answered, gate,
    reading: () => h.store.get().contour.reads,
    step: () => root.find("tool-step")!.textContent,
    /** A run writes `path` over the file on disk, once main holds no handle on it. */
    async write(path: string, over = results) {
      await until(() => !h.host.isOpen(), "the idle handle to close");
      copyFileSync(path, over);
    },
    see(state: "visible" | "hidden") {
      doc["visibilityState"] = state;
      visibility.forEach((f) => f());
    },
    /** Both tiles show `path`, at step `step`. */
    shows: (path: string, step = 5) => until(() => curve() === curveOf(path) && note().startsWith(`Node ${NODE}, `) && range() === rangeOf(path, step), `the tiles to show ${basename(path)} at step ${step + 1}`),
    /** Long enough for anything on its way to arrive. */
    settle: () => new Promise((r) => setTimeout(r, 120)),
  };
  await s.shows(RESULTS);
  assert.equal(answered.length, 2, "the history and the range, once each");
  return s;
}

test("the theme and playback ask nothing again; a step asks its range, never the history", async (t) => {
  const s = await setup(t);
  s.store.dispatch({ type: "setTheme", theme: "light" });
  s.store.dispatch({ type: "setPlaying", on: true });
  s.store.dispatch({ type: "setPlaying", on: false });
  await s.settle();
  assert.equal(s.answered.length, 2, "ask nothing again");
  for (const step of [6, 7]) {
    s.store.dispatch({ type: "setResultStep", step });
    await s.shows(RESULTS, step);
  }
  assert.deepEqual(s.answered.map((a) => a.q.kind), ["nodeHistory", "stepRange", "stepRange", "stepRange"], "a step reads its range, never the history");
});

test("the file is rewritten: both tiles read it again with the same node and step kept", async (t) => {
  const s = await setup(t);
  const next = rerun({ scale: 3 });
  assert.notEqual(curveOf(next), curveOf(RESULTS));
  await s.write(next);
  await until(() => s.reading() === 2, "the re-read");
  await s.shows(next);
  await s.settle();
  assert.equal(s.answered.length, 4, "one more read each");
});

test("asked of a changed file before its re-read, a tile says so, and then reads it", async (t) => {
  const s = await setup(t);
  // Main has not read the new file's index yet.
  const open = s.host.open.bind(s.host);
  let release = () => undefined as void;
  s.host.open = (path) => new Promise<void>((r) => (release = r)).then(() => open(path));
  const next = rerun({ scale: 3 });
  await s.write(next);
  s.store.dispatch({ type: "setResultStep", step: 8 });
  await until(() => /changed on disk since it was indexed/.test(s.range()), "main's refusal");
  assert.equal(s.reading(), 1);
  release();
  await s.shows(next, 8);
});

test("the file is rewritten with a tile's request in flight: the older answer loses", async (t) => {
  for (const olderFirst of [true, false]) {
    const s = await setup(t);
    const [a, b] = first.ids.filter((n) => n !== NODE);
    s.gate.held = true;
    s.store.dispatch({ type: "selectNodes", tags: [a ?? b!], mode: "replace" });
    s.store.dispatch({ type: "setResultStep", step: 8 });
    await until(() => s.answered.length === 4, "both requests read");
    s.store.dispatch({ type: "selectNodes", tags: [NODE], mode: "replace" });
    await until(() => s.answered.length === 5, "the node's request read");
    const next = rerun({ scale: 3 });
    await s.write(next);
    await until(() => s.reading() === 2, "the re-read");
    await until(() => s.answered.length === 7, "both tiles to ask again");
    const older = s.answered.slice(2, 5), newer = s.answered.slice(5);
    for (const r of olderFirst ? [...older, ...newer] : [...newer, ...older]) {
      r.release();
      await s.settle();
      assert.ok(!(s.note().startsWith(`Node ${NODE}, `) && s.curve() === curveOf(RESULTS)), "the old curve is never said to be the node's again");
    }
    await s.shows(next, 8);
  }
});

test("the re-read fails: no tile keeps the old values; the repaired file is read again", async (t) => {
  const s = await setup(t);
  const broken = join(tempDir("agv-3457-"), "broken.ladruno");
  writeFileSync(broken, "not an HDF5 file");
  await s.write(broken);
  await until(() => s.store.get().artifacts.results?.status === "failed", "the failed re-read");
  await until(() => s.curve() === null && s.range() === "", "the old values to leave");
  assert.equal(s.note(), "No results stage shown in the model window.");
  const next = rerun({ scale: 3 });
  await s.write(next);
  await until(() => s.reading() === 2, "the re-read");
  s.pick();
  await s.shows(next);
});

test("the file is rewritten with fewer steps, then without the node", async (t) => {
  const s = await setup(t);
  s.store.dispatch({ type: "setResultStep", step: 15 });
  await s.shows(RESULTS, 15);
  const short = rerun({ steps: 12 });
  await s.write(short);
  await until(() => s.reading() === 2, "the re-read");
  await s.shows(short, 11);
  assert.equal(s.step(), "Step 12 of 12");
  const other = rerun({ renumber: [NODE, 987] });
  await s.write(other);
  await until(() => s.reading() === 3, "the re-read");
  await until(() => s.curve() === null, "the old curve to leave");
  assert.match(s.note(), new RegExp(`\\b${NODE}\\b`));
  assert.doesNotMatch(s.note(), /steps/, `the reason, not a curve: ${s.note()}`);
});

test("the results closed and opened again, or the model lost and read again, while the window is hidden: shown, it reads the file", async (t) => {
  const s = await setup(t);
  s.see("hidden");
  const next = rerun({ scale: 3 });
  s.store.dispatch({ type: "fileClosed", artifact: "results" });
  await s.write(next);
  await s.settle(); // the watcher reports the change while nothing is open
  assert.ok(await s.effects.openResults(s.results));
  s.pick();
  await s.settle();
  assert.equal(s.answered.length, 2, "a hidden tile asks nothing");
  s.see("visible");
  await s.shows(next);

  // The model lost takes the results' reading count with it unless it is kept: read as often as before, the count would name the old reading.
  let scale = 5;
  for (const lost of [{ type: "fileClosed", artifact: "model" }, { type: "fileFailed", artifact: "model", path: s.model, error: "half written" }] as const) {
    s.see("hidden");
    const reads = s.reading();
    s.store.dispatch(lost);
    s.store.dispatch({ type: "fileClosed", artifact: "results" });
    const last = rerun({ scale: scale++ });
    await s.write(last);
    await s.settle();
    for (let i = 0; i < reads; i++) assert.ok(await s.effects.openResults(s.results));
    assert.ok(await s.effects.open(s.model));
    s.pick();
    s.see("visible");
    await s.shows(last);
  }
});
