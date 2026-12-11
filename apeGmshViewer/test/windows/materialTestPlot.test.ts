// VR5-t3 (#3318): the material tester's plots as drawn (panels/windows/materialTest.ts, through
// ui/chart.ts). materialTest.test.ts covers the form and never draws: with no ResizeObserver a
// canvas is built and left blank. Here a fake DOM gives each canvas a width, a recording 2-D
// context and a ResizeObserver the test fires, so `xyPlot` draws as it does in the window, and
// the tests judge the strokes: where each curve's points land, in the plot's logical units.
//
// The oracle is the chart's mapping in closed form, `W = 260, H = 150` with margins
// `L = 50, R = 10, T = 10, B = 24` (ui/chart.ts), over a range that always spans zero:
//   x(v) = 50 + 200 (v - x0) / (x1 - x0),   y(v) = 10 + 116 (1 - (v - y0) / (y1 - y0)).
// Each canvas is 520 CSS pixels wide at a device pixel ratio of 1, so the context is scaled by 2
// and the logical coordinates must come back exactly.
//
// Planted mutations that turn each test red (each reverted before the push):
//   the curve is stress against strain ... swap `xs: p.strain, ys: p.stress` in `plotsEl`
//   the second plot's three curves ....... swap `p.tangent : p.energy` in `second`
//   older runs overlaid, muted ........... `others: older.map(...)` -> `others: []`, in the first xyPlot; and in the second
//   an empty series: the empty state ..... `lo === hi ? [lo - 1, hi + 1]` -> `[lo, hi]` in ui/chart.ts `spanZero`
//   a refused run draws no curve ......... `mine.filter((r) => r.status === "ready")` -> `r.status !== "running"`

import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { after, before, describe, test } from "node:test";
import { fileURLToPath } from "node:url";
import { testerEl } from "../../src/panels/windows/materialTest.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { loadModel } from "../../src/state/load.ts";
import { materialTestPointsOf } from "../../src/state/materialTestForm.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import { materialTestAxesOf, materialTestFormFor } from "../../src/state/selectors.ts";
import type { State } from "../../src/state/store.ts";
import type { BlobRef, DeclPath, MaterialTestForm } from "../../src/state/types.ts";
import type { ChartContext } from "../../src/ui/chart.ts";

// ---- a fake DOM with canvases that draw ----

/** One `stroke()`: the path as it was built, and the style it was stroked with. */
interface Stroke {
  style: unknown;
  dash: number[];
  alpha: number;
  pts: [number, number][];
}

/** A 2-D context that records each stroked path and each label. */
class Recorder implements ChartContext {
  strokes: Stroke[] = [];
  texts: string[] = [];
  transforms: number[][] = [];
  strokeStyle: unknown = "";
  fillStyle: unknown = "";
  lineWidth = 0;
  lineJoin = "";
  globalAlpha = 1;
  font = "";
  textAlign = "";
  private path: [number, number][] = [];
  private dash: number[] = [];
  setTransform(...m: number[]): void {
    this.transforms.push(m);
  }
  clearRect(): void {}
  beginPath(): void {
    this.path = [];
  }
  moveTo(x: number, y: number): void {
    this.path.push([x, y]);
  }
  lineTo(x: number, y: number): void {
    this.path.push([x, y]);
  }
  stroke(): void {
    this.strokes.push({ style: this.strokeStyle, dash: this.dash, alpha: this.globalAlpha, pts: this.path });
  }
  fill(): void {}
  arc(): void {}
  fillText(t: string): void {
    this.texts.push(t);
  }
  setLineDash(s: number[]): void {
    this.dash = [...s];
  }
}

class FakeEl {
  children: FakeEl[] = [];
  className = "";
  title = "";
  disabled = false;
  value = "";
  type = "";
  selected = false;
  spellcheck = true;
  dataset: Record<string, string> = {};
  // what a canvas needs to draw
  width = 0;
  height = 0;
  isConnected = false;
  clientWidth = 0;
  parentElement: FakeEl | null = null;
  ctx = new Recorder();
  private text = "";
  readonly tagName: string;
  constructor(tagName: string) {
    this.tagName = tagName;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(t: string) {
    this.text = t;
    this.children = [];
  }
  append(...xs: (FakeEl | string)[]): void {
    for (const x of xs) {
      if (typeof x === "string") {
        const n = new FakeEl("#text");
        n.text = x;
        this.children.push(n);
      } else {
        x.parentElement = this;
        this.children.push(x);
      }
    }
  }
  addEventListener(): void {}
  setAttribute(): void {}
  getContext(kind: string): Recorder | null {
    return this.tagName === "CANVAS" && kind === "2d" ? this.ctx : null;
  }
  has(cls: string): boolean {
    return this.className.split(" ").includes(cls);
  }
  all(pred: (e: FakeEl) => boolean): FakeEl[] {
    const out: FakeEl[] = [];
    for (const c of this.children) {
      if (pred(c)) out.push(c);
      out.push(...c.all(pred));
    }
    return out;
  }
}

/** Every ResizeObserver made, with what it observes; the test fires them (a laid-out window would). */
const observers: { fire: () => void; targets: unknown[] }[] = [];
class FakeResizeObserver {
  private readonly entry: { fire: () => void; targets: unknown[] };
  constructor(cb: () => void) {
    this.entry = { fire: cb, targets: [] };
    observers.push(this.entry);
  }
  observe(t: unknown): void {
    this.entry.targets.push(t);
  }
  disconnect(): void {
    this.entry.targets = [];
  }
}

// The fake DOM is installed for this file's suite only, and every global it replaces is put back
// as it was (its own property descriptor, or absent) when the suite ends, so a file sharing the
// process (`--test-isolation=none`) keeps its own `document` (AGENTS.md: a test restores the
// process state it touches).
const FAKES: Record<string, unknown> = {
  document: { createElement: (t: string) => new FakeEl(t.toUpperCase()) },
  ResizeObserver: FakeResizeObserver,
  window: { devicePixelRatio: 1 },
  // Each theme colour reads as its own name, so a stroke says which role drew it.
  getComputedStyle: () => ({ getPropertyValue: (name: string) => name }),
};
const saved = new Map<string, PropertyDescriptor | undefined>();
function installFakeDom(): void {
  for (const [k, v] of Object.entries(FAKES)) {
    saved.set(k, Object.getOwnPropertyDescriptor(globalThis, k));
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true, enumerable: true });
  }
}
function restoreGlobals(): void {
  for (const [k, d] of saved) {
    if (d) Object.defineProperty(globalThis, k, d);
    else delete (globalThis as Record<string, unknown>)[k];
  }
  saved.clear();
}

// ---- the model: fixtures/materials_tester.h5, as materialTest.test.ts loads it ----

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
const loaded = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(await openModel(join(fixtures, "materials_tester.h5")), new BlobStore()) });
const STEEL = "opensees/uniaxialMaterial/steel";
const [X_NAME, Y_NAME] = materialTestAxesOf(loaded.decls[STEEL]!.type);

/** `s` with one more run of STEEL, finished: ready with `strain`/`stress`/`tangent`, or refused with `error`. */
function withRun(s: State, curve: { strain: number[]; stress: number[]; tangent: number[] } | { error: string }): State {
  const next = reduce(s, { type: "materialTestRequested", decl: STEEL, protocol: { kind: "monotonic", peak: 0.002, steps: 2 } });
  const id = next.materialTest.runs[next.materialTest.runs.length - 1]!.id;
  if ("error" in curve) return reduce(next, { type: "materialTestFinished", id, build: "0123456789", curves: null, points: null, error: curve.error });
  const ref = (name: string): BlobRef => ({ id: `run${id}/${name}`, path: `materialTest/${id}/${name}`, dtype: "f64", shape: [curve.strain.length] });
  const done = reduce(next, {
    type: "materialTestFinished",
    id,
    build: "0123456789",
    curves: { strain: ref("strain"), stress: ref("stress"), tangent: ref("tangent") },
    points: materialTestPointsOf(curve.strain, curve.stress, curve.tangent),
    error: null,
  });
  assert.equal(done.materialTest.runs.find((r) => r.id === id)?.status, "ready");
  return done;
}

/** The tester of STEEL with the form open (its second plot `second`), laid out and drawn: its canvases, in order. */
function drawn(s: State, second: MaterialTestForm["second"] = "history"): { box: FakeEl; canvases: FakeEl[] } {
  const f: MaterialTestForm = { ...materialTestFormFor(STEEL), kind: "monotonic", second };
  const state = reduce(s, { type: "materialTestFormSet", form: f });
  const box = testerEl(state, STEEL, state.decls[STEEL]!.type, () => undefined) as unknown as FakeEl;
  const canvases = box.all((e) => e.tagName === "CANVAS");
  for (const c of canvases) {
    c.isConnected = true;
    c.clientWidth = 520;
    for (const o of observers) if (o.targets.includes(c)) o.fire();
  }
  return { box, canvases };
}

/** The strokes of one role: "--accent" (the newest run), "--muted" (older runs), "--line" (the zero lines). */
const strokes = (c: FakeEl, style: string): Stroke[] => c.ctx.strokes.filter((s) => s.style === style);

/** Points equal to 1e-9 of the plot's logical units. */
function samePoints(actual: [number, number][], expected: [number, number][], what: string): void {
  assert.equal(actual.length, expected.length, `${what}: ${JSON.stringify(actual)}`);
  actual.forEach(([x, y], i) => {
    const [ex, ey] = expected[i]!;
    assert.ok(Math.abs(x - ex) < 1e-9 && Math.abs(y - ey) < 1e-9, `${what}, point ${i}: (${x}, ${y}), expected (${ex}, ${ey})`);
  });
}

const STEEL_RUN = { strain: [0, 0.001, 0.002], stress: [0, 200, 300], tangent: [2e5, 1e5, 0] };
const xOf = (v: number, x0: number, x1: number) => 50 + (200 * (v - x0)) / (x1 - x0);
const yOf = (v: number, y0: number, y1: number) => 10 + 116 * (1 - (v - y0) / (y1 - y0));

describe("the material tester's plots, drawn on a fake DOM", () => {
  before(installFakeDom);
  after(restoreGlobals);

  test("a run's stress-strain points land where the chart's mapping puts them, the newest in the accent", () => {
    const { canvases } = drawn(withRun(loaded, STEEL_RUN));
    assert.equal(canvases.length, 2, "the curve, and the second plot against the step");
    const c = canvases[0]!;
    assert.deepEqual([c.dataset["x"], c.dataset["y"], c.dataset["curves"]], [X_NAME, Y_NAME, "1"]);
    assert.deepEqual(c.ctx.transforms.at(-1), [2, 0, 0, 2, 0, 0], "520 CSS pixels at ratio 1: drawn in logical units scaled by 2");
    const [main, ...rest] = strokes(c, "--accent");
    assert.equal(rest.length, 0, "one curve, one path");
    // x spans [0, 0.002], y spans [0, 300]: (0, 0) is the bottom-left corner, (0.002, 300) the top-right.
    samePoints(main!.pts, [[50, 126], [150, yOf(200, 0, 300)], [250, 10]], "the curve");
    assert.deepEqual(main!.dash, [], "the newest run is solid");
    // The zero lines: the x axis at stress 0 (the bottom), the y axis at strain 0 (the left).
    samePoints(strokes(c, "--line").flatMap((s) => s.pts), [[50, 126], [250, 126], [50, 10], [50, 126]], "the zero lines");
    assert.deepEqual(c.ctx.texts, ["300", "0", "0", "2.00e-3", X_NAME, Y_NAME], "the range's ends, then the axis names");
  });

  test("the second plot draws the imposed history, the tangent or the work against the step", () => {
    const steps = [0, 1, 2];
    const second = (what: MaterialTestForm["second"]) => strokes(drawn(withRun(loaded, STEEL_RUN), what).canvases[1]!, "--accent")[0]!.pts;
    // monotonic strain control: the imposed history is the strain
    samePoints(second("history"), steps.map((n, i) => [xOf(n, 0, 2), yOf(STEEL_RUN.strain[i]!, 0, 0.002)]), "history");
    samePoints(second("tangent"), steps.map((n, i) => [xOf(n, 0, 2), yOf(STEEL_RUN.tangent[i]!, 0, 2e5)]), "tangent");
    // the trapezoid of stress over strain: 0, (0 + 200) / 2 * 0.001 = 0.1, then + (200 + 300) / 2 * 0.001 = 0.35
    const work = [0, 0.1, 0.35];
    samePoints(second("energy"), steps.map((n, i) => [xOf(n, 0, 2), yOf(work[i]!, 0, 0.35)]), "work done");
  });

  test("an older run is overlaid under the newest, muted, on the axes both share", () => {
    const s = withRun(withRun(loaded, { strain: [0, 0.001], stress: [0, 100], tangent: [1e5, 1e5] }), STEEL_RUN);
    const c = drawn(s).canvases[0]!;
    assert.equal(c.dataset["curves"], "2");
    const order = c.ctx.strokes.filter((x) => x.style !== "--line").map((x) => x.style);
    assert.deepEqual(order, ["--muted", "--accent"], "the older run first, under the newest");
    const [older] = strokes(c, "--muted");
    // the shared range is the newest run's: x [0, 0.002], y [0, 300]
    samePoints(older!.pts, [[50, 126], [150, yOf(100, 0, 300)]], "the older run");
    assert.equal(older!.alpha, 0.8, "the first overlay dash is solid, so it is faded instead");
    samePoints(strokes(c, "--accent")[0]!.pts, [[50, 126], [150, yOf(200, 0, 300)], [250, 10]], "the newest run");
    // the second plot overlays it too: its history (the strain) against the step, x [0, 2], y [0, 0.002]
    const h = drawn(s).canvases[1]!;
    assert.equal(h.dataset["curves"], "2");
    assert.deepEqual(h.ctx.strokes.filter((x) => x.style !== "--line").map((x) => x.style), ["--muted", "--accent"]);
    samePoints(strokes(h, "--muted")[0]!.pts, [[50, 126], [150, yOf(0.001, 0, 0.002)]], "the older run's history");
    samePoints(strokes(h, "--accent")[0]!.pts, [[50, 126], [150, yOf(0.001, 0, 0.002)], [250, 10]], "the newest run's history");
  });

  test("an empty series draws the empty state: the zero lines over a range of -1 to 1, and no curve", () => {
    const { canvases } = drawn(withRun(loaded, { strain: [], stress: [], tangent: [] }));
    for (const c of canvases) {
      assert.deepEqual(strokes(c, "--accent"), [], "no point, no path");
      assert.deepEqual(strokes(c, "--muted"), []);
      // spanZero widens a flat range by one each way, so zero sits in the middle of each axis
      samePoints(strokes(c, "--line").flatMap((s) => s.pts), [[50, 68], [250, 68], [150, 10], [150, 126]], "the zero lines");
      assert.deepEqual(c.ctx.texts.slice(0, 4), ["1", "-1", "-1", "1"]);
    }
  });

  test("a refused run draws no curve: alone it leaves no plot and shows its reason; after a ready run, only that one is drawn", () => {
    const refused = drawn(withRun(loaded, { error: "the fork refused the protocol" }));
    assert.deepEqual(refused.canvases, [], "no plot at all");
    assert.equal(refused.box.all((e) => e.has("mt-plots")).length, 0);
    assert.deepEqual(refused.box.all((e) => e.has("mt-error")).map((e) => e.textContent), ["the fork refused the protocol"]);

    const mixed = drawn(withRun(withRun(loaded, STEEL_RUN), { error: "the fork refused the protocol" }));
    const c = mixed.canvases[0]!;
    assert.equal(c.dataset["curves"], "1", "the refused run is not overlaid");
    assert.deepEqual(strokes(c, "--muted"), []);
    samePoints(strokes(c, "--accent")[0]!.pts, [[50, 126], [150, yOf(200, 0, 300)], [250, 10]], "the ready run, drawn as the main curve");
  });
});
