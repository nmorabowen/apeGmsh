// Custom colormaps, levels and the colormap control (panels/legend/colormaps.ts).
// The oracles are closed forms: a banded ramp shows, in band k of N, the map's
// colour at k / (N - 1); a custom map is linear between its own stops; an id
// round-trips its name and stops. The control is driven through a stand-in
// DOM and a stand-in library storage.

import assert from "node:assert/strict";
import { test } from "node:test";
import { mountColormaps, parseLibrary, librarySave, reversedStops, withStopAdded, toHex, fromHex, LIBRARY_KEY } from "../../src/panels/legend/colormaps.ts";
import { contourLines, tickFractions } from "../../src/panels/legend.ts";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { colormapTexture, MAX_TEXTURES, NO_DATA_U, primitiveRamp, rampTexels, RAMP_TEXELS, rampU, setLineRamp, shownAt, TEXTURE_WIDTH } from "../../src/renderer/colormapTexture.ts";
import { contourColours, toLinear } from "../../src/renderer/contour.ts";
import { Viewport } from "../../src/renderer/viewport.ts";
import { LAYER_SPECS, LayerSet } from "../../src/renderer/layers/registry.ts";
import { noHeldSources } from "../../src/renderer/sceneInputs.ts";
import type { RampId, State } from "../../src/state/types.ts";
import {
  bandOf,
  bandT,
  NO_DATA_RGB,
  CMAPS,
  customCmapId,
  customCmapProblem,
  isContourCmap,
  isLevels,
  MAX_LEVELS,
  parseCustomCmap,
  rampCss,
  rampParts,
  sampleCmap,
  withLevels,
  type Stops,
} from "../../src/state/contour.ts";
import { restoreView, viewMemoOf, viewShotOf } from "../../src/spec/snapshot.ts";
import { contourFieldsOf, contourView } from "../../src/state/selectors.ts";
import { Store } from "../../src/state/store.ts";
import { opened, until } from "./harness.ts";

const close = (a: readonly number[], b: readonly number[], tol = 1e-12) => a.every((x, i) => Math.abs(x - b[i]!) <= tol);
const GREYS: Stops = [
  [0, 0, 0, 0],
  [0.25, 1, 0, 0],
  [1, 1, 1, 1],
];

test("a custom map's id round-trips its name and stops, and is linear between them", () => {
  const id = customCmapId("greys", GREYS);
  assert.ok(id.startsWith("custom:"));
  assert.deepEqual(parseCustomCmap(id), { name: "greys", stops: GREYS });
  assert.ok(isContourCmap(id) && isContourCmap("jet"));
  assert.ok(!isContourCmap("custom:{}") && !isContourCmap("jett") && !isContourCmap("custom:nope"));
  assert.deepEqual(sampleCmap(id, 0), [0, 0, 0]);
  assert.deepEqual(sampleCmap(id, 0.25), [1, 0, 0]);
  assert.ok(close(sampleCmap(id, 0.125), [0.5, 0, 0]));
  assert.ok(close(sampleCmap(id, 0.625), [1, 0.5, 0.5]));
  assert.deepEqual(sampleCmap(id, 2), [1, 1, 1], "clamped above 1");
  // Positions and colours are kept to four decimals, so the id is short and stable.
  assert.deepEqual(parseCustomCmap(customCmapId("x", [[0, 0.123456, 0, 0], [1, 1, 1, 1]]))!.stops[0], [0, 0.1235, 0, 0]);
});

test("a custom map is refused when it is not 2..MAX_STOPS stops from 0 to 1 in order, or its name is not a name", () => {
  const ok: Stops = [[0, 0, 0, 0], [1, 1, 1, 1]];
  assert.equal(customCmapProblem("a", ok), null);
  assert.match(customCmapProblem("", ok)!, /name/);
  assert.match(customCmapProblem(" a", ok)!, /name/);
  assert.match(customCmapProblem("a|b", ok)!, /\|/);
  assert.match(customCmapProblem("a", [[0, 0, 0, 0]])!, /2 to/);
  assert.match(customCmapProblem("a", [[0, 0, 0, 0], [0.5, 1, 1, 1]])!, /first stop sits at 0 and the last at 1/);
  assert.match(customCmapProblem("a", [[0, 0, 0, 0], [0.6, 0, 0, 0], [0.4, 0, 0, 0], [1, 1, 1, 1]])!, /stop 3 sits before stop 2/);
  assert.match(customCmapProblem("a", [[0, 0, 0, 0], [1, 1.5, 1, 1]])!, /stop 2/);
  assert.match(customCmapProblem("a", [[0, 0, 0, 0], [1, Number.NaN, 1, 1]])!, /stop 2/);
  assert.throws(() => customCmapId("a", [[0, 0, 0, 0]]), RangeError);
});

test("N levels: band k of N shows the map at k / (N - 1), the first band its first colour and the last its last", () => {
  for (const n of [2, 3, 5, 12]) {
    const ramp = withLevels("viridis", n);
    assert.deepEqual(rampParts(ramp), { cmap: "viridis", levels: n });
    for (let k = 0; k < n; k++) {
      const want = sampleCmap("viridis", k / (n - 1));
      for (const f of [0.001, 0.5, 0.999]) assert.deepEqual(sampleCmap(ramp, (k + f) / n), want, `band ${k} of ${n} at ${f}`);
    }
    assert.deepEqual(sampleCmap(ramp, 0), sampleCmap("viridis", 0));
    assert.deepEqual(sampleCmap(ramp, 1), sampleCmap("viridis", 1), "1 is in the last band");
  }
  assert.equal(withLevels("jet", 0), "jet", "0 levels is the map itself");
  assert.equal(bandOf(0.25, 4), 1, "a band edge belongs to the band above");
  const custom = customCmapId("greys", GREYS);
  assert.deepEqual(sampleCmap(withLevels(custom, 2), 0.4), [0, 0, 0]);
  assert.deepEqual(sampleCmap(withLevels(custom, 2), 0.6), [1, 1, 1]);
  for (const bad of [1, -1, 2.5, MAX_LEVELS + 1, Number.NaN]) {
    assert.ok(!isLevels(bad), String(bad));
    assert.throws(() => withLevels("jet", bad), RangeError);
  }
  assert.ok(isLevels(0) && isLevels(2) && isLevels(MAX_LEVELS));
  assert.throws(() => rampParts("jet|L1" as never), RangeError);
  assert.throws(() => rampParts("nope|L4" as never), RangeError);
});

test("the texture and the scale bar of a banded ramp hold exactly N colours, with hard edges", () => {
  const n = 7;
  const texels = rampTexels(withLevels("turbo", n));
  const colours = new Set<string>();
  for (let i = 0; i < RAMP_TEXELS; i++) colours.add(Array.from(texels.subarray(4 * i, 4 * i + 3)).join(","));
  assert.equal(colours.size, n);
  const css = rampCss(withLevels("turbo", n));
  // Each band is one colour at its two edges: 2N colour stops, each band's pair equal.
  const stops = [...css.matchAll(/rgb\(([^)]*)\) ([\d.]+)%/g)].map((m) => [m[1], Number(m[2])] as const);
  assert.equal(stops.length, 2 * n);
  for (let k = 0; k < n; k++) {
    assert.equal(stops[2 * k]![0], stops[2 * k + 1]![0], `band ${k} is one colour`);
    assert.ok(Math.abs(stops[2 * k]![1] - (100 * k) / n) < 0.01 && Math.abs(stops[2 * k + 1]![1] - (100 * (k + 1)) / n) < 0.01);
  }
  // A continuous ramp's bar still goes through the map's own stops.
  assert.equal([...rampCss("bwr").matchAll(/rgb\(/g)].length, CMAPS.bwr.length);
});

test("the textures kept are bounded: editing a map does not pile them up", () => {
  const made = Array.from({ length: MAX_TEXTURES + 3 }, (_, i) => colormapTexture(customCmapId(`m${i}`, [[0, 0, 0, i / 100], [1, 1, 1, 1]])));
  let disposed = 0;
  for (const t of made) t.addEventListener("dispose", () => disposed++);
  // Three more push the three oldest of the ones above out.
  for (let i = 0; i < 3; i++) colormapTexture(customCmapId(`n${i}`, [[0, 0, 0, 0], [1, 1, 1, i / 10]]));
  assert.equal(disposed, 3);
  const again = colormapTexture(customCmapId(`m${MAX_TEXTURES + 2}`, [[0, 0, 0, (MAX_TEXTURES + 2) / 100], [1, 1, 1, 1]]));
  assert.equal(again, made[MAX_TEXTURES + 2], "a held ramp is reused");
});

test("the reducer takes a custom map and the levels, and refuses what is neither", () => {
  const store = new Store();
  const id = customCmapId("greys", GREYS);
  store.dispatch({ type: "setContourCmap", cmap: id });
  assert.equal(store.get().contour.cmap, id);
  assert.throws(() => store.dispatch({ type: "setContourCmap", cmap: "custom:{\"name\":\"x\"}" as never }), RangeError);
  assert.equal(store.get().contour.levels, 0, "continuous by default");
  store.dispatch({ type: "setContourLevels", levels: 10 });
  assert.equal(store.get().contour.levels, 10);
  for (const bad of [1, 65, 2.5, -3]) assert.throws(() => store.dispatch({ type: "setContourLevels", levels: bad }), RangeError);
  assert.equal(store.get().contour.levels, 10);
});

test("the contour view draws the levels, and the scale ticks every band edge while they fit", async () => {
  const h = await opened();
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 2, step: 3 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min: 0, max: 10 } });
  await until(() => contourView(h.store.get()).state === "ready", "the contour");
  const ticks = () => {
    const v = contourView(h.store.get());
    assert.ok(v.state === "ready");
    return { cmap: v.cmap, ticks: contourLines(h.store.get(), v).ticks };
  };
  assert.deepEqual(ticks(), { cmap: "jet", ticks: ["0", "2.5", "5", "7.5", "10"] });
  h.store.dispatch({ type: "setContourLevels", levels: 4 });
  assert.deepEqual(ticks(), { cmap: "jet|L4", ticks: ["0", "2.5", "5", "7.5", "10"] });
  h.store.dispatch({ type: "setContourLevels", levels: 5 });
  assert.deepEqual(ticks(), { cmap: "jet|L5", ticks: ["0", "2", "4", "6", "8", "10"] });
  h.store.dispatch({ type: "setContourLevels", levels: 20 });
  assert.deepEqual(ticks().ticks, ["0", "2", "4", "6", "8", "10"], "20 bands: every fourth edge");
  h.store.dispatch({ type: "setContourLevels", levels: 13 });
  assert.deepEqual(ticks().ticks, ["0", "2.5", "5", "7.5", "10"], "13 bands, which nothing divides: the quarters");
  const id = customCmapId("greys", GREYS);
  h.store.dispatch({ type: "setContourCmap", cmap: id });
  assert.equal(ticks().cmap, `${id}|L13`);
  // A render spec names a built-in map and draws it continuous: a snapshot of this view says what it leaves out.
  const pose = { eye: [1, 1, 1], target: [0, 0, 0], up: [0, 0, 1] } as const;
  const { shot, outside } = viewShotOf(h.store.get(), pose as never);
  assert.equal(shot.contour?.cmap, "jet");
  assert.ok(outside.includes("the contour colormap is the custom greys; the spec names jet"), outside.join("; "));
  assert.ok(outside.includes("the contour is drawn in 13 levels"));
  // Back (an offer's memo) puts the levels and the custom map back as they were.
  const memo = viewMemoOf(h.store.get(), null, "m.h5");
  h.store.dispatch({ type: "setContourLevels", levels: 0 });
  h.store.dispatch({ type: "setContourCmap", cmap: "jet" });
  restoreView(h.store, memo);
  assert.deepEqual([h.store.get().contour.cmap, h.store.get().contour.levels], [id, 13]);
  h.effects.dispose();
});

test("the scale ticks band edges, at most nine of them, and never between edges", () => {
  assert.deepEqual(tickFractions(0), [0, 0.25, 0.5, 0.75, 1]);
  assert.deepEqual(tickFractions(8).length, 9);
  assert.deepEqual(tickFractions(12), [0, 2, 4, 6, 8, 10, 12].map((k) => k / 12));
  assert.deepEqual(tickFractions(9), [0, 3, 6, 9].map((k) => k / 9));
  for (let n = 2; n <= MAX_LEVELS; n++) {
    const f = tickFractions(n);
    assert.ok(f.length <= 9, `${n}`);
    const onEdges = f.every((x) => Math.abs(x * n - Math.round(x * n)) < 1e-9);
    assert.ok(onEdges || f.join() === "0,0.25,0.5,0.75,1", `${n}: band edges, or the quarters`);
  }
});

test("the library keeps valid maps once by name, and the editor's helpers keep a map valid", () => {
  const ok = { name: "a", stops: GREYS };
  const raw = JSON.stringify([ok, { name: "a", stops: [[0, 0, 0, 0], [1, 0, 0, 0]] }, { name: "bad", stops: [[0, 0, 0, 0]] }, 5, null]);
  assert.deepEqual(parseLibrary(raw), [ok]);
  assert.deepEqual(parseLibrary("not json"), []);
  assert.deepEqual(parseLibrary(null), []);
  assert.deepEqual(parseLibrary("{}"), []);
  const b = { name: "b", stops: reversedStops(GREYS) };
  assert.deepEqual(librarySave([ok], b), [ok, b]);
  assert.deepEqual(librarySave([ok, b], { name: "a", stops: b.stops }), [{ name: "a", stops: b.stops }, b]);
  assert.deepEqual(reversedStops(GREYS), [[0, 1, 1, 1], [0.75, 1, 0, 0], [1, 0, 0, 0]]);
  assert.equal(customCmapProblem("r", reversedStops(GREYS)), null);
  const added = withStopAdded(GREYS);
  assert.equal(added.length, 4);
  assert.deepEqual(added[2], [0.625, 1, 0.5, 0.5], "in the widest gap, in the colour the map has there");
  assert.equal(customCmapProblem("r", added), null);
  assert.equal(toHex(1, 0.5, 0), "#ff8000");
  assert.ok(close(fromHex("#ff8000")!, [1, 128 / 255, 0]));
  assert.equal(fromHex("red"), null);
});

// -- the control, through a stand-in DOM ------------------------------------------------

class El {
  className = "";
  title = "";
  value = "";
  type = "";
  step = "";
  min = "";
  max = "";
  maxLength = 0;
  hidden = false;
  disabled = false;
  style: Record<string, string> = {};
  children: (El | string)[] = [];
  listeners = new Map<string, (() => void)[]>();
  validity = "";
  classList = {
    toggle: (c: string, on: boolean) => {
      const set = new Set(this.className.split(" ").filter(Boolean));
      if (on) set.add(c);
      else set.delete(c);
      this.className = [...set].join(" ");
    },
  };
  readonly tag: string;
  constructor(tag: string) {
    this.tag = tag;
  }
  append(...xs: (El | string)[]) {
    this.children.push(...xs);
  }
  replaceChildren(...xs: (El | string)[]) {
    this.children = [...xs];
  }
  setCustomValidity(v: string) {
    this.validity = v;
  }
  addEventListener(t: string, fn: () => void) {
    this.listeners.set(t, [...(this.listeners.get(t) ?? []), fn]);
  }
  removeEventListener(t: string, fn: () => void) {
    this.listeners.set(t, (this.listeners.get(t) ?? []).filter((f) => f !== fn));
  }
  set textContent(v: string) {
    this.children = [v];
  }
  get text(): string {
    return this.children.map((c) => (typeof c === "string" ? c : c.text)).join("");
  }
  fire(t: string) {
    for (const fn of this.listeners.get(t) ?? []) fn();
  }
  all(cls: string): El[] {
    const mine = this.className.split(" ").includes(cls) && !this.hidden ? [this] : [];
    return this.hidden ? [] : [...mine, ...this.children.flatMap((c) => (typeof c === "string" ? [] : c.all(cls)))];
  }
  one(cls: string): El {
    const f = this.all(cls);
    assert.equal(f.length, 1, cls);
    return f[0]!;
  }
}

function control() {
  (globalThis as { document?: unknown }).document = { createElement: (t: string) => new El(t), activeElement: null };
  let raw: string | null = null;
  const writes: string[] = [];
  const store = new Store();
  const c = mountColormaps(store, { read: () => raw, write: (v) => writes.push((raw = v)) });
  return { store, root: c.root as unknown as El, writes, dispose: c.dispose, setRaw: (v: string) => (raw = v) };
}

test("the control: each map is offered as its ramp, a click picks it, and the levels are typed in", () => {
  const { store, root, dispose } = control();
  try {
    const current = root.one("cmap-current");
    assert.equal(current.one("cmap-name").text, "jet");
    assert.equal(current.one("cmap-swatch").style["backgroundImage"], rampCss("jet"));
    assert.equal(root.all("cmap-option").length, 0, "the menu is closed");
    current.fire("click");
    const options = root.all("cmap-option");
    assert.equal(options.length, 13, "the built-in maps; none saved yet");
    const plasma = options.find((o) => o.one("cmap-name").text === "plasma")!;
    assert.equal(plasma.one("cmap-swatch").style["backgroundImage"], rampCss("plasma"), "the option shows its ramp");
    plasma.one("cmap-pick").fire("click");
    assert.equal(store.get().contour.cmap, "plasma");
    assert.equal(root.all("cmap-option").length, 0, "a pick closes the menu");
    assert.equal(current.one("cmap-name").text, "plasma");
    const levels = root.one("contour-levels");
    levels.value = "6";
    levels.fire("change");
    assert.equal(store.get().contour.levels, 6);
    assert.equal(current.one("cmap-swatch").style["backgroundImage"], rampCss(withLevels("plasma", 6)), "the swatch shows the bands");
    levels.value = "1";
    levels.fire("change");
    assert.equal(store.get().contour.levels, 0, "one band is continuous");
    levels.value = "99";
    levels.fire("change");
    assert.equal(store.get().contour.levels, 0);
    assert.match(levels.validity, /2 to 64/, "out of range is refused, and says why");
  } finally {
    dispose();
  }
});

test("the control's editor draws the map as it is edited, saves it to the library, and deletes it", () => {
  const { store, root, writes, dispose } = control();
  try {
    store.dispatch({ type: "setContourCmap", cmap: "bwr" });
    root.one("cmap-current").fire("click");
    root.one("cmap-new").fire("click");
    const editor = root.one("cmap-editor");
    assert.equal(editor.one("cmap-name-input").value, "bwr (edit)");
    const shown = () => parseCustomCmap(store.get().contour.cmap);
    assert.deepEqual(shown(), { name: "bwr (edit)", stops: CMAPS.bwr }, "the copy is drawn at once");
    // The middle stop's colour.
    const mid = root.all("cmap-stop")[1]!;
    mid.one("cmap-stop-colour").value = "#00ff00";
    mid.one("cmap-stop-colour").fire("change");
    assert.deepEqual(shown()!.stops[1], [0.5, 0, 1, 0]);
    // The ends cannot move or go.
    const first = root.all("cmap-stop")[0]!;
    assert.ok(first.one("cmap-stop-at").disabled && first.one("cmap-stop-drop").disabled);
    root.one("cmap-reverse").fire("click");
    assert.deepEqual(shown()!.stops.map((s) => s[0]), [0, 0.5, 1]);
    assert.deepEqual(shown()!.stops[0], [0, 1, 0, 0], "bwr ends in red: reversed, it starts there");
    // A stop moved past another is put back in order.
    const m = root.all("cmap-stop")[1]!.one("cmap-stop-at");
    m.value = "0.9";
    m.fire("change");
    assert.deepEqual(shown()!.stops.map((s) => s[0]), [0, 0.9, 1]);
    const name = root.one("cmap-name-input");
    name.value = "mine";
    name.fire("change");
    assert.equal(shown()!.name, "mine");
    assert.equal(writes.length, 0, "nothing is stored until saved");
    root.one("cmap-save").fire("click");
    assert.deepEqual(parseLibrary(writes.at(-1)!), [{ name: "mine", stops: shown()!.stops }]);
    root.one("cmap-close").fire("click");
    assert.equal(root.all("cmap-editor").length, 0);
    assert.equal(shown()!.name, "mine", "closing keeps the map on the contour");
    // The saved map is offered under Yours, with its ramp, and can be edited again and deleted.
    root.one("cmap-current").fire("click");
    const yours = root.all("cmap-option").filter((o) => o.all("cmap-edit").length === 1);
    assert.equal(yours.length, 1);
    assert.equal(yours[0]!.one("cmap-swatch").style["backgroundImage"], rampCss(store.get().contour.cmap));
    yours[0]!.one("cmap-edit").fire("click");
    root.one("cmap-delete").fire("click");
    assert.deepEqual(parseLibrary(writes.at(-1)!), []);
    assert.equal(shown()!.name, "mine", "the contour keeps the map until another is picked");
  } finally {
    dispose();
  }
});

test("the control: an invalid draft is said, never drawn", () => {
  const { store, root, dispose } = control();
  try {
    root.one("cmap-current").fire("click");
    root.one("cmap-new").fire("click");
    const before = store.get().contour.cmap;
    const name = root.one("cmap-name-input");
    name.value = "a|b";
    name.fire("change");
    assert.equal(store.get().contour.cmap, before, "the last valid map stays drawn");
    assert.match(root.one("cmap-problem").text, /Not drawn: .*\|/);
    assert.ok(root.one("cmap-save").disabled);
  } finally {
    dispose();
  }
});

test("the library is read from this profile's storage at mount", () => {
  (globalThis as { document?: unknown }).document = { createElement: (t: string) => new El(t), activeElement: null };
  const store = new Store();
  const raw = JSON.stringify([{ name: "greys", stops: GREYS }]);
  const c = mountColormaps(store, { read: () => raw, write: () => undefined });
  try {
    const root = c.root as unknown as El;
    root.one("cmap-current").fire("click");
    const greys = root.all("cmap-option").find((o) => o.one("cmap-name").text === "greys")!;
    greys.one("cmap-pick").fire("click");
    assert.equal(store.get().contour.cmap, customCmapId("greys", GREYS));
    assert.equal(LIBRARY_KEY, "apegmsh.viewer.colormaps");
  } finally {
    c.dispose();
  }
});

// -- #3195: plain line elements (frame extrusion off) sample the ramp per fragment ---------
// LineMaterial interpolates a segment's two ramp coordinates along it, as it
// interpolated the two colours before, and the fragment looks its colour up in
// the ramp's texture (NEAREST): a fragment at fraction f shows the texel at
// (1 - f) u0 + f u1. The oracles are state/contour.ts (`sampleCmap`, `bandT`,
// `bandOf`) and the colours the lines had before (`ContourShades.line`, per
// vertex), never the texture's own texels.

const FRAME3D_MODEL = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.h5", import.meta.url));
const FRAME3D_LADRUNO = fileURLToPath(new URL("../../fixtures/ladruno_frame3d.ladruno", import.meta.url));

/** The viewport's `syncLayers` on a minimal receiver (contour.test.ts's `viewportOn`), over the layers that draw the mesh: no WebGL. */
function viewportOn(h: Awaited<ReturnType<typeof opened>>) {
  const v = Object.create(Viewport.prototype) as Record<string, unknown> & { derive(s: State): void; syncLayers(s: State): void };
  // ADR 0145 S8c: the drawings of the mesh are the registry's layers, synced as Viewport.onScene syncs them.
  const layers = new LayerSet({ extrudedFrames: LAYER_SPECS.extrudedFrames, lines: LAYER_SPECS.lines, surfaces: LAYER_SPECS.surfaces });
  Object.assign(v, {
    store: h.store,
    blobs: h.blobs,
    layers,
    gizmoInput: { dragging: false },
    sliding: false,
    // The viewport's held sources (SceneInputs.held): the step, no displacement, no combination.
    sources: { ...noHeldSources(), step: () => h.effects.currentStep() },
  });
  // Viewport.onState derives SceneInputs first, on every store event (renderer/sceneInputs.ts).
  v.derive(h.store.get());
  h.store.subscribe((s) => v.derive(s));
  return {
    sync: () => v.syncLayers(h.store.get()),
    get lines() { return layers.layers.lines.lines; },
    get map() { return layers.layers.lines.map; },
    get frameFaces() { return layers.layers.extrudedFrames.faces; },
    get triMap() { return layers.layers.extrudedFrames.triMap; },
    get drawn() { return v["drawn"] as { lineMap: Int32Array; triMap: Int32Array } | null; },
  };
}

/** The (start, end) ramp coordinates the lines hold, per segment. */
function heldU(lines: LineSegments2): Float32Array {
  const a = lines.geometry.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute | undefined;
  const b = lines.geometry.getAttribute("instanceRampEnd") as THREE.InterleavedBufferAttribute | undefined;
  assert.ok(a && b, "the lines carry ramp coordinates");
  const out = new Float32Array(2 * a.count);
  for (let i = 0; i < a.count; i++) {
    out[2 * i] = a.getX(i);
    out[2 * i + 1] = b.getX(i);
  }
  return out;
}
const rampOf = (lines: LineSegments2): THREE.DataTexture => lines.material.uniforms["rampMap"]!.value as THREE.DataTexture;
/** The colour a line fragment at fraction `f` of its segment shows. */
const fragment = (tex: THREE.DataTexture, u0: number, u1: number, f: number) => shownAt(tex, (1 - f) * u0 + f * u1);
/** Where a texture coordinate sits on the ramp (the inverse of `rampU` at a texel centre). */
const tOfU = (u: number): number => (u * TEXTURE_WIDTH - 0.5) / (RAMP_TEXELS - 1);
const linear = (rgb: readonly number[]) => rgb.map(toLinear);
const exact = (c: readonly number[]) => c.map((x) => Math.round(x * 1e6)).join(",");
const diff = (a: readonly number[], b: readonly number[]) => Math.max(...a.map((x, i) => Math.abs(x - b[i]!)));
/** Half a ramp texel (1/4092 of the range) moves a map's linear colour by less than this. */
const TEXEL_TOL = 3e-3;
const F = Array.from({ length: 201 }, (_, i) => i / 200);

async function frameContour() {
  const h = await opened(FRAME3D_MODEL, FRAME3D_LADRUNO);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 2 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "toggleExtrudeFrames", on: false });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  await until(() => {
    const v = contourView(h.store.get());
    const st = h.effects.currentStep();
    return v.state === "ready" && v.stepMeasured && st?.stage === 0 && st.step === 2;
  }, "the step shown, measured");
  const vp = viewportOn(h);
  vp.sync();
  assert.ok(vp.lines, "the frame's beams are drawn as plain lines");
  assert.equal(vp.map!.length, vp.drawn!.lineMap.length, "extrusion off: every drawn segment is a plain line");
  return { h, vp, lines: vp.lines };
}

/** The contour's shades for the drawn lines, computed apart from the viewport: the per-vertex colours the lines drew before, and the ramp coordinates. */
function shadesOf(h: Awaited<ReturnType<typeof opened>>, vp: ReturnType<typeof viewportOn>) {
  const s = h.store.get();
  const v = contourView(s);
  assert.ok(v.state === "ready");
  return { view: v, cc: contourColours(s, v, s.mesh!, h.blobs, h.effects.currentStep(), vp.drawn!.lineMap, new Int32Array(0))! };
}

test("#3195: at levels 0 the plain lines show the ramp per fragment, and at their ends the colours they showed before", async () => {
  const { h, vp, lines } = await frameContour();
  try {
    assert.equal(lines.material.vertexColors, false, "no per-vertex RGB");
    assert.equal(lines.geometry.getAttribute("instanceColorStart"), undefined, "no colour attribute at all");
    assert.equal(rampOf(lines), colormapTexture("jet"), "the contour's texture, the one the surfaces draw");
    const { view, cc } = shadesOf(h, vp);
    assert.equal(view.cmap, "jet");
    const u = heldU(lines);
    assert.deepEqual(u, cc.lineU, "the contour's line coordinates, per segment (start, end)");
    const tex = rampOf(lines);
    let spans = 0;
    for (let d = 0; d < u.length / 2; d++) {
      const [u0, u1] = [u[2 * d]!, u[2 * d + 1]!];
      // At its two ends a beam shows the colour it showed before (to one ramp texel).
      for (const [f, v] of [[0, 2 * d], [1, 2 * d + 1]] as const) {
        const before = Array.from(cc.line.subarray(3 * v, 3 * v + 3));
        assert.ok(diff(fragment(tex, u0, u1, f), before) < TEXEL_TOL, `segment ${d} end ${f}: ${fragment(tex, u0, u1, f)} was ${before}`);
      }
      // Along it, every fragment is the ramp at its interpolated position: a continuous ramp, no off-ramp blend.
      for (const f of F) {
        const t = (1 - f) * tOfU(u0) + f * tOfU(u1);
        assert.ok(diff(fragment(tex, u0, u1, f), linear(sampleCmap("jet", t))) < TEXEL_TOL, `segment ${d} at ${f}`);
      }
      if (Math.abs(tOfU(u1) - tOfU(u0)) > 0.25) spans++;
    }
    assert.ok(spans > 0, "some beams span a quarter of the ramp: the per-fragment lookup is exercised");
  } finally {
    h.effects.dispose();
  }
});

test("#3195: at N levels a beam spanning bands shows hard edges at the band boundaries, and the texture follows the map, the levels and the field", async () => {
  const { h, vp, lines } = await frameContour();
  try {
    const buffer = (lines.geometry.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute).data;
    const shader = lines.material.vertexShader;
    const recolour = () => {
      vp.sync();
      assert.equal(vp.lines, lines, "recoloured in place, never rebuilt");
      assert.equal((lines.geometry.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute).data, buffer, "the same buffer");
      assert.equal(lines.material.vertexShader, shader, "patched once");
      const { view, cc } = shadesOf(h, vp);
      assert.equal(rampOf(lines), colormapTexture(view.cmap), `the texture of ${view.cmap}, never the last one's`);
      assert.deepEqual(heldU(lines), cc.lineU);
      return { view, cc, u: heldU(lines), tex: rampOf(lines) };
    };
    const banded = (cmap: RampId, n: number, cross = true) => {
      h.store.dispatch({ type: "setContourLevels", levels: n });
      const { view, cc, u, tex } = recolour();
      assert.equal(view.cmap, cmap);
      const base = rampParts(cmap).cmap;
      const bands = Array.from({ length: n }, (_, k) => exact(linear(sampleCmap(base, bandT(k, n)))));
      let crossing = 0;
      for (let d = 0; d < u.length / 2; d++) {
        const [u0, u1] = [u[2 * d]!, u[2 * d + 1]!];
        const [t0, t1] = [tOfU(u0), tOfU(u1)];
        const shown = F.map((f) => exact(fragment(tex, u0, u1, f)));
        for (const [i, c] of shown.entries()) assert.ok(bands.includes(c), `segment ${d} at ${F[i]}: ${c} is a band colour of ${cmap}`);
        // Each fragment is the band its interpolated position falls in, except within a texel of a band edge.
        for (const [i, f] of F.entries()) {
          const t = (1 - f) * t0 + f * t1;
          const nearEdge = Array.from({ length: n + 1 }, (_, k) => k / n).some((e) => Math.abs(t - e) < 1 / (RAMP_TEXELS - 1));
          if (!nearEdge) assert.equal(shown[i], bands[bandOf(t, n)], `segment ${d} at ${f}: band ${bandOf(t, n)}`);
        }
        const [b0, b1] = [bandOf(t0, n), bandOf(t1, n)];
        if (b0 === b1) continue;
        crossing++;
        // Hard edges: exactly the bands between its ends, each once, in order.
        const runs = shown.filter((c, i) => i === 0 || c !== shown[i - 1]);
        const want = Array.from({ length: Math.abs(b1 - b0) + 1 }, (_, k) => bands[b0 + Math.sign(b1 - b0) * k]);
        assert.deepEqual(runs, want, `segment ${d}: bands ${b0}..${b1}, one run each`);
        // The RGB the lines blended before leaves the bands somewhere along this beam: the oracle tells the two apart.
        const c0 = Array.from(cc.line.subarray(6 * d, 6 * d + 3));
        const c1 = Array.from(cc.line.subarray(6 * d + 3, 6 * d + 6));
        assert.ok(F.some((f) => !bands.includes(exact(c0.map((x, i) => (1 - f) * x + f * c1[i]!)))), `segment ${d}: the old blend leaves the bands`);
      }
      if (cross) assert.ok(crossing > 0, `some beams span two or more of ${n} bands`);
    };
    banded("jet|L4", 4);
    // A custom map, banded and continuous: the texture of its ramp id, the one the surfaces take.
    const id = customCmapId("greys", GREYS);
    h.store.dispatch({ type: "setContourCmap", cmap: id });
    banded(`${id}|L4`, 4);
    h.store.dispatch({ type: "setContourLevels", levels: 0 });
    const plain = recolour();
    assert.equal(plain.view.cmap, id);
    for (let d = 0; d < plain.u.length / 2; d++) {
      for (const f of F) {
        const t = (1 - f) * tOfU(plain.u[2 * d]!) + f * tOfU(plain.u[2 * d + 1]!);
        assert.ok(diff(fragment(plain.tex, plain.u[2 * d]!, plain.u[2 * d + 1]!, f), linear(sampleCmap(id, t))) < TEXEL_TOL, `custom segment ${d} at ${f}`);
      }
    }
    // A built-in map at other levels, then another field: the texture and the coordinates follow.
    h.store.dispatch({ type: "setContourCmap", cmap: "viridis" });
    banded("viridis|L6", 6);
    const v = contourView(h.store.get());
    assert.ok(v.state === "ready");
    const was = heldU(lines);
    const other = contourFieldsOf(h.store.get())!.fields.flatMap((f) => f.components.map((c) => ({ field: f.name, component: c.key }))).find((c) => c.component !== v.component.key);
    assert.ok(other, "the fixture has a second component");
    h.store.dispatch({ type: "setContourField", ...other });
    await until(() => {
      const w = contourView(h.store.get());
      return w.state === "ready" && w.stepMeasured && w.component.key === other.component;
    }, "the other component, measured");
    banded("viridis|L6", 6, false);
    assert.notDeepEqual(heldU(lines), was, "the other component's coordinates, not the last field's");
  } finally {
    h.effects.dispose();
  }
});

test("#3195: a fixed range clamps the lines' values outside it to the ramp's ends, by the surfaces' rule", async () => {
  const { h, vp, lines } = await frameContour();
  try {
    const before = shadesOf(h, vp);
    const { min: lo, max: hi } = before.view.clim;
    const [a, b] = [lo! + 0.3 * (hi! - lo!), lo! + 0.6 * (hi! - lo!)];
    h.store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min: a, max: b } });
    vp.sync();
    const { view, cc } = shadesOf(h, vp);
    assert.deepEqual([view.clim.min, view.clim.max], [a, b]);
    const u = heldU(lines);
    assert.deepEqual(u, cc.lineU);
    let below = 0;
    let above = 0;
    for (let i = 0; i < u.length; i++) {
      const t = (tOfU(before.cc.lineU[i]!) - 0.3) / 0.3; // the vertex's value on the new range, from its old position
      if (t < -0.01) {
        below++;
        assert.equal(u[i], Math.fround(rampU(0)), `vertex ${i}: below the range, the first texel`);
      } else if (t > 1.01) {
        above++;
        assert.equal(u[i], Math.fround(rampU(1)), `vertex ${i}: above the range, the last ramp texel`);
      } else if (t > 0.01 && t < 0.99) assert.ok(Math.abs(tOfU(u[i]!) - t) < 0.01, `vertex ${i} inside the range`);
    }
    assert.ok(below > 0 && above > 0, `values on both sides of the range (${below} below, ${above} above)`);
    // The surfaces' rule (primitiveRamp on triangles) gives the same coordinates to the same values.
    const tri = primitiveRamp(Float64Array.from([a - 1, b + 1, (a + b) / 2]), Int32Array.from([0]), 3, { min: a, max: b }).u;
    const seg = primitiveRamp(Float64Array.from([a - 1, b + 1]), Int32Array.from([0]), 2, { min: a, max: b }).u;
    assert.deepEqual([seg[0], seg[1]], [tri[0], tri[1]]);
    // A beam with both ends past the top shows the ramp's last colour along all of it.
    for (const f of F) assert.equal(exact(fragment(rampOf(lines), rampU(1), rampU(1), f)), exact(linear(sampleCmap("jet", 1))));
  } finally {
    h.effects.dispose();
  }
});

test("#3195: a line with no data is the no-data grey along all of it, the colour it had before, never a blend with the ramp", async () => {
  const h = await opened(FRAME3D_MODEL, FRAME3D_LADRUNO);
  try {
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "toggleExtrudeFrames", on: false });
    const s = h.store.get();
    assert.equal(contourView(s).state, "unavailable", "off the results phases the contour cannot colour");
    const vp = viewportOn(h);
    vp.sync();
    const lines = vp.lines!;
    const u = heldU(lines);
    assert.ok(u.length > 0);
    for (let i = 0; i < u.length; i++) assert.equal(u[i], Math.fround(NO_DATA_U), `vertex ${i}`);
    for (const f of F) assert.equal(exact(fragment(rampOf(lines), u[0]!, u[1]!, f)), exact(linear(NO_DATA_RGB)));
  } finally {
    h.effects.dispose();
  }
  // One NaN end makes its whole segment no data (primitiveRamp's rule, the surfaces' too); its neighbour stays on the ramp.
  const r = primitiveRamp(Float64Array.from([0.2, Number.NaN, 0.1, 0.9]), Int32Array.from([0, 1]), 2, { min: 0, max: 1 });
  assert.equal(r.noData, 1);
  const lines = new LineSegments2(new LineSegmentsGeometry().setPositions([0, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0]), new LineMaterial({ linewidth: 3 }));
  setLineRamp(lines, r.u, "jet|L4");
  const u = heldU(lines);
  for (const f of F) {
    assert.equal(exact(fragment(rampOf(lines), u[0]!, u[1]!, f)), exact(linear(NO_DATA_RGB)), `the NaN segment at ${f}`);
    assert.notEqual(exact(fragment(rampOf(lines), u[2]!, u[3]!, f)), exact(linear(NO_DATA_RGB)), `its neighbour at ${f}`);
  }
});

test("#3195: setLineRamp patches LineMaterial's own shader once, writes in place, and refuses what it cannot colour", () => {
  const make = (n: number) => new LineSegments2(new LineSegmentsGeometry().setPositions(new Float32Array(6 * n)), new LineMaterial({ linewidth: 3 }));
  const lines = make(2);
  const u = Float32Array.from([rampU(0), rampU(1), rampU(0.5), NO_DATA_U]);
  setLineRamp(lines, u, "jet");
  const m = lines.material;
  // The vertex shader takes the start or the end coordinate as it takes the colours; the fragment multiplies the ramp's texel in their place.
  assert.match(m.vertexShader, /vRampU = \( position\.y < 0\.5 \) \? instanceRampStart : instanceRampEnd;/);
  assert.match(m.fragmentShader, /diffuseColor\.rgb \*= texture2D\( rampMap, vec2\( vRampU, 0\.5 \) \)\.rgb;/);
  const [vs, fs] = [m.vertexShader, m.fragmentShader];
  const data = (lines.geometry.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute).data;
  u[0] = rampU(0.25); // a copy is held: the caller's array is not the buffer
  assert.equal(heldU(lines)[0], Math.fround(rampU(0)));
  const version = data.version;
  const next = Float32Array.from([rampU(1), rampU(0), NO_DATA_U, rampU(0.5)]);
  setLineRamp(lines, next, "jet|L4");
  assert.equal((lines.geometry.getAttribute("instanceRampStart") as THREE.InterleavedBufferAttribute).data, data, "in place");
  assert.ok(data.version > version, "marked for upload");
  assert.deepEqual(heldU(lines), next);
  assert.deepEqual([m.vertexShader, m.fragmentShader], [vs, fs], "patched once");
  assert.equal(rampOf(lines), colormapTexture("jet|L4"));
  assert.throws(() => setLineRamp(lines, new Float32Array(2), "jet"), /2 line ramp coordinates for 2 segments/);
  const coloured = make(1);
  coloured.material.vertexColors = true;
  assert.throws(() => setLineRamp(coloured, new Float32Array(2), "jet"), /also has vertex colours/);
  // A three whose LineMaterial lost an anchor fails loudly, never draws the lines uncoloured.
  const moved = make(1);
  moved.material.fragmentShader = moved.material.fragmentShader.replace("#include <color_fragment>", "");
  assert.throws(() => setLineRamp(moved, new Float32Array(2), "jet"), /no single "#include <color_fragment>"/);
});

test("#3195: with some frames extruded, the plain lines and the frame faces take their own segments' (start, end) coordinates, recoloured in place at the next step", async () => {
  const fx = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
  const h = await opened(fx("deform_2d.h5"), fx("deform_2d.ladruno"));
  try {
    const shown = (k: number) => until(() => {
      const v = contourView(h.store.get());
      return v.state === "ready" && v.stepMeasured && h.effects.currentStep()?.step === k;
    }, `step ${k} shown, measured`);
    const mesh = h.store.get().mesh!, fe = mesh.frameExtrusion!;
    const segs = h.blobs.i32(fe.triSegments), element = (seg: number) => mesh.elements[h.blobs.i32(mesh.lineElement)[seg]!]!;
    // This fixture extrudes its last segments: another one marked extruded (it has no solid) and the first one hidden, so
    // neither the plain segments nor the extruded ones sit where they do in the mesh or in the drawn list.
    (h.blobs.get(fe.extrudedSegmentMask) as Uint8Array)[2] = 1;
    for (const e of [{ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } }, { type: "toggleExtrudeFrames", on: true }, { type: "setContourRange", range: "step" }, { type: "setColourBy", by: "contour" }, { type: "setHidden", hidden: true, decls: [element(0)] }] as const) h.store.dispatch(e);
    await shown(1);
    const vp = viewportOn(h);
    vp.sync();
    const lines = vp.lines!, faces = vp.frameFaces!, all = vp.drawn!.lineMap;
    assert.ok(lines && faces, "plain lines and extruded frames are both drawn");
    assert.ok(vp.map!.some((seg, i) => seg !== all[i]) && all[0] !== 0, "an index into the wrong list shows");
    /** The oracle: the contour's coordinates computed for `map` alone. */
    const of = (map: Int32Array) => {
      const s = h.store.get(), view = contourView(s);
      assert.ok(view.state === "ready");
      return contourColours(s, view, s.mesh!, h.blobs, h.effects.currentStep(), map, new Int32Array(0))!.lineU;
    };
    const lineNodes = h.blobs.get(mesh.vertexNodes.line) as Float64Array, triNodes = h.blobs.get(fe.triNodes) as Float64Array;
    const check = (what: string) => {
      assert.deepEqual(heldU(lines), of(vp.map!), `${what}: the lines`);
      const tris = vp.triMap!, ends = of(Int32Array.from(tris, (t) => segs[t]!));
      const uv = faces.geometry.getAttribute("uv");
      assert.equal(uv.count, 3 * tris.length);
      for (let i = 0; i < uv.count; i++) {
        const d = Math.floor(i / 3), t = tris[d]!, start = triNodes[3 * t + (i % 3)] === lineNodes[2 * segs[t]!];
        assert.equal(uv.getX(i), ends[2 * d + (start ? 0 : 1)], `${what}: frame corner ${i}`);
      }
      assert.ok(new Set(heldU(lines)).size > 2 && new Set(ends).size > 2, `${what}: different values on both`);
    };
    check("step 1");
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 2 } });
    await shown(2);
    vp.sync();
    assert.ok(vp.lines === lines && vp.frameFaces === faces, "recoloured in place, never rebuilt");
    check("step 2");
  } finally {
    h.effects.dispose();
  }
});
