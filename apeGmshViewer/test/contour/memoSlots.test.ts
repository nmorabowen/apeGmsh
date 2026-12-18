// VR5-e2 (#3314), ADR 0145 S2b: the six renderer memos of renderer/contour.ts
// (nodeColumns, joins, femIds, corners) and renderer/caps.ts (tables, subsets)
// are each built once per key change, never once per caller or per step.
//
// ADR 0145 D2: each is a WeakMap keyed by the object it is computed from (the
// node-id column, the declarations, the mesh's element list, the join, the
// mesh, the solid table), holding the last key it was asked for under that
// object, so no viewport and no fresh run shares another's slot
// (test/contract/moduleState.test.ts keeps a module `let` out). What could still
// thrash one entry is two callers on one object: `elementJoinAt` is called by
// the surfaces (`elementColours`, through Viewport.contourFor) and by the caps
// (`capInputs`), and `femIds` / `corners` are read beside `joins`. Both passes
// read `contourView(s)` of the same state on the same store event
// (Viewport.onScene runs `recolour(s)`, then `syncLayers(s)`: the caps), so they ask for
// the same join; this test measures that it is built once.
//
// The oracle: the viewport's own `recolour` and `syncLayers` run on every
// store event of a scrub with contour and caps on, and each memo's compute is
// counted where it reads its input (a spied blob read, a spied `forEach`, or
// the first statement of `subsetOf`, found by its text in caps.ts), attributed
// by the stack frame of the compute; there is no counter in src.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { CapLayer, solidTable, type SolidTable } from "../../src/renderer/caps.ts";
import { contourShownKey } from "../../src/renderer/contour.ts";
import { Viewport } from "../../src/renderer/viewport.ts";
import { LAYER_SPECS, LayerSet } from "../../src/renderer/layers/registry.ts";
import { noHeldSources } from "../../src/renderer/sceneInputs.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { contourView } from "../../src/state/selectors.ts";
import type { BlobRef, GaussMode, State } from "../../src/state/types.ts";
import { opened, until } from "./harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");

type H = Awaited<ReturnType<typeof opened>>;
const SLOTS = ["nodeColumns", "joins", "femIds", "corners", "tables", "subsets"] as const;
type Slot = (typeof SLOTS)[number];
type Counts = Record<Slot, number>;

/** The function names on the stack of the current call (deep enough for any compute here). */
function stackNames(): Set<string> {
  const limit = Error.stackTraceLimit;
  Error.stackTraceLimit = 64;
  try {
    const names = new Set<string>();
    for (const m of (new Error().stack ?? "").matchAll(/^\s+at (?:\S+\.)?([A-Za-z_$][\w$]*) \(/gm)) names.add(m[1]!);
    return names;
  } finally {
    Error.stackTraceLimit = limit;
  }
}

/** The line of caps.ts holding `needle` (1-based, once), read from the source the test imports. */
function capsLine(needle: string): number {
  const lines = readFileSync(new URL("../../src/renderer/caps.ts", import.meta.url), "utf8").split("\n");
  const at = lines.findIndex((l) => l.includes(needle));
  assert.ok(at >= 0, `caps.ts has ${needle}`);
  assert.equal(lines.findIndex((l, i) => i > at && l.includes(needle)), -1, `caps.ts has ${needle} once`);
  return at + 1;
}

/**
 * The viewport's own colour and layer passes (Viewport.prototype `recolour`
 * and `syncLayers`, over a registry of the caps and the surfaces) over the harness's
 * store, run on every store event in the order Viewport.onScene runs them,
 * with the drawn maps of the state.
 */
function viewportOn(h: H) {
  // ADR 0145 S8c: the surfaces layer beside the caps: what the contour shows (`contourApplied`) is what both drew.
  const layers = new LayerSet({ caps: LAYER_SPECS.caps, surfaces: LAYER_SPECS.surfaces });
  const v = Object.create(Viewport.prototype) as Record<string, unknown> & {
    recolour(s: State): void;
    syncLayers(s: State): void;
    caps: CapLayer;
    readonly contourApplied: string | null;
  };
  Object.assign(v, {
    store: h.store,
    blobs: h.blobs,
    drawn: null,
    frameFaces: null,
    lines: null,
    shadesApplied: null,
    layers,
    caps: layers.layers.caps,
    surfaces: layers.layers.surfaces,
    gizmoInput: { dragging: false },
    sliding: false,
    sources: { ...noHeldSources(), step: () => h.effects.currentStep() },
    requestRender: () => {},
  });
  const pass = () => {
    const s = h.store.get();
    const m = s.mesh;
    if (!m) return;
    // As Viewport.onState: SceneInputs first, the content group built for its drawn set.
    v.drawn = (v as unknown as { derive(s: State): { drawn: unknown } }).derive(s).drawn;
    v.recolour(s);
    v.syncLayers(s);
  };
  return { v, off: h.store.subscribe(pass), pass };
}

/**
 * Count each slot's computes where the compute reads its input:
 * - nodeColumns: `columnOf(ids)` (the field's node ids' `forEach`) under `contourColours`;
 * - joins: `blobs.get(eids)` of the field's one group under `elementJoinAt`;
 * - femIds: `meshFemIds` (the mesh's `elements.forEach`) under `elementColours`;
 * - corners: `blobs.get(vertexNodes.line)` under `nodeColours`;
 * - tables: `blobs.get(nodes.xyz)` under `buildTable`;
 * - subsets: the first statement of `subsetOf` (it reads `t.solids` once) under `shownSubset`.
 * `table` attaches the subset spy to the table the slot holds.
 */
function countComputes(h: H, nodeIds: Float64Array) {
  const counts = Object.fromEntries(SLOTS.map((k) => [k, 0])) as Counts;
  const mesh = h.store.get().mesh!;
  assert.ok(mesh.nodes, "the model carries its node table (the caps' input)");
  const blobs = h.blobs as BlobStore & { get(ref: BlobRef): unknown };
  const get = BlobStore.prototype.get;
  blobs.get = function (this: BlobStore, ref: BlobRef) {
    const v = contourView(h.store.get());
    if (v.state === "element" && ref.id === v.groups[0]!.eids.id && stackNames().has("elementJoinAt")) counts.joins++;
    if (ref.id === mesh.vertexNodes.line.id && stackNames().has("nodeColours")) counts.corners++;
    if (ref.id === mesh.nodes!.xyz.id && stackNames().has("buildTable")) counts.tables++;
    return get.call(this, ref);
  } as typeof blobs.get;
  const spied: { forEach: unknown }[] = [];
  const spyForEach = (a: { forEach: unknown }, slot: Slot, under: string) => {
    assert.ok(!Object.isFrozen(a) && !Object.hasOwn(a, "forEach"), `the ${slot} input can be spied`);
    const own = a.forEach as (...x: unknown[]) => unknown;
    Object.defineProperty(a, "forEach", {
      configurable: true,
      value(this: unknown, ...x: unknown[]) {
        if (stackNames().has(under)) counts[slot]++;
        return own.apply(this, x);
      },
    });
    spied.push(a);
  };
  spyForEach(nodeIds, "nodeColumns", "contourColours");
  spyForEach(mesh.elements, "femIds", "elementColours");
  const subsetLine = capsLine("const n = t.solids.shape.length;");
  let table: { t: SolidTable; solids: SolidTable["solids"] } | null = null;
  return {
    counts,
    table(t: SolidTable) {
      const solids = t.solids;
      Object.defineProperty(t, "solids", {
        configurable: true,
        enumerable: true,
        get() {
          const at = /^\s+at subsetOf \(.*:(\d+):\d+\)$/m.exec(new Error().stack ?? "");
          if (at && Number(at[1]) === subsetLine && stackNames().has("shownSubset")) counts.subsets++;
          return solids;
        },
      });
      table = { t, solids };
    },
    restore() {
      delete (blobs as { get?: unknown }).get;
      for (const a of spied) delete (a as { forEach?: unknown }).forEach;
      if (table) Object.defineProperty(table.t, "solids", { value: table.solids, writable: true, enumerable: true, configurable: true });
    },
  };
}

/** The step shown is here and measured, and both passes have drawn it (its caps sliced, its colours applied). */
async function shownAt(h: H, vp: ReturnType<typeof viewportOn>["v"], k: number, what: string): Promise<void> {
  await until(() => {
    const s = h.store.get();
    const v = contourView(s);
    const st = h.effects.currentStep();
    const at = s.phase.at;
    if (v.state !== "ready" && v.state !== "element") return false;
    if (v.state === "element" && (st?.element !== v.component.key || !st.gauss)) return false;
    return v.stepMeasured && at?.kind === "results" && at.step === k && st?.step === k && vp.contourApplied === contourShownKey(v) && vp.caps.count > 0;
  }, what);
}

const nodal = (h: H) => h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x" });
function element(h: H, mode: GaussMode): void {
  h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
  h.store.dispatch({ type: "setContourGauss", mode });
}

const zero = (): Counts => Object.fromEntries(SLOTS.map((k) => [k, 0])) as Counts;
const minus = (a: Counts, b: Counts): Counts => Object.fromEntries(SLOTS.map((k) => [k, a[k] - b[k]])) as Counts;

test("VR5-e2: each renderer memo is built once per key change over a scrub with contour and caps on, never per step or per caller", async () => {
  const h = await opened(SOLID, SOLID_RESULTS);
  const T = h.store.get().results!.stages[0]!.time.length;
  assert.ok(T >= 3, `a scrub of ${T} steps`);
  h.store.dispatch({ type: "addClipPlane", normal: [0, 0, -1] });
  h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: -0.5 });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  h.store.dispatch({ type: "setContourRange", range: "step" });
  nodal(h);
  const v0 = contourView(h.store.get());
  assert.equal(v0.state, "ready");
  const spy = countComputes(h, h.blobs.get((v0 as Extract<typeof v0, { state: "ready" }>).nodeIds) as Float64Array);
  // The table is the memo's (one compute, counted); the subset spy sits on it.
  const t = solidTable(h.store.get(), h.blobs);
  assert.ok(!("none" in t), "the model has solid cells to cap");
  assert.equal(solidTable(h.store.get(), h.blobs), t, "the table memo holds it");
  spy.table(t);
  const vp = viewportOn(h);
  const rows: string[] = [];
  try {
    /** One view: set it up, then scrub every step; the computes of the first step and of the rest. */
    const scrub = async (label: string, setup: () => void): Promise<{ first: Counts; rest: Counts }> => {
      const before = { ...spy.counts };
      setup();
      let first = zero();
      const slices = vp.v.caps.slices;
      for (let k = 0; k < T; k++) {
        h.store.dispatch({ type: "setResultStep", step: k });
        await shownAt(h, vp.v, k, `${label} step ${k}`);
        if (k === 0) first = minus(spy.counts, before);
      }
      // Both passes ran at every step: the caps sliced it and the surfaces took its colours.
      assert.ok(vp.v.caps.slices - slices >= T, `${label}: the caps sliced each of the ${T} steps (${vp.v.caps.slices - slices})`);
      const rest = minus(minus(spy.counts, before), first);
      rows.push(`${label}: first step ${JSON.stringify(first)}, steps 2..${T} ${JSON.stringify(rest)}`);
      return { first, rest };
    };
    const want = (got: { first: Counts; rest: Counts }, first: Partial<Counts>, label: string) => {
      assert.deepEqual(got.first, { ...zero(), ...first }, `${label}: computes on entering the view\n${rows.join("\n")}`);
      assert.deepEqual(got.rest, zero(), `${label}: no compute while scrubbing\n${rows.join("\n")}`);
    };
    // The table was built above, before the scrub; nothing else had run.
    assert.deepEqual(spy.counts, { ...zero(), tables: 1 }, "the table memo built once");
    want(await scrub("nodal", () => {}), { nodeColumns: 1, subsets: 1 }, "nodal");
    // The join is asked for by the surfaces and by the caps at every step: built once.
    want(await scrub("element mean", () => element(h, "cell")), { joins: 1, femIds: 1 }, "element mean");
    want(await scrub("element mean averaged at the nodes", () => element(h, "cell_averaged")), { corners: 1 }, "averaged");
    // Back to each view: every key is the one its memo holds.
    want(await scrub("element mean again", () => element(h, "cell")), {}, "element mean again");
    want(await scrub("averaged again", () => element(h, "cell_averaged")), {}, "averaged again");
    // A hidden legend row changes the subset's key and nothing else's: one compute to hide, one to show.
    const row = h.store.get().mesh!.legend.find((e) => e.decl)!.decl!;
    for (const hidden of [true, false]) {
      const before = { ...spy.counts };
      h.store.dispatch({ type: "setHidden", decls: [row], hidden });
      assert.deepEqual(minus(spy.counts, before), { ...zero(), subsets: 1 }, `hidden ${hidden}`);
    }
    // Last: the nodal view needs no join, so this step stays a pure memo-hit scrub. Returning to an element field
    // joins again (VR5-j2); that is pinned in rejoin.test.ts, not here.
    want(await scrub("nodal again", () => nodal(h)), {}, "nodal again");
  } finally {
    vp.off();
    spy.restore();
    h.effects.dispose();
  }
});
