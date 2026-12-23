// O7, incremental cost (ADR 0145 D7), on a real `Viewport` driven through `onState` in Node (test/contract/headless.ts):
// per gesture, on every fixture the scene oracles walk, what each registered layer (src/renderer/layers/registry.ts)
// cost and how many frames were asked for.
//
// - builds and updates: how the registry synced each layer. A layer builds when a structure read of its spec was
//   replaced, and updates in place when only its cursor reads were (the step on screen and its data, the deformed
//   positions: ADR 0145 D2, ADR 0098 A4.2).
// - allocations: the buffers a layer attached to a geometry while it synced (`setAttribute`, `setIndex`). An update in
//   place writes into the buffers it has; a new buffer is a rebuild, whatever the registry called it.
// - idle frames: frames asked for while the scene drawn had not changed since the last frame (ADR 0145 D4).
//
// The rules, each with the fix its message names:
//
// R1 scrub (one step within the stage, read to the end): no layer builds, and no layer allocates.
// R2 deform-scale drag (three ticks, then settled): no layer builds, and no layer allocates.
// R3 orbit (five turns of the navigator, the camera written back): no layer syncs or allocates.
// R4 hide a group: a layer that reads neither the drawn set nor the hidden list does not sync.
// R5 a card switched off, then on: no other layer builds.
// R6 a UI-only event (`setSelectThrough`): no layer syncs, and no frame is asked for.
// R7 every gesture but the orbit (the camera is outside the scene digest): no idle frame.
//
// What fails today and is not this slice's to fix is in ALLOCATES (a layer that still rebuilds its buffers on a cursor
// update), which may only shrink: an entry no run observes fails, as scene.test.ts's KNOWN does. The self-tests at the
// end plant each mutation the rules exist to catch (a cursor read declared as structure, an update that allocates, a
// frame asked for on every change, a layer that reads UI state) and assert the rule names it.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LAYER_SPECS } from "../../src/renderer/layers/registry.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, tick, withThemeTarget } from "../contour/harness.ts";
import { BASELINE } from "./baseline.ts";
import { LARGE } from "./largeModel.ts";
import { sceneOf, settle, viewportOver, type Opened } from "./headless.ts";
import { digest, snapshot } from "./sceneSnapshot.ts";
import { thick } from "./shellThickness.ts";

type LayerName = keyof typeof LAYER_SPECS;
const NAMES = Object.keys(LAYER_SPECS) as LayerName[];

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

const path = (name: string) => (/[\\/]/.test(name) ? name : fixture(name));

/** scene.test.ts's fixtures (the reactions set aside: it is written per run), so every registered layer draws on one. */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno"],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
  ["office_building.h5", "office_building.ladruno"],
  ...LARGE,
];

/** Every registered card on, the deformed shape and its ghost, a section plane (the caps) and the first step: the state each gesture starts from. */
const SETUP: Event[] = [
  ...Object.values(LAYER_SPECS).flatMap((spec): Event[] => (spec.card ? [{ type: spec.card, on: true } as Event] : [])),
  { type: "setDeform", on: true },
  { type: "setReferenceGhost", on: true },
  { type: "addClipPlane", normal: [1, 0, 0] },
  { type: "setClipOffset", id: "plane-1", offset: 0.5 },
  { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
];

/**
 * Layers that still allocate new buffers on a cursor update, and why: may only shrink. Each entry names the gesture
 * and the layer exactly as the failure does; an entry no run observes fails (it was fixed: delete it, here and in scripts/adr0145-baseline.json
 * `allocates`, which names the cases: a new one is a maintainer gate).
 */
const ALLOCATES: readonly { case: string; reason: string }[] = [
  {
    case: "R1 scrub: caps allocated",
    reason: "the caps re-slice the deformed solids each step: a new polygon per cut, its vertex count following the deformation, and LineSegments2's outline (setPositions makes its buffers); an in-place slice is a follow-up to ADR 0145 S7a",
  },
  { case: "R2 scale: caps allocated", reason: "as R1 scrub: the deform scale moves the solids each cap slices" },
  {
    case: "R1 scrub: cracks allocated",
    reason: "a step with another number of cracked points draws another number of vertices: writeVertices reuses a buffer at its exact size only, so an attribute never holds stale vertices past the ones drawn",
  },
];

// ---------------------------------------------------------------------------
// The spies: which layer is syncing, how the registry synced it, what it allocated.

/** the layer whose sync is running, or null */
let syncing: LayerName | null = null;
const allocations = new Map<LayerName, number>();
for (const proto of [THREE.BufferGeometry.prototype]) {
  for (const k of ["setAttribute", "setIndex"] as const) {
    const orig = proto[k] as (...a: unknown[]) => unknown;
    (proto as unknown as Record<string, unknown>)[k] = function (this: unknown, ...a: unknown[]) {
      if (syncing) allocations.set(syncing, (allocations.get(syncing) ?? 0) + 1);
      return orig.apply(this, a);
    };
  }
}

/** Which layer a buffer allocation belongs to: each spec's sync, wrapped (the registry reads `sync` off the spec per pass). */
for (const name of NAMES) {
  const spec = LAYER_SPECS[name] as { sync: (...a: unknown[]) => void };
  const orig = spec.sync;
  spec.sync = (...a: unknown[]) => {
    const was = syncing;
    syncing = name;
    try {
      return orig(...a);
    } finally {
      syncing = was;
    }
  };
}

interface Cost {
  builds: Partial<Record<LayerName, number>>;
  updates: Partial<Record<LayerName, number>>;
  allocations: Partial<Record<LayerName, number>>;
  frames: number;
  idle: number;
}

const record = (m: Map<LayerName, number>) => Object.fromEntries([...m].filter(([, n]) => n > 0)) as Partial<Record<LayerName, number>>;
/** The registry's builds and updates (LayerSet.tally) since `from`, by layer. */
const since = (v: Viewport, from: Record<LayerName, { build: number; update: number }>, kind: "build" | "update") =>
  record(new Map(NAMES.map((n) => [n, v.layers.tally[n][kind] - from[n][kind]])));
const tallyOf = (v: Viewport) => Object.fromEntries(NAMES.map((n) => [n, { ...v.layers.tally[n] }])) as Record<LayerName, { build: number; update: number }>;

// ---------------------------------------------------------------------------

type Rig = { h: Opened; v: ReturnType<typeof viewportOver>; watch: () => void; lastDrawn: () => string | null };

const rigs: Rig[] = [];
after(() => {
  for (const { h, v } of rigs) {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
});

async function rig(model: string, results: string): Promise<Rig> {
  const h = withThemeTarget(await opened(path(model), path(results)));
  const v = viewportOver(h);
  const scene = sceneOf(v.viewport);
  let lastDrawn: string | null = null;
  v.renderer.onRender = (s) => {
    if (s === scene) lastDrawn = digest(snapshot(scene));
  };
  const r: Rig = { h, v, watch: () => {}, lastDrawn: () => lastDrawn };
  rigs.push(r);
  for (const e of SETUP) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup", () => v.frames.flush());
  await tick();
  v.frames.flush();
  return r;
}

/** Run one gesture (events dispatched in order, or an action) to its settled end, and what it cost. */
async function measure(r: Rig, what: string, gesture: Event[] | (() => void)): Promise<Cost> {
  const { h, v } = r;
  const scene = sceneOf(v.viewport);
  const from = tallyOf(v.viewport);
  allocations.clear();
  let frames = 0, idle = 0;
  const look = () => {
    if (v.frames.pending) {
      frames++;
      if (digest(snapshot(scene)) === r.lastDrawn()) idle++;
    }
    v.frames.flush();
  };
  const off = h.store.subscribe(() => look());
  try {
    if (typeof gesture === "function") {
      gesture();
      look();
    } else for (const e of gesture) h.store.dispatch(e);
    await settle(h, v.viewport, what, look);
    // The viewport's own follow-up dispatches (a layer's report, the camera write-back) run in later tasks.
    for (let i = 0; i < 3; i++) {
      await tick();
      look();
    }
  } finally {
    off();
  }
  return { builds: since(v.viewport, from, "build"), updates: since(v.viewport, from, "update"), allocations: record(allocations), frames, idle };
}

const groupsOf = (s: State): string[] => Object.values(s.decls).filter((d) => d.kind === "physical_group").map((d) => d.path);
const reads = (name: LayerName): readonly string[] => [...LAYER_SPECS[name].reads, ...LAYER_SPECS[name].uses];

/** Each failure's case: the rule, the fixture, the gesture and the layer. Matched against ALLOCATES. */
const observed = new Set<string>();
let ran = 0;

/** Every rule over one rig's gestures; the failures, each naming its fix. */
async function o7(r: Rig, results: string, report: (gesture: string, c: Cost) => void): Promise<string[]> {
    const failures: string[] = [];
    const allocated = (rule: string, gesture: string, c: Cost) => {
      for (const [layer, n] of Object.entries(c.allocations)) {
        const k = `${rule} ${gesture}: ${layer} allocated`;
        observed.add(k);
        if (!ALLOCATES.some((a) => a.case === k)) failures.push(`${k} ${n} buffers on a cursor update: write into the buffers it has (an update in place), or list it in ALLOCATES with the issue`);
      }
    };
    const built = (rule: string, gesture: string, c: Cost) => {
      for (const [layer, n] of Object.entries(c.builds))
        failures.push(`${rule} ${gesture}: ${layer} built ${n} times; a read the ${gesture} moves is declared as structure (name it in the spec's \`cursor\`)`);
    };
    const quiet = (rule: string, gesture: string, c: Cost) => {
      if (c.idle > 0) failures.push(`${rule} ${gesture}: ${c.idle} of ${c.frames} frames asked for with the scene unchanged (ADR 0145 D4: a frame only when the scene digest differs)`);
    };
    const s = r.h.store.get();
    const at = s.phase.at;
    assert.ok(at?.kind === "results", `${results}: the setup shows a results step`);
    const steps = s.results!.stages[at.stage]!.time.length;
    assert.ok(steps >= 2, `${results}: a stage with at least two steps`);

    // R1 scrub.
    const scrub = await measure(r, "scrub", [{ type: "setResultStep", step: (at.step + 1) % steps }]);
    report("scrub", scrub);
    built("R1", "scrub", scrub);
    allocated("R1", "scrub", scrub);
    quiet("R7", "scrub", scrub);

    // R2 deform-scale drag.
    const scale0 = r.h.store.get().deform.scale;
    const drag = await measure(r, "scale", [1.25, 1.5, 1.75].map((k): Event => ({ type: "setDeformScale", scale: scale0 * k })));
    report("scale", drag);
    built("R2", "scale", drag);
    allocated("R2", "scale", drag);
    quiet("R7", "scale", drag);

    // R3 orbit.
    const pivot = new THREE.Vector3(...(r.h.store.get().mesh!.center as [number, number, number]));
    const orbit = await measure(r, "orbit", () => {
      for (let i = 0; i < 5; i++) {
        r.v.viewport.nav.orbit(pivot, 0.05, 0.01);
        r.v.frames.flush();
      }
    });
    report("orbit", orbit);
    for (const layer of new Set([...Object.keys(orbit.builds), ...Object.keys(orbit.updates)])) failures.push(`R3 orbit: ${layer} synced; the camera is outside every layer's reads`);
    for (const [layer, n] of Object.entries(orbit.allocations)) failures.push(`R3 orbit: ${layer} allocated ${n} buffers`);

    // R4 hide a group.
    const group = groupsOf(r.h.store.get())[0];
    if (group) {
      const hide = await measure(r, "hide", [{ type: "setHidden", hidden: true, decls: [group] }]);
      report("hide", hide);
      for (const layer of NAMES) {
        const touched = (hide.builds[layer] ?? 0) + (hide.updates[layer] ?? 0);
        const follows = reads(layer).some((p) => p === "drawn" || p === "visibility" || p === "visibility.hidden" || p === "positions" || p === "points");
        if (touched && !follows) failures.push(`R4 hide: ${layer} synced ${touched} times, and it reads neither the drawn set nor the hidden list`);
      }
      quiet("R7", "hide", hide);
      const show = await measure(r, "show", [{ type: "setHidden", hidden: false, decls: [group] }]);
      quiet("R7", "show", show);
    }

    // R5 each card off, then on.
    for (const name of NAMES) {
      const card = LAYER_SPECS[name].card;
      if (!card) continue;
      for (const on of [false, true]) {
        const gesture = `${card} ${on ? "on" : "off"}`;
        const c = await measure(r, gesture, [{ type: card, on } as Event]);
        for (const [layer, n] of Object.entries(c.builds)) if (layer !== name) failures.push(`R5 ${gesture}: ${layer} built ${n} times; only ${name} changed`);
        quiet("R7", gesture, c);
      }
    }

    // R6 a UI-only event.
    const ui = await measure(r, "setSelectThrough", [{ type: "setSelectThrough", on: !r.h.store.get().selection.through }]);
    report("setSelectThrough", ui);
    for (const layer of new Set([...Object.keys(ui.builds), ...Object.keys(ui.updates)])) failures.push(`R6 setSelectThrough: ${layer} synced; the event draws nothing`);
    if (ui.frames) failures.push(`R6 setSelectThrough: ${ui.frames} frames asked for; the event draws nothing`);
    return failures;
}

for (const [model, results] of FIXTURES) {
  test(`O7 ${results.split(/[\\/]/).pop()}: builds, updates, allocations and frames per gesture`, async (t) => {
    const failures = await o7(await rig(model, results), results, (gesture, c) => t.diagnostic(`${gesture}: ${JSON.stringify(c)}`));
    ran++;
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

test("O7 contour_nodata.results.h5 on stage erect (ADR 0145 S8a): the missing-displacement markers follow a scrub and a scale in place, under every rule", async (t) => {
  // No fixture above draws a node with no displacement; stage erect draws Top, whose own nodes have none.
  const r = await rig("contour_nodata.h5", "contour_nodata.results.h5");
  r.h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } });
  await settle(r.h, r.v.viewport, "stage erect", () => r.v.frames.flush());
  r.v.frames.flush();
  const markers = r.v.viewport.missingMarkers.root;
  assert.ok(markers.visible && markers.children.length > 0, "stage erect draws the missing-displacement markers");
  const synced: Partial<Record<string, number>> = {};
  const failures = await o7(r, "contour_nodata.results.h5 (erect)", (gesture, c) => {
    t.diagnostic(`${gesture}: ${JSON.stringify(c)}`);
    synced[gesture] = c.updates.missingMarkers ?? 0;
  });
  assert.ok((synced["scrub"] ?? 0) > 0 && (synced["scale"] ?? 0) > 0, `the scrub and the scale updated the markers: ${JSON.stringify(synced)}`);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O7 ladruno_quad2d (ADR 0145 S8b): the node markers and the Gauss points follow a scrub and a scale in place, under every rule", async (t) => {
  // Every card is on in SETUP, so the node markers and the Gauss points sync on each gesture: a step and a scale drag
  // replace only the positions (and the stations), an update that writes the buffer it has.
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno");
  assert.ok(r.v.viewport.nodes.root.visible && r.v.viewport.nodes.root.children.length > 0, "the node markers are drawn");
  const synced: Record<string, { nodes: number; gauss: number }> = {};
  const failures = await o7(r, "ladruno_quad2d.ladruno", (gesture, c) => {
    t.diagnostic(`${gesture}: ${JSON.stringify(c)}`);
    synced[gesture] = { nodes: c.updates.nodes ?? 0, gauss: c.updates.gauss ?? 0 };
  });
  for (const g of ["scrub", "scale"]) assert.ok(synced[g]!.nodes > 0 && synced[g]!.gauss > 0, `${g} updated the node markers and the Gauss points: ${JSON.stringify(synced[g])}`);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O7 ladruno_quad2d with a selection (ADR 0145 S8c): the faces, their edges and the highlight follow a scrub and a scale in place, under every rule", async (t) => {
  // SETUP selects nothing, so the highlight draws nothing in the runs above: two elements and two nodes selected here,
  // a step and a scale drag move the highlight's fill, outline and points through the buffers it has.
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno");
  const elements = r.h.store.get().mesh!.elements.filter((p) => p in r.h.store.get().decls).slice(0, 2);
  r.h.store.dispatch({ type: "selectNodes", tags: [1, 2], mode: "replace" });
  r.h.store.dispatch({ type: "selectDecls", decls: elements });
  await settle(r.h, r.v.viewport, "the selection", () => r.v.frames.flush());
  r.v.frames.flush();
  assert.ok(r.v.viewport.highlight.shows, "the selection is highlighted");
  const synced: Record<string, Partial<Record<string, number>>> = {};
  const failures = await o7(r, "ladruno_quad2d.ladruno (selection)", (gesture, c) => {
    t.diagnostic(`${gesture}: ${JSON.stringify(c)}`);
    synced[gesture] = { surfaces: c.updates.surfaces ?? 0, edges: c.updates.edges ?? 0, highlight: c.updates.highlight ?? 0 };
  });
  for (const g of ["scrub", "scale"]) for (const l of ["surfaces", "edges", "highlight"]) assert.ok((synced[g]![l] ?? 0) > 0, `${g} updated ${l}: ${JSON.stringify(synced[g])}`);
  assert.deepEqual(failures, [], failures.join("\n"));
});

// ADR 0145 S8c: SETUP does not extrude the frames, and the three below carry no shell thickness of their own, so the runs above draw neither
// the frames nor the slab. Then coloured by the contour: a scrub writes their ramp coordinates too. That scrub is
// held on these layers alone: the caps read the whole contour slice as structure, so they build at each measured step.
for (const [model, setup, draws] of [
  ["ladruno_hinges3d", [{ type: "toggleExtrudeFrames", on: true }], { extrudedFrames: ["frameFaces", "frameEdges"], offsets: ["offsetLines", "offsetJoints"] }],
  ["deform_2d", [{ type: "toggleExtrudeFrames", on: true }], { extrudedFrames: ["frameFaces", "frameEdges"], lines: ["lines"], surfaces: ["faces"] }],
  ["ladruno_shells3d", [{ type: "toggleExtrudeFrames", on: true }], { surfaces: ["faces", "shellSlab", "shellSlabEdges"] }],
] as [string, Event[], Partial<Record<LayerName, string[]>>][]) {
  test(`O7 ${model}, frames extruded (ADR 0145 S8c): ${Object.values(draws).flat().join(", ")} follow a scrub and a scale in place, under every rule`, async (t) => {
    const shim = model === "ladruno_shells3d" ? thick(200) : null;
    try {
      const r = await rig(`${model}.h5`, `${model}.ladruno`);
      for (const e of setup) r.h.store.dispatch(e);
      await settle(r.h, r.v.viewport, "the setup", () => r.v.frames.flush());
      await tick();
      r.v.frames.flush();
      const names = Object.keys(draws) as LayerName[];
      for (const l of names) assert.deepEqual(r.v.viewport[l].root.children.map((o) => o.name), draws[l], `${l} draws them`);
      const synced: Record<string, Partial<Record<LayerName, number>>> = {};
      const failures = await o7(r, `${model}.ladruno (extruded)`, (gesture, c) => {
        t.diagnostic(`${gesture}: ${JSON.stringify(c)}`);
        synced[gesture] = c.updates;
      });
      for (const g of ["scrub", "scale"]) for (const l of names) assert.ok((synced[g]![l] ?? 0) > 0, `${g} updated ${l}: ${JSON.stringify(synced[g])}`);
      assert.deepEqual(failures, [], failures.join("\n"));
      r.h.store.dispatch({ type: "setColourBy", by: "contour" });
      await settle(r.h, r.v.viewport, "the contour", () => r.v.frames.flush());
      const shown = r.v.viewport.contourApplied;
      const c = await measure(r, "contour scrub", [{ type: "setResultStep", step: 0 }]);
      assert.ok(shown && r.v.viewport.contourApplied && r.v.viewport.contourApplied !== shown, "the scrub shows another step's colours");
      for (const l of names) assert.deepEqual([c.builds[l], c.allocations[l], (c.updates[l] ?? 0) > 0], [undefined, undefined, true], `contour scrub: ${l} updates in place`);
    } finally {
      shim?.off();
    }
  });
}

// ---------------------------------------------------------------------------
// The self-tests: each mutation O7 exists to catch, planted on one fixture, and the rule that names it.

type Spec = (typeof LAYER_SPECS)[LayerName];
const specs = LAYER_SPECS as unknown as Record<LayerName, Spec>;

/** O7 over hinges3d with `layer`'s spec replaced (the viewport made after it, so its registry takes it), then restored. */
async function planted(layer: LayerName, replace: (spec: Spec) => Spec, onViewport: (v: Viewport) => void = () => {}): Promise<string> {
  const was = specs[layer];
  specs[layer] = replace(was);
  try {
    const r = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
    onViewport(r.v.viewport);
    return (await o7(r, "planted", () => {})).join("\n");
  } finally {
    specs[layer] = was;
  }
}

test("O7 self-test: a cursor read declared as structure makes a scrub build (R1)", async () => {
  const out = await planted("hinges", (spec) => ({ ...spec, cursor: [] }));
  assert.match(out, /R1 scrub: hinges built \d+ times; a read the scrub moves is declared as structure/);
  assert.match(out, /R2 scale: hinges built/);
});

test("O7 self-test: an update that attaches a new buffer is named (R1, R2)", async () => {
  const out = await planted("hinges", (spec) => ({
    ...spec,
    sync: (...a: Parameters<Spec["sync"]>) => {
      const changed = (spec.sync as (...b: unknown[]) => boolean)(...a);
      const was = syncing;
      syncing = "hinges";
      try {
        new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
      } finally {
        syncing = was;
      }
      return changed;
    },
  }) as Spec);
  assert.match(out, /R1 scrub: hinges allocated \d+ buffers on a cursor update/);
  assert.match(out, /R2 scale: hinges allocated \d+ buffers on a cursor update/);
});

test("O7 self-test: a frame asked for on every state change is named (R6, R7)", async () => {
  const out = await planted(
    "hinges",
    (spec) => spec,
    (v) => {
      const vp = v as unknown as { onState: (...a: unknown[]) => void; requestRender: () => void };
      const onState = vp.onState;
      vp.onState = (...a: unknown[]) => {
        onState.apply(vp, a);
        vp.requestRender();
      };
    },
  );
  assert.match(out, /R6 setSelectThrough: \d+ frames asked for; the event draws nothing/);
  assert.match(out, /R7 scrub: \d+ of \d+ frames asked for with the scene unchanged/);
});

test("O7 self-test: a layer that declares a read of UI state syncs on a UI-only event (R6)", async () => {
  const out = await planted("hinges", (spec) => ({ ...spec, reads: [...spec.reads, "selection.through"] }) as Spec);
  assert.match(out, /R6 setSelectThrough: hinges synced; the event draws nothing/);
});

test("ALLOCATES' cases are the ones scripts/adr0145-baseline.json `allocates` names", () => {
  assert.deepEqual(ALLOCATES.map((a) => a.case).sort(), [...BASELINE.allocates].sort(), "delete there the case that went; a new one is a maintainer gate (ADR 0145 D8)");
});

test("ALLOCATES only shrinks: every entry is still observed", (t) => {
  if (ran < FIXTURES.length) return t.skip("the O7 tests did not all run (a name filter?)");
  const stale = ALLOCATES.filter((a) => !observed.has(a.case));
  assert.deepEqual(stale.map((a) => a.case), [], "fixed: delete these from ALLOCATES");
});

