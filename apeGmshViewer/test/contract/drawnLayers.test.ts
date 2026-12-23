// ADR 0145 S3, S4 (D1 "nothing else computes these values", D6 "one rule, one module"; #3408): every overlay that places
// glyphs on elements draws on the elements the mesh draws, and on no other. The expectation is differential: what a
// layer draws when a step deactivates (or the hidden set hides) some elements is what it draws when the other
// mechanism removes the same ones, and less than with all of them. A layer that filters its own way (the springs had
// no filter at all, the load arrows read the hidden list but not the step's element activity, the Gauss-point
// layers read the activation but not the step's) agrees with the mesh for one mechanism and not the other.
//
// The test drives a real (headless) Viewport, as the app does, and replaces the step source with one that adds the
// step's `ON_ELEMENTS/ACTIVE` mask, so it holds on any version of the layers' own sync signatures.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type * as THREE from "three";
import type { StepValues } from "../../src/renderer/contour.ts";
import { solidTable } from "../../src/renderer/caps.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import type { DeclPath, Event } from "../../src/state/types.ts";
import { harness, opened } from "../contour/harness.ts";
import { settle, viewportOver, type Opened } from "./headless.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

/** Glyph instances an arrow layer draws (its cones: one per arrow). */
const arrows = (l: { root: THREE.Object3D; cones: THREE.Mesh }): number => (l.root.visible ? (l.cones.geometry as THREE.InstancedBufferGeometry).instanceCount : 0);
/** Comb bars a loads layer draws. */
const combs = (l: { combs: THREE.LineSegments }): number => (l.combs.visible ? (l.combs.geometry as THREE.InstancedBufferGeometry).instanceCount : 0);

/** The Gauss markers' group: `gauss.root` (renderer/gauss.ts), `gaussGroup` before it. */
const gaussRoot = (vp: Viewport): THREE.Group => {
  const v = vp as unknown as { gauss?: { root: THREE.Group }; gaussGroup?: THREE.Group };
  return (v.gauss?.root ?? v.gaussGroup)!;
};
const gaussPoints = (vp: Viewport): number => {
  const p = gaussRoot(vp).children[0] as THREE.Points | undefined;
  return p?.visible ? p.geometry.getAttribute("position").count : 0;
};

/** Beam segments the line diagram draws: its profile curve is one segment pair per drawn span piece (0 while the layer is off). */
const diagramProfile = (vp: Viewport): number => {
  const l = vp.lineDiagram;
  return l.root.visible ? l.profileLines.geometry.getAttribute("position").count : 0;
};

/** Hinge points drawn (0 while the layer is off). */
const hingePoints = (vp: Viewport): number => {
  const p = vp.hinges.root.children[0] as THREE.Points | undefined;
  return vp.hinges.root.visible && p?.visible ? p.geometry.drawRange.count : 0;
};

/** Triangles the section caps draw (0 while they are hidden or cleared). */
const capTriangles = (vp: Viewport): number => (vp.caps.root.visible ? vp.caps.drawn.reduce((n, c) => n + c.slice.cell.length, 0) : 0);

interface Rig {
  h: Opened;
  v: ReturnType<typeof viewportOver>;
  /** the elements the step deactivates */
  deactivate(paths: readonly DeclPath[]): Promise<void>;
  /** the elements the hidden set hides */
  hide(paths: readonly DeclPath[]): Promise<void>;
  /** every element active and shown */
  reset(): Promise<void>;
  elements(): DeclPath[];
  close(): void;
}

/** A viewport over `h`, its step source adding the mask of the elements `deactivate` names. */
function rigOver(h: Opened, results: boolean): Rig {
  const v = viewportOver(h);
  let off: readonly DeclPath[] = [];
  let tick = 0;
  const idsOf = (paths: readonly DeclPath[]): number[] => {
    const out: number[] = [];
    for (const p of paths) {
      const el = h.store.get().decls[p]?.element;
      if (el?.femId != null) out.push(el.femId);
      for (const m of el?.metas ?? []) out.push(m.tag);
    }
    return out;
  };
  v.viewport.setStepSource(() => {
    const step = h.effects.currentStep() as unknown as StepValues | null;
    const stepNow = step ?? (results ? null : ({ stage: 0, step: 0 } as unknown as StepValues));
    if (!stepNow || off.length === 0) return step;
    const ids = Float64Array.from(new Set(idsOf(Object.values(h.store.get().decls).filter((d) => d.kind === "element").map((d) => d.path))));
    const dead = new Set(idsOf(off));
    return { ...stepNow, elementActive: { ids, active: Uint8Array.from(ids, (id) => (dead.has(id) ? 0 : 1)) } };
  });
  /** An event that reaches every layer's sync without changing what it draws. */
  const nudge = async () => {
    h.store.dispatch({ type: "setNodeSize", size: 6 + (++tick % 2) } as Event);
    await settle(h, v.viewport, "the nudge");
  };
  return {
    h,
    v,
    async deactivate(paths) {
      off = paths;
      await nudge();
    },
    async hide(paths) {
      h.store.dispatch({ type: "showAll" });
      if (paths.length) h.store.dispatch({ type: "setHidden", hidden: true, decls: [...paths] });
      await settle(h, v.viewport, "the hidden set");
    },
    async reset() {
      off = [];
      h.store.dispatch({ type: "showAll" });
      await nudge();
    },
    elements: () => Object.values(h.store.get().decls).filter((d) => d.kind === "element").map((d) => d.path),
    close() {
      v.dispose();
      h.effects.dispose();
      h.host.close();
    },
  };
}

const rigs: Rig[] = [];
after(() => rigs.forEach((r) => r.close()));

async function atLastStep(model: string, results: string, cards: Event[]): Promise<Rig> {
  const h = await opened(fixture(model), fixture(results));
  const rig = rigOver(h, true);
  rigs.push(rig);
  for (const e of cards) h.store.dispatch(e);
  h.store.dispatch({ type: "setDeform", on: true });
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: h.store.get().results!.stages[0]!.time.length - 1 } });
  await settle(h, rig.v.viewport, "the last step");
  return rig;
}

/**
 * The oracle: with some elements removed by the step, by the hidden set, and by both, a layer draws what it draws
 * with the same elements removed the other way, and less than with none removed; with all removed, nothing.
 */
async function agrees(rig: Rig, what: string, draws: () => number, some: readonly DeclPath[]): Promise<void> {
  const all = draws();
  assert.ok(all > 0, `${what}: draws nothing with every element on, so the oracle would be vacuous`);
  await rig.hide(some);
  const hidden = draws();
  await rig.reset();
  await rig.deactivate(some);
  const deactivated = draws();
  await rig.hide(some);
  const both = draws();
  const named = some.length > 3 ? `${some.length} elements (${some[0]} ...)` : some.join(", ");
  assert.ok(hidden < all, `${what}: hiding ${named} removes some of the ${all} drawn (${hidden} left)`);
  assert.equal(deactivated, hidden, `${what}: a step that deactivates ${named} draws ${deactivated}, the hidden set draws ${hidden} (of ${all})`);
  assert.equal(both, hidden, `${what}: hidden and deactivated together draw ${both}, not ${hidden}`);
  await rig.reset();
  await rig.deactivate(rig.elements());
  assert.equal(draws(), 0, `${what}: every element deactivated by the step: nothing is drawn`);
  await rig.reset();
  await rig.hide(rig.elements());
  assert.equal(draws(), 0, `${what}: every element hidden: nothing is drawn`);
  await rig.reset();
  assert.equal(draws(), all, `${what}: shown and active again: as before`);
}

test("#3408: the spring arrows are those of the elements the mesh draws (hidden set and the step's activity)", async () => {
  const rig = await atLastStep("ladruno_springs3d.h5", "ladruno_springs3d.ladruno", [{ type: "setSprings", on: true }]);
  const els = rig.elements();
  assert.equal(els.length, 2);
  await agrees(rig, "springs", () => arrows(rig.v.viewport.springs), [els[0]!]);
});

test("#3408: springs the results ids cannot join to an element still draw under a hidden set, and the card counts them", async () => {
  const rig = await atLastStep("ladruno_springs3d.h5", "ladruno_springs3d.ladruno", [{ type: "setSprings", on: true }]);
  const { h, v } = rig;
  const all = arrows(v.viewport.springs);
  assert.ok(all > 0);
  const real = h.effects.currentStep() as unknown as StepValues;
  v.viewport.setStepSource(() => {
    const step = h.effects.currentStep() as unknown as StepValues | null;
    const sp = step?.springs;
    return sp?.elementIds ? ({ ...step, springs: { ...sp, elementIds: Float64Array.from(sp.elementIds, (id) => id + 1000) } } as unknown as StepValues) : step;
  });
  assert.ok(real);
  await rig.hide(rig.elements());
  assert.equal(arrows(v.viewport.springs), all, "every element hidden, but no spring joins one: all still draw");
  assert.equal(h.store.get().springs.unjoined, 2, "and the card counts them");
  await rig.reset();
});

test("#3408: the load arrows are those of the elements the mesh draws (the step's activity, not only the hidden list)", async () => {
  const h = harness();
  assert.ok(await h.effects.open(fixture("loads3d.h5")));
  const rig = rigOver(h as unknown as Opened, false);
  rigs.push(rig);
  h.store.dispatch({ type: "setLoads", on: true, showNodalForces: false, showNodalMoments: false, showSp: false } as Event);
  await settle(h as unknown as Opened, rig.v.viewport, "the loads");
  // A group's elements: the Slab group's.
  const slab = rig.elements().filter((p) => h.store.get().decls[p]?.element?.groups.some((g) => g.endsWith("/Slab")));
  assert.ok(slab.length > 0 && slab.length < rig.elements().length, "the Slab group is some of the elements");
  await agrees(rig, "loads", () => arrows(rig.v.viewport.loads) + combs(rig.v.viewport.loads), slab);
});

test("S3: the principal arrows are those of the elements the mesh draws", async () => {
  const rig = await atLastStep("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setPrincipal", on: true }]);
  await agrees(rig, "principal", () => arrows(rig.v.viewport.principal), rig.elements().slice(0, 2));
});

test("S3: the crack discs are those of the elements the mesh draws", async () => {
  const rig = await atLastStep("ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno", [{ type: "setCracks", on: true, minOpening: 1e-3 }]);
  const draws = () => rig.v.viewport.cracks.drawn.discs;
  // The cracked brick: the element whose hiding removes discs.
  const all = draws();
  let cracked: DeclPath | null = null;
  for (const p of rig.elements()) {
    await rig.hide([p]);
    if (draws() < all) cracked = p;
  }
  await rig.reset();
  assert.ok(cracked, "some element carries the discs");
  await agrees(rig, "cracks", draws, [cracked]);
});

test("S3: the Gauss markers are those of the elements the mesh draws", async () => {
  const rig = await atLastStep("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setGaussPoints", on: true }]);
  await agrees(rig, "gauss", () => gaussPoints(rig.v.viewport), rig.elements().slice(0, 2));
});

test("S4 (#3408): the line diagram is that of the elements the mesh draws", async () => {
  // ladruno_frame3d: the Girder beams carry stations; the columns and slabs stay on in every comparison.
  const rig = await atLastStep("ladruno_frame3d.h5", "ladruno_frame3d.ladruno", [{ type: "setLineDiagram", on: true }]);
  const beams = rig.elements().filter((p) => rig.h.store.get().decls[p]?.element?.groups.some((g) => g.endsWith("/Girder")));
  assert.ok(beams.length > 0 && beams.length < rig.elements().length, "the Girder group is some of the elements");
  await agrees(rig, "line diagram", () => diagramProfile(rig.v.viewport), beams);
});

test("the hinge points are those of the elements the mesh draws, and a storey not yet built has none", async () => {
  const rig = await atLastStep("office_building.h5", "office_building.ladruno", [{ type: "setHinges", on: true }]);
  const { h, v } = rig;
  const inGroup = (g: string) => rig.elements().filter((p) => h.store.get().decls[p]?.element?.groups.some((x) => x.endsWith(`/${g}`)));
  await agrees(rig, "hinges", () => hingePoints(v.viewport), inGroup("Columns_1"));
  // Two hinges a column: the third storey's columns arrive with the second stage.
  const [one, two, three] = [1, 2, 3].map((k) => inGroup(`Columns_${k}`).length) as [number, number, number];
  assert.ok(three > 0);
  assert.equal(hingePoints(v.viewport), 2 * (one + two), "stage two_storeys: the hinges of two storeys");
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } });
  await settle(h, v.viewport, "the third storey");
  assert.equal(hingePoints(v.viewport), 2 * (one + two + three), "stage third_storey: and the third's");
});

test("S5 (#3408): the section caps are those of the elements the mesh draws", async () => {
  // contour_staged: a column of solid hexes, cut by x = 0.5.
  const rig = await atLastStep("contour_staged.h5", "contour_staged.results.h5", [{ type: "addClipPlane", normal: [1, 0, 0] }]);
  const { h, v } = rig;
  h.store.dispatch({ type: "setClipOffset", id: h.store.get().clip.planes.at(-1)!.id, offset: 0.5 });
  await settle(h, v.viewport, "the plane");
  // Elements the plane cuts. A step's mask names elements by fem id or by OpenSees tag, so deactivating one deactivates
  // whichever element has its tag as an id (and the other way round): the set hidden is taken closed under that rule,
  // so that the hidden set and the step's mask remove the same elements.
  const table = solidTable(h.store.get(), h.blobs);
  assert.ok(!("none" in table));
  const cut = [...new Set(v.viewport.caps.drawn[0]!.slice.cell)].map((c) => table.decl[c]!);
  const decls = h.store.get().decls;
  const keys = (p: DeclPath) => [decls[p]!.element!.femId!, ...decls[p]!.element!.metas.map((m) => m.tag)];
  let some: DeclPath[] = cut.slice(0, 1);
  for (;;) {
    const ids = new Set(some.flatMap(keys));
    const next = rig.elements().filter((p) => keys(p).some((k) => ids.has(k)));
    if (next.length === some.length) break;
    some = next;
  }
  assert.ok(some.length > 1 && some.length < rig.elements().length, `the closed set is some of the ${rig.elements().length} elements (${some.length})`);
  await agrees(rig, "caps", () => capTriangles(v.viewport), some);
});
