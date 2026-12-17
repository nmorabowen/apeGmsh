// ADR 0143 S4 (review of #3396): which planes cut the building overlay's lines,
// beside F-EXEMPT and G-EXEMPT, through the real `SectionClip.beforeRender`.
//
// - O-ROUTE: a building view's lines go to the datums' set, never the set cut
//   like the model (`buildingOverlay.ts`, the `g.exempt` routing in `frame`);
// - O-USER: the datums are cut by the section planes alone, never by the
//   view's own cut (the coordinator's ruling on #3396: `SectionClip.userPlanes`);
// - O-LABEL: a label whose point is cut away is not drawn: over the full model
//   against every plane, on a view's datums against the section planes alone;
// - O-TRACE: S3's level traces are cut like the datums, by the section planes
//   alone (ruling 2 extended on #3396), so a trace's tag drops with its trace.
//
// The registration: levels Base 0, L1 4, L2 7, Roof 10; family X (A, B, C at
// y = 0, 3, 6, x from 0 to 10), family Y (1, 2 at x = 2, 8, y from -1 to 7),
// and S2 at 30 degrees from (1, 1). The camera looks straight down at it.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { BuildingMarks } from "../../src/renderer/buildingMarks.ts";
import { BuildingOverlay } from "../../src/renderer/buildingOverlay.ts";
import { SectionClip } from "../../src/renderer/clip.ts";
import { buildingState } from "../../src/state/building.ts";
import { bandCut, levelPlane, type Box } from "../../src/state/clip.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import type { BuildingState, BuildingView, ClipState, MeshInfo } from "../../src/state/types.ts";

const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
const B = buildingState({
  status: "ready",
  version: "1",
  registration: {
    up: "+z",
    tol: 1e-3,
    levels: [{ name: "Base", elevation: 0 }, { name: "L1", elevation: 4 }, { name: "L2", elevation: 7 }, { name: "Roof", elevation: 10 }],
    grids: [
      { name: "A", family: "X", p0: [0, 0], p1: [10, 0] },
      { name: "B", family: "X", p0: [0, 3], p1: [10, 3] },
      { name: "C", family: "X", p0: [0, 6], p1: [10, 6] },
      { name: "1", family: "Y", p0: [2, -1], p1: [2, 7] },
      { name: "2", family: "Y", p0: [8, -1], p1: [8, 7] },
      { name: "S2", family: "S", p0: [1, 1], p1: [1 + 10 * C30, 1 + 10 * S30] },
    ],
  },
}) as Extract<BuildingState, { status: "ready" }>;
const BOX: Box = { lo: [0, 0, 0], hi: [10, 6, 10] };
const view = (p: Partial<BuildingView>): BuildingView => ({ story: null, plan: null, grid: null, depth: null, offset: 0, otherSide: false, ...p });
const FULL = { left: 0, top: 0, right: 800, bottom: 600 };

/** Straight down at the registration: 50 px a metre, x right, y up the screen. */
function topCamera(): THREE.OrthographicCamera {
  const cam = new THREE.OrthographicCamera(-8, 8, 6, -6, 0.1, 100);
  cam.position.set(5, 3, 50);
  cam.up.set(0, 1, 0);
  cam.lookAt(5, 3, 0);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();
  return cam;
}

/** A clip slice with one section plane, x = 5: unflipped it keeps x >= 5, flipped x <= 5; and `cuts`, the building cuts. */
function sectionAtX5(flipped: boolean, extra: Partial<ClipState> = {}): ClipState {
  let s = reduce({ ...initialState, mesh: { center: [5, 3, 5] } as unknown as MeshInfo }, { type: "addClipPlane", normal: [1, 0, 0] });
  s = reduce(s, { type: "setClipOffset", id: "plane-1", offset: 5 });
  if (flipped) s = reduce(s, { type: "setClipFlipped", id: "plane-1", flipped: true });
  return { ...s.clip, ...extra };
}

/** Story 1's band (Base to L1): it discards z below Base + tol, where the story's grid lines lie. */
const STORY_1: Partial<ClipState> = { references: [levelPlane("Base", 0), levelPlane("L1", 4)], cuts: [bandCut("story:1", levelPlane("Base", 0), levelPlane("L1", 4), 1e-3)] };

/** The visible line materials under a layer's root. */
function visibleMaterials(ov: { root: THREE.Object3D }): THREE.Material[] {
  const out: THREE.Material[] = [];
  ov.root.traverseVisible((o) => {
    const m = (o as THREE.Mesh).material as THREE.Material | undefined;
    if ((o as THREE.Mesh).isMesh && m) out.push(m);
  });
  return out;
}

test("O-ROUTE: a building view's lines are its datums, never the set cut like the model, by its own cut or another plane", () => {
  const ov = new BuildingOverlay();
  const clip = new SectionClip();
  clip.sync(sectionAtX5(false));
  assert.equal(clip.planes.length, 1);
  ov.sync(view({ story: 1 }), false, B, BOX);
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  clip.beforeRender(ov.root);
  const seen = visibleMaterials(ov);
  assert.ok(seen.length > 0, "the story draws its grid lines");
  for (const m of seen) assert.notEqual(m.clippingPlanes, clip.planes, "a story's grid line carries the planes the model is cut by");
  ov.dispose();
});

test("O-USER: a view's datums are cut by the section planes alone, never by the view's own cut; the model by both", () => {
  const clip = new SectionClip();
  clip.sync(sectionAtX5(false, STORY_1));
  // The one array holds the section plane and the band's two; the datums' holds the section plane alone.
  assert.equal(clip.planes.length, 3);
  assert.equal(clip.userPlanes.length, 1);
  assert.deepEqual([clip.userPlanes[0]!.normal.toArray(), clip.userPlanes[0]!.constant], [clip.planes[0]!.normal.toArray(), clip.planes[0]!.constant]);
  const ov = new BuildingOverlay();
  ov.sync(view({ story: 1 }), false, B, BOX);
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  const scene = new THREE.Scene();
  const model = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial());
  scene.add(model, ov.root);
  clip.beforeRender(scene);
  assert.equal(model.material.clippingPlanes, clip.planes, "the model: every plane");
  const seen = visibleMaterials(ov);
  assert.ok(seen.length > 0);
  for (const m of seen) assert.equal(m.clippingPlanes, clip.userPlanes, "a datum: the section planes alone");
  // A plane change moves the arrays in place: the materials need no re-stamp.
  clip.sync(sectionAtX5(true, STORY_1));
  assert.equal(clip.beforeRender(scene), 0);
  assert.equal(clip.userPlanes[0]!.normal.x, -1, "flipped in place");
  ov.dispose();
});

test("O-LABEL (Show grid): a bubble whose line end, and a tick and tag whose level point, the planes cut away, are not drawn", () => {
  const clip = new SectionClip();
  clip.sync(sectionAtX5(true)); // keeps x <= 5
  assert.ok(clip.clipped(new THREE.Vector3(6, 0, 0), 1e-9) && !clip.clipped(new THREE.Vector3(4, 0, 0), 1e-9), "precondition: the flipped plane discards x > 5");
  const ov = new BuildingOverlay();
  ov.sync(null, true, B, BOX);
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  const L = ov.last!;
  const drawn = new Set(L.bubbles.map((b) => b.key));
  const clipped = new Set(L.missing.filter((m) => m.why === "clipped").map((m) => m.key));
  // x <= 5 kept: A, B, C's left ends, both of 1's (x = 2), S2's start (x = 1).
  for (const k of ["b:A:0", "b:B:0", "b:C:0", "b:1:0", "b:1:1", "b:S2:0"]) assert.ok(drawn.has(k), `${k} kept`);
  // x > 5 cut away: the right ends, both of 2's (x = 8), S2's end.
  for (const k of ["b:A:1", "b:B:1", "b:C:1", "b:2:0", "b:2:1", "b:S2:1"]) assert.ok(clipped.has(k) && !drawn.has(k), `${k} drawn on a cut-away end`);
  // The level rule stands on the screen-rightmost edge, x = 10: cut away, so no tick and no tag.
  assert.deepEqual(L.ticks, []);
  assert.deepEqual(L.tags, []);
  for (const l of ["Base", "L1", "L2", "Roof"]) assert.ok(clipped.has(`t:${l}`), `t:${l}`);
  ov.dispose();
});

test("O-LABEL (a view): the datums' labels drop only where a section plane cuts, never where the view's own cut does", () => {
  const clip = new SectionClip();
  clip.sync(sectionAtX5(false, STORY_1)); // keeps x >= 5, and the band discards z < Base + tol
  assert.ok(clip.clipped(new THREE.Vector3(8, 0, 0), 1e-9), "precondition: the band discards the story's floor, where its grids lie");
  assert.ok(!clip.userClipped(new THREE.Vector3(8, 0, 0), 1e-9) && clip.userClipped(new THREE.Vector3(2, 0, 0), 1e-9));
  const ov = new BuildingOverlay();
  ov.sync(view({ story: 1 }), false, B, BOX);
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  const L = ov.last!;
  const drawn = new Set(L.bubbles.map((b) => b.key));
  const clipped = new Set(L.missing.filter((m) => m.why === "clipped").map((m) => m.key));
  // x >= 5 kept, though the band discards z = 0: no label there drops as cut away (a crowded one may still collide).
  for (const k of ["b:A:1", "b:B:1", "b:C:1", "b:2:0", "b:2:1", "b:S2:1", "t:Base", "t:L1"]) assert.ok(!clipped.has(k), `${k} dropped by the view's own cut`);
  for (const k of ["b:A:1", "b:B:1", "b:2:0", "b:2:1"]) assert.ok(drawn.has(k), `${k} drawn`);
  for (const k of ["b:A:0", "b:B:0", "b:C:0", "b:1:0", "b:1:1", "b:S2:0"]) assert.ok(clipped.has(k) && !drawn.has(k), `${k} drawn on a cut-away end`);
  // The traces' tags hang at their screen-right corners (x = 10), one pixel from above: Base's is drawn, though the band discards z = 0.
  assert.ok(L.tags.some((t) => t.name === "Base"));
  // The plane flipped (keeps x <= 5): the traces' right corners (x = 10) are cut away, and with them, the traces being
  // cut by the section planes too (O-TRACE), neither tag is drawn.
  clip.sync(sectionAtX5(true, STORY_1));
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  assert.deepEqual(ov.last!.tags, []);
  assert.deepEqual(ov.last!.missing.filter((m) => m.key.startsWith("t:")).map((m) => [m.key, m.why]), [["t:Base", "clipped"], ["t:L1", "clipped"]]);
  ov.dispose();
});

test("O-TRACE: a story's level traces are cut by the section planes alone, like the datums; the off-axis mark is SVG, outside the scene", () => {
  const clip = new SectionClip();
  clip.sync(sectionAtX5(false, STORY_1));
  const marks = new BuildingMarks();
  assert.equal(marks.sync(view({ story: 1 }), B, BOX), true);
  const scene = new THREE.Scene();
  const model = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial());
  scene.add(model, marks.root);
  clip.beforeRender(scene);
  assert.equal(model.material.clippingPlanes, clip.planes);
  const seen = visibleMaterials(marks);
  assert.equal(seen.length, 1, "the traces: one line set");
  assert.equal(seen[0]!.clippingPlanes, clip.userPlanes, "a trace: the section planes alone, never the band that would hide its lower level");
  // The band alone: the traces carry an empty set, so nothing of them is cut (S3's exemption, kept for the view's own cut).
  clip.sync({ ...sectionAtX5(false), ...STORY_1, planes: [] });
  clip.beforeRender(scene);
  assert.equal(clip.userPlanes.length, 0);
  assert.equal(seen[0]!.clippingPlanes, clip.userPlanes);
  marks.dispose();
});

test("O-LABEL (pinned, review of #3396): a label's point counts as cut away 1e-3 of the box's diagonal past a plane; within the 1e-6 band it stands", () => {
  const clip = new SectionClip();
  clip.sync(sectionAtX5(true)); // keeps x <= 5
  const past = 1e-3 * Math.hypot(10, 6, 10); // 0.0154 m, far outside the 1e-6 band
  const within = 0.5e-6 * Math.hypot(10, 6, 10); // half the band: a tolerance of 0 would cut it
  const reg = buildingState({
    status: "ready",
    version: "1",
    registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: [{ name: "P", family: "X", p0: [0, 1], p1: [5 + past, 1] }, { name: "Q", family: "X", p0: [0, 4], p1: [5 + within, 4] }] },
  }) as Extract<BuildingState, { status: "ready" }>;
  const ov = new BuildingOverlay();
  ov.sync(null, true, reg, BOX);
  ov.frame(topCamera(), 800, 600, FULL, new THREE.Vector3(5, 3, 0), false, clip);
  const L = ov.last!;
  assert.ok(L.missing.some((m) => m.key === "b:P:1" && m.why === "clipped"), "P's end, 1e-3 of the diagonal past the plane");
  assert.ok(L.bubbles.some((b) => b.key === "b:Q:1"), "Q's end, 0.5e-6 of the diagonal past the plane");
  ov.dispose();
});
