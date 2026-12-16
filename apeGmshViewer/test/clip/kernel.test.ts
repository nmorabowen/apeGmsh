// ADR 0143 S1 (D3, D4): the plane kernel in Node. A section plane as the
// user reference of its own halfspace cut; the clip state resolving section
// planes and building cuts into one list, section planes first, each plane
// keeping the side its cut names (checked against the points a story band
// keeps and cuts); one budget over both, with a notice that names the
// building view's share; and a reference no cut can find raising instead of
// dropping a plane. No app path makes a building cut yet, and the band, slab
// and box builders move to S3 with their first caller, so the reference
// planes and cuts here are written out by hand.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { SectionClip } from "../../src/renderer/clip.ts";
import {
  activeCount, activeCuts, halfSpacesOf, initialClip, isClipped, LIMIT_NOTICE, MAX_ACTIVE_PLANES, reduceClip, userCut, userReference,
} from "../../src/state/clip.ts";
import type { ClipState, Cut, ReferencePlane } from "../../src/state/types.ts";

const keeps = (c: ClipState, p: readonly number[]) => !isClipped(halfSpacesOf(c), p);
const building = (references: ReferencePlane[], cuts: Cut[], extra: Partial<ClipState> = {}): ClipState => ({ ...initialClip, references, cuts, ...extra });
const level = (name: string, elevation: number): ReferencePlane => ({ id: `level:${name}`, source: "level", name, normal: [0, 0, 1], offset: elevation });

/** Two levels 3.5 m apart, the story between them as a band, and grid C (y = 12) as a slab ± 0.3. */
const L1 = level("L1", 3.5), L2 = level("L2", 7);
const C: ReferencePlane = { id: "grid:C", source: "grid", name: "C", normal: [0, 1, 0], offset: 12 };
const STORY: Cut = { id: "story-2", kind: "band", planes: [{ ref: L1.id, offset: 0, side: 1 }, { ref: L2.id, offset: 0, side: -1 }] };
const BOX: Cut = { id: "s2-C", kind: "box", planes: [...STORY.planes, { ref: C.id, offset: -0.3, side: 1 }, { ref: C.id, offset: 0.3, side: -1 }] };

test("a section plane is the user reference of its own halfspace cut", () => {
  const p = { id: "plane-3", normal: [0, 1, 0] as const, offset: 2, flipped: true, active: true, gizmo: true };
  assert.deepEqual(userReference(p), { id: "plane-3", source: "user", name: "plane-3", normal: [0, 1, 0], offset: 2 });
  assert.deepEqual(userCut(p), { id: "plane-3", kind: "halfspace", planes: [{ ref: "plane-3", offset: 0, side: -1 }] });
  assert.deepEqual(userCut({ ...p, flipped: false }).planes[0]!.side, 1);
});

test("D3: a cut keeps the intersection of its planes' sides, each plane its reference moved by its offset", () => {
  const story = building([L1, L2], [STORY]);
  for (const z of [3.5, 5, 7]) assert.ok(keeps(story, [100, -50, z]), `z = ${z} kept, the level planes included`);
  for (const z of [3.499, 7.001]) assert.ok(!keeps(story, [0, 0, z]), `z = ${z} cut`);
  const box = building([L1, L2, C], [BOX]);
  assert.ok(keeps(box, [17, 12.2, 5]), "inside both");
  assert.ok(!keeps(box, [17, 12.2, 8]), "on the grid, the story above");
  assert.ok(!keeps(box, [17, 12.4, 5]), "in the story, beyond the slab's offset");
});

test("halfSpacesOf: section planes first, then each building cut's planes in order; Apply cuts off stamps none", () => {
  const user = { id: "plane-1", normal: [1, 0, 0] as const, offset: 4, flipped: false, active: true, gizmo: true };
  const off = { ...user, id: "plane-2", active: false };
  const c = building([L1, L2], [STORY], { planes: [user, off] });
  assert.deepEqual(activeCuts(c).map((k) => k.id), ["plane-1", "story-2"], "an inactive section plane is no cut");
  assert.deepEqual(halfSpacesOf(c), [
    { normal: [1, 0, 0], constant: -4 },
    { normal: [0, 0, 1], constant: -3.5 },
    { normal: [-0, -0, -1], constant: 7 },
  ]);
  assert.deepEqual(halfSpacesOf({ ...c, applyCuts: false }), []);
  // The renderer stamps that list, and its pick filter reads it.
  const clip = new SectionClip();
  assert.equal(clip.sync(c), true);
  assert.deepEqual(clip.planes.map((p) => [p.normal.toArray(), p.constant]), [[[1, 0, 0], -4], [[0, 0, 1], -3.5], [[-0, -0, -1], 7]]);
  assert.equal(clip.clipped(new THREE.Vector3(5, 0, 5), 0), false);
  assert.equal(clip.clipped(new THREE.Vector3(5, 0, 8), 0), true, "above L2: the band cuts it");
});

test("a cut naming no reference plane raises; two reference planes with one id raise", () => {
  assert.throws(() => halfSpacesOf(building([L1], [STORY])), /no reference plane "level:L2"/);
  assert.throws(() => halfSpacesOf(building([L1, L1, L2], [STORY])), /two reference planes are "level:L1"/);
});

test("D4: section planes and building cuts draw from one budget; the notice names the building view's share", () => {
  let c = building([L1, L2, C], [BOX]);
  assert.equal(activeCount(c), 4);
  const center = [0, 0, 0] as const;
  for (let i = 0; i < MAX_ACTIVE_PLANES - 4; i++) c = reduceClip(c, { type: "addClipPlane", normal: [1, i, 0] }, center);
  assert.equal(activeCount(c), MAX_ACTIVE_PLANES);
  assert.equal(c.notice, null);
  c = reduceClip(c, { type: "addClipPlane", normal: [0, 1, 0] }, center);
  const third = c.planes[2]!;
  assert.equal(third.active, false, "past the budget a section plane is created inactive; it takes no building plane's place");
  assert.equal(c.cuts.length, 1, "and the building cut stays");
  assert.notEqual(c.notice, LIMIT_NOTICE);
  assert.equal(c.notice, `${MAX_ACTIVE_PLANES} planes are cutting already, 4 of them the building view's, the most the renderer guarantees: deactivate a section plane or clear the building view first.`);
  const refused = reduceClip({ ...c, notice: null }, { type: "setClipActive", id: third.id, active: true }, center);
  assert.equal(refused.planes[2]!.active, false);
  assert.equal(refused.notice, c.notice);
  // A section plane freed, the third may cut.
  const swapped = reduceClip(reduceClip(c, { type: "setClipActive", id: "plane-1", active: false }, center), { type: "setClipActive", id: third.id, active: true }, center);
  assert.equal(swapped.planes[2]!.active, true);
  assert.equal(halfSpacesOf(swapped).length, MAX_ACTIVE_PLANES);
});
