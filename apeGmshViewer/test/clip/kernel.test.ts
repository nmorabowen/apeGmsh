// ADR 0143 S1 (D3, D4): the plane kernel in Node. Reference planes from
// levels and grid lines, the band, slab and box built from them, each checked
// against its closed form (the points a cut keeps are the points inside the
// region the ADR names); the clip state resolving section planes and building
// cuts into one list, section planes first; one budget over both, with a
// notice that names the building view's share; and a reference no cut can
// find raising instead of dropping a plane. No app path makes a building cut
// yet (S3), so the states here are built by hand.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { SectionClip } from "../../src/renderer/clip.ts";
import {
  activeCount, activeCuts, bandCut, boxCut, gridPlane, halfSpacesOf, initialClip, isClipped, levelPlane, LIMIT_NOTICE,
  MAX_ACTIVE_PLANES, reduceClip, slabCut, userCut, userReference,
} from "../../src/state/clip.ts";
import type { ClipState, Cut, ReferencePlane } from "../../src/state/types.ts";

const close = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) < 1e-12, `${what}: ${a} vs ${b}`);
const keeps = (c: ClipState, p: readonly number[]) => !isClipped(halfSpacesOf(c), p);
const building = (references: ReferencePlane[], cuts: Cut[], extra: Partial<ClipState> = {}): ClipState => ({ ...initialClip, references, cuts, ...extra });

/** Four levels, base first, 3.5 m storeys; grid C along +x at y = 12, and a skewed line at 30 degrees through (6, 0). */
const L = ["Base", "L1", "L2", "L3"].map((n, i) => levelPlane(n, 3.5 * i));
const C = gridPlane("C", [0, 12, 0], [30, 12, 0]);
const th = Math.PI / 6;
const S = gridPlane("S1", [6, 0, 0], [6 + Math.cos(th), Math.sin(th), 0]);

// ---- reference planes --------------------------------------------------------

test("D3 level: normal = up, through the point at the elevation", () => {
  assert.deepEqual(L[2], { id: "level:L2", source: "level", name: "L2", normal: [0, 0, 1], offset: 7 });
  const tilted = levelPlane("T", 2, [0, 0, 5]);
  assert.deepEqual(tilted.normal, [0, 0, 1], "up is normalised; the elevation is along the unit up");
  assert.equal(tilted.offset, 2);
  assert.throws(() => levelPlane("Z", 1, [0, 0, 0]), RangeError);
  assert.throws(() => levelPlane("N", Number.NaN), RangeError);
});

test("D3 grid: normal = up × (p1 − p0), through p0, at any angle", () => {
  assert.deepEqual(C.normal, [0, 1, 0], "a line along +x: z × x = +y");
  assert.equal(C.offset, 12);
  assert.equal(C.id, "grid:C");
  // The skewed line: normal (−sin θ, cos θ, 0), and every point of the line lies on the plane.
  close(S.normal[0], -Math.sin(th), "nx");
  close(S.normal[1], Math.cos(th), "ny");
  assert.equal(S.normal[2], 0);
  for (const s of [0, 1, 7.5]) {
    const p = [6 + s * Math.cos(th), s * Math.sin(th), 4];
    close(S.normal[0] * p[0]! + S.normal[1] * p[1]! + S.normal[2] * p[2]!, S.offset, `point ${s} on the line`);
  }
  assert.throws(() => gridPlane("P", [1, 1, 0], [1, 1, 0]), RangeError, "a point is no line");
  assert.throws(() => gridPlane("V", [1, 1, 0], [1, 1, 9]), RangeError, "a line along up spans no plan direction");
});

test("a section plane is the user reference of its own halfspace cut", () => {
  const p = { id: "plane-3", normal: [0, 1, 0] as const, offset: 2, flipped: true, active: true, gizmo: true };
  assert.deepEqual(userReference(p), { id: "plane-3", source: "user", name: "plane-3", normal: [0, 1, 0], offset: 2 });
  assert.deepEqual(userCut(p), { id: "plane-3", kind: "halfspace", planes: [{ ref: "plane-3", offset: 0, side: -1 }] });
});

// ---- cuts: closed forms -------------------------------------------------------

test("D3 band: story 3 keeps L2 <= z <= L3, the level planes included", () => {
  const story3 = bandCut("story-3", L[2]!, L[3]!);
  assert.equal(story3.kind, "band");
  const c = building(L, [story3]);
  for (const z of [7, 8.75, 10.5]) assert.ok(keeps(c, [100, -50, z]), `z = ${z} kept`);
  for (const z of [6.999, 10.501, 0, 20]) assert.ok(!keeps(c, [0, 0, z]), `z = ${z} cut`);
  assert.throws(() => bandCut("b", L[3]!, L[2]!), RangeError, "upper below lower");
  assert.throws(() => bandCut("b", L[1]!, C), RangeError, "a grid line is no level");
  assert.throws(() => bandCut("b", L[1]!, levelPlane("X", 9, [1, 0, 0])), RangeError, "two up directions");
});

test("D3 slab: a plan at a level and an elevation on a skewed grid keep |n·x − d| <= t", () => {
  const plan = building(L, [slabCut("plan-L1", L[1]!, 0.25)]);
  for (const z of [3.25, 3.5, 3.75]) assert.ok(keeps(plan, [5, 5, z]), `z = ${z} kept`);
  for (const z of [3.2, 3.8]) assert.ok(!keeps(plan, [5, 5, z]), `z = ${z} cut`);
  const elev = building([S], [slabCut("elev-S1", S, 0.5)]);
  const on = [6 + 4 * Math.cos(th), 4 * Math.sin(th), 3];
  const at = (d: number) => on.map((x, k) => x + d * S.normal[k]!);
  for (const d of [-0.49, 0, 0.49]) assert.ok(keeps(elev, at(d)), `${d} off the line, kept`);
  for (const d of [-0.51, 0.51]) assert.ok(!keeps(elev, at(d)), `${d} off the line, cut`);
  assert.throws(() => slabCut("s", L[1]!, 0), RangeError);
  assert.throws(() => slabCut("s", L[1]!, Number.POSITIVE_INFINITY), RangeError);
  assert.throws(() => slabCut("s", { ...L[1]!, source: "user" }, 1), RangeError, "a slab is about a level or a grid line");
});

test("D3 box: story 3 on grid C is the band ∩ the slab, four planes; with a second slab six", () => {
  const box = boxCut("s3-C", bandCut("story-3", L[2]!, L[3]!), slabCut("elev-C", C, 0.3));
  assert.equal(box.kind, "box");
  assert.equal(box.planes.length, 4);
  const c = building([...L, C], [box]);
  assert.ok(keeps(c, [17, 12.2, 9]), "inside both");
  assert.ok(!keeps(c, [17, 12.2, 5]), "on the grid, the story below");
  assert.ok(!keeps(c, [17, 13, 9]), "in the story, off the grid");
  const six = boxCut("s3-C-S1", bandCut("story-3", L[2]!, L[3]!), slabCut("elev-C", C, 0.3), slabCut("elev-S", S, 40));
  assert.equal(six.planes.length, 6);
  assert.throws(() => boxCut("b", slabCut("s", C, 1), slabCut("s", C, 1)), RangeError, "a box starts from a band");
  assert.throws(() => boxCut("b", bandCut("b", L[0]!, L[1]!)), RangeError, "a box takes a slab");
});

// ---- the state: one list, one budget ---------------------------------------------

test("halfSpacesOf: section planes first, then each building cut's planes in order; Apply cuts off stamps none", () => {
  const user = { id: "plane-1", normal: [1, 0, 0] as const, offset: 4, flipped: false, active: true, gizmo: true };
  const off = { ...user, id: "plane-2", active: false };
  const story = bandCut("story-1", L[0]!, L[1]!);
  const c = building(L, [story], { planes: [user, off] });
  assert.deepEqual(activeCuts(c).map((k) => k.id), ["plane-1", "story-1"], "an inactive section plane is no cut");
  assert.deepEqual(halfSpacesOf(c), [
    { normal: [1, 0, 0], constant: -4 },
    { normal: [0, 0, 1], constant: -0 },
    { normal: [-0, -0, -1], constant: 3.5 },
  ]);
  assert.deepEqual(halfSpacesOf({ ...c, applyCuts: false }), []);
  // The renderer stamps that list, and its pick filter reads it.
  const clip = new SectionClip();
  assert.equal(clip.sync(c), true);
  assert.deepEqual(clip.planes.map((p) => [p.normal.toArray(), p.constant]), [[[1, 0, 0], -4], [[0, 0, 1], -0], [[-0, -0, -1], 3.5]]);
  assert.equal(clip.clipped(new THREE.Vector3(5, 0, 2), 0), false);
  assert.equal(clip.clipped(new THREE.Vector3(5, 0, 4), 0), true, "above L1: the band cuts it");
});

test("a cut naming no reference plane raises; two reference planes with one id raise", () => {
  assert.throws(() => halfSpacesOf(building([L[0]!], [bandCut("story-1", L[0]!, L[1]!)])), /no reference plane "level:L1"/);
  assert.throws(() => halfSpacesOf(building([L[0]!, L[0]!], [slabCut("p", L[0]!, 1)])), /two reference planes are "level:Base"/);
});

test("D4: section planes and building cuts draw from one budget; the notice names the building view's share", () => {
  const box = boxCut("s3-C", bandCut("story-3", L[2]!, L[3]!), slabCut("elev-C", C, 0.3));
  let c = building([...L, C], [box]);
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
