// VR5-d3 (#3300): one circleLoop. The copy in src/mesh/sectionProfile.ts
// (`(yC, zC, r, ccw, nSeg = 24)`) is now exported, and src/state/frameExtrusion.ts
// drops its own `(r, nSeg = 24)` copy: its Truss/CorotTruss branch calls
// `circleLoop(0, 0, Math.sqrt(A / Math.PI), true)`.
//
// Oracle: verbatim copies of both functions as they were on origin/main
// 735f49184, compared with Object.is on every coordinate of every point, at
// each caller's real inputs. The inputs are every call the suite made on that
// base (logged by instrumenting both old copies and running `npm test`), plus
// the card's damage cases. The Truss caller is also checked end to end:
// buildFrameExtrusion's start-cap ring, in emitted order, is the old copy's
// loop rounded to float32, so a caller that passed `ccw = false` goes red.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { ElementMeta, OpsObject } from "../src/model/types.ts";
import { circleLoop, sectionProfileOf } from "../src/mesh/sectionProfile.ts";
import { opsRowPath } from "../src/state/decls.ts";
import { buildFrameExtrusion } from "../src/state/frameExtrusion.ts";
import type { Decl } from "../src/state/types.ts";

// ---- the two pre-change copies, verbatim (origin/main 735f49184) ----

/** src/mesh/sectionProfile.ts `circleLoop`, before this slice. */
function oldSectionCircleLoop(
  yC: number,
  zC: number,
  r: number,
  ccw: boolean,
  nSeg = 24,
): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < nSeg; i++) {
    const k = ccw ? i : nSeg - i;
    const theta = (2 * Math.PI * (k % nSeg)) / nSeg;
    pts.push([yC + r * Math.cos(theta), zC + r * Math.sin(theta)]);
  }
  return pts;
}

/** src/state/frameExtrusion.ts `circleLoop`, before this slice. */
function oldTrussCircleLoop(r: number, nSeg = 24): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < nSeg; i++) {
    const theta = (2 * Math.PI * i) / nSeg;
    pts.push([r * Math.cos(theta), r * Math.sin(theta)]);
  }
  return pts;
}

/** The first (point, coordinate) where two loops differ under Object.is, or null when every coordinate is identical. */
function firstDifference(got: readonly (readonly number[])[], want: readonly (readonly number[])[]): string | null {
  if (got.length !== want.length) return `length ${got.length} != ${want.length}`;
  for (let i = 0; i < want.length; i++) {
    for (let c = 0; c < 2; c++) {
      if (!Object.is(got[i]![c], want[i]![c])) return `point ${i} coord ${c}: ${got[i]![c]} vs ${want[i]![c]}`;
    }
  }
  return null;
}

function assertSameLoop(got: readonly (readonly number[])[], want: readonly (readonly number[])[], label: string): void {
  assert.equal(firstDifference(got, want), null, label);
}

// ---- the callers' real inputs ----

// Truss/CorotTruss areas the suite reaches on the base, each with where it comes from.
const TRUSS_AREAS: readonly [number, string][] = [
  [2.8e-4, "fixtures/ladruno_truss2d*.ladruno (decoders, store)"],
  [0.001, "autoScale, deform, offers, overlay"],
  [0.01, "frameExtrusionOpsRows"],
  [Math.PI * 0.0127 * 0.0127, "fixtures/reinforced.h5 (windows/materials)"],
  // damage cases: tiny, huge, non-integer, subnormal, the largest double
  [1e-12, "damage: tiny"],
  [1e12, "damage: huge"],
  [2.5, "damage: non-integer"],
  [7 / 3, "damage: non-integer"],
  [Math.PI, "damage: pi"],
  [1e-323, "damage: subnormal"],
  [Number.MAX_VALUE, "damage: largest double"],
];

// The radius the base logged for each suite area, so the A -> r step is pinned too.
const LOGGED_TRUSS_RADII: readonly number[] = [0.009440697438826296, 0.017841241161527712, 0.05641895835477563, 0.0127];

// Every (yC, zC, r, ccw) the base suite passed to the section copy, then damage cases.
const SECTION_CALLS: readonly [number, number, number, boolean, string][] = [
  [0, 0, 0.15, true, "frameExtrusion: ElasticTube outer"],
  [0, 0, 0.13999999999999999, false, "frameExtrusion: ElasticTube hole"],
  [0, 0, 0.2, true, "frameExtrusionFailClosed: ElasticTube outer"],
  [0.3, -0.25, 0.1, true, "damage: circ ring off the origin"],
  [0.3, -0.25, 0.05, false, "damage: circ hole off the origin"],
  [-1e3, 7.5, 1e-9, true, "damage: tiny ring far off the origin"],
];

test("VR5-d3: the Truss call circleLoop(0, 0, sqrt(A/pi), true) equals the old frameExtrusion copy, Object.is on every coordinate", () => {
  for (const [A, from] of TRUSS_AREAS) {
    const r = Math.sqrt(A / Math.PI);
    assert.ok(Number.isFinite(r) && r > 0, `${from}: r = ${r}`);
    assertSameLoop(circleLoop(0, 0, r, true), oldTrussCircleLoop(r), `A = ${A} (${from})`);
  }
  const suiteRadii = TRUSS_AREAS.slice(0, 4).map(([A]) => Math.sqrt(A / Math.PI));
  assert.deepEqual([...suiteRadii].sort(), [...LOGGED_TRUSS_RADII].sort(), "the suite's areas give the radii the base logged");
  for (const r of LOGGED_TRUSS_RADII) assertSameLoop(circleLoop(0, 0, r, true), oldTrussCircleLoop(r), `logged r = ${r}`);
});

test("VR5-d3: the section callers' calls equal the old sectionProfile copy, Object.is on every coordinate", () => {
  for (const [yC, zC, r, ccw, from] of SECTION_CALLS) {
    assertSameLoop(circleLoop(yC, zC, r, ccw), oldSectionCircleLoop(yC, zC, r, ccw), from);
  }
});

test("VR5-d3: nSeg defaults to 24 and both orientations start at [yC + r, zC]", () => {
  for (const ccw of [true, false]) {
    const loop = circleLoop(0.3, -0.25, 0.1, ccw);
    assert.equal(loop.length, 24);
    assert.ok(Object.is(loop[0]![0], 0.3 + 0.1) && Object.is(loop[0]![1], -0.25 + 0), `ccw=${ccw}: first point ${loop[0]}`);
  }
  assert.equal(oldTrussCircleLoop(1).length, 24);
});

test("VR5-d3: the oracle sees the orientation: ccw = false differs from the old Truss copy at every logged radius", () => {
  for (const r of LOGGED_TRUSS_RADII) {
    assert.notEqual(firstDifference(circleLoop(0, 0, r, false), oldTrussCircleLoop(r)), null, `r = ${r}`);
  }
});

// ---- the section callers through sectionProfileOf ----

const section = (type: string, params: OpsObject["params"], tables: OpsObject["tables"] = {}): OpsObject => ({
  family: "section",
  path: `/opensees/sections/${type}_1`,
  groupName: `${type}_1`,
  type,
  tag: 1,
  params,
  attrs: {},
  tables,
});

test("VR5-d3: sectionProfileOf's ElasticTube loops are the old copy's, and a hole at rIn <= 1e-6 rOut is still dropped", () => {
  // frameExtrusion.test.ts's tube: D = 0.3, t = 0.01
  const tube = sectionProfileOf(section("ElasticTube", [2e11, 0.3, 0.01, 0.3]))!;
  assert.equal(tube.loops.length, 2);
  assertSameLoop(tube.loops[0]!, oldSectionCircleLoop(0, 0, 0.15, true), "outer");
  assertSameLoop(tube.loops[1]!, oldSectionCircleLoop(0, 0, 0.15 - 0.01, false), "hole");
  // rIn = 1e-7 <= 1e-6 * rOut, and solid rods (t >= rOut): the outer loop only
  for (const t of [0.5 - 1e-7, 0.5, 2]) {
    const rod = sectionProfileOf(section("ElasticTube", [2e11, 1, t, 0.3]))!;
    assert.equal(rod.loops.length, 1, `t = ${t}`);
    assertSameLoop(rod.loops[0]!, oldSectionCircleLoop(0, 0, 0.5, true), `t = ${t}`);
  }
});

test("VR5-d3: a full circ ring off the origin keeps the old copy's outer loop and hole", () => {
  const ring = sectionProfileOf(
    section("Fiber", [], {
      patches: {
        path: "/opensees/sections/Fiber_1/patches",
        columns: ["kind", "material_ref", "ny", "nz", "coords"],
        rows: [["circ", "/opensees/materials/Steel01_1", 8, 2, [0.3, -0.25, 0.05, 0.1, 0, 360, 0, 0]]],
      },
    }),
  )!;
  assert.equal(ring.source, "patches");
  assert.equal(ring.loops.length, 2);
  assertSameLoop(ring.loops[0]!, oldSectionCircleLoop(0.3, -0.25, 0.1, true), "outer");
  assertSameLoop(ring.loops[1]!, oldSectionCircleLoop(0.3, -0.25, 0.05, false), "hole");
});

// ---- the Truss caller end to end ----

const TRUSS_PATH = "/opensees/element_meta/Truss";

/** One 2-D Truss of area `A` from (0, 0, 0) to (2, 0, 0), extruded. */
function extrudeTruss(A: number) {
  const meta: ElementMeta = {
    type: "Truss",
    path: TRUSS_PATH,
    ids: Float64Array.from([1]),
    femEids: Float64Array.from([-1]),
    args: [[A, 1]],
    inlineConnectivity: [[1, 2]],
  };
  const path = opsRowPath("Truss", 0);
  const decl: Decl = {
    nameSource: "test",
    refs: {},
    links: {},
    problems: [],
    fields: [],
    path,
    h5: TRUSS_PATH,
    kind: "element",
    type: "Truss",
    tag: null,
    name: "element 1",
    params: [A, 1],
    element: { femId: null, cell: null, inlineNodes: [1, 2], groups: [], metas: [{ type: "Truss", tag: 1, h5: TRUSS_PATH, row: 0, args: [A, 1] }] },
  };
  return buildFrameExtrusion({
    linePositions: new Float32Array([0, 0, 0, 2, 0, 0]),
    lineNodes: new Float64Array([1, 2]),
    lineElementIds: new Int32Array([-1]),
    lineRefs: [{ kind: "ops", metaIndex: 0, row: 0 }],
    decls: { [path]: decl },
    definitions: null,
    elementMeta: [meta],
    ndm: 2,
  });
}

/**
 * The start-cap ring as (y, z) in emitted order: the first endpoint of every
 * edge with both ends on x = 0. A 2-D member along +x has the triad
 * (x, y, z) = global, so each is the profile point rounded to float32.
 */
function startCapRing(edges: Float32Array): [number, number][] {
  const ring: [number, number][] = [];
  for (let e = 0; e < edges.length / 6; e++) {
    const [x0, y0, z0, x1] = edges.subarray(6 * e, 6 * e + 6);
    if (x0 === 0 && x1 === 0) ring.push([y0!, z0!]);
  }
  return ring;
}

test("VR5-d3: buildFrameExtrusion draws a Truss's start cap from the old copy's loop, in its order (float32)", () => {
  for (const [A, from] of TRUSS_AREAS.slice(0, 4)) {
    const ext = extrudeTruss(A);
    assert.deepEqual([...ext.extrudedSegmentMask], [1], from);
    const want = oldTrussCircleLoop(Math.sqrt(A / Math.PI)).map(([y, z]) => [Math.fround(y), Math.fround(z)]);
    assertSameLoop(startCapRing(ext.frameEdgePositions), want, `A = ${A} (${from})`);
  }
});

test("VR5-d3: A = Number.MIN_VALUE, the one area where A / pi underflows to r = 0, differs only in the sign of a zero, and draws nothing either way", () => {
  // The A > 0 guard passes 5e-324, but 5e-324 / pi rounds to 0, so r = 0. The old
  // copy gave r * cos(theta) = -0 where cos(theta) < 0; the new one adds that to
  // yC = 0 and gives +0. The loop is a single point, so buildFrameExtrusion draws
  // nothing for it on the base and here (probed on origin/main 735f49184).
  const A = Number.MIN_VALUE;
  const r = Math.sqrt(A / Math.PI);
  assert.ok(Object.is(r, 0));
  assert.ok(Object.is(Math.sqrt(1e-323 / Math.PI) > 0, true), "the next double up already gives r > 0");
  const got = circleLoop(0, 0, r, true);
  const old = oldTrussCircleLoop(r);
  assert.equal(got.length, old.length);
  for (let i = 0; i < old.length; i++) {
    for (let c = 0; c < 2; c++) {
      assert.ok(got[i]![c] === old[i]![c], `point ${i} coord ${c}: equal as numbers (===)`);
      assert.ok(Object.is(got[i]![c], 0), `point ${i} coord ${c}: +0 now`);
    }
  }
  assert.ok(old.some((p) => Object.is(p[0], -0)), "the old copy had a -0 here");
  const ext = extrudeTruss(A);
  assert.deepEqual([...ext.extrudedSegmentMask], [0]);
  assert.equal(ext.frameTriPositions.length + ext.frameEdgePositions.length, 0);
});

test("VR5-d3: a Truss whose A is not finite or not > 0 still has no profile", () => {
  for (const A of [0, -0, -1e-12, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    const ext = extrudeTruss(A);
    assert.deepEqual([...ext.extrudedSegmentMask], [0], `A = ${A}`);
    assert.equal(ext.frameTriPositions.length, 0, `A = ${A}`);
  }
});
