// ADR 0145 S5: the node table the caps cut, as the mesh draws it: each node at x + s u of its own displacement, a node
// with none where it is (`movedNodes`, placed once per positions by `SceneInputs.points.nodes`).

import assert from "node:assert/strict";
import { test } from "node:test";
import type { DisplacementData } from "../../src/effects.ts";
import { basePositions, type FullPositions } from "../../src/renderer/deform.ts";
import { scenePointsOf } from "../../src/renderer/sceneInputs.ts";
import { movedNodes } from "../../src/state/kernels/deform.ts";
import type { MeshInfo } from "../../src/state/types.ts";
import { BlobStore } from "../../src/state/blobs.ts";

const ids = Float64Array.from([10, 20, 30]);
const xyz = Float64Array.from([0, 0, 0, 1, 0, 0, 2, 0, 0]);
// node 10 and 30 have rows 0 and 1; node 20 has none, and node 30's z is not finite
const column = new Map([[10, 0], [30, 1]]);
const rows = [Float64Array.from([0.5, 0.25]), Float64Array.from([0, 1]), Float64Array.from([2, NaN])] as const;

test("movedNodes: x + s u per node; a node with no displacement (absent, or not finite on an axis) stays put", () => {
  const out = movedNodes(ids, xyz, column, rows, 4);
  assert.deepEqual([...out], [2, 0, 8, 1, 0, 0, 2, 0, 0]);
  assert.notEqual(out, xyz, "a new array: the table is never written to");
  assert.deepEqual([...xyz], [0, 0, 0, 1, 0, 0, 2, 0, 0]);
  // a 2-D model: no z row
  assert.deepEqual([...movedNodes(ids, xyz, column, [rows[0], rows[1], null], 2)], [1, 0, 0, 1, 0, 0, 2.5, 2, 0]);
  assert.throws(() => movedNodes(ids, xyz.subarray(0, 8), column, rows, 1), RangeError);
});

test("SceneInputs.points.nodes: the table on the base positions is the table itself; on deformed ones it is moved by the displacement of the positions, once per table", () => {
  const info = { linePositions: { id: "a" }, triPositions: { id: "b" }, edgePositions: { id: "c" } } as unknown as MeshInfo;
  const blobs = { f32: () => new Float32Array(0) } as unknown as BlobStore;
  const base = basePositions(info, blobs);
  assert.equal(scenePointsOf(base).nodes(ids, xyz), xyz);
  const disp = { key: "d", nodal: { column, rows } } as unknown as DisplacementData;
  const moved: FullPositions = { ...base, key: "d|scale 4", disp, scale: 4 };
  const points = scenePointsOf(moved);
  const at = points.nodes(ids, xyz);
  assert.deepEqual([...at], [2, 0, 8, 1, 0, 0, 2, 0, 0]);
  assert.equal(points.nodes(ids, xyz), at, "the same table, the same answer");
  assert.notEqual(points.nodes(Float64Array.from(ids), xyz), at, "another node-id array is another table");
  assert.notEqual(scenePointsOf(moved).nodes(ids, xyz), at, "another positions object places it again");
});

test("SceneInputs.points: a shape that is not the base and has no nodal rows places nothing, it does not return the points undeformed", () => {
  const info = { linePositions: { id: "a" }, triPositions: { id: "b" }, edgePositions: { id: "c" } } as unknown as MeshInfo;
  const blobs = { f32: () => new Float32Array(0) } as unknown as BlobStore;
  const base = basePositions(info, blobs);
  const noRows = { key: "d" } as unknown as DisplacementData;
  const layout = {} as unknown as Parameters<ReturnType<typeof scenePointsOf>["place"]>[0];
  for (const disp of [noRows, null]) {
    const points = scenePointsOf({ ...base, key: "d|scale 4", disp, scale: 4 });
    assert.throws(() => points.nodes(ids, xyz), /nodes on the shape "d\|scale 4".*no nodal displacement rows/);
    assert.throws(() => points.place(layout, new Float32Array(3)), /place on the shape/);
  }
  // The base needs none, and answers with what it was given.
  const at = new Float32Array(3);
  assert.equal(scenePointsOf(base).place(layout, at), at);
  assert.equal(scenePointsOf(base).nodes(ids, xyz), xyz);
});
