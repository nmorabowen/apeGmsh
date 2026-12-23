// Geometry nodes in the deformed shape (opensees 2.41.0, h5-schema.md
// "/opensees/geometry_nodes"). The fixture `geometry_nodes.h5` is one floor:
// four columns, perimeter beams, a 3x3 tri3 slab carried by a load-only
// tributary LadrunoMembrane (its four interior grid points 6, 7, 10, 11 are
// no OpenSees node) and a rigid diaphragm (master 30, slaves the twelve
// boundary nodes). Oracles:
//
// - the reader reads the group: the four interior tags, each held by the
//   one diaphragm, master 30, perp 3, the master then the twelve slaves;
// - `withNodes` puts it in the mesh, through blobs;
// - a rigid in-plane motion of the recorded nodes (a translation and a
//   rotation about z, the closed form below) moves each interior point by
//   that same motion, exactly, whatever the slab's out-of-plane field;
// - the out-of-plane displacement, and all three components with no
//   diaphragm, are interpolated: a linear field of the recorded nodes is
//   reproduced at the interior points (the grid's links are symmetric);
// - no geometry node is "missing" (vertexDisplacements), while a genuine
//   analysis node with no displacement still is;
// - a geometry node the results hold keeps its recorded value.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { ModelFile } from "../../src/model/types.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { columnOf } from "../../src/state/contour.ts";
import { vertexDisplacements } from "../../src/state/kernels/deform.ts";
import { columnExtender, rigidFit, withGeometryNodes, type GeometryNodeTable, type NodalRows } from "../../src/state/geometryNodes.ts";
import { loadModel } from "../../src/state/load.ts";
import { withNodes } from "../../src/effects.ts";

const FIXTURE = fileURLToPath(new URL("../../fixtures/geometry_nodes.h5", import.meta.url));
const INTERIOR = [6, 7, 10, 11];
const BOUNDARY = [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5];
const MASTER = 30;

let cached: ModelFile | null = null;
async function model(): Promise<ModelFile> {
  cached ??= await openModel(FIXTURE);
  return cached;
}

function xyzOf(m: ModelFile, id: number): [number, number, number] {
  const k = Array.from(m.nodeIds).indexOf(id);
  assert.ok(k >= 0, `node ${id} is in /nodes`);
  return [m.nodeCoords[3 * k]!, m.nodeCoords[3 * k + 1]!, m.nodeCoords[3 * k + 2]!];
}

/** The slab's tri3 cells as the mesh draws them: the node tags of each triangle. */
function slabCells(): Float64Array {
  const out: number[] = [];
  for (let j = 0; j < 3; j++) {
    for (let i = 0; i < 3; i++) {
      const a = 4 * j + i + 1;
      out.push(a, a + 1, a + 5, a, a + 5, a + 4);
    }
  }
  return Float64Array.from(out);
}

/** Rows recorded at the analysis nodes `ids` (every node but the geometry ones), from a per-node field. */
function recordedRows(m: ModelFile, field: (x: number, y: number, z: number) => [number, number, number]): NodalRows {
  const ids = Array.from(m.nodeIds).filter((id) => !INTERIOR.includes(id));
  const rows = [new Float64Array(ids.length), new Float64Array(ids.length), new Float64Array(ids.length)] as const;
  ids.forEach((id, j) => {
    const u = field(...xyzOf(m, id));
    rows[0][j] = u[0];
    rows[1][j] = u[1];
    rows[2][j] = u[2];
  });
  return { column: columnOf(Float64Array.from(ids)), rows };
}

function at(r: NodalRows, id: number): [number, number, number] {
  const j = r.column.get(id);
  assert.ok(j !== undefined, `node ${id} has a column`);
  return [r.rows[0][j]!, r.rows[1][j]!, r.rows[2] ? r.rows[2][j]! : 0];
}

function table(m: ModelFile, withDiaphragm = true): GeometryNodeTable {
  const gn = m.opensees!.geometryNodes!;
  return withDiaphragm ? gn : { tags: gn.tags, diaphragm: Float64Array.from(gn.tags, () => -1), diaphragms: [] };
}

function nodeTable(m: ModelFile): { ids: Float64Array; xyz: Float64Array } {
  return { ids: Float64Array.from(m.nodeIds), xyz: Float64Array.from(m.nodeCoords) };
}

test("the reader reads /opensees/geometry_nodes", async () => {
  const gn = (await model()).opensees?.geometryNodes;
  assert.ok(gn, "the fixture lists geometry nodes");
  assert.deepEqual(Array.from(gn.tags), INTERIOR);
  assert.deepEqual(Array.from(gn.diaphragm), [0, 0, 0, 0]);
  assert.equal(gn.diaphragms.length, 1);
  assert.equal(gn.diaphragms[0]!.master, MASTER);
  assert.equal(gn.diaphragms[0]!.perp, 3);
  assert.deepEqual(Array.from(gn.diaphragms[0]!.nodes), [MASTER, ...BOUNDARY]);
});

test("withNodes puts the geometry nodes in the mesh", async () => {
  const m = await model();
  const blobs = new BlobStore();
  const load = withNodes(loadModel(m, blobs), m, blobs);
  const gn = load.mesh.geometryNodes;
  assert.ok(gn);
  assert.deepEqual(Array.from(blobs.get(gn.tags) as Float64Array), INTERIOR);
  assert.deepEqual(Array.from(blobs.get(gn.diaphragms[0]!.nodes) as Float64Array), [MASTER, ...BOUNDARY]);
});

test("a held point follows the diaphragm's rigid in-plane motion exactly", async () => {
  const m = await model();
  // Closed form: translation (0.02, -0.01), rotation 0.003 about z through (3.1, 2.9); a bowl of uz.
  const [ux, uy, th, cx, cy] = [0.02, -0.01, 0.003, 3.1, 2.9];
  const rigid = (x: number, y: number): [number, number] => [ux - th * (y - cy), uy + th * (x - cx)];
  const rec = recordedRows(m, (x, y, z) => [...rigid(x, y), z > 0 ? -0.001 * ((x - 3) ** 2 + (y - 3) ** 2) : 0]);
  const out = withGeometryNodes(rec, table(m), nodeTable(m), slabCells());
  for (const id of INTERIOR) {
    const [x, y] = xyzOf(m, id);
    const [gx, gy] = rigid(x, y);
    const [px, py] = at(out, id);
    assert.ok(Math.abs(px - gx) < 1e-14 && Math.abs(py - gy) < 1e-14, `node ${id}: (${px}, ${py}) against (${gx}, ${gy})`);
  }
  // The out-of-plane value lies between its recorded neighbours' (a harmonic fill has no new extremes).
  const uz = INTERIOR.map((id) => at(out, id)[2]);
  const ring = BOUNDARY.map((id) => at(rec, id)[2]);
  for (const v of uz) assert.ok(v >= Math.min(...ring) - 1e-15 && v <= Math.max(...ring) + 1e-15, `uz ${v}`);
});

test("the fit recovers the rotation, and one recorded node gives a translation", () => {
  const coord = (id: number, axis: number): number => [[0, 0], [4, 0], [0, 2]][id]![axis]!;
  const rows = [Float64Array.from([0.1, 0.1, 0.1 - 0.5 * 2]), Float64Array.from([0.2, 0.2 + 0.5 * 4, 0.2]), null] as const;
  const fit = rigidFit([0, 1, 2], (id) => id, rows, coord, 0, 1)!;
  // The field is u = (0.1, 0.2) + 0.5 * (-y, x); at the centroid (4/3, 2/3) that is (0.1 - 0.5 cb, 0.2 + 0.5 ca).
  assert.ok(Math.abs(fit.theta - 0.5) < 1e-12);
  assert.ok(Math.abs(fit.ua + 0.5 * fit.cb - 0.1) < 1e-12 && Math.abs(fit.ub - 0.5 * fit.ca - 0.2) < 1e-12);
  const one = rigidFit([1, 99], (id) => (id === 1 ? 1 : undefined), rows, coord, 0, 1)!;
  assert.deepEqual([one.ua, one.ub, one.theta], [0.1, 2.2, 0]);
  assert.equal(rigidFit([99], () => undefined, rows, coord, 0, 1), null);
});

test("with no diaphragm every component is interpolated from the slab's recorded nodes", async () => {
  const m = await model();
  const linear = (x: number, y: number): [number, number, number] => [0.01 + 0.002 * x, -0.003 * y, 0.004 * x - 0.001 * y];
  const rec = recordedRows(m, (x, y, z) => (z > 0 ? linear(x, y) : [0, 0, 0]));
  const out = withGeometryNodes(rec, table(m, false), nodeTable(m), slabCells());
  for (const id of INTERIOR) {
    const [x, y] = xyzOf(m, id);
    const want = linear(x, y);
    const got = at(out, id);
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(got[c]! - want[c]!) < 1e-10, `node ${id} component ${c}: ${got[c]} against ${want[c]}`);
  }
});

test("no geometry node is missing; a genuine analysis node with no displacement still is", async () => {
  const m = await model();
  const rec = recordedRows(m, () => [0.01, 0.02, 0.0]);
  const cells = slabCells();
  const before = vertexDisplacements(cells, rec.column, rec.rows);
  const geometryVertices = Array.from(cells).filter((id) => INTERIOR.includes(id)).length;
  assert.equal(before.count, geometryVertices, "read as is, every vertex of a geometry node is missing");
  const out = withGeometryNodes(rec, table(m), nodeTable(m), cells);
  assert.equal(vertexDisplacements(cells, out.column, out.rows).count, 0);
  // Node 3 is an analysis node: drop its record, and it alone is missing.
  const column = new Map(rec.column);
  column.delete(3);
  const lost = withGeometryNodes({ column, rows: rec.rows }, table(m), nodeTable(m), cells);
  const v = vertexDisplacements(cells, lost.column, lost.rows);
  assert.equal(v.count, Array.from(cells).filter((id) => id === 3).length);
});

test("a geometry node the results hold keeps its recorded value", async () => {
  const m = await model();
  const base = recordedRows(m, () => [0, 0, 0]);
  const ids = [...base.column.keys(), 6];
  const rows = [new Float64Array(ids.length), new Float64Array(ids.length), new Float64Array(ids.length)] as const;
  rows[0][ids.length - 1] = 0.5;
  const rec: NodalRows = { column: columnOf(Float64Array.from(ids)), rows };
  const out = withGeometryNodes(rec, table(m), nodeTable(m), slabCells());
  assert.deepEqual(at(out, 6), [0.5, 0, 0]);
  assert.deepEqual(at(out, 7), [0, 0, 0]);
});

test("a model with no geometry node keeps its rows as read", async () => {
  const m = await model();
  const rec = recordedRows(m, () => [1, 2, 3]);
  const none: GeometryNodeTable = { tags: new Float64Array(0), diaphragm: new Float64Array(0), diaphragms: [] };
  assert.equal(withGeometryNodes(rec, none, nodeTable(m), slabCells()), rec);
});

test("columnExtender: the last table while the recorded one and the nodes placed are the same, else a new one", () => {
  const extend = columnExtender(), stage1 = columnOf(Float64Array.of(1, 2, 3)), stage2 = columnOf(Float64Array.of(3, 2, 1));
  const first = extend(stage1, 3, [6, 7]);
  assert.deepEqual([...first], [[1, 0], [2, 1], [3, 2], [6, 3], [7, 4]]);
  assert.equal(extend(stage1, 3, [6, 7]), first);
  assert.deepEqual([...extend(stage1, 3, [6, 8])].slice(3), [[6, 3], [8, 4]], "as many nodes, others");
  assert.deepEqual([...extend(stage1, 3, [6])], [[1, 0], [2, 1], [3, 2], [6, 3]], "a node recorded at this step");
  assert.deepEqual([...extend(stage2, 3, [6])], [[3, 0], [2, 1], [1, 2], [6, 3]], "another stage's recorded nodes");
});
