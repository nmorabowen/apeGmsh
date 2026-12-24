// What one step costs the layers whose size is the model's Gauss points (#3459), counted on a real `Viewport` in Node
// (test/contract/headless.ts). No clock: each count is of work a large model pays per point.
//
// - The Gauss points are written into the buffer they have: a step makes no array of the layer's size.
// - The crack ticks place only the points a step has a crack at.
// - What a step does not change (a node's row in the results, the shells' frames, their panels) is computed once.
//
// The kernels those rest on are held to the plain formula they replace, value for value.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { copyFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import * as THREE from "three";
import { toLinear, toLinearAll } from "../../src/renderer/colormapTexture.ts";
import type { CracksLayer } from "../../src/renderer/cracks.ts";
import { LAYER_SPECS } from "../../src/renderer/layers/registry.ts";
import type { SceneInputs, ScenePoints } from "../../src/renderer/sceneInputs.ts";
import { boundPoints } from "../../src/renderer/vertexBuffers.ts";
import { columnOf } from "../../src/state/contour.ts";
import type { CrackLines } from "../../src/state/crackLines.ts";
import { PointGrid, traceCracks, traceParamsFor } from "../../src/state/crackTrace.ts";
import { layoutSlots, placeGauss, slotDisplacements, type GaussLayout } from "../../src/state/gaussPoints.ts";
import { buildShellTicks, crackedPoints, shellFramesOf, type ShellTickGroup } from "../../src/state/shellCracks.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, withThemeTarget } from "../contour/harness.ts";
import { settle, viewportOver, type Opened } from "./headless.ts";
import { rngOf } from "./moves.ts";

/** The viewport's SceneInputs (private to the class). */
const inputsOf = (v: ReturnType<typeof viewportOver>): SceneInputs => (v.viewport as unknown as { x: SceneInputs }).x;

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

const open: { h: Opened; v: ReturnType<typeof viewportOver> }[] = [];
const dir = mkdtempSync(join(tmpdir(), "agv-step-"));
after(() => {
  rmSync(dir, { recursive: true, force: true });
  for (const { h, v } of open) {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
});

/** The layered shells' fixture, deformed, at its first step, with one card on; `step` goes to a step and settles. */
async function shells(card: Event, [model, results] = [fixture("ladruno_shells3d.h5"), fixture("ladruno_shells3d.ladruno")] as [string, string]) {
  const h = withThemeTarget(await opened(model, results));
  const v = viewportOver(h);
  open.push({ h, v });
  const go = async (what: string, ...events: Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, what);
    v.frames.flush();
  };
  await go("the setup", { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } }, { type: "setDeform", on: true }, card);
  const steps = h.store.get().results!.stages[0]!.time.length;
  assert.ok(steps >= 3, "the fixture has steps to walk");
  return { h, v, steps, step: (step: number) => go(`step ${step}`, { type: "setResultStep", step }) };
}

/** The nodes `geometrySet` leaves without a recorded displacement at every step, and the one more it leaves without at step LATE alone. */
const PLACED = [2, 5], ALSO = 8, LATE = 4;

/** A copy of the shells' fixture whose nodes PLACED and ALSO are geometry nodes (state/geometryNodes.ts): a step places those it records no displacement for. */
async function geometrySet(): Promise<[string, string]> {
  await h5wasm.ready;
  const model = join(dir, "geometry.h5"), results = join(dir, "geometry.ladruno");
  copyFileSync(fixture("ladruno_shells3d.h5"), model);
  copyFileSync(fixture("ladruno_shells3d.ladruno"), results);
  const m = new h5wasm.File(model, "a");
  const g = m.create_group("opensees").create_group("geometry_nodes"), tags = [...PLACED, ALSO];
  g.create_dataset({ name: "tags", data: BigInt64Array.from(tags, BigInt), shape: [3], dtype: "<q" });
  g.create_dataset({ name: "diaphragm", data: new BigInt64Array(3).fill(-1n), shape: [3], dtype: "<q" });
  m.close();
  const f = new h5wasm.File(results, "a");
  const at = "MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT", d = f.get(`${at}/DATA`) as h5wasm.Dataset;
  const ids = Array.from((f.get(`${at}/ID`) as h5wasm.Dataset).value as Int32Array), [steps, n] = d.shape as [number, number, number];
  const u = Float64Array.from(d.value as Float64Array);
  for (let k = 0; k < steps; k++) for (const id of k === LATE ? tags : PLACED) u.fill(NaN, 3 * (k * n + ids.indexOf(id)), 3 * (k * n + ids.indexOf(id)) + 3);
  d.write_slice([[], [], []], u);
  f.close();
  return [model, results];
}

/** The lengths of the float arrays `run` makes by size (`new Float32Array(n)`, `new Float64Array(n)`). */
function floatArraysOf(run: () => void): number[] {
  const made: number[] = [];
  const own = { Float32Array, Float64Array };
  const spied = <C extends typeof Float32Array | typeof Float64Array>(C: C): C =>
    new Proxy(C, {
      construct(t, args, self) {
        if (typeof args[0] === "number") made.push(args[0]);
        return Reflect.construct(t, args, self) as object;
      },
    });
  Object.assign(globalThis, { Float32Array: spied(own.Float32Array), Float64Array: spied(own.Float64Array) });
  try {
    run();
  } finally {
    Object.assign(globalThis, own);
  }
  return made;
}

test("#3459: a step moves the Gauss points in the buffer they have, and makes no array of their size", async () => {
  const { v, steps, step } = await shells({ type: "setGaussPoints", on: true });
  const points = v.viewport.layers.layers.gauss.root.children[0] as THREE.Points;
  const buffer = points.geometry.getAttribute("position");
  assert.ok(buffer.count > 0);
  const spec = LAYER_SPECS.gauss as { sync: (...a: unknown[]) => void }, sync = spec.sync;
  const made: number[] = [];
  let syncs = 0;
  spec.sync = (...a) => {
    syncs++;
    made.push(...floatArraysOf(() => sync(...a)));
  };
  try {
    const seen = new Set<string>();
    for (let k = 1; k < steps; k++) {
      await step(k);
      seen.add(Array.from(buffer.array).join());
      // three culls the points by their sphere: it is the one of where they are now.
      const { center, radius } = points.geometry.boundingSphere!, now = new THREE.BufferGeometry().setAttribute("position", buffer);
      now.computeBoundingSphere();
      assert.deepEqual([...center.toArray(), radius], [...now.boundingSphere!.center.toArray(), now.boundingSphere!.radius], `step ${k}: the points' sphere`);
    }
    assert.ok(seen.size > 1, "the points moved");
  } finally {
    spec.sync = sync;
  }
  assert.ok(syncs >= steps - 1, "the layer synced at each step");
  assert.equal(points.geometry.getAttribute("position"), buffer, "the same buffer");
  // The step's displacement by node row (one more than the rows, 3 each) is the step's, not the layer's: made once for all layers.
  const nodal = inputsOf(v).positions!.disp!.nodal!;
  assert.deepEqual(made.filter((n) => n !== 3 * (nodal.rows[0].length + 1)), [], "arrays made while the layer synced, by length");
});

test("#3459: a node's row in the results is looked up once per stage, not per step", async () => {
  const { v, steps, step } = await shells({ type: "setGaussPoints", on: true });
  const at = () => ({ column: inputsOf(v).positions!.disp!.nodal!.column, slots: inputsOf(v).points!.slots });
  await step(1);
  const first = at();
  for (let k = 2; k < steps; k++) {
    await step(k);
    assert.equal(at().column, first.column, `step ${k}: the same table of node rows`);
    assert.equal(at().slots, first.slots, `step ${k}: the layouts' rows, handed on`);
  }
});

test("#3459: with geometry nodes too, a node's row is looked up again only when a step places other nodes", async () => {
  const files = await geometrySet();
  for (const card of [{ type: "setGaussPoints", on: true }, { type: "setCracks", on: true, style: "ticks" }] as Event[]) {
    const { v, steps, step } = await shells(card, files);
    assert.ok(steps > LATE + 1);
    const layers = v.viewport.layers.layers as unknown as { gauss: { placed: { layout: GaussLayout } }; cracks: { tickPoints: { points: { layout: GaussLayout } } } };
    const layout = card.type === "setGaussPoints" ? layers.gauss.placed.layout : layers.cracks.tickPoints.points.layout;
    const tables = [], looked = [];
    for (let k = 1; k < steps; k++) {
      await step(k);
      const { column, rows } = inputsOf(v).positions!.disp!.nodal!;
      const placed = [...PLACED, ALSO].filter((id) => column.get(id)! >= rows[0].length - (k === LATE ? 3 : 2));
      assert.deepEqual(placed, k === LATE ? [...PLACED, ALSO] : PLACED, `step ${k}: the nodes placed`);
      const at = inputsOf(v).points!.slots.get(layout)!;
      assert.equal(at.column, column);
      assert.deepEqual([...at.slots], Array.from(layout.nodes, (id) => column.get(id)! + 1), `step ${k}: the rows looked up are this step's`);
      tables.push(column);
      looked.push(at.slots);
    }
    // Steps 1 to 3 place the same nodes; step LATE places one more, and the step after it the first ones again.
    assert.equal(new Set(tables).size, 3, `${card.type}: tables made`);
    assert.equal(new Set(looked).size, 3, `${card.type}: lookups made`);
  }
});

test("the crack ticks sit on the undeformed shape with the deformed one off, at every step", async () => {
  const { h, v, steps, step } = await shells({ type: "setCracks", on: true, style: "ticks" });
  const layer = v.viewport.layers.layers.cracks as unknown as { tickGeometry: THREE.BufferGeometry };
  const ticksAt = async (what: string, ...events: Event[]) => {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, what);
    return Array.from(layer.tickGeometry.getAttribute("position").array);
  };
  let drawn = 0;
  for (let k = 1; k < steps; k++) {
    await step(k);
    // A tick moves with its point, x + s u, and keeps its direction: from two scales, where it is at s = 0 (mm, held to the floats' rounding).
    const one = await ticksAt("scale 1", { type: "setDeform", on: true }, { type: "setDeformScale", scale: 1 });
    const two = await ticksAt("scale 2", { type: "setDeformScale", scale: 2 });
    const off = await ticksAt("off", { type: "setDeform", on: false });
    assert.equal(off.length, one.length);
    off.forEach((x, i) => assert.ok(Math.abs(x - (2 * one[i]! - two[i]!)) < 1e-3, `step ${k}, float ${i}: ${x}, not ${2 * one[i]! - two[i]!}`));
    drawn += off.length;
  }
  assert.ok(drawn > 0);
});

test("#3459: the crack ticks place only the step's cracked points, and the shells' frames are made once", async () => {
  const { v, steps, step } = await shells({ type: "setCracks", on: true, style: "ticks" });
  const layer = v.viewport.layers.layers.cracks as unknown as { tickPoints: { points: { layout: GaussLayout }; ticks: { frames: object } } };
  const total = layer.tickPoints.points.layout.count;
  const { frames } = layer.tickPoints.ticks;
  const placed: number[] = [];
  const spec = LAYER_SPECS.cracks as { sync: (l: unknown, s: State, x: SceneInputs, c: unknown) => void }, sync = spec.sync;
  spec.sync = (l, s, x, c) => {
    const own = x.points!;
    const points: ScenePoints = {
      ...own,
      place: (layout, b) => (placed.push(layout.count), own.place(layout, b)),
      placeInto: (layout, b, out, pick) => (placed.push(pick ? pick.length : layout.count), own.placeInto(layout, b, out, pick)),
    };
    sync(l, s, { ...x, points }, c);
  };
  try {
    for (let k = 1; k < steps; k++) {
      placed.length = 0;
      await step(k);
      const drawn = (v.viewport.layers.layers.cracks as CracksLayer).drawnShell.points;
      assert.ok(placed.length > 0 && placed.every((n) => n < total), `step ${k}: placed ${placed} of ${total} points, ${drawn} with a tick`);
      assert.equal(layer.tickPoints.ticks.frames, frames, `step ${k}: the same frames`);
    }
  } finally {
    spec.sync = sync;
  }
});

test("#3459: the crack lines' panels are made once per stage, not per step", async () => {
  const { v, steps, step } = await shells({ type: "setCracks", on: true, style: "lines" });
  const layer = v.viewport.layers.layers.cracks as unknown as { tickPoints: { panels: object | null } };
  const { panels } = layer.tickPoints;
  assert.ok(panels);
  for (let k = 1; k < steps; k++) {
    await step(k);
    assert.equal(layer.tickPoints.panels, panels, `step ${k}: the same panels`);
  }
});

// ---------------------------------------------------------------------------
// The kernels, against the plain formula.

const random = (seed: number, n: number, scale = 1) => {
  const r = rngOf(seed);
  return Array.from({ length: n }, () => scale * (2 * r() - 1));
};

test("placeGauss is base + s * (sum of w u), and a point with a corner that has no displacement stays put", () => {
  const nNodes = 9, count = 40, ids = Float64Array.from({ length: nNodes }, (_, i) => 10 + i);
  const r = rngOf(5);
  const nodes = Float64Array.from({ length: 4 * count }, () => 10 + Math.floor(r() * (nNodes + 1))); // 19 is in no row
  const weights = Float64Array.from(random(6, 4 * count));
  const layout = { count, offsets: Int32Array.from({ length: count + 1 }, (_, i) => 4 * i), nodes, weights, shift: new Float64Array(3 * count), refused: [], notes: [] };
  const rows = [1, 2, 3].map((s) => Float64Array.from(random(s, nNodes))) as [Float64Array, Float64Array, Float64Array];
  rows[1][3] = NaN; // node 13: a row, not finite on y
  const base = Float32Array.from(random(7, 3 * count, 30)), column = columnOf(ids);
  const want = Float32Array.from(base);
  let still = 0;
  for (let i = 0; i < count; i++) {
    const at = [0, 1, 2, 3].map((k) => column.get(nodes[4 * i + k]!));
    if (at.some((j) => j === undefined || j === 3)) {
      still++;
      continue;
    }
    for (let c = 0; c < 3; c++) want[3 * i + c] = base[3 * i + c]! + 2.5 * at.reduce<number>((sum, j, k) => sum + weights[4 * i + k]! * rows[c]![j!]!, 0);
  }
  assert.ok(still > 0 && still < count, `${still} of ${count} stay put`);
  const slots = layoutSlots(layout, column), u = slotDisplacements(rows);
  assert.deepEqual(placeGauss(layout, slots, u, 2.5, base, new Float32Array(3 * count)), want);
  const pick = Int32Array.of(31, 2, 7);
  assert.deepEqual(placeGauss(layout, slots, u, 2.5, base, new Float32Array(9), pick), Float32Array.from([...pick].flatMap((i) => [...want.subarray(3 * i, 3 * i + 3)])));
});

test("boundPoints is computeBoundingSphere, bit for bit", () => {
  for (const seed of [1, 2, 3]) {
    const at = Float32Array.from(random(seed, 3 * 500, 40));
    const g = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(at, 3));
    g.computeBoundingSphere();
    const { center, radius } = g.boundingSphere!.clone();
    g.boundingSphere = null;
    boundPoints(g, at);
    assert.deepEqual([...g.boundingSphere!.center.toArray(), g.boundingSphere!.radius], [...center.toArray(), radius]);
  }
});

test("toLinearAll is toLinear of every channel", () => {
  const rgb = Float32Array.from([0.2, 0.9, 0.04, 0.2, 0.9, 0.04, 0.7, 0.9, 0, 0.2, 0.1, 1]);
  assert.deepEqual(toLinearAll(rgb.slice()), rgb.map(toLinear));
});

test("PointGrid.near gives every point within the cell size, column by column and in order within a cell", () => {
  const n = 300, P = random(9, 2 * n, 5), out = new Int32Array(n), r = rngOf(10);
  for (const aligned of [false, true]) {
    const x0 = aligned ? 0 : Math.min(...P.filter((_, i) => i % 2 === 0)), y0 = aligned ? 0 : Math.min(...P.filter((_, i) => i % 2 === 1));
    const grid = new PointGrid(P, n, 0.8, aligned);
    for (let q = 0; q < 200; q++) {
      const x = 14 * r() - 7, y = 14 * r() - 7, want: number[] = [];
      for (let a = -1; a <= 1; a++)
        for (let b = -1; b <= 1; b++)
          for (let i = 0; i < n; i++)
            if (Math.floor((P[2 * i]! - x0) / 0.8) === Math.floor((x - x0) / 0.8) + a && Math.floor((P[2 * i + 1]! - y0) / 0.8) === Math.floor((y - y0) / 0.8) + b) want.push(i);
      assert.deepEqual([...out.subarray(0, grid.near(x, y, out))], want, `(${x}, ${y})`);
    }
  }
});

test("a traced line keeps off the lines drawn before it, whichever way they run", () => {
  // A 60 x 60 grid of points, cracked along a direction that turns across it: the lines crowd where it closes up.
  const n = 3600, P = Float64Array.from({ length: 2 * n }, (_, k) => (k % 2 ? Math.floor(k / 120) : (k / 2) % 60));
  for (const turn of [0, 0.7, 1.4, 2.4]) {
    const angle = (i: number) => turn + 0.9 * Math.sin(P[2 * i]! / 9) + 0.6 * Math.cos(P[2 * i + 1]! / 7);
    const T = Float64Array.from({ length: 2 * n }, (_, k) => (k % 2 ? Math.sin(angle(k >> 1)) : Math.cos(angle(k >> 1))));
    const params = traceParamsFor(1, 1e-6);
    const lines = traceCracks(P, T, Float64Array.from({ length: n }, (_, i) => 1 + ((i * 7) % 11)), params);
    assert.ok(lines.length > 10, `${lines.length} lines`);
    const cells = new Map<string, number[][]>(), cell = (x: number, y: number) => `${Math.floor(x)},${Math.floor(y)}`;
    let closest = Infinity;
    for (const { xy } of lines) {
      const own: number[][] = Array.from({ length: xy.length / 2 }, (_, k) => [xy[2 * k]!, xy[2 * k + 1]!]);
      for (const [x, y] of own as [number, number][])
        for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) for (const q of cells.get(cell(x + a, y + b)) ?? []) closest = Math.min(closest, Math.hypot(q[0]! - x, q[1]! - y));
      for (const q of own) cells.set(cell(q[0]!, q[1]!), [...(cells.get(cell(q[0]!, q[1]!)) ?? []), q]);
    }
    assert.ok(closest >= 0.5 * params.dsep, `two lines ${closest} apart, under half of ${params.dsep}`);
  }
});

test("a crack line's vertices are placed each at its own point of its element", async () => {
  const { v } = await shells({ type: "setCracks", on: true, style: "lines" });
  const { lines, layout } = (v.viewport.layers.layers.cracks as unknown as { traced: { lines: CrackLines; layout: { layout: GaussLayout; placed: Int32Array } } }).traced;
  assert.ok(layout.placed.length > 10);
  const seen = new Set<number>();
  layout.placed.forEach((k, i) => {
    assert.ok(k >= 0 && !seen.has(k), `vertex ${i}: point ${k}`);
    seen.add(k);
    // The corner weights give back the vertex's natural coordinates: corners at (-1, -1), (1, -1), (1, 1), (-1, 1).
    const w = [...layout.layout.weights.subarray(layout.layout.offsets[k]!, layout.layout.offsets[k + 1]!)] as [number, number, number, number];
    const xi = [w[1] + w[2] - w[0] - w[3], w[2] + w[3] - w[0] - w[1]];
    for (const c of [0, 1]) assert.ok(Math.abs(xi[c]! - lines.xi[2 * i + c]!) < 1e-12, `vertex ${i}: ${xi} for ${lines.xi.subarray(2 * i, 2 * i + 2)}`);
  });
});

test("a point is cracked when any component on a layer read is not 0, whatever its sign", () => {
  const nGauss = 2, at = [0, 26, 40]; // of 3 elements x 2 points x 1 layer x 9 components: points 0, 2 and 4
  const values = Float64Array.from({ length: 54 }, (_, k) => (at.includes(k) ? -1e-4 : 0));
  const points = { group: new Int32Array(6), element: Int32Array.of(0, 0, 1, 1, 2, 2), gauss: Int32Array.of(0, 1, 0, 1, 0, 1) };
  assert.deepEqual([...crackedPoints(points, [{ values, layers: [0], nGauss }])], [0, 2, 4]);
});

test("the ticks of the cracked points alone are the ticks of them all, past the room first made for them", () => {
  // Two groups; every fourth point cracked, three cracks a face, on both faces: six ticks a point.
  const nE = 6, nGauss = 4;
  const group = (seed: number): ShellTickGroup => {
    const values = Float64Array.from(random(seed, nE * nGauss * 18, 1e-3), (x, k) => (Math.floor(k / 18) % 4 === 0 ? x : 0));
    return { values, layers: [0, 2], nLayers: 3, nGauss, quaternions: Float64Array.from({ length: 4 * nE }, (_, k) => (k % 4 === 0 ? 1 : 0)), recorded: new Uint8Array(nE).fill(1), thickness: null };
  };
  const groups = [group(3), group(4)], n = 2 * nE * nGauss;
  const points = {
    group: Int32Array.from({ length: n }, (_, i) => Math.floor(i / (nE * nGauss))),
    element: Int32Array.from({ length: n }, (_, i) => Math.floor(i / nGauss) % nE),
    gauss: Int32Array.from({ length: n }, (_, i) => i % nGauss),
  };
  const base = Float32Array.from(random(8, 3 * n, 10));
  const opts = { face: "both", minOpening: 0, halfLength: 0.1, eps: 0.01 } as const;
  const pick = crackedPoints(points, groups);
  assert.deepEqual([...pick], Array.from({ length: n / 4 }, (_, k) => 4 * k));
  const all = buildShellTicks(base, points, groups, opts);
  assert.equal(all.ticks, 6 * pick.length);
  const picked = Float32Array.from([...pick].flatMap((i) => [...base.subarray(3 * i, 3 * i + 3)]));
  assert.deepEqual(buildShellTicks(picked, points, groups, opts, shellFramesOf(groups), pick), all);
});
