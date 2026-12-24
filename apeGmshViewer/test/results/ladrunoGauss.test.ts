// Gauss points from a fork-written .ladruno (ADR 0122 slice 8a, #2187): reader/ladrunoElements.ts
// through reader/ladruno.ts, and main/results.ts serving them.
//
// ladruno_quad2d.ladruno (fixtures/make_ladruno_fixtures.py --quad2d, fork build 79e0623670): a 3 x 2
// grid of unit FourNodeQuad elements 1..6, plane stress, two LoadControl 0.5 steps of a linear model, with
// `-E stress strain`. Its stress and strain buckets are 2 x 2 Gauss buckets (GAUSS_ID 0..3) over
// QUADRATURE/GP_PARAM (+-1/sqrt 3, PARAM_DOMAIN "[-1,1]"); it is stamped with element_index_space "fem".
//
// The oracles name the right answer without the app:
// - values: ladruno_quad2d.oracle.json, written by tests/fixtures/ladruno/make_viewer_gauss_oracle.py with apeGmsh's Python
//   reader (LadrunoReader.read_gauss) on the same file: each Gauss point's element, natural coordinates
//   and value. The step-0 values are half the step-1 ones (a linear model at load factors 0.5 and 1);
// - positions: the recorder's own MODEL/ELEMENTS/.../GLOBAL_GP_COORDS. The natural coordinates the reader
//   offers, put through gmsh's quad4 shape functions over the model's corner nodes, must land on them;
// - refusals: copies of the fixture with one bucket made inconsistent (h5wasm cannot delete a dataset, so
//   each copy adds a bucket built from the original one's values under another result name).

import assert from "node:assert/strict";
import { copyFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { ResultsHost } from "../../src/main/results.ts";
import { LadrunoError, openLadruno, type LadrunoFile } from "../../src/reader/ladruno.ts";
import { uniqueElementIds, type IdList } from "../../src/reader/ladrunoChecks.ts";
import { baryToGmsh, gatherGauss } from "../../src/reader/ladrunoElements.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { gaussFields } from "../../src/state/contour.ts";
import { applyPlan, buildPlan, extrapolationVerdict, shapeOf, type CellOf } from "../../src/state/extrapolation.ts";
import { tempDir } from "../tmpdir.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const QUAD = fixture("ladruno_quad2d.ladruno");
const PORTAL = fixture("ladruno_portal3d.ladruno");
const FRAME = fixture("ladruno_frame3d.ladruno");
const TRUSS = fixture("ladruno_truss2d.ladruno");
const ORACLE = JSON.parse(readFileSync(fixture("ladruno_quad2d.oracle.json"), "utf8")) as {
  reads: { component: string; stage: string; step: number; points: { element: number; natural: number[]; value: number }[] }[];
};
const STAGE = "/MODEL_STAGE[1]";
const ELEMS = `${STAGE}/RESULTS/ON_ELEMENTS`;
const KEY = "31-FourNodeQuad[201:0:0]";
const MODEL_KEY = "31-FourNodeQuad[201:0]";
const STRESS = `stress/${KEY}`;
const STRAIN = `strain/${KEY}`;
const R = 1 / Math.sqrt(3);
/** The model's nodes (row by row from the origin, unit spacing) and elements, as the fork run builds them. */
const NODE_XY = (n: number): [number, number] => [(n - 1) % 4, Math.floor((n - 1) / 4)];
const CONN: Record<number, number[]> = { 1: [1, 2, 6, 5], 2: [2, 3, 7, 6], 3: [3, 4, 8, 7], 4: [5, 6, 10, 9], 5: [6, 7, 11, 10], 6: [7, 8, 12, 11] };

function edited(from: string, edit: (f: h5wasm.File) => void): string {
  const p = join(tempDir("agv-ladruno-gauss-"), "edited.ladruno");
  copyFileSync(from, p);
  const f = new h5wasm.File(p, "a");
  try {
    edit(f);
  } finally {
    f.close();
  }
  return p;
}

function withFile<T>(path: string, body: (r: LadrunoFile) => T): T {
  const r = openLadruno(H5, path);
  try {
    return body(r);
  } finally {
    r.close();
  }
}

type Attrs = { attrs: Record<string, unknown>; delete_attribute(n: string): number; create_attribute(n: string, v: string | number): void };
function setAttr(node: Attrs, key: string, value: string | number | null): void {
  if (Object.keys(node.attrs).includes(key)) node.delete_attribute(key);
  if (value !== null) node.create_attribute(key, value);
}

/** The stress bucket's own datasets, read from the fixture. */
const SRC = (() => {
  const f = new h5wasm.File(QUAD, "r");
  try {
    const ds = (n: string) => f.get(`${ELEMS}/${STRESS}/${n}`) as h5wasm.Dataset;
    return { data: ds("DATA").value as Float64Array, time: ds("TIME").value as Float64Array };
  } finally {
    f.close();
  }
})();

interface BucketSpec {
  gaussId?: number[];
  compNames?: string;
  numComp?: number[];
  multiplicity?: number[];
  fiberId?: number[];
  numColumns?: number | null;
  /** DATA as (T, 6, width); the default is the original stress DATA (2, 6, 12) */
  data?: { values: Float64Array; shape: [number, number, number] };
  time?: Float64Array;
  step?: Int32Array;
  /** the bucket's ID rows; the default is elements 1..6 */
  ids?: number[];
}

/**
 * Add `ON_ELEMENTS/<result>/<key>` to a copy: by default a byte-for-byte rebuild of the stress
 * bucket (4 Gauss points, `sigma11,sigma22,sigma12`), with `spec` overriding one part of it.
 */
function addBucket(f: h5wasm.File, result: string, spec: BucketSpec = {}, key = KEY): void {
  const g = (f.get(ELEMS) as h5wasm.Group).create_group(result).create_group(key);
  const gaussId = spec.gaussId ?? [0, 1, 2, 3];
  const n = gaussId.length;
  const col = (v: number[]) => ({ data: new Int32Array(v), shape: [v.length, 1] });
  const data = spec.data ?? { values: SRC.data, shape: [2, 6, 12] as [number, number, number] };
  const ids = spec.ids ?? [1, 2, 3, 4, 5, 6];
  g.create_dataset({ name: "ID", data: new Int32Array(ids), shape: [ids.length, 1] });
  g.create_dataset({ name: "TIME", data: spec.time ?? SRC.time });
  g.create_dataset({ name: "STEP", data: spec.step ?? new Int32Array([0, 1]) });
  g.create_dataset({ name: "DATA", data: data.values, shape: data.shape });
  const nc = spec.numColumns === undefined ? data.shape[2] : spec.numColumns;
  if (nc !== null) g.create_attribute("NUM_COLUMNS", nc);
  const cm = g.create_group("COLUMN_MAP");
  cm.create_attribute("COMP_NAMES", spec.compNames ?? Array(n).fill("sigma11,sigma22,sigma12").join("\n"));
  cm.create_dataset({ name: "LEVELS", ...col(Array(n).fill(4)) });
  cm.create_dataset({ name: "GAUSS_ID", ...col(gaussId) });
  cm.create_dataset({ name: "NUM_COMP", ...col(spec.numComp ?? Array(n).fill(3)) });
  cm.create_dataset({ name: "MULTIPLICITY", ...col(spec.multiplicity ?? Array(n).fill(1)) });
  cm.create_dataset({ name: "FIBER_ID", ...col(spec.fiberId ?? Array(n).fill(-1)) });
}

/** The refusal of the group `id` on stage_0, or a failed assertion when it was read. */
function refusalOf(path: string, id: string): string[] {
  return withFile(path, (r) => {
    const g = r.index.stages[0]!.gauss.find((x) => x.id === id);
    assert.ok(g, `no gauss group ${id}; groups: ${r.index.stages[0]!.gauss.map((x) => x.id).join(", ")}`);
    assert.deepEqual(g.components, [], `${id} must be refused, never read`);
    assert.throws(() => r.readGaussStep("stage_0", id, `${id.split("/")[0]}/sigma11`, 0), /has no component/);
    return g.refused.map((x) => `${x.component}: ${x.reason}`);
  });
}

/** Each Gauss point's (element, natural coords) -> value at one step, from the reader. */
function readPoints(r: LadrunoFile, component: string, step: number): Map<string, number> {
  const st = r.index.stages[0]!;
  const out = new Map<string, number>();
  for (const g of st.gauss.filter((x) => x.components.includes(component))) {
    const v = r.readGaussStep(st.id, g.id, component, step);
    const e = r.elementIds(st.id, g.id);
    assert.equal(e.mapping, "fem_eid");
    const ids = e.mapping === "fem_eid" ? e.ids : new Float64Array(0);
    assert.equal(v.length, g.nElements * g.nGauss);
    ids.forEach((eid, i) => g.naturalCoords!.forEach((nat, k) => out.set(`${eid}@${nat.join(",")}`, v[i * g.nGauss + k]!)));
  }
  return out;
}

// -- the index -------------------------------------------------------------------

test("a fork-written quad .ladruno indexes its stress and strain buckets as 2 x 2 Gauss groups, named as the file names them", () => {
  withFile(QUAD, (r) => {
    assert.deepEqual(r.index.warnings, []);
    const s = r.index.stages[0]!;
    assert.deepEqual(s.unread, [], "every ON_ELEMENTS bucket of this file is read");
    assert.deepEqual(s.nodes!.components, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy"]);
    assert.deepEqual(
      s.gauss.map((g) => [g.id, g.path, g.classTag, g.intRule, g.nElements, g.nGauss, g.localAxes, g.refused]),
      // In the file's own order (h5wasm's), as every other list of this reader.
      [
        [STRESS, `${ELEMS}/${STRESS}`, 31, 201, 6, 4, false, []],
        [STRAIN, `${ELEMS}/${STRAIN}`, 31, 201, 6, 4, false, []],
      ],
    );
    assert.deepEqual(s.gauss[0]!.components, ["stress/sigma11", "stress/sigma22", "stress/sigma12"]);
    assert.deepEqual(s.gauss[1]!.components, ["strain/eta11", "strain/eta22", "strain/eta12"]);
    // GP_PARAM's rows, in GAUSS_ID order: gmsh's quad4 corner order, +-1/sqrt 3.
    const want = [[-R, -R], [R, -R], [R, R], [-R, R]];
    for (const g of s.gauss) g.naturalCoords!.forEach((row, k) => row.forEach((x, d) => assert.ok(Math.abs(x - want[k]![d]!) < 1e-15)));
    assert.deepEqual(r.elementIndexVerdict(), { verified: true });
    const e = r.elementIds("stage_0", STRESS);
    assert.equal(e.mapping, "fem_eid");
    assert.deepEqual(e.mapping === "fem_eid" ? Array.from(e.ids) : [], [1, 2, 3, 4, 5, 6]);
  });
});

test("oracle: each Gauss value equals Python's LadrunoReader.read_gauss on the same file (committed ladruno_quad2d.oracle.json)", () => {
  withFile(QUAD, (r) => {
    for (const read of ORACLE.reads) {
      const got = readPoints(r, read.component, read.step);
      assert.equal(got.size, read.points.length, `${read.component}: one value per (element, Gauss point)`);
      for (const p of read.points) {
        const v = got.get(`${p.element}@${p.natural.join(",")}`);
        assert.equal(v, p.value, `${read.component} step ${read.step}, element ${p.element} at (${p.natural.join(", ")})`);
      }
    }
    // A linear model: step 0 (load factor 0.5) is half of step 1, so the history reads the same Gauss point.
    const one = ORACLE.reads.find((x) => x.component === "stress/sigma11" && x.step === 1)!;
    const half = readPoints(r, "stress/sigma11", 0);
    for (const p of one.points) assert.ok(Math.abs(half.get(`${p.element}@${p.natural.join(",")}`)! - p.value / 2) < 1e-9 * Math.max(1, Math.abs(p.value)));
  });
});

test("readGaussRows is readGaussStep stacked step-major; a bad range or component is an argument error", () => {
  withFile(QUAD, (r) => {
    const rows = r.readGaussRows("stage_0", STRESS, "stress/sigma22", 0, 2);
    const s0 = r.readGaussStep("stage_0", STRESS, "stress/sigma22", 0);
    const s1 = r.readGaussStep("stage_0", STRESS, "stress/sigma22", 1);
    assert.deepEqual(Array.from(rows), [...s0, ...s1]);
    assert.throws(() => r.readGaussRows("stage_0", STRESS, "stress/sigma22", 1, 3), /not a range inside stage stage_0/);
    assert.throws(() => r.readGaussStep("stage_0", STRESS, "stress/sigma22", 2), /outside stage stage_0/);
    assert.throws(() => r.readGaussStep("stage_0", STRESS, "DISPLACEMENT/Ux", 0), /has no component "DISPLACEMENT\/Ux"/);
    assert.throws(() => r.readGaussStep("stage_0", "stress/nope", "stress/sigma11", 0), /no gauss group "stress\/nope"/);
  });
});

test("gatherGauss maps DATA columns to element-major Gauss order, and refuses a short read", () => {
  // 1 step, 2 elements, columns 4..8 (width 4); Gauss point g lives in column cols[g].
  const raw = new Float64Array([10, 11, 12, 13, 20, 21, 22, 23]);
  assert.deepEqual(Array.from(gatherGauss(raw, 1, 2, 4, 8, new Int32Array([7, 4]))), [13, 10, 23, 20]);
  assert.throws(() => gatherGauss(raw.subarray(0, 7), 1, 2, 4, 8, new Int32Array([7, 4])), RangeError);
});

// -- positions ---------------------------------------------------------------------

test("positions: GP_PARAM through gmsh's quad4 shape functions lands on the recorder's GLOBAL_GP_COORDS", () => {
  const f = new h5wasm.File(QUAD, "r");
  let global: Float64Array;
  try {
    global = (f.get(`${STAGE}/MODEL/ELEMENTS/${MODEL_KEY}/GLOBAL_GP_COORDS`) as h5wasm.Dataset).value as Float64Array;
  } finally {
    f.close();
  }
  withFile(QUAD, (r) => {
    const g = r.index.stages[0]!.gauss.find((x) => x.id === STRESS)!;
    const N = shapeOf(3)!.N;
    for (let e = 0; e < 6; e++) {
      const corners = CONN[e + 1]!.map(NODE_XY);
      g.naturalCoords!.forEach((nat, k) => {
        const w = N(nat);
        const x = w.reduce((a, wi, c) => a + wi * corners[c]![0], 0);
        const y = w.reduce((a, wi, c) => a + wi * corners[c]![1], 0);
        assert.ok(Math.abs(x - global[e * 8 + 2 * k]!) < 1e-12 && Math.abs(y - global[e * 8 + 2 * k + 1]!) < 1e-12, `element ${e + 1}, Gauss point ${k}`);
      });
    }
  });
});

test("extrapolation to nodes works unchanged: the plan carries the recorded x of each Gauss point to each node's x", () => {
  withFile(QUAD, (r) => {
    const st = r.index.stages[0]!;
    const g = st.gauss.find((x) => x.id === STRESS)!;
    const e = r.elementIds(st.id, g.id);
    const eids = e.mapping === "fem_eid" ? e.ids : new Float64Array(0);
    const cellOf: CellOf = (id) => (CONN[id] ? { code: 3, nodes: CONN[id]! } : null);
    const input = [{ id: g.id, nElements: g.nElements, nGauss: g.nGauss, eids, naturalCoords: g.naturalCoords }];
    assert.deepEqual(extrapolationVerdict(input, cellOf), { corners: null, matrix: null });
    const plan = buildPlan("gauss_node", input, cellOf);
    // A Gauss field whose value is the point's x (linear, so least squares is exact at the corners).
    const xs = new Float64Array(6 * 4);
    for (let i = 0; i < 6; i++) {
      const corners = CONN[eids[i]!]!.map(NODE_XY);
      g.naturalCoords!.forEach((nat, k) => (xs[i * 4 + k] = shapeOf(3)!.N(nat).reduce((a, w, c) => a + w * corners[c]![0], 0)));
    }
    const out = applyPlan(plan, [xs]);
    plan.nodeIds.forEach((n, i) => assert.ok(Math.abs(out.nodal![i]! - NODE_XY(n)[0]) < 1e-12, `node ${n}`));
  });
});

test("a PARAM_DOMAIN other than [-1,1] still reads the Gauss values, offers no natural coordinates, and says why", () => {
  const p = edited(QUAD, (f) => setAttr(f.get(`${STAGE}/MODEL/ELEMENTS/${MODEL_KEY}`) as unknown as Attrs, "PARAM_DOMAIN", "bary"));
  withFile(p, (r) => {
    const s = r.index.stages[0]!;
    assert.deepEqual(s.gauss.map((g) => [g.id, g.components.length, g.naturalCoords]), [
      [STRESS, 3, null],
      [STRAIN, 3, null],
    ]);
    assert.equal(r.index.warnings.length, 2);
    // The at-nodes refusal names the domain cause, never "not floating point" alone.
    const g = s.gauss[0]!;
    const v = extrapolationVerdict([{ id: g.id, nElements: 6, nGauss: 4, eids: new Float64Array([1, 2, 3, 4, 5, 6]), naturalCoords: g.naturalCoords }], (id) => ({ code: 3, nodes: CONN[id]! }));
    assert.match(v.matrix!, /stress\/31-FourNodeQuad\[201:0:0\] has no natural coordinates .*PARAM_DOMAIN is not "\[-1,1\]"/);
    assert.match(r.index.warnings[0]!, /stress\/31-FourNodeQuad\[201:0:0\]: .*PARAM_DOMAIN is "bary", but TOPOLOGY "quad" is not a simplex with a known barycentric frame .*; its Gauss points are read, but not extrapolated to nodes/);
  });
  const p01 = edited(QUAD, (f) => setAttr(f.get(`${STAGE}/MODEL/ELEMENTS/${MODEL_KEY}`) as unknown as Attrs, "PARAM_DOMAIN", "[0,1]"));
  withFile(p01, (r) => {
    assert.deepEqual(r.index.stages[0]!.gauss.map((g) => g.naturalCoords), [null, null]);
    assert.match(r.index.warnings[0]!, /PARAM_DOMAIN is "\[0,1\]", not "\[-1,1\]"; its Gauss points are read, but not extrapolated to nodes/);
  });
});

// -- #3272: PARAM_DOMAIN is read as Python's `_ladruno_element_io.py` `_basis_attr` reads it ----------------
//
// `_decode_str(value).strip()`: every whitespace character off both ends. Each case writes the element
// group's PARAM_DOMAIN as a variable-length string, or (`fixed`) as a fixed-length string of exactly
// these bytes, as the fork writes it; h5wasm cuts a fixed-length string at its first NUL, and h5py's
// numpy.bytes_ drops trailing NULs, so NUL padding reads as the text before it on both sides. The
// verdicts are Python's for the same h5py-written values (the PR body holds the probe). Layer groups
// (reader/ladrunoLayers.ts) read the same attribute through the same rule; the shells fixture's
// 203-ASDShellQ4[201:0] carries both layer buckets.

// An array `value` is a two-element fixed-length attribute, h5py's `np.array([...], dtype="S<n>")`:
// Python's `_decode_str` reads `.flat[0]`, so the second element never counts.
type ParamDomainCase = { value: string | readonly string[] | null; fixed?: boolean; python: string };
const domainCases: ParamDomainCase[] = [
  { value: "[-1,1] ", python: "[-1,1]" },
  { value: " [-1,1]", python: "[-1,1]" },
  { value: "[-1,1]\t\n", python: "[-1,1]" },
  { value: "\u00a0[-1,1]\u3000", python: "[-1,1]" },
  { value: "[-1,1] ", fixed: true, python: "[-1,1]" },
  { value: "[-1,1]\0\0", fixed: true, python: "[-1,1]" },
  { value: "bary ", python: "bary" },
  { value: "", python: "" },
  { value: " \t ", python: "" },
  { value: "\ufeff[-1,1]", python: "\ufeff[-1,1]" },
  { value: ["[-1,1]", "x"], fixed: true, python: "[-1,1]" },
  { value: ["x", "[-1,1]"], fixed: true, python: "x" },
  { value: null, python: "(absent)" },
];
const SHELLS = fixture("ladruno_shells3d.ladruno");
const SHELL_MODEL = "203-ASDShellQ4[201:0]";

function withDomain(from: string, model: string, c: ParamDomainCase): string {
  return edited(from, (f) => {
    const g = f.get(`${STAGE}/MODEL/ELEMENTS/${model}`) as unknown as Attrs & { create_attribute(n: string, v: string | string[], shape: null, dtype: string): void };
    setAttr(g, "PARAM_DOMAIN", null);
    if (c.value === null) return;
    const width = Math.max(...[c.value].flat().map((s) => Buffer.byteLength(s)));
    if (c.fixed) g.create_attribute("PARAM_DOMAIN", typeof c.value === "string" ? c.value : [...c.value], null, `S${width}`);
    else g.create_attribute("PARAM_DOMAIN", c.value as string);
  });
}

for (const c of domainCases) {
  const shown = `${c.value === null ? "(absent)" : JSON.stringify(c.value)}${c.fixed ? " (fixed-length)" : ""}`;
  test(`#3272: element and layer groups read PARAM_DOMAIN ${shown} as Python does (${JSON.stringify(c.python)})`, () => {
    withFile(withDomain(QUAD, MODEL_KEY, c), (r) => {
      const s = r.index.stages[0]!;
      const domainWarnings = r.index.warnings.filter((w) => w.includes("PARAM_DOMAIN"));
      if (c.python === "[-1,1]") {
        const want = [[-R, -R], [R, -R], [R, R], [-R, R]];
        for (const g of s.gauss) g.naturalCoords!.forEach((row, k) => row.forEach((x, d) => assert.ok(Math.abs(x - want[k]![d]!) < 1e-15)));
        assert.deepEqual(domainWarnings, []);
      } else {
        assert.deepEqual(s.gauss.map((g) => g.naturalCoords), [null, null]);
        assert.equal(domainWarnings.length, 2, r.index.warnings.join("\n"));
        if (c.python === "bary") assert.match(domainWarnings[0]!, /@PARAM_DOMAIN is "bary", but TOPOLOGY "quad" is not a simplex/);
        else {
          const quoted = c.value === null ? "null" : JSON.stringify(c.python);
          assert.ok(domainWarnings[0]!.includes(`@PARAM_DOMAIN is ${quoted}, not "[-1,1]"`), domainWarnings[0]);
        }
      }
    });
    withFile(withDomain(SHELLS, SHELL_MODEL, c), (r) => {
      const layers = r.index.stages[0]!.layers ?? [];
      assert.equal(layers.length, 4);
      const want = c.python === "[-1,1]" ? [[-R, -R], [R, -R], [R, R], [-R, R]] : null;
      for (const g of layers) assert.deepEqual(g.naturalCoords, want, g.id);
    });
  });
}

// -- "bary" simplex rules (#2187 follow-up) ---------------------------------------------
//
// The writer's frame, from the fork's source: a Lagrange tri/tet (and BezierTet10) weights node k by
// GP_PARAM column k and the last node by 1 - sum (Ladruno_ElementResults.h computeGlobalGP); BezierTri6
// weights nodes 1 and 2 by its two columns and node 0 by 1 - sum (BezierTri6.cpp N0 = xi3^2). These
// helpers are that frame, written out per element, and never call the reader.

/** The weight the writer gives each element node at one GP_PARAM row. */
function writerWeights(row: readonly number[], family: string, topology: string): number[] {
  const rest = 1 - row.reduce((a, x) => a + x, 0);
  return topology === "tri" && family === "bernstein" ? [rest, ...row] : [...row, rest];
}

const near = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) < 1e-14);

/** The GP_PARAM row the writer stores for vertex k (weight 1 on node k). */
function vertexRow(k: number, ndir: number, family: string, topology: string): number[] {
  const row = Array<number>(ndir).fill(0);
  const col = topology === "tri" && family === "bernstein" ? k - 1 : k;
  if (col >= 0 && col < ndir) row[col] = 1;
  return row;
}

test("baryToGmsh: each vertex and the centroid land on the node the writer weights, through the viewer's own shape functions", () => {
  for (const [topology, family, code] of [["tri", "lagrange", 2], ["tri", "bernstein", 2], ["tet", "lagrange", 4], ["tet", "bernstein", 4]] as const) {
    const ndir = topology === "tri" ? 2 : 3;
    const N = shapeOf(code)!.N;
    for (let k = 0; k <= ndir; k++) {
      const row = vertexRow(k, ndir, family, topology);
      const want = Array.from({ length: ndir + 1 }, (_, i) => (i === k ? 1 : 0));
      assert.ok(near(writerWeights(row, family, topology), want), `${topology}/${family} vertex ${k}: the helper's row`);
      const got = baryToGmsh([row], topology, family);
      assert.ok(typeof got !== "string", `${topology}/${family}: ${String(got)}`);
      assert.ok(near(N(got[0]!), want), `${topology}/${family} vertex ${k}: N = [${N(got[0]!).join(", ")}]`);
    }
    const centroid = Array<number>(ndir).fill(1 / (ndir + 1));
    assert.ok(near(N((baryToGmsh([centroid], topology, family) as number[][])[0]!), Array<number>(ndir + 1).fill(1 / (ndir + 1))), `${topology}/${family} centroid`);
    // An off-centre point tells the frames apart: the viewer's weights are the writer's, node for node.
    const pt = topology === "tri" ? [0.6, 0.3] : [0.5, 0.3, 0.15];
    assert.ok(near(N((baryToGmsh([pt], topology, family) as number[][])[0]!), writerWeights(pt, family, topology)), `${topology}/${family} off-centre`);
  }
  // Node-0-first, spelled out: a Lagrange tri's (L1, L2) is gmsh (L2, 1 - L1 - L2); a bernstein tri's is as stored.
  assert.ok(near((baryToGmsh([[0.6, 0.3]], "tri", "lagrange") as number[][])[0]!, [0.3, 0.1]));
  assert.deepEqual(baryToGmsh([[0.6, 0.3]], "tri", "bernstein"), [[0.6, 0.3]]);
});

test("baryToGmsh refuses, by name, a frame it cannot tell: an unknown TOPOLOGY or FAMILY, or a row of the wrong width", () => {
  // "triangle" is not schema v1 vocabulary (tims-workbench's enrich_native_ladruno writes it over the recorder's "tri").
  assert.match(String(baryToGmsh([[0.2, 0.2]], "triangle", "bernstein")), /TOPOLOGY "triangle" is not a simplex with a known barycentric frame \(known: "tri", "tet"\)/);
  assert.match(String(baryToGmsh([[0.2, 0.2]], "quad", "lagrange")), /TOPOLOGY "quad"/);
  assert.match(String(baryToGmsh([[0.2, 0.2]], "tri", "nurbs")), /no known barycentric frame for TOPOLOGY "tri", FAMILY "nurbs"/);
  assert.match(String(baryToGmsh([[0.2, 0.2]], "tri", undefined)), /FAMILY null/);
  assert.match(String(baryToGmsh([[0.2, 0.2, 0.2]], "tri", "lagrange")), /not the 2 free barycentric coordinates of a tri/);
});

/** A skewed element of each gmsh code: node k's coordinates (a tri lies in z = 0). */
const SIMPLEX_XYZ: Record<number, [number, number, number][]> = {
  2: [[0.3, 0.1, 0], [2.1, 0.4, 0], [0.7, 1.9, 0]],
  4: [[0.2, 0.1, 0.05], [1.7, 0.3, 0.2], [0.4, 1.6, 0.1], [0.5, 0.6, 2.2]],
};
const fieldAt = ([x, y, z]: readonly number[]) => x! + 2 * y! + 3 * z!;

/**
 * A copy of the quad fixture with one more element group `<key>[0]` (TOPOLOGY, FAMILY, PARAM_DOMAIN "bary",
 * GP_PARAM `gp`) and its bucket under result `simplex`: element 101, two steps, one component `f` per Gauss
 * point, f = x + 2y + 3z at the point the writer's frame places (step 1; step 0 is half).
 */
function withSimplexGroup(key: string, topology: string, family: string, gp: number[][], code: number): string {
  const xyz = SIMPLEX_XYZ[code]!;
  const f1 = gp.map((row) => writerWeights(row, family, topology).reduce((a, w, n) => a + w * fieldAt(xyz[n]!), 0));
  return edited(QUAD, (f) => {
    const m = (f.get(`${STAGE}/MODEL/ELEMENTS`) as h5wasm.Group).create_group(`${key}[0]`);
    for (const [k, v] of [["TOPOLOGY", topology], ["FAMILY", family], ["PARAM_DOMAIN", "bary"]] as const) m.create_attribute(k, v);
    m.create_attribute("INTEGRATION_RULE", 1000);
    m.create_dataset({ name: "CONNECTIVITY", data: new Int32Array([101, ...xyz.map((_, n) => 1001 + n)]), shape: [1, 1 + xyz.length] });
    m.create_group("QUADRATURE").create_dataset({ name: "GP_PARAM", data: new Float64Array(gp.flat()), shape: [gp.length, gp[0]!.length] });
    const G = gp.length;
    addBucket(
      f,
      "simplex",
      {
        gaussId: [...Array(G).keys()],
        compNames: Array(G).fill("f").join("\n"),
        numComp: Array(G).fill(1),
        data: { values: new Float64Array([...f1.map((v) => v / 2), ...f1]), shape: [2, 1, G] },
        ids: [101],
      },
      `${key}[0:0]`,
    );
  });
}

test("a bary group's Gauss points extrapolate exactly onto each corner: a linear field sampled where the writer puts them comes back as the corners' values", () => {
  const AL = 0.5854101966249685;
  const BE = 0.1381966011250105;
  const TET4 = [[AL, BE, BE], [BE, AL, BE], [BE, BE, AL], [BE, BE, BE]];
  const TRI3 = [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]];
  const cases = [
    // FourNodeTetrahedron on the fork's 4-point (alpha, beta) cycle (getStandardQuadrature, TenNodeTetrahedron's rule).
    { key: "179-FourNodeTetrahedron", topology: "tet", family: "lagrange", code: 4, gp: TET4 },
    // BezierTet10 is node-0-first too (corners only: gmsh tet10 projects onto tet4).
    { key: "33001-BezierTet10", topology: "tet", family: "bernstein", code: 4, gp: TET4 },
    // A Lagrange triangle (node-0-first) and BezierTri6 (gmsh already), on BezierTri6's own GP3_xi rule.
    { key: "33016-LadrunoLST", topology: "tri", family: "lagrange", code: 2, gp: TRI3 },
    { key: "33000-BezierTri6", topology: "tri", family: "bernstein", code: 2, gp: TRI3 },
  ];
  for (const c of cases) {
    const xyz = SIMPLEX_XYZ[c.code]!;
    withFile(withSimplexGroup(c.key, c.topology, c.family, c.gp, c.code), (r) => {
      const st = r.index.stages[0]!;
      const g = st.gauss.find((x) => x.id === `simplex/${c.key}[0:0]`);
      assert.ok(g?.naturalCoords, `${c.key}: no natural coordinates; warnings: ${r.index.warnings.join(" | ")}`);
      assert.deepEqual(r.index.warnings.filter((w) => w.includes(c.key)), [], c.key);
      const nodes = xyz.map((_, n) => 1001 + n);
      const cellOf: CellOf = (id) => (id === 101 ? { code: c.code, nodes } : null);
      const input = [{ id: g.id, nElements: 1, nGauss: g.nGauss, eids: new Float64Array([101]), naturalCoords: g.naturalCoords }];
      assert.deepEqual(extrapolationVerdict(input, cellOf), { corners: null, matrix: null }, c.key);
      const plan = buildPlan("gauss_node", input, cellOf);
      const out = applyPlan(plan, [r.readGaussStep(st.id, g.id, "simplex/f", 1)]);
      plan.nodeIds.forEach((n, i) => {
        const want = fieldAt(xyz[n - 1001]!);
        assert.ok(Math.abs(out.nodal![i]! - want) < 1e-12, `${c.key}: node ${n} reads ${out.nodal![i]}, want ${want}`);
      });
      // The Gauss markers' positions (shapeOf over the corners) are the writer's, point for point.
      g.naturalCoords.forEach((nat, k) => {
        const w = shapeOf(c.code)!.N(nat);
        const want = writerWeights(c.gp[k]!, c.family, c.topology);
        assert.ok(near(w, want), `${c.key} Gauss point ${k}: N = [${w.join(", ")}], writer [${want.join(", ")}]`);
      });
    });
  }
});

test("a bary group whose frame cannot be told reads its values, offers no natural coordinates, and names the class", () => {
  const cases = [
    ["triangle", "bernstein", /TOPOLOGY "triangle" is not a simplex/],
    ["tri", "custom", /no known barycentric frame for TOPOLOGY "tri", FAMILY "custom"/],
  ] as const;
  for (const [topology, family, why] of cases) {
    withFile(withSimplexGroup("33000-BezierTri6", topology, family, [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]], 2), (r) => {
      const g = r.index.stages[0]!.gauss.find((x) => x.id === "simplex/33000-BezierTri6[0:0]")!;
      assert.equal(g.components.length, 1);
      assert.equal(g.naturalCoords, null);
      const w = r.index.warnings.filter((x) => x.includes("33000-BezierTri6"));
      assert.equal(w.length, 1);
      assert.match(w[0]!, why);
      assert.match(w[0]!, /PARAM_DOMAIN is "bary", but .*; its Gauss points are read, but not extrapolated to nodes/);
    });
  }
});

test("baryToGmsh refuses, by name, a row that is not a point of the simplex; rounding in the writer's rule table still reads", () => {
  for (const [topology, family] of [["tri", "lagrange"], ["tri", "bernstein"], ["tet", "lagrange"], ["tet", "bernstein"]] as const) {
    const ndir = topology === "tri" ? 2 : 3;
    const inside = Array<number>(ndir).fill(0.2);
    // Weights summing above 1 (the implicit node's weight 1 - Σ is negative), a negative weight, a non-finite one.
    const over = Array<number>(ndir).fill(0.6);
    const negative = [...inside.slice(1), -0.05];
    const nan = [...inside.slice(1), Number.NaN];
    for (const bad of [over, negative, nan]) {
      const got = baryToGmsh([inside, bad], topology, family);
      assert.equal(typeof got, "string", `${topology}/${family} [${bad.join(", ")}] must be refused`);
      assert.match(String(got), new RegExp(`GP_PARAM row 1 = \\[.*\\] is not a point of the ${topology}`));
    }
    // A vertex written with rounding (Σ = 1 + 1e-15, a weight of -1e-16) is the vertex: read, not refused.
    const rounded = Array<number>(ndir).fill(0);
    rounded[0] = 1 + 1e-15;
    assert.equal(typeof baryToGmsh([rounded], topology, family), "object", `${topology}/${family}: rounding refused`);
    assert.equal(typeof baryToGmsh([[...inside.slice(1), -1e-16]], topology, family), "object", `${topology}/${family}: -1e-16 refused`);
  }
});

test("a bary group with a GP_PARAM row outside the simplex reads its values, offers no natural coordinates, and names the row", () => {
  // BezierTri6's GP3_xi rule with its last row pushed off the element (1/6 + 0.9 > 1): no frame places it inside.
  withFile(withSimplexGroup("33000-BezierTri6", "tri", "bernstein", [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 0.9]], 2), (r) => {
    const g = r.index.stages[0]!.gauss.find((x) => x.id === "simplex/33000-BezierTri6[0:0]")!;
    assert.equal(g.components.length, 1, "the values are still read");
    assert.equal(g.naturalCoords, null, "no point is placed off the element");
    const w = r.index.warnings.filter((x) => x.includes("33000-BezierTri6"));
    assert.equal(w.length, 1);
    assert.match(w[0]!, /PARAM_DOMAIN is "bary", but its GP_PARAM row 2 = \[0\.16666666666666666, 0\.9\] is not a point of the tri/);
  });
});

/**
 * Python and the viewer read the same committed fork files (tests/fixtures/simplex_gp/, the fork's own recorder
 * output, which tests/results/test_gauss_simplex_coords.py reads with Python). The golden rows are Python's
 * `gp_param_to_gmsh` of each "bary" group, printed by:
 *   python -c "import h5py; from apeGmsh.results.readers._ladruno_element_io import gp_param_to_gmsh, _basis_attr; ..."
 * over MODEL_STAGE[1]/MODEL/ELEMENTS/<group>, with that group's PARAM_DOMAIN, TOPOLOGY and FAMILY (#3071).
 */
const SIMPLEX_GP = (name: string) => fileURLToPath(new URL(`../../../tests/fixtures/simplex_gp/${name}`, import.meta.url));
const PY_A = 0.5854101966249685;
const PY_B = 0.1381966011250105;
const PYTHON_GMSH: Record<string, Record<string, number[][]>> = {
  "tri.ladruno": {
    // Tri31: lagrange, node-0-first.
    "33-Tri31": [[0.3333333333333333, 0.33333333333333337]],
    // BezierTri6: bernstein triangle, gmsh already (node 0 carries 1 - Σ).
    "33000-BezierTri6": [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]],
  },
  "tet.ladruno": {
    "179-FourNodeTetrahedron": [[0.25, 0.25, 0.25]],
    "256-TenNodeTetrahedron": [[PY_B, PY_B, 0.13819660112501042], [PY_A, PY_B, 0.13819660112501042], [PY_B, PY_A, 0.13819660112501042], [PY_B, PY_B, PY_A]],
    // BezierTet10: bernstein tet, node-0-first like Lagrange (its rule table is written to 15 digits).
    "33001-BezierTet10": [
      [0.138196601125011, 0.138196601125011, 0.1381966011250101],
      [0.585410196624968, 0.138196601125011, 0.1381966011250101],
      [0.138196601125011, 0.585410196624968, 0.13819660112500998],
      [0.138196601125011, 0.138196601125011, 0.585410196624967],
    ],
  },
};

test("Python and the viewer agree: each bary group of tests/fixtures/simplex_gp/{tri,tet}.ladruno has Python gp_param_to_gmsh's gmsh rows", () => {
  for (const [file, golden] of Object.entries(PYTHON_GMSH)) {
    withFile(SIMPLEX_GP(file), (r) => {
      const seen = new Set<string>();
      for (const g of r.index.stages[0]!.gauss) {
        const cls = Object.keys(golden).find((c) => g.id.includes(`/${c}[`));
        if (!cls) continue;
        seen.add(cls);
        const want = golden[cls]!;
        assert.ok(g.naturalCoords, `${file} ${g.id}: no natural coordinates; warnings: ${r.index.warnings.join(" | ")}`);
        assert.equal(g.naturalCoords.length, want.length, `${file} ${g.id}`);
        g.naturalCoords.forEach((row, k) =>
          assert.ok(row.length === want[k]!.length && row.every((x, i) => Math.abs(x - want[k]![i]!) <= 1e-15), `${file} ${g.id} point ${k}: [${row.join(", ")}] vs Python [${want[k]!.join(", ")}]`),
        );
      }
      assert.deepEqual([...seen].sort(), Object.keys(golden).sort(), `${file}: every bary class is read as a Gauss group`);
      assert.deepEqual(r.index.warnings.filter((w) => /PARAM_DOMAIN is "bary"/.test(w)), [], `${file}: no bary group is refused`);
    });
  }
});

// -- element ids --------------------------------------------------------------------

test("element rows are FEM ids only under element_index_space = \"fem\"; otherwise unverified, with the reason", () => {
  for (const [value, reason] of [
    // reader/ladruno.ts reports "ops_tag" as malformed (schema §7b.1 allows "fem" or no attribute).
    ["ops_tag", /element_index_space = "ops_tag".*not known to be FEM element ids/],
    [null, /has no @element_index_space/],
  ] as const) {
    const p = edited(QUAD, (f) => setAttr(f.get("INFO/PROVENANCE") as unknown as Attrs, "element_index_space", value));
    withFile(p, (r) => {
      const v = r.elementIndexVerdict();
      assert.equal(v.verified, false);
      const e = r.elementIds("stage_0", STRESS);
      assert.equal(e.mapping, "unverified");
      if (e.mapping === "unverified") {
        assert.match(e.reason, reason);
        assert.deepEqual(Array.from(e.rawIndex), [1, 2, 3, 4, 5, 6]);
      }
    });
  }
});

// -- refusals by name (mutations) ---------------------------------------------------

test("mutation: a GAUSS_ID shortened to 3 rows refuses the bucket by name, never read", () => {
  // Only GAUSS_ID is short: COMP_NAMES and NUM_COMP keep their 4 rows, as in the file.
  const four = { compNames: Array(4).fill("sigma11,sigma22,sigma12").join("\n"), numComp: [3, 3, 3, 3] };
  const p = edited(QUAD, (f) => addBucket(f, "short", { gaussId: [0, 1, 2], ...four }));
  const reasons = refusalOf(p, `short/${KEY}`);
  assert.ok(reasons.length > 0 && reasons.every((x) => /GAUSS_ID/.test(x)), reasons.join("\n"));
  // The file's own buckets still read.
  withFile(p, (r) => assert.deepEqual(r.index.stages[0]!.gauss.find((g) => g.id === STRESS)!.refused, []));
});

test("mutation: a consistent 3-point bucket against a 4-row GP_PARAM is refused: the counts disagree", () => {
  const keep = (k: number) => k % 12 < 9;
  const values = SRC.data.filter((_, i) => keep(i));
  const p = edited(QUAD, (f) =>
    addBucket(f, "three", { gaussId: [0, 1, 2], data: { values: Float64Array.from(values), shape: [2, 6, 9] } }),
  );
  assert.deepEqual(refusalOf(p, `three/${KEY}`), [
    "three/sigma11: /MODEL_STAGE[1]/RESULTS/ON_ELEMENTS/three/31-FourNodeQuad[201:0:0]/COLUMN_MAP/GAUSS_ID lists 3 Gauss points and /MODEL_STAGE[1]/MODEL/ELEMENTS/31-FourNodeQuad[201:0]/QUADRATURE/GP_PARAM 4: the counts disagree",
    "three/sigma22: /MODEL_STAGE[1]/RESULTS/ON_ELEMENTS/three/31-FourNodeQuad[201:0:0]/COLUMN_MAP/GAUSS_ID lists 3 Gauss points and /MODEL_STAGE[1]/MODEL/ELEMENTS/31-FourNodeQuad[201:0]/QUADRATURE/GP_PARAM 4: the counts disagree",
    "three/sigma12: /MODEL_STAGE[1]/RESULTS/ON_ELEMENTS/three/31-FourNodeQuad[201:0:0]/COLUMN_MAP/GAUSS_ID lists 3 Gauss points and /MODEL_STAGE[1]/MODEL/ELEMENTS/31-FourNodeQuad[201:0]/QUADRATURE/GP_PARAM 4: the counts disagree",
  ]);
});

test("mutation: NUM_COLUMNS that is not the sum of MULTIPLICITY * NUM_COMP is refused; so is a missing one", () => {
  const p = edited(QUAD, (f) => {
    addBucket(f, "wide", { numColumns: 13 });
    addBucket(f, "nocols", { numColumns: null });
    addBucket(f, "numcomp", { numComp: [3, 3, 3, 2] });
  });
  assert.match(refusalOf(p, `wide/${KEY}`)[0]!, /NUM_COLUMNS = 13, the column map sums MULTIPLICITY \* NUM_COMP to 12, and DATA has 12 columns: they must agree/);
  assert.match(refusalOf(p, `nocols/${KEY}`)[0]!, /has no integer NUM_COLUMNS attribute/);
  assert.match(refusalOf(p, `numcomp/${KEY}`)[0]!, /NUM_COMP\[3\] = 2 but COMP_NAMES line 3 names 3 components/);
});

test("seam partial writes: a DATA step axis that disagrees with TIME and STEP is refused, never read short", () => {
  const p = edited(QUAD, (f) => addBucket(f, "short_steps", { data: { values: SRC.data.slice(0, 72), shape: [1, 6, 12] } }));
  assert.match(refusalOf(p, `short_steps/${KEY}`)[0]!, /holds 1 steps, TIME 2 and STEP 2: the step axes disagree/);
  const q = edited(QUAD, (f) => addBucket(f, "other_time", { time: new Float64Array([0.25, 0.5]) }));
  assert.match(refusalOf(q, `other_time/${KEY}`)[0]!, /TIME is not the stage's time/);
});

test("seam partial writes: a DATA element axis that disagrees with ID is refused", () => {
  const p = edited(QUAD, (f) => addBucket(f, "short_ids", { ids: [1, 2, 3, 4, 5] }));
  assert.match(refusalOf(p, `short_ids/${KEY}`)[0]!, /DATA has 6 element rows and .*\/ID 5 ids \(a partial write\)/);
});

/** A copy with a second quad element group `31-FourNodeQuad[201:1]` (GP_PARAM copied, GLOBAL_GP_COORDS `width` wide) and a stress bucket of it, elements 7..12. */
function secondGroup(width: number): string {
  // h5wasm cannot rewrite the fixture's model group, so the copy adds a second one and a bucket of it.
  return edited(QUAD, (f) => {
    const src = f.get(`${STAGE}/MODEL/ELEMENTS/${MODEL_KEY}/QUADRATURE/GP_PARAM`) as h5wasm.Dataset;
    const grp = (f.get(`${STAGE}/MODEL/ELEMENTS`) as h5wasm.Group).create_group("31-FourNodeQuad[201:1]");
    grp.create_attribute("PARAM_DOMAIN", "[-1,1]");
    grp.create_group("QUADRATURE").create_dataset({ name: "GP_PARAM", data: src.value as Float64Array, shape: [4, 2] });
    grp.create_dataset({ name: "GLOBAL_GP_COORDS", data: new Float64Array(6 * width), shape: [6, width] });
    // Other elements than the first bucket's 1..6: one element in two buckets of a token is refused (#2316).
    addBucket(f, "stress", { ids: [7, 8, 9, 10, 11, 12] }, "31-FourNodeQuad[201:1:0]");
  });
}

test("positions: a GLOBAL_GP_COORDS whose width is no multiple of GP_PARAM's rows refuses the bucket", () => {
  assert.match(refusalOf(secondGroup(7), "stress/31-FourNodeQuad[201:1:0]")[0]!, /GLOBAL_GP_COORDS has shape \(6, 7\), not \(elements, 4 x dimension\)/);
  // The same group with an 8-wide GLOBAL_GP_COORDS reads: the refusal is the width, nothing else.
  withFile(secondGroup(8), (r) => {
    const g = r.index.stages[0]!.gauss.find((x) => x.id === "stress/31-FourNodeQuad[201:1:0]")!;
    assert.deepEqual(g.refused, []);
    assert.equal(g.components.length, 3);
  });
});

test("seam degenerate: a bucket with no Gauss point (G == 0) is refused alone", () => {
  const p = edited(QUAD, (f) => addBucket(f, "empty", { gaussId: [], compNames: "", data: { values: new Float64Array(0), shape: [2, 6, 0] } }));
  withFile(p, (r) => {
    const g = r.index.stages[0]!.gauss.find((x) => x.id === `empty/${KEY}`)!;
    assert.equal(g.nGauss, 0);
    assert.deepEqual(g.components, []);
    assert.equal(g.refused.length, 1);
    assert.match(g.refused[0]!.reason, /lists no Gauss point \(G == 0\)/);
    assert.deepEqual(r.index.stages[0]!.gauss.filter((x) => x.refused.length === 0).map((x) => x.id), [STRESS, STRAIN]);
  });
});

test("COMP_NAMES that differ between Gauss points refuse the bucket", () => {
  const p = edited(QUAD, (f) => addBucket(f, "mixed", { compNames: "sigma11,sigma22,sigma12\nsigma11,sigma22,sigma12\nsigma11,sigma22,tau12\nsigma11,sigma22,sigma12" }));
  assert.match(refusalOf(p, `mixed/${KEY}`)[0]!, /the Gauss points name different components/);
});

// -- what stays unread ----------------------------------------------------------------

test("fibers, element-level rows and buckets with no structured column map stay in unread, by name", () => {
  const p = edited(QUAD, (f) => {
    addBucket(f, "fiber_mult", { multiplicity: [4, 4, 4, 4], numColumns: 48 });
    addBucket(f, "fiber_id", { fiberId: [0, 1, 2, 3] });
    addBucket(f, "element_level", { gaussId: [-1, -1, -1, -1] });
  });
  withFile(p, (r) => {
    const s = r.index.stages[0]!;
    assert.deepEqual(s.gauss.map((g) => g.id), [STRESS, STRAIN]);
    assert.deepEqual(s.unread, ["ON_ELEMENTS/fiber_id", "ON_ELEMENTS/element_level"]);
    // A repeated block on a surface element is a layer run (reader/ladrunoLayers.ts): a layer group,
    // here refused by name (its DATA is 12 columns wide, not the 48 the column map sums to), never a Gauss group.
    const layer = s.layers?.find((g) => g.id === `fiber_mult/${KEY}`);
    assert.match(layer?.refused[0]?.reason ?? "", /NUM_COLUMNS = 48.*DATA has 12 columns/);
  });
  // One result, two buckets: the read one leaves the result; the other stays, by its bucket name.
  const q = edited(QUAD, (f) => addBucket(f, "stress", { gaussId: [-1, -1, -1, -1], ids: [7, 8, 9, 10, 11, 12] }, "31-FourNodeQuad[201:0:1]"));
  withFile(q, (r) => assert.deepEqual(r.index.stages[0]!.unread, ["ON_ELEMENTS/stress/31-FourNodeQuad[201:0:1]"]));
});

test("beams keep their line-station path: a 1-D GP_PARAM is never a Gauss group (fork portal3d, frame3d), and the truss's element rows stay unread", () => {
  withFile(PORTAL, (r) => {
    for (const s of r.index.stages) assert.deepEqual(s.gauss, []);
    assert.deepEqual(r.index.stages[0]!.unread, ["ON_ELEMENTS/section.force", "ON_ELEMENTS/localForce"]);
    assert.ok(r.availableLineStations("stage_0").includes("Mz"));
  });
  withFile(FRAME, (r) => {
    for (const s of r.index.stages) assert.deepEqual(s.gauss, []);
  });
  withFile(TRUSS, (r) => {
    assert.deepEqual(r.index.stages[0]!.gauss, []);
    assert.deepEqual(r.index.stages[0]!.unread, ["ON_ELEMENTS/basicForce"]);
  });
});

// -- an element listed twice (#2316) ---------------------------------------------------

const esc = (s: string) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
/** Opening `path` throws a LadrunoError of kind layout whose message matches `named`. */
function refusedAtOpen(path: string, named: RegExp): void {
  assert.throws(() => openLadruno(H5, path), (e: unknown) => e instanceof LadrunoError && e.kind === "layout" && named.test(e.message), `expected a refusal at open matching ${named}`);
}

test("#2316 uniqueElementIds: interleaved buckets with no repeat pass; ascending buckets that share an id, and an id twice in one, are named", () => {
  const err = (m: string) => new Error(m);
  const check = (lists: IdList[]) => uniqueElementIds(lists, "W", "Y", err);
  // Each list ascends and the ranges overlap: the sort path, and nothing repeats.
  check([{ at: "A", ids: [1, 3, 5] }, { at: "B", ids: [2, 4, 6] }]);
  check([{ at: "A", ids: [5] }, { at: "B", ids: [1] }, { at: "C", ids: [] }, { at: "D", ids: [2, 3] }]);
  assert.throws(() => check([{ at: "A", ids: [1, 3, 5] }, { at: "B", ids: [2, 5, 6] }]), /^Error: W lists element id\(s\) more than once \(id 5 at A row 2 and B row 1\); Y$/);
  assert.throws(() => check([{ at: "A", ids: [4, 4, 1, 4] }]), /^Error: W lists element id\(s\) more than once \(id 4 at A rows 0, 1, 3\); Y$/);
  // Past REPEATED_SHOWN repeated ids, the rest are counted, not listed.
  const many = Array.from({ length: 12 }, (_, i) => i + 1);
  assert.throws(() => check([{ at: "A", ids: many }, { at: "B", ids: many }]), /id 10 at A row 9 and B row 9; and 2 more\); Y$/);
});

test("#2316: a stress bucket whose ID lists element 2 twice refuses the file at open, by name, rather than reading element 3's Gauss rows as element 2", () => {
  // ID 1..6 -> 1, 2, 2, 4, 5, 6. Unrefused, the group reads 6 rows over 5 elements: element 2 twice, element 3 gone.
  const p = edited(QUAD, (f) => (f.get(`${ELEMS}/${STRESS}/ID`) as h5wasm.Dataset).write_slice([[2, 3], [0, 1]], new Int32Array([2])));
  refusedAtOpen(p, new RegExp(`^${esc(p)}: ${esc(`${ELEMS}/stress`)} lists element id\\(s\\) more than once \\(id 2 at ${esc(`${ELEMS}/${STRESS}/ID`)} rows 1, 2\\); the recorder writes each element once per token`));
});

test("#2316: one element in two stress buckets refuses the file at open, naming both buckets; two tokens holding one element, and disjoint buckets, still open", () => {
  const second = "31-FourNodeQuad[201:1:0]";
  // The added bucket holds elements 7, 8, 3, 10, 11, 12: element 3 is also row 2 of the fixture's own bucket.
  const p = edited(QUAD, (f) => addBucket(f, "stress", { ids: [7, 8, 3, 10, 11, 12] }, second));
  refusedAtOpen(p, new RegExp(`^${esc(p)}: ${esc(`${ELEMS}/stress`)} lists element id\\(s\\) more than once \\(id 3 at ${esc(`${ELEMS}/${STRESS}/ID`)} row 2 and ${esc(`${ELEMS}/stress/${second}/ID`)} row 2\\)`));
  // Controls: the same bucket over elements 7..12 opens, and stress and strain (one element in two tokens) are the fixture itself.
  withFile(edited(QUAD, (f) => addBucket(f, "stress", { ids: [7, 8, 9, 10, 11, 12] }, second)), (r) => assert.ok(r.index.stages[0]!.gauss.some((g) => g.id === `stress/${second}`)));
  withFile(QUAD, (r) => assert.deepEqual(r.index.stages[0]!.gauss.map((g) => g.nElements), [6, 6]));
});

test("#2316: a line-station bucket (not a Gauss one) whose ID lists an element twice refuses the file at open too (fork portal3d localForce)", () => {
  const token = `${STAGE}/RESULTS/ON_ELEMENTS/localForce`;
  let key = "";
  const p = edited(PORTAL, (f) => {
    key = (f.get(token) as h5wasm.Group).keys()[0]!;
    const id = f.get(`${token}/${key}/ID`) as h5wasm.Dataset;
    const ids = Array.from(id.value as Int32Array);
    assert.equal(new Set(ids).size, 3, "the committed bucket lists its 3 elements once each");
    id.write_slice([[1, 2], [0, 1]], new Int32Array([ids[0]!]));
  });
  withFile(PORTAL, (r) => assert.ok(r.availableLineStations("stage_0").includes("Mz"), "the committed portal opens and serves its line stations"));
  refusedAtOpen(p, new RegExp(`^${esc(p)}: ${esc(token)} lists element id\\(s\\) more than once \\(id \\d+ at ${esc(`${token}/${key}/ID`)} rows 0, 1\\)`));
});

// -- main serves them -------------------------------------------------------------------

const host = () => new ResultsHost(H5, h5wasm.ready);

test("main: open carries the Gauss groups and the element ids; readStep serves an element component; a nodal and a Gauss component of one label stay apart", async () => {
  // Seam "shared namespace": an element result named DISPLACEMENT with a `Ux` column.
  const p = edited(QUAD, (f) => addBucket(f, "DISPLACEMENT", { compNames: Array(4).fill("Ux,Uy,Uz").join("\n") }));
  const h = host();
  const a = await h.open(p);
  assert.ok(a.ok, a.ok ? "" : a.error);
  if (!a.ok) return;
  const st = a.meta.stages[0]!;
  assert.deepEqual(a.meta.elementIndex, { verified: true });
  assert.deepEqual(st.gauss.map((g) => [g.id, g.nElements, g.nGauss, g.components]), [
    [STRESS, 6, 4, ["stress/sigma11", "stress/sigma22", "stress/sigma12"]],
    [STRAIN, 6, 4, ["strain/eta11", "strain/eta22", "strain/eta12"]],
    [`DISPLACEMENT/${KEY}`, 6, 4, ["DISPLACEMENT/Ux", "DISPLACEMENT/Uy", "DISPLACEMENT/Uz"]],
  ]);
  assert.deepEqual(Array.from(a.elementIds["stage_0"]![STRESS]!), [1, 2, 3, 4, 5, 6]);
  const s = h.readStep({ path: p, stage: "stage_0", step: 1, seq: 1, element: "DISPLACEMENT/Ux" });
  assert.ok(s.ok, s.ok ? "" : s.error);
  if (!s.ok) return;
  // The nodal Ux is the displacement of 12 nodes; the element one is the bucket's sigma11 columns (24 values).
  assert.equal(s.nodal["DISPLACEMENT/Ux"]!.length, 12);
  assert.equal(s.gauss[`DISPLACEMENT/${KEY}`]!.length, 24);
  withFile(QUAD, (r) => assert.deepEqual(Array.from(s.gauss[`DISPLACEMENT/${KEY}`]!), Array.from(r.readGaussStep("stage_0", STRESS, "stress/sigma11", 1))));
  assert.notDeepEqual(Array.from(s.nodal["DISPLACEMENT/Ux"]!), Array.from(s.gauss[`DISPLACEMENT/${KEY}`]!).slice(0, 12));
  h.close();
});

test("main: an element scan of a .ladruno reads every step (oracle: the element means at load factors 0.5 and 1)", async () => {
  const h = host();
  const a = await h.open(QUAD);
  assert.ok(a.ok);
  const scan = await h.scan({ path: QUAD, stage: "stage_0", components: ["stress/sigma11"], magnitude: false, scanId: 1, source: "element" }, () => {});
  assert.ok(scan.ok, scan.ok ? "" : scan.error);
  if (!scan.ok) return;
  const pts = ORACLE.reads.find((x) => x.component === "stress/sigma11" && x.step === 1)!.points;
  const means = [1, 2, 3, 4, 5, 6].map((e) => pts.filter((p) => p.element === e).reduce((acc, p) => acc + p.value, 0) / 4);
  const all = [...means, ...means.map((m) => m / 2)];
  assert.ok(Math.abs(scan.min! - Math.min(...all)) < 1e-9 && Math.abs(scan.max! - Math.max(...all)) < 1e-9, `${scan.min}..${scan.max}`);
  h.close();
});

test("main: an unverified .ladruno never serves element values", async () => {
  const p = edited(QUAD, (f) => setAttr(f.get("INFO/PROVENANCE") as unknown as Attrs, "element_index_space", "ops_tag"));
  const h = host();
  const a = await h.open(p);
  assert.ok(a.ok);
  if (!a.ok) return;
  assert.equal(a.meta.elementIndex.verified, false);
  assert.deepEqual(a.elementIds, {}, "an unverified file's rows never leave main");
  const s = h.readStep({ path: p, stage: "stage_0", step: 0, seq: 1, element: "stress/sigma11" });
  assert.ok(!s.ok && /element results of .* are refused: .*"ops_tag"/.test(s.error));
  h.close();
});

// -- a class the recorder has no quadrature rule for (YOO T2_solid, fork 6050d78e) ----------

const HEX_MODEL = "33002-LadrunoBrick[0:0]";
const HEX_KEY = "33002-LadrunoBrick[0:0:0]";
const HEX = `stresses/${HEX_KEY}`;
const HEX_LABELS = ["sigma11", "sigma22", "sigma33", "sigma12", "sigma23", "sigma13"];
/** DATA[t, e, i * 6 + c] for the bucket's GAUSS_ID row i (Gauss point gaussId[i]): distinct for every (t, element, point, component). */
const hexValue = (t: number, e: number, g: number, c: number) => 1000 * (t + 1) + 100 * e + 10 * g + c;

/**
 * A copy with a LadrunoBrick element group as the fork writes it when its recorder has no rule for the class
 * (INTEGRATION_RULE 0, TOPOLOGY "custom", no QUADRATURE), and a `stresses` bucket of elements 7 and 8 with 8 Gauss
 * points of 6 components; `gp` adds a QUADRATURE/GP_PARAM of that dtype.
 */
function withHexBucket(gaussId = [0, 1, 2, 3, 4, 5, 6, 7], gp: "none" | "int" = "none"): string {
  return edited(QUAD, (f) => {
    const m = (f.get(`${STAGE}/MODEL/ELEMENTS`) as h5wasm.Group).create_group(HEX_MODEL);
    m.create_attribute("FAMILY", "lagrange");
    m.create_attribute("GEOMETRY", 0);
    m.create_attribute("INTEGRATION_RULE", 0);
    m.create_attribute("NUM_CTRL", 8);
    m.create_attribute("PARAM_DOMAIN", "[-1,1]");
    m.create_attribute("TOPOLOGY", "custom");
    m.create_dataset({ name: "CONNECTIVITY", data: new Int32Array(18), shape: [2, 9] });
    if (gp === "int") m.create_group("QUADRATURE").create_dataset({ name: "GP_PARAM", data: new Int32Array(24), shape: [8, 3] });
    const ids = [7, 8];
    const G = gaussId.length;
    const data = new Float64Array(2 * ids.length * G * 6);
    for (let t = 0; t < 2; t++) for (let e = 0; e < ids.length; e++) for (let i = 0; i < G; i++) for (let c = 0; c < 6; c++) {
      data[((t * ids.length + e) * G + i) * 6 + c] = hexValue(t, e, gaussId[i]!, c);
    }
    const g = (f.get(ELEMS) as h5wasm.Group).create_group("stresses").create_group(HEX_KEY);
    g.create_dataset({ name: "ID", data: new Int32Array(ids), shape: [ids.length, 1] });
    g.create_dataset({ name: "TIME", data: SRC.time });
    g.create_dataset({ name: "STEP", data: new Int32Array([0, 1]) });
    g.create_dataset({ name: "DATA", data, shape: [2, ids.length, G * 6] });
    g.create_attribute("NUM_COLUMNS", G * 6);
    const cm = g.create_group("COLUMN_MAP");
    const col = (v: number[]) => ({ data: new Int32Array(v), shape: [v.length, 1] });
    cm.create_attribute("COMP_NAMES", Array(G).fill(HEX_LABELS.join(",")).join("\n"));
    cm.create_dataset({ name: "LEVELS", ...col(Array(G).fill(4)) });
    cm.create_dataset({ name: "GAUSS_ID", ...col(gaussId) });
    cm.create_dataset({ name: "NUM_COMP", ...col(Array(G).fill(6)) });
    cm.create_dataset({ name: "MULTIPLICITY", ...col(Array(G).fill(1)) });
    cm.create_dataset({ name: "FIBER_ID", ...col(Array(G).fill(-1)) });
  });
}

test("no QUADRATURE/GP_PARAM (LadrunoBrick, rule 0): the Gauss values read in GAUSS_ID order, no position is offered, and the open warns why", () => {
  // GAUSS_ID out of order: the column of Gauss point g is the row that names g, never the row index.
  const gaussId = [3, 0, 7, 1, 5, 2, 6, 4];
  withFile(withHexBucket(gaussId), (r) => {
    const s = r.index.stages[0]!;
    const g = s.gauss.find((x) => x.id === HEX);
    assert.ok(g, `no gauss group ${HEX}; groups: ${s.gauss.map((x) => x.id).join(", ")}`);
    assert.deepEqual(g.refused, []);
    assert.deepEqual(g.components, HEX_LABELS.map((l) => `stresses/${l}`));
    assert.equal(g.nGauss, 8);
    assert.equal(g.nElements, 2);
    assert.equal(g.classTag, 33002);
    assert.equal(g.naturalCoords, null, "a position no file gives is never offered");
    const w = r.index.warnings.filter((x) => x.includes(HEX_KEY));
    assert.equal(w.length, 1, r.index.warnings.join("\n"));
    assert.match(w[0]!, /33002-LadrunoBrick\[0:0\] has no QUADRATURE\/GP_PARAM \(INTEGRATION_RULE 0\), so its 8 Gauss points are read per element but not placed/);
    for (const [c, label] of HEX_LABELS.entries()) {
      for (const t of [0, 1]) {
        const v = r.readGaussStep("stage_0", HEX, `stresses/${label}`, t);
        assert.deepEqual(Array.from(v), [0, 1].flatMap((e) => Array.from({ length: 8 }, (_, gp) => hexValue(t, e, gp, c))), `${label} step ${t}`);
      }
    }
    // The element field is drawable (flat per element), not refused; at-nodes is refused for this group, by reason.
    const field = gaussFields(s.gauss.map((x) => ({ ...x, elementIds: undefined }))).find((f) => f.name === "stresses");
    assert.ok(field);
    assert.equal(field.refused, null);
    const v = extrapolationVerdict([{ id: HEX, nElements: 2, nGauss: 8, eids: new Float64Array([7, 8]), naturalCoords: g.naturalCoords }], () => ({ code: 5, nodes: [1, 2, 3, 4, 5, 6, 7, 8] }));
    assert.match(v.matrix!, /stresses\/33002-LadrunoBrick\[0:0:0\] has no natural coordinates .*no QUADRATURE\/GP_PARAM/);
    // The quad buckets beside it are untouched.
    assert.deepEqual(s.gauss.find((x) => x.id === STRESS)!.refused, []);
  });
});

test("no QUADRATURE/GP_PARAM still checks GAUSS_ID: a repeated Gauss point refuses the bucket by name", () => {
  const reasons = refusalOf(withHexBucket([0, 1, 2, 3, 4, 5, 6, 6]), HEX);
  assert.ok(reasons.length === 6 && reasons.every((x) => /GAUSS_ID = \[0, 1, 2, 3, 4, 5, 6, 6\] is not each GP_PARAM row 0\.\.7 once/.test(x)), reasons.join("\n"));
});

test("a QUADRATURE/GP_PARAM that is there but not floating point still refuses the bucket", () => {
  const reasons = refusalOf(withHexBucket(undefined, "int"), HEX);
  assert.ok(reasons.length === 6 && reasons.every((x) => /QUADRATURE\/GP_PARAM is not a floating-point .* so its Gauss points cannot be placed/.test(x)), reasons.join("\n"));
});
