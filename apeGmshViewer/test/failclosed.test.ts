// Fail-closed behaviour on synthetic models: an unknown type, a missing or
// ambiguous tag, a dangling material_ref and a bad schema version are each
// reported by name; none is skipped silently. Schema versions follow ADR 0113
// (a floor per zone; the app opens a newer same-major minor with one banner).

import assert from "node:assert/strict";
import { join } from "node:path";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import { MESH_ONLY_FIELD, type Chain } from "../src/chain/resolve.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { cellPath, elementFields, elementLinks } from "../src/state/decls.ts";
import { loadModel } from "../src/state/load.ts";
import { chainOf } from "../src/state/selectors.ts";
import { initialState, reduce } from "../src/state/store.ts";
import { buildMesh } from "../src/mesh/build.ts";
import type { ElementMeta, ModelFile, OpsObject, Param } from "../src/model/types.ts";
import { parseRefusal } from "../src/effects.ts";
import { readGeometry } from "../src/reader/geometry.ts";
import { readProvenance } from "../src/reader/provenance.ts";
import {
  emptyDefinitions,
  GEOMETRY_TARGET,
  NEUTRAL_TARGET,
  OPENSEES_TARGET,
  PROVENANCE_TARGET,
  readModel,
  SchemaError,
  tieBonds,
  ZONE_FLOOR,
  type H5Module,
} from "../src/reader/read.ts";
import { tempDir } from "./tmpdir.ts";

function obj(family: OpsObject["family"], dir: string, type: string, tag: number, params: Param[] = [], tables: OpsObject["tables"] = {}): OpsObject {
  const groupName = `${type}_${tag}`;
  return { family, path: `${dir}/${groupName}`, groupName, type, tag, params, attrs: {}, tables };
}

function meta(type: string, args: Param[]): ElementMeta {
  return {
    type,
    path: `/opensees/element_meta/${type}`,
    ids: new Float64Array([7]),
    femEids: new Float64Array([1]),
    args: [args],
    inlineConnectivity: null,
  };
}

function model(objects: OpsObject[], elementMeta: ElementMeta[]): ModelFile {
  return {
    path: "synthetic.h5",
    sizeBytes: 0,
    neutralVersion: "2.33.0",
    meta: {},
    nodeIds: new Float64Array([1, 2]),
    nodeCoords: new Float64Array([0, 0, 0, 1, 0, 0]),
    blocks: [{ alias: "line2", code: 1, dim: 1, npe: 2, ids: new Float64Array([1]), connectivity: new Float64Array([1, 2]) }],
    physicalGroups: [],
    labels: [],
    opensees: { version: "2.21.0", objects, elementMeta, names: [], definitions: emptyDefinitions() },
    sequence: { status: "absent" },
    building: { status: "absent" },
    warnings: [],
    readMs: 0,
  };
}

const T = "/opensees/transforms", BI = "/opensees/beam_integration", S = "/opensees/sections", U = "/opensees/materials/uniaxial";
/** The chain the inspector shows for the model's one line cell (FEM id 1): loaded into the store, read through the selector. */
function chainFor(m: ModelFile): Chain {
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  return chainOf(s, cellPath(1), [1, 2])!;
}

const fiber = (matPath: string) =>
  obj("section", S, "Fiber", 1, [], {
    patches: { path: `${S}/Fiber_1/patches`, columns: ["kind", "material_ref"], rows: [["rect", matPath]] },
  });

const complete = () => [
  obj("geomTransf", T, "Linear", 1),
  obj("beamIntegration", BI, "Lobatto", 1, [1, 5]),
  fiber(`${U}/Steel02_1`),
  obj("uniaxialMaterial", U, "Steel02", 1, [420e6, 2e11, 0.01]),
];

test("a complete synthetic chain resolves with no problems", () => {
  const c = chainFor(model(complete(), [meta("forceBeamColumn", [1, 1])]));
  assert.deepEqual(c.problems, []);
  assert.equal(c.root.children.length, 2);
});

test("LadrunoQuad (kr3pb's element): `matTag -formulation ssp -thick t` resolves its nDMaterial with no problem", () => {
  // kr3pb.h5 /opensees/element_meta/LadrunoQuad row 0, verbatim: args
  // [1, NaN, NaN, NaN, 0.1] with args_str ['', '-formulation', 'ssp', '-thick', ''].
  const nd = obj("nDMaterial", "/opensees/materials/nd", "LadrunoConcrete3D", 1, [2e10, 0.2]);
  const c = chainFor(model([nd], [meta("LadrunoQuad", [1, "-formulation", "ssp", "-thick", 0.1])]));
  assert.deepEqual(c.problems, []);
  assert.deepEqual(c.root.children.map((n) => [n.role, n.path, n.via?.label, n.via?.interpreted]), [["nDMaterial", "/opensees/materials/nd/LadrunoConcrete3D_1", "matTag", true]]);
});

test("an element type outside the syntax table is reported, not guessed", () => {
  const c = chainFor(model(complete(), [meta("FooBeam", [1, 1])]));
  assert.deepEqual(c.root.children, []);
  assert.deepEqual(c.problems, [
    "/opensees/element_meta/FooBeam[0]: FooBeam args not decoded: element type FooBeam is not in the syntax table",
  ]);
});

test("a tag that matches no object, or two, is reported", () => {
  const none = chainFor(model(complete(), [meta("forceBeamColumn", [9, 1])]));
  assert.ok(none.problems.some((p) => p.includes("transfTag 9 matches 0 objects in /opensees/transforms")));
  const two = chainFor(model([...complete(), obj("geomTransf", T, "PDelta", 1)], [meta("forceBeamColumn", [1, 1])]));
  assert.ok(two.problems.some((p) => p.includes("transfTag 1 matches 2 objects")));
});

test("an unknown beamIntegration type is reported", () => {
  const objs = complete();
  objs[1] = obj("beamIntegration", BI, "UserHinge", 1, [1, 2, 3]);
  const c = chainFor(model(objs, [meta("forceBeamColumn", [1, 1])]));
  assert.ok(c.problems.some((p) => p.includes("beamIntegration type UserHinge is not in the syntax table")));
});

test("a dangling material_ref is reported", () => {
  const objs = complete();
  objs[2] = fiber(`${U}/Missing_9`);
  const c = chainFor(model(objs, [meta("forceBeamColumn", [1, 1])]));
  assert.ok(c.problems.some((p) => p.includes(`material_ref ${U}/Missing_9 does not exist`)));
});

test("a mesh cell without an element_meta row is shown as mesh only, not as a problem (#2672)", () => {
  const c = chainFor(model(complete(), []));
  assert.deepEqual(c.problems, []);
  assert.equal(c.root.type, "(mesh only)");
  assert.deepEqual(c.root.fields.find((f) => f.label === "OpenSees element"), MESH_ONLY_FIELD);
});

test("the store's element rows agree: mesh only is a field, never a problem (#2672)", () => {
  const facts = { femId: 1, cell: { alias: "line2", block: 0, row: 0 }, inlineNodes: [], groups: [], metas: [] };
  const lookup = { byTag: () => [], byH5: () => null };
  assert.deepEqual(elementLinks(facts, true, lookup).problems, []);
  assert.ok(elementFields(facts, [], [1, 2], 2).includes(MESH_ONLY_FIELD));
  assert.deepEqual(elementLinks(facts, false, lookup).problems, ["the file has no /opensees zone: there is no definition chain"]);
});

test("mesh: two hexes sharing a face draw 10 boundary quads and 20 outline edges", () => {
  // unit cubes [0,1]x[0,1]x[0,1] and [1,2]x[0,1]x[0,1], gmsh hex8 ordering
  const xs = [0, 1, 2];
  const ids: number[] = [], xyz: number[] = [];
  const nid = (i: number, j: number, k: number) => 1 + i + 3 * j + 6 * k;
  for (let k = 0; k < 2; k++) for (let j = 0; j < 2; j++) for (let i = 0; i < 3; i++) {
    ids.push(nid(i, j, k));
    xyz.push(xs[i]!, j, k);
  }
  const hex = (i: number) => [nid(i, 0, 0), nid(i + 1, 0, 0), nid(i + 1, 1, 0), nid(i, 1, 0), nid(i, 0, 1), nid(i + 1, 0, 1), nid(i + 1, 1, 1), nid(i, 1, 1)];
  const m = model([], []);
  m.opensees = null;
  m.nodeIds = new Float64Array(ids);
  m.nodeCoords = new Float64Array(xyz);
  m.blocks = [
    { alias: "hex8", code: 5, dim: 3, npe: 8, ids: new Float64Array([1, 2]), connectivity: new Float64Array([...hex(0), ...hex(1)]) },
    { alias: "weird", code: 999, dim: 3, npe: 4, ids: new Float64Array([3]), connectivity: new Float64Array([1, 2, 3, 4]) },
  ];
  const mesh = buildMesh(m);
  assert.equal(mesh.triRefs.length, 2 * 10);
  // Euler on the closed surface: V - E + F = 2 with V = 12, F = 10, so E = 20.
  assert.equal(mesh.edgePositions.length / 6, 12 + 10 - 2);
  assert.deepEqual(mesh.warnings, ["/elements/weird: gmsh type code 999 is not drawn (1 cells)"]);
});

// --- reader: schema versions and required children, on files written by h5wasm

await h5wasm.ready;
const dir = tempDir("agv-test-");

function writeFile(name: string, neutral: string, withNodes = true, opensees: string | null = null): string {
  const path = join(dir, name);
  const f = new h5wasm.File(path, "w");
  const meta = f.create_group("meta");
  meta.create_attribute("neutral_schema_version", neutral);
  if (opensees !== null) {
    meta.create_attribute("opensees_schema_version", opensees);
    f.create_group("opensees");
  }
  if (withNodes) {
    const nodes = f.create_group("nodes");
    nodes.create_dataset({ name: "ids", data: new BigInt64Array([1n, 2n]) });
    nodes.create_dataset({ name: "coords", data: new Float64Array([0, 0, 0, 1, 0, 0]), shape: [2, 3] });
  }
  f.close();
  return path;
}

const read = (p: string) => readModel(h5wasm as unknown as H5Module, p, 0);

/** A `/opensees/geometry_nodes` group (opensees 2.41.0): node 2 held by `rows`, one diaphragm (master 1, perp 3). */
function geometryNodes(ops: h5wasm.Group, rows: number[]): void {
  const gn = ops.create_group("geometry_nodes");
  gn.create_dataset({ name: "tags", data: new BigInt64Array([2n]) });
  gn.create_dataset({ name: "diaphragm", data: BigInt64Array.from(rows, BigInt) });
  const d = gn.create_group("diaphragms");
  d.create_dataset({ name: "master", data: new BigInt64Array([1n]) });
  d.create_dataset({ name: "perp_dirn", data: new Int8Array([3]) });
  d.create_dataset({ name: "nodes_ptr", data: new BigInt64Array([0n, 1n]) });
  d.create_dataset({ name: "nodes", data: new BigInt64Array([1n]) });
}

const v = (t: { major: number }, minor: number) => `${t.major}.${minor}.0`;

test("a geometry_nodes row that names no diaphragm refuses the file, naming the row", () => {
  const path = writeFile("o-geo-bad.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, v(OPENSEES_TARGET, OPENSEES_TARGET.minor));
  const f = new h5wasm.File(path, "a");
  geometryNodes(f.get("opensees") as h5wasm.Group, [1]);
  f.close();
  assert.throws(() => read(path), /geometry_nodes\/diaphragm\[0\] = 1 names no diaphragm of 1/);
});

// ADR 0113 D7, per zone: another major is refused; a minor below the floor is
// refused, naming the floor, and reads as "written by an older apeGmsh"; from
// the floor to the target opens with no banner; a newer minor of the same
// major opens with exactly one banner naming the file's stamp and the target.

test("ADR 0113 floors: the app's table (neutral 2.10, opensees 2.12, geometry 1.0, provenance 1.0, sequence 1.0, the .user.h5 zones and building at 1.0)", () => {
  assert.deepEqual(ZONE_FLOOR, { neutral: 10, opensees: 12, geometry: 0, provenance: 0, sequence: 0, user_meta: 0, combinations: 0, user_results: 0, modes: 0, spectra: 0, entities: 0, building: 0 });
});

test("opensees 2.41.0 is the target: a 2.41 file with a 2.29 embeddedRebar, a 2.35 equationConstraint store, a 2.36 @target_mode, a 2.37 transform jnt_offset, a 2.40 stage equationConstraint store and a 2.41 geometry_nodes group opens with no banner", () => {
  // h5-schema.md: 2.28 adds decl_params `label`, 2.29 the optional
  // /opensees/constraints/embeddedRebar group (replay data the app does not
  // read), 2.30 decl_params `precision`, 2.31 /opensees/program's `decl`
  // column and the /opensees/decls@program_decl marker (neither read here),
  // 2.32 that column's side-channel verbs (still not read here), 2.33 the
  // @requires value tokens (the solve stamp is not read here), 2.34 the
  // dataset form of a large params pair or recorder ids (tests below), 2.35
  // the optional /opensees/constraints/equationConstraint group (replay data
  // the app does not read), 2.36 the optional /opensees@target_mode string
  // (replay data, not read here), 2.37 the optional transform `jnt_offset`
  // dataset (a table the scene ignores), 2.38 the Ladruno recorder's
  // decl_params `precision` field (hash-excluded replay data, not read
  // here), 2.39 the optional /opensees/combinations group (not read here),
  // 2.40 a stage block's equationConstraint rows and
  // equationConstraint_emit_index (inside the stage's `constraints`, which
  // the app lists by name only), 2.41 the optional /opensees/geometry_nodes
  // group (read: the deformed shape places those nodes). A file at the target opens silently;
  // tests/test_app_target_drift.py holds the target equal to the Python
  // writer's SCHEMA_VERSION.
  assert.deepEqual(OPENSEES_TARGET, { major: 2, minor: 41 });
  const path = writeFile("o-241.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, "2.41.0");
  const f = new h5wasm.File(path, "a");
  const ops = f.get("opensees") as h5wasm.Group;
  ops.create_attribute("target_mode", "fork");
  const stages = ops.create_group("stages");
  stages.create_attribute("n_stages", 1);
  const st = stages.create_group("stage_000");
  st.create_attribute("name", "s0");
  const scons = st.create_group("constraints");
  const seq = scons.create_group("equationConstraint");
  seq.create_dataset({ name: "cnode", data: new BigInt64Array([4n]) });
  seq.create_dataset({ name: "cdof", data: new Int32Array([1]) });
  seq.create_dataset({ name: "ccoef", data: new Float64Array([1]) });
  seq.create_dataset({ name: "ret_offsets", data: new Int32Array([0, 1]) });
  seq.create_dataset({ name: "ret_node", data: new BigInt64Array([2n]) });
  seq.create_dataset({ name: "ret_dof", data: new Int32Array([1]) });
  seq.create_dataset({ name: "ret_coef", data: new Float64Array([-1]) });
  scons.create_dataset({ name: "equationConstraint_emit_index", data: new BigInt64Array([1n]) });
  const cons = ops.create_group("constraints");
  const er = cons.create_group("embeddedRebar");
  er.create_dataset({ name: "ele_tag", data: new BigInt64Array([10n]) });
  er.create_dataset({ name: "arg_offsets", data: new Int32Array([0, 1]) });
  er.create_dataset({ name: "args", data: new Float64Array([1]) });
  const eq = cons.create_group("equationConstraint");
  eq.create_dataset({ name: "cnode", data: new BigInt64Array([2n]) });
  eq.create_dataset({ name: "cdof", data: new Int32Array([1]) });
  eq.create_dataset({ name: "ccoef", data: new Float64Array([1]) });
  eq.create_dataset({ name: "ret_offsets", data: new Int32Array([0, 1]) });
  eq.create_dataset({ name: "ret_node", data: new BigInt64Array([1n]) });
  eq.create_dataset({ name: "ret_dof", data: new Int32Array([1]) });
  eq.create_dataset({ name: "ret_coef", data: new Float64Array([-1]) });
  const tr = ops.create_group("transforms").create_group("Linear_1");
  tr.create_attribute("type", "Linear");
  tr.create_attribute("tag", 1);
  tr.create_dataset({ name: "per_element_vecxz", data: new Float64Array([0, 0, 1]), shape: [1, 3] });
  tr.create_dataset({ name: "per_element_emitted_tag", data: new BigInt64Array([1n]) });
  tr.create_dataset({ name: "jnt_offset", data: new Float64Array([0, 0, -0.3, 0, 0, -0.3]), shape: [1, 6] });
  geometryNodes(ops, [0]);
  f.close();
  const m = read(path);
  assert.equal(m.opensees?.version, "2.41.0");
  assert.deepEqual(Array.from(m.opensees?.geometryNodes?.tags ?? []), [2]);
  assert.deepEqual(m.opensees?.geometryNodes?.diaphragms.map((d) => [d.master, d.perp, Array.from(d.nodes)]), [[1, 3, [1]]]);
  assert.deepEqual(m.warnings, []);
  const geom = m.opensees?.objects.find((o) => o.family === "geomTransf");
  assert.ok(geom !== undefined && "jnt_offset" in geom.tables);
  assert.deepEqual(m.opensees?.definitions.stages.map((s) => [s.name, s.other]), [["s0", ["constraints"]]]);
  // V4m: a group missing the string and kind columns opens; its ties are unknown, not 0
  assert.deepEqual(m.opensees?.definitions.embeddedRebar, {
    path: "/opensees/constraints/embeddedRebar",
    count: 1,
    bond: [],
    unbonded: 0,
    unresolved: [{ why: "/opensees/constraints/embeddedRebar has no args_str, arg_kinds", ties: 1 }],
  });
});

// ---- opensees 2.34.0 (#2404): a large params pair or recorder ids is a dataset ----
//
// The writer stores either form; a group holding both is refused by name.

/** A file with one typed group at `/opensees/<store...>/<name>`, stamped `opensees`. */
function typedFile(name: string, store: string[], group: string, type: string, build: (g: h5wasm.Group) => void, opensees = "2.34.0"): string {
  const path = writeFile(name, v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, opensees);
  const f = new h5wasm.File(path, "a");
  let parent = f.get("opensees") as h5wasm.Group;
  for (const s of store) parent = parent.create_group(s);
  const g = parent.create_group(group);
  g.create_attribute("type", type);
  g.create_attribute("tag", 1);
  build(g);
  f.close();
  return path;
}

function seriesFile(name: string, build: (g: h5wasm.Group) => void, opensees = "2.34.0"): string {
  return typedFile(name, ["time_series"], "Path_1", "Path", build, opensees);
}

/** A long numeric pair, as the writer stores one HDF5 refuses as an attribute. */
const LONG = Float64Array.from({ length: 9000 }, (_, i) => i + 0.5);

test("opensees 2.34: a dataset-form params pair reads as the series' params, not a table", () => {
  const path = seriesFile("o-234-large.h5", (g) => {
    g.create_dataset({ name: "params", data: new Float64Array([Number.NaN, 0.5, 1.5, Number.NaN, 0.01]) });
    g.create_dataset({ name: "params_str", data: ["-values", "", "", "-dt", ""] });
  });
  const m = read(path);
  assert.deepEqual(m.warnings, []);
  const [ts] = m.opensees!.definitions.timeSeries;
  assert.deepEqual(ts!.params, ["-values", 0.5, 1.5, "-dt", 0.01]);
  assert.deepEqual(Object.keys(ts!.tables), []);
});

test("opensees 2.34: a group holding the params pair in both forms is refused by name", () => {
  const path = seriesFile("o-234-both.h5", (g) => {
    g.create_attribute("params", new Float64Array([1, 2]));
    g.create_dataset({ name: "params", data: new Float64Array([1, 2]) });
  });
  assert.throws(() => read(path), (e: unknown) => e instanceof SchemaError && /Path_1\/params is both an attribute and a dataset/.test(e.message));
});

test("opensees 2.34: a dataset-form material reads every parameter, not a table", () => {
  const path = typedFile("o-234-mat.h5", ["materials", "uniaxial"], "MultiLinear_1", "MultiLinear", (g) => {
    g.create_dataset({ name: "params", data: LONG });
  });
  const m = read(path);
  assert.deepEqual(m.warnings, []);
  const mat = m.opensees!.objects.find((o) => o.family === "uniaxialMaterial")!;
  assert.equal(mat.params.length, LONG.length);
  assert.deepEqual(mat.params.slice(0, 2), [0.5, 1.5]);
  assert.deepEqual(Object.keys(mat.tables), []);
});

test("opensees 2.34: a dataset-form section reads its string slots too", () => {
  const nums = Float64Array.from(LONG);
  nums[0] = Number.NaN;
  const strs = Array.from(LONG, () => "");
  strs[0] = "-GJ";
  const path = typedFile("o-234-sec.h5", ["sections"], "Fiber_1", "Fiber", (g) => {
    g.create_dataset({ name: "params", data: nums });
    g.create_dataset({ name: "params_str", data: strs });
  });
  const m = read(path);
  const sec = m.opensees!.objects.find((o) => o.family === "section")!;
  assert.equal(sec.params.length, LONG.length);
  assert.deepEqual(sec.params.slice(0, 2), ["-GJ", 1.5]);
  assert.deepEqual(Object.keys(sec.tables), []);
});

test("opensees 2.34: a material pair split across the two forms is refused by name", () => {
  const path = typedFile("o-234-split.h5", ["materials", "uniaxial"], "MultiLinear_1", "MultiLinear", (g) => {
    g.create_dataset({ name: "params", data: LONG });
    g.create_attribute("params_str", ["-x"]);
  });
  assert.throws(() => read(path), (e: unknown) => e instanceof SchemaError && /MultiLinear_1 holds its params pair in both forms/.test(e.message));
});

test("a dataset-form pair in a file stamped below opensees 2.34.0 is refused, as Python does", () => {
  for (const [name, store, group, type] of [
    ["o-233-series.h5", ["time_series"], "Path_1", "Path"],
    ["o-233-mat.h5", ["materials", "uniaxial"], "MultiLinear_1", "MultiLinear"],
  ] as const) {
    const path = typedFile(name, [...store], group, type, (g) => {
      g.create_dataset({ name: "params", data: LONG });
    }, "2.33.0");
    assert.throws(() => read(path), (e: unknown) => e instanceof SchemaError && new RegExp(`${group}/params is a dataset in an opensees 2\\.33\\.0 file`).test(e.message));
  }
});

// ---- V4m (#1846): the bond tag of a LadrunoEmbeddedRebar tie (tieBonds) ------
//
// The grammar (src/apeGmsh/opensees/element/embedded_rebar.py, mirroring the
// fork's OPS_LadrunoEmbeddedRebar.cpp): `-bond matTag` or `-perfect kAxial`.
// A token is an int (kind 0), a float (kind 1, written here as {f: x}) or a
// string (kind 2), encoded as /opensees/commands is.

type Tok = number | string | { f: number };
function cols(rows: Tok[][]) {
  const arg_offsets = [0], args: number[] = [], args_str: string[] = [], arg_kinds: number[] = [];
  for (const r of rows) {
    for (const t of r) {
      if (typeof t === "string") (args.push(Number.NaN), args_str.push(t), arg_kinds.push(2));
      else if (typeof t === "number") (args.push(t), args_str.push(""), arg_kinds.push(0));
      else (args.push(t.f), args_str.push(""), arg_kinds.push(1));
    }
    arg_offsets.push(args.length);
  }
  return { arg_offsets, args, args_str, arg_kinds };
}
const P = "/opensees/constraints/embeddedRebar";
const host = [7, "-host", 3, "-shape", { f: 0.5 }, { f: 0.5 }, "-dir", { f: 0 }, { f: 0 }, { f: 1 }];

test("V4m tieBonds: the integer after the one -bond token, counted per tag; -perfect names no material", () => {
  const t = tieBonds(P, cols([[...host, "-bond", 5, "-bondScale", { f: 2 }], [...host, "-bond", 5], [...host, "-bond", 3, "-kt", "auto"], [...host, "-perfect", { f: 1.5e8 }]]));
  assert.deepEqual(t, { path: P, count: 4, bond: [{ tag: 3, ties: 1 }, { tag: 5, ties: 2 }], unbonded: 1, unresolved: [] });
});

test("V4m tieBonds: -bond with no tag, a non-integer tag, a string, or -bond twice is unresolved, never a tag and never 0", () => {
  const cases: [Tok[], string][] = [
    [[...host, "-bond"], "-bond has no tag after it"],
    [[...host, "-bond", { f: 5 }], "the value after -bond is not an integer tag"],
    [[...host, "-bond", "bond1"], "the value after -bond is not an integer tag"],
    [[...host, "-bond", 5, "-bond", 6], "-bond appears more than once in the tie's arguments"],
  ];
  for (const [row, why] of cases) {
    const t = tieBonds(P, cols([row]));
    assert.deepEqual(t.bond, [], why);
    assert.equal(t.unbonded, 0, why);
    assert.deepEqual(t.unresolved, [{ why, ties: 1 }], why);
  }
  // a kind-0 slot whose value is not an integer (a corrupt file) is no tag either
  const c = cols([[...host, "-bond", 5]]);
  c.args[c.args.length - 1] = 5.5;
  assert.deepEqual(tieBonds(P, c).unresolved, [{ why: "the value after -bond is not an integer tag", ties: 1 }]);
  // a "-bond" number-slot token is not the flag: only a string token (kind 2) is
  const d = cols([[...host, "-perfect", { f: 1 }]]);
  d.args_str[0] = "-bond"; // the rebar node slot, an int
  assert.deepEqual(tieBonds(P, d), { path: P, count: 1, bond: [], unbonded: 1, unresolved: [] });
});

test("V4m tieBonds: a row's -bond never reads the next row's first token (rows are bounded by arg_offsets)", () => {
  const t = tieBonds(P, cols([[...host, "-bond"], [9, "-host", 3, "-bond", 4]]));
  assert.deepEqual(t.bond, [{ tag: 4, ties: 1 }]);
  assert.deepEqual(t.unresolved, [{ why: "-bond has no tag after it", ties: 1 }]);
});

test("V4m tieBonds: a missing column, columns of different lengths or broken offsets make every tie unknown", () => {
  const ok = cols([[...host, "-bond", 5], [...host, "-bond", 6]]);
  for (const k of ["args", "args_str", "arg_kinds"] as const) {
    const t = tieBonds(P, { ...ok, [k]: null });
    assert.deepEqual(t.bond, []);
    assert.deepEqual(t.unresolved, [{ why: `${P} has no ${k}`, ties: 2 }]);
  }
  assert.deepEqual(tieBonds(P, { ...ok, arg_offsets: null }).unresolved, [{ why: `${P} has no arg_offsets`, ties: null }]);
  assert.deepEqual(tieBonds(P, { ...ok, arg_kinds: ok.arg_kinds.slice(1) }).unresolved[0]!.ties, 2);
  assert.match(tieBonds(P, { ...ok, arg_kinds: ok.arg_kinds.slice(1) }).unresolved[0]!.why, /differ in length/);
  for (const off of [[0, 12, 23], [1, 12, 24], [0, 25, 24], [0, 12]]) {
    const t = tieBonds(P, { ...ok, arg_offsets: off });
    assert.deepEqual(t.bond, [], JSON.stringify(off));
    assert.match(t.unresolved[0]!.why, /arg_offsets does not run from 0 to 24/, JSON.stringify(off));
  }
});

test("V4m: the reader reads a full embeddedRebar group through h5wasm, with the writer's dtypes", () => {
  const path = writeFile("o-231-er.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, "2.31.0");
  const c = cols([[...host, "-bond", 5], [...host, "-perfect", { f: 1e8 }], [...host, "-bond", { f: 5 }]]);
  const f = new h5wasm.File(path, "a");
  const er = (f.get("opensees") as h5wasm.Group).create_group("constraints").create_group("embeddedRebar");
  er.create_dataset({ name: "ele_tag", data: new BigInt64Array([10n, 11n, 12n]) });
  er.create_dataset({ name: "arg_offsets", data: new Int32Array(c.arg_offsets) });
  er.create_dataset({ name: "args", data: new Float64Array(c.args) });
  er.create_dataset({ name: "args_str", data: c.args_str });
  er.create_dataset({ name: "arg_kinds", data: new Int8Array(c.arg_kinds) });
  f.close();
  const m = read(path);
  assert.deepEqual(m.warnings, []);
  assert.deepEqual(m.opensees?.definitions.embeddedRebar, {
    path: P,
    count: 3,
    bond: [{ tag: 5, ties: 1 }],
    unbonded: 1,
    unresolved: [{ why: "the value after -bond is not an integer tag", ties: 1 }],
  });
  // and a file without the group reads none
  assert.equal(read(writeFile("o-231-none.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, "2.31.0")).opensees?.definitions.embeddedRebar, null);
});

test("opensees 2.27.0: the 2.27 stage records (update_parameter, zero_velocities, param_tags) open with no warning", () => {
  // h5-schema.md "Parameter tags (opensees 2.27.0)": the two new optional
  // stage children are listed by name, never warned about; the param_tags a
  // stage's initial_stress / activate_absorbing carry are inside groups the
  // reader lists and does not interpret.
  const path = writeFile("o-227.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, "2.27.0");
  const f = new h5wasm.File(path, "a");
  const st = (f.get("opensees") as h5wasm.Group).create_group("stages").create_group("stage_000");
  st.create_attribute("name", "push");
  st.create_group("update_parameter").create_group("update_000").create_dataset({ name: "param_tags", data: new BigInt64Array([-1n, 7n]), shape: [1, 2] });
  st.create_group("zero_velocities").create_group("zero_000");
  st.create_group("activate_absorbing").create_group("absorb_000").create_dataset({ name: "param_tags", data: new BigInt64Array([-1n, 8n]), shape: [1, 2] });
  f.close();
  const m = read(path);
  assert.equal(m.opensees?.version, "2.27.0");
  assert.deepEqual(m.warnings, []);
  assert.deepEqual([...(m.opensees?.definitions.stages[0]?.other ?? [])].sort(), ["activate_absorbing", "update_parameter", "zero_velocities"]);
});

test("neutral: the floor and an older minor above it open with no banner", () => {
  for (const minor of [ZONE_FLOOR.neutral, NEUTRAL_TARGET.minor - 5, NEUTRAL_TARGET.minor]) {
    const m = read(writeFile(`n${minor}.h5`, v(NEUTRAL_TARGET, minor)));
    assert.equal(m.nodeIds.length, 2);
    assert.deepEqual(m.warnings, [], `neutral ${minor}`);
  }
});

test("neutral: below the floor is refused, naming it, as an older apeGmsh", () => {
  const stamp = v(NEUTRAL_TARGET, ZONE_FLOOR.neutral - 1);
  assert.throws(() => read(writeFile("n-old.h5", stamp)), (e: unknown) => {
    const r = parseRefusal((e as Error).message);
    return e instanceof SchemaError && /layouts before 2\.10 are not supported/.test((e as Error).message) && r?.newer === false && r.version === stamp;
  });
});

test("neutral: another major is refused", () => {
  assert.throws(() => read(writeFile("n-major.h5", "3.0.0")), /neutral_schema_version 3\.0\.0: this app reads major 2 only/);
});

test("neutral: a newer minor opens with exactly one banner naming the stamp and the target", () => {
  const m = read(writeFile("n-new.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor + 2)));
  assert.deepEqual(m.warnings, [
    `neutral_schema_version ${v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor + 2)} is newer than this app (${NEUTRAL_TARGET.major}.${NEUTRAL_TARGET.minor}.x): the file opens, and what that apeGmsh added is not shown`,
  ]);
});

test("opensees: below the floor (2.11, the era whose files never opened: #1303) is refused, naming it", () => {
  const stamp = v(OPENSEES_TARGET, ZONE_FLOOR.opensees - 1);
  assert.throws(() => read(writeFile("o-old.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, stamp)), (e: unknown) => {
    const r = parseRefusal((e as Error).message);
    return /opensees_schema_version 2\.11\.0: layouts before 2\.12 are not supported/.test((e as Error).message) && r?.zone === "opensees" && r.newer === false;
  });
});

test("opensees: another major is refused through a real read", () => {
  const n = v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor);
  assert.throws(() => read(writeFile("o-major.h5", n, true, "3.0.0")), (e: unknown) => {
    const r = parseRefusal((e as Error).message);
    return e instanceof SchemaError && /opensees_schema_version 3\.0\.0: this app reads major 2 only/.test((e as Error).message) && r?.zone === "opensees" && r.newer === true;
  });
});

test("opensees: the floor opens silently; a newer minor opens with one banner", () => {
  const n = v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor);
  assert.deepEqual(read(writeFile("o-floor.h5", n, true, v(OPENSEES_TARGET, ZONE_FLOOR.opensees))).warnings, []);
  const w = read(writeFile("o-new.h5", n, true, v(OPENSEES_TARGET, OPENSEES_TARGET.minor + 1))).warnings;
  assert.equal(w.length, 1);
  assert.equal(
    w[0],
    `opensees_schema_version ${v(OPENSEES_TARGET, OPENSEES_TARGET.minor + 1)} is newer than this app (${OPENSEES_TARGET.major}.${OPENSEES_TARGET.minor}.x): the file opens, and what that apeGmsh added is not shown`,
  );
});

test("opensees 2.22: the /opensees/bcs@mass_from_model marker (#1304) is ignored without a warning", () => {
  // The marker tells a reader that rebuilds the model to stream /masses; this
  // app rebuilds nothing and never reads /opensees/bcs, so a file carrying it
  // at the target opens with no banner and no warning (V2h, #1427).
  const path = writeFile("o-mass-marker.h5", v(NEUTRAL_TARGET, NEUTRAL_TARGET.minor), true, v(OPENSEES_TARGET, OPENSEES_TARGET.minor));
  const f = new h5wasm.File(path, "a");
  const bcs = (f.get("opensees") as h5wasm.Group).create_group("bcs");
  bcs.create_attribute("mass_from_model", 1, null, "<b");
  f.close();
  const m = read(path);
  assert.equal(m.opensees?.version, v(OPENSEES_TARGET, OPENSEES_TARGET.minor));
  assert.deepEqual(m.warnings, []);
});

/** A file holding only the zone's stamp and an empty zone group: the version is checked first. */
function zoneFile(name: string, key: string, group: string, stamp: string): string {
  const path = join(dir, name);
  const f = new h5wasm.File(path, "w");
  f.create_group("meta").create_attribute(key, stamp);
  f.create_group(group);
  f.close();
  return path;
}

for (const [zone, target, readZone] of [
  ["geometry", GEOMETRY_TARGET, (p: string) => readGeometry(h5wasm as unknown as H5Module, p)],
  ["provenance", PROVENANCE_TARGET, (p: string) => readProvenance(h5wasm as unknown as H5Module, p)],
] as const) {
  test(`${zone}: below the floor (the previous major, the floor being ${target.major}.0) is refused as an older apeGmsh`, () => {
    const stamp = `${target.major - 1}.9.0`;
    assert.throws(() => readZone(zoneFile(`${zone}-old.h5`, `${zone}_schema_version`, zone, stamp)), (e: unknown) => {
      const r = parseRefusal((e as Error).message);
      return e instanceof SchemaError && r?.zone === zone && r.newer === false && r.version === stamp;
    });
  });
  test(`${zone}: another, newer major is refused`, () => {
    assert.throws(
      () => readZone(zoneFile(`${zone}-major.h5`, `${zone}_schema_version`, zone, `${target.major + 1}.0.0`)),
      new RegExp(`${zone}_schema_version ${target.major + 1}\\.0\\.0: this app reads major ${target.major} only`),
    );
  });
}

test("reader: a missing required group raises, naming it", () => {
  assert.throws(() => read(writeFile("nonodes.h5", "2.33.0", false)), /\/nodes is missing/);
});
