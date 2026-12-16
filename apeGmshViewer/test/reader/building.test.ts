// reader/building.ts (ADR 0143 S2c): the app reads the root `/building` zone.
//
// The oracle is Python's reader. tests/fixtures/building_cases.json holds one
// case per refusal reason plus the `order-*` cases that pin which of two faults
// is named; the Python suite (tests/test_building_zone.py) writes each into a
// model.h5 with h5py and names its reason. This file writes each case the same
// way with h5wasm, reads it through `readModel` (the app's load path), and
// asserts the app's answer equals the case's `expect.app`, which is
// `expect.read` unless the case says the app differs (a newer minor: the app
// opens it with one banner, ADR 0113 D7). The committed corpus file
// schema_corpus/building_1.0.h5 is read too, against its `.dump.json`.
//
// One case cannot be written byte for byte: h5wasm takes JS strings and writes
// them as UTF-8, so it cannot write the raw byte 0xFF of `columns-non-utf8`.
// The test writes a lone surrogate there instead, which h5wasm stores as the
// bytes ED B3 BF; Python's decoder refuses those too (not UTF-8), so the case
// still pins `columns`. `SUBSTITUTED` lists it, and the test fails if another
// case needs a substitute. h5wasm cannot write a named datatype either: for a
// case whose `group` is "datatype" the test reads the file the Python suite
// writes with its own `_apply` and commits (fixtures/building/, `PYTHON_BUILT`;
// tests/test_building_zone.py reads the same bytes).

import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import type { BuildingRegistration, ModelFile } from "../../src/model/types.ts";
import { BUILDING_TARGET, NEUTRAL_TARGET, readModel, type H5Module } from "../../src/reader/read.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { loadModel } from "../../src/state/load.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import { tempDir } from "../tmpdir.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as H5Module;
const fixture = (rel: string) => fileURLToPath(new URL(`../../../tests/fixtures/${rel}`, import.meta.url));

interface ColumnSpec {
  dtype: "utf8" | "ascii" | "f8" | "f4" | "i4";
  data: unknown[];
  shape?: number[];
  hex?: boolean;
}
interface AttrSpec {
  dtype: "utf8" | "f8" | "i4";
  value: string | number;
}
interface Spec {
  meta: Record<string, string>;
  attrs: Record<string, AttrSpec>;
  tables: Record<string, Record<string, ColumnSpec> | null>;
}
interface Case {
  id: string;
  expect: { read?: string; app?: string; write?: string; verb?: string };
  group?: boolean | "datatype" | "dangling-link";
  meta?: Record<string, string | null>;
  attrs?: Record<string, AttrSpec | null>;
  tables?: Record<string, Record<string, ColumnSpec | null> | null>;
}
const CASES = JSON.parse(readFileSync(fixture("building_cases.json"), "utf8")) as { reasons: string[]; base: Spec; cases: Case[] };
/** The cases a reader answers (Python's `_READ`): every case but the verb's. */
const READ = CASES.cases.filter((c) => c.expect.read !== undefined);
/** The cases whose bytes h5wasm cannot write, each written with a stand-in that Python refuses alike (see the header). */
const SUBSTITUTED = ["columns-non-utf8"];
/** The cases h5wasm cannot write at all (a named datatype called building): the Python suite's committed files. */
const PYTHON_BUILT = ["version-datatype-without-key", "columns-datatype-with-key"];
const pythonBuilt = (id: string) => fileURLToPath(new URL(`fixtures/building/${id}.h5`, import.meta.url));

/** Python's `_merged`: the base zone with the case's overrides, null deleting an entry. */
function merged(c: Case): { group: NonNullable<Case["group"]>; spec: Spec } {
  const spec = structuredClone(CASES.base);
  for (const [k, v] of Object.entries(c.meta ?? {})) {
    if (v === null) delete spec.meta[k];
    else spec.meta[k] = v;
  }
  for (const [k, v] of Object.entries(c.attrs ?? {})) {
    if (v === null) delete spec.attrs[k];
    else spec.attrs[k] = v;
  }
  for (const [table, cols] of Object.entries(c.tables ?? {})) {
    if (cols === null) {
      spec.tables[table] = null;
      continue;
    }
    for (const [col, v] of Object.entries(cols)) {
      if (v === null) delete spec.tables[table]![col];
      else spec.tables[table]![col] = v;
    }
  }
  return { group: c.group ?? true, spec };
}

/** Python's `_f`: a number, or the strings "nan", "inf", "-inf". */
const num = (v: unknown): number => (v === "nan" ? NaN : v === "inf" ? Infinity : v === "-inf" ? -Infinity : (v as number));
const flat = (data: unknown[]): number[] => data.flatMap((x) => (Array.isArray(x) ? x.map(num) : [num(x)]));
const shapeOf = (spec: ColumnSpec): number[] => spec.shape ?? (Array.isArray(spec.data[0]) ? [spec.data.length, (spec.data[0] as unknown[]).length] : [spec.data.length]);

let substituted: string[] = [];
let usedPythonBuilt: string[] = [];
/** A utf8 item: its hex decoded when the case gives bytes; bytes that are not UTF-8 become a lone surrogate h5wasm writes as ED B3 BF. */
function utf8Item(c: Case, spec: ColumnSpec, item: unknown): string {
  if (!spec.hex) return item as string;
  const bytes = Uint8Array.from((item as string).match(/../g) ?? [], (h) => parseInt(h, 16));
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    if (!substituted.includes(c.id)) substituted.push(c.id);
    return "\udcff";
  }
}

function writeColumn(c: Case, g: h5wasm.Group, name: string, spec: ColumnSpec): void {
  if (spec.dtype === "utf8") g.create_dataset({ name, data: spec.data.map((x) => utf8Item(c, spec, x)), dtype: "S" });
  else if (spec.dtype === "ascii") g.create_dataset({ name, data: spec.data as string[], dtype: "A" });
  else {
    const values = flat(spec.data);
    const data = spec.dtype === "f8" ? Float64Array.from(values) : spec.dtype === "f4" ? Float32Array.from(values) : Int32Array.from(values);
    g.create_dataset({ name, data, shape: shapeOf(spec) });
  }
}

function writeAttr(g: h5wasm.Group, name: string, spec: AttrSpec): void {
  if (spec.dtype === "utf8") g.create_attribute(name, String(spec.value));
  else if (spec.dtype === "f8") g.create_attribute(name, Float64Array.of(num(spec.value)), []);
  else g.create_attribute(name, Int32Array.of(spec.value as number), []);
}

const dir = tempDir("agv-building-");

/** A model.h5 (the neutral zone at the app's target, two nodes) carrying the case's zone, as Python's `_apply` writes it. */
function writeCase(c: Case): string {
  if (c.group === "datatype") {
    if (!usedPythonBuilt.includes(c.id)) usedPythonBuilt.push(c.id);
    return pythonBuilt(c.id);
  }
  const path = join(dir, `${c.id}.h5`);
  const f = new h5wasm.File(path, "w");
  const meta = f.create_group("meta");
  meta.create_attribute("neutral_schema_version", `${NEUTRAL_TARGET.major}.${NEUTRAL_TARGET.minor}.0`);
  const nodes = f.create_group("nodes");
  nodes.create_dataset({ name: "ids", data: BigInt64Array.of(1n, 2n) });
  nodes.create_dataset({ name: "coords", data: Float64Array.of(0, 0, 0, 1, 0, 0), shape: [2, 3] });
  const { group, spec } = merged(c);
  for (const [k, v] of Object.entries(spec.meta)) meta.create_attribute(k, v);
  if (group === "dangling-link") f.create_soft_link("/no/such/building", "building");
  else if (group === true) {
    const grp = f.create_group("building");
    for (const [k, v] of Object.entries(spec.attrs)) writeAttr(grp, k, v);
    for (const [table, cols] of Object.entries(spec.tables)) {
      if (cols === null) continue;
      const sub = grp.create_group(table);
      for (const [col, v] of Object.entries(cols)) writeColumn(c, sub, col, v);
    }
  }
  f.close();
  return path;
}

const read = (path: string): ModelFile => readModel(H5, path, statSync(path).size);

/** The registration the case's own rows make (Python's `_build`, for a `ready` case). */
function rows(c: Case): BuildingRegistration {
  const { spec } = merged(c);
  const lv = spec.tables["levels"]!;
  const gr = spec.tables["grids"]!;
  const pt = (data: unknown[], i: number) => (data[i] as unknown[]).map(num) as [number, number];
  return {
    up: "+z",
    tol: num(spec.attrs["tol"]!.value),
    levels: (lv["name"]!.data as string[]).map((name, i) => ({ name, elevation: num(lv["elevation"]!.data[i]) })),
    grids: (gr["name"]!.data as string[]).map((name, i) => ({ name, family: gr["family"]!.data[i] as string, p0: pt(gr["p0"]!.data, i), p1: pt(gr["p1"]!.data, i) })),
  };
}

/** The app's answer for `c`, in the fixture's vocabulary: "absent", "ready" or a reason. */
function answer(m: ModelFile): string {
  return m.building.status === "refused" ? m.building.reason : m.building.status;
}

test("the fixture is the one the Python suite reads: every case but the verb's has a read surface, one reason list", () => {
  assert.ok(READ.length >= 58, `${READ.length} read cases`);
  assert.ok(
    CASES.cases.filter((c) => c.expect.read === undefined).every((c) => c.expect.verb !== undefined),
    "a case with no read surface is the verb's",
  );
  for (const c of READ) {
    const want = c.expect.app ?? c.expect.read!;
    assert.ok(want === "absent" || want === "ready" || CASES.reasons.includes(want), `${c.id}: ${want}`);
  }
});

test("parity (ADR 0143 invariant 5): the app answers every read case as Python does", () => {
  substituted = [];
  usedPythonBuilt = [];
  const disagree: string[] = [];
  for (const c of READ) {
    const want = c.expect.app ?? c.expect.read!;
    const m = read(writeCase(c));
    const got = answer(m);
    if (got !== want) {
      disagree.push(`${c.id}: app ${got}${m.building.status === "refused" ? ` (${m.building.detail})` : ""}, expected ${want}`);
      continue;
    }
    // The model opens all the same; a refusal is one banner naming the reason, a ready zone none
    // (a newer minor's one banner aside), an absent zone none.
    const banners = m.warnings.filter((w) => w.includes("/building") || w.includes("building_schema_version"));
    assert.deepEqual(banners, m.warnings, `${c.id}: a warning that is not the zone's: ${JSON.stringify(m.warnings)}`);
    if (got === "absent" || (got === "ready" && c.expect.app === undefined)) {
      assert.deepEqual(m.warnings, [], c.id);
    } else if (got === "ready") {
      assert.equal(m.warnings.length, 1, `${c.id}: ${JSON.stringify(m.warnings)}`);
      assert.match(m.warnings[0]!, /building_schema_version 1\.1\.0 is newer than this app \(1\.0\.x\)/);
    } else {
      assert.equal(m.warnings.length, 1, `${c.id}: ${JSON.stringify(m.warnings)}`);
      assert.ok(m.warnings[0]!.startsWith(`/building refused (${want}): `), m.warnings[0]);
    }
    if (got === "ready") {
      assert.ok(m.building.status === "ready");
      assert.deepEqual(m.building.registration, rows(c), c.id);
      assert.equal(m.building.version, merged(c).spec.meta["building_schema_version"]);
    }
  }
  assert.deepEqual(disagree, [], `${READ.length - disagree.length} of ${READ.length} read cases agree`);
  assert.deepEqual(substituted, SUBSTITUTED, "the cases h5wasm cannot write byte for byte");
  assert.deepEqual(usedPythonBuilt, PYTHON_BUILT, "the cases h5wasm cannot write at all");
});

test("the order-* cases: with two faults the app names the one Python names", () => {
  const order = READ.filter((c) => c.id.startsWith("order-"));
  assert.ok(order.length >= 11, `${order.length} order cases`);
  for (const c of order) assert.equal(answer(read(writeCase(c))), c.expect.read, c.id);
});

test("a declared row count that disagrees refuses from the metadata, before any value is read", () => {
  // p0 declares 4 x 10^8 rows on unallocated chunks; the other grid columns hold 1. Reading
  // p0's values would need 6.4 GB, which h5wasm cannot allocate ("could not be read"): only
  // the shapes, judged first, give the length refusal.
  const path2 = join(dir, "huge-g-p0.h5");
  const h = new h5wasm.File(path2, "w");
  h.create_group("meta").create_attribute("neutral_schema_version", `${NEUTRAL_TARGET.major}.${NEUTRAL_TARGET.minor}.0`);
  (h.get("meta") as h5wasm.Group).create_attribute("building_schema_version", "1.0.0");
  const nodes = h.create_group("nodes");
  nodes.create_dataset({ name: "ids", data: BigInt64Array.of(1n, 2n) });
  nodes.create_dataset({ name: "coords", data: Float64Array.of(0, 0, 0, 1, 0, 0), shape: [2, 3] });
  const b = h.create_group("building");
  b.create_attribute("up", "+z");
  b.create_attribute("tol", Float64Array.of(0.001), []);
  const lv = b.create_group("levels");
  lv.create_dataset({ name: "name", data: ["Base", "L1"], dtype: "S" });
  lv.create_dataset({ name: "elevation", data: Float64Array.of(0, 3) });
  const gr = b.create_group("grids");
  gr.create_dataset({ name: "name", data: ["A"], dtype: "S" });
  gr.create_dataset({ name: "family", data: ["letters"], dtype: "S" });
  gr.create_dataset({ name: "p0", data: Float64Array.of(0, 0), shape: [1, 2], maxshape: [null, 2], chunks: [1024, 2] });
  gr.create_dataset({ name: "p1", data: Float64Array.of(0, 10), shape: [1, 2] });
  (gr.get("p0") as h5wasm.Dataset).resize([400_000_000, 2]);
  h.close();
  const t0 = performance.now();
  const r = read(path2);
  assert.ok(r.building.status === "refused", JSON.stringify(r.building));
  assert.equal(r.building.reason, "columns");
  assert.match(r.building.detail, /\/building\/grids columns differ in length .*\(400000000, 2\)/);
  assert.ok(performance.now() - t0 < 5000, "the refusal read no value");
});

test("a lone surrogate in a level name is a column that is not UTF-8, not a name-rule refusal", () => {
  // The stand-in of `columns-non-utf8`, in the levels' name column: h5wasm writes ED B3 BF,
  // which Python's decoder refuses (`columns`) before the name rule (`empty-name`) is reached.
  const c: Case = { id: "lone-surrogate", expect: {}, tables: { levels: { name: { dtype: "utf8", data: ["Base", "\udcff", "L2"] } } } };
  const m = read(writeCase(c));
  assert.ok(m.building.status === "refused");
  assert.equal(m.building.reason, "columns");
  assert.match(m.building.detail, /\/building\/levels\/name is not valid UTF-8/);
});

test("the corpus file building_1.0.h5 reads as its dump: two families, five levels, the tolerance stored", () => {
  const path = fixture("schema_corpus/building_1.0.h5");
  const dump = JSON.parse(readFileSync(fixture("schema_corpus/building_1.0.dump.json"), "utf8")) as {
    building: { up: string; tol: number; levels: number[]; names: string[]; grids: { name: string; family: string; p0: number[]; p1: number[] }[] };
  };
  const m = read(path);
  assert.deepEqual(m.warnings, []);
  assert.ok(m.building.status === "ready", JSON.stringify(m.building));
  assert.equal(m.building.version, `${BUILDING_TARGET.major}.${BUILDING_TARGET.minor}.0`);
  const d = dump.building;
  assert.deepEqual(m.building.registration, {
    up: d.up,
    tol: d.tol,
    levels: d.names.map((name, i) => ({ name, elevation: d.levels[i]! })),
    grids: d.grids.map((g) => ({ name: g.name, family: g.family, p0: g.p0, p1: g.p1 })),
  });

  // The state slice: families by first appearance with their rows in order; story i between level i-1 and i.
  const load = loadModel(m, new BlobStore());
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load });
  assert.ok(s.building.status === "ready");
  assert.deepEqual(
    s.building.families.map((f) => [f.name, f.grids.map((g) => g.name)]),
    [
      ["letters", ["A", "B", "C"]],
      ["skew30", ["S1", "S2"]],
    ],
  );
  assert.deepEqual(
    s.building.stories.map((st) => [st.index, st.name, st.bottom.elevation, st.top.elevation]),
    [
      [1, "L1", 0, 0.25],
      [2, "L2", 0.25, 0.5],
      [3, "L3", 0.5, 0.75],
      [4, "Roof", 0.75, 1],
    ],
  );
  // A closed model leaves no registration behind.
  assert.deepEqual(reduce(s, { type: "fileClosed", artifact: "model" }).building, { status: "absent" });
});

test("families order by first appearance, not by name, and keep their rows in row order", () => {
  const c: Case = {
    id: "interleaved",
    expect: {},
    tables: {
      grids: {
        name: { dtype: "utf8", data: ["2", "B", "1", "A"] },
        family: { dtype: "utf8", data: ["numbers", "letters", "numbers", "letters"] },
        p0: { dtype: "f8", data: [[0, 5], [5, 0], [0, 0], [0, 0]] },
        p1: { dtype: "f8", data: [[10, 5], [5, 10], [10, 0], [0, 10]] },
      },
    },
  };
  const m = read(writeCase(c));
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  assert.ok(s.building.status === "ready");
  assert.deepEqual(
    s.building.families.map((f) => [f.name, f.grids.map((g) => g.name)]),
    [
      ["numbers", ["2", "1"]],
      ["letters", ["B", "A"]],
    ],
  );
  // The base zone's three levels make two stories, each named after its top level.
  assert.deepEqual(s.building.stories.map((st) => [st.index, st.name, st.bottom.name, st.top.name]), [
    [1, "L1", "Base", "L1"],
    [2, "L2", "L1", "L2"],
  ]);
});

test("a refused zone reaches the state as refused, with its banner in the model's warnings, and the model loads", () => {
  const c = READ.find((x) => x.id === "zero-length")!;
  const m = read(writeCase(c));
  const load = loadModel(m, new BlobStore());
  assert.equal(load.info.status, "ready");
  assert.equal(load.info.warnings.filter((w) => w.startsWith("/building refused (zero-length): ")).length, 1);
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load });
  assert.equal(s.building.status, "refused");
  assert.ok(s.building.status === "refused" && s.building.reason === "zero-length");
  assert.equal(s.artifacts.model?.status, "ready");
});

test("a file with no zone reads absent with no warning, and the state holds absent", () => {
  const m = read(writeCase(READ.find((x) => x.id === "absent")!));
  assert.deepEqual(m.building, { status: "absent" });
  assert.deepEqual(m.warnings, []);
  const s = reduce(initialState, { type: "fileLoaded", artifact: "model", load: loadModel(m, new BlobStore()) });
  assert.deepEqual(s.building, { status: "absent" });
});
