// reader/h5util.ts, the HDF5 helpers every reader shares (VR5-a, #3254).
//
// The oracles: each named trim rule against the Python string method its reader mirrors, on the
// inputs where the readers' copies differed (the expected values are what CPython's `rstrip` and
// `strip` return for the same strings); the #2835 listing cache, counted on a group that records
// each listing, through h5util and through geometry.ts, which had no cache before this slice; and
// h5py's `in` for `resolves`, on a dangling link and a path that crosses a dataset.

import assert from "node:assert/strict";
import { test } from "node:test";
import { checkStep, has, isDataset, isGroup, oneValue, resolves, toFloat64, trimEndNulAndWhitespace, trimNul, trimNulAndSpace } from "../../src/reader/h5util.ts";
import { has as geometryHas } from "../../src/reader/geometry.ts";
import { ResultsError } from "../../src/reader/results.ts";
import { LadrunoError } from "../../src/reader/ladrunoTypes.ts";

/** A group that counts how often it is listed; `get` answers from `children` (absent: a dangling link). */
class Group {
  listings = 0;
  readonly path: string;
  readonly children: Record<string, unknown>;
  readonly names: string[];
  constructor(path: string, children: Record<string, unknown>, names: string[] = Object.keys(children)) {
    this.path = path;
    this.children = children;
    this.names = names;
  }
  keys(): string[] {
    this.listings++;
    return [...this.names];
  }
  get(name: string): unknown {
    return this.children[name] ?? null;
  }
}
class Dataset {
  readonly path: string;
  constructor(path: string) {
    this.path = path;
  }
}
const H5 = { Group, Dataset };

test("the trim rules: each is its Python string method, on the inputs where the copies differed", () => {
  // [input, rstrip("\x00"), strip("\x00 "), the PARTITION_REDUCTION rule]
  const cases: [string, string, string, string][] = [
    ["SUM\0\0\0", "SUM", "SUM", "SUM"],
    ["SUM \0", "SUM ", "SUM", "SUM"],
    ["\0 SUM \0", "\0 SUM ", "SUM", "\0 SUM"],
    [" SUM", " SUM", "SUM", " SUM"],
    ["SUM\t\n\0", "SUM\t\n", "SUM\t\n", "SUM"],
    ["SUM\0\t", "SUM\0\t", "SUM\0\t", "SUM"],
    ["a\0b\0", "a\0b", "a\0b", "a\0b"],
    ["\0\0", "", "", ""],
    ["", "", "", ""],
  ];
  for (const [s, nul, nulSpace, endWs] of cases) {
    assert.equal(trimNul(s), nul, `trimNul(${JSON.stringify(s)})`);
    assert.equal(trimNulAndSpace(s), nulSpace, `trimNulAndSpace(${JSON.stringify(s)})`);
    assert.equal(trimEndNulAndWhitespace(s), endWs, `trimEndNulAndWhitespace(${JSON.stringify(s)})`);
  }
});

test("has lists a group once (#2835): a second and third ask on the same group do not list it again", () => {
  const g = new Group("/g", { a: new Dataset("/g/a"), b: new Group("/g/b", {}) });
  assert.equal(has(g, "a"), true);
  assert.equal(has(g, "b"), true);
  assert.equal(has(g, "c"), false);
  assert.equal(g.listings, 1);
  // Another group object is listed on its own.
  const other = new Group("/g", { c: new Dataset("/g/c") });
  assert.equal(has(other, "c"), true);
  assert.equal(other.listings, 1);
});

test("has is a listing, not a resolution: a dangling link is listed, so it is had (#424)", () => {
  const g = new Group("/g", {}, ["dangling"]);
  assert.equal(has(g, "dangling"), true);
});

test("geometry.ts's has is h5util's: it lists a group once, where its own copy listed per ask", () => {
  const g = new Group("/geometry", { points: new Group("/geometry/points", {}) });
  assert.equal(geometryHas(g as never, "points"), true);
  assert.equal(geometryHas(g as never, "curves"), false);
  assert.equal(g.listings, 1);
});

test("resolves is h5py's `in`: every link listed and resolving, the last to a group or dataset", () => {
  const leaf = new Dataset("/a/b/c");
  const b = new Group("/a/b", { c: leaf });
  const a = new Group("/a", { b, d: new Dataset("/a/d") }, ["b", "d", "dangling"]);
  const root = new Group("/", { a });
  assert.equal(resolves(H5, root, "a"), true);
  assert.equal(resolves(H5, root, "a/b/c"), true);
  assert.equal(resolves(H5, root, "a/d"), true);
  assert.equal(resolves(H5, root, "a/dangling"), false, "a listed link that does not resolve");
  assert.equal(resolves(H5, root, "a/d/x"), false, "a path through a dataset");
  assert.equal(resolves(H5, root, "a/x"), false, "an unlisted name");
  assert.equal(resolves(H5, root, "x"), false);
});

test("isGroup and isDataset test against the module's own classes", () => {
  assert.equal(isGroup(H5, new Group("/", {})), true);
  assert.equal(isGroup(H5, new Dataset("/d")), false);
  assert.equal(isDataset(H5, new Dataset("/d")), true);
  assert.equal(isDataset(H5, { path: "/d" }), false);
  assert.equal(isGroup(H5, null), false);
});

test("oneValue unwraps a one-element array or typed array and passes anything else through", () => {
  assert.equal(oneValue([7]), 7);
  assert.equal(oneValue(new Int32Array([3])), 3);
  assert.equal(oneValue("x"), "x");
  const two = [1, 2];
  assert.equal(oneValue(two), two);
  const dv = new DataView(new ArrayBuffer(1));
  assert.equal(oneValue(dv), dv);
});

test("toFloat64 and checkStep refuse with the calling reader's own error class and kind", () => {
  const f64 = new Float64Array([1, 2]);
  assert.equal(toFloat64(f64, "/x", ResultsError), f64);
  assert.deepEqual(toFloat64(new Float32Array([0.5]), "/x", LadrunoError), new Float64Array([0.5]));
  assert.throws(() => toFloat64(new Int32Array([1]), "/x", ResultsError), (e: unknown) => e instanceof ResultsError && e.kind === "dtype" && /^\/x: read returned \[object Int32Array\]/.test(e.message));
  assert.throws(() => toFloat64([1], "/y", LadrunoError), (e: unknown) => e instanceof LadrunoError && e.kind === "dtype");
  const stage = { id: "s0", nSteps: 3 };
  checkStep(stage, 0, ResultsError);
  checkStep(stage, 2, LadrunoError);
  for (const bad of [-1, 3, 1.5, Number.NaN]) {
    assert.throws(() => checkStep(stage, bad, ResultsError), (e: unknown) => e instanceof ResultsError && e.kind === "argument" && e.message === `step ${bad} is outside stage s0 (0..2)`);
    assert.throws(() => checkStep(stage, bad, LadrunoError), (e: unknown) => e instanceof LadrunoError && e.kind === "argument");
  }
});
