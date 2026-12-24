// reader/h5util.ts, the HDF5 helpers every reader shares (VR5-a, #3254).
//
// The oracles: each named trim rule against the Python string method its reader mirrors, on the
// inputs where the readers' copies differed (the expected values are what CPython's `rstrip` and
// `strip` return for the same strings); the #2835 listing cache, counted on a group that records
// each listing, through h5util and through geometry.ts, which had no cache before this slice; and
// h5py's `in` for `resolves`, on a dangling link and a path that crosses a dataset.

import assert from "node:assert/strict";
import { test } from "node:test";
import { checkStep, has, isDataset, isGroup, oneValue, paramDomain, resolves, toFloat64, trimNul, trimNulAndSpace } from "../../src/reader/h5util.ts";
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
  // [input, rstrip("\x00"), strip("\x00 ")]
  const cases: [string, string, string][] = [
    ["SUM\0\0\0", "SUM", "SUM"],
    ["SUM \0", "SUM ", "SUM"],
    ["\0 SUM \0", "\0 SUM ", "SUM"],
    [" SUM", " SUM", "SUM"],
    ["SUM\t\n\0", "SUM\t\n", "SUM\t\n"],
    ["SUM\0\t", "SUM\0\t", "SUM\0\t"],
    ["a\0b\0", "a\0b", "a\0b"],
    ["\0\0", "", ""],
    ["", "", ""],
  ];
  for (const [s, nul, nulSpace] of cases) {
    assert.equal(trimNul(s), nul, `trimNul(${JSON.stringify(s)})`);
    assert.equal(trimNulAndSpace(s), nulSpace, `trimNulAndSpace(${JSON.stringify(s)})`);
  }
});

// #3272: the expected values are what Python's `_ladruno_element_io.py` `_basis_attr` returns,
// `_decode_str(value).strip()`, on CPython 3.12 (the PR body holds the probe).
test("paramDomain is Python's _basis_attr: str.strip(), every str.isspace() character off both ends, NULs kept", () => {
  const at = (value: unknown) => paramDomain({ value });
  const cases: [string, string][] = [
    ["[-1,1]", "[-1,1]"],
    ["[-1,1] ", "[-1,1]"],
    [" [-1,1]", "[-1,1]"],
    ["[-1,1]\t\n", "[-1,1]"],
    ["\r\n[-1,1]\v\f", "[-1,1]"],
    ["bary ", "bary"],
    ["[-1, 1]", "[-1, 1]"],
    ["", ""],
    [" \t ", ""],
    // NUL is not whitespace to Python (and h5wasm never delivers one: it cuts at the first NUL).
    ["[-1,1]\0", "[-1,1]\0"],
    ["\0 [-1,1]", "\0 [-1,1]"],
    // Python strips these, JavaScript's trim() and \s do not.
    ["\x1c\x1d[-1,1]\x1e\x1f", "[-1,1]"],
    ["[-1,1]\x85", "[-1,1]"],
    // JavaScript's trim() strips U+FEFF, Python does not; U+180E and U+200B are whitespace to neither.
    ["\ufeff[-1,1]\ufeff", "\ufeff[-1,1]\ufeff"],
    ["\u180e[-1,1]\u200b", "\u180e[-1,1]\u200b"],
  ];
  for (const [s, want] of cases) assert.equal(at(s), want, JSON.stringify(s));
  // Every character CPython 3.12's str.isspace() accepts, at each end.
  const pySpace = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";
  for (const c of pySpace) assert.equal(at(`${c}[-1,1]${c}`), "[-1,1]", `U+${c.codePointAt(0)!.toString(16).padStart(4, "0")}`);
  // The fork writes a one-element fixed-length array; absent is null, never "".
  assert.equal(at(["[-1,1] "]), "[-1,1]");
  // A longer array is its first element, an empty one "": `_decode_str` takes `.flat[0] if value.size else b""`.
  assert.equal(at(["[-1,1]", "x"]), "[-1,1]");
  assert.equal(at([" x", "[-1,1]"]), "x");
  assert.equal(at([]), "");
  assert.equal(at(new Int32Array([3, 4])), "3");
  assert.equal(at(new Int32Array(0)), "");
  assert.equal(paramDomain(undefined), null);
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
  // A longer typed array is the array itself, never its first element (#3272); so is an empty one.
  const ints = new Int32Array([3, 4]);
  assert.equal(oneValue(ints), ints);
  const none = new Float64Array(0);
  assert.equal(oneValue(none), none);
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
