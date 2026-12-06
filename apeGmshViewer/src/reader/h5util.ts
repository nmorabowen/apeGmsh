// The HDF5 helpers every reader shares (VR5-a, #3254): h5wasm's type-class codes, the group and
// dataset tests, the two meanings of "has a child", one-element values, float columns, the step
// bound, and the NUL/space trim rules. Where two readers trimmed differently, each rule is kept
// under its own name, and its comment names the Python reader it mirrors.
//
// Browser-safe: no Node import, so the renderer can use it too.

/** HDF5 type classes as h5wasm reports them in `metadata.type` (`H5T_class_t`). */
export const H5T_INTEGER = 0;
export const H5T_FLOAT = 1;
export const H5T_STRING = 3;
/** HDF5 `H5T_CSET_UTF8`; h5wasm reports it as `metadata.cset` (`H5T_CSET_ASCII` is 0). */
export const H5T_CSET_UTF8 = 1;

type Ctor = abstract new (...args: never[]) => unknown;

/** Whether `x` is a group of the h5wasm module `h5` (an `instanceof` test, typed by that module). */
export function isGroup<G>(h5: { readonly Group: abstract new (...args: never[]) => G }, x: unknown): x is G {
  return x instanceof h5.Group;
}

/** Whether `x` is a dataset of the h5wasm module `h5`. */
export function isDataset<D>(h5: { readonly Dataset: abstract new (...args: never[]) => D }, x: unknown): x is D {
  return x instanceof h5.Dataset;
}

/**
 * The names each open group lists, read once: `group` and `dataset` ask per child, and listing the
 * group for each is quadratic in its children (#2835). The readers open files read-only, so a
 * group's listing cannot change while the group object lives.
 */
const listed = new WeakMap<object, ReadonlySet<string>>();

/** Whether `g` lists `name`. A listing, not `g.get`, which reads a broken link as absent (#424). */
export function has(g: { keys(): string[] }, name: string): boolean {
  let names = listed.get(g);
  if (!names) listed.set(g, (names = new Set(g.keys())));
  return names.has(name);
}

interface Walkable {
  keys(): string[];
  get(name: string): unknown;
}

/**
 * h5py's `path in group`: every link of `path` (one name, or several joined by `/`) is listed and
 * resolves, the last to a group or a dataset, every other to a group. A dangling soft link does
 * not resolve. Python's `results/user/_fingerprint.py` probes children so.
 */
export function resolves(h5: { readonly Group: abstract new (...args: never[]) => Walkable; readonly Dataset: Ctor }, g: Walkable, path: string): boolean {
  let at = g;
  const parts = path.split("/");
  for (let i = 0; i < parts.length; i++) {
    if (!at.keys().includes(parts[i]!)) return false;
    const x = at.get(parts[i]!);
    if (i === parts.length - 1) return isGroup(h5, x) || isDataset(h5, x);
    if (!isGroup(h5, x)) return false;
    at = x;
  }
  return false;
}

/** A scalar attribute, or the one element of a one-element array (the fork writes shape (1,)). */
export function oneValue(v: unknown): unknown {
  if (Array.isArray(v)) return v.length === 1 ? v[0] : v;
  if (ArrayBuffer.isView(v) && !(v instanceof DataView)) {
    const a = v as unknown as ArrayLike<unknown>;
    return a.length === 1 ? a[0] : v;
  }
  return v;
}

/** float64 passes through; float32 is cast; anything else is refused with the reader's own error class. */
export function toFloat64(v: unknown, where: string, Err: new (kind: "dtype", message: string) => Error): Float64Array {
  if (v instanceof Float64Array) return v;
  if (v instanceof Float32Array) return Float64Array.from(v);
  throw new Err("dtype", `${where}: read returned ${Object.prototype.toString.call(v)}, not float32 or float64`);
}

/** `step` is an integer step of stage `s`, else the reader's own error class refuses it. */
export function checkStep(s: { readonly id: string; readonly nSteps: number }, step: number, Err: new (kind: "argument", message: string) => Error): void {
  if (!Number.isInteger(step) || step < 0 || step >= s.nSteps) {
    throw new Err("argument", `step ${step} is outside stage ${s.id} (0..${s.nSteps - 1})`);
  }
}

// ---------------------------------------------------------------------------
// NUL/space trim rules. The readers trim differently because the Python readers they mirror do;
// a call site keeps its rule.
// ---------------------------------------------------------------------------

/**
 * Trailing NULs off (a fixed-length string's padding); nothing else. Python's `str.rstrip("\x00")`:
 * `results/user/_fingerprint.py` `_one` and `results/readers/_ladruno_particles.py` `_text`.
 */
export function trimNul(s: string): string {
  return s.replace(/\0+$/, "");
}

/**
 * NULs and spaces (U+0020 only) off both ends. Python's `str.strip("\x00 ")`:
 * `results/readers/_ladruno.py` `partition_manifest` (`RUN_ID`, `RUN_ID_SCOPE`).
 */
export function trimNulAndSpace(s: string): string {
  return s.replace(/^[\0 ]+|[\0 ]+$/g, "");
}

/**
 * Trailing NULs and any whitespace (`\s`: tabs and newlines too) off; the start is kept. The
 * `PARTITION_REDUCTION` text; Python's `_ladruno.py` `node_partition_reduction` trims it with
 * `strip("\x00 ")` (both ends, spaces only) and upper-cases it, so the two differ on a leading
 * space, a trailing tab or newline, and lower case (kept as it was; #3254 records it).
 */
export function trimEndNulAndWhitespace(s: string): string {
  return s.replace(/[\0\s]+$/, "");
}
