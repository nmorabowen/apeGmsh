// The root `/building` zone of a model.h5 (ADR 0143 Amendment 1, slice S2c):
// the app's twin of src/apeGmsh/mesh/_building_h5.py `decode_building` and of
// src/apeGmsh/_kernel/building.py `build_registration` / `_check_grid_row`.
// The layout, the refusal list and the check order are h5-schema.md
// "`/building`"; the parity oracle is tests/fixtures/building_cases.json, which
// the Python suite builds with h5py and test/reader/building.test.ts with h5wasm.
//
// `readBuilding` never throws. It answers `absent` (no `/building` and no key),
// `ready`, or `refused` naming the first fault in Python's order: `version`,
// `columns`, `@up` then `@tol` as attributes (missing, or not a string / not a
// float64 scalar), then `@up`'s value (`bad-up`), `@tol`'s value (`bad-tol`),
// `empty`, the levels, the level names, and each grid line whole (name, family,
// points, `duplicate`, `zero-length`) before the next. A refusal takes the whole
// zone, never a row, and is one banner; the model opens without it.
//
// `/building` is present when the root lists a link of that name, as h5py's `in`
// reads it: a group, or a dataset, a named datatype, a dangling or an external
// link, each refused (`columns` with the key, `version` without). Every `columns` check reads the
// columns' metadata first (dtype, shape, equal row counts), so a declared row
// count that disagrees refuses before any value is read.
//
// Four differences from Python, each stated:
// - a newer minor of major 1 opens with one banner (ADR 0113 D7, the app's rule
//   for every zone, `checkZoneVersion`); Python refuses it (INV-4);
// - the stamp must be `X.Y.Z` (`checkZoneVersion`), where Python's
//   `SchemaVersion.parse` also takes `X.Y` and `int()`'s spellings (" 1");
// - Python refuses a string column whose bytes are not UTF-8 before they become
//   text. h5wasm has decoded them already: a short bad sequence comes back as a
//   lone surrogate, which no valid UTF-8 decodes to, so the app refuses it
//   (`columns`) too; a longer string comes back with U+FFFD, which valid text
//   may hold, so the app cannot tell it from text (userRules.ts states the same);
// - h5wasm does not follow an external link: one named `building` is refused
//   (not a group), where h5py opens its target when the target exists.

import type { BuildingGridLine, BuildingReason, BuildingZone, Param } from "../model/types.ts";
import { H5T_CSET_UTF8, H5T_FLOAT, H5T_INTEGER, H5T_STRING, isDataset, isGroup, resolves } from "./h5util.ts";
import { nameProblem } from "./userRules.ts";

/** The `/meta` key of the zone (Python's `BUILDING_KEY`). */
export const BUILDING_KEY = "building_schema_version";
const GROUP = "building";
/** The `@up` values building 1.0 knows (Python's `UP_VALUES`). */
const UP = "+z";

/** h5wasm's `metadata` of an attribute or a dataset: the fields this reader judges. */
interface Meta {
  type: number;
  size: number;
  vlen: boolean;
  cset?: number;
  shape: number[] | null;
}
interface Attr {
  value: unknown;
  metadata: Meta;
}
interface Group {
  path: string;
  attrs: Record<string, Attr>;
  keys(): string[];
  get(name: string): unknown;
}
interface Dataset {
  path: string;
  metadata: Meta;
  value: unknown;
}
/** The h5wasm classes this reader tests against, typed with the `metadata` it reads. */
export interface BuildingH5 {
  readonly Group: abstract new (...args: never[]) => Group;
  readonly Dataset: abstract new (...args: never[]) => Dataset;
}
/** A zone stamp check that throws when the zone's version is refused (read.ts `checkZoneVersion`, bound to the zone). */
type BuildingVersionCheck = (raw: Param | Param[] | undefined, warnings: string[]) => string;

class Refused extends Error {
  readonly reason: BuildingReason;
  constructor(reason: BuildingReason, message: string) {
    super(message);
    this.reason = reason;
  }
}
function refuse(reason: BuildingReason, message: string): never {
  throw new Refused(reason, message);
}
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
/** A surrogate with no partner: what h5wasm makes of a short byte sequence that is not UTF-8. */
const LONE_SURROGATE = /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/;
const shapeOf = (m: Meta): number[] => m.shape ?? [];
const shapeText = (s: readonly number[]) => (s.length === 1 ? `(${s[0]},)` : `(${s.join(", ")})`);
function dtypeText(m: Meta): string {
  if (m.type === H5T_STRING) return `${m.vlen ? "variable" : "fixed"}-length ${m.cset === H5T_CSET_UTF8 ? "UTF-8" : "ASCII"} string`;
  if (m.type === H5T_FLOAT) return `float${8 * m.size}`;
  if (m.type === H5T_INTEGER) return `int${8 * m.size}`;
  return `HDF5 class ${m.type}`;
}

/**
 * The `/building` zone of the open file `root` whose `/meta` attributes are
 * `meta`. `checkVersion` judges the stamp (it throws to refuse it); a banner it
 * raises for a newer minor reaches `warnings` only when the zone is `ready`, and
 * a refusal is the one banner of a refused zone.
 */
export function readBuilding(
  h5: BuildingH5,
  root: { keys(): string[]; get(name: string): unknown },
  meta: Record<string, Param | Param[]>,
  checkVersion: BuildingVersionCheck,
  warnings: string[],
): BuildingZone {
  const banners: string[] = [];
  let zone: BuildingZone;
  try {
    zone = decode(h5, root, meta, checkVersion, banners);
  } catch (err) {
    // An h5wasm read that fails is a column the app cannot read: the zone refuses, the model opens.
    zone = err instanceof Refused ? { status: "refused", reason: err.reason, detail: err.message } : { status: "refused", reason: "columns", detail: `/building could not be read: ${message(err)}` };
  }
  if (zone.status === "refused") {
    warnings.push(`/building refused (${zone.reason}): ${zone.detail}; the model opens without its levels and grid lines`);
  } else {
    warnings.push(...banners);
  }
  return zone;
}

function decode(
  h5: BuildingH5,
  root: { keys(): string[]; get(name: string): unknown },
  meta: Record<string, Param | Param[]>,
  checkVersion: BuildingVersionCheck,
  banners: string[],
): BuildingZone {
  const hasGroup = present(root, GROUP);
  const hasKey = Object.hasOwn(meta, BUILDING_KEY);
  if (!hasGroup && !hasKey) return { status: "absent" };
  if (hasGroup && !hasKey) refuse("version", `/building is present but /meta carries no ${BUILDING_KEY}`);
  if (hasKey && !hasGroup) refuse("version", `/meta carries ${BUILDING_KEY} but the file has no /building`);
  let version: string;
  try {
    version = checkVersion(meta[BUILDING_KEY], banners);
  } catch (err) {
    refuse("version", message(err));
  }

  const grp = root.get(GROUP);
  if (!isGroup(h5, grp)) refuse("columns", "/building is not a group (a dataset, a named datatype, or a link that opens none)");
  // Python's `_column` per table; every fault here is `columns`, so the metadata of
  // both tables is judged before a value is read.
  const levels = table(h5, grp, "levels");
  const lvName = stringColumn(h5, levels, "levels", "name");
  const lvElevation = floatColumn(h5, levels, "levels", "elevation", 1);
  sameRows("levels", [lvName, lvElevation]);
  const grids = table(h5, grp, "grids");
  const grName = stringColumn(h5, grids, "grids", "name");
  const grFamily = stringColumn(h5, grids, "grids", "family");
  const grP0 = floatColumn(h5, grids, "grids", "p0", 2);
  const grP1 = floatColumn(h5, grids, "grids", "p1", 2);
  sameRows("grids", [grName, grFamily, grP0, grP1]);
  const names = strings(lvName);
  const elevation = floats(lvElevation);
  const gridName = strings(grName);
  const family = strings(grFamily);
  const p0 = floats(grP0);
  const p1 = floats(grP1);
  const g = gridName.length;
  attrUp(grp);
  const tol = attrTol(grp);

  // Python's `_check_head`: up, tol, empty, the levels, the level names.
  const where = "BuildingRegistration";
  const up = grp.attrs["up"]!.value as string;
  if (up !== UP) refuse("bad-up", `${where}: up must be one of ('${UP}',); got ${JSON.stringify(up)}`);
  if (!Number.isFinite(tol) || tol <= 0) refuse("bad-tol", `${where}: tol must be a finite float above 0; got ${tol}`);
  const n = elevation.length;
  if (n === 0 && g === 0) refuse("empty", `${where}: a registration holds at least one level or one grid line`);
  if (n > 0) checkLevels(elevation, tol, where);
  // Python's `names-count` cannot arise here: unequal level columns are `columns` above.
  for (const name of names) {
    const problem = nameProblem(name);
    if (problem !== null) refuse("empty-name", `${where}: level name ${JSON.stringify(name)} is refused: ${problem}`);
  }
  if (new Set(names).size !== names.length) refuse("duplicate", `${where}: names must be unique; got ${JSON.stringify(names)}`);

  // Python's `_check_grid_row`, each row whole before the next.
  const lines: BuildingGridLine[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < g; i++) {
    const line: BuildingGridLine = {
      name: gridName[i]!,
      family: family[i]!,
      p0: [p0[2 * i]!, p0[2 * i + 1]!],
      p1: [p1[2 * i]!, p1[2 * i + 1]!],
    };
    const at = `${where}: grid ${JSON.stringify(line.name)}`;
    const nameBad = nameProblem(line.name);
    if (nameBad !== null) refuse("empty-name", `${at}: grid name ${JSON.stringify(line.name)} is refused: ${nameBad}`);
    const familyBad = nameProblem(line.family);
    if (familyBad !== null) refuse("empty-name", `${at}: family ${JSON.stringify(line.family)} is refused: ${familyBad}`);
    for (const [label, p] of [["p0", line.p0], ["p1", line.p1]] as const) {
      if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) refuse("bad-point", `${at}: ${label} must be two finite numbers (x, y); got [${p[0]}, ${p[1]}]`);
    }
    if (seen.has(line.name)) refuse("duplicate", `${where}: two grid lines are named ${JSON.stringify(line.name)}`);
    seen.add(line.name);
    if (Math.hypot(line.p1[0] - line.p0[0], line.p1[1] - line.p0[1]) <= tol) {
      refuse("zero-length", `${at}: |p1 - p0| must exceed tol=${tol}; got p0=[${line.p0.join(", ")}], p1=[${line.p1.join(", ")}]`);
    }
    lines.push(line);
  }
  return {
    status: "ready",
    version,
    registration: { up: UP, tol, levels: names.map((name, i) => ({ name, elevation: elevation[i]! })), grids: lines },
  };
}

/** Python's `check_levels` with `tol`: two or more, finite, strictly increasing, every spacing above `tol`. */
function checkLevels(z: Float64Array, tol: number, where: string): void {
  const list = `[${Array.from(z).join(", ")}]`;
  if (z.length < 2) refuse("levels-count", `${where}: levels needs at least two elevations (the base and one level); got ${list}`);
  let increasing = true;
  let spaced = true;
  for (let i = 0; i < z.length; i++) {
    if (!Number.isFinite(z[i]!)) increasing = false;
    if (i > 0) {
      const d = z[i]! - z[i - 1]!;
      if (d <= 0) increasing = false;
      if (d <= tol) spaced = false;
    }
  }
  if (!increasing) refuse("levels-order", `${where}: levels must be finite and strictly increasing; got ${list}`);
  if (!spaced) refuse("levels-order", `${where}: every level spacing must exceed tol=${tol}; got ${list}`);
}

/** `/building/<name>`: a group, or `columns`. */
function table(h5: BuildingH5, grp: Group, name: string): Group {
  const sub = resolves(h5, grp, name) ? grp.get(name) : null;
  if (!isGroup(h5, sub)) refuse("columns", `/building/${name} is missing or not a group`);
  return sub;
}

/** h5py's `name in parent` for one name: the link is listed, whatever it leads to (h5py 3 lists a dangling link too). */
const present = (parent: { keys(): string[] }, name: string): boolean => parent.keys().includes(name);

function column(h5: BuildingH5, t: Group, tableName: string, name: string): Dataset {
  const ds = resolves(h5, t, name) ? t.get(name) : null;
  if (!isDataset(h5, ds)) refuse("columns", `/building/${tableName}/${name} is missing or not a dataset`);
  return ds;
}

/** A 1-D variable-length UTF-8 string column, judged by its metadata (Python's `_column` for `name`, `family`), or `columns`. */
function stringColumn(h5: BuildingH5, t: Group, tableName: string, name: string): Dataset {
  const ds = column(h5, t, tableName, name);
  const m = ds.metadata;
  if (m.type !== H5T_STRING || m.cset !== H5T_CSET_UTF8 || m.vlen !== true || shapeOf(m).length !== 1) {
    refuse("columns", `/building/${tableName}/${name} must be a 1-D variable-length UTF-8 string column; got ${dtypeText(m)}, shape ${shapeText(shapeOf(m))}`);
  }
  return ds;
}

/** A float64 column of shape `(L,)` (`cols` 1) or `(G, 2)` (`cols` 2), judged by its metadata (Python's `_column`), or `columns`. */
function floatColumn(h5: BuildingH5, t: Group, tableName: string, name: string, cols: 1 | 2): Dataset {
  const ds = column(h5, t, tableName, name);
  const m = ds.metadata;
  const s = shapeOf(m);
  const shapeOk = cols === 1 ? s.length === 1 : s.length === 2 && s[1] === 2;
  if (m.type !== H5T_FLOAT || m.size !== 8 || !shapeOk) {
    refuse("columns", `/building/${tableName}/${name} must be float64 of shape ${cols === 1 ? "(L,)" : "(G, 2)"}; got ${dtypeText(m)}, shape ${shapeText(s)}`);
  }
  return ds;
}

/** One row count for every column of a table, read from the metadata (no value is read), or `columns`. */
function sameRows(tableName: string, cols: readonly Dataset[]): void {
  const rows = new Set(cols.map((ds) => shapeOf(ds.metadata)[0]));
  if (rows.size > 1) refuse("columns", `/building/${tableName} columns differ in length (${cols.map((ds) => `${ds.path} ${shapeText(shapeOf(ds.metadata))}`).join(", ")})`);
}

/** A string column's values; a lone surrogate is bytes that are not UTF-8 (see the header), so `columns`. */
function strings(ds: Dataset): string[] {
  const v = ds.value;
  if (!Array.isArray(v) || !v.every((s) => typeof s === "string")) refuse("columns", `${ds.path} did not read as strings`);
  if (v.some((s: string) => LONE_SURROGATE.test(s))) refuse("columns", `${ds.path} is not valid UTF-8`);
  return v as string[];
}

/** A float64 column's values, row-major. */
function floats(ds: Dataset): Float64Array {
  const v = ds.value;
  if (!(v instanceof Float64Array)) refuse("columns", `${ds.path} did not read as float64`);
  return v;
}

/** Python's `_attr_up`: present and a string (h5py reads a variable-length string scalar as `str`), or `bad-up`. */
function attrUp(grp: Group): void {
  const a = grp.attrs["up"];
  if (a === undefined) refuse("bad-up", "/building@up is missing");
  const m = a.metadata;
  if (m.type !== H5T_STRING || m.vlen !== true || shapeOf(m).length !== 0 || typeof a.value !== "string") {
    refuse("bad-up", `/building@up must be a UTF-8 string; got ${dtypeText(m)}, shape ${shapeText(shapeOf(m))}`);
  }
}

/** Python's `_attr_tol`: present and a float64 scalar, or `bad-tol`. Its value is judged after `@up`'s. */
function attrTol(grp: Group): number {
  const a = grp.attrs["tol"];
  if (a === undefined) refuse("bad-tol", "/building@tol is missing");
  const m = a.metadata;
  if (m.type !== H5T_FLOAT || m.size !== 8 || shapeOf(m).length !== 0 || typeof a.value !== "number") {
    refuse("bad-tol", `/building@tol must be a float64 scalar; got ${dtypeText(m)}, shape ${shapeText(shapeOf(m))}`);
  }
  return a.value;
}
