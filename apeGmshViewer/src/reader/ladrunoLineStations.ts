// Line-station and spring bucket helpers (station signs, component maps, bucket-name helpers, refusals),
// moved out of reader/ladruno.ts unchanged (VR4-c, #3215).

import type { LineStationComponent } from "../schema/lineStation.ts";
import { rowOf, sortedUniqueIds } from "./ladrunoLocalAxes.ts";

// -- spring helpers -----------------------------------------------------------

/**
 * The columns of node j's translations 1..`ndm` (then -1 up to 3) in a 2-node
 * element's `force` names, or null when they cannot be told apart. OpenSees
 * spells the columns `P<node>_<dof>` (trusses, zeroLength) or `P<dof>_<node>`
 * (continua); the vector is node-major either way, so the index that runs
 * 1, 1, ..., 2, 2 while the other restarts at 1 is the node.
 */
export function nodeJTranslations(names: readonly string[], ndm: number): [number, number, number] | null {
  const pairs = names.map((n) => /^P(\d+)_(\d+)$/.exec(n));
  if (pairs.length === 0 || pairs.some((m) => m === null)) return null;
  const idx = pairs.map((m) => [Number(m![1]), Number(m![2])] as const);
  const nodeAt = [0, 1].filter((p) => {
    const q = 1 - p;
    let seen2 = false;
    for (let i = 0; i < idx.length; i++) {
      const node = idx[i]![p]!, dof = idx[i]![q]!;
      const prev = i > 0 ? idx[i - 1]! : null;
      if (node !== 1 && node !== 2) return false;
      if (node === 2) seen2 = true;
      if (prev && node < prev[p]!) return false;
      if (dof !== (prev && prev[p] === node ? prev[q]! + 1 : 1)) return false;
    }
    return seen2;
  });
  if (nodeAt.length !== 1) return null;
  const p = nodeAt[0]!;
  const out: [number, number, number] = [-1, -1, -1];
  for (let d = 1; d <= Math.min(ndm, 3); d++) {
    const i = idx.findIndex((x) => x[p] === 2 && x[1 - p] === d);
    if (i < 0) return null;
    out[d - 1] = i;
  }
  return out;
}

// -- line-station & local-axes helpers ----------------------------------------

export interface BucketBlock {
  level: number;
  gaussId: number;
  compNames: string[];
  colStart: number;
  multiplicity: number;
}

/**
 * Per-station sign multipliers mapping OpenSees 2-node beam `localForce` end
 * reactions `[end_1, end_2]` into internal-section forces at `[xi=-1, xi=+1]`
 * (`src/apeGmsh/opensees/_response_catalog.py::local_force_station_signs`).
 *
 * `end_1` (station 1): `{N: -1, Vy: +1, Vz: -1, T: -1, My: -1, Mz: -1}`
 * `end_2` (station 2): `{N: +1, Vy: -1, Vz: +1, T: +1, My: +1, Mz: +1}`
 */
export const LOCAL_FORCE_STATION_SIGNS: Readonly<Record<string, readonly [number, number]>> = {
  N: [-1, 1],
  Vy: [1, -1],
  Vz: [-1, 1],
  T: [-1, 1],
  My: [-1, 1],
  Mz: [-1, 1],
};

/**
 * Source rank of an `ON_ELEMENTS` token:
 * - 0: `section.force`, `section.deformation`, or any `section.*` (non-fiber) bucket
 * - 1: `localForce` / `localForces`
 * - 2: `basicForce` / `basicForces`
 * - 3: `axialForce`
 * - null: not a line-station token (e.g. `globalForce`, `stress`, `LOCAL_AXES`)
 */
export function tokenRank(token: string): 0 | 1 | 2 | 3 | null {
  if (token.includes(".fiber.")) return null;
  if (token === "section.force" || token === "section.deformation" || token.startsWith("section.")) return 0;
  if (token === "localForce" || token === "localForces") return 1;
  if (token === "basicForce" || token === "basicForces") return 2;
  if (token === "axialForce") return 3;
  return null;
}

export const SECTION_FORCE_MAP: Readonly<Record<string, LineStationComponent>> = {
  P: "N",
  N: "N",
  Vy: "Vy",
  Vz: "Vz",
  T: "T",
  My: "My",
  Mz: "Mz",
};

export const SECTION_FORCE_2D_MAP: Readonly<Record<string, LineStationComponent>> = {
  V: "Vy",
  M: "Mz",
};

export const SECTION_DEFORM_MAP: Readonly<Record<string, LineStationComponent>> = {
  eps: "eps",
  epsilon: "eps",
  gammaY: "gammaY",
  gammaZ: "gammaZ",
  theta: "theta",
  kappaY: "kappaY",
  kappaZ: "kappaZ",
};

export const SECTION_DEFORM_2D_MAP: Readonly<Record<string, LineStationComponent>> = {
  gamma: "gammaY",
  alpha: "theta",
  kappa: "kappaZ",
};

export function sectionComponentOf(label: string, token: string, ndm: number | null): LineStationComponent | null {
  const t = label.trim();
  const allow2d = ndm === 2;
  if (token === "section.deformation") {
    return SECTION_DEFORM_MAP[t] ?? (allow2d ? SECTION_DEFORM_2D_MAP[t] : undefined) ?? null;
  }
  if (token === "section.force") {
    return SECTION_FORCE_MAP[t] ?? (allow2d ? SECTION_FORCE_2D_MAP[t] : undefined) ?? null;
  }
  return (
    SECTION_FORCE_MAP[t] ??
    SECTION_DEFORM_MAP[t] ??
    (allow2d ? (SECTION_FORCE_2D_MAP[t] ?? SECTION_DEFORM_2D_MAP[t]) : undefined) ??
    null
  );
}

export const BEAM_BASE_MAP: Readonly<Record<string, LineStationComponent>> = {
  N: "N",
  Vy: "Vy",
  Vz: "Vz",
  T: "T",
  My: "My",
  Mz: "Mz",
};

export const LOCAL_FORCE_2D_ALIAS: Readonly<Record<string, string>> = {
  V: "Vy",
  M: "Mz",
};

export const LOCAL_FORCE_TOKEN_RE = /^(?<base>[A-Za-z]+)_?(?<station>\d+)$/;
export const BEAM_TOKEN_RE = /^(?<base>[A-Za-z]+?)(?:_(?<station>\d+))?$/;
export const LOCAL_FORCE_3D_BASES = new Set(["Vx", "Vy", "Vz", "Mx", "My", "Mz", "T"]);

export function elementStationComponentOf(
  label: string,
  token: string,
  alias2d: boolean,
): { component: LineStationComponent; station: number | null } | null {
  let name = label.trim();
  if (token === "axialForce") {
    if (name === "N" || name === "P") return { component: "N", station: null };
    return null;
  }
  if (token === "localForce" || token === "localForces") {
    const m = LOCAL_FORCE_TOKEN_RE.exec(name);
    if (m?.groups) {
      const rawBase = m.groups.base!;
      const base = alias2d ? (LOCAL_FORCE_2D_ALIAS[rawBase] ?? rawBase) : rawBase;
      const comp = BEAM_BASE_MAP[base];
      if (!comp) return null;
      return { component: comp, station: Number(m.groups.station!) };
    }
  }
  const m = BEAM_TOKEN_RE.exec(name);
  if (!m?.groups) return null;
  const comp = BEAM_BASE_MAP[m.groups.base!];
  if (!comp) return null;
  const st = m.groups.station !== undefined ? Number(m.groups.station) : null;
  return { component: comp, station: st };
}

export function classPrefixOfBucket(bucketKey: string): string {
  const idx = bucketKey.indexOf("[");
  return idx >= 0 ? bucketKey.slice(0, idx) : bucketKey;
}

export function classNameOfBucket(bucketKey: string): string {
  const prefix = classPrefixOfBucket(bucketKey);
  const dash = prefix.indexOf("-");
  return dash >= 0 ? prefix.slice(dash + 1) : prefix;
}

export function localForce2dGate(
  bucketKey: string,
  blocks: readonly BucketBlock[],
  width: number,
  token: string,
  ndm: number | null,
): { ok: true; alias2d: boolean } | { ok: false; reason: string } {
  if (token !== "localForce" && token !== "localForces") return { ok: true, alias2d: false };
  const names = blocks.flatMap((b) => b.compNames.map((n) => n.trim()));
  const bases = new Set<string>();
  for (const n of names) {
    const m = LOCAL_FORCE_TOKEN_RE.exec(n);
    if (m?.groups?.base) bases.add(m.groups.base);
  }
  const spelled2d = [...bases].filter((b) => b in LOCAL_FORCE_2D_ALIAS).sort();
  if (spelled2d.length === 0) return { ok: true, alias2d: false };

  const cls = classNameOfBucket(bucketKey) || "<unparsed>";
  const where = `localForce bucket ${JSON.stringify(bucketKey)} (element class ${JSON.stringify(cls)})`;
  if (blocks.some((b) => b.multiplicity !== 1) || names.length !== width) {
    return {
      ok: false,
      reason: `${where}: its DATA is ${width} columns wide per element but it tags ${names.length} components [${names.join(", ")}]; the 2-D names cannot be matched to the columns.`,
    };
  }
  const spelled3d = [...bases].filter((b) => LOCAL_FORCE_3D_BASES.has(b)).sort();
  if (spelled3d.length > 0) {
    return {
      ok: false,
      reason: `${where}: mixes the 2-D names [${spelled2d.join(", ")}] with the 3-D [${spelled3d.join(", ")}]; the shear and moment axes are ambiguous.`,
    };
  }
  if (ndm !== 2) {
    return {
      ok: false,
      reason: `${where}: tags its columns with the 2-D names [${names.join(", ")}], but the file's spatial dimension is ${JSON.stringify(ndm)}, not 2; the shear and moment axes cannot be read from them.`,
    };
  }
  if (!classNameOfBucket(bucketKey) || cls.toLowerCase().endsWith("3d")) {
    return {
      ok: false,
      reason: `${where}: the class records its localForce under the 2-D names [${names.join(", ")}]; a 3-D class (or an unparsed key) cannot be read as a 2-D beam.`,
    };
  }
  return { ok: true, alias2d: true };
}

export function unreadableBucketWarning(token: string, key: string, reason: string): string {
  const label = token === "localForces" ? "localForce" : token === "basicForces" ? "basicForce" : token;
  return `${label} bucket ${JSON.stringify(key)} (element class ${JSON.stringify(classNameOfBucket(key) || "<unparsed>")}) is unreadable: ${reason} Its line stations are left out.`;
}

export function basicForceRefusal(bucketKey: string, component: LineStationComponent, stations: readonly number[]): string | null {
  if (stations.length === 1) return null;
  if ((component === "My" || component === "Mz") && stations.length === 2 && stations[0] === 1 && stations[1] === 2) {
    return null;
  }
  const cls = classNameOfBucket(bucketKey) || "<unparsed>";
  return (
    `basicForce bucket ${JSON.stringify(bucketKey)} (element class ${JSON.stringify(cls)}) names ${JSON.stringify(component)} at stations [${stations.join(", ")}]; ` +
    `only the end moments ["My", "Mz"] at stations [1, 2] map to the section convention. Its ${JSON.stringify(component)} line stations are left out.`
  );
}
/** `lists` end to end, in one typed array. */
export function concatIds(lists: readonly Float64Array[]): Float64Array {
  const all = new Float64Array(lists.reduce((n, l) => n + l.length, 0));
  let o = 0;
  for (const l of lists) {
    all.set(l, o);
    o += l.length;
  }
  return all;
}

/**
 * Which row of each of `lists` a line-station read takes (1) and which it drops (0):
 * the lists in precedence order, each element taken once, from the first list that
 * holds it. One byte per row and the sorted ids, never a Set or Map sized by the
 * element count (V8 caps one at 2^24 entries).
 */
export function firstListing(lists: readonly Float64Array[]): Uint8Array[] {
  const ids = sortedUniqueIds(concatIds(lists));
  const seen = new Uint8Array(ids.length);
  return lists.map((l) => {
    const take = new Uint8Array(l.length);
    for (let i = 0; i < l.length; i++) {
      const k = rowOf(ids, l[i]!);
      if (seen[k]) continue;
      seen[k] = 1;
      take[i] = 1;
    }
    return take;
  });
}
