// Line-station and spring bucket helpers (station signs, component maps, bucket-name helpers, refusals),
// moved out of reader/ladruno.ts unchanged (VR4-c, #3215); and LadrunoFile's line-station
// reads, moved out of the class with the file's reads passed as a context (VR4-i, #3284).

import { LINE_STATION_COMPONENTS, normalizeLineStationComponent, type LineStationComponent } from "../schema/lineStation.ts";
import { modelGroupFor } from "./ladrunoElements.ts";
import { evenlySpacedXi, lineGpParamXi, sectionStationXi } from "./ladrunoGauss.ts";
import { rowOf, sortedUniqueIds, stationLocalAxes, warnModelLocalAxes, type LocalAxesReads } from "./ladrunoLocalAxes.ts";
import { LadrunoError, type LDataset, type LFile, type LGroup, type LadrunoLineStationSlab, type LadrunoLineStationStep, type LadrunoLocalAxes } from "./ladrunoTypes.ts";
import type { StageInfo } from "./results.ts";
import { checkStep, H5T_INTEGER, toFloat64 } from "./h5util.ts";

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

// -- line-station reads ---------------------------------------------------------
//
// LadrunoFile's line-station family, moved out of the class (VR4-i, #3284): the
// listing (`availableLineStations`), the slab read (`readLineStations`) and its
// single-step form (`readLineStationStep`), with their private helpers. The bodies
// are the methods' own, `this.x` read as `ctx.x`; LadrunoFile keeps a delegate per
// public method and builds the context per read, as it builds reader/ladrunoLocalAxes.ts's
// `LocalAxesReads`, so this module imports nothing from ladruno.ts.

/** A parsed element bucket: its ids, its DATA dataset and width, and its column blocks. */
export type ParsedBucket = { ids: Float64Array; dataDs: LDataset; width: number; blocks: BucketBlock[] };

/** One element's stations from one bucket: its id, station count, xi and (steps x stations) values. */
type ElementStations = { eid: number; nSt: number; xi: Float64Array; values: Float64Array };

/**
 * What the line-station reads take from the open file. The public reads
 * (`stage`, `inferSpatialDim`, `readLocalAxes`, `readLineStations`) answer through
 * the file's own methods; the rest are its group, dataset and bucket reads.
 */
export interface LineStationReads {
  readonly f: LFile;
  readonly index: { readonly path: string };
  stage(id: string): StageInfo;
  inferSpatialDim(): number | null;
  readLocalAxes(stageId: string, options?: { elementIds?: ArrayLike<number>; step?: number; warningsOut?: string[] }): LadrunoLocalAxes;
  readLineStations(stageId: string, component: string, options?: LineStationReadOptions): LadrunoLineStationSlab;
  group(parent: LGroup, name: string): LGroup;
  dataset(parent: LGroup, name: string): LDataset;
  optionalGroup(parent: LGroup, name: string): LGroup | null;
  optionalDataset(parent: LGroup, name: string): LDataset | null;
  optionalSubgroup(parent: LGroup, path: readonly string[]): LGroup | null;
  parseBucketBlocks(bucket: LGroup): ParsedBucket | { reason: string };
  localAxesReads(warningsOut: string[] | undefined): LocalAxesReads;
  intsAsNumbers(ds: LDataset): Float64Array;
  optionalText(g: LGroup, key: string): string | null;
}

/** The options of `readLineStations`: an element filter, one `step` or a `stepRange: [k0, k1)`, and the warnings sink. */
export interface LineStationReadOptions {
  elementIds?: ArrayLike<number>;
  step?: number;
  stepRange?: readonly [number, number];
  warningsOut?: string[];
}

/**
 * Canonical line-station components (`N`, `Vy`, `Vz`, `T`, `My`, `Mz`, `eps`,
 * `gammaY`, `gammaZ`, `theta`, `kappaY`, `kappaZ`) available in `stageId`.
 */
export function availableLineStations(ctx: LineStationReads, stageId: string, warningsOut?: string[]): LineStationComponent[] {
  const s = ctx.stage(stageId);
  if (s.kind === "mode") return [];
  const hostGrp = ctx.group(ctx.f, s.name);
  const onElements = ctx.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS"]);
  if (!onElements) return [];
  const ndm = ctx.inferSpatialDim();
  const found = new Set<LineStationComponent>();
  // The section stations' xi is checked here, at open, as a read would place them: the app's
  // per-step reads pass no warningsOut, so an evenly spaced fallback or a refusal is said here (#2472).
  const modelElements = ctx.optionalSubgroup(hostGrp, ["MODEL", "ELEMENTS"]);
  for (const token of onElements.keys()) {
    const rank = tokenRank(token);
    if (rank === null) continue;
    const tokenGrp = ctx.optionalGroup(onElements, token);
    if (!tokenGrp) {
      warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
      continue;
    }
    for (const key of tokenGrp.keys()) {
      const bucket = ctx.optionalGroup(tokenGrp, key);
      if (!bucket) {
        warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
        continue;
      }
      const parsed = ctx.parseBucketBlocks(bucket);
      if ("reason" in parsed) {
        warningsOut?.push(unreadableBucketWarning(token, key, parsed.reason));
        continue;
      }
      const { blocks, width } = parsed;
      if (rank >= 1 && blocks.some((b) => b.level === 2)) {
        warningsOut?.push(unreadableBucketWarning(token, key, `${bucket.path} has section-level blocks (LEVELS == 2) under element-level token ${token}`));
        continue;
      }
      const gate = localForce2dGate(key, blocks, width, token, ndm);
      if (!gate.ok) {
        warningsOut?.push(`${gate.reason} Its line stations are left out.`);
        continue;
      }
      const elementStations = new Map<LineStationComponent, number[]>();
      const sectionComps = new Set<LineStationComponent>();
      for (const b of blocks) {
        for (const name of b.compNames) {
          if (b.level === 2 && rank === 0) {
            const c = sectionComponentOf(name, token, ndm);
            if (c !== null) sectionComps.add(c);
          } else if (b.level === 0 && rank >= 1) {
            const bc = elementStationComponentOf(name, token, gate.alias2d);
            if (bc !== null) {
              const list = elementStations.get(bc.component);
              const st = bc.station ?? 1;
              if (!list) elementStations.set(bc.component, [st]);
              else if (!list.includes(st)) list.push(st);
            }
          }
        }
      }
      const sectionWarnings = new Set<string>();
      try {
        for (const comp of sectionComps) {
          const warning = sectionStations(ctx, blocks, comp, key, token, ndm, modelElements)?.warning ?? null;
          if (warning !== null) sectionWarnings.add(warning);
        }
        for (const comp of sectionComps) found.add(comp);
        for (const warning of sectionWarnings) warningsOut?.push(warning);
      } catch (e) {
        if (!(e instanceof LadrunoError)) throw e;
        warningsOut?.push(`${e.message} The line stations of section bucket ${JSON.stringify(key)} are left out.`);
      }
      for (const [comp, stations] of elementStations) {
        stations.sort((a, b) => a - b);
        if (token === "basicForce" || token === "basicForces") {
          const refusal = basicForceRefusal(key, comp, stations);
          if (refusal !== null) {
            warningsOut?.push(refusal);
            continue;
          }
        }
        if (stations.length > 2) warningsOut?.push(`${token} bucket ${JSON.stringify(key)}: ${JSON.stringify(comp)} has ${stations.length} element-level stations and the file records no position for them, so they are drawn evenly spaced along the beam (xi = linspace(-1, 1)).`);
        found.add(comp);
      }
    }
  }
  // A stage with line stations attaches MODEL/LOCAL_AXES to them: a group a read would not take warns here, at open (#2336).
  const modelLa = found.size > 0 ? ctx.optionalSubgroup(hostGrp, ["MODEL", "LOCAL_AXES"]) : null;
  if (modelLa) warnModelLocalAxes(modelLa, ctx.localAxesReads(warningsOut));
  return LINE_STATION_COMPONENTS.filter((c) => found.has(c));
}

/**
 * Read a line-station slab from `stageId` for `component` (either all steps, a
 * single `step`, or a `stepRange: [k0, k1)` hyperslab), applying the rank 0 >
 * rank 1 > rank 2 > rank 3 per-element source precedence and `local_force_station_signs`.
 */
export function readLineStations(
  ctx: LineStationReads,
  stageId: string,
  component: string,
  options?: LineStationReadOptions,
): LadrunoLineStationSlab {
  const s = ctx.stage(stageId);
  if (s.kind === "mode") {
    throw new LadrunoError("argument", `${ctx.index.path}: stage ${stageId} is a mode stage; it holds mode shapes at nodes only, so line-station component ${JSON.stringify(component)} cannot be read from it`);
  }
  const canon = normalizeLineStationComponent(component);
  if (!canon) {
    throw new LadrunoError("argument", `unknown line-station component ${JSON.stringify(component)}; expected one of ${LINE_STATION_COMPONENTS.join(", ")}`);
  }
  const step = options?.step;
  const stepRange = options?.stepRange;
  if (step !== undefined) checkStep(s, step, LadrunoError);
  if (stepRange !== undefined) {
    const [k0, k1] = stepRange;
    if (!Number.isInteger(k0) || !Number.isInteger(k1) || k0 < 0 || k1 > s.nSteps || k0 >= k1) {
      throw new LadrunoError("argument", `steps ${k0}..${k1} are not a range inside stage ${s.id} (0..${s.nSteps})`);
    }
  }
  const hostGrp = ctx.group(ctx.f, s.name);
  const onElements = ctx.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS"]);
  if (!onElements || onElements.keys().length === 0) {
    throw new LadrunoError(
      "layout",
      `No element results in ${ctx.index.path} (stage ${stageId}): RESULTS/ON_ELEMENTS is ${onElements ? "empty" : "absent"}, so line-station component ${JSON.stringify(component)} cannot be read`,
    );
  }
  const modelElements = ctx.optionalSubgroup(hostGrp, ["MODEL", "ELEMENTS"]);
  const ndm = ctx.inferSpatialDim();
  // The id lookups below are sorted typed arrays, never a Set sized by the element count (V8 caps one at 2^24 entries).
  const filterIds = options?.elementIds ? sortedUniqueIds(Array.from(options.elementIds, Number)) : null;

  interface BucketPart {
    rank: 0 | 1 | 2 | 3;
    /** values per element: each entry is (nStepsRead * nSt) for one element */
    perElement: ElementStations[];
    nStepsRead: number;
  }
  const found: BucketPart[] = [];
  const nStepsTotal = s.nSteps;
  const sliceRange: readonly [number, number] | undefined =
    step !== undefined ? [step, step + 1] : stepRange;
  const nStepsRead = sliceRange !== undefined ? sliceRange[1] - sliceRange[0] : nStepsTotal;

  // Pass 1: Rank 0 (section.*, LEVELS == 2) buckets that actually resolve `canon`.
  const sectionIds: Float64Array[] = [];
  for (const token of onElements.keys()) {
    const baseRank = tokenRank(token);
    if (baseRank !== 0) continue;
    const tokenGrp = ctx.optionalGroup(onElements, token);
    if (!tokenGrp) {
      options?.warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
      continue;
    }
    for (const key of tokenGrp.keys()) {
      const bucket = ctx.optionalGroup(tokenGrp, key);
      if (!bucket) {
        options?.warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
        continue;
      }
      const parsed = ctx.parseBucketBlocks(bucket);
      if ("reason" in parsed) {
        options?.warningsOut?.push(unreadableBucketWarning(token, key, parsed.reason));
        continue;
      }
      if (!parsed.blocks.some((b) => b.level === 2 && b.multiplicity > 0 && b.compNames.some((n) => sectionComponentOf(n, token, ndm) === canon))) {
        continue;
      }
      sectionIds.push(parsed.ids);
      const part = readSectionBucketStations(ctx, parsed, canon, key, token, ndm, modelElements, filterIds, sliceRange, nStepsTotal, options?.warningsOut);
      if (part) found.push({ rank: 0, perElement: part, nStepsRead });
    }
  }

  const sectionServed = sortedUniqueIds(concatIds(sectionIds));

  // Pass 2: Rank 1..3 (localForce, basicForce, axialForce) buckets.
  for (const token of onElements.keys()) {
    const baseRank = tokenRank(token);
    if (baseRank === null || baseRank === 0) continue;
    const tokenGrp = ctx.optionalGroup(onElements, token);
    if (!tokenGrp) {
      options?.warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
      continue;
    }
    for (const key of tokenGrp.keys()) {
      const bucket = ctx.optionalGroup(tokenGrp, key);
      if (!bucket) {
        options?.warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
        continue;
      }
      const parsed = ctx.parseBucketBlocks(bucket);
      if ("reason" in parsed) {
        options?.warningsOut?.push(unreadableBucketWarning(token, key, parsed.reason));
        continue;
      }
      const hasLevel2 = parsed.blocks.some((b) => b.level === 2);
      if (hasLevel2) {
        options?.warningsOut?.push(unreadableBucketWarning(token, key, `${bucket.path} has section-level blocks (LEVELS == 2) under element-level token ${token}`));
        continue;
      }
      const part = readElementBucketStations(
        parsed,
        canon,
        key,
        token,
        baseRank as 1 | 2 | 3,
        ndm,
        filterIds,
        sectionServed,
        sliceRange,
        nStepsTotal,
        options?.warningsOut,
      );
      if (part) found.push({ rank: baseRank as 1 | 2 | 3, perElement: part, nStepsRead });
    }
  }

  // Per-element rank precedence: rank 0 > rank 1 > rank 2 > rank 3; in one rank, the first bucket that holds the element.
  const ordered = ([0, 1, 2, 3] as const).flatMap((rank) => found.filter((part) => part.rank === rank));
  const taken = firstListing(ordered.map((part) => Float64Array.from(part.perElement, (e) => e.eid)));
  const chosen = ordered.flatMap((part, k) => part.perElement.filter((_, i) => taken[k]![i] === 1));

  const timeSlice =
    step !== undefined
      ? new Float64Array([s.time[step] ?? 0])
      : stepRange !== undefined
        ? s.time.slice(stepRange[0], stepRange[1])
        : s.time;
  if (chosen.length === 0) {
    return {
      component: canon,
      values: new Float64Array(0),
      nSteps: nStepsRead,
      nStationsTotal: 0,
      elementIndex: new Float64Array(0),
      stationNaturalCoord: new Float64Array(0),
      time: timeSlice,
      localAxesQuaternion: null,
      localAxesZRec: null,
      localAxesSources: null,
      elementNodes: null,
    };
  }

  const nStationsTotal = chosen.reduce((acc, e) => acc + e.nSt, 0);
  const values = new Float64Array(nStepsRead * nStationsTotal);
  const elementIndex = new Float64Array(nStationsTotal);
  const stationNaturalCoord = new Float64Array(nStationsTotal);
  let colOffset = 0;
  for (const elem of chosen) {
    for (let st = 0; st < elem.nSt; st++) {
      const col = colOffset + st;
      elementIndex[col] = elem.eid;
      stationNaturalCoord[col] = elem.xi[st]!;
    }
    for (let t = 0; t < nStepsRead; t++) {
      const srcBase = t * elem.nSt;
      const dstBase = t * nStationsTotal + colOffset;
      for (let st = 0; st < elem.nSt; st++) {
        values[dstBase + st] = elem.values[srcBase + st]!;
      }
    }
    colOffset += elem.nSt;
  }

  const elementNodes = stationElementNodes(ctx, modelElements, elementIndex);
  const { localAxesQuaternion, localAxesZRec, localAxesSources } = stationLocalAxes(ctx.readLocalAxes(stageId, { step, warningsOut: options?.warningsOut }), elementIndex);
  return {
    component: canon,
    values,
    nSteps: nStepsRead,
    nStationsTotal,
    elementIndex,
    stationNaturalCoord,
    time: timeSlice,
    localAxesQuaternion,
    localAxesZRec,
    localAxesSources,
    elementNodes,
  };
}

/** Convenience single-step line-station read at `step`. */
export function readLineStationStep(
  ctx: LineStationReads,
  stageId: string,
  component: string,
  step: number,
  options?: { elementIds?: ArrayLike<number>; warningsOut?: string[]; skipCompanion?: boolean },
): LadrunoLineStationStep {
  const slab = ctx.readLineStations(stageId, component, { ...options, step });
  let companionStep: LadrunoLineStationStep | null | undefined;
  const companionComp =
    slab.component === "Mz"
      ? "Vy"
      : slab.component === "My"
        ? "Vz"
        : slab.component === "Vy"
          ? "Mz"
          : slab.component === "Vz"
            ? "My"
            : null;
  if (companionComp !== null && !options?.skipCompanion) {
    try {
      const compSlab = ctx.readLineStations(stageId, companionComp, {
        ...(options?.elementIds ? { elementIds: options.elementIds } : {}),
        step,
      });
      if (compSlab.elementIndex.length > 0) {
        companionStep = {
          component: compSlab.component,
          values: compSlab.values,
          elementIndex: compSlab.elementIndex,
          stationNaturalCoord: compSlab.stationNaturalCoord,
          time: compSlab.time[0] ?? 0,
          localAxesQuaternion: compSlab.localAxesQuaternion,
          localAxesZRec: compSlab.localAxesZRec,
          localAxesSources: compSlab.localAxesSources,
          elementNodes: compSlab.elementNodes ?? null,
        };
      }
    } catch {
      companionStep = null;
    }
  }
  return {
    component: slab.component,
    values: slab.values,
    elementIndex: slab.elementIndex,
    stationNaturalCoord: slab.stationNaturalCoord,
    time: slab.time[0] ?? 0,
    localAxesQuaternion: slab.localAxesQuaternion,
    localAxesZRec: slab.localAxesZRec,
    localAxesSources: slab.localAxesSources,
    elementNodes: slab.elementNodes ?? null,
    ...(companionStep !== undefined ? { companionStep } : {}),
  };
}

/**
 * The first natural coordinate of each GP_PARAM row of the bucket's element group
 * (`modelGroupFor`) as line-station xi, or null when the group has none. A missing
 * or unknown PARAM_DOMAIN, or a row that is not a finite xi in [-1, 1], is refused
 * (reader/ladrunoGauss.ts `lineGpParamXi`).
 */
function gpParamFor(ctx: LineStationReads, modelElements: LGroup | null, bucketKey: string): { path: string; xi: Float64Array } | null {
  const grp = modelGroupFor(modelElements, bucketKey, (n) => ctx.optionalGroup(modelElements!, n));
  const quad = grp ? ctx.optionalGroup(grp, "QUADRATURE") : null;
  if (!grp || !quad || !quad.keys().includes("GP_PARAM")) return null;
  const ds = ctx.dataset(quad, "GP_PARAM");
  const shape = ds.shape ?? [];
  const cols = shape.length === 2 ? shape[1]! : 1;
  const nRows = shape[0] ?? 0;
  if (nRows === 0 || cols === 0) return null;
  const raw = toFloat64(ds.value, ds.path, LadrunoError);
  const firstCol = cols === 1 ? raw : Float64Array.from({ length: nRows }, (_, i) => raw[i * cols]!);
  const rows = { path: ds.path, group: grp.path, paramDomain: ctx.optionalText(grp, "PARAM_DOMAIN"), xi: firstCol };
  return { path: ds.path, xi: lineGpParamXi(rows, (m) => new LadrunoError("layout", `${ctx.f.filename}: ${m}`)) };
}

/**
 * Solver end nodes `[iNode, jNode]` per station row from `MODEL/ELEMENTS/<group>/CONNECTIVITY`
 * (`[eid, iNode, ..., jNode]`), or null when `MODEL/ELEMENTS` records none for `elementIndex`.
 */
function stationElementNodes(ctx: LineStationReads, modelElements: LGroup | null, elementIndex: Float64Array): Float64Array | null {
  if (!modelElements || elementIndex.length === 0) return null;
  const ids = sortedUniqueIds(elementIndex);
  const endNodes = new Float64Array(ids.length * 2).fill(Number.NaN);
  let anyFound = false;
  for (const k of modelElements.keys()) {
    const grp = ctx.optionalGroup(modelElements, k);
    const ds = grp ? ctx.optionalDataset(grp, "CONNECTIVITY") : null;
    const shape = ds?.shape ?? [];
    if (!ds || shape.length !== 2 || shape[0]! <= 0 || shape[1]! < 3 || ds.metadata.type !== H5T_INTEGER) continue;
    const [nRows, cols] = [shape[0]!, shape[1]!];
    const raw = ctx.intsAsNumbers(ds);
    for (let r = 0; r < nRows; r++) {
      const idx = rowOf(ids, raw[r * cols]!);
      if (idx < 0) continue;
      endNodes[idx * 2] = raw[r * cols + 1]!;
      endNodes[idx * 2 + 1] = raw[r * cols + cols - 1]!;
      anyFound = true;
    }
  }
  if (!anyFound) return null;
  const out = new Float64Array(elementIndex.length * 2).fill(Number.NaN);
  for (let c = 0; c < elementIndex.length; c++) {
    const idx = rowOf(ids, elementIndex[c]!);
    if (idx >= 0) {
      out[c * 2] = endNodes[idx * 2]!;
      out[c * 2 + 1] = endNodes[idx * 2 + 1]!;
    }
  }
  return out;
}

/**
 * The DATA column and xi of each section station of `component` in a LEVELS == 2
 * bucket, sorted by xi, and the warning when they are evenly spaced (null when
 * no block carries `component`).
 */
function sectionStations(
  ctx: LineStationReads,
  blocks: readonly BucketBlock[],
  component: LineStationComponent,
  bucketKey: string,
  token: string,
  ndm: number | null,
  modelElements: LGroup | null,
): { cols: number[]; xi: Float64Array; warning: string | null } | null {
  const stationEntries: { gid: number; col: number; seq: number }[] = [];
  let seqIdx = 0;
  for (const b of blocks) {
    if (b.level !== 2 || b.multiplicity <= 0) continue;
    for (let off = 0; off < b.compNames.length; off++) {
      if (sectionComponentOf(b.compNames[off]!, token, ndm) === component) {
        if (b.multiplicity > 1) {
          for (let gp = 0; gp < b.multiplicity; gp++) {
            stationEntries.push({
              gid: seqIdx + gp,
              col: b.colStart + gp * b.compNames.length + off,
              seq: seqIdx + gp,
            });
          }
          seqIdx += b.multiplicity;
        } else {
          stationEntries.push({
            gid: b.gaussId,
            col: b.colStart + off,
            seq: seqIdx,
          });
          seqIdx++;
        }
        break;
      }
    }
  }
  if (stationEntries.length === 0) return null;
  const gpParam = gpParamFor(ctx, modelElements, bucketKey);
  const nSt = stationEntries.length;
  const distinctNonNegGids =
    stationEntries.every((s) => s.gid >= 0) &&
    new Set(stationEntries.map((s) => s.gid)).size === nSt;
  // Order stations by ascending GAUSS_ID when all GAUSS_IDs are non-negative and distinct; otherwise keep block order.
  const orderedEntries = [...stationEntries].sort((a, b) =>
    distinctNonNegGids ? a.gid - b.gid : a.seq - b.seq,
  );
  const cls = classNameOfBucket(bucketKey) || bucketKey;
  const placed = sectionStationXi(bucketKey, orderedEntries.map((s) => s.gid), distinctNonNegGids, gpParam, `QUADRATURE/GP_PARAM on the ${JSON.stringify(cls)} MODEL/ELEMENTS group`, token);
  const rawStations = orderedEntries.map((entry, sIdx) => ({ col: entry.col, xi: placed.xi[sIdx]! }));
  // Sort stations by ascending xi so GP_PARAM order is always respected left-to-right.
  rawStations.sort((a, b) => a.xi - b.xi);
  return { cols: rawStations.map((s) => s.col), xi: Float64Array.from(rawStations.map((s) => s.xi)), warning: placed.warning };
}

function readSectionBucketStations(
  ctx: LineStationReads,
  parsed: ParsedBucket,
  component: LineStationComponent,
  bucketKey: string,
  token: string,
  ndm: number | null,
  modelElements: LGroup | null,
  filterIds: Float64Array | null,
  sliceRange: readonly [number, number] | undefined,
  nStepsTotal: number,
  warningsOut?: string[],
): ElementStations[] | null {
  const selectedRows: { row: number; eid: number }[] = [];
  for (let row = 0; row < parsed.ids.length; row++) {
    const eid = parsed.ids[row]!;
    if (!filterIds || rowOf(filterIds, eid) >= 0) selectedRows.push({ row, eid });
  }
  if (selectedRows.length === 0) return null;

  const stations = sectionStations(ctx, parsed.blocks, component, bucketKey, token, ndm, modelElements);
  if (stations === null) return null;
  if (stations.warning !== null) warningsOut?.push(stations.warning);
  return sliceElementStationColumns(parsed.dataDs, parsed.ids.length, parsed.width, selectedRows, stations.cols, stations.xi, null, sliceRange, nStepsTotal);
}

function readElementBucketStations(
  parsed: ParsedBucket,
  component: LineStationComponent,
  bucketKey: string,
  token: string,
  rank: 1 | 2 | 3,
  ndm: number | null,
  filterIds: Float64Array | null,
  sectionServed: Float64Array,
  sliceRange: readonly [number, number] | undefined,
  nStepsTotal: number,
  warningsOut?: string[],
): ElementStations[] | null {
  const selectedRows: { row: number; eid: number }[] = [];
  for (let row = 0; row < parsed.ids.length; row++) {
    const eid = parsed.ids[row]!;
    if (!filterIds || rowOf(filterIds, eid) >= 0) selectedRows.push({ row, eid });
  }
  const gate = localForce2dGate(bucketKey, parsed.blocks, parsed.width, token, ndm);
  if (!gate.ok) {
    if (selectedRows.length > 0) {
      const bare = selectedRows.map((r) => r.eid).filter((eid) => rowOf(sectionServed, eid) < 0);
      if (bare.length > 0) {
        throw new LadrunoError(
          "layout",
          `${gate.reason} (requested element(s) [${bare.slice(0, 10).join(", ")}] are in this bucket, with no section stations for ${JSON.stringify(component)})`,
        );
      }
    }
    return null;
  }

  const stationToCol = new Map<number, number>();
  for (const b of parsed.blocks) {
    if (b.level !== 0) continue;
    for (let off = 0; off < b.compNames.length; off++) {
      const bc = elementStationComponentOf(b.compNames[off]!, token, gate.alias2d);
      if (bc === null || bc.component !== component) continue;
      const st = bc.station ?? 1;
      stationToCol.set(st, b.colStart + off);
    }
  }
  if (stationToCol.size === 0 || selectedRows.length === 0) return null;

  const stations = [...stationToCol.keys()].sort((a, b) => a - b);
  if (rank === 2) {
    const refusal = basicForceRefusal(bucketKey, component, stations);
    if (refusal !== null) {
      warningsOut?.push(refusal);
      return null;
    }
  }
  const nSt = stations.length;
  const cols = stations.map((st) => stationToCol.get(st)!);
  const xi = evenlySpacedXi(nSt);
  if (nSt > 2) warningsOut?.push(`${token} bucket ${JSON.stringify(bucketKey)}: ${JSON.stringify(component)} has ${nSt} element-level stations [${stations.join(", ")}] and the file records no position for them, so they are drawn evenly spaced along the beam (xi = linspace(-1, 1)).`);
  const signs = (rank === 1 || rank === 2) && nSt === 2 ? (LOCAL_FORCE_STATION_SIGNS[component] ?? null) : null;
  return sliceElementStationColumns(parsed.dataDs, parsed.ids.length, parsed.width, selectedRows, cols, xi, signs, sliceRange, nStepsTotal);
}

function sliceElementStationColumns(
  dataDs: LDataset,
  nElementsInBucket: number,
  width: number,
  selectedRows: readonly { row: number; eid: number }[],
  cols: readonly number[],
  xi: Float64Array,
  signs: readonly [number, number] | null,
  sliceRange: readonly [number, number] | undefined,
  nStepsTotal: number,
): ElementStations[] {
  const nSt = cols.length;
  const nStepsRead = sliceRange !== undefined ? sliceRange[1] - sliceRange[0] : nStepsTotal;
  const raw =
    sliceRange !== undefined
      ? toFloat64(dataDs.slice([[sliceRange[0], sliceRange[1]], [], []]), dataDs.path, LadrunoError)
      : toFloat64(dataDs.value, dataDs.path, LadrunoError);
  const elemStride = width;
  const stepStride = nElementsInBucket * width;

  return selectedRows.map(({ row, eid }) => {
    const values = new Float64Array(nStepsRead * nSt);
    for (let t = 0; t < nStepsRead; t++) {
      const base = t * stepStride + row * elemStride;
      for (let s = 0; s < nSt; s++) {
        let v = raw[base + cols[s]!]!;
        if (signs) v *= signs[s]!;
        values[t * nSt + s] = v;
      }
    }
    return { eid, nSt, xi, values };
  });
}
