// Read a partitioned `.ladruno` run as one file (ADR 0122 slice 8, #2188).
//
// An OpenSeesMP run writes one file per rank, `<stem>.part-<N>.ladruno`, N 0-indexed
// and contiguous from 0 (fork schema "File identity", D5), each with the manifest
// INFO@PARTITIONED, PARTITION_ID and NUM_PARTITIONS (§2). This module opens every
// part of the set the opened part belongs to (reader/ladruno.ts `openLadruno`
// with `part`), checks that they are one run, and answers the reads main makes of
// a LadrunoFile, over one logical node index. It is the app's port of Python's
// `_ladruno_multi.LadrunoMultiPartitionReader` node stitch.
//
// Rules this file keeps:
// - the whole set or nothing: a missing part, a part past NUM_PARTITIONS, parts
//   whose NUM_PARTITIONS disagree, or a PARTITION_ID that is not the file's own
//   index refuses the set, naming the indices; a partial set is never read; parts
//   whose INFO@RUN_ID differ are refused under Python's rule (`_validate_part_set`);
//   parts whose spatial dimension (INFO@SPATIAL_DIM, else the coordinate width)
//   differs are refused, each part's value named (#2245);
// - every part has the same stages, kinds and TIME axis; a part with a shorter
//   step axis (one still being written) refuses the set, and the common prefix is
//   never read;
// - the node index is the sorted union of the parts' node ids, so a node on a
//   partition interface appears once. Each nodal result's PARTITION_REDUCTION
//   (§7.1) says how its copies combine: NONE keeps the first part's copy, SUM adds
//   the copies in part order. A result with no PARTITION_REDUCTION, a value outside
//   the §7.1 table, UNSUPPORTED, parts that disagree, or a result some part does not
//   record, is refused by name in `NodalInfo.refused`, never assumed NONE. A read
//   reads each part once for all the asked components and stitches in memory (#2297);
// - pairing: the set's lineage is the parts' PROVENANCE `model_hash` and `fem_hash`
//   only when every part carries the same both (§7b.1 "Partitioned sets"); an
//   unstamped part, or parts that disagree, leave the set unpaired, with the part
//   indices named;
// - Gauss points and line stations are not stitched: they are listed in `unread`.
//   Layer groups (reader/ladrunoLayers.ts, layered shells) are: elements live on one
//   rank, so a group is its parts' rows end to end, in part order, from the parts that
//   hold it (a rank may hold none: a header bucket of one section type on one rank).
//   The parts that hold a group must agree on its Gauss points, layers, components and
//   natural coordinates; otherwise, or when one of them refuses it, the stitched group
//   is refused by name. Its geometry is the parts' end to end, or absent when any part's is;
// - the set's element-id verdict is verified only when every part's is (each part's
//   INFO/PROVENANCE@element_index_space = "fem"); otherwise it names the first part that is not;
// - each element lives on one rank (#2316): an element id that the Gauss buckets of
//   one result hold in two part files refuses the set, naming both parts. Each part
//   already refused an id twice in one of its tokens at its own open
//   (reader/ladrunoElements.ts). A node in two parts is legal (an interface node).
//
// Browser-safe: no Node import. The directory listing is the caller's (`list`).

import { uniqueElementIds, type IdList } from "./ladrunoChecks.ts";
import { parseVariantGroup, variantGroupsOf } from "./layerVariants.ts";
import type { ElementIndexVerdict } from "./ladrunoElements.ts";
import { LadrunoError, openLadruno, partFileOf, type LadrunoFile, type LadrunoIndex, type LadrunoLineage, type LadrunoLineStationSlab, type LadrunoLineStationStep, type LadrunoMode, type LineStationComponent } from "./ladruno.ts";
import type { ElementIds, LayerGroupInfo, NodalInfo, ResultsH5, StageInfo } from "./results.ts";

/** Arrays end to end. */
function concat(parts: readonly Float64Array[]): Float64Array {
  const out = new Float64Array(parts.reduce((a, x) => a + x.length, 0));
  let o = 0;
  for (const x of parts) {
    out.set(x, o);
    o += x.length;
  }
  return out;
}

/** The §7.1 values a stitch combines; UNSUPPORTED is in the table, and refused. */
export const PARTITION_REDUCTIONS = ["NONE", "SUM", "UNSUPPORTED"] as const;
type Reduction = "NONE" | "SUM";

/** Why no element result of a part set is read. */
export const PART_SET_ELEMENTS_UNREAD = "element results of a partitioned .ladruno set are not stitched by this version (ADR 0122 slice 8 stitches nodal results)";

const splitPath = (path: string): { dir: string; base: string } => {
  const cut = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  return { dir: cut < 0 ? "" : path.slice(0, cut + 1), base: path.slice(cut + 1) };
};

/** The stem and index of a part file's name (reader/ladruno.ts `partFileOf`, the one rule), or null when `path` is not one. */
export function partOf(path: string): { dir: string; stem: string; index: number } | null {
  const { dir, base } = splitPath(path);
  const m = partFileOf(base);
  return m ? { dir, stem: m.stem, index: m.index } : null;
}

/**
 * The part files of `stem` among the base `names`, in listing order: `partFileOf`, and the
 * stem compared exactly on every platform (owner ruling on #3171, 2026-12-06), so
 * `Model.part-1.ladruno` is no part of `model` even where the file system folds case.
 * `partSiblings` and main/pairing.ts `partSlot` both find a set's parts through this.
 */
export function partsOfStem(names: readonly string[], stem: string): { index: number; name: string }[] {
  const out: { index: number; name: string }[] = [];
  for (const name of names) {
    const m = partFileOf(name);
    if (m && m.stem === stem) out.push({ index: m.index, name });
  }
  return out;
}

/**
 * The part files among `names` whose stem is `stem` in another case only. They are never
 * `stem`'s parts (`partsOfStem`); a refusal names them, so a path typed in another case than
 * the disk's says which spelling to open (owner ruling on #3171: "the error says so").
 */
export function partsOfOtherCase(names: readonly string[], stem: string): { index: number; name: string }[] {
  const low = stem.toLowerCase();
  const out: { index: number; name: string }[] = [];
  for (const name of names) {
    const m = partFileOf(name);
    if (m && m.stem !== stem && m.stem.toLowerCase() === low) out.push({ index: m.index, name });
  }
  return out;
}

/**
 * Every `<stem>.part-<N>.ladruno` beside `path` (the same stem, `partsOfStem`), by index. `list(dir)` names the
 * directory's files. A path the listing lacks under its own spelling, beside parts of its stem in another case, is
 * refused naming them: a case-folding disk opens it, but its stem is not theirs (#3171).
 */
export function partSiblings(path: string, list: (dir: string) => readonly string[]): { index: number; path: string }[] {
  const me = partOf(path);
  if (!me) throw new LadrunoError("argument", `${path} is not a <stem>.part-<N>.ladruno file`);
  const names = list(me.dir === "" ? "." : me.dir);
  const base = path.slice(me.dir.length);
  const other = names.includes(base) ? [] : partsOfOtherCase(names, me.stem);
  if (other.length > 0) {
    throw new LadrunoError(
      "argument",
      `${base}: the directory holds this set's parts as ${other.map((o) => o.name).join(", ")}, not under this spelling; a part's stem compares exactly (#3171), so open the file with the case on disk`,
    );
  }
  const found = partsOfStem(names, me.stem).map(({ index, name }) => ({ index, path: `${me.dir}${name}` }));
  found.sort((a, b) => a.index - b.index);
  for (let i = 1; i < found.length; i++) {
    if (found[i]!.index === found[i - 1]!.index) {
      throw new LadrunoError("layout", `${me.stem}: two files are part ${found[i]!.index} (${baseOf(found[i - 1]!.path)}, ${baseOf(found[i]!.path)})`);
    }
  }
  return found;
}

const baseOf = (p: string): string => splitPath(p).base;
const listing = (items: readonly (readonly [string, unknown])[]): string => items.map(([n, v]) => `${n} = ${String(v)}`).join(", ");
const indexList = (xs: readonly number[]): string => xs.join(", ");

/** Open the part set `path` belongs to (any one of its parts). Every refusal names the parts. */
export function openLadrunoSet(h5: ResultsH5, path: string, list: (dir: string) => readonly string[]): LadrunoPartSet {
  const me = partOf(path);
  if (!me) throw new LadrunoError("argument", `${path} is not a <stem>.part-<N>.ladruno file`);
  const sibs = partSiblings(path, list);
  // The opened part leads the set: a listing that lacks it under this name reads no set, and never an empty one.
  if (!sibs.some((s) => s.path === path)) {
    throw new LadrunoError("argument", `${baseOf(path)} is not in its directory's listing under that name, so its part set is not read`);
  }
  const parts: LadrunoFile[] = [];
  try {
    for (const s of sibs) parts.push(openLadruno(h5, s.path, { part: true }));
    return new LadrunoPartSet(path, me.stem, sibs.map((s) => s.index), parts);
  } catch (err) {
    for (const p of parts) p.close();
    throw err;
  }
}

/** One nodal component of the set: each part's column, and how the copies combine. */
interface Stitch {
  reduction: Reduction;
}

/** Each part's node positions in the set's index, per stage. */
interface StageMap {
  /** for part j, the union column of its i-th node */
  pos: Int32Array[];
  /** for part j, 1 where its i-th row is the copy a NONE stitch keeps (the node is in no earlier part) */
  first: Uint8Array[];
  n: number;
}

export class LadrunoPartSet {
  readonly index: LadrunoIndex;
  /** the part files, in index order */
  readonly paths: string[];
  private readonly parts: LadrunoFile[];
  private readonly names: string[];
  private readonly maps = new Map<string, StageMap>();
  private readonly stitches = new Map<string, Map<string, Stitch>>();
  /** per stage, each stitched layer group's parts (indices into `parts`), in part order */
  private readonly layerParts = new Map<string, Map<string, number[]>>();

  constructor(path: string, stem: string, indices: readonly number[], parts: LadrunoFile[]) {
    this.parts = parts;
    this.paths = parts.map((p) => p.index.path);
    this.names = this.paths.map(baseOf);
    this.checkManifest(stem, indices);
    this.checkSpatialDim(stem);
    const p0 = parts[0]!.index;
    const warnings: string[] = [];
    parts.forEach((p, j) => warnings.push(...p.index.warnings.map((w) => `${this.names[j]}: ${w}`)));
    this.checkStages();
    this.checkElementIds(stem);
    const stages = p0.stages.map((s) => this.stitchStage(s.id));
    const { lineage, reason } = this.lineage();
    const units = parts.every((p) => p.index.units === p0.units) ? p0.units : null;
    if (units === null && parts.some((p) => p.index.units !== null)) {
      warnings.push(`the parts declare different units (${listing(parts.map((p, j) => [this.names[j]!, p.index.units]))}); the set declares none`);
    }
    this.index = {
      ...p0,
      path,
      stages,
      modes: p0.modes.map((m) => ({ ...m })),
      lineage,
      lineageReason: reason,
      units,
      partition: null,
      warnings,
    };
  }

  /** What a re-open compares: every part's INFO/PROVENANCE as read, in index order. */
  identity(): string {
    return `parts:${JSON.stringify(this.parts.map((p) => p.index.provenance))}`;
  }

  close(): void {
    for (const p of this.parts) p.close();
  }

  stage(id: string): StageInfo {
    const s = this.index.stages.find((x) => x.id === id);
    if (!s) throw new LadrunoError("argument", `no stage ${JSON.stringify(id)}; stages: ${this.index.stages.map((x) => x.id).join(", ")}`);
    return s;
  }

  mode(stageId: string): LadrunoMode | null {
    this.stage(stageId);
    return this.index.modes.find((m) => m.stageId === stageId) ?? null;
  }

  /** One array per entry of `components`, each (N,) over the set's node index at `step`. */
  readNodalStep(stageId: string, components: readonly string[], step: number): Float64Array[] {
    const s = this.stage(stageId);
    if (!Number.isInteger(step) || step < 0 || step >= s.nSteps) throw new LadrunoError("argument", `step ${step} is outside stage ${s.id} (0..${s.nSteps - 1})`);
    return this.readNodalRows(stageId, components, step, step + 1);
  }

  /**
   * Steps `k0` to `k1` (exclusive) of each entry of `components`: ((k1 - k0) * N,), step-major,
   * over the set's node index. Every component is checked before any read. Then each part is
   * read once for all of `components` (one hyperslab per DATA, #2270), in part order, and its
   * columns are scattered here (#2297): NONE keeps the first part's copy of an interface node,
   * SUM adds the copies in part order, starting from 0.
   */
  readNodalRows(stageId: string, components: readonly string[], k0: number, k1: number): Float64Array[] {
    const s = this.stage(stageId);
    if (!Number.isInteger(k0) || !Number.isInteger(k1) || k0 < 0 || k1 > s.nSteps || k0 >= k1) {
      throw new LadrunoError("argument", `steps ${k0}..${k1} are not a range inside stage ${s.id} (0..${s.nSteps})`);
    }
    const map = this.maps.get(s.id)!;
    const sums = components.map((c) => {
      const st = this.stitches.get(s.id)?.get(c);
      if (!st) throw new LadrunoError("argument", `stage ${s.id} of the part set has no component ${JSON.stringify(c)}; it has ${s.nodes?.components.join(", ") || "none"}`);
      return st.reduction === "SUM";
    });
    const T = k1 - k0;
    const out = components.map(() => new Float64Array(T * map.n));
    if (components.length === 0) return out;
    this.parts.forEach((part, j) => {
      const rows = part.readNodalRows(s.id, components, k0, k1);
      const pos = map.pos[j]!;
      const first = map.first[j]!;
      const nj = pos.length;
      rows.forEach((r, c) => {
        if (r.length !== T * nj) {
          throw new LadrunoError("layout", `${this.names[j]}: stage ${s.id} ${components[c]} steps ${k0}..${k1} read ${r.length} values, not ${T} step(s) of ${nj} node(s)`);
        }
        const o = out[c]!;
        for (let k = 0; k < T; k++) {
          for (let i = 0; i < nj; i++) {
            const at = k * map.n + pos[i]!;
            if (sums[c]) o[at] = o[at]! + r[k * nj + i]!;
            else if (first[i]) o[at] = r[k * nj + i]!;
          }
        }
      });
    });
    return out;
  }

  elementIndexVerdict(): ElementIndexVerdict {
    for (let j = 0; j < this.parts.length; j++) {
      const v = this.parts[j]!.elementIndexVerdict();
      if (!v.verified) return { verified: false, reason: `${this.names[j]}: ${v.reason}` };
    }
    return { verified: true };
  }

  /** One step of a stitched layer group: its parts' reads end to end, in part order (reader/ladruno.ts `readLayerStep`). */
  readLayerStep(stageId: string, groupId: string, components: readonly string[], layers: readonly number[] | null, step: number): Float64Array {
    return concat(this.layerPartsOf(stageId, groupId).map((j) => this.parts[j]!.readLayerStep(stageId, groupId, components, layers, step)));
  }

  /** A stitched layer group's element rows, in read order: FEM ids only when every part is stamped "fem". */
  layerElementIds(stageId: string, groupId: string): ElementIds {
    const ids = concat(
      this.layerPartsOf(stageId, groupId).map((j) => {
        const e = this.parts[j]!.layerElementIds(stageId, groupId);
        return e.mapping === "fem_eid" ? e.ids : e.rawIndex;
      }),
    );
    const v = this.elementIndexVerdict();
    return v.verified ? { mapping: "fem_eid", sourceType: "ladruno", ids } : { mapping: "unverified", sourceType: "ladruno", reason: v.reason, rawIndex: ids };
  }

  /** A stitched layer group's shell frames: its parts' (reader/ladruno.ts `layerFrames`) end to end, in part order. */
  layerFrames(stageId: string, groupId: string): { quaternions: Float64Array; recorded: Uint8Array } {
    const per = this.layerPartsOf(stageId, groupId).map((j) => this.parts[j]!.layerFrames(stageId, groupId));
    const recorded = new Uint8Array(per.reduce((a, f) => a + f.recorded.length, 0));
    let o = 0;
    for (const f of per) {
      recorded.set(f.recorded, o);
      o += f.recorded.length;
    }
    return { quaternions: concat(per.map((f) => f.quaternions)), recorded };
  }

  private layerPartsOf(stageId: string, groupId: string): number[] {
    const at = this.layerParts.get(this.stage(stageId).id)?.get(groupId);
    if (!at) throw new LadrunoError("argument", `stage ${stageId} has no layer group ${JSON.stringify(groupId)}`);
    return at;
  }

  elementIds(stageId: string, groupId: string): ElementIds {
    // A layer group's variant is read as its stitched layer group (reader/layerVariants.ts); other Gauss groups are not stitched.
    const v = parseVariantGroup(groupId);
    if (v) return this.layerElementIds(stageId, v.layerGroupId);
    // Precondition: a slice that adds line-station, fiber (or any element-result) stitching for part sets must extend checkElementIds to those buckets (#2316 review); today only Gauss buckets are cross-checked.
    throw new LadrunoError("unsupported", `stage ${stageId}, group ${groupId}: ${PART_SET_ELEMENTS_UNREAD}`);
  }

  readGaussStep(stageId: string, groupId: string, component = "", step = 0): Float64Array {
    return this.readGaussRows(stageId, groupId, component, step, step + 1);
  }

  /** A layer group's variant over steps k0..k1: each part's own reduction, the parts end to end within each step. */
  readGaussRows(stageId: string, groupId: string, component = "", k0 = 0, k1 = 0): Float64Array {
    const v = parseVariantGroup(groupId);
    if (!v) {
      // Precondition: a slice that adds line-station, fiber (or any element-result) stitching for part sets must extend checkElementIds to those buckets (#2316 review); today only Gauss buckets are cross-checked.
      throw new LadrunoError("unsupported", `stage ${stageId}, group ${groupId}: ${PART_SET_ELEMENTS_UNREAD}`);
    }
    const reads = this.layerPartsOf(stageId, v.layerGroupId).map((j) => this.parts[j]!.readGaussRows(stageId, groupId, component, k0, k1));
    const T = k1 - k0;
    const per = reads.map((r) => r.length / T);
    const total = per.reduce((a, n) => a + n, 0);
    const out = new Float64Array(T * total);
    for (let t = 0; t < T; t++) {
      let o = t * total;
      reads.forEach((r, j) => {
        out.set(r.subarray(t * per[j]!, (t + 1) * per[j]!), o);
        o += per[j]!;
      });
    }
    return out;
  }

  availableLineStations(stageId: string): LineStationComponent[] {
    this.stage(stageId);
    return [];
  }

  readLineStations(
    stageId: string,
    component: string,
    _options?: { elementIds?: ArrayLike<number>; step?: number; stepRange?: readonly [number, number]; warningsOut?: string[] },
  ): LadrunoLineStationSlab {
    // Precondition: a slice that adds line-station, fiber (or any element-result) stitching for part sets must extend checkElementIds to those buckets (#2316 review); today only Gauss buckets are cross-checked.
    throw new LadrunoError("unsupported", `stage ${stageId}, line stations ${component}: ${PART_SET_ELEMENTS_UNREAD}`);
  }

  readLineStationStep(
    stageId: string,
    component: string,
    _step?: number,
    _options?: { elementIds?: ArrayLike<number>; warningsOut?: string[]; skipCompanion?: boolean },
  ): LadrunoLineStationStep {
    // Precondition: a slice that adds line-station, fiber (or any element-result) stitching for part sets must extend checkElementIds to those buckets (#2316 review); today only Gauss buckets are cross-checked.
    throw new LadrunoError("unsupported", `stage ${stageId}, line stations ${component}: ${PART_SET_ELEMENTS_UNREAD}`);
  }

  // -- the set ----------------------------------------------------------------

  /** One run's parts: one NUM_PARTITIONS, each PARTITION_ID its file's index, every index 0..N-1 present once. */
  private checkManifest(stem: string, indices: readonly number[]): void {
    const counts = this.parts.map((p) => p.index.partition!.count);
    if (new Set(counts).size > 1) {
      throw new LadrunoError("layout", `${stem}.part-<N>.ladruno: the parts disagree on INFO@NUM_PARTITIONS (${listing(this.names.map((n, j) => [n, counts[j]]))}); they are not from one run`);
    }
    const n = counts[0]!;
    const wrongId = this.parts.map((p, j) => [j, p.index.partition!.id] as const).filter(([j, id]) => id !== indices[j]);
    if (wrongId.length) {
      throw new LadrunoError("layout", `${stem}.part-<N>.ladruno: INFO@PARTITION_ID is not the file's own index (${listing(wrongId.map(([j, id]) => [this.names[j]!, id]))})`);
    }
    const missing = Array.from({ length: n }, (_, k) => k).filter((k) => !indices.includes(k));
    const extra = indices.filter((k) => k >= n);
    if (missing.length || extra.length) {
      const what = [missing.length ? `part(s) ${indexList(missing)} missing` : "", extra.length ? `part(s) ${indexList(extra)} past NUM_PARTITIONS` : ""].filter(Boolean).join("; ");
      throw new LadrunoError(
        "layout",
        `${stem}.part-<N>.ladruno: INFO@NUM_PARTITIONS = ${n}, and the directory holds part(s) ${indexList(indices)}: ${what}. A partial set is not read; re-run, or remove the stale part files`,
      );
    }
    // Python `_validate_part_set`: RUN_ID is compared only when every part has one and no
    // part's RUN_ID_SCOPE is absent or "process" (schema §2: a process-unique id is not a run identity).
    const runs = this.parts.map((p) => p.index.partition!);
    if (runs.every((r) => r.runId !== null) && !runs.some((r) => r.runIdScope === null || r.runIdScope === "process")) {
      if (new Set(runs.map((r) => r.runId)).size > 1) {
        throw new LadrunoError(
          "layout",
          `${stem}.part-<N>.ladruno: the parts come from different runs (INFO@RUN_ID differs: ${listing(this.names.map((nm, j) => [nm, runs[j]!.runId]))}). Stale part files from an earlier run are mixed in; remove them and re-run`,
        );
      }
    }
  }

  /**
   * One spatial dimension for the whole set (#2245). Each part's is resolved as the
   * single-file reader resolves it (`inferSpatialDim`: INFO@SPATIAL_DIM, else the one
   * coordinate width). The set takes part 0's index, so parts that disagree are refused,
   * naming each part's value and where it came from. An unknown dimension beside a known
   * one is a disagreement too: every conforming part carries INFO@SPATIAL_DIM, so the
   * mix is never read as the known value. Python's `_validate_part_set` keeps the same
   * rule (#2267).
   */
  private checkSpatialDim(stem: string): void {
    const dims = this.parts.map((p) => p.inferSpatialDim());
    if (new Set(dims).size <= 1) return;
    const said = this.parts.map((p, j) => {
      const d = dims[j];
      const from = p.index.spatialDim !== null ? "INFO@SPATIAL_DIM" : d !== null ? "the coordinate width" : "no INFO@SPATIAL_DIM and no single coordinate width";
      return [this.names[j]!, d === null ? `unknown (${from})` : `${d} (${from})`] as const;
    });
    throw new LadrunoError("layout", `${stem}.part-<N>.ladruno: the parts disagree on the spatial dimension (${listing(said)}); they are not one model, and the set is not read`);
  }

  /** The parts' stages pair by position: the same count, kinds, modes and TIME axis. */
  private checkStages(): void {
    const ref = this.parts[0]!.index;
    this.parts.forEach((p, j) => {
      const ix = p.index;
      if (ix.stages.length !== ref.stages.length) {
        throw new LadrunoError("layout", `${this.names[j]} has ${ix.stages.length} stage(s) and ${this.names[0]} ${ref.stages.length}: the parts are not one run`);
      }
      ix.stages.forEach((s, k) => {
        const r = ref.stages[k]!;
        if (s.id !== r.id || s.kind !== r.kind) {
          throw new LadrunoError("layout", `stage ${k} is ${r.id} (${r.kind}) in ${this.names[0]} and ${s.id} (${s.kind}) in ${this.names[j]}: the parts are not one run`);
        }
        if (s.time.length !== r.time.length) {
          throw new LadrunoError(
            "layout",
            `stage ${r.id}: ${this.names[j]} holds ${s.time.length} step(s) and ${this.names[0]} ${r.time.length}: the step axes disagree (a part still being written, or a stopped rank); the set is not read`,
          );
        }
        if (s.time.some((t, i) => t !== r.time[i])) {
          throw new LadrunoError("layout", `stage ${r.id}: the TIME axes of ${this.names[0]} and ${this.names[j]} differ; the parts are not one run`);
        }
      });
      const modes = (m: LadrunoMode[]) => JSON.stringify(m.map((x) => [x.stageId, x.modeIndex, x.eigenvalue]));
      if (modes(ix.modes) !== modes(ref.modes)) {
        throw new LadrunoError("layout", `${this.names[0]} and ${this.names[j]} record different modes: they are not from one eigen solution`);
      }
    });
  }

  /**
   * One rank per element (#2316): per stage, the element ids of each result's Gauss buckets
   * over every part, any id two parts hold refused by name (Python's
   * `_mpco_multi._refuse_element_in_two_partitions`, #2310). Line-station buckets are not
   * reached from here: a part's LadrunoFile serves their element ids only with a full read.
   *
   * Precondition: a slice that adds line-station, fiber (or any element-result) stitching for part sets must extend checkElementIds to those buckets (#2316 review); today only Gauss buckets are cross-checked.
   */
  private checkElementIds(stem: string): void {
    for (const s of this.parts[0]!.index.stages) {
      const byToken = new Map<string, IdList[]>();
      this.parts.forEach((p, j) => {
        for (const g of p.stage(s.id).gauss) {
          // A layer group's variant lists its layer group's elements, checked below with the layer groups.
          if (g.layerVariant) continue;
          const token = g.path.slice(0, g.path.lastIndexOf("/"));
          const e = p.elementIds(s.id, g.id);
          const lists = byToken.get(token) ?? [];
          lists.push({ at: `${this.names[j]} ${g.path}/ID`, ids: e.mapping === "fem_eid" ? e.ids : e.rawIndex });
          byToken.set(token, lists);
        }
        for (const g of p.stage(s.id).layers ?? []) {
          const token = g.path.slice(0, g.path.lastIndexOf("/"));
          const e = p.layerElementIds(s.id, g.id);
          const lists = byToken.get(token) ?? [];
          lists.push({ at: `${this.names[j]} ${g.path}/ID`, ids: e.mapping === "fem_eid" ? e.ids : e.rawIndex });
          byToken.set(token, lists);
        }
      });
      for (const [token, lists] of byToken) {
        uniqueElementIds(
          lists,
          `${stem}.part-<N>.ladruno: ${token}`,
          "each element lives on one rank, so the set would read it twice; the set is not read",
          (m) => new LadrunoError("layout", m),
        );
      }
    }
  }

  /** The set's stage `id`: the union node index, and each component the parts stitch. */
  private stitchStage(id: string): StageInfo {
    const per = this.parts.map((p) => p.stage(id));
    // Part 0's layer groups are not the set's: the set's are stitched here.
    const { layers: _layers, ...r } = per[0]!;
    const unread = [...new Set(per.flatMap((s) => s.unread))];
    for (const g of [...new Set(per.flatMap((s) => s.gauss.filter((x) => !x.layerVariant).map((x) => x.id)))]) unread.push(`${g} (${PART_SET_ELEMENTS_UNREAD})`);
    const layers = this.stitchLayers(id, per);
    // The stitched layer groups' variants; the face ones only when every part that holds the group offers them.
    const variants = variantGroupsOf(layers, (lg) =>
      per.every((s) => !s.layers?.some((x) => x.id === lg.id) || s.gauss.some((x) => x.id === `${lg.id}@+face` && x.components.length > 0)),
    );
    const withLayers = layers.length ? { layers } : {};
    const stations = [...new Set(this.parts.flatMap((p) => p.availableLineStations(id)))];
    if (stations.length) unread.push(`line stations ${stations.join(", ")} (${PART_SET_ELEMENTS_UNREAD})`);
    const stitches = new Map<string, Stitch>();
    this.stitches.set(id, stitches);
    if (per.every((s) => s.nodes === null)) {
      this.maps.set(id, { pos: per.map(() => new Int32Array(0)), first: per.map(() => new Uint8Array(0)), n: 0 });
      return { ...r, nodes: null, gauss: variants, ...withLayers, unread };
    }
    const refused: NodalInfo["refused"] = [];
    per.forEach((s, j) => {
      for (const x of s.nodes?.refused ?? []) refused.push({ component: x.component, reason: `${this.names[j]}: ${x.reason}` });
    });
    const refusedNames = new Set(refused.map((x) => x.component));
    const components: string[] = [];
    const candidates = [...new Set(per.flatMap((s) => s.nodes?.components ?? []))];
    for (const c of candidates) {
      const result = c.slice(0, c.lastIndexOf("/"));
      if (refusedNames.has(result)) continue;
      const lacking = per.map((s, j) => (s.nodes?.components.includes(c) ? -1 : j)).filter((j) => j >= 0);
      if (lacking.length) {
        refused.push({ component: c, reason: `not recorded in ${lacking.map((j) => this.names[j]).join(", ")}: a component of a part set is read only when every part records it` });
        continue;
      }
      const verdict = this.reductionOf(id, c);
      if (typeof verdict === "object") refused.push({ component: c, reason: verdict.reason });
      else {
        components.push(c);
        stitches.set(c, { reduction: verdict });
      }
    }
    const union = [...new Set(per.flatMap((s) => Array.from(s.nodes?.ids ?? [])))].sort((a, b) => a - b);
    const at = new Map(union.map((n, i) => [n, i]));
    const pos = per.map((s) => Int32Array.from(s.nodes?.ids ?? [], (n) => at.get(n)!));
    // The copy NONE keeps: the lowest part holding the node, and in it the node's last row
    // (what writing the parts last to first, rows in order, leaves; a repeated id is not refused here).
    const keepPart = new Int32Array(union.length);
    const keepRow = new Int32Array(union.length);
    for (let j = pos.length - 1; j >= 0; j--) {
      pos[j]!.forEach((u, i) => {
        keepPart[u] = j;
        keepRow[u] = i;
      });
    }
    const first = pos.map((p, j) => Uint8Array.from(p, (u, i) => (keepPart[u] === j && keepRow[u] === i ? 1 : 0)));
    this.maps.set(id, { pos, first, n: union.length });
    const nodes: NodalInfo = { path: r.nodes?.path ?? per.find((s) => s.nodes)!.nodes!.path, ids: Float64Array.from(union), components, refused };
    return { ...r, nodes, gauss: variants, ...withLayers, unread };
  }

  /** The set's layer groups of stage `id`: each group's parts' groups end to end (see the header). */
  private stitchLayers(id: string, per: readonly StageInfo[]): LayerGroupInfo[] {
    const at = new Map<string, number[]>();
    this.layerParts.set(id, at);
    const ids = [...new Set(per.flatMap((s) => (s.layers ?? []).map((g) => g.id)))];
    return ids.map((gid) => {
      const holders: [number, LayerGroupInfo][] = [];
      per.forEach((s, j) => {
        const g = s.layers?.find((x) => x.id === gid);
        if (g) holders.push([j, g]);
      });
      at.set(gid, holders.map(([j]) => j));
      const [j0, g0] = holders[0]!;
      const out: LayerGroupInfo = { ...g0, path: `${g0.path} (${holders.length} of ${per.length} parts)`, nElements: holders.reduce((a, [, g]) => a + g.nElements, 0) };
      const refuse = (reason: string): LayerGroupInfo => ({ ...out, components: [], refused: [{ component: gid.slice(0, gid.indexOf("/")), reason }] });
      for (const [j, g] of holders) if (g.refused.length) return refuse(`${this.names[j]}: ${g.refused[0]!.reason}`);
      const shape = (g: LayerGroupInfo) => JSON.stringify([g.nGauss, g.nLayers, g.components, g.naturalCoords]);
      const odd = holders.find(([, g]) => shape(g) !== shape(g0));
      if (odd) {
        const [j, g] = odd;
        return refuse(
          `${this.names[j0]} and ${this.names[j]} disagree on the group (Gauss points ${g0.nGauss} and ${g.nGauss}, layers ${g0.nLayers} and ${g.nLayers}, ` +
            `components ${g0.components.join(",")} and ${g.components.join(",")}): the set does not read it`,
        );
      }
      const geoms = holders.map(([j, g]) => [j, g.geometry] as const);
      const absent = geoms.find(([, g]) => g.state === "absent");
      if (absent && absent[1].state === "absent") out.geometry = { state: "absent", reason: `${this.names[absent[0]]}: ${absent[1].reason}` };
      else {
        const present = geoms.map(([, g]) => g as Extract<LayerGroupInfo["geometry"], { state: "present" }>);
        out.geometry = { state: "present", z: concat(present.map((g) => g.z)), t: concat(present.map((g) => g.t)), thickness: concat(present.map((g) => g.thickness)) };
      }
      return out;
    });
  }

  /** How the parts' copies of `component` combine, or why they are refused (schema §7.1). */
  private reductionOf(stageId: string, component: string): Reduction | { reason: string } {
    const result = component.slice(0, component.lastIndexOf("/"));
    const kinds = this.parts.map((p) => p.nodalReduction(stageId, component));
    const absent = kinds.map((k, j) => (k === null ? j : -1)).filter((j) => j >= 0);
    if (absent.length) {
      return { reason: `${result} has no PARTITION_REDUCTION in ${absent.map((j) => this.names[j]).join(", ")} (schema §7.1); a part set never assumes NONE` };
    }
    const unknown = kinds.map((k, j) => [j, k!] as const).filter(([, k]) => !(PARTITION_REDUCTIONS as readonly string[]).includes(k));
    if (unknown.length) {
      return { reason: `${result}@PARTITION_REDUCTION is ${unknown.map(([j, k]) => `${JSON.stringify(k)} in ${this.names[j]}`).join(", ")}; expected one of ${PARTITION_REDUCTIONS.join(", ")} (schema §7.1)` };
    }
    if (new Set(kinds).size > 1) return { reason: `the parts disagree on ${result}@PARTITION_REDUCTION (${listing(this.names.map((n, j) => [n, kinds[j]]))})` };
    if (kinds[0] === "UNSUPPORTED") {
      return { reason: `${result} is PARTITION_REDUCTION = UNSUPPORTED: each part holds its own rank's partial, and no sum of them is the model value (schema §7.1)` };
    }
    return kinds[0] as Reduction;
  }

  /** The parts' common lineage, or why the set is unpaired, naming the parts (schema §7b.1 "Partitioned sets"). */
  private lineage(): { lineage: LadrunoLineage | null; reason: string | null } {
    const ls = this.parts.map((p) => p.index.lineage);
    const unstamped = ls.map((l, j) => (l === null ? j : -1)).filter((j) => j >= 0);
    if (unstamped.length) {
      const why = this.parts[unstamped[0]!]!.index.lineageReason;
      return {
        lineage: null,
        reason: `part(s) ${indexList(unstamped)} of the set (${unstamped.map((j) => this.names[j]).join(", ")}) carry no pairing stamp (${why}); a part set pairs only when every part carries the same model_hash and fem_hash`,
      };
    }
    const key = (l: LadrunoLineage) => `${l.modelHash}|${l.femHash}`;
    const groups = new Map<string, number[]>();
    ls.forEach((l, j) => groups.set(key(l!), [...(groups.get(key(l!)) ?? []), j]));
    if (groups.size > 1) {
      // A fem_hash-only stamp (ADR 0133) has no model_hash: it is a different stamp from a two-hash one.
      const modelHash = (h: string | null) => (h === null ? "absent" : `${h.slice(0, 8)}…`);
      const said = [...groups.values()].map((js) => `part(s) ${indexList(js)} model_hash ${modelHash(ls[js[0]!]!.modelHash)}, fem_hash ${ls[js[0]!]!.femHash.slice(0, 8)}…`).join("; ");
      return { lineage: null, reason: `the parts of the set carry different stamps (${said}): they were stamped against different models, and the set pairs with none` };
    }
    return { lineage: { ...ls[0]! }, reason: null };
  }
}
