// Read one fork-written `.ladruno`, lazily, with h5wasm (ADR 0122 D1, slice 4a, #2126).
//
// The layout is the fork's: `Ladruno_implementation/ladruno_schema_v1.md` on the
// fork's `ladruno` branch (§1 tree, §2 INFO, §2a MODEL_STAGE and KIND, §7.0 and
// §7.1 ON_NODES, §7b.1 INFO/PROVENANCE). ADR 0122 D4: the fork owns the format,
// apeGmsh owns only the lowercase PROVENANCE attributes. The index has the shape
// reader/results.ts gives main (the same `StageInfo` and `NodalInfo`), so the next
// slice can dispatch on the file kind. This slice wires nothing into main.
//
// Rules this file keeps:
// - the gate runs before any other read: `INFO@GENERATOR` is "Ladruno" and
//   `INFO@FORMAT_VERSION` is in LADRUNO_SUPPORTED_FORMAT_VERSIONS (Python's set
//   of the same name, src/apeGmsh/results/schema/_versions.py, pinned by
//   tests/test_app_ladruno_gate_drift.py); outside it a LadrunoError, never a guess;
// - one file only: a `<stem>.part-<N>.ladruno` is refused "unsupported" by its
//   name, and a file whose INFO says it is one part of several is refused too;
//   a part set is read by reader/ladrunoParts.ts (#2188), which opens each part `part`;
// - components are spelled as the file spells them, `<RESULT>/<label>` with the
//   label from the result's COMPONENTS attribute. ADR 0122 D7: no token table,
//   so nothing here maps `DISPLACEMENT/Ux` to an apeGmsh name;
// - a nodal result whose datasets disagree (DATA's step axis against TIME and
//   STEP, its node axis against ID, its component axis against COMPONENTS) is
//   refused by name in `NodalInfo.refused`, with the reason, never read;
// - a node ID list that repeats an id refuses the file at open (reader/ladrunoChecks.ts, #2299);
// - Gauss-point element buckets are read by reader/ladrunoElements.ts (#2187); other
//   element results, envelopes, the domain and region buckets are listed in `unread`;
// - `KIND=eigen` is not a mode (Python `_ladruno.py::_KIND_MAP`): the fork labels
//   every stage of a recorder that asks for modesOfVibration `eigen`, so the stage
//   keeps its steps as a static stage, and each mode under
//   `ON_NODES/MODES_OF_VIBRATION(U|R)/DATA/STEP_<s>/MODE_<k>` becomes its own
//   stage of kind "mode", listed after its host, as Python's
//   `_mpco_nodal_io::discover_modes` and `mode_stage_layout` find them;
// - INFO/PROVENANCE is reported attribute by attribute: present (a scalar,
//   variable-length UTF-8 string, the §7b.1 encoding), absent, or malformed (any
//   other encoding, or a JSON value of the wrong shape), never coerced. Lineage
//   exists only when both hashes are present; pairing itself is the next slice.
//
// - particles (ADR 0134 D3): at `INFO@FORMAT_MINOR_VERSION >= 2` a stage's
//   MODEL/PARTICLES and RESULTS/ON_PARTICLES are read by reader/ladrunoParticles.ts
//   (`particles`), and the stage lists its ON_PARTICLES bucket in `unread` as
//   state/results.ts's PARTICLES_UNREAD (the FE stage does not read it). Below
//   minor 2 a particle group is not read, and the index warns (C2-MINOR); a part
//   file that holds one is refused by name (C2-PART: Contract 2 is serial only).
// - a killed fork run opens by the reader rule of the fork's 232a §2.5 (reader/h5open.ts
//   `openH5ByRule`: plain, else SWMR-read, else a repaired copy; never the file itself);
//   `opened` says which step, and the particle stages follow the stage rule for it.
// - a killed recorder run (M2-S8 #3003; ladruno_schema_v1.md §7b.2 at the release
//   ladruno-v20261116, the FORK_PIN): in a file without particles, a LAST stage that does
//   not read was torn while laid out and is skipped after a plain open or a repair of a
//   0x01 file, and refused after step 2 (SWMR-read, or a repaired copy of a 0x05 file);
//   an earlier stage that does not read refuses the file. On a killed file (superblock
//   flags other than 0x00) every stage is cut to T', the fewest rows any of its streaming
//   results holds in DATA, TIME or STEP (`committedSteps`, the fork's
//   `ladruno_format.committed_steps`; Python's `_ladruno_open.committed_steps`). A cleanly
//   closed file is read as it is. h5wasm takes no file lock, so a run that is still
//   writing reads as the contract's locking-off SWMR reader reads it: its committed prefix.
//
// Browser-safe: no Node import.

import { PARTICLES_UNREAD } from "../state/results.ts";
import type { UnitSystemId } from "../state/types.ts";
import { parseDeclaredUnits, UNIT_SYSTEM_IDS } from "../state/units.ts";
import { LadrunoLayers } from "./ladrunoLayers.ts";
import { layerComponentOf, parseVariantGroup, plusLayersOf, reduceLayers, variantGroupsOf } from "./layerVariants.ts";
import { elementIndexVerdictOf, intOf, LadrunoGauss, modelGroupFor, oneValue, parseCompNames, type ElementIndexVerdict } from "./ladrunoElements.ts";
import { evenlySpacedXi, lineGpParamXi, sectionStationXi } from "./ladrunoGauss.ts";
import { uniqueNodeIds } from "./ladrunoChecks.ts";
import { spatialDimOf } from "./ladrunoInfo.ts";
import { collectModelLocalAxes, collectStepLocalAxes, resolveLocalAxes, rowOf, sortedUniqueIds, stationLocalAxes, warnModelLocalAxes, type FrameRows, type LocalAxesReads, type LocalAxesSource } from "./ladrunoLocalAxes.ts";
import { readColumnsBySlab } from "./ladrunoNodal.ts";
import { isH5Error, LadrunoParticles, particleEvidence, type PCtors, type PGroup } from "./ladrunoParticles.ts";
import type { ElementIds, NodalInfo, ResultsH5, StageInfo } from "./results.ts";
import { openH5ByRule, type H5RuleOpenable, type OpenStep } from "./h5open.ts";

export { quaternionToZRec, type LocalAxesSource } from "./ladrunoLocalAxes.ts";

/** `INFO@GENERATOR` of every file this reader opens (schema §2, "reader branch key"). */
export const LADRUNO_GENERATOR = "Ladruno";
/** The first `INFO@FORMAT_MINOR_VERSION` whose stages may hold particles (the fork's contract §2.1: the minor is the feature flag). */
export const LADRUNO_PARTICLES_MINOR = 2;
/** The `INFO@FORMAT_VERSION` values this reader opens; equal to Python's `LADRUNO_SUPPORTED_FORMAT_VERSIONS`. */
export const LADRUNO_SUPPORTED_FORMAT_VERSIONS: readonly number[] = [1] as const;

/**
 * A partitioned run's part file (fork schema "File identity", D5): the schema's regex
 * exactly, case-sensitive (owner ruling 2026-12-03, #3163), as Python's
 * `_ladruno_multi` reads it; the fork writes the suffix in lower case. The viewer's
 * one copy: reader/ladrunoParts.ts and main/pairing.ts read it through `partFileOf`.
 */
const PART_FILE = /^(?<stem>.+?)\.part-(?<idx>\d+)\.ladruno$/;

/** The stem and index of a part file's base name (no directory), or null when `base` is not one. */
export function partFileOf(base: string): { stem: string; index: number } | null {
  const m = PART_FILE.exec(base);
  return m ? { stem: m.groups!.stem!, index: Number(m.groups!.idx) } : null;
}

/** The name of part `index` of `stem`'s set, as the fork writes it. */
export const partFileName = (stem: string, index: number): string => `${stem}.part-${index}.ladruno`;
const STAGE_PREFIX = "MODEL_STAGE[";
const STAGE_NAME = /^MODEL_STAGE\[(\d+)\]$/;
/** Ladruno `KIND` → stage kind; `eigen` is static (see the header). */
const KIND_MAP: Record<string, "static" | "transient"> = { static: "static", transient: "transient", eigen: "static" };
const MODAL_GROUPS = ["MODES_OF_VIBRATION(U)", "MODES_OF_VIBRATION(R)"];
/** RESULTS buckets this reader lists as unread (it reads ON_NODES). */
const UNREAD_BUCKETS = new Set(["ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS", "ENVELOPES"]);
const STAGE_CHILDREN = new Set(["MODEL", "RESULTS"]);

/**
 * The consumer-owned attributes of schema §7b.1, in its order, then
 * `stage_display_names` (W4c #2823): the names a `stage_names=` rename shows
 * in place of the program's. Binding never comes from them.
 */
export const PROVENANCE_ATTRS = ["model_hash", "fem_hash", "stage_names", "element_index_space", "unsupported", "writer", "units", "stage_display_names"] as const;
export type ProvenanceAttr = (typeof PROVENANCE_ATTRS)[number];
const PROVENANCE_JSON_LISTS = new Set<ProvenanceAttr>(["stage_names", "unsupported", "stage_display_names"]);

const H5T_INTEGER = 0;
const H5T_FLOAT = 1;
const H5T_STRING = 3;
/** HDF5 `H5T_CSET_UTF8`; h5wasm reports it as `metadata.cset` (`H5T_CSET_ASCII` is 0). */
const H5T_CSET_UTF8 = 1;

export type LadrunoErrorKind = "open" | "generator" | "format_version" | "layout" | "dtype" | "unsupported" | "argument";

export class LadrunoError extends Error {
  readonly kind: LadrunoErrorKind;
  constructor(kind: LadrunoErrorKind, message: string) {
    super(message);
    this.kind = kind;
  }
}

/**
 * A group or dataset the layout names is absent (a `layout` refusal, as before). Apart from
 * other `layout` refusals only so that a particle file's stage rule can tell "this stage's
 * objects are missing or do not read" (a stage torn while laid out, or damage: 232a §2.5)
 * from a schema refusal (a bad `KIND`, a repeated node id), which still refuses the file.
 */
export class LadrunoMissingError extends LadrunoError {
  constructor(message: string) {
    super("layout", message);
  }
}

interface LNode {
  path: string;
  attrs: Record<string, LAttr>;
}
interface LAttr {
  value: unknown;
  metadata: { type: number; vlen: boolean; cset?: number; shape: number[] | null };
}
interface LGroup extends LNode {
  keys(): string[];
  get(name: string): unknown;
}
interface LDataset extends LNode {
  shape: number[] | null;
  metadata: { type: number; size: number };
  value: unknown;
  slice(ranges: ([] | [number | null] | [number | null, number | null])[]): unknown;
}
interface LFile extends LGroup {
  file_id: bigint | number;
  filename: string;
  close(): unknown;
}

/** One attribute of INFO/PROVENANCE as the file holds it. */
export type ProvenanceFact =
  | { state: "present"; value: string }
  | { state: "absent" }
  /** not a scalar variable-length UTF-8 string, or (stage_names, unsupported, stage_display_names) not a JSON array of strings */
  | { state: "malformed"; reason: string };

export type LadrunoProvenance =
  /** the file has no INFO/PROVENANCE group (the fork creates it empty at open) */
  | { state: "absent"; reason: string }
  | {
      state: "present";
      attrs: Record<ProvenanceAttr, ProvenanceFact>;
      /** `stage_names` decoded, or null when it is not present and well formed */
      stageNames: string[] | null;
      /** `stage_display_names` decoded (shown in place of `stage_names`, never matched), or null when it is not present and well formed */
      stageDisplayNames: string[] | null;
      /** `unsupported` decoded, or null when it is not present and well formed */
      unsupported: string[] | null;
      /** `units` decoded when it is a valid `UnitSystemId`, else null */
      units: UnitSystemId | null;
      /** other attribute names in the group: UPPERCASE ones are the fork's (§7b.1 rule 4), lowercase ones unknown */
      other: string[];
    };

/**
 * The pairing hashes, copied byte-equal from a model.h5's /meta/lineage by the stamp.
 * `modelHash` is null for a stamp against a bare FEMData archive (`fem.to_h5`), which
 * has no OpenSees model to hash: it pairs by `fem_hash` alone (ADR 0133 D1, D2).
 */
export interface LadrunoLineage {
  modelHash: string | null;
  femHash: string;
}

/** One recorded mode: the stage that holds it and its eigen data (Python `ModeEntry`). */
export interface LadrunoMode {
  stageId: string;
  hostStageId: string;
  stepKey: string;
  modeKey: string;
  /** 1-based, as in a native results file */
  modeIndex: number;
  /** LAMBDA = omega^2 */
  eigenvalue: number;
  /** from LAMBDA, as Python's `eigen_scalars`; 0 for a non-positive eigenvalue (which warns) */
  frequencyHz: number;
  periodS: number;
}

export interface LadrunoIndex {
  path: string;
  generator: typeof LADRUNO_GENERATOR;
  formatVersion: number;
  /** `INFO@FORMAT_MINOR_VERSION`; absent means 0 (schema §2) */
  formatMinorVersion: number;
  /** `INFO@SPATIAL_DIM` (1, 2 or 3; any other value is refused, reader/ladrunoInfo.ts), null when absent */
  spatialDim: number | null;
  /** host stages (`stage_<i>`, MODEL_STAGE order) and, after each, its mode stages */
  stages: StageInfo[];
  /** the KIND each host stage carries in the file (`eigen` reads as static), by stage id */
  fileKinds: Record<string, string>;
  modes: LadrunoMode[];
  provenance: LadrunoProvenance;
  /** a well-formed `fem_hash`, with `model_hash` when stamped (well formed or the file is unpaired), else null with `lineageReason` */
  lineage: LadrunoLineage | null;
  lineageReason: string | null;
  /** Consistent unit system stamped on `INFO/PROVENANCE@units`, or null when absent/malformed */
  units: UnitSystemId | null;
  /** INFO@PARTITION_ID, NUM_PARTITIONS, RUN_ID and RUN_ID_SCOPE (null when absent) of a file opened as one part, else null */
  partition: { id: number; count: number; runId: string | null; runIdScope: string | null } | null;
  warnings: string[];
}

/** Canonical line-station components (force resultants and generalized section deformations). */
export const LINE_STATION_COMPONENTS = [
  "N",
  "Vy",
  "Vz",
  "T",
  "My",
  "Mz",
  "eps",
  "gammaY",
  "gammaZ",
  "theta",
  "kappaY",
  "kappaZ",
] as const;

export type LineStationComponent = (typeof LINE_STATION_COMPONENTS)[number];

/** One stage's multi-step (or single-step) line-station slab from `.ladruno`. */
export interface LadrunoLineStationSlab {
  component: LineStationComponent;
  /** Row-major (nSteps, nStationsTotal) station values. */
  values: Float64Array;
  nSteps: number;
  nStationsTotal: number;
  /** (nStationsTotal,) element id per station column. */
  elementIndex: Float64Array;
  /** (nStationsTotal,) natural coordinate xi in [-1, +1] per station column. */
  stationNaturalCoord: Float64Array;
  /** (nSteps,) time values. */
  time: Float64Array;
  /** (nStationsTotal * 4,) scalar-first quaternion (w, x, y, z) per station, or null when no frames recorded; NaN rows for unrecorded elements. */
  localAxesQuaternion: Float64Array | null;
  /** (nStationsTotal * 3,) reference z_rec vector per station from step/model local axes, or null when no frames recorded; NaN rows for unrecorded elements. */
  localAxesZRec: Float64Array | null;
  /** (nStationsTotal,) provenance of each station's local axes (`"step_local_axes"` or `"model_local_axes"`), or null when no frames recorded. */
  localAxesSources?: readonly (LocalAxesSource | null)[] | null;
  /** (nStationsTotal * 2,) solver element end nodes `[iNode, jNode]` per station from `MODEL/ELEMENTS/<group>/CONNECTIVITY`, or null when unrecorded. */
  elementNodes?: Float64Array | null;
}

/** One step's line-station data from `.ladruno`. */
export interface LadrunoLineStationStep {
  component: LineStationComponent;
  /** (nStationsTotal,) station values at `step`. */
  values: Float64Array;
  /** (nStationsTotal,) element id per station. */
  elementIndex: Float64Array;
  /** (nStationsTotal,) natural coordinate xi in [-1, +1] per station. */
  stationNaturalCoord: Float64Array;
  time: number;
  /** (nStationsTotal * 4,) scalar-first quaternion (w, x, y, z) per station, or null when no frames recorded. */
  localAxesQuaternion: Float64Array | null;
  /** (nStationsTotal * 3,) reference z_rec vector per station, or null when no frames recorded. */
  localAxesZRec: Float64Array | null;
  /** (nStationsTotal,) provenance of each station's local axes (`"step_local_axes"` or `"model_local_axes"`), or null when no frames recorded. */
  localAxesSources?: readonly (LocalAxesSource | null)[] | null;
  /** (nStationsTotal * 2,) solver element end nodes `[iNode, jNode]` per station from `MODEL/ELEMENTS/<group>/CONNECTIVITY`, or null when unrecorded. */
  elementNodes?: Float64Array | null;
  /** Companion shear step (`Vy` for `Mz`, `Vz` for `My`) when available on the stage for exact span-load reconstruction. */
  companionStep?: LadrunoLineStationStep | null;
}

/** Per-element local frames from `.ladruno` (`RESULTS/ON_ELEMENTS/LOCAL_AXES` and `MODEL/LOCAL_AXES`). */
export interface LadrunoLocalAxes {
  /** (nElements,) element IDs. */
  elementIds: Float64Array;
  /** (nElements * 4,) scalar-first unit quaternion (w, x, y, z) per element (identity [1,0,0,0] fallback when unrecorded). */
  quaternions: Float64Array;
  /** (nElements * 3,) local z_rec reference vector in global coords per element (NaN when unrecorded). */
  zRec: Float64Array;
  /** (nElements,) 1 when the file recorded a frame for this element, 0 when fallback. */
  hasRecorded: Uint8Array;
  /** (nElements,) provenance of each element's recorded frame (`"step_local_axes"`, `"model_local_axes"`, or `null` when unrecorded). */
  sources: (LocalAxesSource | null)[];
}

/**
 * One step of a stage's zero-length springs: the 2-node elements whose ends
 * coincide in `MODEL/NODES`, read from their global `force` bucket
 * (`P<node>_<dof>`, node-major). The force is node j's translational
 * resisting force, so it needs no spring frame: a skewed (`-orient`) or an
 * interface spring reads the same as an axis-aligned one.
 */
export interface LadrunoSpringStep {
  /** (n,) element ids */
  elementIds: Float64Array;
  /** (n * 2,) end nodes `[iNode, jNode]` per spring, from `MODEL/ELEMENTS/<group>/CONNECTIVITY` */
  nodes: Float64Array;
  /** (n * 3,) node j's force along global x, y, z (0 past the spatial dimension) */
  force: Float64Array;
  time: number;
}

/** The `.ladruno` token of the Ladruno beams' hinge rotations and moments. */
export const HINGE_TOKEN = "hingeSummary";
/** The columns every hinge read returns, in this order; a 2-D file fills the first four. */
export const HINGE_COLUMNS = ["thetaZ_i", "Mz_i", "thetaZ_j", "Mz_j", "thetaY_i", "My_i", "thetaY_j", "My_j"] as const;
const HINGE_2D_NAMES: Readonly<Record<string, string>> = { theta_i: "thetaZ_i", M_i: "Mz_i", theta_j: "thetaZ_j", M_j: "Mz_j" };
/** A stage holding more `hingeSummary` values than this is not scanned for its colour range. */
const HINGE_RANGE_MAX_VALUES = 4_000_000;

/** Each `HINGE_COLUMNS` entry's column in a bucket with `names` (-1: not recorded), or null when a name is not a hinge column. */
export function hingeColumnsOf(names: readonly string[]): Int32Array | null {
  const out = new Int32Array(HINGE_COLUMNS.length).fill(-1);
  for (let c = 0; c < names.length; c++) {
    const at = (HINGE_COLUMNS as readonly string[]).indexOf(HINGE_2D_NAMES[names[c]!] ?? names[c]!);
    if (at < 0 || out[at] !== -1) return null;
    out[at] = c;
  }
  return out[0] === -1 || out[1] === -1 || out[2] === -1 || out[3] === -1 ? null : out;
}

/** One step of a stage's `hingeSummary`, every element that records it. */
export interface LadrunoHingeStep {
  /** (n,) element ids, as the file writes them */
  elementIds: Float64Array;
  /** (n * 8,) in `HINGE_COLUMNS` order; NaN for a column the file does not record */
  values: Float64Array;
  /** the largest |rotation| and |moment| over the stage, or null for a stage too large to scan */
  range: { rotation: number; moment: number } | null;
  time: number;
}

/** One element's `hingeSummary` over its stage. */
export interface LadrunoHingeHistory {
  element: number;
  time: Float64Array;
  /** (nSteps * 8,) step-major, in `HINGE_COLUMNS` order */
  values: Float64Array;
}

/** A `hingeSummary` bucket: its DATA, element ids, and where each `HINGE_COLUMNS` entry sits. */
interface HingeBucket {
  dataDs: LDataset;
  ids: Float64Array;
  cols: Int32Array;
}

/** A `force` bucket's springs: its DATA, the bucket rows that are springs, and node j's translation columns (-1: none). */
interface SpringBucket {
  dataDs: LDataset;
  rows: number[];
  cols: [number, number, number];
  ids: Float64Array;
  nodes: Float64Array;
}
/** Where one component of one stage lives: a 3-D DATA[T, n, c] or a 2-D MODE_<k>[n, c]. */
interface Column {
  path: string;
  col: number;
  modal: boolean;
}

/**
 * Open a `.ladruno` and index it; reads go through the returned object. `part`
 * opens one file of a partitioned set, for reader/ladrunoParts.ts only: the set
 * is what the app reads, never one part alone (#2188).
 */
/** In a `tornSnapshots` skip set: every modes snapshot of the stage. */
const ALL_SNAPSHOTS = "*";

/** The `RESULTS` families whose result groups stream (schema §7.0). */
const STREAMING_FAMILIES = ["ON_NODES", "ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS"];

/**
 * T' of one stage (schema §7b.2, the crash rule): the fewest rows any of its streaming results
 * (a group holding a DATA dataset beside TIME and STEP, under RESULTS/ON_NODES, ON_ELEMENTS,
 * ON_DOMAIN or ON_REGIONS; a modes result's DATA is a group, and is none) holds in DATA, TIME or
 * STEP; `n` null for a stage with no streaming result. A stage that does not read, as the fork's
 * `stage_report` reads it (any error while its groups are listed or a shape is read), is `why`.
 * The fork's `ladruno_format.committed_steps`; Python's `_ladruno_open.committed_steps`.
 */
export function committedSteps(stage: LGroup, h5: ResultsH5): { n: number | null } | { why: string } {
  const isGroup = (x: unknown): x is LGroup => x instanceof h5.Group;
  const isDataset = (x: unknown): x is LDataset => x instanceof h5.Dataset;
  const rows = (d: unknown, path: string): number => {
    if (!isDataset(d)) throw new Error(`${path} is not a dataset`);
    const shape = d.shape;
    if (shape === null || shape.length < 1) throw new Error(`${path} has no row axis`);
    return shape[0]!;
  };
  try {
    let n: number | null = null;
    if (!stage.keys().includes("RESULTS")) return { n };
    const res = stage.get("RESULTS");
    if (!isGroup(res)) throw new Error(`${stage.path}/RESULTS is not a group`);
    for (const fam of STREAMING_FAMILIES) {
      if (!res.keys().includes(fam)) continue;
      const top = res.get(fam);
      if (!isGroup(top)) throw new Error(`${res.path}/${fam} is not a group`);
      const stack: LGroup[] = [top];
      while (stack.length > 0) {
        const g = stack.pop()!;
        for (const name of g.keys()) {
          const item = g.get(name);
          if (!isGroup(item)) continue;
          const keys = item.keys();
          if (!keys.includes("DATA")) {
            stack.push(item);
            continue;
          }
          const data = item.get("DATA");
          if (!isDataset(data) || !keys.includes("STEP") || !keys.includes("TIME")) continue;
          const m = Math.min(rows(data, `${item.path}/DATA`), rows(item.get("TIME"), `${item.path}/TIME`), rows(item.get("STEP"), `${item.path}/STEP`));
          n = n === null ? m : Math.min(n, m);
        }
      }
    }
    return { n };
  } catch (err) {
    return { why: (err instanceof Error ? err.message : String(err)).split("\n")[0]! };
  }
}

export function openLadruno(h5: ResultsH5, path: string, opts: { part?: boolean } = {}): LadrunoFile {
  const base = path.split(/[\\/]/).pop() ?? path;
  const part = partFileOf(base);
  if (part && !opts.part) {
    throw new LadrunoError(
      "unsupported",
      `${path} is part ${part.index} of the partitioned set ${part.stem}.part-<N>.ladruno; this reader reads one file, not a part set`,
    );
  }
  // The reader rule's open (232a §2.5, M2-S7 #2991): plain, else SWMR-read (flags 0x05),
  // else a repaired copy (flags 0x01); a live writer's lock is an H5BusyError.
  const opened = openH5ByRule(h5 as unknown as H5RuleOpenable<LFile>, path);
  const f = opened.file;
  // h5wasm does not throw when HDF5 cannot open a file: it returns a File whose id is negative.
  if (Number(f.file_id) < 0) throw new LadrunoError("open", `HDF5 could not open ${path} (truncated, or not an HDF5 file)`);
  try {
    return new LadrunoFile(h5, f, path, opts.part === true, { step: opened.step, repaired: opened.repaired, flags: opened.flags });
  } catch (err) {
    f.close();
    throw err;
  }
}

export class LadrunoFile {
  readonly index: LadrunoIndex;
  private readonly h5: ResultsH5;
  private readonly f: LFile;
  private readonly columns = new Map<string, Map<string, Column>>();
  private readonly nodeColumn = new Map<string, Map<number, number>>();
  private readonly gauss: LadrunoGauss;
  private readonly layers: LadrunoLayers;
  private readonly plusLayerCache = new Map<string, Int32Array>();
  /** Each stage's spring buckets, found once (`springBuckets`). */
  private readonly springs = new Map<string, SpringBucket[]>();
  private readonly hinges = new Map<string, HingeBucket[]>();
  private readonly hingeRanges = new Map<string, { rotation: number; moment: number } | null>();
  /**
   * The particle stages (ADR 0134 D3; reader/ladrunoParticles.ts), indexed at open
   * and read by output on request; null below FORMAT_MINOR_VERSION 2, where a
   * particle group is not read (the index warns).
   */
  readonly particles: LadrunoParticles | null;
  /**
   * The reader-rule step that opened the file (232a §2.5), whether `f` is a repaired copy (the
   * user's file is never written), and the user's file's superblock flags at the open (null for
   * a version-0/1 superblock).
   */
  readonly opened: { step: OpenStep; repaired: boolean; flags: number | null };
  /** Whether the file's superblock says a writer never closed it (flags other than 0x00): its stages are cut to T' (schema §7b.2). */
  readonly killed: boolean;

  constructor(h5: ResultsH5, f: LFile, path: string, part = false, opened: { step: OpenStep; repaired: boolean; flags?: number | null } = { step: 1, repaired: false }) {
    this.h5 = h5;
    this.f = f;
    this.opened = { step: opened.step, repaired: opened.repaired, flags: opened.flags ?? null };
    this.killed = this.opened.flags !== null && this.opened.flags !== 0x00;
    this.gauss = new LadrunoGauss(h5, f, (kind, message) => new LadrunoError(kind, message));
    this.layers = new LadrunoLayers(h5, f, (kind, message) => new LadrunoError(kind, message));
    const warnings: string[] = [];
    if (opened.step === 2) {
      warnings.push(`${path}: a killed run (a plain open refuses it: superblock flags 0x05, or a stored end-of-allocation past the file's end), opened ${opened.repaired ? "through a repaired copy because SWMR-read refused it" : "SWMR-read"} (the reader rule's step 2, 232a §2.5); the file is not changed`);
    } else if (opened.step === 3) {
      warnings.push(`${path}: a run killed while a stage was laid out (superblock flags 0x01), opened through a repaired copy (the reader rule's step 3, 232a §2.5); the file is not changed`);
    }
    const info = this.gate(path);
    const formatMinorVersion = optionalInt(info, "FORMAT_MINOR_VERSION") ?? 0;
    const formatVersion = optionalInt(info, "FORMAT_VERSION")!;
    const partitions = optionalInt(info, "NUM_PARTITIONS");
    const partitionId = optionalInt(info, "PARTITION_ID");
    const partitioned = optionalInt(info, "PARTITIONED") === 1 || (partitions !== null && partitions > 1);
    if (partitioned && !part) {
      throw new LadrunoError("unsupported", `${path}: INFO says this file is one part of a partitioned run (PARTITIONED, NUM_PARTITIONS = ${partitions}); this reader reads one file`);
    }
    if (part && (!partitioned || partitions === null || partitionId === null)) {
      throw new LadrunoError("layout", `${path}: named as a part file, but INFO@PARTITIONED, NUM_PARTITIONS and PARTITION_ID do not say it is one part of a partitioned run (schema §2)`);
    }
    const dim = spatialDimOf(info.attrs.SPATIAL_DIM, path, (m) => new LadrunoError("layout", m));
    for (const k of f.keys()) {
      if (k !== "INFO" && !k.startsWith(STAGE_PREFIX)) warnings.push(`/${k}: not a root group of the ladruno schema; not read`);
    }
    const stageNames = f.keys().filter((k) => k.startsWith(STAGE_PREFIX));
    for (const n of stageNames) {
      if (!STAGE_NAME.test(n)) throw new LadrunoError("layout", `/${n}: a MODEL_STAGE whose id is not an integer`);
    }
    stageNames.sort((a, b) => Number(STAGE_NAME.exec(a)![1]) - Number(STAGE_NAME.exec(b)![1]));
    const stageGroups = stageNames.map((name, i) => ({ id: `stage_${i}`, group: this.group(f, name) }));
    const ctors = h5 as unknown as PCtors;
    // Which stages carry particles, from what survives damage (a torn stage's links may not list).
    const evidence = stageGroups.map((s) => particleEvidence(s.group as unknown as PGroup, ctors));
    // Each stage read as the fork's stage_report reads it (schema §7b.2): T', or why it does not read.
    const reads = stageGroups.map((s) => committedSteps(s.group, this.h5));
    const withParticles = stageGroups.filter((_s, i) => evidence[i] === true);
    if (part && withParticles.length > 0) {
      throw new LadrunoError(
        "unsupported",
        `${path} is one part of a partitioned run and ${withParticles.map((s) => s.group.path).join(", ")} holds particles; particle results are serial only (the fork's MPM contract §2.2, C2-PART)`,
      );
    }
    const readsParticles = formatMinorVersion >= LADRUNO_PARTICLES_MINOR;
    if (!readsParticles && withParticles.length > 0) {
      warnings.push(
        `${withParticles.map((s) => s.group.path).join(", ")} holds a particle group, and INFO@FORMAT_MINOR_VERSION is ${formatMinorVersion}: a file with particles writes minor >= ${LADRUNO_PARTICLES_MINOR} (C2-MINOR), so its particles are not read`,
      );
    }
    // In a file with particles, a stage whose own groups do not read (a stage torn while laid out, or
    // damage) never refuses the whole file: it becomes an empty host, and the stage rule of 232a §2.5
    // decides (the particle stage rule below, or `hostRule` for an FE stage). A file without particles
    // reads as before (its recorder rule, ladruno_schema_v1.md §7b.2, is #3003's).
    const particleFile = readsParticles && withParticles.length > 0;
    if (!particleFile) {
      // The recorder file's stage rule (schema §7b.2, #3003); a particle file keeps 232a §2.5's below.
      reads.forEach((r, i) => {
        if (!("why" in r)) return;
        const where = `${path} ${stageGroups[i]!.group.path.slice(1)}`;
        if (this.opened.step === 2) {
          throw new LadrunoError("layout", `${where} does not read in a file killed with SWMR armed (superblock flags 0x05, opened ${this.opened.repaired ? "through a repaired copy" : "SWMR-read"}), where every stage must read: corruption (schema §7b.2): ${r.why}`);
        }
        if (i < reads.length - 1) {
          throw new LadrunoError("layout", `${where} does not read and is not the file's last stage, so it is corruption (schema §7b.2): ${r.why}`);
        }
        if (this.opened.flags === null) {
          throw new LadrunoError("layout", `${where} does not read, and the file's superblock is not one the SWMR recorder writes, so the torn-last-stage rule does not apply: ${r.why}`);
        }
        warnings.push(`${where} was torn while it was laid out (the last stage of a killed run) and holds no committed step; it is skipped (schema §7b.2): ${r.why}`);
      });
      if (reads.length > 0 && "why" in reads[reads.length - 1]!) {
        stageGroups.pop();
        evidence.pop();
        reads.pop();
      }
    }
    // A killed file's stage stops at T'; a cleanly closed one is read as it is.
    const cutOf = (i: number): number | null => {
      const r = reads[i]!;
      return this.killed && "n" in r ? r.n : null;
    };
    const hostFailures = new Map<string, string>();
    const hosts = stageGroups.map((s, i) => {
      if (!particleFile) return this.readHost(s.group, s.id, warnings, readsParticles, cutOf(i));
      try {
        const h = this.readHost(s.group, s.id, warnings, readsParticles, cutOf(i));
        if (h.onNodes) this.discoverModes(h.onNodes, []);
        return h;
      } catch (err) {
        // Only a read failure (h5wasm's plain Error) or a missing object marks a stage whose groups do not
        // read; a schema or contract refusal (a bad KIND, a repeated node id, ...) refuses the file as before.
        if (!(err instanceof LadrunoMissingError) && !isH5Error(err)) throw err;
        hostFailures.set(s.id, err.message);
        return this.emptyHost(s.group, s.id, err.message, evidence[i] !== false);
      }
    });
    const modes = this.layModes(hosts, warnings, path);
    const stages: StageInfo[] = [];
    for (const h of hosts) {
      stages.push(h.stage);
      for (const m of modes.stages) if (m.host === h.stage.id) stages.push(m.stage);
    }
    this.particles = readsParticles
      ? new LadrunoParticles(ctors, f as unknown as PGroup, stageGroups.map((s, i) => ({ id: s.id, group: s.group as unknown as PGroup, fileKind: hosts[i]!.fileKind })), dim, opened.step)
      : null;
    for (const r of this.particles?.refused ?? []) {
      warnings.push(`${r.group}: its particles are refused and not read: ${r.reason}`);
      // PARTICLES_UNREAD says the particles read (state/results.ts `particlesOnly`); a refused stage says why it did not.
      const unread = hosts.find((h) => h.stage.id === r.stageId)!.stage.unread;
      const at = unread.indexOf(PARTICLES_UNREAD);
      if (at >= 0) unread[at] = `ON_PARTICLES (particles refused, not read: ${r.reason})`;
    }
    for (const s of this.particles?.skipped ?? []) {
      // The last stage of a killed run, torn while laid out (232a §2.5): named, holding no output.
      warnings.push(`${s.group}: its particles are skipped: ${s.reason}`);
      const unread = hosts.find((h) => h.stage.id === s.stageId)!.stage.unread;
      const at = unread.indexOf(PARTICLES_UNREAD);
      if (at >= 0) unread[at] = `ON_PARTICLES (skipped, torn while laid out: no output)`;
    }
    hostFailures.forEach((reason, id) => {
      const i = stageGroups.findIndex((s) => s.id === id);
      const group = stageGroups[i]!.group.path;
      if (this.particles?.stages.some((s) => s.stageId === id)) {
        warnings.push(`${group}: its FE groups do not read and are not indexed (${reason}); its particles read`);
      } else if (evidence[i] !== false) {
        warnings.push(`${group}: its groups do not read (${reason})`);
      } else {
        // An FE stage of a particle file, under the same rule (232a §2.5).
        const fate = i < stageGroups.length - 1 ? "refused: it is not the file's last stage, so it is corruption" : opened.step === 2 ? "refused: corruption in a file opened SWMR-read, where every stage must read" : "skipped: torn while it was laid out (the last stage of a killed run)";
        warnings.push(`${group}: its groups do not read (${reason}); ${fate} (232a §2.5)`);
      }
    });
    for (const s of this.particles?.stages ?? []) {
      if (s.torn !== null) warnings.push(`${s.group}/RESULTS/ON_PARTICLES: ${s.nOutputs} output${s.nOutputs === 1 ? "" : "s"} read; ${s.torn}`);
      for (const x of s.refusedFields) warnings.push(`${s.group}/RESULTS/ON_PARTICLES/${x.field}: refused and not read: ${x.reason}`);
    }
    const provenance = this.readProvenance(info);
    const { lineage, reason } = lineageOf(provenance);
    this.index = {
      path,
      generator: LADRUNO_GENERATOR,
      formatVersion,
      formatMinorVersion,
      spatialDim: dim,
      stages,
      fileKinds: Object.fromEntries(hosts.map((h) => [h.stage.id, h.fileKind])),
      modes: modes.facts,
      provenance,
      lineage,
      lineageReason: reason,
      units: provenance.state === "present" ? provenance.units : null,
      partition: part ? { id: partitionId!, count: partitions!, runId: optionalText(info, "RUN_ID"), runIdScope: optionalText(info, "RUN_ID_SCOPE") } : null,
      warnings,
    };
  }

  /**
   * The `PARTITION_REDUCTION` text of the ON_NODES group that holds `component`
   * (schema §7.1), trimmed, or null when the group has none. Not checked here:
   * reader/ladrunoParts.ts refuses an absent or unknown value by name.
   */
  nodalReduction(stageId: string, component: string): string | null {
    const col = this.column(this.stage(stageId), component);
    const at = col.path.indexOf("/ON_NODES/");
    const group = this.f.get(col.path.slice(0, col.path.indexOf("/", at + "/ON_NODES/".length)));
    const attr = (group as unknown as LGroup | null)?.attrs["PARTITION_REDUCTION"];
    return attr === undefined ? null : String(oneValue(attr.value)).replace(/[\0\s]+$/, "");
  }

  close(): void {
    this.f.close();
  }

  stage(id: string): StageInfo {
    const s = this.index.stages.find((x) => x.id === id);
    if (!s) throw new LadrunoError("argument", `no stage ${JSON.stringify(id)}; stages: ${this.index.stages.map((x) => x.id).join(", ")}`);
    return s;
  }

  /** The mode a mode stage holds, or null for a host stage. */
  mode(stageId: string): LadrunoMode | null {
    this.stage(stageId);
    return this.index.modes.find((m) => m.stageId === stageId) ?? null;
  }

  /** One array per entry of `components` (`<RESULT>/<label>`), each (N,) at `step`: one hyperslab per DATA (reader/ladrunoNodal.ts). */
  readNodalStep(stageId: string, components: readonly string[], step: number): Float64Array[] {
    const s = this.stage(stageId);
    checkStep(s, step);
    return readColumnsBySlab(components.map((c) => this.column(s, c)), (col, c0, c1) => {
      const ds = this.datasetAt(col.path);
      return toFloat64(col.modal ? ds.slice([[], [c0, c1]]) : ds.slice([[step, step + 1], [], [c0, c1]]), ds.path);
    }, (m) => new LadrunoError("layout", m));
  }

  /** Steps `k0` to `k1` (exclusive) of each entry of `components`: ((k1 - k0) * N,), step-major. One hyperslab per DATA (#2270). */
  readNodalRows(stageId: string, components: readonly string[], k0: number, k1: number): Float64Array[] {
    const s = this.stage(stageId);
    if (!Number.isInteger(k0) || !Number.isInteger(k1) || k0 < 0 || k1 > s.nSteps || k0 >= k1) {
      throw new LadrunoError("argument", `steps ${k0}..${k1} are not a range inside stage ${s.id} (0..${s.nSteps})`);
    }
    return readColumnsBySlab(components.map((c) => this.column(s, c)), (col, c0, c1) => {
      const ds = this.datasetAt(col.path);
      return toFloat64(col.modal ? ds.slice([[], [c0, c1]]) : ds.slice([[k0, k1], [], [c0, c1]]), ds.path);
    }, (m) => new LadrunoError("layout", m));
  }

  /** Node `nodeId`'s whole history of one component: (T,); a mode stage's is its one value. */
  readNodeHistory(stageId: string, component: string, nodeId: number): Float64Array {
    const s = this.stage(stageId);
    const nodes = s.nodes;
    if (!nodes) throw new LadrunoError("argument", `stage ${stageId} has no nodal results`);
    let map = this.nodeColumn.get(s.id);
    if (!map) {
      map = new Map();
      nodes.ids.forEach((id, j) => map!.set(id, j));
      this.nodeColumn.set(s.id, map);
    }
    const j = map.get(nodeId);
    if (j === undefined) throw new LadrunoError("argument", `stage ${stageId} records no node ${nodeId}`);
    const col = this.column(s, component);
    const ds = this.datasetAt(col.path);
    // The stage's steps only: a killed file's DATA may hold rows past T' (schema §7b.2).
    return toFloat64(col.modal ? ds.slice([[j, j + 1], [col.col, col.col + 1]]) : ds.slice([[0, s.nSteps], [j, j + 1], [col.col, col.col + 1]]), ds.path);
  }

  /** One Gauss-group component at `step`: (E * G,), element-major (reader/results.ts `readGaussStep`). */
  readGaussStep(stageId: string, groupId: string, component: string, step: number): Float64Array {
    checkStep(this.stage(stageId), step);
    return this.readGaussRows(stageId, groupId, component, step, step + 1);
  }

  /** Steps `k0` to `k1` (exclusive) of one Gauss-group component: ((k1 - k0) * E * G,), step-major then element-major. */
  readGaussRows(stageId: string, groupId: string, component: string, k0: number, k1: number): Float64Array {
    const v = parseVariantGroup(groupId);
    if (!v) return this.gauss.read(this.stage(stageId), groupId, component, k0, k1);
    // A layer group's variant (reader/layerVariants.ts): every layer of the component, reduced.
    const st = this.stage(stageId);
    const lg = st.layers?.find((g) => g.id === v.layerGroupId);
    if (!lg) throw new LadrunoError("argument", `stage ${stageId} has no layer group ${JSON.stringify(v.layerGroupId)}`);
    const raw = this.layers.read(st, lg.id, [layerComponentOf(component)], null, k0, k1);
    return reduceLayers(raw, k1 - k0, lg.nElements, lg.nGauss, lg.nLayers, v.variant, v.variant === "max" ? null : this.plusLayers(stageId, lg.id, lg.nLayers));
  }

  /** Each element's + face layer of a layer group (reader/layerVariants.ts `plusLayersOf`), read once. */
  plusLayers(stageId: string, groupId: string, nLayers: number): Int32Array {
    const key = `${stageId}|${groupId}`;
    let p = this.plusLayerCache.get(key);
    if (!p) {
      const f = this.layerFrames(stageId, groupId);
      p = plusLayersOf(f.quaternions, f.recorded, nLayers);
      this.plusLayerCache.set(key, p);
    }
    return p;
  }

  /**
   * One step of a layer group (reader/ladrunoLayers.ts): `components` at the responding
   * layers `layers` (all when null), (E * G * nLayers * nComponents,), element-major, then
   * Gauss point, layer and component in the order asked.
   */
  readLayerStep(stageId: string, groupId: string, components: readonly string[], layers: readonly number[] | null, step: number): Float64Array {
    checkStep(this.stage(stageId), step);
    return this.layers.read(this.stage(stageId), groupId, components, layers, step, step + 1);
  }

  /**
   * A layer group's shell frames, one per element in read order (`MODEL/LOCAL_AXES`, which the fork writes for
   * ASDShellQ4 / ASDShellT3 from nmorabowen/OpenSees#1133): the scalar-first quaternion taking global to element-local
   * (its rotation's rows are e1, e2, e3), and 1 where the file recorded one. An element with none keeps [1, 0, 0, 0]
   * and 0: never a frame to draw with.
   */
  layerFrames(stageId: string, groupId: string): { quaternions: Float64Array; recorded: Uint8Array } {
    const la = this.readLocalAxes(stageId, { elementIds: this.layers.elementRows(this.stage(stageId).id, groupId) });
    return { quaternions: la.quaternions, recorded: la.hasRecorded };
  }

  /** A layer group's element rows: FEM ids only under a well-formed element_index_space = "fem" (#2079 Q6). */
  layerElementIds(stageId: string, groupId: string): ElementIds {
    const ids = this.layers.elementRows(this.stage(stageId).id, groupId);
    const v = this.elementIndexVerdict();
    return v.verified ? { mapping: "fem_eid", sourceType: "ladruno", ids } : { mapping: "unverified", sourceType: "ladruno", reason: v.reason, rawIndex: ids };
  }

  /** A Gauss group's element rows: FEM ids only under a well-formed element_index_space = "fem" (#2079 Q6). */
  elementIds(stageId: string, groupId: string): ElementIds {
    const v = parseVariantGroup(groupId);
    if (v) return this.layerElementIds(stageId, v.layerGroupId);
    return this.gauss.elementIds(this.stage(stageId).id, groupId, this.elementIndexVerdict());
  }

  elementIndexVerdict(): ElementIndexVerdict {
    const p = this.index.provenance;
    return elementIndexVerdictOf(p.state === "present" ? p.attrs.element_index_space : null);
  }

  // -- line stations & local axes (Escalón 2) ---------------------------------

  /**
   * Infer the file's spatial dimension: `INFO@SPATIAL_DIM` when present, else
   * from `MODEL/NODES/COORDINATES` column width (`shape[1]` in `{1, 2, 3}`),
   * matching Python `_file_spatial_dim` (#2081).
   */
  inferSpatialDim(): number | null {
    if (this.index.spatialDim !== null) return this.index.spatialDim;
    const dims = new Set<number>();
    for (const k of this.f.keys()) {
      if (!k.startsWith(STAGE_PREFIX)) continue;
      const st = this.group(this.f, k);
      if (!st.keys().includes("MODEL")) continue;
      const model = this.group(st, "MODEL");
      if (!model.keys().includes("NODES")) continue;
      const nodes = this.group(model, "NODES");
      if (!nodes.keys().includes("COORDINATES")) continue;
      const ds = this.dataset(nodes, "COORDINATES");
      const shape = ds.shape ?? [];
      if (shape.length === 2 && shape[0]! > 0) {
        const w = shape[1]!;
        if (w === 1 || w === 2 || w === 3) dims.add(w);
      }
    }
    if (dims.size === 1) return [...dims][0]!;
    return null;
  }

  /**
   * Canonical line-station components (`N`, `Vy`, `Vz`, `T`, `My`, `Mz`, `eps`,
   * `gammaY`, `gammaZ`, `theta`, `kappaY`, `kappaZ`) available in `stageId`.
   */
  availableLineStations(stageId: string, warningsOut?: string[]): LineStationComponent[] {
    const s = this.stage(stageId);
    if (s.kind === "mode") return [];
    const hostGrp = this.group(this.f, s.name);
    const onElements = this.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS"]);
    if (!onElements) return [];
    const ndm = this.inferSpatialDim();
    const found = new Set<LineStationComponent>();
    // The section stations' xi is checked here, at open, as a read would place them: the app's
    // per-step reads pass no warningsOut, so an evenly spaced fallback or a refusal is said here (#2472).
    const modelElements = this.optionalSubgroup(hostGrp, ["MODEL", "ELEMENTS"]);
    for (const token of onElements.keys()) {
      const rank = tokenRank(token);
      if (rank === null) continue;
      const tokenGrp = this.optionalGroup(onElements, token);
      if (!tokenGrp) {
        warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
        continue;
      }
      for (const key of tokenGrp.keys()) {
        const bucket = this.optionalGroup(tokenGrp, key);
        if (!bucket) {
          warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
          continue;
        }
        const parsed = this.parseBucketBlocks(bucket);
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
            const warning = this.sectionStations(blocks, comp, key, token, ndm, modelElements)?.warning ?? null;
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
    const modelLa = found.size > 0 ? this.optionalSubgroup(hostGrp, ["MODEL", "LOCAL_AXES"]) : null;
    if (modelLa) warnModelLocalAxes(modelLa, this.localAxesReads(warningsOut));
    return LINE_STATION_COMPONENTS.filter((c) => found.has(c));
  }

  /** Alias for `availableLineStations(stageId, warningsOut)`. */
  lineStationComponents(stageId: string, warningsOut?: string[]): LineStationComponent[] {
    return this.availableLineStations(stageId, warningsOut);
  }

  /**
   * Read a line-station slab from `stageId` for `component` (either all steps, a
   * single `step`, or a `stepRange: [k0, k1)` hyperslab), applying the rank 0 >
   * rank 1 > rank 2 > rank 3 per-element source precedence and `local_force_station_signs`.
   */
  readLineStations(
    stageId: string,
    component: string,
    options?: {
      elementIds?: ArrayLike<number>;
      step?: number;
      stepRange?: readonly [number, number];
      warningsOut?: string[];
    },
  ): LadrunoLineStationSlab {
    const s = this.stage(stageId);
    if (s.kind === "mode") {
      throw new LadrunoError("argument", `${this.index.path}: stage ${stageId} is a mode stage; it holds mode shapes at nodes only, so line-station component ${JSON.stringify(component)} cannot be read from it`);
    }
    const canon = normalizeLineStationComponent(component);
    if (!canon) {
      throw new LadrunoError("argument", `unknown line-station component ${JSON.stringify(component)}; expected one of ${LINE_STATION_COMPONENTS.join(", ")}`);
    }
    const step = options?.step;
    const stepRange = options?.stepRange;
    if (step !== undefined) checkStep(s, step);
    if (stepRange !== undefined) {
      const [k0, k1] = stepRange;
      if (!Number.isInteger(k0) || !Number.isInteger(k1) || k0 < 0 || k1 > s.nSteps || k0 >= k1) {
        throw new LadrunoError("argument", `steps ${k0}..${k1} are not a range inside stage ${s.id} (0..${s.nSteps})`);
      }
    }
    const hostGrp = this.group(this.f, s.name);
    const onElements = this.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS"]);
    if (!onElements || onElements.keys().length === 0) {
      throw new LadrunoError(
        "layout",
        `No element results in ${this.index.path} (stage ${stageId}): RESULTS/ON_ELEMENTS is ${onElements ? "empty" : "absent"}, so line-station component ${JSON.stringify(component)} cannot be read`,
      );
    }
    const modelElements = this.optionalSubgroup(hostGrp, ["MODEL", "ELEMENTS"]);
    const ndm = this.inferSpatialDim();
    // The id lookups below are sorted typed arrays, never a Set sized by the element count (V8 caps one at 2^24 entries).
    const filterIds = options?.elementIds ? sortedUniqueIds(Array.from(options.elementIds, Number)) : null;

    interface BucketPart {
      rank: 0 | 1 | 2 | 3;
      /** values per element: each entry is (nStepsRead * nSt) for one element */
      perElement: { eid: number; nSt: number; xi: Float64Array; values: Float64Array }[];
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
      const tokenGrp = this.optionalGroup(onElements, token);
      if (!tokenGrp) {
        options?.warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
        continue;
      }
      for (const key of tokenGrp.keys()) {
        const bucket = this.optionalGroup(tokenGrp, key);
        if (!bucket) {
          options?.warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
          continue;
        }
        const parsed = this.parseBucketBlocks(bucket);
        if ("reason" in parsed) {
          options?.warningsOut?.push(unreadableBucketWarning(token, key, parsed.reason));
          continue;
        }
        if (!parsed.blocks.some((b) => b.level === 2 && b.multiplicity > 0 && b.compNames.some((n) => sectionComponentOf(n, token, ndm) === canon))) {
          continue;
        }
        sectionIds.push(parsed.ids);
        const part = this.readSectionBucketStations(parsed, canon, key, token, ndm, modelElements, filterIds, sliceRange, nStepsTotal, options?.warningsOut);
        if (part) found.push({ rank: 0, perElement: part, nStepsRead });
      }
    }

    const sectionServed = sortedUniqueIds(concatIds(sectionIds));

    // Pass 2: Rank 1..3 (localForce, basicForce, axialForce) buckets.
    for (const token of onElements.keys()) {
      const baseRank = tokenRank(token);
      if (baseRank === null || baseRank === 0) continue;
      const tokenGrp = this.optionalGroup(onElements, token);
      if (!tokenGrp) {
        options?.warningsOut?.push(`${onElements.path}/${token} is not a group; its line stations are left out.`);
        continue;
      }
      for (const key of tokenGrp.keys()) {
        const bucket = this.optionalGroup(tokenGrp, key);
        if (!bucket) {
          options?.warningsOut?.push(unreadableBucketWarning(token, key, `${tokenGrp.path}/${key} is not a group`));
          continue;
        }
        const parsed = this.parseBucketBlocks(bucket);
        if ("reason" in parsed) {
          options?.warningsOut?.push(unreadableBucketWarning(token, key, parsed.reason));
          continue;
        }
        const hasLevel2 = parsed.blocks.some((b) => b.level === 2);
        if (hasLevel2) {
          options?.warningsOut?.push(unreadableBucketWarning(token, key, `${bucket.path} has section-level blocks (LEVELS == 2) under element-level token ${token}`));
          continue;
        }
        const part = this.readElementBucketStations(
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

    const elementNodes = this.stationElementNodes(modelElements, elementIndex);
    const { localAxesQuaternion, localAxesZRec, localAxesSources } = stationLocalAxes(this.readLocalAxes(stageId, { step, warningsOut: options?.warningsOut }), elementIndex);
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
  readLineStationStep(
    stageId: string,
    component: string,
    step: number,
    options?: { elementIds?: ArrayLike<number>; warningsOut?: string[]; skipCompanion?: boolean },
  ): LadrunoLineStationStep {
    const slab = this.readLineStations(stageId, component, { ...options, step });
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
        const compSlab = this.readLineStations(stageId, companionComp, {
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

  // -- zero-length springs --------------------------------------------------

  /** How many zero-length springs `stageId` records a global `force` for (`readSpringStep`); 0 on a mode stage. */
  springCount(stageId: string, warningsOut?: string[]): number {
    return this.springBuckets(stageId, warningsOut).reduce((n, b) => n + b.rows.length, 0);
  }

  /** The springs' node-j force at `step` of `stageId`, bucket by bucket in file order. */
  readSpringStep(stageId: string, step: number): LadrunoSpringStep {
    const s = this.stage(stageId);
    if (!Number.isInteger(step) || step < 0 || step >= s.nSteps) {
      throw new LadrunoError("argument", `step ${step} is outside stage ${stageId} (0..${s.nSteps - 1})`);
    }
    const buckets = this.springBuckets(stageId);
    const n = buckets.reduce((k, b) => k + b.rows.length, 0);
    const out: LadrunoSpringStep = { elementIds: new Float64Array(n), nodes: new Float64Array(n * 2), force: new Float64Array(n * 3), time: s.time[step]! };
    let k = 0;
    for (const b of buckets) {
      const width = b.dataDs.shape![2]!;
      const raw = toFloat64(b.dataDs.slice([[step, step + 1], [], []]), b.dataDs.path);
      for (const r of b.rows) {
        out.elementIds[k] = b.ids[r]!;
        out.nodes[k * 2] = b.nodes[r * 2]!;
        out.nodes[k * 2 + 1] = b.nodes[r * 2 + 1]!;
        for (let c = 0; c < 3; c++) out.force[k * 3 + c] = b.cols[c]! >= 0 ? raw[r * width + b.cols[c]!]! : 0;
        k++;
      }
    }
    return out;
  }

  /**
   * The stage's `force` buckets that hold zero-length springs: a bucket of 2-node
   * elements (`CONNECTIVITY` rows `[eid, iNode, jNode]`) whose columns name node j's
   * translations, keeping the rows whose two nodes coincide in `MODEL/NODES` (a truss
   * shares the spelling, never the zero length). A bucket the rule cannot read warns
   * once, at open, and is left out.
   */
  private springBuckets(stageId: string, warningsOut?: string[]): SpringBucket[] {
    const memo = this.springs.get(stageId);
    if (memo) return memo;
    const found: SpringBucket[] = [];
    this.springs.set(stageId, found);
    const s = this.stage(stageId);
    if (s.kind === "mode") return found;
    const hostGrp = this.group(this.f, s.name);
    const forceGrp = this.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS", "force"]);
    const modelElements = this.optionalSubgroup(hostGrp, ["MODEL", "ELEMENTS"]);
    const nodesGrp = this.optionalSubgroup(hostGrp, ["MODEL", "NODES"]);
    const nodeIdDs = nodesGrp ? this.optionalDataset(nodesGrp, "ID") : null;
    const coordDs = nodesGrp ? this.optionalDataset(nodesGrp, "COORDINATES") : null;
    if (!forceGrp || !modelElements || !nodeIdDs || !coordDs) return found;
    const ndm = this.inferSpatialDim();
    const cshape = coordDs.shape ?? [];
    if (ndm === null || cshape.length !== 2 || cshape[1]! < 1) return found;
    const nodeIds = intsAsNumbers(nodeIdDs);
    const coords = toFloat64(coordDs.value, coordDs.path);
    const cw = cshape[1]!;
    const at = new Map<number, number>();
    let span = 0;
    nodeIds.forEach((id, i) => at.set(id, i));
    for (const v of coords) if (Number.isFinite(v)) span = Math.max(span, Math.abs(v));
    // Coincident within a part in 1e9 of the model's extent: a zeroLength's two nodes are one point.
    const tol = 1e-9 * Math.max(span, 1);
    const coincide = (a: number, b: number): boolean => {
      const ia = at.get(a), ib = at.get(b);
      if (ia === undefined || ib === undefined) return false;
      for (let c = 0; c < cw; c++) if (!(Math.abs(coords[ia * cw + c]! - coords[ib * cw + c]!) <= tol)) return false;
      return true;
    };
    for (const key of forceGrp.keys()) {
      const bucket = this.optionalGroup(forceGrp, key);
      const grp = modelGroupFor(modelElements, key, (n) => this.optionalGroup(modelElements, n));
      const conn = grp ? this.optionalDataset(grp, "CONNECTIVITY") : null;
      const shape = conn?.shape ?? [];
      // Only 2-node element groups can hold a spring; any other (a quad's `force`) is no concern here.
      if (!bucket || !conn || shape.length !== 2 || shape[1] !== 3 || conn.metadata.type !== H5T_INTEGER) continue;
      const raw = intsAsNumbers(conn);
      const ends = new Map<number, [number, number]>();
      for (let r = 0; r < shape[0]!; r++) ends.set(raw[r * 3]!, [raw[r * 3 + 1]!, raw[r * 3 + 2]!]);
      const parsed = this.parseBucketBlocks(bucket);
      if ("reason" in parsed) {
        warningsOut?.push(`force bucket ${JSON.stringify(key)} is unreadable: ${parsed.reason} Its springs are left out.`);
        continue;
      }
      const nodes = new Float64Array(parsed.ids.length * 2).fill(Number.NaN);
      const rows: number[] = [];
      parsed.ids.forEach((eid, r) => {
        const e = ends.get(eid);
        if (!e) return;
        nodes[r * 2] = e[0];
        nodes[r * 2 + 1] = e[1];
        if (coincide(e[0], e[1])) rows.push(r);
      });
      if (rows.length === 0) continue;
      const block = parsed.blocks.length === 1 && parsed.blocks[0]!.level === 0 && parsed.blocks[0]!.multiplicity === 1 ? parsed.blocks[0]! : null;
      const cols = block ? nodeJTranslations(block.compNames, ndm) : null;
      if (!block || !cols) {
        warningsOut?.push(
          `force bucket ${JSON.stringify(key)} holds ${rows.length} zero-length element(s), but its columns (${block ? block.compNames.join(",") : "not one element-level block"}) do not name node j's translations as P<node>_<dof>: its spring arrows are left out.`,
        );
        continue;
      }
      found.push({ dataDs: parsed.dataDs, rows, cols: cols.map((c) => (c < 0 ? -1 : block.colStart + c)) as [number, number, number], ids: parsed.ids, nodes });
    }
    return found;
  }

  // -- beam hinges ----------------------------------------------------------

  /** How many elements record `hingeSummary` in `stageId`; 0 on a mode stage. */
  hingeCount(stageId: string, warningsOut?: string[]): number {
    return this.hingeBuckets(stageId, warningsOut).reduce((n, b) => n + b.ids.length, 0);
  }

  /** Whether the stage is small enough for its colour range to be scanned (`LadrunoHingeStep.range`). */
  hingeRangeScanned(stageId: string): boolean {
    const s = this.stage(stageId);
    return this.hingeBuckets(stageId).reduce((n, b) => n + s.nSteps * b.ids.length * b.dataDs.shape![2]!, 0) <= HINGE_RANGE_MAX_VALUES;
  }

  /** `hingeSummary` at `step` of `stageId`, bucket by bucket in file order. */
  readHingeStep(stageId: string, step: number): LadrunoHingeStep {
    const s = this.stage(stageId);
    checkStep(s, step);
    const buckets = this.hingeBuckets(stageId);
    const n = buckets.reduce((k, b) => k + b.ids.length, 0);
    const width = HINGE_COLUMNS.length;
    const out: LadrunoHingeStep = { elementIds: new Float64Array(n), values: new Float64Array(n * width), range: this.hingeRange(stageId), time: s.time[step]! };
    let k = 0;
    for (const b of buckets) {
      const w = b.dataDs.shape![2]!;
      const raw = toFloat64(b.dataDs.slice([[step, step + 1], [], []]), b.dataDs.path);
      for (let r = 0; r < b.ids.length; r++, k++) {
        out.elementIds[k] = b.ids[r]!;
        for (let c = 0; c < width; c++) out.values[k * width + c] = b.cols[c]! >= 0 ? raw[r * w + b.cols[c]!]! : Number.NaN;
      }
    }
    return out;
  }

  /** One element's `hingeSummary` over the whole of `stageId`; an element that records none is refused by name. */
  readHingeHistory(stageId: string, element: number): LadrunoHingeHistory {
    const s = this.stage(stageId);
    const width = HINGE_COLUMNS.length;
    for (const b of this.hingeBuckets(stageId)) {
      const r = b.ids.indexOf(element);
      if (r < 0) continue;
      const raw = toFloat64(b.dataDs.slice([[0, s.nSteps], [r, r + 1], []]), b.dataDs.path);
      const w = b.dataDs.shape![2]!;
      const values = new Float64Array(s.nSteps * width);
      for (let k = 0; k < s.nSteps; k++) for (let c = 0; c < width; c++) values[k * width + c] = b.cols[c]! >= 0 ? raw[k * w + b.cols[c]!]! : Number.NaN;
      return { element, time: Float64Array.from(s.time), values };
    }
    throw new LadrunoError("argument", `element ${element} records no ${HINGE_TOKEN} in stage ${stageId}`);
  }

  /** The stage's largest |rotation| and |moment|, so a marker's colour means the same at every step. */
  private hingeRange(stageId: string): { rotation: number; moment: number } | null {
    if (this.hingeRanges.has(stageId)) return this.hingeRanges.get(stageId)!;
    const s = this.stage(stageId);
    const buckets = this.hingeBuckets(stageId);
    let range: { rotation: number; moment: number } | null = null;
    if (this.hingeRangeScanned(stageId)) {
      range = { rotation: 0, moment: 0 };
      for (const b of buckets) {
        const w = b.dataDs.shape![2]!;
        const raw = toFloat64(b.dataDs.slice([[0, s.nSteps], [], []]), b.dataDs.path);
        for (let c = 0; c < HINGE_COLUMNS.length; c++) {
          const col = b.cols[c]!;
          if (col < 0) continue;
          const key = c % 2 === 0 ? "rotation" : "moment";
          for (let at = col; at < raw.length; at += w) {
            const v = Math.abs(raw[at]!);
            if (v > range[key]) range[key] = v;
          }
        }
      }
    }
    this.hingeRanges.set(stageId, range);
    return range;
  }

  /** The stage's readable `hingeSummary` buckets. One the rule cannot read warns once, at open, and is left out. */
  private hingeBuckets(stageId: string, warningsOut?: string[]): HingeBucket[] {
    const memo = this.hinges.get(stageId);
    if (memo) return memo;
    const found: HingeBucket[] = [];
    this.hinges.set(stageId, found);
    const s = this.stage(stageId);
    if (s.kind === "mode") return found;
    const grp = this.optionalSubgroup(this.group(this.f, s.name), ["RESULTS", "ON_ELEMENTS", HINGE_TOKEN]);
    if (!grp) return found;
    for (const key of grp.keys()) {
      const leftOut = (why: string) => warningsOut?.push(`${HINGE_TOKEN} bucket ${JSON.stringify(key)} is left out: ${why}`);
      const bucket = this.optionalGroup(grp, key);
      if (!bucket) {
        leftOut("it is not a group");
        continue;
      }
      const parsed = this.parseBucketBlocks(bucket);
      if ("reason" in parsed) {
        leftOut(parsed.reason);
        continue;
      }
      const block = parsed.blocks.length === 1 && parsed.blocks[0]!.level === 0 && parsed.blocks[0]!.multiplicity === 1 ? parsed.blocks[0]! : null;
      const cols = block ? hingeColumnsOf(block.compNames) : null;
      if (!block || !cols) {
        leftOut(`its columns (${block ? block.compNames.join(",") : "not one element-level block"}) are not the hinge columns`);
        continue;
      }
      if (parsed.dataDs.shape![0]! < s.nSteps) {
        leftOut(`it holds ${parsed.dataDs.shape![0]} steps and the stage ${s.nSteps}`);
        continue;
      }
      found.push({ dataDs: parsed.dataDs, ids: parsed.ids, cols: cols.map((c) => (c < 0 ? -1 : block.colStart + c)) });
    }
    return found;
  }

  /**
   * Per-element local frames from `RESULTS/ON_ELEMENTS/LOCAL_AXES` (at `step`, when
   * `options?.step !== undefined`) and `MODEL/LOCAL_AXES/<class>/{ID, FRAME}` (reference).
   */
  readLocalAxes(stageId: string, options?: { elementIds?: ArrayLike<number>; step?: number; warningsOut?: string[] }): LadrunoLocalAxes {
    const s = this.stage(stageId);
    const hostId = this.mode(stageId)?.hostStageId ?? s.id;
    const hostStage = this.stage(hostId);
    const hostGrp = this.group(this.f, hostStage.name);

    // 1. Reference MODEL/LOCAL_AXES; a group that is not read warns through `warningsOut` (reader/ladrunoLocalAxes.ts).
    const modelLa = this.optionalSubgroup(hostGrp, ["MODEL", "LOCAL_AXES"]);
    const groups: FrameRows[] = modelLa ? collectModelLocalAxes(modelLa, this.localAxesReads(options?.warningsOut)) : [];

    // 2. Per-step RESULTS/ON_ELEMENTS/LOCAL_AXES (only when `options?.step !== undefined`; wins over MODEL/LOCAL_AXES).
    //    A malformed bucket is refused by name, never replaced by the reference frame (#2349).
    //    A step that is not an integer inside the host stage is refused, not read as a step-less one.
    const step = options?.step;
    if (step !== undefined) {
      checkStep(hostStage, step);
      const stepLa = this.optionalSubgroup(hostGrp, ["RESULTS", "ON_ELEMENTS", "LOCAL_AXES"]);
      if (stepLa) groups.push(...collectStepLocalAxes(stepLa, step, hostStage.nSteps, this.localAxesReads(options?.warningsOut)));
    }
    return resolveLocalAxes(groups, options?.elementIds);
  }

  // -- the gate ---------------------------------------------------------------

  /** `INFO@GENERATOR` and `INFO@FORMAT_VERSION`, before any other read (schema §2). */
  private gate(path: string): LGroup {
    if (!this.f.keys().includes("INFO")) throw new LadrunoError("generator", `${path} has no INFO group: not a .ladruno written by the Ladruno recorder`);
    const info = this.group(this.f, "INFO");
    const gen = info.attrs["GENERATOR"];
    if (gen === undefined) throw new LadrunoError("generator", `${path} has no INFO@GENERATOR: not a .ladruno written by the Ladruno recorder`);
    const g = oneValue(gen.value);
    if (g !== LADRUNO_GENERATOR) {
      throw new LadrunoError("generator", `${path}: INFO@GENERATOR is ${JSON.stringify(g)}, not ${JSON.stringify(LADRUNO_GENERATOR)} (an .mpco or a foreign HDF5 file)`);
    }
    const fv = info.attrs["FORMAT_VERSION"];
    const v = fv === undefined ? undefined : intOf(oneValue(fv.value));
    if (v === undefined || v === null || !LADRUNO_SUPPORTED_FORMAT_VERSIONS.includes(v)) {
      const shown = fv === undefined ? "absent" : JSON.stringify(String(oneValue(fv.value)));
      throw new LadrunoError(
        "format_version",
        `${path}: INFO@FORMAT_VERSION is ${shown}; this app reads ${LADRUNO_SUPPORTED_FORMAT_VERSIONS.join(", ")} (a newer or older Ladruno format)`,
      );
    }
    return info;
  }

  // -- stages -----------------------------------------------------------------

  /**
   * A stage whose groups do not read, in a file with particles: no FE result, its `KIND` if the
   * object header still gives it (the particle reader checks it), and the reason in `unread`.
   */
  private emptyHost(g: LGroup, id: string, reason: string, particles: boolean): { stage: StageInfo; fileKind: string; onNodes: LGroup | null } {
    let kind: unknown;
    try {
      const a = g.attrs["KIND"];
      kind = a === undefined ? undefined : oneValue(a.value);
    } catch (err) {
      if (!isH5Error(err)) throw err;
    }
    const fileKind = typeof kind === "string" ? kind : "";
    this.columns.set(id, new Map());
    const unread = [`(the stage's groups do not read: ${reason})`];
    if (particles) unread.push(PARTICLES_UNREAD);
    const stage: StageInfo = { id, name: g.path.slice(1), kind: KIND_MAP[fileKind] ?? "static", time: new Float64Array(0), nSteps: 0, partition: "partition_0", nodes: null, gauss: [], unread };
    return { stage, fileKind, onNodes: null };
  }

  /** `cut`: T' of a killed file's stage (schema §7b.2), or null to read the stage as it is. */
  private readHost(g: LGroup, id: string, warnings: string[], readsParticles: boolean, cut: number | null = null): { stage: StageInfo; fileKind: string; onNodes: LGroup | null } {
    const kindAttr = g.attrs["KIND"];
    const kind = kindAttr === undefined ? undefined : oneValue(kindAttr.value);
    if (typeof kind !== "string" || !(kind in KIND_MAP)) {
      throw new LadrunoError("layout", `${g.path}@KIND = ${JSON.stringify(kind ?? null)}; expected static, transient or eigen (schema §2a)`);
    }
    for (const k of g.keys()) if (!STAGE_CHILDREN.has(k)) warnings.push(`${g.path}/${k}: not a stage child of the ladruno schema; not read`);
    const results = g.keys().includes("RESULTS") ? this.group(g, "RESULTS") : null;
    const unread: string[] = [];
    let onNodes: LGroup | null = null;
    let [onElements, elementsAt]: [LGroup | null, number] = [null, 0];
    if (results) {
      for (const b of results.keys()) {
        if (b === "ON_NODES") onNodes = this.group(results, b);
        else if (b === "ON_ELEMENTS") [onElements, elementsAt] = [this.group(results, b), unread.length];
        else if (UNREAD_BUCKETS.has(b)) {
          const bg = this.group(results, b);
          for (const r of bg.keys()) unread.push(`${b}/${r}`);
        } else if (b === "ON_PARTICLES" && readsParticles) unread.push(PARTICLES_UNREAD);
        else unread.push(`${b} (not a RESULTS bucket this reader knows)`);
      }
    }
    const refused: NodalInfo["refused"] = [];
    const accepted: { name: string; group: LGroup; labels: string[]; ids: Float64Array; time: Float64Array }[] = [];
    if (onNodes) {
      for (const name of onNodes.keys()) {
        if (MODAL_GROUPS.includes(name)) continue;
        const r = this.checkResult(onNodes, name, cut);
        if ("reason" in r) refused.push({ component: name, reason: r.reason });
        else accepted.push({ name, ...r });
      }
    }
    // The stage's time is its first readable nodal result's; one that disagrees is refused.
    const first = accepted[0];
    const time = first ? first.time : this.otherTime(results, cut);
    const ids = first ? first.ids : new Float64Array(0);
    const cols = new Map<string, Column>();
    const components: string[] = [];
    for (const a of accepted) {
      if (!sameValues(a.ids, ids)) {
        refused.push({ component: a.name, reason: `${a.group.path}/ID is not the node set of ${first!.group.path}/ID (${a.ids.length} and ${ids.length} nodes)` });
        continue;
      }
      if (!sameValues(a.time, time)) {
        refused.push({ component: a.name, reason: `${a.group.path}/TIME is not the stage's time (${first!.group.path}/TIME)` });
        continue;
      }
      a.labels.forEach((label, c) => {
        const comp = `${a.name}/${label}`;
        components.push(comp);
        cols.set(comp, { path: `${a.group.path}/DATA`, col: c, modal: false });
      });
    }
    const model = this.optionalSubgroup(g, ["MODEL"]);
    const layered = onElements ? this.layers.indexStage(id, onElements, model, time, warnings) : null;
    const elements = onElements ? this.gauss.indexStage(id, onElements, this.optionalSubgroup(g, ["MODEL", "ELEMENTS"]), time, warnings, layered?.claimed) : null;
    unread.splice(elementsAt, 0, ...(elements?.unread ?? []));
    const hasNodal = onNodes !== null && onNodes.keys().some((k) => !MODAL_GROUPS.includes(k));
    const nodes: NodalInfo | null = hasNodal ? { path: onNodes!.path, ids, components, refused } : null;
    this.columns.set(id, cols);
    const stage: StageInfo = {
      id,
      name: g.path.slice(1),
      kind: KIND_MAP[kind]!,
      time,
      nSteps: time.length,
      partition: "partition_0",
      nodes,
      // Layer groups also as element fields (+ face, - face, max over layers; reader/layerVariants.ts). The face
      // variants need the shells' frames: offered when MODEL/LOCAL_AXES has a group of the element class.
      gauss: [
        ...(elements?.gauss ?? []),
        ...variantGroupsOf(layered?.layers ?? [], (lg) => {
          const la = model ? this.optionalSubgroup(model, ["LOCAL_AXES"]) : null;
          return !!la && la.keys().some((k) => k.startsWith(`${lg.classTag}-`));
        }),
      ],
      ...(layered?.layers.length ? { layers: layered.layers } : {}),
      unread,
    };
    return { stage, fileKind: kind, onNodes };
  }

  /**
   * One ON_NODES result, or why it is refused (the seams "degenerate names" and "partial writes").
   * `cut` (a killed file's T', schema §7b.2): its step axes need hold only T' rows, and it is read to T'.
   */
  private checkResult(onNodes: LGroup, name: string, cut: number | null = null): { group: LGroup; labels: string[]; ids: Float64Array; time: Float64Array } | { reason: string } {
    const g = onNodes.get(name);
    const path = `${onNodes.path}/${name}`;
    if (!(g instanceof this.h5.Group)) return { reason: `${path} is not a group` };
    const grp = g as unknown as LGroup;
    const labels = componentLabels(grp);
    if (typeof labels === "string") return { reason: labels };
    for (const k of ["ID", "DATA", "TIME", "STEP"]) if (!grp.keys().includes(k)) return { reason: `${path} has no ${k}` };
    const data = grp.get("DATA");
    if (data instanceof this.h5.Group) return { reason: `${path}/DATA is a group of per-step datasets (the superseded layout of schema §7.0), which this reader does not read` };
    const ds = [grp.get("ID"), data, grp.get("TIME"), grp.get("STEP")];
    if (!ds.every((d) => d instanceof this.h5.Dataset)) return { reason: `${path}: ID, DATA, TIME and STEP must all be datasets` };
    const [idDs, dataDs, timeDs, stepDs] = ds as unknown as LDataset[];
    const idShape = idDs!.shape ?? [];
    if (!(idShape.length === 1 || (idShape.length === 2 && idShape[1] === 1))) return { reason: `${idDs!.path} has shape (${idShape.join(", ")}); expected (n, 1)` };
    if (idDs!.metadata.type !== H5T_INTEGER) return { reason: `${idDs!.path} is not an integer dataset` };
    const ids = uniqueNodeIds(intsAsNumbers(idDs!), this.f.filename, idDs!.path, (m) => new LadrunoError("layout", m));
    const shape = dataDs!.shape ?? [];
    if (shape.length !== 3) return { reason: `${dataDs!.path} has shape (${shape.join(", ")}); expected (T, n, components)` };
    if (dataDs!.metadata.type !== H5T_FLOAT) return { reason: `${dataDs!.path} is not a floating-point dataset (HDF5 class ${dataDs!.metadata.type})` };
    if ((timeDs!.shape ?? []).length !== 1 || timeDs!.metadata.type !== H5T_FLOAT) return { reason: `${timeDs!.path} is not a 1-D floating-point dataset` };
    if ((stepDs!.shape ?? []).length !== 1 || stepDs!.metadata.type !== H5T_INTEGER) return { reason: `${stepDs!.path} is not a 1-D integer dataset` };
    const [T, n, c] = shape as [number, number, number];
    const nTime = timeDs!.shape![0]!;
    const nStep = stepDs!.shape![0]!;
    if (cut !== null) {
      // T' is the fewest rows of every streaming result, so this holds unless the file changed under the read.
      if (T < cut || nTime < cut || nStep < cut) {
        return { reason: `${dataDs!.path} holds ${T} steps, TIME ${nTime} and STEP ${nStep}, fewer than the stage's ${cut} committed steps` };
      }
    } else if (T !== nTime || T !== nStep) {
      return { reason: `${dataDs!.path} holds ${T} steps, TIME ${nTime} and STEP ${nStep}: the step axes disagree (a recorder stopped mid-step)` };
    }
    if (n !== idShape[0]) return { reason: `${dataDs!.path} has ${n} node rows and ${idDs!.path} ${idShape[0]} node ids (a partial write)` };
    if (c !== labels.length) return { reason: `${dataDs!.path} has ${c} component columns and COMPONENTS names ${labels.length} (${labels.join(",")})` };
    return { group: grp, labels, ids, time: toFloat64(cut === null ? timeDs!.value : timeDs!.slice([[0, cut]]), timeDs!.path) };
  }

  /** The time axis of a stage with no readable nodal result: the first TIME under another bucket (Python `_time_for_group`), to `cut` on a killed file. */
  private otherTime(results: LGroup | null, cut: number | null = null): Float64Array {
    if (!results) return new Float64Array(0);
    for (const b of ["ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS"]) {
      if (!results.keys().includes(b)) continue;
      const t = this.findTime(this.group(results, b));
      if (t) return toFloat64(cut === null ? t.value : t.slice([[0, cut]]), t.path);
    }
    return new Float64Array(0);
  }

  private findTime(g: LGroup): LDataset | null {
    for (const k of g.keys()) {
      const item = g.get(k);
      if (k === "TIME" && item instanceof this.h5.Dataset) return item as unknown as LDataset;
      if (item instanceof this.h5.Group) {
        const t = this.findTime(item as unknown as LGroup);
        if (t) return t;
      }
    }
    return null;
  }

  // -- modes ------------------------------------------------------------------

  /** Python `discover_modes` per host, then `mode_stage_layout` over the file. */
  private layModes(hosts: { stage: StageInfo; onNodes: LGroup | null }[], warnings: string[], path: string): { stages: { host: string; stage: StageInfo }[]; facts: LadrunoMode[] } {
    // The modes-snapshot crash rule (schema §7b.2) follows the stage rule: on a killed file opened plainly or
    // through a repaired copy (flags 0x01) a damaged snapshot is skipped with every later one; on one opened at
    // step 2 (flags 0x05) it refuses by name; on a cleanly closed file one that does not open refuses by name.
    const rule = !this.killed ? "clean" : this.opened.step === 2 ? "refuse" : "skip";
    const skip = this.tornSnapshots(hosts, warnings, rule, path);
    const perHost = hosts.map((h) => (h.onNodes ? this.discoverModes(h.onNodes, warnings, skip.get(h.stage.id)) : []));
    const nSets = perHost.reduce((n, sets) => n + sets.length, 0);
    const stages: { host: string; stage: StageInfo }[] = [];
    const facts: LadrunoMode[] = [];
    hosts.forEach((h, hi) => {
      const sets = perHost[hi]!;
      for (const set of sets) {
        for (const m of set.modes) {
          const id = sets.length === 1 ? `${h.stage.id}_mode_${m.index}` : `${h.stage.id}_${set.stepKey.toLowerCase()}_mode_${m.index}`;
          const name = nSets === 1 ? `mode_${m.index}` : `${h.stage.name}/${set.stepKey}/mode_${m.index}`;
          const [frequencyHz, periodS] = eigenScalars(m.lambda, m.index, `${h.stage.name}`, warnings);
          facts.push({ stageId: id, hostStageId: h.stage.id, stepKey: set.stepKey, modeKey: m.key, modeIndex: m.index, eigenvalue: m.lambda, frequencyHz, periodS });
          stages.push({ host: h.stage.id, stage: this.modeStage(h.onNodes!, id, name, set.stepKey, m.key) });
        }
      }
    });
    return { stages, facts };
  }

  /**
   * The modes snapshots the crash rule of schema §7b.2 skips (Python's `_buckets.torn_mode_snapshots`).
   * The snapshots are taken in stage order, then by step. A snapshot is damaged when it does not open, or
   * lacks a `MODE_<j>`: its `MODE_<j>` keys have a gap, or the modal groups disagree on its modes. A smaller
   * snapshot after a larger one is not damage: the writer stores one snapshot per eigen call, with that
   * call's mode count. `rule` follows the stage rule: "skip" (a killed file opened plainly or through a
   * repaired copy, flags 0x01) skips the first damaged snapshot with every later one, in its stage and every
   * later stage, and a warning names them; "refuse" (flags 0x05, where every stage must read) refuses any
   * damage by name; "clean" (a cleanly closed file, or a superblock the SWMR recorder never wrote) refuses
   * by name only a snapshot that does not open, and `discoverModes` reads the rest as before.
   * Returns stage id -> skipped `STEP_<k>` keys (`ALL_SNAPSHOTS`: the stage's modes DATA does not list).
   */
  private tornSnapshots(hosts: { stage: StageInfo; onNodes: LGroup | null }[], warnings: string[], rule: "skip" | "refuse" | "clean", path: string): Map<string, Set<string>> {
    const isGroup = (x: unknown): x is LGroup => x instanceof this.h5.Group;
    const isDataset = (x: unknown): x is LDataset => x instanceof this.h5.Dataset;
    const child = (g: LGroup, name: string): unknown => {
      if (!g.keys().includes(name)) throw new Error(`${g.path} has no ${name}`);
      return g.get(name);
    };
    const groupOf = (g: LGroup, name: string): LGroup => {
      const x = child(g, name);
      if (!isGroup(x)) throw new Error(`${g.path}/${name} is not a group`);
      return x;
    };
    const whole = rule !== "clean";
    const order: { host: { stage: StageInfo; onNodes: LGroup }; groups: string[]; step: string | null }[] = [];
    for (const h of hosts) {
      if (!h.onNodes) continue;
      const host = { stage: h.stage, onNodes: h.onNodes };
      try {
        let groups = MODAL_GROUPS.filter((n) => h.onNodes!.keys().includes(n));
        // discoverModes refuses a group without DATA by name.
        if (!whole) groups = groups.filter((n) => groupOf(h.onNodes!, n).keys().includes("DATA"));
        const keys = new Set<string>();
        for (const g of groups) for (const k of groupOf(groupOf(h.onNodes, g), "DATA").keys()) if (k.startsWith("STEP_")) keys.add(k);
        const steps = [...keys].sort((a, b) => Number(a.slice(5)) - Number(b.slice(5)));
        for (const step of steps) order.push({ host, groups, step });
      } catch {
        order.push({ host, groups: [], step: null });
      }
    }
    const readSnapshot = (e: (typeof order)[number]): void => {
      if (e.step === null) throw new Error("its modes DATA does not list");
      const counts: number[] = [];
      for (const name of e.groups) {
        const data = groupOf(groupOf(e.host.onNodes, name), "DATA");
        if (!data.keys().includes(e.step)) {
          if (whole) throw new Error(`${data.path} has no ${e.step}`);
          continue;
        }
        const sg = groupOf(data, e.step);
        const keys = sg.keys().filter((k) => k.startsWith("MODE_"));
        for (const k of keys) {
          const ds = sg.get(k);
          if (!isDataset(ds) || ds.shape === null) throw new Error(`${sg.path}/${k} does not open as a dataset`);
        }
        const idx = keys.map((k) => Number(k.slice(5))).sort((a, b) => a - b);
        if (whole && (idx.length === 0 || idx.some((x, i) => x !== i))) throw new Error(`${sg.path} holds modes [${idx.join(", ")}], not MODE_0..MODE_<m-1>: it lacks a mode`);
        counts.push(idx.length);
      }
      if (whole && new Set(counts).size > 1) throw new Error(`${e.step}: the modal groups ${e.groups.join(", ")} hold ${counts.join(", ")} modes: one lacks a mode`);
    };
    let tornAt = -1;
    let why = "";
    for (let i = 0; i < order.length; i++) {
      try {
        readSnapshot(order[i]!);
      } catch (err) {
        tornAt = i;
        why = (err instanceof Error ? err.message : String(err)).split("\n")[0]!;
        break;
      }
    }
    const skip = new Map<string, Set<string>>();
    if (tornAt < 0) return skip;
    const torn = order.slice(tornAt);
    const first = torn[0]!;
    const where = `${path} ${first.host.stage.name}/${first.step ?? "DATA"}`;
    if (rule === "refuse") {
      throw new LadrunoError("layout", `the modes snapshot ${where} does not read whole (${why}) in a file killed with SWMR armed (superblock flags 0x05), where every snapshot must read: corruption (schema §7b.2)`);
    }
    if (rule === "clean") {
      throw new LadrunoError("layout", `the modes snapshot ${where} does not open (${why}) in a file a writer closed, so it is corruption, not a snapshot a kill left half written (schema §7b.2)`);
    }
    for (const e of torn) {
      const set = skip.get(e.host.stage.id) ?? new Set<string>();
      set.add(e.step ?? ALL_SNAPSHOTS);
      skip.set(e.host.stage.id, set);
    }
    warnings.push(
      `the modes snapshot ${first.host.stage.name}/${first.step ?? "DATA"} does not read whole (${why}); it was being written when the run was killed, so it is skipped with every later snapshot (schema §7b.2): ${torn.map((e) => `${e.host.stage.name}/${e.step ?? "DATA"}`).join(", ")}`,
    );
    return skip;
  }

  /**
   * Every modal set under ON_NODES, ordered by step, modes by index. The
   * translational group is the reference; the rotational one, when both
   * exist, lists the same steps, modes and eigenvalues, or the file is
   * refused. A group without DATA, or a MODE_<k> without LAMBDA, is refused.
   */
  private discoverModes(onNodes: LGroup, warnings: string[], skip?: Set<string>): { stepKey: string; modes: { key: string; index: number; lambda: number }[] }[] {
    const names = MODAL_GROUPS.filter((n) => onNodes.keys().includes(n));
    if (names.length === 0 || skip?.has(ALL_SNAPSHOTS)) return [];
    const perGroup = names.map((name) => {
      const g = this.group(onNodes, name);
      if (!g.keys().includes("DATA")) throw new LadrunoError("layout", `${g.path} has no DATA group; the modal record is incomplete`);
      const data = this.group(g, "DATA");
      const sets: { stepKey: string; modes: { key: string; index: number; lambda: number }[] }[] = [];
      for (const stepKey of keyed(data, "STEP_", warnings)) {
        if (skip?.has(stepKey)) continue;
        const sg = this.group(data, stepKey);
        const modes = keyed(sg, "MODE_", warnings).map((key) => {
          const ds = this.dataset(sg, key);
          const lam = ds.attrs["LAMBDA"];
          const v = lam === undefined ? undefined : oneValue(lam.value);
          if (typeof v !== "number") throw new LadrunoError("layout", `${ds.path} has no numeric LAMBDA attribute; the eigenvalue of this mode is not recorded`);
          return { key, index: Number(key.slice("MODE_".length)) + 1, lambda: v };
        });
        if (modes.length > 0) sets.push({ stepKey, modes });
      }
      return sets;
    });
    const ref = JSON.stringify(perGroup[0]);
    names.slice(1).forEach((name, i) => {
      if (JSON.stringify(perGroup[i + 1]) !== ref) {
        throw new LadrunoError("layout", `${onNodes.path}/${name} lists different modes or eigenvalues than ${onNodes.path}/${names[0]}; the modal record is inconsistent`);
      }
    });
    return perGroup[0]!;
  }

  /** A mode stage: one step at time 0, the modal groups' columns as its components. */
  private modeStage(onNodes: LGroup, id: string, name: string, stepKey: string, modeKey: string): StageInfo {
    const refused: NodalInfo["refused"] = [];
    const cols = new Map<string, Column>();
    const components: string[] = [];
    let ids: Float64Array | null = null;
    let firstPath = "";
    for (const group of MODAL_GROUPS) {
      if (!onNodes.keys().includes(group)) continue;
      const g = this.group(onNodes, group);
      const labels = componentLabels(g);
      if (typeof labels === "string") {
        refused.push({ component: group, reason: labels });
        continue;
      }
      if (!g.keys().includes("ID")) {
        refused.push({ component: group, reason: `${g.path} has no ID` });
        continue;
      }
      const idDs = this.dataset(g, "ID");
      const idShape = idDs.shape ?? [];
      if (!(idShape.length === 1 || (idShape.length === 2 && idShape[1] === 1)) || idDs.metadata.type !== H5T_INTEGER) {
        refused.push({ component: group, reason: `${idDs.path} is not an (n, 1) integer dataset` });
        continue;
      }
      const ds = this.dataset(this.group(this.group(g, "DATA"), stepKey), modeKey);
      const shape = ds.shape ?? [];
      if (ds.metadata.type !== H5T_FLOAT) {
        refused.push({ component: group, reason: `${ds.path} is not a floating-point dataset` });
        continue;
      }
      if (shape.length !== 2 || shape[0] !== idShape[0] || shape[1] !== labels.length) {
        refused.push({ component: group, reason: `${ds.path} has shape (${shape.join(", ")}); ID has ${idShape[0]} nodes and COMPONENTS names ${labels.length} (a partial write)` });
        continue;
      }
      const these = uniqueNodeIds(intsAsNumbers(idDs), this.f.filename, idDs.path, (m) => new LadrunoError("layout", m));
      if (ids === null) {
        ids = these;
        firstPath = idDs.path;
      } else if (!sameValues(ids, these)) {
        refused.push({ component: group, reason: `${idDs.path} is not the node set of ${firstPath}` });
        continue;
      }
      labels.forEach((label, c) => {
        const comp = `${group}/${label}`;
        components.push(comp);
        cols.set(comp, { path: ds.path, col: c, modal: true });
      });
    }
    this.columns.set(id, cols);
    return {
      id,
      name,
      kind: "mode",
      time: new Float64Array([0]),
      nSteps: 1,
      partition: "partition_0",
      nodes: { path: onNodes.path, ids: ids ?? new Float64Array(0), components, refused },
      gauss: [],
      unread: [],
    };
  }

  // -- provenance -------------------------------------------------------------

  /** INFO/PROVENANCE, attribute by attribute (schema §7b.1). */
  private readProvenance(info: LGroup): LadrunoProvenance {
    let infoNames: string[];
    try {
      infoNames = info.keys();
    } catch (err) {
      // Provenance is informative and the results may be whole, so this does not refuse the file.
      if (!isH5Error(err)) throw err;
      return { state: "absent", reason: `whether the file has INFO/PROVENANCE is unknown: ${err.message}` };
    }
    if (!infoNames.includes("PROVENANCE")) {
      return { state: "absent", reason: "the file has no INFO/PROVENANCE group (the recorder creates it empty; this file was not written by a recorder that does)" };
    }
    const g = this.group(info, "PROVENANCE");
    const attrs = {} as Record<ProvenanceAttr, ProvenanceFact>;
    let stageNames: string[] | null = null;
    let stageDisplayNames: string[] | null = null;
    let unsupported: string[] | null = null;
    let units: UnitSystemId | null = null;
    for (const name of PROVENANCE_ATTRS) {
      const fact = provenanceFact(g.attrs[name], name);
      if (fact.state === "present" && PROVENANCE_JSON_LISTS.has(name)) {
        const list = jsonStringList(fact.value);
        if (list === null) {
          attrs[name] = { state: "malformed", reason: `@${name} = ${JSON.stringify(fact.value)} is not a JSON array of strings` };
          continue;
        }
        if (name === "stage_names") stageNames = list;
        else if (name === "stage_display_names") stageDisplayNames = list;
        else unsupported = list;
      }
      if (fact.state === "present" && name === "element_index_space" && fact.value !== "fem") {
        attrs[name] = { state: "malformed", reason: `@element_index_space = ${JSON.stringify(fact.value)}; §7b.1 allows "fem" or no attribute` };
        continue;
      }
      if (fact.state === "present" && name === "units") {
        const parsed = parseDeclaredUnits(fact.value);
        if (parsed === null) {
          attrs[name] = { state: "malformed", reason: `@units = ${JSON.stringify(fact.value)}; expected one of ${UNIT_SYSTEM_IDS.join(", ")}` };
          continue;
        }
        units = parsed;
      }
      if (fact.state === "present" && (name === "model_hash" || name === "fem_hash") && fact.value === "") {
        attrs[name] = { state: "malformed", reason: `@${name} is an empty string` };
        continue;
      }
      attrs[name] = fact;
    }
    const known = new Set<string>(PROVENANCE_ATTRS);
    const other = Object.keys(g.attrs).filter((k) => !known.has(k)).sort();
    return { state: "present", attrs, stageNames, stageDisplayNames, unsupported, units, other };
  }

  // -- helpers ----------------------------------------------------------------

  private column(s: StageInfo, component: string): Column {
    const col = this.columns.get(s.id)?.get(component);
    if (!col) {
      const known = s.nodes?.components ?? [];
      throw new LadrunoError("argument", `stage ${s.id} has no component ${JSON.stringify(component)}; it has ${known.length > 0 ? known.join(", ") : "none"}`);
    }
    return col;
  }

  private datasetAt(path: string): LDataset {
    const d = this.f.get(path);
    if (!(d instanceof this.h5.Dataset)) throw new LadrunoError("layout", `${path} is not a dataset`);
    return d as unknown as LDataset;
  }

  private group(parent: LGroup, name: string): LGroup {
    const path = parent.path === "/" ? `/${name}` : `${parent.path}/${name}`;
    if (!parent.keys().includes(name)) throw new LadrunoMissingError(`missing group ${path}`);
    const g = parent.get(name);
    if (!(g instanceof this.h5.Group)) throw new LadrunoError("layout", `${path} is not a group`);
    return g as unknown as LGroup;
  }

  private dataset(parent: LGroup, name: string): LDataset {
    const path = parent.path === "/" ? `/${name}` : `${parent.path}/${name}`;
    if (!parent.keys().includes(name)) throw new LadrunoMissingError(`missing dataset ${path}`);
    const d = parent.get(name);
    if (!(d instanceof this.h5.Dataset)) throw new LadrunoError("layout", `${path} is not a dataset`);
    return d as unknown as LDataset;
  }

  private optionalGroup(parent: LGroup, name: string): LGroup | null {
    if (!parent.keys().includes(name)) return null;
    const g = parent.get(name);
    return g instanceof this.h5.Group ? (g as unknown as LGroup) : null;
  }

  private optionalDataset(parent: LGroup, name: string): LDataset | null {
    if (!parent.keys().includes(name)) return null;
    const d = parent.get(name);
    return d instanceof this.h5.Dataset ? (d as unknown as LDataset) : null;
  }

  private optionalSubgroup(parent: LGroup, path: readonly string[]): LGroup | null {
    let cur: LGroup | null = parent;
    for (const seg of path) {
      if (!cur) return null;
      cur = this.optionalGroup(cur, seg);
    }
    return cur;
  }

  /**
   * Parse a `.ladruno` element bucket (`COLUMN_MAP` + `COMP_NAMES`, or direct
   * `@COMPONENTS` + `@LEVELS`), plus its `ID` and `DATA` datasets.
   */
  private parseBucketBlocks(
    bucket: LGroup,
  ): { ids: Float64Array; dataDs: LDataset; width: number; blocks: BucketBlock[] } | { reason: string } {
    for (const k of ["ID", "DATA", "TIME", "STEP"]) {
      if (!bucket.keys().includes(k)) return { reason: `${bucket.path} has no ${k}` };
    }
    const idNode = bucket.get("ID");
    const dataNode = bucket.get("DATA");
    const timeNode = bucket.get("TIME");
    const stepNode = bucket.get("STEP");
    if (
      !(idNode instanceof this.h5.Dataset) ||
      !(dataNode instanceof this.h5.Dataset) ||
      !(timeNode instanceof this.h5.Dataset) ||
      !(stepNode instanceof this.h5.Dataset)
    ) {
      return { reason: `${bucket.path}: ID, DATA, TIME and STEP must all be datasets` };
    }
    const idDs = idNode as unknown as LDataset;
    const dataDs = dataNode as unknown as LDataset;
    const timeDs = timeNode as unknown as LDataset;
    const stepDs = stepNode as unknown as LDataset;
    const idShape = idDs.shape ?? [];
    if (!(idShape.length === 1 || (idShape.length === 2 && idShape[1] === 1)) || idDs.metadata.type !== H5T_INTEGER) {
      return { reason: `${idDs.path} is not an (n, 1) integer dataset` };
    }
    const shape = dataDs.shape ?? [];
    if (shape.length !== 3 || dataDs.metadata.type !== H5T_FLOAT) {
      return { reason: `${dataDs.path} is not a 3-D floating-point dataset` };
    }
    const [T, nE, width] = shape as [number, number, number];
    if (T !== (timeDs.shape?.[0] ?? -1) || T !== (stepDs.shape?.[0] ?? -1)) {
      return { reason: `${dataDs.path} step axis (${T}) disagrees with TIME/STEP` };
    }
    if (nE !== idShape[0]) {
      return { reason: `${dataDs.path} element axis (${nE}) disagrees with ID (${idShape[0]})` };
    }
    const ids = intsAsNumbers(idDs);

    if (bucket.keys().includes("COLUMN_MAP")) {
      const cm = this.optionalGroup(bucket, "COLUMN_MAP");
      if (!cm) return { reason: `${bucket.path}/COLUMN_MAP is not a group` };
      if (!cm.keys().includes("LEVELS") || !cm.keys().includes("GAUSS_ID")) {
        return { reason: `${cm.path} is missing LEVELS or GAUSS_ID` };
      }
      const levelsDs = this.dataset(cm, "LEVELS");
      const gaussDs = this.dataset(cm, "GAUSS_ID");
      const levels = intsAsNumbers(levelsDs);
      const gauss = intsAsNumbers(gaussDs);
      const nBlocks = levels.length;
      const lines = parseCompNames(cm.path, cm.attrs["COMP_NAMES"]?.value, nBlocks, "LEVELS");
      if (typeof lines === "string") return { reason: lines };
      const mult = cm.keys().includes("MULTIPLICITY") ? intsAsNumbers(this.dataset(cm, "MULTIPLICITY")) : null;
      const blocks: BucketBlock[] = [];
      let col = 0;
      for (let i = 0; i < nBlocks; i++) {
        const names = lines[i]!;
        const m = mult && i < mult.length ? Math.trunc(mult[i]!) : 1;
        blocks.push({
          level: Math.trunc(levels[i]!),
          gaussId: Math.trunc(gauss[i] ?? -1),
          compNames: names,
          colStart: col,
          multiplicity: m,
        });
        col += names.length * m;
      }
      if (col !== width) {
        return { reason: `COLUMN_MAP block widths sum to ${col} but DATA has ${width} columns — malformed .ladruno bucket.` };
      }
      return { ids, dataDs, width, blocks };
    }

    // Fallback for simplified buckets carrying `@COMPONENTS` and `@LEVELS` directly on `bucket`.
    const labels = componentLabels(bucket);
    if (typeof labels === "string") return { reason: labels };
    if (width % labels.length !== 0) {
      return { reason: `${bucket.path}/DATA width ${width} is not a multiple of COMPONENTS length ${labels.length}` };
    }
    const level = optionalInt(bucket, "LEVELS") ?? 0;
    const mult = width / labels.length;
    if (level === 2) {
      const gaussIds = bucket.keys().includes("GAUSS_ID") ? intsAsNumbers(this.dataset(bucket, "GAUSS_ID")) : null;
      const blocks: BucketBlock[] = [];
      for (let s = 0; s < mult; s++) {
        blocks.push({
          level: 2,
          gaussId: gaussIds && s < gaussIds.length ? Math.trunc(gaussIds[s]!) : s,
          compNames: labels,
          colStart: s * labels.length,
          multiplicity: 1,
        });
      }
      return { ids, dataDs, width, blocks };
    }
    return {
      ids,
      dataDs,
      width,
      blocks: [{ level, gaussId: -1, compNames: labels, colStart: 0, multiplicity: mult }],
    };
  }

  /**
   * The first natural coordinate of each GP_PARAM row of the bucket's element group
   * (`modelGroupFor`) as line-station xi, or null when the group has none. A missing
   * or unknown PARAM_DOMAIN, or a row that is not a finite xi in [-1, 1], is refused
   * (reader/ladrunoGauss.ts `lineGpParamXi`).
   */
  private gpParamFor(modelElements: LGroup | null, bucketKey: string): { path: string; xi: Float64Array } | null {
    const grp = modelGroupFor(modelElements, bucketKey, (n) => this.optionalGroup(modelElements!, n));
    const quad = grp ? this.optionalGroup(grp, "QUADRATURE") : null;
    if (!grp || !quad || !quad.keys().includes("GP_PARAM")) return null;
    const ds = this.dataset(quad, "GP_PARAM");
    const shape = ds.shape ?? [];
    const cols = shape.length === 2 ? shape[1]! : 1;
    const nRows = shape[0] ?? 0;
    if (nRows === 0 || cols === 0) return null;
    const raw = toFloat64(ds.value, ds.path);
    const firstCol = cols === 1 ? raw : Float64Array.from({ length: nRows }, (_, i) => raw[i * cols]!);
    const rows = { path: ds.path, group: grp.path, paramDomain: optionalText(grp, "PARAM_DOMAIN"), xi: firstCol };
    return { path: ds.path, xi: lineGpParamXi(rows, (m) => new LadrunoError("layout", `${this.f.filename}: ${m}`)) };
  }

  /**
   * Solver end nodes `[iNode, jNode]` per station row from `MODEL/ELEMENTS/<group>/CONNECTIVITY`
   * (`[eid, iNode, ..., jNode]`), or null when `MODEL/ELEMENTS` records none for `elementIndex`.
   */
  private stationElementNodes(modelElements: LGroup | null, elementIndex: Float64Array): Float64Array | null {
    if (!modelElements || elementIndex.length === 0) return null;
    const ids = sortedUniqueIds(elementIndex);
    const endNodes = new Float64Array(ids.length * 2).fill(Number.NaN);
    let anyFound = false;
    for (const k of modelElements.keys()) {
      const grp = this.optionalGroup(modelElements, k);
      const ds = grp ? this.optionalDataset(grp, "CONNECTIVITY") : null;
      const shape = ds?.shape ?? [];
      if (!ds || shape.length !== 2 || shape[0]! <= 0 || shape[1]! < 3 || ds.metadata.type !== H5T_INTEGER) continue;
      const [nRows, cols] = [shape[0]!, shape[1]!];
      const raw = intsAsNumbers(ds);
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
  private sectionStations(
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
    const gpParam = this.gpParamFor(modelElements, bucketKey);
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

  private readSectionBucketStations(
    parsed: { ids: Float64Array; dataDs: LDataset; width: number; blocks: BucketBlock[] },
    component: LineStationComponent,
    bucketKey: string,
    token: string,
    ndm: number | null,
    modelElements: LGroup | null,
    filterIds: Float64Array | null,
    sliceRange: readonly [number, number] | undefined,
    nStepsTotal: number,
    warningsOut?: string[],
  ): { eid: number; nSt: number; xi: Float64Array; values: Float64Array }[] | null {
    const selectedRows: { row: number; eid: number }[] = [];
    for (let row = 0; row < parsed.ids.length; row++) {
      const eid = parsed.ids[row]!;
      if (!filterIds || rowOf(filterIds, eid) >= 0) selectedRows.push({ row, eid });
    }
    if (selectedRows.length === 0) return null;

    const stations = this.sectionStations(parsed.blocks, component, bucketKey, token, ndm, modelElements);
    if (stations === null) return null;
    if (stations.warning !== null) warningsOut?.push(stations.warning);
    return this.sliceElementStationColumns(parsed.dataDs, parsed.ids.length, parsed.width, selectedRows, stations.cols, stations.xi, null, sliceRange, nStepsTotal);
  }

  private readElementBucketStations(
    parsed: { ids: Float64Array; dataDs: LDataset; width: number; blocks: BucketBlock[] },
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
  ): { eid: number; nSt: number; xi: Float64Array; values: Float64Array }[] | null {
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
    return this.sliceElementStationColumns(parsed.dataDs, parsed.ids.length, parsed.width, selectedRows, cols, xi, signs, sliceRange, nStepsTotal);
  }

  private sliceElementStationColumns(
    dataDs: LDataset,
    nElementsInBucket: number,
    width: number,
    selectedRows: readonly { row: number; eid: number }[],
    cols: readonly number[],
    xi: Float64Array,
    signs: readonly [number, number] | null,
    sliceRange: readonly [number, number] | undefined,
    nStepsTotal: number,
  ): { eid: number; nSt: number; xi: Float64Array; values: Float64Array }[] {
    const nSt = cols.length;
    const nStepsRead = sliceRange !== undefined ? sliceRange[1] - sliceRange[0] : nStepsTotal;
    const raw =
      sliceRange !== undefined
        ? toFloat64(dataDs.slice([[sliceRange[0], sliceRange[1]], [], []]), dataDs.path)
        : toFloat64(dataDs.value, dataDs.path);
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

  /** The group, dataset and dtype reads reader/ladrunoLocalAxes.ts takes from this file; a group it does not read warns into `warningsOut`. */
  private localAxesReads(warningsOut: string[] | undefined): LocalAxesReads {
    return { optionalGroup: (p: LGroup, n) => this.optionalGroup(p, n), dataset: (p: LGroup, n) => this.dataset(p, n), optionalDataset: (p: LGroup, n) => this.optionalDataset(p, n), stepSlice: (d: LDataset, step) => toFloat64(d.slice([[step, step + 1], [], []]), d.path), ints: intsAsNumbers, floats: toFloat64, file: this.f.filename, fail: (m) => new LadrunoError("layout", m), warn: (m) => warningsOut?.push(m) };
  }
}

/** One §7b.1 attribute: present only as a scalar, variable-length UTF-8 string. */
function provenanceFact(attr: LAttr | undefined, name: string): ProvenanceFact {
  if (attr === undefined) return { state: "absent" };
  const m = attr.metadata;
  const scalar = Array.isArray(m.shape) && m.shape.length === 0;
  // The HDF5 class first, then the shape: h5wasm returns a shape-(1,) string as an array, so the
  // value's JS type is checked last, once a scalar string is all it can be.
  if (m.type !== H5T_STRING) return { state: "malformed", reason: `@${name} is not a string (HDF5 class ${m.type})` };
  if (!scalar) return { state: "malformed", reason: `@${name} is a string array of shape (${(m.shape ?? []).join(", ")}), not a scalar` };
  if (m.vlen !== true) return { state: "malformed", reason: `@${name} is a fixed-length string, not the variable-length UTF-8 string §7b.1 specifies` };
  if (m.cset !== H5T_CSET_UTF8) return { state: "malformed", reason: `@${name} is an ASCII-charset string, not the variable-length UTF-8 string §7b.1 specifies` };
  if (typeof attr.value !== "string") return { state: "malformed", reason: `@${name} read as ${Object.prototype.toString.call(attr.value)}, not a string` };
  return { state: "present", value: attr.value };
}

/**
 * Lineage from a well-formed `fem_hash`, with `model_hash` when that is present and well
 * formed; otherwise why not. An absent `model_hash` is a stamp against a bare FEMData
 * archive, paired by `fem_hash` alone (ADR 0133 D2); a malformed one is never read as absent.
 */
function lineageOf(p: LadrunoProvenance): { lineage: LadrunoLineage | null; reason: string | null } {
  if (p.state === "absent") return { lineage: null, reason: p.reason };
  const m = p.attrs.model_hash;
  const f = p.attrs.fem_hash;
  if (f.state === "present" && m.state === "present") return { lineage: { modelHash: m.value, femHash: f.value }, reason: null };
  if (f.state === "present" && m.state === "absent") return { lineage: { modelHash: null, femHash: f.value }, reason: null };
  const why = (key: string, x: ProvenanceFact) => (x.state === "absent" ? `INFO/PROVENANCE has no @${key}` : x.state === "malformed" ? x.reason : null);
  const reasons = [why("model_hash", m), why("fem_hash", f)].filter((r): r is string => r !== null);
  return { lineage: null, reason: `${reasons.join("; ")}: the file is not stamped for pairing (schema §7b.1)` };
}

function jsonStringList(text: string): string[] | null {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    return null;
  }
  return Array.isArray(v) && v.every((x) => typeof x === "string") ? (v as string[]) : null;
}

/** A result's COMPONENTS labels, or why there are none (the seam "empty names"). */
function componentLabels(g: LGroup): string[] | string {
  const a = g.attrs["COMPONENTS"];
  if (a === undefined) return `${g.path} has no COMPONENTS attribute`;
  const v = oneValue(a.value);
  if (typeof v !== "string") return `${g.path}@COMPONENTS is not a string`;
  const labels = v.split(",").map((t) => t.trim());
  if (labels.length === 0 || labels.some((t) => t === "")) return `${g.path}@COMPONENTS = ${JSON.stringify(v)} has an empty label`;
  if (new Set(labels).size !== labels.length) return `${g.path}@COMPONENTS = ${JSON.stringify(v)} repeats a label`;
  return labels;
}

/** `<prefix><int>` children, sorted by the integer; any other child warns (Python `_keyed`). */
function keyed(g: LGroup, prefix: string, warnings: string[]): string[] {
  const out: string[] = [];
  for (const k of g.keys()) {
    if (!k.startsWith(prefix)) {
      warnings.push(`${g.path}/${k}: not a ${prefix}<k> child; not read`);
      continue;
    }
    if (!/^\d+$/.test(k.slice(prefix.length))) throw new LadrunoError("layout", `${g.path}/${k}: ${prefix} is not followed by an integer`);
    out.push(k);
  }
  return out.sort((a, b) => Number(a.slice(prefix.length)) - Number(b.slice(prefix.length)));
}

/** Python `eigen_scalars`: (frequency, period) from LAMBDA; a non-positive one warns and reads 0, 0. */
function eigenScalars(lambda: number, modeIndex: number, source: string, warnings: string[]): [number, number] {
  if (lambda > 0) {
    const omega = Math.sqrt(lambda);
    return [omega / (2 * Math.PI), (2 * Math.PI) / omega];
  }
  warnings.push(`${source}: mode ${modeIndex} has a non-positive eigenvalue (${lambda}); a spurious or unstable mode. Its frequency and period read 0`);
  return [0, 0];
}

function optionalInt(g: LGroup, key: string): number | null {
  const a = g.attrs[key];
  if (a === undefined) return null;
  const v = intOf(oneValue(a.value));
  if (v === null) throw new LadrunoError("layout", `${g.path}@${key} is not an integer`);
  return v;
}

/** A text attribute, trimmed of NULs and spaces as Python's `partition_manifest` does, or null when absent. */
const optionalText = (g: LGroup, key: string): string | null => (g.attrs[key] === undefined ? null : String(oneValue(g.attrs[key]!.value)).replace(/^[\0 ]+|[\0 ]+$/g, ""));

function checkStep(s: StageInfo, step: number): void {
  if (!Number.isInteger(step) || step < 0 || step >= s.nSteps) {
    throw new LadrunoError("argument", `step ${step} is outside stage ${s.id} (0..${s.nSteps - 1})`);
  }
}

function sameValues(a: Float64Array, b: Float64Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** float64 passes through; float32 is cast; anything else is refused. */
function toFloat64(v: unknown, where: string): Float64Array {
  if (v instanceof Float64Array) return v;
  if (v instanceof Float32Array) return Float64Array.from(v);
  throw new LadrunoError("dtype", `${where}: read returned ${Object.prototype.toString.call(v)}, not float32 or float64`);
}

function intsAsNumbers(ds: LDataset): Float64Array {
  const v = ds.value;
  if (v instanceof BigInt64Array) {
    const out = new Float64Array(v.length);
    for (let i = 0; i < v.length; i++) {
      const x = v[i]!;
      if (x > BigInt(Number.MAX_SAFE_INTEGER) || x < BigInt(Number.MIN_SAFE_INTEGER)) throw new LadrunoError("dtype", `${ds.path}[${i}] = ${x} is not a safe integer`);
      out[i] = Number(x);
    }
    return out;
  }
  if (v instanceof Int32Array || v instanceof Uint32Array || v instanceof Int16Array || v instanceof Int8Array) return Float64Array.from(v);
  throw new LadrunoError("dtype", `${ds.path} is not an integer dataset`);
}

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

interface BucketBlock {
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

const CANONICAL_COMPONENT_ALIASES: Readonly<Record<string, LineStationComponent>> = {
  N: "N",
  axial_force: "N",
  Vy: "Vy",
  shear_y: "Vy",
  Vz: "Vz",
  shear_z: "Vz",
  T: "T",
  torsion: "T",
  My: "My",
  bending_moment_y: "My",
  Mz: "Mz",
  bending_moment_z: "Mz",
  eps: "eps",
  axial_strain: "eps",
  gammaY: "gammaY",
  shear_strain_y: "gammaY",
  gammaZ: "gammaZ",
  shear_strain_z: "gammaZ",
  theta: "theta",
  torsional_strain: "theta",
  kappaY: "kappaY",
  curvature_y: "kappaY",
  kappaZ: "kappaZ",
  curvature_z: "kappaZ",
};

/** Normalize a short (`"Mz"`) or canonical (`"bending_moment_z"`) line-station component name. */
export function normalizeLineStationComponent(raw: string): LineStationComponent | null {
  return CANONICAL_COMPONENT_ALIASES[raw.trim()] ?? null;
}

/**
 * Source rank of an `ON_ELEMENTS` token:
 * - 0: `section.force`, `section.deformation`, or any `section.*` (non-fiber) bucket
 * - 1: `localForce` / `localForces`
 * - 2: `basicForce` / `basicForces`
 * - 3: `axialForce`
 * - null: not a line-station token (e.g. `globalForce`, `stress`, `LOCAL_AXES`)
 */
function tokenRank(token: string): 0 | 1 | 2 | 3 | null {
  if (token.includes(".fiber.")) return null;
  if (token === "section.force" || token === "section.deformation" || token.startsWith("section.")) return 0;
  if (token === "localForce" || token === "localForces") return 1;
  if (token === "basicForce" || token === "basicForces") return 2;
  if (token === "axialForce") return 3;
  return null;
}

const SECTION_FORCE_MAP: Readonly<Record<string, LineStationComponent>> = {
  P: "N",
  N: "N",
  Vy: "Vy",
  Vz: "Vz",
  T: "T",
  My: "My",
  Mz: "Mz",
};

const SECTION_FORCE_2D_MAP: Readonly<Record<string, LineStationComponent>> = {
  V: "Vy",
  M: "Mz",
};

const SECTION_DEFORM_MAP: Readonly<Record<string, LineStationComponent>> = {
  eps: "eps",
  epsilon: "eps",
  gammaY: "gammaY",
  gammaZ: "gammaZ",
  theta: "theta",
  kappaY: "kappaY",
  kappaZ: "kappaZ",
};

const SECTION_DEFORM_2D_MAP: Readonly<Record<string, LineStationComponent>> = {
  gamma: "gammaY",
  alpha: "theta",
  kappa: "kappaZ",
};

function sectionComponentOf(label: string, token: string, ndm: number | null): LineStationComponent | null {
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

const BEAM_BASE_MAP: Readonly<Record<string, LineStationComponent>> = {
  N: "N",
  Vy: "Vy",
  Vz: "Vz",
  T: "T",
  My: "My",
  Mz: "Mz",
};

const LOCAL_FORCE_2D_ALIAS: Readonly<Record<string, string>> = {
  V: "Vy",
  M: "Mz",
};

const LOCAL_FORCE_TOKEN_RE = /^(?<base>[A-Za-z]+)_?(?<station>\d+)$/;
const BEAM_TOKEN_RE = /^(?<base>[A-Za-z]+?)(?:_(?<station>\d+))?$/;
const LOCAL_FORCE_3D_BASES = new Set(["Vx", "Vy", "Vz", "Mx", "My", "Mz", "T"]);

function elementStationComponentOf(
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

function classPrefixOfBucket(bucketKey: string): string {
  const idx = bucketKey.indexOf("[");
  return idx >= 0 ? bucketKey.slice(0, idx) : bucketKey;
}

function classNameOfBucket(bucketKey: string): string {
  const prefix = classPrefixOfBucket(bucketKey);
  const dash = prefix.indexOf("-");
  return dash >= 0 ? prefix.slice(dash + 1) : prefix;
}

function localForce2dGate(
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

function unreadableBucketWarning(token: string, key: string, reason: string): string {
  const label = token === "localForces" ? "localForce" : token === "basicForces" ? "basicForce" : token;
  return `${label} bucket ${JSON.stringify(key)} (element class ${JSON.stringify(classNameOfBucket(key) || "<unparsed>")}) is unreadable: ${reason} Its line stations are left out.`;
}

function basicForceRefusal(bucketKey: string, component: LineStationComponent, stations: readonly number[]): string | null {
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
function concatIds(lists: readonly Float64Array[]): Float64Array {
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
