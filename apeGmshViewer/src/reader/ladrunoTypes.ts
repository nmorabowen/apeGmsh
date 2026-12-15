// The `.ladruno` reader's internal tree types, its error classes and its result interfaces, moved
// out of reader/ladruno.ts unchanged (VR4-c, #3215); the H5T class codes are reader/h5util.ts
// (VR5-a, #3254). Imports nothing from ladruno.ts: depcruise no-circular counts `import type` too.

import type { LineStationComponent } from "../schema/lineStation.ts";
import type { LocalAxesSource } from "./ladrunoLocalAxes.ts";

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

export interface LNode {
  path: string;
  attrs: Record<string, LAttr>;
}
export interface LAttr {
  value: unknown;
  metadata: { type: number; vlen: boolean; cset?: number; shape: number[] | null };
}
export interface LGroup extends LNode {
  keys(): string[];
  get(name: string): unknown;
}
export interface LDataset extends LNode {
  shape: number[] | null;
  metadata: { type: number; size: number };
  value: unknown;
  slice(ranges: ([] | [number | null] | [number | null, number | null])[]): unknown;
}
export interface LFile extends LGroup {
  file_id: bigint | number;
  filename: string;
  close(): unknown;
}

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

/**
 * A bucket's hinges: their element ids and the DATA each `HINGE_COLUMNS` entry is read from. A `hingeSummary` bucket
 * is one source; a `hingeRotation` + `hingeMoment` pair is two, each with -1 at the columns the other holds.
 */
export interface HingeBucket {
  /** the bucket's name, which names its `MODEL/ELEMENTS` group */
  key: string;
  ids: Float64Array;
  sources: { token: string; dataDs: LDataset; cols: Int32Array }[];
}

/**
 * A stage's hinged elements as the file records them, in `readHingeStep` row
 * order: what places the hinges when the model declares none (ADR 0133 Amendment 1).
 */
export interface LadrunoHingeElements {
  ids: number[];
  /** (n * 2) end nodes `[i, j]` from `MODEL/ELEMENTS/<group>/CONNECTIVITY`; NaN when the file lists none */
  nodes: number[];
  /** each row's element class, from its bucket name (`LadrunoIMKBeam`) */
  types: string[];
  /**
   * each row's hinges that rotate at some step: bit 1 thetaZ_i, 2 thetaZ_j, 4 thetaY_i, 8 thetaY_j. An
   * end with no hinge material records a rotation of exactly zero (its moment is the elastic end moment,
   * not zero). On a stage too large to scan, every rotation column the file records.
   */
  live: number[];
}

/** A `force` bucket's springs: its DATA, the bucket rows that are springs, and node j's translation columns (-1: none). */
export interface SpringBucket {
  dataDs: LDataset;
  rows: number[];
  cols: [number, number, number];
  ids: Float64Array;
  nodes: Float64Array;
}
/** Where one component of one stage lives: a 3-D DATA[T, n, c] or a 2-D MODE_<k>[n, c]. */
export interface Column {
  path: string;
  col: number;
  modal: boolean;
}
