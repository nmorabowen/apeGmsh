// The results file of the view window, read lazily in main (ADR 0112 D5,
// the #1283 ruling of 2026-10-11; V4b, #1728).
//
// Main reads one results file (reader/results.ts). The renderer gets its
// index as plain metadata (`open`) and one step at a time (`readStep`): the
// store never holds a component array, and nothing is read eagerly.
//
// The HDF5 handle is not held for the window's life (V4b review round 1): on
// Windows an open handle makes a writer's temp-file-and-`os.replace` onto the
// path fail. It is closed after `idleMs` without a read (≤ 1 s) and opened
// again by the next read. The file's identity is taken when it is indexed
// (its size and mtime, and `/meta/lineage@results_hash`); every read checks
// the size and mtime first, and a re-open checks the hash too. A file that
// changed is never read under the old index: the read answers `changed`, and
// the renderer re-indexes it. No Electron import: the tests drive this class
// in Node.
//
// A `.ladruno` (ADR 0122 D1; #2127) is read by reader/ladruno.ts under the
// same rules. It has no results_hash: its identity on re-open is its whole
// INFO/PROVENANCE as read (the `model_hash` and every other stamped
// attribute), so a file re-stamped while open is re-indexed, never read
// under the old pairing. Its lineage is the PROVENANCE `model_hash` and
// `fem_hash`, only when both are stamped (a stamp written in part reads as
// unpaired, schema §7b.1); `element_index_space` stands in for the native
// root stamp, and `stage_names` names the MODEL_STAGE groups when it counts
// as many. `stage_display_names` labels them on top (W4d #2843): a stage's
// `name` is what is shown, its `programName` what matches the model.
//
// A partitioned run (`<stem>.part-<N>.ladruno`, #2188) is opened as one file by
// reader/ladrunoParts.ts, from any of its parts. Its identity on re-open is every
// part's INFO/PROVENANCE, and the size-and-mtime check covers every part file of
// the stem (and which exist), so one part re-stamped, added or removed while the
// set is open answers `changed` and the set is re-indexed.

import { existsSync, readdirSync, statSync } from "node:fs";
import {
  LadrunoFile,
  openLadruno,
  type LadrunoElementActiveStep,
  type LadrunoLineStationStep,
  type LadrunoHingeHistory,
  type LadrunoHingeStep,
  type LadrunoSpringStep,
  HINGE_TOKEN,
  type LineStationComponent,
} from "../reader/ladruno.ts";
import { LadrunoPartSet, openLadrunoSet, partOf, partSiblings } from "../reader/ladrunoParts.ts";
import { unopenedSibling } from "./pairing.ts";
import { openResults, type LayerGroupInfo, type ResultsFile, type ResultsH5, type StageInfo } from "../reader/results.ts";
import { gaussCellValues } from "../state/contour.ts";
import { applyPlan, planRange, type ExtrapPlan } from "../state/extrapolation.ts";
import type { AemStageInfo, ModeFacts, ParticleStageInfo, UnitSystemId } from "../state/types.ts";
import { aemFieldsForDim } from "../state/aem.ts";
import type { AemStageMeta, LadrunoAemModel, LadrunoAemOutput } from "../reader/ladrunoAem.ts";
import type { ParticleStage } from "../reader/ladrunoParticles.ts";
import { openParticleSet, type ParticleSet } from "../reader/particleSet.ts";
import type { ProgramDecls } from "../model/types.ts";
import { indexOfSorted } from "../mesh/numeric.ts";

/** A `.ladruno` as main reads it: one file, or a part set read as one (#2188). */
export type AnyLadruno = LadrunoFile | LadrunoPartSet;
export type AnyResultsFile = ResultsFile | AnyLadruno;

const hingeCountOf = (rf: AnyResultsFile, stage: string, warningsOut?: string[]): number => (rf instanceof LadrunoFile ? rf.hingeCount(stage, warningsOut) : 0);
const isLadruno = (rf: AnyResultsFile): rf is AnyLadruno => rf instanceof LadrunoFile || rf instanceof LadrunoPartSet;
const listDir = (dir: string): string[] => readdirSync(dir);

function openAnyResults(h5: ResultsH5, path: string): AnyResultsFile {
  if (partOf(path)) return openLadrunoSet(h5, path, listDir);
  return path.toLowerCase().endsWith(".ladruno") ? openLadruno(h5, path) : openResults(h5, path);
}

/** What a re-open compares: a native file's results_hash; a `.ladruno`'s provenance, minor version, and stage counts (so a live SWMR 1 -> 4 upgrade re-indexes). */
function identityOf(rf: AnyResultsFile): string | null {
  if (rf instanceof LadrunoPartSet) return rf.identity();
  if (rf instanceof LadrunoFile) {
    return `provenance:${JSON.stringify(rf.index.provenance)}|minor:${rf.index.formatMinorVersion}|stages:${rf.index.stages.length}|aem:${rf.aem?.stages.length ?? 0}`;
  }
  return rf.index.lineage?.resultsHash ?? null;
}

/** One stage as the renderer's store keeps it (state/types.ts `ResultsStage`). */
export interface ResultsStageMeta {
  id: string;
  /** the label every site shows: a `.ladruno`'s display name (`stage_display_names`), else the program name */
  name: string;
  /** the program's stage name, which every match against the model uses (W4d #2843); a native file's stage name */
  programName: string;
  kind: StageInfo["kind"];
  time: number[];
  nodal: string[];
  /** V4c1: nodal components refused one by one (value columns that disagree with `_ids`) */
  refusedNodal: { component: string; reason: string }[];
  /**
   * V4c2a: each gauss group's components, its components refused one by one
   * (a partial write, or a group with no Gauss point), its size, and whether
   * it carries shell local axes.
   */
  gauss: GaussGroupMeta[];
  /** layered-shell groups (`.ladruno`, reader/ladrunoLayers.ts); absent when the stage has none */
  layers?: LayerGroupMeta[];
  unread: string[];
  /** .ladruno INFO/PROVENANCE@element_index_space ("fem" or "ops_tag"), or null */
  elementIndexSpace?: string | null;
  /** 1-D beam line-station components recorded in this stage (.ladruno) */
  lineStations?: LineStationComponent[];
  /** zero-length springs this stage records a global `force` for (.ladruno, one file; reader/ladruno.ts `springCount`) */
  springs?: number;
  /** elements this stage records `hingeSummary` for (.ladruno, one file; reader/ladruno.ts `hingeCount`) */
  hinges?: number;
  /** whether marker colours run to the stage's largest value; false: to the step's, on a stage too large to scan */
  hingeStageRange?: boolean;
  /** a `.ladruno` mode stage's eigen scalars (reader/ladruno.ts `LadrunoMode`); absent on every other stage */
  mode?: ModeFacts;
}

export interface GaussGroupMeta {
  id: string;
  components: string[];
  refused: { component: string; reason: string }[];
  nElements: number;
  nGauss: number;
  localAxes: boolean;
  /** V4c2b: `_natural_coords` (G rows), null when not floating point (reader/results.ts) */
  naturalCoords: number[][] | null;
}

/**
 * One layered-shell group as the store keeps it (reader/results.ts `LayerGroupInfo`): its components, size, the
 * through-thickness position of each responding layer at the group's first element (`layerZ`, for labels), and why
 * its geometry is absent (null when it is present). Per-element arrays travel in the open answer's `layers`.
 */
export interface LayerGroupMeta {
  id: string;
  components: string[];
  refused: { component: string; reason: string }[];
  nElements: number;
  nGauss: number;
  nLayers: number;
  naturalCoords: number[][] | null;
  layerZ: number[];
  geometryReason: string | null;
}

/**
 * A layer group's per-element arrays, sent at open for a verified file only: the element rows, each element's shell
 * frame (scalar-first quaternion, global to local, and 1 where the file recorded one) and its section thickness (null
 * when the group's geometry is absent).
 */
export interface LayerGroupArrays {
  elementIds: Float64Array;
  quaternions: Float64Array;
  recorded: Uint8Array;
  thickness: Float64Array | null;
}

/** Whether a file's `_element_index` rows are FEM element ids: only the root stamp says so (#1768). */
export type ElementIndexVerdict = { verified: true } | { verified: false; reason: string };

export interface ResultsMeta {
  path: string;
  version: string;
  sourceType: string | null;
  lineage: { femHash: string | null; modelHash: string | null; resultsHash: string | null } | null;
  /** .ladruno: why `lineage` is null (the file is not stamped for pairing), else null; absent for a native file */
  lineageReason?: string | null;
  partial: string | null;
  stages: ResultsStageMeta[];
  unavailableZones: string[];
  /** V4h: the embedded opensees zone's version stamp; null when the file embeds no /opensees */
  openseesVersion: string | null;
  /** V4h: the embedded /opensees/decls@program_decl marker ("absent" when missing); null with no /opensees */
  programDecl: string | null;
  /** #2189: the embedded /opensees/program's methods and their declaration proof; null with no program (always for a .ladruno) */
  program: ProgramDecls | null;
  /** V4c2a: the element-id verdict; element contours draw only for a verified file */
  elementIndex: ElementIndexVerdict;
  /** Consistent unit system declared in `/model/meta/@units`, `@units`, or `INFO/PROVENANCE@units`, or null when undeclared */
  units: UnitSystemId | null;
  /** .ladruno INFO/PROVENANCE@element_index_space ("fem" or "ops_tag"), or null */
  elementIndexSpace?: string | null;
}

export type ResultsOpenAnswer =
  /**
   * `nodeIds`: each stage's nodal `_ids` by stage id (V4c1), outside `meta` so
   * the store never holds an array. `elementIds` (V4c2a): each gauss group's
   * `_element_index` by stage and group id, sent only for a verified file; an
   * unverified file's rows never leave main, so nothing can join them.
   */
  | {
      ok: true;
      meta: ResultsMeta;
      nodeIds: Record<string, Float64Array>;
      elementIds: Record<string, Record<string, Float64Array>>;
      /** each layer group's arrays by stage and group id, a verified `.ladruno` only; absent when no stage has a layer group */
      layers?: Record<string, Record<string, LayerGroupArrays>>;
      warnings: string[];
      sizeBytes: number;
      readMs: number;
    }
  | { ok: false; error: string };

/** A step request: the stage by id (and index, echoed back), the step, and the renderer's request number. */
export interface StepRequest {
  path: string;
  stage: string;
  step: number;
  seq: number;
  /** V4c2a: one element (Gauss) component to read too, from every group that has it; verified files only */
  element?: string;
  /** .ladruno: one 1-D beam line-station component to read for this step */
  lineDiagram?: LineStationComponent;
  /** the components of one tensor field (state/principal.ts), each read from every group that has it; verified files only */
  tensor?: string[];
  /**
   * .ladruno: these layer-group components at this step too, from every layer group that has them; `pick` "faces"
   * reads each group's first and last responding layer (its -e3 and +e3 outer layers), "all" every layer. Verified
   * files only.
   */
  layers?: { components: string[]; pick: "faces" | "all" };
  /** .ladruno: the zero-length springs' force at this step too */
  springs?: boolean;
  /** .ladruno: the beams' `hingeSummary` at this step too */
  hinges?: boolean;
}

export interface HingeHistoryRequest {
  path: string;
  stage: string;
  /** the element, as the file's rows name it */
  element: number;
  seq: number;
}

/** ADR 0137 D5 (H3, #3059): how many step answers `ResultsHost.readStep` keeps (the spike's 4-entry cache). */
export const STEP_CACHE = 4;

/** ADR 0137 H3: the range of one nodal component over a stage's nodes at one step, for a tool. */
export interface StepRangeRequest {
  path: string;
  stage: string;
  step: number;
  component: string;
}

export type StepRangeAnswer =
  | { ok: true; stage: string; step: number; component: string; min: number | null; max: number | null; nodes: number }
  | { ok: false; error: string; changed?: true };

/** ADR 0137 H2b: one node's history of one nodal component over a stage, for a tool (main.ts `tool:request`). */
export interface NodeHistoryRequest {
  path: string;
  stage: string;
  node: number;
  component: string;
}

export type NodeHistoryAnswer = { ok: true; stage: string; node: number; component: string; values: Float64Array } | { ok: false; error: string; changed?: true };

export type HingeHistoryAnswer = ({ ok: true; seq: number; stage: string } & LadrunoHingeHistory) | { ok: false; seq: number; error: string; changed?: true };

export type StepAnswer =
  /** `gauss`: the requested element component by group id, (E * G,) element-major; {} with no `element` */
  | {
      ok: true;
      seq: number;
      stage: string;
      step: number;
      nodal: Record<string, Float64Array>;
      gauss: Record<string, Float64Array>;
      /** `tensor`: each requested component by group id, (E * G,) element-major; absent with no `tensor` */
      tensor?: Record<string, Record<string, Float64Array>>;
      /** `layers`: by group id, (E, G, layers, components) in the order asked, and the responding layers read; absent with no `layers` */
      layers?: Record<string, { values: Float64Array; layers: number[] }>;
      lineDiagram?: LadrunoLineStationStep | null;
      lineDiagramError?: string;
      /** the springs' step when asked for (null: the read failed, `springsError` says why) */
      springs?: LadrunoSpringStep | null;
      springsError?: string;
      /** the hinges' step when asked for (null: the read failed, `hingesError` says why) */
      hinges?: LadrunoHingeStep | null;
      hingesError?: string;
      /** Contract 2 minor >= 4 FE element ACTIVE mask at this step, when present on the stage */
      elementActive?: LadrunoElementActiveStep | null;
    }
  /** `changed`: the file on disk is not the one indexed; re-open it (`open`) before reading */
  | { ok: false; seq: number; error: string; changed?: true };

/**
 * A history-range scan (V4c1, #1756): the finite min and max of one nodal
 * component, or of the magnitude of several, over every step of a stage, as
 * the Qt contour's whole-history colour range (`_compute_initial_clim`).
 */
export interface ScanRequest {
  path: string;
  stage: string;
  components: string[];
  magnitude: boolean;
  scanId: number;
  /**
   * V4c2a: `element` scans one Gauss component (`components` has one name):
   * the per-element value (a one-point group's value, else the mean of the
   * element's Gauss points; state/contour.ts `gaussCellValues`) over every
   * group that has it. Verified files only. `line` scans one `.ladruno`
   * line-station component across all steps. Absent: a nodal scan.
   */
  source?: "element" | "line";
  /**
   * V4c2b: with `source: "element"`, a node-located topology's plan
   * (state/extrapolation.ts): every step is carried through it and the range
   * is of the values drawn (the nodes', or every element corner's).
   */
  plan?: ExtrapPlan;
}

export type ScanAnswer =
  /** `min`/`max` null: no finite value in the whole history */
  | { ok: true; scanId: number; min: number | null; max: number | null; steps: number; ms: number }
  /** `cancelled`: a newer field, file or stage replaced it; `changed`: the file on disk is not the one indexed */
  | { ok: false; scanId: number; error: string; cancelled?: true; changed?: true };

export interface ScanProgress {
  scanId: number;
  done: number;
  total: number;
}

// -- ADR 0134 D5: the particles, read here and sent one output at a time ---------

/** The particle index of the indexed `.ladruno` (metadata only), or why it cannot be read. */
export type ParticleIndexAnswer =
  | { ok: true; path: string; stages: ParticleStageInfo[]; unread: { stage: string; reason: string }[] }
  | { ok: false; error: string; changed?: true };

/** One output of one particle stage: POSITION always, and the colour field when one is asked (and is not POSITION). */
export interface ParticleOutputRequest {
  path: string;
  stage: string;
  output: number;
  field: string | null;
  seq: number;
}

export type ParticleOutputAnswer =
  /** `positions` (n * ndm) and `values` (n * nComp, null with no field) row-major, one row per particle of the output */
  | { ok: true; seq: number; stage: string; output: number; step: number; time: number; ids: Float64Array; bodies: Int32Array; positions: Float64Array; values: Float64Array | null; nComp: number }
  | { ok: false; seq: number; error: string; changed?: true };

/** Particles picked at one output: their body and every field's values there (`present: false` when absent from it). */
export interface ParticlePickRequest {
  path: string;
  stage: string;
  output: number;
  ids: number[];
}
export type ParticlePickAnswer =
  | { ok: true; stage: string; output: number; rows: { id: number; body: number; present: boolean; fields: Record<string, number[]> }[] }
  | { ok: false; error: string; changed?: true };

/** One field's history over the stage's outputs at each named particle. */
export interface ParticleHistoryRequest {
  path: string;
  stage: string;
  ids: number[];
  field: string;
  seq: number;
}
export type ParticleHistoryAnswer =
  /** `values[i]` is particle `ids[i]`'s (nOutputs * nComp) row-major, NaN where it is absent */
  | { ok: true; seq: number; stage: string; field: string; ids: number[]; nComp: number; values: Float64Array[] }
  | { ok: false; seq: number; error: string; changed?: true };

/** Amendment 6: one global series of a stage (`RESULTS/ON_DOMAIN/<name>`, 232a §2.5a). */
export interface ParticleSeriesRequest {
  path: string;
  stage: string;
  name: string;
  seq: number;
}
export type ParticleSeriesAnswer =
  /** `values` is (rows * nComp) row-major, against `time` (rows,) */
  | { ok: true; seq: number; stage: string; name: string; nComp: number; time: Float64Array; values: Float64Array }
  | { ok: false; seq: number; error: string; changed?: true };

/** The seeded set (`<stem>.particles.h5`, Contract 1) as one stage of one output, with every per-particle array to colour by. */
export type ParticleSetAnswer =
  | { ok: true; path: string; stage: ParticleStageInfo; ids: Float64Array; positions: Float64Array; values: Record<string, Float64Array> }
  | { ok: false; error: string };

/** A `.ladruno` particle stage as the store keeps it. */
export function particleStageInfo(s: ParticleStage): ParticleStageInfo {
  return {
    id: s.stageId,
    name: s.group,
    ndm: s.ndm,
    units: { ...s.units },
    grid: { origin: [...s.grid.origin], cellSize: [...s.grid.cellSize], numCells: [...s.grid.numCells], basis: s.grid.basis },
    bodies: s.bodies.map((b) => ({ ...b })),
    nOutputs: s.nOutputs,
    steps: Array.from(s.steps),
    time: Array.from(s.time),
    counts: Array.from({ length: s.nOutputs }, (_, k) => s.offsets[k + 1]! - s.offsets[k]!),
    fields: s.fields.map((f) => ({ name: f.name, displayName: f.displayName, components: [...f.components], dimension: f.dimension })),
    refusedFields: s.refusedFields.map((r) => ({ ...r })),
    torn: s.torn,
    series: s.series.map((f) => ({ name: f.name, displayName: f.displayName, components: [...f.components], dimension: f.dimension })),
    refusedSeries: s.refusedSeries.map((r) => ({ ...r })),
  };
}

/** The fields a seeded set offers to colour by (Contract 1 §1.4): the per-particle datasets read, one component per column. */
const SET_FIELDS = (set: ParticleSet): { info: ParticleStageInfo["fields"]; values: Record<string, Float64Array> } => {
  const axes = set.ndm === 3 ? ["x", "y", "z"] : ["x", "y"];
  const mass = set.massSource === "mass" ? "MASS" : "DENSITY";
  return {
    info: [
      { name: "POSITION", displayName: "Position", components: axes, dimension: "L" },
      { name: "VOLUME", displayName: "Volume", components: ["V"], dimension: "L^3" },
      { name: mass, displayName: set.massSource === "mass" ? "Mass" : "Density", components: [set.massSource === "mass" ? "m" : "rho"], dimension: set.massSource === "mass" ? "F*t^2/L" : "F*t^2/L^4" },
      { name: "GIMP_HALF_LENGTH", displayName: "GIMP half length", components: axes.map((a) => `l${a}`), dimension: "L" },
      { name: "BODY_ID", displayName: "Body", components: ["body"], dimension: "" },
      { name: "MATERIAL_TAG", displayName: "Material tag", components: ["tag"], dimension: "" },
    ],
    values: {
      POSITION: set.positions,
      VOLUME: set.volume,
      [mass]: set.mass,
      GIMP_HALF_LENGTH: set.gimpHalfLength,
      BODY_ID: Float64Array.from(set.bodyIds),
      MATERIAL_TAG: Float64Array.from(set.materialTags),
    },
  };
};

/** The particle reader of a results file, or why it holds no particles this app reads. */
function particlesOf(rf: AnyResultsFile, path: string): NonNullable<LadrunoFile["particles"]> {
  if (!(rf instanceof LadrunoFile)) {
    throw new Error(`${baseName(path)} holds no particle results this app reads: particles are read from one .ladruno file (ADR 0134 D3)${rf instanceof LadrunoPartSet ? "; a partitioned run is serial-only for particles (C2-PART)" : ""}`);
  }
  if (rf.particles === null) throw new Error(`${baseName(path)} holds no particle results this app reads: its INFO@FORMAT_MINOR_VERSION is below 2 (C2-MINOR)`);
  return rf.particles;
}

// -- ADR 0142 D3/D5: Contract 2 AEM blocks/interfaces -------------------------

export type AemIndexAnswer =
  | { ok: true; path: string; stages: AemStageInfo[]; unread: { stage: string; reason: string }[] }
  | { ok: false; error: string; changed?: true };

export interface AemModelRequest {
  path: string;
  stage: string;
}

export type AemModelAnswer =
  | { ok: true; stage: string; model: LadrunoAemModel }
  | { ok: false; error: string; changed?: true };

export interface AemOutputRequest {
  path: string;
  stage: string;
  output: number;
  seq: number;
}

export type AemOutputAnswer =
  | ({ ok: true; seq: number; stage: string } & LadrunoAemOutput)
  | { ok: false; seq: number; error: string; changed?: true };

function aemStageInfo(s: AemStageMeta): AemStageInfo {
  return {
    id: s.stageId,
    name: s.group,
    formatMinorVersion: s.formatMinorVersion,
    ndm: s.ndm,
    numBlocks: s.numBlocks,
    numInterfaces: s.numInterfaces,
    hasInterfaces: s.hasInterfaces,
    hasActiveMask: s.hasActiveMask,
    hasCrackWidth: s.hasCrackWidth,
    hasForce: s.hasForce,
    hasStateCode: s.hasStateCode,
    numRebars: s.numRebars,
    hasContacts: s.hasContacts,
    hasDomainEnergy: s.hasDomainEnergy,
    geometrySource: s.geometrySource,
    unitLength: s.unitLength,
    unitForce: s.unitForce,
    unitTime: s.unitTime,
    unitSystem: s.unitSystem,
    sourceSetId: s.sourceSetId,
    nOutputs: s.nOutputs,
    steps: [...s.steps],
    time: [...s.time],
    fields: aemFieldsForDim(s.ndm),
    torn: s.torn,
  };
}

function aemOf(rf: AnyResultsFile, path: string): NonNullable<LadrunoFile["aem"]> {
  if (!(rf instanceof LadrunoFile)) {
    throw new Error(`${baseName(path)} holds no AEM results this app reads: AEM results are read from one .ladruno file (ADR 0142 D3)${rf instanceof LadrunoPartSet ? "; a partitioned run is serial-only for AEM (C2-AEM-PART)" : ""}`);
  }
  if (rf.aem === null) throw new Error(`${baseName(path)} holds no AEM results this app reads: INFO@FORMAT_MINOR_VERSION is below 3 or no AEM groups are present (C2-AEM-MINOR)`);
  return rf.aem;
}

/** Read `<stem>.particles.h5` whole (it is the seeded set, read whole by reader/particleSet.ts) as the points layer draws it. */
export async function readParticleSet(h5: ResultsH5, ready: Promise<unknown>, path: string): Promise<ParticleSetAnswer> {
  try {
    await ready;
    const set = openParticleSet(h5, path);
    const fields = SET_FIELDS(set);
    const stage: ParticleStageInfo = {
      id: "set",
      name: baseName(path),
      ndm: set.ndm,
      units: { ...set.units },
      grid: { origin: [...set.grid.origin], cellSize: [...set.grid.cellSize], numCells: [...set.grid.numCells], basis: set.grid.basis },
      bodies: set.bodies.map((b) => ({ ...b })),
      nOutputs: 1,
      steps: [0],
      time: [0],
      counts: [set.count],
      fields: fields.info,
      refusedFields: [],
      torn: null,
      series: [],
      refusedSeries: [],
    };
    return { ok: true, path, stage, ids: set.ids, positions: set.positions, values: fields.values };
  } catch (err) {
    return { ok: false, error: message(err) };
  }
}

/** How long the handle stays open after the last read (the D5 revisit trigger's 30 steps/s is 33 ms a step). */
export const IDLE_CLOSE_MS = 500;

/** The files a read of `path` depends on: the path, or every part file of its stem. */
const filesOf = (path: string): string[] => (partOf(path) ? partSiblings(path, listDir).map((p) => p.path) : [path]);

/** Size and mtime of every file of `path` (and, for a part set, which parts exist). */
const signature = (path: string): string =>
  filesOf(path)
    .map((p) => {
      const st = statSync(p);
      return `${p}=${st.size}:${st.mtimeMs}`;
    })
    .join("|");

const sizeOf = (path: string): number => filesOf(path).reduce((a, p) => a + statSync(p).size, 0);

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
const baseName = (p: string): string => p.split(/[\\/]/).pop() ?? p;

/**
 * Each stage's program name and display name (both aligned with
 * `index.stages`; W4d #2843).
 *
 * Program names: a well-formed INFO/PROVENANCE@stage_names names the
 * MODEL_STAGE (host) stages when it counts as many; a mode stage keeps its
 * own name, its host prefix renamed. Otherwise every stage keeps the file's
 * name, and a malformed or miscounted stage_names warns. An absent one is
 * silent (the pairing says unstamped). Every match against the model
 * (`/sequence`, `/opensees/stages`, a compare set) uses these.
 *
 * Display names: a well-formed INFO/PROVENANCE@stage_display_names (a
 * `stage_names=` rename, W4c #2823) renames the host stages the same way,
 * on top of the program names. It binds by stage_names, so one that is
 * malformed, miscounted, holds an empty or whitespace-only name, or has no
 * bound stage_names to go with shows the program names, and warns. They label the stage and are never matched.
 */
function ladrunoStageNames(rf: AnyLadruno, warningsOut?: string[]): { program: string[]; display: string[] } {
  const ix = rf.index;
  const own = ix.stages.map((s) => s.name);
  const prov = ix.provenance;
  if (prov.state !== "present") return { program: own, display: own };
  const hosts = ix.stages.filter((s) => Object.hasOwn(ix.fileKinds, s.id));
  const hostOf = new Map(ix.modes.map((m) => [m.stageId, m.hostStageId]));
  const at = new Map(ix.stages.map((s, k) => [s.id, k]));
  // `base` with the host stages named by `list` (one per host, in file order), a mode stage's host prefix renamed with it.
  const rename = (base: string[], list: readonly string[]): string[] => {
    const to = new Map(hosts.map((h, k) => [h.id, list[k]!]));
    return ix.stages.map((s, k) => {
      const r = to.get(s.id);
      if (r !== undefined) return r;
      const host = hostOf.get(s.id);
      const t = host === undefined ? undefined : to.get(host);
      const from = host === undefined ? undefined : base[at.get(host)!];
      const name = base[k]!;
      return t !== undefined && from !== undefined && name.startsWith(`${from}/`) ? `${t}/${name.slice(from.length + 1)}` : name;
    });
  };
  // The attribute's list when it is well formed and counts the hosts; else null, and (unless absent) a warning.
  const listOf = (attr: "stage_names" | "stage_display_names", list: string[] | null, shown: string): string[] | null => {
    const fact = prov.attrs[attr];
    if (fact.state === "absent") return null;
    const warn = (w: string) => warningsOut?.push(`${ix.path}: ${w}; ${shown}`);
    if (fact.state === "malformed" || list === null) {
      warn(fact.state === "malformed" ? fact.reason : `INFO/PROVENANCE@${attr} could not be read`);
      return null;
    }
    if (list.length !== hosts.length) {
      warn(`INFO/PROVENANCE@${attr} names ${list.length} stage(s), the file has ${hosts.length} MODEL_STAGE group(s)`);
      return null;
    }
    return list;
  };
  const bound = listOf("stage_names", prov.stageNames, "the file's own stage names are shown");
  const program = bound ? rename(own, bound) : own;
  if (!bound && prov.attrs.stage_display_names.state !== "absent") {
    warningsOut?.push(
      `${ix.path}: INFO/PROVENANCE@stage_display_names has no INFO/PROVENANCE@stage_names to bind the stages by; the file's own stage names are shown`,
    );
    return { program, display: program };
  }
  const shown = listOf("stage_display_names", prov.stageDisplayNames, "the program's stage names are shown");
  // A display name that is empty or only whitespace labels nothing: degenerate, like a malformed list.
  const blank = shown ? shown.findIndex((n) => n.trim() === "") : -1;
  if (shown && blank >= 0) {
    warningsOut?.push(
      `${ix.path}: INFO/PROVENANCE@stage_display_names[${blank}] = ${JSON.stringify(shown[blank])} is empty or only whitespace; the program's stage names are shown`,
    );
    return { program, display: program };
  }
  return { program, display: shown ? rename(program, shown) : program };
}

/** One layer group as the store keeps it (reader/ladrunoLayers.ts). */
function layerMeta(g: LayerGroupInfo): LayerGroupMeta {
  return {
    id: g.id,
    components: [...g.components],
    refused: g.refused.map((r) => ({ ...r })),
    nElements: g.nElements,
    nGauss: g.nGauss,
    nLayers: g.nLayers,
    naturalCoords: g.naturalCoords ? g.naturalCoords.map((r) => [...r]) : null,
    layerZ: g.geometry.state === "present" ? Array.from(g.geometry.z.subarray(0, g.nLayers)) : [],
    geometryReason: g.geometry.state === "present" ? null : g.geometry.reason,
  };
}

/** One gauss group as the store keeps it, from either reader (a `.ladruno`'s since #2187). */
function gaussMeta(g: StageInfo["gauss"][number]): GaussGroupMeta {
  return {
    id: g.id,
    components: [...g.components],
    refused: g.refused.map((r) => ({ ...r })),
    nElements: g.nElements,
    nGauss: g.nGauss,
    localAxes: g.localAxes,
    naturalCoords: g.naturalCoords ? g.naturalCoords.map((r) => [...r]) : null,
  };
}

export function metaOf(rf: AnyResultsFile, warningsOut?: string[]): ResultsMeta {
  if (isLadruno(rf)) {
    const ix = rf.index;
    const prov = ix.provenance;
    // Lineage only when both hashes are stamped (reader/ladruno.ts `lineageOf`); else unpairable, with the reader's reason.
    const lineage = ix.lineage ? { femHash: ix.lineage.femHash, modelHash: ix.lineage.modelHash, resultsHash: null } : null;
    const space = prov.state === "present" ? prov.attrs.element_index_space : null;
    const elementIndexSpace = space?.state === "present" ? space.value : null;
    const names = ladrunoStageNames(rf, warningsOut);
    // #2128: a mode stage carries its eigen scalars, so the renderer can say which mode it draws.
    const modes = new Map<string, ModeFacts>(
      ix.modes.map((m) => [m.stageId, { index: m.modeIndex, eigenvalue: m.eigenvalue, frequencyHz: m.frequencyHz, periodS: m.periodS }]),
    );
    return {
      path: ix.path,
      version: "1.0.0",
      sourceType: "ladruno",
      lineage,
      lineageReason: ix.lineageReason,
      partial: null,
      unavailableZones: [],
      openseesVersion: null,
      programDecl: null,
      program: null,
      // #2187: the reader's one verdict (reader/ladrunoElements.ts `elementIndexVerdictOf`), as every element read uses.
      elementIndex: rf.elementIndexVerdict(),
      units: ix.units,
      elementIndexSpace,
      stages: ix.stages.map((s, k) => ({
        id: s.id,
        name: names.display[k]!,
        programName: names.program[k]!,
        kind: s.kind,
        time: Array.from(s.time),
        nodal: s.nodes ? [...s.nodes.components] : [],
        refusedNodal: s.nodes ? s.nodes.refused.map((r) => ({ ...r })) : [],
        gauss: s.gauss.map(gaussMeta),
        ...(s.layers?.length ? { layers: s.layers.map(layerMeta) } : {}),
        unread: hingeCountOf(rf, s.id, warningsOut) > 0 ? s.unread.filter((u) => u !== `ON_ELEMENTS/${HINGE_TOKEN}`) : [...s.unread],
        elementIndexSpace,
        lineStations: rf.availableLineStations(s.id, warningsOut),
        springs: rf instanceof LadrunoFile ? rf.springCount(s.id, warningsOut) : 0,
        hinges: hingeCountOf(rf, s.id, warningsOut),
        hingeStageRange: rf instanceof LadrunoFile && rf.hingeRangeScanned(s.id),
        ...(modes.has(s.id) ? { mode: modes.get(s.id)! } : {}),
      })),
    };
  }
  const i = rf.index;
  const verified = rf.elementIndexVerdict().verified;
  return {
    path: i.path,
    version: i.version,
    sourceType: i.sourceType,
    lineage: i.lineage,
    partial: i.partial,
    unavailableZones: [...i.unavailableZones],
    openseesVersion: i.openseesVersion,
    programDecl: i.programDecl,
    program: i.program,
    stages: i.stages.map((s) => ({
      id: s.id,
      name: s.name,
      programName: s.name,
      kind: s.kind,
      time: Array.from(s.time),
      nodal: s.nodes ? [...s.nodes.components] : [],
      refusedNodal: s.nodes ? s.nodes.refused.map((r) => ({ ...r })) : [],
      gauss: s.gauss.map(gaussMeta),
      unread: [...s.unread],
      elementIndexSpace: i.elementIndexSpace,
      lineStations: verified ? rf.availableLineStations(s.id) : [],
    })),
    elementIndex: { ...rf.elementIndexVerdict() },
    units: i.units,
    elementIndexSpace: i.elementIndexSpace,
  };
}

export class ResultsHost {
  private readonly h5: ResultsH5;
  private readonly ready: Promise<unknown>;
  private readonly idleMs: number;
  /** the open handle, or null while idle */
  private file: AnyResultsFile | null = null;
  /** the file indexed by the last `open`, and its identity then; null before any open */
  private indexed: { path: string; signature: string; identity: string | null } | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  /** scans running now, and those asked to stop (each checks between chunks) */
  private readonly running = new Set<number>();
  private readonly cancelled = new Set<number>();
  /** ADR 0137 D5 (H3): the last step answers, oldest first (`readStep`) */
  private readonly stepCache: { key: string; base: string; answer: Extract<StepAnswer, { ok: true }> }[] = [];
  private readonly stepStats = { hits: 0, reads: 0 };

  constructor(h5: ResultsH5, ready: Promise<unknown>, opts: { idleMs?: number } = {}) {
    this.h5 = h5;
    this.ready = ready;
    this.idleMs = opts.idleMs ?? IDLE_CLOSE_MS;
  }

  /** Whether the HDF5 handle is open now (it closes after `idleMs` without a read). */
  isOpen(): boolean {
    return this.file !== null;
  }

  /** Open (or re-open) `path` and answer its index; any failure is an answer, never a throw. */
  async open(path: string): Promise<ResultsOpenAnswer> {
    this.close();
    this.indexed = null;
    this.stepCache.length = 0;
    // A re-index (a file change, or another file) stops every scan of the old index.
    for (const id of this.running) this.cancelled.add(id);
    try {
      await this.ready;
      const t = performance.now();
      const sig = signature(path);
      const rf = openAnyResults(this.h5, path);
      this.file = rf;
      this.indexed = { path, signature: sig, identity: identityOf(rf) };
      this.armIdle();
      const nodeIds: Record<string, Float64Array> = {};
      for (const st of rf.index.stages) if (st.nodes) nodeIds[st.id] = st.nodes.ids;
      // V4c2a (#1711/#1752 gate): element rows leave main only for a verified file.
      const elementIds: Record<string, Record<string, Float64Array>> = {};
      if (rf.elementIndexVerdict().verified) {
        for (const st of rf.index.stages) {
          const byGroup: Record<string, Float64Array> = {};
          for (const g of st.gauss) {
            const e = rf.elementIds(st.id, g.id);
            if (e.mapping !== "fem_eid") throw new Error(`${g.path}: the file is verified but its rows read as ${e.mapping}`);
            byGroup[g.id] = e.ids;
          }
          elementIds[st.id] = byGroup;
        }
      }
      // A layer group's element rows, shell frames and section thickness: a verified .ladruno only, as for Gauss groups.
      let layers: Record<string, Record<string, LayerGroupArrays>> | undefined;
      if (isLadruno(rf) && rf.elementIndexVerdict().verified) {
        for (const st of rf.index.stages) {
          for (const g of st.layers ?? []) {
            if (g.refused.length) continue;
            const e = rf.layerElementIds(st.id, g.id);
            if (e.mapping !== "fem_eid") throw new Error(`${g.path}: the file is verified but its rows read as ${e.mapping}`);
            const f = rf.layerFrames(st.id, g.id);
            layers ??= {};
            (layers[st.id] ??= {})[g.id] = {
              elementIds: e.ids,
              quaternions: f.quaternions,
              recorded: f.recorded,
              thickness: g.geometry.state === "present" ? g.geometry.thickness : null,
            };
          }
        }
      }
      const warnings = [...rf.index.warnings];
      // One results slot per set (pairing.ts): the stem's other results file is never read; say so.
      const other = unopenedSibling(path, existsSync);
      if (other !== null) {
        warnings.push(
          `${baseName(other)} is not opened: a set reads one results file, and ${baseName(path)} is this one ` +
            "(the file opened wins; otherwise the .ladruno, ADR 0122 D1). Open the other file itself to read it",
        );
      }
      const meta = metaOf(rf, warnings);
      return { ok: true, meta, nodeIds, elementIds, ...(layers ? { layers } : {}), warnings, sizeBytes: sizeOf(path), readMs: performance.now() - t };
    } catch (err) {
      this.close();
      return { ok: false, error: message(err) };
    }
  }

  /** The handle for a read of the indexed file, re-opened when idle; null when the file is no longer the one indexed. */
  private handle(path: string): AnyResultsFile | null {
    const ix = this.indexed;
    if (!ix || ix.path !== path) throw new Error(`results:readStep: ${path} is not the open results file`);
    // Size and mtime first, on every read: an in-place rewrite under an open handle shows here.
    if (signature(path) !== ix.signature) {
      this.close();
      return null;
    }
    if (this.file) return this.file;
    const rf = openAnyResults(this.h5, path);
    if (identityOf(rf) !== ix.identity) {
      rf.close();
      return null;
    }
    this.file = rf;
    return rf;
  }

  private armIdle(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = null;
      this.file?.close();
      this.file = null;
    }, this.idleMs);
    // An idle timer never keeps the process alive (tests, app quit).
    (this.timer as { unref?: () => void }).unref?.();
  }

  /**
   * ADR 0137 D5 (H3, #3059): one read serves every consumer of a step. The last `STEP_CACHE`
   * answers are kept, keyed by everything that changes the answer: the file's on-disk signature and
   * identity, the stage, the step, and each optional part of the request (element, line diagram,
   * tensor, layers, springs, hinges). A request with none of those parts (nodal values only, which
   * every answer carries) is served from any kept answer for the same step. A changed file misses
   * by its signature; no open or close order is assumed.
   */
  readStep(req: StepRequest): StepAnswer {
    const ix = this.indexed;
    let sig: string | null = null;
    if (ix !== null && ix.path === req.path) {
      try {
        sig = signature(req.path);
      } catch {
        sig = null;
      }
    }
    if (ix === null || sig === null || sig !== ix.signature) return this.readStepFresh(req);
    const base = JSON.stringify([req.path, sig, ix.identity, req.stage, req.step]);
    const parts = [req.element ?? null, req.lineDiagram ?? null, req.tensor ?? null, req.layers ?? null, req.springs === true, req.hinges === true];
    const key = JSON.stringify([base, ...parts]);
    const nodalOnly = parts.every((p) => p === null || p === false);
    const at = this.stepCache.findIndex((e) => e.key === key || (nodalOnly && e.base === base));
    if (at >= 0) {
      const [hit] = this.stepCache.splice(at, 1);
      this.stepCache.push(hit!);
      this.stepStats.hits++;
      const a = hit!.answer;
      // A nodal-only request served from a fuller answer gets the nodal values (and elementActive mask if any).
      return hit!.key === key
        ? { ...a, seq: req.seq }
        : { ok: true, seq: req.seq, stage: a.stage, step: a.step, nodal: a.nodal, gauss: {}, ...(a.elementActive !== undefined ? { elementActive: a.elementActive } : {}) };
    }
    const answer = this.readStepFresh(req);
    if (answer.ok) {
      this.stepCache.push({ key, base, answer });
      while (this.stepCache.length > STEP_CACHE) this.stepCache.shift();
    }
    return answer;
  }

  /**
   * ADR 0137 H3: the lowest and highest finite value of one nodal component over the stage's nodes
   * at one step, for a tool (the reduced values it draws). It reads through `readStep`, so it
   * shares the viewport's read of the same step.
   */
  stepRange(req: StepRangeRequest): StepRangeAnswer {
    const a = this.readStep({ path: req.path, stage: req.stage, step: req.step, seq: -1 });
    if (!a.ok) return { ok: false, error: a.error, ...(a.changed ? { changed: true as const } : {}) };
    const v = a.nodal[req.component];
    if (v === undefined) return { ok: false, error: `stage ${req.stage} has no nodal component ${JSON.stringify(req.component)}` };
    let lo = Infinity, hi = -Infinity, n = 0;
    for (let i = 0; i < v.length; i++) {
      const x = v[i]!;
      if (!Number.isFinite(x)) continue;
      n++;
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
    return { ok: true, stage: req.stage, step: req.step, component: req.component, min: n ? lo : null, max: n ? hi : null, nodes: n };
  }

  /** How many step reads were served from the cache, and how many were read (tests and the harness read it). */
  stepCounts(): { hits: number; reads: number } {
    return { ...this.stepStats };
  }

  /** The nodal components of one step of the indexed file. Another path is refused; a changed file answers `changed`. */
  private readStepFresh(req: StepRequest): StepAnswer {
    this.stepStats.reads++;
    try {
      const rf = this.handle(req.path);
      if (!rf) {
        return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before any step is shown` };
      }
      this.armIdle();
      const s = rf.stage(req.stage);
      const comps = s.nodes ? s.nodes.components : [];
      const values = comps.length ? rf.readNodalStep(s.id, comps, req.step) : [];
      // A stage with no nodal results still checks the step against its time vector.
      if (!comps.length && (!Number.isInteger(req.step) || req.step < 0 || req.step >= s.nSteps)) {
        throw new Error(`step ${req.step} is outside stage ${s.id} (0..${s.nSteps - 1})`);
      }
      const nodal: Record<string, Float64Array> = {};
      comps.forEach((c, i) => (nodal[c] = values[i]!));
      const gauss: Record<string, Float64Array> = {};
      if (req.element !== undefined) {
        const st = s as StageInfo;
        const v = rf.elementIndexVerdict();
        // Fail closed: an unverified file's element values are never served (the renderer refuses them first).
        if (!v.verified) throw new Error(`element results of ${req.path} are refused: ${v.reason}`);
        for (const g of st.gauss) if (g.components.includes(req.element)) gauss[g.id] = rf.readGaussStep(s.id, g.id, req.element, req.step);
        if (!Object.keys(gauss).length) throw new Error(`stage ${s.id} has no gauss group with component ${JSON.stringify(req.element)}`);
      }
      let tensor: Record<string, Record<string, Float64Array>> | undefined;
      if (req.tensor !== undefined) {
        const st = s as StageInfo;
        const v = rf.elementIndexVerdict();
        if (!v.verified) throw new Error(`element results of ${req.path} are refused: ${v.reason}`);
        tensor = {};
        for (const c of req.tensor) {
          const byGroup: Record<string, Float64Array> = {};
          for (const g of st.gauss) if (g.components.includes(c)) byGroup[g.id] = rf.readGaussStep(s.id, g.id, c, req.step);
          if (!Object.keys(byGroup).length) throw new Error(`stage ${s.id} has no gauss group with component ${JSON.stringify(c)}`);
          tensor[c] = byGroup;
        }
      }
      let layers: Record<string, { values: Float64Array; layers: number[] }> | undefined;
      if (req.layers !== undefined) {
        if (!isLadruno(rf)) throw new Error(`${req.path} is not a .ladruno: only it records layered-shell results the viewer reads`);
        const v = rf.elementIndexVerdict();
        if (!v.verified) throw new Error(`element results of ${req.path} are refused: ${v.reason}`);
        layers = {};
        const { components, pick } = req.layers;
        for (const g of (s as StageInfo).layers ?? []) {
          if (g.refused.length || !components.every((c) => g.components.includes(c))) continue;
          const which = pick === "all" ? Array.from({ length: g.nLayers }, (_, k) => k) : g.nLayers > 1 ? [0, g.nLayers - 1] : [0];
          layers[g.id] = { values: rf.readLayerStep(s.id, g.id, components, which, req.step), layers: which };
        }
        if (!Object.keys(layers).length) throw new Error(`stage ${s.id} has no layer group with components ${components.join(", ")}`);
      }
      let lineDiagram: LadrunoLineStationStep | null | undefined;
      let lineDiagramError: string | undefined;
      if (req.lineDiagram !== undefined) {
        try {
          if (isLadruno(rf)) {
            // No warningsOut here (#2348): each warning this read can give (a MODEL/LOCAL_AXES group it does not read,
            // a basicForce bucket it refuses) was given once at open, by metaOf's availableLineStations for this stage,
            // and a malformed step LOCAL_AXES bucket is refused, not warned (#2349). Passing it would repeat them each step.
            lineDiagram = rf.readLineStationStep(s.id, req.lineDiagram, req.step);
          } else {
            const v = rf.elementIndexVerdict();
            if (!v.verified) throw new Error(`line-station results of ${req.path} are refused: ${v.reason}`);
            lineDiagram = rf.readLineStationStep(s.id, req.lineDiagram, req.step);
          }
        } catch (err) {
          lineDiagram = null;
          lineDiagramError = message(err);
        }
      }
      let springs: LadrunoSpringStep | null | undefined;
      let springsError: string | undefined;
      if (req.springs) {
        try {
          if (!(rf instanceof LadrunoFile)) throw new Error(`${req.path} is not one .ladruno file: only it records zero-length spring forces the viewer reads`);
          springs = rf.readSpringStep(s.id, req.step);
        } catch (err) {
          springs = null;
          springsError = message(err);
        }
      }
      let hinges: LadrunoHingeStep | null | undefined;
      let hingesError: string | undefined;
      if (req.hinges) {
        try {
          if (!(rf instanceof LadrunoFile)) throw new Error(`${req.path} is not one .ladruno file: only it records the hinge results the viewer reads`);
          hinges = rf.readHingeStep(s.id, req.step);
        } catch (err) {
          hinges = null;
          hingesError = message(err);
        }
      }
      const elementActive: LadrunoElementActiveStep | null | undefined =
        rf instanceof LadrunoFile && rf.hasElementActive(s.id) ? rf.readElementActiveStep(s.id, req.step) : undefined;
      return {
        ok: true,
        seq: req.seq,
        stage: s.id,
        step: req.step,
        nodal,
        gauss,
        ...(tensor !== undefined ? { tensor } : {}),
        ...(layers !== undefined ? { layers } : {}),
        ...(lineDiagram !== undefined ? { lineDiagram } : {}),
        ...(lineDiagramError !== undefined ? { lineDiagramError } : {}),
        ...(springs !== undefined ? { springs } : {}),
        ...(springsError !== undefined ? { springsError } : {}),
        ...(hinges !== undefined ? { hinges } : {}),
        ...(hingesError !== undefined ? { hingesError } : {}),
        ...(elementActive !== undefined ? { elementActive } : {}),
      };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /** One element's `hingeSummary` over its stage. Another path is refused; a changed file answers `changed`. */
  readHingeHistory(req: HingeHistoryRequest): HingeHistoryAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before any hinge history` };
      this.armIdle();
      if (!(rf instanceof LadrunoFile)) throw new Error(`${req.path} is not one .ladruno file: only it records the hinge results the viewer reads`);
      return { ok: true, seq: req.seq, stage: req.stage, ...rf.readHingeHistory(req.stage, req.element) };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /**
   * ADR 0137 H2b: node `req.node`'s whole history of one nodal component over a stage, read as one
   * column (the readers' `readNodeHistory`). A partitioned `.ladruno` set is refused by name: its
   * node lives in one part, and that read is not built yet.
   */
  readNodeHistory(req: NodeHistoryRequest): NodeHistoryAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before any history` };
      this.armIdle();
      if (rf instanceof LadrunoPartSet) throw new Error(`${req.path} is a partitioned .ladruno set: a node's history is not read from one yet`);
      return { ok: true, stage: req.stage, node: req.node, component: req.component, values: rf.readNodeHistory(req.stage, req.component, req.node) };
    } catch (err) {
      return { ok: false, error: message(err) };
    }
  }

  /**
   * ADR 0134 D5: the particle stages of the indexed `.ladruno` (metadata only;
   * reader/ladrunoParticles.ts read them at open), and the stages it refused,
   * by group, with why. A file that is not one `.ladruno` read at
   * FORMAT_MINOR_VERSION >= 2 holds no particles this app reads: refused, by name.
   */
  particleIndex(path: string): ParticleIndexAnswer {
    try {
      const rf = this.handle(path);
      if (!rf) return { ok: false, changed: true, error: `${path} changed on disk since it was indexed; it is read again before its particles are shown` };
      this.armIdle();
      const p = particlesOf(rf, path);
      return {
        ok: true,
        path,
        stages: p.stages.map(particleStageInfo),
        unread: p.refused.map((r) => ({ stage: r.group, reason: `refused: ${r.reason}` })),
      };
    } catch (err) {
      return { ok: false, error: message(err) };
    }
  }

  /**
   * ADR 0134 D5: output `req.output` of particle stage `req.stage`: POSITION, and
   * the colour field when one is asked, each by one hyperslab (`readOutput`): one
   * output is in memory, never the history. Another path is refused; a changed file
   * answers `changed`.
   */
  readParticleOutput(req: ParticleOutputRequest): ParticleOutputAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before any output is shown` };
      this.armIdle();
      const p = particlesOf(rf, req.path);
      const ndm = p.stage(req.stage).ndm;
      const pos = p.readOutput(req.stage, req.output, "POSITION");
      if (pos.nComp !== ndm) throw new Error(`stage ${req.stage}: POSITION has ${pos.nComp} components and the stage is ${ndm}-D`);
      let values: Float64Array | null = null;
      let nComp = 0;
      if (req.field === "POSITION") {
        values = pos.values;
        nComp = pos.nComp;
      } else if (req.field !== null) {
        const o = p.readOutput(req.stage, req.output, req.field);
        // The same rows of ID were read for both: the same particles, in the same order.
        if (o.ids.length !== pos.ids.length) throw new Error(`stage ${req.stage} output ${req.output}: ${req.field} read ${o.ids.length} particles and POSITION ${pos.ids.length}`);
        values = o.values;
        nComp = o.nComp;
      }
      const bodyIds = p.stage(req.stage).registry.bodyIds;
      const bodies = Int32Array.from(pos.rows, (r) => bodyIds[r]!);
      return { ok: true, seq: req.seq, stage: req.stage, output: req.output, step: pos.step, time: pos.time, ids: pos.ids, bodies, positions: pos.values, values, nComp };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /**
   * The particles `req.ids` at output `req.output` of stage `req.stage`: each one's body (from the
   * registry) and every field's values there, read one row each (`rowOf`, `readRow`); a particle
   * absent from that output answers `present: false`.
   */
  readParticlePick(req: ParticlePickRequest): ParticlePickAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before a particle is picked` };
      this.armIdle();
      const p = particlesOf(rf, req.path);
      const st = p.stage(req.stage);
      const rows = req.ids.map((id) => {
        const reg = indexOfSorted(st.registry.ids, id);
        if (reg < 0) throw new Error(`particle ${id} is not in stage ${req.stage}'s registry`);
        const row = p.rowOf(req.stage, req.output, id);
        const fields: Record<string, number[]> = {};
        if (row >= 0) for (const f of st.fields) fields[f.name] = Array.from(p.readRow(req.stage, f.name, row));
        return { id, body: st.registry.bodyIds[reg]!, present: row >= 0, fields };
      });
      return { ok: true, stage: req.stage, output: req.output, rows };
    } catch (err) {
      return { ok: false, error: message(err) };
    }
  }

  /** The history of `req.field` at each of `req.ids` over the stage's outputs (`readHistory`: a few row reads per output). */
  readParticleHistory(req: ParticleHistoryRequest): ParticleHistoryAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before a history is shown` };
      this.armIdle();
      const h = particlesOf(rf, req.path).readHistory(req.stage, req.ids, req.field);
      return { ok: true, seq: req.seq, stage: req.stage, field: req.field, ids: [...req.ids], nComp: h.nComp, values: h.values };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /** Amendment 6: global series `req.name` of a stage (`readSeries`: one row per output, read whole). */
  readParticleSeries(req: ParticleSeriesRequest): ParticleSeriesAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed; it is read again before a series is shown` };
      this.armIdle();
      const r = particlesOf(rf, req.path).readSeries(req.stage, req.name);
      return { ok: true, seq: req.seq, stage: req.stage, name: req.name, nComp: r.nComp, time: r.time, values: r.values };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /** ADR 0142 D5: index of Contract 2 AEM stages in the open `.ladruno` (metadata only). */
  aemIndex(path: string): AemIndexAnswer {
    try {
      const rf = this.handle(path);
      if (!rf) return { ok: false, changed: true, error: `${path} changed on disk since it was indexed; it is read again before AEM results are shown` };
      this.armIdle();
      const a = aemOf(rf, path);
      return {
        ok: true,
        path,
        stages: a.stages.map(aemStageInfo),
        unread: a.refused.map((r) => ({ stage: r.group, reason: `refused: ${r.reason}` })),
      };
    } catch (err) {
      return { ok: false, error: message(err) };
    }
  }

  /** ADR 0142 D5: static AEM block/interface geometry for one stage (cached in renderer effects). */
  readAemModel(req: AemModelRequest): AemModelAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, changed: true, error: `${req.path} changed on disk since it was indexed` };
      this.armIdle();
      const a = aemOf(rf, req.path);
      return { ok: true, stage: req.stage, model: a.readModel(req.stage) };
    } catch (err) {
      return { ok: false, error: message(err) };
    }
  }

  /** ADR 0142 D5: one output frame of an AEM stage, read lazily by hyperslab. */
  readAemOutput(req: AemOutputRequest): AemOutputAnswer {
    try {
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, seq: req.seq, changed: true, error: `${req.path} changed on disk since it was indexed` };
      this.armIdle();
      const a = aemOf(rf, req.path);
      const out = a.readOutput(req.stage, req.output);
      return { ok: true, seq: req.seq, stage: req.stage, ...out };
    } catch (err) {
      return { ok: false, seq: req.seq, error: message(err) };
    }
  }

  /** Ask scan `scanId` to stop; it answers `cancelled` at its next chunk. */
  cancelScan(scanId: number): void {
    if (this.running.has(scanId)) this.cancelled.add(scanId);
  }

  /** Scans running now (tests check that a cancel stops one). */
  runningScans(): number[] {
    return [...this.running];
  }

  /**
   * The history range of `req.components` (their magnitude when
   * `req.magnitude`) over every step of `req.stage`, read in chunks of
   * `chunkSteps` steps (about 4 MB each by default) with a yield between
   * chunks, so step reads are served while it runs. NaN values (a node a
   * merged record did not cover, h5-schema.md) are not values and are
   * skipped, as the Qt contour skips them. `paceMs` waits between chunks
   * (capture mode only, so a still can show a scan in progress).
   */
  async scan(req: ScanRequest, progress: (p: ScanProgress) => void, opts: { chunkSteps?: number; paceMs?: number; progressMs?: number } = {}): Promise<ScanAnswer> {
    const id = req.scanId;
    this.running.add(id);
    const t = performance.now();
    try {
      let rf = this.handle(req.path);
      if (!rf) return { ok: false, scanId: id, changed: true, error: `${req.path} changed on disk since it was indexed` };
      const st = rf.stage(req.stage);
      if (req.source === "line") return await this.scanLine(req, rf, st, progress, opts, t);
      if (req.source === "element") return await this.scanElement(req, rf, st as StageInfo, progress, opts, t);
      const n = st.nodes?.ids.length ?? 0;
      if (!st.nodes) throw new Error(`stage ${st.id} has no nodal results`);
      if (req.components.length === 0) throw new Error("a scan needs at least one component");
      if (!req.magnitude && req.components.length !== 1) throw new Error(`a component scan reads one component; got ${req.components.length}`);
      const T = st.nSteps;
      const chunk = opts.chunkSteps ?? Math.max(1, Math.floor(4e6 / (8 * Math.max(1, n) * req.components.length)));
      let lo = Infinity;
      let hi = -Infinity;
      let lastProgress = -Infinity;
      for (let k0 = 0; k0 < T; k0 += chunk) {
        if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
        rf = this.handle(req.path);
        if (!rf) return { ok: false, scanId: id, changed: true, error: `${req.path} changed on disk during the scan` };
        this.armIdle();
        const k1 = Math.min(T, k0 + chunk);
        const rows = rf.readNodalRows(st.id, req.components, k0, k1);
        const len = rows[0]!.length;
        if (req.magnitude) {
          for (let i = 0; i < len; i++) {
            let sq = 0;
            for (const r of rows) sq += r[i]! * r[i]!;
            const v = Math.sqrt(sq);
            if (!Number.isFinite(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        } else {
          const r = rows[0]!;
          for (let i = 0; i < len; i++) {
            const v = r[i]!;
            if (!Number.isFinite(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
        const now = performance.now();
        if (k1 < T && now - lastProgress >= (opts.progressMs ?? 100)) {
          lastProgress = now;
          progress({ scanId: id, done: k1, total: T });
        }
        await new Promise((r) => (opts.paceMs ? setTimeout(r, opts.paceMs) : setImmediate(r)));
      }
      if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
      const finite = lo <= hi;
      return { ok: true, scanId: id, min: finite ? lo : null, max: finite ? hi : null, steps: T, ms: performance.now() - t };
    } catch (err) {
      return { ok: false, scanId: id, error: message(err) };
    } finally {
      this.running.delete(id);
      this.cancelled.delete(id);
    }
  }

  /**
   * The line-station history range (.ladruno or verified results.h5): one 1-D beam
   * line-station component across all steps of `st.id`, read in chunks of steps
   * via hyperslab (`stepRange: [k0, k1)`) so transient stages never allocate the
   * full `nSteps × nStations` slab at once. Runs inside `scan`.
   */
  private async scanLine(
    req: ScanRequest,
    first: AnyResultsFile,
    st: StageInfo,
    progress: (p: ScanProgress) => void,
    opts: { chunkSteps?: number; paceMs?: number; progressMs?: number },
    t: number,
  ): Promise<ScanAnswer> {
    const id = req.scanId;
    if (!isLadruno(first)) {
      const v = first.elementIndexVerdict();
      if (!v.verified) throw new Error(`line-station results of ${req.path} are refused: ${v.reason}`);
    }
    if (req.components.length !== 1 || req.magnitude) throw new Error("a line-station scan reads one component, never a magnitude");
    const comp = req.components[0]!;
    const T = st.nSteps;
    if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
    if (T === 0) return { ok: true, scanId: id, min: null, max: null, steps: 0, ms: performance.now() - t };
    this.armIdle();
    const probe = first.readLineStations(st.id, comp, { stepRange: [0, 1] });
    const nRows = probe.elementIndex.length;
    const chunk = opts.chunkSteps ?? Math.max(1, Math.floor(4e6 / (8 * Math.max(1, nRows))));
    let lo = Infinity;
    let hi = -Infinity;
    let lastProgress = -Infinity;
    for (let k0 = 0; k0 < T; k0 += chunk) {
      if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, scanId: id, changed: true, error: `${req.path} changed on disk during the scan` };
      this.armIdle();
      const k1 = Math.min(T, k0 + chunk);
      const slab =
        k0 === 0 && k1 === 1
          ? probe
          : rf.readLineStations(st.id, comp, { stepRange: [k0, k1] });
      for (let i = 0; i < slab.values.length; i++) {
        const v = slab.values[i]!;
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const now = performance.now();
      if (k1 < T && now - lastProgress >= (opts.progressMs ?? 100)) {
        lastProgress = now;
        progress({ scanId: id, done: k1, total: T });
      }
      await new Promise((r) => (opts.paceMs ? setTimeout(r, opts.paceMs) : setImmediate(r)));
    }
    if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
    const finite = lo <= hi;
    return { ok: true, scanId: id, min: finite ? lo : null, max: finite ? hi : null, steps: T, ms: performance.now() - t };
  }

  /**
   * The element history range (V4c2a): one Gauss component of every group
   * that has it, reduced per element (gaussCellValues: NaN when any of the
   * element's points is not finite), in chunks of steps. Runs inside `scan`.
   */
  private async scanElement(
    req: ScanRequest,
    first: AnyResultsFile,
    st: StageInfo,
    progress: (p: ScanProgress) => void,
    opts: { chunkSteps?: number; paceMs?: number; progressMs?: number },
    t: number,
  ): Promise<ScanAnswer> {
    const id = req.scanId;
    const v = first.elementIndexVerdict();
    if (!v.verified) throw new Error(`element results of ${req.path} are refused: ${v.reason}`);
    if (req.components.length !== 1 || req.magnitude) throw new Error("an element scan reads one component, never a magnitude");
    const comp = req.components[0]!;
    const groups = st.gauss.filter((g) => g.components.includes(comp));
    if (!groups.length) throw new Error(`stage ${st.id} has no gauss group with component ${JSON.stringify(comp)}`);
    const plan = req.plan;
    if (plan) {
      // The plan names the field's groups, in its order and sizes; anything else is refused, never re-mapped.
      const same = plan.groups.length === groups.length && plan.groups.every((pg, i) => pg.id === groups[i]!.id && pg.nElements === groups[i]!.nElements && pg.nGauss === groups[i]!.nGauss);
      if (!same) throw new Error(`the extrapolation plan's groups (${plan.groups.map((g) => g.id).join(", ")}) are not stage ${st.id}'s groups with ${comp}`);
    }
    const T = st.nSteps;
    const per = groups.reduce((a, g) => a + g.nElements * g.nGauss, 0);
    const chunk = opts.chunkSteps ?? Math.max(1, Math.floor(4e6 / (8 * Math.max(1, per))));
    let lo = Infinity;
    let hi = -Infinity;
    let lastProgress = -Infinity;
    for (let k0 = 0; k0 < T; k0 += chunk) {
      if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
      const rf = this.handle(req.path);
      if (!rf) return { ok: false, scanId: id, changed: true, error: `${req.path} changed on disk during the scan` };
      this.armIdle();
      const k1 = Math.min(T, k0 + chunk);
      if (plan) {
        const rows = groups.map((g) => rf.readGaussRows(st.id, g.id, comp, k0, k1));
        for (let k = 0; k < k1 - k0; k++) {
          const r = planRange(applyPlan(plan, rows.map((x, i) => x.subarray(k * groups[i]!.nElements * groups[i]!.nGauss, (k + 1) * groups[i]!.nElements * groups[i]!.nGauss))));
          if (r && r.min < lo) lo = r.min;
          if (r && r.max > hi) hi = r.max;
        }
      } else {
        for (const g of groups) {
          const rows = rf.readGaussRows(st.id, g.id, comp, k0, k1);
          const vals = gaussCellValues(rows, (k1 - k0) * g.nElements, g.nGauss);
          for (let i = 0; i < vals.length; i++) {
            const x = vals[i]!;
            if (!Number.isFinite(x)) continue;
            if (x < lo) lo = x;
            if (x > hi) hi = x;
          }
        }
      }
      const now = performance.now();
      if (k1 < T && now - lastProgress >= (opts.progressMs ?? 100)) {
        lastProgress = now;
        progress({ scanId: id, done: k1, total: T });
      }
      await new Promise((r) => (opts.paceMs ? setTimeout(r, opts.paceMs) : setImmediate(r)));
    }
    if (this.cancelled.has(id)) return { ok: false, scanId: id, cancelled: true, error: "cancelled" };
    const finite = lo <= hi;
    return { ok: true, scanId: id, min: finite ? lo : null, max: finite ? hi : null, steps: T, ms: performance.now() - t };
  }

  /** Close the handle now (the index is kept: the next read re-opens and checks it). */
  close(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.file?.close();
    this.file = null;
  }
}
