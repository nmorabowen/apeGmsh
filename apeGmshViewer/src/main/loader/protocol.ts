// The messages between main and the loader process (ADR 0137 D2, #3058).
//
// Main asks for one read and the loader answers it. Each request carries an id, and its answer
// carries the same id. A history scan also sends progress events while it runs. Both directions
// cross a structured clone (Electron's `utilityProcess` port, or Node's
// `serialization: "advanced"` in the door tests), so the answers are plain data and typed arrays,
// as the IPC to the page already requires.

import type { ModelFile } from "../../model/types.ts";
import type {
  AemIndexAnswer,
  AemModelAnswer,
  AemModelRequest,
  AemOutputAnswer,
  AemOutputRequest,
  HingeHistoryAnswer,
  HingeHistoryRequest,
  NodeHistoryAnswer,
  NodeHistoryRequest,
  StepRangeAnswer,
  StepRangeRequest,
  ParticleIndexAnswer,
  ParticleOutputAnswer,
  ParticleOutputRequest,
  ParticlePickRequest,
  ParticlePickAnswer,
  ParticleHistoryRequest,
  ParticleHistoryAnswer,
  ParticleSeriesRequest,
  ParticleSeriesAnswer,
  ParticleSetAnswer,
  ResultsOpenAnswer,
  ScanAnswer,
  ScanProgress,
  ScanRequest,
  StepAnswer,
  StepRequest,
} from "../results.ts";
import type { GeometryAnswer, LineageAnswer, ProvenanceAnswer, StageElementsAnswer } from "../zones.ts";
import type { UserColumnRead, UserRead } from "../../reader/userFile.ts";
import type { CaseRead, SpectrumTarget } from "../../reader/userSpectra.ts";

/** What `model:open` hands the page beside the model: its zones, read in the same visit to the file. */
export interface ModelOpened {
  model: ModelFile;
  provenance: ProvenanceAnswer;
  lineage: LineageAnswer;
  stageElements: StageElementsAnswer;
}

/** Each one-file read the loader makes, by its op, with the value a success answers. */
export interface LoaderOps {
  /** The model and its /provenance, /meta/lineage and /sequence element tags (`model:open`). */
  model: ModelOpened;
  /** The model's node and element counts, and nothing else of it (`compare:model`). */
  modelCounts: { nodes: number; elements: number };
  /** A /geometry sibling (`geometry:open`). A reader error is an `ok: false` answer, not a failure. */
  geometry: GeometryAnswer;
  /** A model's /provenance (`source:goto`). A reader error is an `ok: false` answer, not a failure. */
  provenance: ProvenanceAnswer;
  /** The model's cell count from the shape of each `/elements/<alias>/ids`, before the model is read (the memory warning, #3057). */
  cells: number;
  /** A `<stem>.particles.h5` (`particles:set`). A reader error is an `ok: false` answer. */
  particleSet: ParticleSetAnswer;
  /** VR3-c: a `.user.h5` index and A6's staleness against the set's model and results (`user:read`, `compare:userRead`). */
  userSet: UserRead;
  /** VR3-c: one component of a state-free `ON_NODES` user result (`user:readResult`, `compare:userReadResult`). */
  userResult: UserColumnRead;
  /** VR3-c: one result of one `/spectra` case, with its per-mode DATA (`user:readCase`). */
  userCase: CaseRead;
  /** VR3-c: a model's `/meta/lineage`, the compare set's pairing key (`variants:compare`, `compare:model`). */
  lineage: LineageAnswer;
  /**
   * VR3-c: close every handle the loader holds on the file, and say how many it closed. A
   * combination save releases the loader's handles on the `.user.h5` with it before the replace
   * (main/combinations.ts rule 2): a handle the loader kept would make Windows refuse the replace.
   */
  release: number;
  /** VR3-c: the `--mode=measure` read row of a `.ladruno` or a native results file (modes/measure.ts). */
  measureReadRow: MeasureReadRow | { skip: string };
  /** VR3-c: `--mode=measure-results` on an `.mpco`: the open and one dataset's read, timed. */
  measureMpco: MeasureMpco;
  /** VR3-c: `--mode=measure-results` on a results.h5: the open and the reads, timed. The file stays open for `measureStep`. */
  measureResults: MeasureResults;
  /** VR3-c: one step of the file `measureResults` holds open, timed (the scrub's `results:step`). */
  measureStep: { values: Float64Array[]; readMs: number };
  /** VR3-c: close the file `measureResults` holds open; whether it held one on that path. */
  measureClose: boolean;
}

export type LoaderOp = keyof LoaderOps;

/** What an op takes after its path. An op not listed here reads its path alone. */
interface OpArgs {
  userSet: [model: string | null, results: string | null];
  userResult: [model: string | null, results: string | null, name: string, component: string];
  userCase: [name: string, target: SpectrumTarget, label: string];
  measureReadRow: [kind: "ladruno" | "native"];
  measureMpco: [dataset: string];
  measureStep: [kind: "nodal" | "gauss", step: number];
}

/** Each op's arguments after its path: `[]` for an op that reads its path alone. */
export type LoaderOpArgs = { [K in LoaderOp]: K extends keyof OpArgs ? OpArgs[K] : [] };

/** One op with its path and arguments, before main gives it an id: a union keyed by `op`. */
export type LoaderOpAsk = { [K in LoaderOp]: { op: K; path: string; args: LoaderOpArgs[K] } }[LoaderOp];

/** A request for an op: a union keyed by `op`. `LoaderOpRequest<K>` is op `K`'s, as a function generic in `K` reads it. */
export type LoaderOpRequest<K extends LoaderOp = LoaderOp> = { [O in LoaderOp]: { id: number; op: O; path: string; args: LoaderOpArgs[O] } }[K];

/** The `--mode=measure` read row of one results file (ADR 0122 slice 4, #2129), timed in the loader. */
export interface MeasureReadRow {
  file: string;
  sizeBytes: number;
  stage: string;
  steps: number;
  nodes: number;
  components: string[];
  layout: string;
  indexMs: number;
  stepColdMs: number;
  stepWarmMs: number;
}

/** `--mode=measure-results` on an `.mpco` (#1707): the open, then one dataset read whole. */
export type MeasureMpco =
  | { kind: "mpco"; file: string; sizeBytes: number; openMs: number; openError: string }
  | { kind: "mpco"; file: string; sizeBytes: number; openMs: number; dataset: string; shape: number[] | null; readMs: number; bytes: number };

/** `--mode=measure-results` on a results.h5 (#1707): its open, and the reads of its first stage, cold then warm. */
export interface MeasureResults {
  file: string;
  sizeBytes: number;
  openMs: number;
  nodes: number;
  elements: number;
  steps: number;
  /** The middle step, the one the cold and warm reads time. */
  mid: number;
  fields: { nodal: string[]; gauss: { group: string; nGauss: number; components: string[] }[] };
  sourceType: string | null;
  nodalStep: { components: string[]; coldMs: number; warmMs: number };
  elementStep: { component: string; values: number; coldMs: number; warmMs: number };
  nodeHistory: { node: number; values: number; coldMs: number; warmMs: number };
  eagerBytes: { nodal: number; gauss: number; total: number };
}

/** The two results hosts the loader keeps: the window set's and the compare set's (ADR 0132 D9.5). */
export type ResultsHostName = "window" | "compare";

/** A `ResultsHost` call the loader makes on one of its hosts, with its arguments and its answer. */
export interface ResultsCalls {
  open: { args: [path: string]; answer: ResultsOpenAnswer };
  readStep: { args: [req: StepRequest]; answer: StepAnswer };
  readHingeHistory: { args: [req: HingeHistoryRequest]; answer: HingeHistoryAnswer };
  readNodeHistory: { args: [req: NodeHistoryRequest]; answer: NodeHistoryAnswer };
  stepRange: { args: [req: StepRangeRequest]; answer: StepRangeAnswer };
  stepCounts: { args: []; answer: { hits: number; reads: number } };
  scan: { args: [req: ScanRequest, opts: ScanOptions]; answer: ScanAnswer };
  cancelScan: { args: [scanId: number]; answer: void };
  particleIndex: { args: [path: string]; answer: ParticleIndexAnswer };
  readParticleOutput: { args: [req: ParticleOutputRequest]; answer: ParticleOutputAnswer };
  readParticlePick: { args: [req: ParticlePickRequest]; answer: ParticlePickAnswer };
  readParticleHistory: { args: [req: ParticleHistoryRequest]; answer: ParticleHistoryAnswer };
  readParticleSeries: { args: [req: ParticleSeriesRequest]; answer: ParticleSeriesAnswer };
  aemIndex: { args: [path: string]; answer: AemIndexAnswer };
  readAemModel: { args: [req: AemModelRequest]; answer: AemModelAnswer };
  readAemOutput: { args: [req: AemOutputRequest]; answer: AemOutputAnswer };
  close: { args: []; answer: void };
}

export type ResultsCall = keyof ResultsCalls;

/** `ResultsHost.scan`'s pacing (capture mode reads one step per chunk, 2 s apart). */
export interface ScanOptions {
  chunkSteps?: number;
  paceMs?: number;
  progressMs?: number;
}

/** One results call with its arguments, before main addresses it: a union keyed by `call`. */
export type ResultsAsk = { [K in ResultsCall]: { call: K; args: ResultsCalls[K]["args"] } }[ResultsCall];

/**
 * A call on a results host: a union keyed by `call`, so each call's arguments are typed (finding 9 of
 * the 2026-11-24 review). `ResultsRequest<K>` is call `K`'s, as a function generic in `K` reads it.
 */
export type ResultsRequest<K extends ResultsCall = ResultsCall> = { [C in ResultsCall]: { id: number; op: "results"; host: ResultsHostName; call: C; args: ResultsCalls[C]["args"] } }[K];

export type LoaderRequest = LoaderOpRequest | ResultsRequest;

/** What a success answers: an op's value (`LoaderOps`) or a results call's answer (`ResultsCalls`). */
export type LoaderValue = LoaderOps[LoaderOp] | ResultsCalls[ResultsCall]["answer"];

/**
 * The answer to one request, matched to it by id. `LoaderReply<V>` answers a request whose op or
 * call answers `V` (`LoaderReply<LoaderOps["model"]>`, `LoaderReply<ResultsCalls["readStep"]["answer"]>`).
 * A failure is the reader's message, which main hands the page unchanged (a refusal names its zone).
 */
export type LoaderReply<V extends LoaderValue = LoaderValue> = { id: number; ok: true; value: V } | { id: number; ok: false; error: string };

/** A running scan's progress, sent between its chunks. */
export interface ScanProgressEvent {
  event: "scanProgress";
  host: ResultsHostName;
  progress: ScanProgress;
}

export type LoaderMessage = LoaderReply | ScanProgressEvent;
