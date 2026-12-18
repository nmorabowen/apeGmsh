// The line diagram's step range and history scan, as two Jobs (ADR 0145 D5, S9e).
// What they replaced in effects.ts: `lineRangeFor` (the step data last measured, and
// the context it was measured on), `lineScanRun` and `lineScanCache` (the scan running
// and the scans that finished), `stopLineScan`, `startLineScan`, the `scanSeq` they drew
// their ids from, and four `queueMicrotask`s that landed their outcomes.
//
// Both report to the slot the card, the colour bar and the layer already read, so the
// slot is the job's status (`jobs` never holds them):
// - `lineDiagram.stepRange` is `{ key, min, max, context, error }`: `key` is the step's,
//   `context` the full key the range was measured on (the step, the plane, the deformed
//   shape, the beams drawn, the colour range ...), `error` why measuring threw;
// - `lineDiagram.scan` is `{ key, status: running | done | failed, done, total, min, max,
//   error }` for the scan key.
//
// The range is a function of the step's data (the step job's value) and of the beams the
// viewport draws, so its key is wanted only once that data has landed for the step shown,
// and names everything the measure reads that is not the file: a read outside the key
// (the scale, the sign, the colour map: they reach `buildLineDiagram3D` so the layer's
// build is this one's cache hit) is a new request, not a stale measure.
// The scan is main's (`scanResults`); it is cancelled in main when its request stops
// being wanted (`abandon`), and the scans that finished for the file read now are kept by
// key (`done`), so a diagram turned off and on is not scanned again.

import type { BlobStore } from "../state/blobs.ts";
import { finiteRange, finiteRangeOf } from "../state/contour.ts";
import { buildLineDiagram3D, joinLadrunoElements, stateObjectDigest, visibleLineDigest } from "../state/lineDiagram.ts";
import { deformView, lineDiagramClimOf, lineDiagramKeysOf, resultsPairing, summarizeDrawnBeams } from "../state/selectors.ts";
import type { Event, LineDiagramBeamSummary, ResultsInfo, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import type { Active, ScanProgress, ScanRead } from "./contour.ts";
import { ScanRefusal } from "./contour.ts";
import type { DisplacementData, StepData } from "./data.ts";
import { logThrown, Refusal, thrownText, type JobSpec } from "./job.ts";

/** What measuring the step's line diagram says: its range, the notice for the card, and the beams drawn (absent for a step that has none). */
export interface LineRange {
  min: number | null;
  max: number | null;
  notice: string | null;
  drawnBeams?: LineDiagramBeamSummary[];
}

/** What the range reads that is not the store. effects.ts passes the kernels, which it alone may import (ADR 0145 D1's importer lists). */
interface LineRangeDeps {
  blobs: BlobStore;
  /** The step job's value. */
  step(): StepData | null;
  /** The deformed shape's displacement job's value. */
  displacement(): DisplacementData | null;
  /** The camera's view direction (the screen plane extrudes along it); [0, 0, -1] with no camera. */
  viewDir(): readonly [number, number, number];
  /** The line segments the viewport draws: the hidden and the step's deactivated elements left out (`SceneInputs.drawn`); undefined with no mesh. */
  drawnLines(s: State, elementActive: StepData["elementActive"]): Int32Array | undefined;
  /** Zero-length segments stay zero-length when deformed, as the viewport draws them (kernels/deform.ts). */
  collapse(base: Float32Array, deformed: Float32Array): void;
}

/** What a step's range is measured on: the key, and the pieces `run` measures with. */
interface Context {
  key: string;
  data: StepData;
  stage: number;
  /** a step the reader could not read stations for: its notice is the whole answer */
  error: boolean;
  disp: DisplacementData | null;
  deformActive: boolean;
  visible: Int32Array | undefined;
  lineElement: Int32Array | null;
  viewDir: readonly [number, number, number];
  clim: readonly [number, number] | null;
}

/** The store paths the key and the measure read (probed in test/contract/lineRange.test.ts). */
const RANGE_READS = [
  // `deformView`'s key names a pinned reference (state/reference.ts).
  "reference",
  // `lineDiagramKeysOf`: the file, the stage and step shown, the component picked.
  "lineDiagram.on",
  "lineDiagram.component",
  "phase.at.kind",
  "phase.at.stage",
  "phase.at.step",
  "results",
  "resultStep.status",
  // What the build is called with.
  "lineDiagram.plane",
  "lineDiagram.scale",
  "lineDiagram.flipSign",
  "lineDiagram.cmap",
  "theme",
  // `lineDiagramClimOf`: the colour range the diagram is drawn on.
  "lineDiagram.range",
  "lineDiagram.fixed",
  "lineDiagram.stepRange",
  "lineDiagram.scan",
  // `deformView`: whether the line positions are the deformed ones, and by which displacement.
  "deform.on",
  "deform.scale",
  "deform.ghost",
  "deform.measured",
  "variants",
  "visibility.colourBy",
  "contour",
  // The beams drawn.
  "mesh",
  "visibility.hidden",
  // `elementMaskOf`: the stages' elements (what a stage has not erected yet is not drawn).
  "stageElements",
  "decls",
  "definitions",
  "sequence",
  "ndm.ndm",
  // `resultsPairing`: what pairs the results with the model.
  "artifacts.model.status",
  "artifacts.model.zones.opensees.status",
  "artifacts.model.zones.opensees.version",
  "artifacts.results.status",
  "definitions.decls",
  "definitions.program",
  "lineage",
] as const;

/** What the line diagram's measure is made of, or null when nothing is wanted (no results step landed for the diagram shown). */
function contextOf(s: State, d: LineRangeDeps): Context | null {
  const ld = lineDiagramKeysOf(s);
  if (!s.lineDiagram.on || !ld || s.lineDiagram.component === null) return null;
  const at = s.phase.at;
  const data = d.step();
  if (at?.kind !== "results" || !data || data.stage !== at.stage || data.step !== at.step || s.resultStep?.status !== "ready") return null;
  const none = { disp: null, deformActive: false, visible: undefined, lineElement: null, viewDir: [0, 0, -1] as const, clim: null };
  if (data.lineDiagramError) return { ...none, key: `${ld.step}|error|${data.lineDiagramError}`, data, stage: at.stage, error: true };
  if (!data.lineDiagram || data.lineDiagram.component !== s.lineDiagram.component) return null;
  const dv = deformView(s);
  const disp = d.displacement();
  const deformActive = s.deform.on && (dv.state === "ready" || dv.state === "partial" || dv.state === "loading");
  const deformCtx = s.deform.on ? `def:${dv.state}:${s.deform.scale}:${disp?.key ?? "none"}` : "undef";
  const lineElement = s.mesh ? d.blobs.i32(s.mesh.lineElement) : null;
  const visible = s.mesh ? d.drawnLines(s, data.elementActive ?? null) : undefined;
  const visDigest = visibleLineDigest(visible, lineElement?.length);
  const viewDir = d.viewDir();
  const planeKey = s.lineDiagram.plane === "screen" ? `screen:${viewDir[0].toFixed(5)},${viewDir[1].toFixed(5)},${viewDir[2].toFixed(5)}` : s.lineDiagram.plane;
  const defsKey = `defs:${stateObjectDigest(s.decls, s.definitions, s.sequence)}`;
  const c = lineDiagramClimOf(s);
  const clim: readonly [number, number] | null = c.mode !== "step" && c.min !== null && c.max !== null ? [c.min, c.max] : null;
  const climKey = c.mode === "step" ? "step-auto" : clim ? `${clim[0]}|${clim[1]}` : "null|null";
  const look = `${s.lineDiagram.scale}|${s.lineDiagram.flipSign}|${s.lineDiagram.cmap}|${s.theme}`;
  const key = `${ld.step}|st:${at.stage}|t:${data.lineDiagram.time}|${planeKey}|${deformCtx}|${visDigest}|${defsKey}|${s.mesh?.linePositions.id ?? "nomesh"}|${climKey}|look:${look}`;
  return { key, data, stage: at.stage, error: false, disp, deformActive, visible, lineElement, viewDir, clim };
}

/** The range job over the step job's data and the displacement job's. */
export function lineRangeJob(store: { get(): State }, deps: LineRangeDeps): JobSpec<LineRange> {
  // The context of the state last asked: `key` makes it, and `run` (called right after, for the same state) takes it instead of deriving the drawn set and the digests again.
  let last: { s: State; c: Context | null } | null = null;
  const contextFor = (s: State): Context | null => {
    if (last?.s !== s) last = { s, c: contextOf(s, deps) };
    return last.c;
  };
  return {
    name: "lineRange",
    // `contextOf`'s and `run`'s reads (probed in test/contract/lineRange.test.ts).
    reads: RANGE_READS,
    // The key names the step, the beams drawn and how they are drawn; only the file read again (a new `results`) is the same key on other data.
    invalidatedBy: ["results"],
    key: (s) => contextFor(s)?.key ?? null,
    run: (s, key) => {
      const c = contextFor(s);
      if (!c || c.key !== key) throw new Refusal("the step asked for is no longer the one shown");
      const ld = c.data.lineDiagram;
      if (c.error || !ld) return { min: null, max: null, notice: c.data.lineDiagramError ?? null };
      let r: { min: number; max: number } | null;
      let notice: string | null = null;
      let drawnBeams: LineDiagramBeamSummary[] = [];
      if (s.mesh && c.lineElement && s.results && resultsPairing(s).state === "paired") {
        const join = joinLadrunoElements(s.decls, resultsPairing(s), s.results.elementIndexSpace);
        if (!join.ok) return { min: null, max: null, notice: join.reason, drawnBeams };
        const dv = deformView(s);
        const basePos = deps.blobs.f32(s.mesh.linePositions);
        let drawnLinePositions = basePos;
        let deformApplied = false;
        const dispKey = dv.state === "ready" || dv.state === "partial" || dv.state === "loading" ? dv.keys.disp : null;
        if (c.deformActive && c.disp && c.disp.key === dispKey && c.disp.line.d.length === basePos.length) {
          drawnLinePositions = new Float32Array(basePos.length);
          const scale = s.deform.scale;
          const rawLine = c.disp.line.d;
          for (let i = 0; i < basePos.length; i++) drawnLinePositions[i] = basePos[i]! + scale * rawLine[i]!;
          // Zero-length segments stay zero-length, as the viewport draws them, so LineDiagramLayer passes buildLineDiagram3D the same positions and its call hits this build (#3315).
          deps.collapse(basePos, drawnLinePositions);
          deformApplied = true;
        }
        if (s.deform.on && !deformApplied) {
          const why = dv.state === "unavailable" || dv.state === "refused" ? ` (${dv.reason})` : "";
          return { min: null, max: null, notice: `Deformed line diagram hidden: displacement data is unavailable or does not match the drawn 1-D mesh${why}.`, drawnBeams };
        }
        const lineNodes = deps.blobs.get(s.mesh.vertexNodes.line) as Float64Array;
        const geom = buildLineDiagram3D({
          decls: s.decls,
          definitions: s.definitions,
          sequence: s.sequence,
          resultsStage: s.results.stages[c.stage] ?? null,
          stageIndex: c.stage,
          stepTime: ld.time,
          meshElements: s.mesh.elements,
          lineElement: c.lineElement,
          drawnLinePositions,
          baseLinePositions: basePos,
          lineNodes,
          visibleLineMap: c.visible,
          stepData: ld,
          join,
          ndm: s.ndm.ndm,
          charLength: 0.8 * s.mesh.radius,
          deformed: deformApplied,
          scale: s.lineDiagram.scale,
          flipSign: s.lineDiagram.flipSign,
          cmap: s.lineDiagram.cmap,
          plane: s.lineDiagram.plane,
          cameraViewDir: c.viewDir,
          clim: c.clim,
          theme: s.theme, // the layer's too (SceneInputs.theme), so its call hits this build
        });
        r = geom.beams.length > 0 ? finiteRangeOf(geom.beams.map((b) => b.values)) : null;
        notice = geom.notice;
        drawnBeams = summarizeDrawnBeams(geom, lineNodes);
      } else {
        r = finiteRange([ld.values], false);
        if (s.mesh && s.results) {
          const p = resultsPairing(s);
          if (p.state === "mismatch" || p.state === "unpairable") notice = p.reason;
        } else if (!s.mesh) {
          notice = "No model mesh is loaded to draw 1-D beam diagrams.";
        }
      }
      return { min: r?.min ?? null, max: r?.max ?? null, notice, drawnBeams };
    },
    // One try: a measure that threw is the step's failure, with its reason, until another key or the file read again.
    attempts: 1,
    what: "the line diagram's step range threw",
    // `lineDiagram.stepRange` is the job's status, for the context it was measured on.
    slot: (s) => {
      const r = s.lineDiagram.stepRange;
      return r ? { key: r.context ?? r.key, status: r.error === undefined ? "ready" : "failed", ...(r.error !== undefined ? { reason: r.error } : {}) } : null;
    },
    deliver: (key, o) => {
      const step = lineDiagramKeysOf(store.get())?.step;
      // A request for a step no longer shown never lands (the reducer would refuse it as well).
      if (step === undefined || !key.startsWith(`${step}|`)) return [];
      if (!o.ok) return [{ type: "lineDiagramStepRange", key: step, min: null, max: null, notice: `The line diagram's range could not be measured (${o.reason}).`, error: o.reason, context: key }];
      const v = o.value;
      return [{ type: "lineDiagramStepRange", key: step, min: v.min, max: v.max, notice: v.notice, ...(v.drawnBeams ? { drawnBeams: v.drawnBeams } : {}), context: key }];
    },
  };
}

/** The scan key wanted: the history range of the component shown, or null. */
function scanWanted(s: State): string | null {
  const ld = lineDiagramKeysOf(s);
  return s.lineDiagram.on && ld && s.lineDiagram.component !== null && s.lineDiagram.range === "history" ? ld.scan : null;
}

/** Ids for the scans main echoes: one source for every scan this window asks (the contour's and the line diagram's), so a progress report is never taken for the other's. */
export function scanIds(): () => number {
  let last = 0;
  return () => ++last;
}

/** The history scan job over the bridge. `nextId` is `scanIds()`'s; `progress` is main's progress reports for the scan running. */
export function lineScanJob(store: { get(): State; dispatch(e: Event): void }, bridge: Bridge, nextId: () => number): { spec: JobSpec<ScanRead>; progress(p: ScanProgress): void } {
  let active: Active | null = null;
  /** The scans that finished, by key, for the results info they were made on: the file read again forgets them. */
  const done = new WeakMap<ResultsInfo, Map<string, ScanRead>>();
  const totalOf = (s: State): number => s.results?.stages[(s.phase.at as { stage: number } | null)?.stage ?? -1]?.time.length ?? 0;
  const running = (key: string, doneSteps: number, total: number): Event => ({ type: "lineDiagramScan", scan: { key, status: "running", done: doneSteps, total, min: null, max: null, error: null } });

  /** Main's scan of the component's line stations. */
  async function mainScan(s: State, me: Active): Promise<ScanRead> {
    if (typeof bridge.scanResults !== "function") throw new Refusal("this build has no history scan");
    const at = s.phase.at as { stage: number };
    const st = s.results!.stages[at.stage]!;
    const component = s.lineDiagram.component!;
    // Past the listener, as the scan always started: a burst of picks in one tick asks main for the last one only.
    await undefined;
    if (me.cancelled) throw new Refusal("the history scan was stopped");
    me.started = true;
    const res = await bridge
      .scanResults({ path: s.results!.path, stage: st.id, components: [component], magnitude: false, scanId: me.id, source: "line" })
      .catch((err: unknown) => ({ ok: false as const, scanId: me.id, error: err instanceof Error ? err.message : String(err) }));
    if (me.cancelled) throw new Refusal("the history scan was stopped");
    if (res.scanId !== me.id) throw new Refusal(`main answered scan ${res.scanId} to scan ${me.id}`);
    if (res.ok) return { min: res.min, max: res.max, total: res.steps };
    if ("cancelled" in res && res.cancelled) throw new Refusal("the history scan was cancelled");
    throw new ScanRefusal(res.error, "changed" in res && res.changed === true);
  }

  const spec: JobSpec<ScanRead> = {
    name: "lineScan",
    // `scanWanted`'s and `run`'s reads (probed in test/contract/lineRange.test.ts).
    reads: ["lineDiagram.on", "lineDiagram.component", "lineDiagram.range", "phase.at.kind", "phase.at.stage", "phase.at.step", "results"],
    // The key names the file's stage and the component; only the file read again (a new `results`) is the same key on other data.
    invalidatedBy: ["results"],
    key: scanWanted,
    run: (s, key) => {
      if (scanWanted(s) !== key) throw new Refusal("the history asked for is no longer the one shown");
      const kept = done.get(s.results!)?.get(key);
      if (kept) return kept;
      const me: Active = { id: nextId(), key, cancelled: false, started: false };
      let go: Promise<ScanRead>;
      try {
        active = me;
        go = mainScan(s, me);
      } catch (err) {
        // A scan that cannot start fails, once for its key, as a scan that fails does; never rethrown.
        logThrown("the line diagram's history scan could not start", err);
        throw new Refusal(`the history scan could not start (${thrownText(err)})`);
      }
      const info = s.results!;
      return go.then(
        (v) => {
          if (active === me) active = null;
          if (!me.cancelled) {
            const by = done.get(info) ?? new Map<string, ScanRead>();
            by.set(key, v);
            done.set(info, by);
          }
          return v;
        },
        (err: unknown) => {
          if (active === me) active = null;
          throw err;
        },
      );
    },
    // One try: a scan that failed is the scan's `failed` status; the file indexed again or another key asks afresh.
    attempts: 1,
    what: "the line diagram's history scan threw",
    // `lineDiagram.scan` is the job's status, for the scan key (running is loading).
    slot: (s) => {
      const c = s.lineDiagram.scan;
      return c ? { key: c.key, status: c.status === "running" ? "loading" : c.status === "done" ? "ready" : "failed", ...(c.error !== null ? { reason: c.error } : {}) } : null;
    },
    begin: (key) => [running(key, 0, totalOf(store.get()))],
    deliver: (key, o) => {
      const s = store.get();
      if (o.ok) return [{ type: "lineDiagramScan", scan: { key, status: "done", done: o.value.total, total: o.value.total, min: o.value.min, max: o.value.max, error: null } }];
      const events: Event[] = [{ type: "lineDiagramScan", scan: { key, status: "failed", done: 0, total: totalOf(s), min: null, max: null, error: o.reason } }];
      // The file is not the one indexed (main checked): mark it changed, so it is re-indexed.
      if (o.cause instanceof ScanRefusal && o.cause.changed && s.results) events.push({ type: "fileChanged", path: s.results.path });
      return events;
    },
    // Nothing wanted any more (the range left, the diagram left): a scan running for it is no one's, and a finished one is another view's.
    clear: (s) => (s.lineDiagram.scan ? [{ type: "lineDiagramScan", scan: null }] : []),
    // Stop the scan, in main too; its late answer is dropped.
    abandon: (key) => {
      const run = active;
      if (!run || run.key !== key) return;
      run.cancelled = true;
      active = null;
      if (run.started && typeof bridge.cancelResultsScan === "function") void bridge.cancelResultsScan(run.id).catch(() => undefined);
    },
  };
  return {
    spec,
    progress: (p) => {
      const run = active;
      if (run && !run.cancelled && p.scanId === run.id) store.dispatch(running(run.key, p.done, p.total));
    },
  };
}
