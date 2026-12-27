// The contour's step range and its history scan, as two Jobs (ADR 0145 D5, S9d).
// What they replaced in effects.ts: `rangeFor` (the step data last measured) and
// `shownStep` (the step last looked at, which forgot it), `scanRun`/`scanSeq` (the
// scan running and its latest-wins id), `failScanStart`, `startScan`,
// `startDerivedScan` and five `queueMicrotask`s that landed their outcomes.
//
// Both report to the slot the legend and the caps already read, so the slot is the
// job's status (`jobs` never holds them):
// - `contour.stepRange` is `{ key, min, max, error }` for the step key it was measured
//   on (`error` set: the measure failed, with its reason, and no range);
// - `contour.scan` is `{ key, status: running | done | failed, done, total, min, max,
//   error }` for the scan key.
// What is measured is `contourMeasureOf` (selectors/contour.ts): the nodal or element
// field on screen, decided without reading the scan or the ranges they land in.
//
// The range is a function of the step's data (the step job's value, `step()`), so its
// key is wanted only once that data has landed for the step shown.
// The scan is main's (`scanResults`), or, for a derived scalar, this job's own loop over
// the steps; it is cancelled in main when its request stops being wanted (`abandon`), and
// the scans that finished for the file read now are kept by key (`done`), so a field
// picked and left and picked again is not scanned again.

import type { BlobStore } from "../state/blobs.ts";
import { finiteRange, finiteRangeOf, gaussCellValues, isNodeTopology } from "../state/contour.ts";
import { applyPlan, planFor, planRange, type ExtrapPlan } from "../state/extrapolation.ts";
import { contourMeasureOf } from "../state/selectors/contour.ts";
import type { Event, ResultsInfo, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { derivedBlocks, derivedReadOf, type DerivedRead, type StepData } from "./data.ts";
import { logThrown, Refusal, thrownText, type JobSpec } from "./job.ts";

/** A step's range: null ends when nothing finite is in it. */
export interface StepRange {
  min: number | null;
  max: number | null;
}

/** What the store's contour reads, shared by both jobs: everything `contourMeasureOf` reads (probed in test/contract/contourRange.test.ts). */
const MEASURE_READS = [
  // `contourViewOf`: the colour mode, the variants it yields to, the phase, the pick and its rows' join.
  "visibility.colourBy",
  "variants.difference",
  "variants.shown",
  "phase.at.kind",
  "phase.at.stage",
  "phase.at.step",
  "results",
  "contour.source",
  "contour.field",
  "contour.component",
  "contour.gauss",
  "contour.reads",
  "contour.join",
  // `resultsPairing`: what pairs the results with the model; the plane map a derived scalar names.
  "artifacts.model.status",
  "artifacts.model.zones.opensees.status",
  "artifacts.model.zones.opensees.version",
  "artifacts.results.status",
  "definitions.decls",
  "definitions.program",
  "lineage",
  "decls",
  "mesh.triElement.id",
  // A pinned reference: the step key names it (state/reference.ts).
  "reference",
] as const;

/** What the contour on screen is measured on (`contourMeasureOf`). */
type ContourMeasure = NonNullable<ReturnType<typeof contourMeasureOf>>;

/** The step range, measured on the data the step job holds (`step`); null when nothing is wanted. */
function rangeWanted(s: State, step: () => StepData | null): string | null {
  const m = contourMeasureOf(s);
  if (!m) return null;
  const at = s.phase.at;
  if (at?.kind !== "results" || s.resultStep?.status !== "ready") return null;
  const data = step();
  if (!data || data.stage !== at.stage || data.step !== at.step) return null;
  // V4c2a: an element field is measured on the step fetched with its component (a fetch without it is replaced).
  if (m.state === "element" && data.element !== m.component.key) return null;
  return m.keys.step;
}

/** The plan of a node-located topology's values (V4c2b: extrapolation overshoots the Gauss points, so the range is of what is drawn). */
function planOf(m: Extract<ContourMeasure, { state: "element" }>, s: State, blobs: BlobStore): ExtrapPlan | undefined {
  return isNodeTopology(m.topology) ? planFor({ joinKey: m.joinKey, topology: m.topology, fallback: m.fallback, groups: m.groups }, s, blobs) : undefined;
}

/** The range job over the step job's data (`step`). */
export function contourRangeJob(blobs: BlobStore, step: () => StepData | null): JobSpec<StepRange> {
  return {
    name: "contourRange",
    // `rangeWanted`'s and `run`'s reads (probed in test/contract/contourRange.test.ts).
    reads: [...MEASURE_READS, "resultStep.status", "blocks"],
    // The key names the field, the step and the file; only the file read again (a new `results`) is the same key on other data.
    invalidatedBy: ["results"],
    key: (s) => rangeWanted(s, step),
    run: (s, key) => {
      const m = contourMeasureOf(s);
      const data = step();
      if (!m || m.keys.step !== key || !data) throw new Refusal("the step asked for is no longer the one shown");
      const read = (id: string, name: string): Float64Array => {
        const vals = data.gauss[id];
        if (!(vals instanceof Float64Array)) throw new Error(`element contour: the step data has no ${name} for group ${id}`);
        return vals;
      };
      let r: { min: number; max: number } | null;
      if (m.state === "element" && isNodeTopology(m.topology)) {
        // V4c2b: a node-located topology is measured on the values it draws.
        r = planRange(
          applyPlan(
            planOf(m, s, blobs)!,
            m.groups.map((g) => read(g.id, m.component.key)),
          ),
        );
      } else if (m.state === "element") {
        r = finiteRangeOf(m.groups.map((g) => gaussCellValues(read(g.id, m.component.key), g.nElements, g.nGauss)));
      } else {
        const rows = m.component.datasets.map((d) => data.nodal[d]);
        r = rows.every((x): x is Float64Array => x instanceof Float64Array) ? finiteRange(rows, m.component.magnitude) : null;
      }
      return { min: r?.min ?? null, max: r?.max ?? null };
    },
    // One try: a measure that threw is the step's failure, with its reason, until another key or the file read again.
    attempts: 1,
    what: "the contour's step range threw",
    // `contour.stepRange` is the job's status, for the step key it was measured on.
    slot: (s) => {
      const r = s.contour.stepRange;
      return r ? { key: r.key, status: r.error === null ? "ready" : "failed", ...(r.error !== null ? { reason: r.error } : {}) } : null;
    },
    deliver: (key, o) => [{ type: "contourStepRange", key, min: o.ok ? o.value.min : null, max: o.ok ? o.value.max : null, error: o.ok ? null : o.reason }],
  };
}

/** A scan's range and the steps it read (the line diagram's too: effects/lineDiagram.ts). */
export interface ScanRead {
  min: number | null;
  max: number | null;
  total: number;
}

/** A refusal of the scan; `changed` when main saw the file differ from the one indexed (it is then indexed again). */
export class ScanRefusal extends Refusal {
  readonly changed: boolean;
  constructor(message: string, changed = false) {
    super(message);
    this.changed = changed;
  }
}

/** A running scan: its id (main echoes it), its key, and whether it was told to stop. */
export interface Active {
  id: number;
  key: string;
  cancelled: boolean;
  /** main was asked (or the first step read): before that there is nothing to cancel there */
  started: boolean;
}

export type ScanProgress = Parameters<NonNullable<Bridge["onScanProgress"]>>[0] extends (p: infer P) => void ? P : never;

/** The scan key wanted: the history range of the field measured, or null. */
function scanWanted(s: State): string | null {
  // With a reference pinned the colours span the step (`rangeShownOf`): no history is scanned.
  return s.contour.range === "history" && s.reference === null ? (contourMeasureOf(s)?.keys.scan ?? null) : null;
}

/**
 * The history scan job over the bridge. `nextId` hands out the scan ids main echoes (shared with the line diagram's scan, so
 * a progress report is never taken for the other's); `progress` is main's progress reports for the scan running.
 */
export function contourScanJob(store: { get(): State; dispatch(e: Event): void }, blobs: BlobStore, bridge: Bridge, nextId: () => number): { spec: JobSpec<ScanRead>; progress(p: ScanProgress): void } {
  let active: Active | null = null;
  /** The scans that finished, by key, for the results info they were made on: the file read again forgets them. */
  const done = new WeakMap<ResultsInfo, Map<string, ScanRead>>();
  const stageOf = (s: State) => s.results?.stages[(s.phase.at as { stage: number } | null)?.stage ?? -1];
  const totalOf = (s: State): number => stageOf(s)?.time.length ?? 0;
  const running = (key: string, doneSteps: number, total: number): Event => ({ type: "contourScan", scan: { key, status: "running", done: doneSteps, total, min: null, max: null, error: null } });

  /** Every step's tensor through the step reader, the scalar computed here and measured on what is drawn (VA6d). */
  async function derivedScan(s: State, me: Active, d: DerivedRead, m: Extract<ContourMeasure, { state: "element" }>, plan: ExtrapPlan | undefined): Promise<ScanRead> {
    const info = s.results!;
    const st = stageOf(s)!;
    const total = st.time.length;
    if (typeof bridge.readResultsStep !== "function") throw new Refusal("this build has no results reader");
    // Past the listener, as the scan always started: a burst of picks in one tick asks main for the last one only.
    await undefined;
    if (me.cancelled) throw new Refusal("the history scan was stopped");
    me.started = true;
    let lo = Infinity;
    let hi = -Infinity;
    let lastProgress = performance.now();
    for (let k = 0; k < total; k++) {
      const res = await bridge
        .readResultsStep({ path: info.path, stage: st.id, step: k, seq: -me.id, tensor: d.components })
        .catch((err: unknown) => ({ ok: false as const, seq: -me.id, error: err instanceof Error ? err.message : String(err) }));
      if (me.cancelled) throw new Refusal("the history scan was stopped");
    me.started = true;
      if (!res.ok) throw new ScanRefusal(res.error, "changed" in res && res.changed === true);
      let r: { min: number; max: number } | null;
      try {
        const blocks = derivedBlocks(d, res.tensor ?? {});
        const ordered = m.groups.map((g) => {
          const b = blocks[g.id];
          if (!b) throw new Error(`${d.name}: no values for group ${g.id}`);
          return b;
        });
        r = plan ? planRange(applyPlan(plan, ordered)) : finiteRangeOf(ordered.map((b, i) => gaussCellValues(b, m.groups[i]!.nElements, m.groups[i]!.nGauss)));
      } catch (err) {
        throw new Refusal(err instanceof Error ? err.message : String(err));
      }
      if (r && r.min < lo) lo = r.min;
      if (r && r.max > hi) hi = r.max;
      const now = performance.now();
      if (k + 1 < total && now - lastProgress >= 100) {
        lastProgress = now;
        store.dispatch(running(me.key, k + 1, total));
      }
    }
    const finite = lo <= hi;
    return { min: finite ? lo : null, max: finite ? hi : null, total };
  }

  /** Main's scan of the stored components (V4c2b: a node-located topology carries the plan, so main measures the values drawn). */
  async function mainScan(s: State, me: Active, m: ContourMeasure, plan: ExtrapPlan | undefined): Promise<ScanRead> {
    if (typeof bridge.scanResults !== "function") throw new Refusal("this build has no history scan");
    // Past the listener, as the scan always started: a burst of picks in one tick asks main for the last one only.
    await undefined;
    if (me.cancelled) throw new Refusal("the history scan was stopped");
    me.started = true;
    const st = stageOf(s)!;
    const res = await bridge
      .scanResults({ path: s.results!.path, stage: st.id, components: m.component.datasets, magnitude: m.component.magnitude, scanId: me.id, ...(m.state === "element" ? { source: "element" as const } : {}), ...(plan ? { plan } : {}) })
      .catch((err: unknown) => ({ ok: false as const, scanId: me.id, error: err instanceof Error ? err.message : String(err) }));
    if (me.cancelled) throw new Refusal("the history scan was stopped");
    me.started = true;
    if (res.scanId !== me.id) throw new Refusal(`main answered scan ${res.scanId} to scan ${me.id}`);
    if (res.ok) return { min: res.min, max: res.max, total: res.steps };
    if ("cancelled" in res && res.cancelled) throw new Refusal("the history scan was cancelled");
    throw new ScanRefusal(res.error, "changed" in res && res.changed === true);
  }

  const spec: JobSpec<ScanRead> = {
    name: "contourScan",
    // `scanWanted`'s and `run`'s reads (probed in test/contract/contourRange.test.ts).
    reads: [...MEASURE_READS, "contour.range", "blocks"],
    // The key names the field and the file's stage; only the file read again (a new `results`) is the same key on other data.
    invalidatedBy: ["results"],
    key: scanWanted,
    run: (s, key) => {
      const m = contourMeasureOf(s);
      if (!m || m.keys.scan !== key) throw new Refusal("the history asked for is no longer the one shown");
      const kept = done.get(s.results!)?.get(key);
      if (kept) return kept;
      let go: Promise<ScanRead>;
      const me: Active = { id: nextId(), key, cancelled: false, started: false };
      try {
        // VA6d: main's scan reads stored components only, so a derived scalar's history is scanned here, step by step.
        const derived = m.state === "element" ? derivedReadOf(m.component, stageOf(s)!, s, blobs) : null;
        const plan = m.state === "element" ? planOf(m, s, blobs) : undefined;
        active = me;
        go = derived !== null && m.state === "element" ? derivedScan(s, me, derived, m, plan) : mainScan(s, me, m, plan);
      } catch (err) {
        // VR5-j4 (#3329): a scan that cannot start fails, once for its key, as a scan that fails does; never rethrown.
        logThrown("the contour's history scan could not start", err);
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
    what: "the contour's history scan threw",
    // `contour.scan` is the job's status, for the scan key (running is loading).
    slot: (s) => {
      const c = s.contour.scan;
      return c ? { key: c.key, status: c.status === "running" ? "loading" : c.status === "done" ? "ready" : "failed", ...(c.error !== null ? { reason: c.error } : {}) } : null;
    },
    begin: (key) => [running(key, 0, totalOf(store.get()))],
    deliver: (key, o) => {
      const s = store.get();
      if (o.ok) return [{ type: "contourScan", scan: { key, status: "done", done: o.value.total, total: o.value.total, min: o.value.min, max: o.value.max, error: null } }];
      const events: Event[] = [{ type: "contourScan", scan: { key, status: "failed", done: 0, total: totalOf(s), min: null, max: null, error: o.reason } }];
      // The file is not the one indexed (main checked): mark it changed, so it is re-indexed.
      if (o.cause instanceof ScanRefusal && o.cause.changed && s.results) events.push({ type: "fileChanged", path: s.results.path });
      return events;
    },
    // Nothing wanted any more (the range left, the contour left): a scan running for it is no one's, and a finished one is another view's.
    clear: (s) => (s.contour.scan ? [{ type: "contourScan", scan: null }] : []),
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
