// The loader process (ADR 0137 D2, #3058): the HDF5 reads that take seconds on a large model,
// run outside the main process, so the thread that owns the windows keeps answering while a
// file opens or a history scans. Main starts it with Electron's `utilityProcess.fork`
// (dist/loader.mjs, ./fork.ts) and talks to it through ./client.ts. The door tests fork it as a
// plain Node child instead (test/main/electronStub.ts), so it imports no Electron and speaks
// over either port.
//
// It reads only the paths main sends. Main has already checked each one against the window's
// set, the compare slot or the user's gesture; the loader checks nothing of that.
//
// It holds the two results hosts main used to hold (./results.ts `ResultsHost`): the window
// set's and the compare set's, each with its open file, index, idle close and running scans.
// Requests are not queued: a scan yields between chunks, and a step read or a cancel that
// arrives meanwhile is served then, as it was in main.
//
// VR3-c (#3188): it also makes the `.user.h5` reads, the /meta/lineage read and the measure
// harness's reads main made itself, so main opens no HDF5 file to read it (its two writers,
// main/combinations.ts and main/workspace.ts, still write in main). Before a combination save
// replaces the `.user.h5`, main asks `release` to close every handle this process holds on it.

import { statSync } from "node:fs";
import * as h5wasm from "h5wasm/node";
import { closeHandlesOn, openH5, type H5Openable } from "../../reader/h5open.ts";
import { LadrunoFile, openLadruno } from "../../reader/ladruno.ts";
import { openModel } from "../../reader/node.ts";
import { openResults, type ResultsFile, type ResultsH5 } from "../../reader/results.ts";
import { readUserFile, readUserResultColumn, readUserSet, type UserH5 } from "../../reader/userFile.ts";
import { readCaseValues } from "../../reader/userSpectra.ts";
import { DISPLACEMENT, readRowStage } from "../modes/readRow.ts";
import { listDir, samePath } from "../pairing.ts";
import { readParticleSet, ResultsHost } from "../results.ts";
import { openCellCount, openGeometry, openLineage, openProvenance, openStageElements } from "./zones.ts";
import type {
  LoaderMessage,
  LoaderOp,
  LoaderOpArgs,
  LoaderOpRequest,
  LoaderOps,
  LoaderRequest,
  MeasureMpco,
  MeasureReadRow,
  MeasureResults,
  ResultsCall,
  ResultsCalls,
  ResultsHostName,
  ResultsRequest,
} from "./protocol.ts";

interface Port {
  post(m: LoaderMessage): void;
  listen(fn: (m: unknown) => void): void;
}

/** Electron's `process.parentPort` in a utility process; Node's IPC channel in a forked child. */
function parentPort(): Port {
  const pp = (process as { parentPort?: { postMessage(m: unknown): void; on(e: "message", fn: (e: { data: unknown }) => void): void } }).parentPort;
  if (pp) return { post: (m) => pp.postMessage(m), listen: (fn) => pp.on("message", (e) => fn(e.data)) };
  const send = process.send?.bind(process);
  if (send) return { post: (m) => void send(m), listen: (fn) => void process.on("message", fn) };
  throw new Error("the loader runs only as an Electron utility process or a forked Node child");
}

const h5 = h5wasm as unknown as ResultsH5;
const userH5 = h5wasm as unknown as UserH5;
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
/**
 * A refusal that names the file it read. Some reader errors do not (h5wasm's own, for a file that
 * is not HDF5: "error - name not defined!"); those get the path in front. One that already names it
 * ("no such file: <path>") is the answer main gave before, unchanged.
 */
const naming = (path: string, why: string) => (why.includes(path) ? why : `${path}: ${why}`);

/**
 * Each op, by name: the mapped type makes it name every op of protocol.ts `LoaderOps` with that
 * op's arguments, and `whyNotRequest` reads its keys. A read that throws is an `ok: false` reply
 * with the reader's message (below); a read whose answer has its own `ok: false` shape returns it.
 */
const reads: { [K in LoaderOp]: (path: string, ...args: LoaderOpArgs[K]) => Promise<LoaderOps[K]> } = {
  model: async (path) => {
    const model = await openModel(path);
    // /provenance rides with the model; a refused or broken zone does not stop the model from loading.
    return { model, provenance: await openProvenance(path), lineage: await openLineage(path), stageElements: await openStageElements(path, model.sequence) };
  },
  modelCounts: async (path) => {
    const model = await openModel(path);
    return { nodes: model.nodeIds.length, elements: model.blocks.reduce((n, b) => n + b.ids.length, 0) };
  },
  cells: openCellCount,
  geometry: openGeometry,
  provenance: openProvenance,
  particleSet: (path) => readParticleSet(h5, h5wasm.ready, path),
  // VR3-c: the `.user.h5` reads main made itself (main.ts `user:*` and `compare:user*` doors).
  userSet: async (path, model, results) => {
    await h5wasm.ready;
    const read = readUserSet(userH5, path, model, results, listDir);
    return read.ok ? read : { ok: false, error: naming(path, read.error) };
  },
  userResult: async (path, model, results, name, component) => {
    await h5wasm.ready;
    const read = readUserResultColumn(userH5, path, model, results, listDir, name, component);
    // A `stale` entry's A6 reason is about the entry, not the file: unchanged.
    return read.ok || read.reason === "stale" ? read : { ...read, detail: naming(path, read.detail) };
  },
  userCase: async (path, name, target, label) => {
    await h5wasm.ready;
    try {
      return readCaseValues(userH5, path, readUserFile(userH5, path, null).spectra, name, target, label);
    } catch (err) {
      return { ok: false, reason: "refused", detail: `${path}: ${message(err)}` };
    }
  },
  lineage: openLineage,
  // Every handle reader/h5open.ts opened on the path in this process, as main's own release closes its own.
  release: async (path) => closeHandlesOn(path),
  measureReadRow: async (path, kind) => {
    await h5wasm.ready;
    return measureReadRow(path, kind === "ladruno" ? openLadruno : openResults);
  },
  measureMpco: async (path, dataset) => {
    await h5wasm.ready;
    return measureMpco(path, dataset);
  },
  measureResults: async (path) => {
    await h5wasm.ready;
    return measureResults(path);
  },
  measureStep: async (path, kind, step) => {
    const m = measuring;
    if (m === null || !samePath(m.path, path)) throw new Error(`measure: ${path} is not the file measureResults holds open`);
    const [values, readMs] = kind === "gauss" ? timed(() => [m.rf.readGaussStep(m.stage, m.group, m.component, step)]) : timed(() => m.rf.readNodalStep(m.stage, m.vec, step));
    return { values, readMs };
  },
  measureClose: async (path) => {
    const m = measuring;
    if (m === null || !samePath(m.path, path)) return false;
    measuring = null;
    m.rf.close();
    return true;
  },
};

// ---------------------------------------------------------------------------
// VR3-c: the measure harness's reads (main/modes/measure.ts prints and writes them). They were
// timed in main; they are timed here now, so each `...Ms` is the read in the loader process.

const WARM_REPEATS = 21;

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[Math.floor((s.length - 1) / 2)]! : NaN;
};
const timed = <T>(f: () => T): [T, number] => {
  const t = performance.now();
  const v = f();
  return [v, performance.now() - t];
};

/** The results.h5 `measureResults` opened, held for the scrub's `measureStep` until `measureClose`. */
let measuring: { path: string; rf: ResultsFile; stage: string; group: string; component: string; vec: string[] } | null = null;

/** The index (open to a full index) and the middle step of the displacement components, cold then warm. */
function measureReadRow(path: string, open: (h5: ResultsH5, path: string) => ResultsFile | LadrunoFile): MeasureReadRow | { skip: string } {
  const sizeBytes = statSync(path).size;
  const [rf, indexMs] = timed(() => open(h5, path));
  let row: Omit<MeasureReadRow, "layout">;
  let dataset: string;
  try {
    const pick = readRowStage(path, rf.index.stages);
    if ("skip" in pick) return pick;
    const s = pick.stage;
    const nodes = s.nodes!;
    const comps = nodes.components.filter((c) => DISPLACEMENT.test(c));
    const mid = Math.floor(s.nSteps / 2);
    const [, stepColdMs] = timed(() => rf.readNodalStep(s.id, comps, mid));
    const warm = Array.from({ length: WARM_REPEATS }, () => timed(() => rf.readNodalStep(s.id, comps, mid))[1]);
    // The .ladruno keeps one (T, N, C) DATA per response; the native file one (T, N) dataset per component.
    dataset = rf instanceof LadrunoFile ? `${nodes.path}/DISPLACEMENT/DATA` : `${nodes.path}/${comps[0]!}`;
    row = { file: path, sizeBytes, stage: s.name, steps: s.nSteps, nodes: nodes.ids.length, components: comps, indexMs, stepColdMs, stepWarmMs: median(warm) };
  } finally {
    rf.close();
  }
  return { ...row, layout: layoutOf(path, dataset) };
}

/** `chunks [a, b, c], deflate` or `contiguous`, of one dataset (read after the timed handle is closed). */
function layoutOf(path: string, dataset: string): string {
  const f = openH5(h5wasm as unknown as H5Openable<h5wasm.File>, path);
  try {
    if (Number(f.file_id) < 0) throw new Error(`HDF5 could not open ${path}`);
    const ds = f.get(dataset);
    if (!(ds instanceof h5wasm.Dataset)) throw new Error(`${path}: ${dataset} is not a dataset`);
    const chunks = ds.metadata.chunks;
    const filters = ds.filters.map((x) => x.name || `filter ${x.id}`);
    return [chunks ? `chunks [${chunks.join(", ")}]` : "contiguous", ...filters].join(", ");
  } finally {
    f.close();
  }
}

function measureMpco(path: string, dataset: string): MeasureMpco {
  const size = statSync(path).size;
  let f: h5wasm.File | null = null;
  const t = performance.now();
  try {
    f = openH5(h5wasm as unknown as H5Openable<h5wasm.File>, path);
    // h5wasm returns a negative id instead of throwing when HDF5 refuses the file.
    if (Number(f.file_id) < 0) throw new Error("HDF5 could not open the file (truncated, or not HDF5)");
  } catch (err) {
    return { kind: "mpco", file: path, sizeBytes: size, openMs: performance.now() - t, openError: message(err) };
  }
  const openMs = performance.now() - t;
  try {
    const ds = f.get(dataset);
    if (!(ds instanceof h5wasm.Dataset)) throw new Error(`${dataset} is not a dataset in ${path}`);
    const [v, readMs] = timed(() => ds.value as ArrayBufferView);
    return { kind: "mpco", file: path, sizeBytes: size, openMs, dataset, shape: ds.shape, readMs, bytes: v.byteLength };
  } finally {
    f.close();
  }
}

/** Open `path`, time the reads of its first stage, and hold it open for the scrub (`measureStep`). */
function measureResults(path: string): MeasureResults {
  if (measuring !== null) {
    measuring.rf.close();
    measuring = null;
  }
  const sizeBytes = statSync(path).size;
  const [rf, openMs] = timed(() => openResults(h5, path));
  try {
    const s = rf.index.stages[0];
    if (!s?.nodes || s.gauss.length === 0) throw new Error(`${path}: the measurement needs a stage with nodal results and a gauss group`);
    const nodes = s.nodes;
    const vec = ["displacement_x", "displacement_y", "displacement_z"].filter((c) => nodes.components.includes(c));
    const g = s.gauss[0]!;
    const comp = g.components[0]!;
    const T = s.nSteps;
    const mid = Math.floor(T / 2);
    // Cold: the first read of this step in this process. Warm: the same read again (median of 21).
    const [, nodalColdMs] = timed(() => rf.readNodalStep(s.id, vec, mid));
    const nodalWarm = Array.from({ length: WARM_REPEATS }, () => timed(() => rf.readNodalStep(s.id, vec, mid))[1]);
    const [, elemColdMs] = timed(() => rf.readGaussStep(s.id, g.id, comp, mid));
    const elemWarm = Array.from({ length: WARM_REPEATS }, () => timed(() => rf.readGaussStep(s.id, g.id, comp, mid))[1]);
    const node = nodes.ids[Math.floor(nodes.ids.length / 2)]!;
    const [hist, historyColdMs] = timed(() => rf.readNodeHistory(s.id, vec[0]!, node));
    const historyWarm = Array.from({ length: WARM_REPEATS }, () => timed(() => rf.readNodeHistory(s.id, vec[0]!, node))[1]);
    const nodalEager = nodes.components.length * T * nodes.ids.length * 8;
    const gaussEager = s.gauss.reduce((a, x) => a + x.components.length * T * x.nElements * x.nGauss * 8, 0);
    measuring = { path, rf, stage: s.id, group: g.id, component: comp, vec };
    return {
      file: path,
      sizeBytes,
      openMs,
      nodes: nodes.ids.length,
      elements: s.gauss.reduce((a, x) => a + x.nElements, 0),
      steps: T,
      mid,
      fields: { nodal: [...nodes.components], gauss: s.gauss.map((x) => ({ group: x.id, nGauss: x.nGauss, components: [...x.components] })) },
      sourceType: rf.index.sourceType,
      nodalStep: { components: vec, coldMs: nodalColdMs, warmMs: median(nodalWarm) },
      elementStep: { component: `${g.id}/${comp}`, values: g.nElements * g.nGauss, coldMs: elemColdMs, warmMs: median(elemWarm) },
      nodeHistory: { node, values: hist.length, coldMs: historyColdMs, warmMs: median(historyWarm) },
      eagerBytes: { nodal: nodalEager, gauss: gaussEager, total: nodalEager + gaussEager },
    };
  } catch (err) {
    rf.close();
    throw err;
  }
}

const hosts: Record<ResultsHostName, ResultsHost> = {
  window: new ResultsHost(h5, h5wasm.ready),
  compare: new ResultsHost(h5, h5wasm.ready),
};

const port = parentPort();

/**
 * Each results call, on a host. The one list of calls: the mapped type makes it name every call of
 * protocol.ts `ResultsCalls` with that call's arguments, and `isRequest` reads its keys. The
 * arguments are main's, already checked there (main.ts validates every request's shape).
 */
const CALLS: { [K in ResultsCall]: (h: ResultsHost, host: ResultsHostName, ...args: ResultsCalls[K]["args"]) => ResultsCalls[K]["answer"] | Promise<ResultsCalls[K]["answer"]> } = {
  open: (h, _host, path) => h.open(path),
  readStep: (h, _host, req) => h.readStep(req),
  readHingeHistory: (h, _host, req) => h.readHingeHistory(req),
  readNodeHistory: (h, _host, req) => h.readNodeHistory(req),
  stepRange: (h, _host, req) => h.stepRange(req),
  stepCounts: (h) => h.stepCounts(),
  scan: (h, host, req, opts) => h.scan(req, (progress) => port.post({ event: "scanProgress", host, progress }), opts),
  cancelScan: (h, _host, scanId) => h.cancelScan(scanId),
  particleIndex: (h, _host, path) => h.particleIndex(path),
  readParticleOutput: (h, _host, req) => h.readParticleOutput(req),
  readParticlePick: (h, _host, req) => h.readParticlePick(req),
  readParticleHistory: (h, _host, req) => h.readParticleHistory(req),
  readParticleSeries: (h, _host, req) => h.readParticleSeries(req),
  aemIndex: (h, _host, path) => h.aemIndex(path),
  readAemModel: (h, _host, req) => h.readAemModel(req),
  readAemOutput: (h, _host, req) => h.readAemOutput(req),
  close: (h) => h.close(),
};

function call<K extends ResultsCall>(r: ResultsRequest<K>): ResultsCalls[K]["answer"] | Promise<ResultsCalls[K]["answer"]> {
  const run: (h: ResultsHost, host: ResultsHostName, ...args: ResultsCalls[K]["args"]) => ResultsCalls[K]["answer"] | Promise<ResultsCalls[K]["answer"]> = CALLS[r.call];
  return run(hosts[r.host], r.host, ...r.args);
}

function read<K extends LoaderOp>(r: LoaderOpRequest<K>): Promise<LoaderOps[K]> {
  const run: (path: string, ...args: LoaderOpArgs[K]) => Promise<LoaderOps[K]> = reads[r.op];
  return run(r.path, ...r.args);
}

/** Why `m` is not a request this loader serves, or null when it is one. */
export function whyNotRequest(m: unknown): string | null {
  const r = m as Record<string, unknown> | null;
  if (r === null || typeof r !== "object" || typeof r["id"] !== "number") return "not a request";
  if (r["op"] === "results") {
    if (r["host"] !== "window" && r["host"] !== "compare") return `no results host ${JSON.stringify(r["host"])}`;
    if (typeof r["call"] !== "string" || !Object.hasOwn(CALLS, r["call"])) return `the loader has no results call ${JSON.stringify(r["call"])}`;
    return Array.isArray(r["args"]) ? null : "a results call takes an args array";
  }
  if (typeof r["op"] !== "string" || !Object.hasOwn(reads, r["op"])) return `the loader has no op ${JSON.stringify(r["op"])}`;
  if (typeof r["path"] !== "string") return `op ${r["op"]} takes a path`;
  return Array.isArray(r["args"]) ? null : `op ${r["op"]} takes an args array`;
}

// h5wasm compiles its module on start, before the first request arrives (main starts the loader with its window).
void h5wasm.ready;
port.listen((m) => {
  const why = whyNotRequest(m);
  if (why !== null) {
    // Answer anything with an id, so main's promise settles with why; a message with no id has nothing to answer.
    const id = (m as { id?: unknown } | null)?.id;
    if (typeof id === "number") port.post({ id, ok: false, error: `loader: ${why}` });
    return;
  }
  const req = m as LoaderRequest;
  void (async () => {
    try {
      const value = req.op === "results" ? await call(req) : await read(req);
      port.post({ id: req.id, ok: true, value });
    } catch (err) {
      port.post({ id: req.id, ok: false, error: message(err) });
    }
  })();
});
