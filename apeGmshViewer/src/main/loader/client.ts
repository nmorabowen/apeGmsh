// Main's side of the loader process (ADR 0137 D2, #3058; the process is ./process.ts).
//
// The process starts with the window (`warm`) or on the first read, and is kept for the next.
// A process that exits fails every read it had not answered, with the exit code, and the next
// read starts a new one, so a crash in a reader costs the reads in flight, never the app. The
// results files the loader had open are opened again in the new process before any other read
// of them, so a step read after a crash finds its file indexed as before.
//
// No Electron import: main hands in how to start the process (./fork.ts), and the tests hand
// in a Node fork or a stand-in.

import type {
  HingeHistoryAnswer,
  HingeHistoryRequest,
  NodeHistoryAnswer,
  NodeHistoryRequest,
  StepRangeAnswer,
  StepRangeRequest,
  ParticleIndexAnswer,
  ParticleOutputAnswer,
  ParticleOutputRequest,
  ResultsOpenAnswer,
  ScanAnswer,
  ScanProgress,
  ScanRequest,
  StepAnswer,
  StepRequest,
} from "../results.ts";
import type { SpectrumTarget } from "../../reader/userSpectra.ts";
import type {
  LoaderMessage,
  LoaderOpAsk,
  LoaderOps,
  LoaderReply,
  LoaderRequest,
  LoaderValue,
  ResultsAsk,
  ResultsCalls,
  ResultsHostName,
  ScanOptions,
} from "./protocol.ts";

/** What the loader needs of a started process: Electron's `UtilityProcess`, or a test's stand-in. */
export interface LoaderChild {
  postMessage(m: LoaderRequest): void;
  onMessage(fn: (m: LoaderMessage) => void): void;
  onExit(fn: (code: number) => void): void;
}

/**
 * A results host in the loader, as main's doors call it: `ResultsHost`'s calls, each answered
 * asynchronously. Every answer is an answer: a stopped loader is `ok: false` with why, as a
 * reader error is, so a door never rejects.
 */
export interface RemoteResults {
  open(path: string): Promise<ResultsOpenAnswer>;
  readStep(req: StepRequest): Promise<StepAnswer>;
  readHingeHistory(req: HingeHistoryRequest): Promise<HingeHistoryAnswer>;
  readNodeHistory(req: NodeHistoryRequest): Promise<NodeHistoryAnswer>;
  stepRange(req: StepRangeRequest): Promise<StepRangeAnswer>;
  stepCounts(): Promise<{ hits: number; reads: number } | null>;
  scan(req: ScanRequest, progress: (p: ScanProgress) => void, opts?: ScanOptions): Promise<ScanAnswer>;
  cancelScan(scanId: number): void;
  particleIndex(path: string): Promise<ParticleIndexAnswer>;
  readParticleOutput(req: ParticleOutputRequest): Promise<ParticleOutputAnswer>;
  close(): void;
}

interface Pending {
  child: LoaderChild;
  /** Settle the read with its reply: the value of the read's op, or the reader's message. */
  settle(m: LoaderReply): void;
  /** Fail the read: its process stopped. */
  fail(err: Error): void;
}

const stopped = (code: number) => `the loader process stopped (exit code ${code}) before it finished reading`;
const why = (err: unknown) => (err instanceof Error ? err.message : String(err));

export class Loader {
  private child: LoaderChild | null = null;
  private next = 1;
  private readonly pending = new Map<number, Pending>();
  private readonly spawn: () => LoaderChild;
  /** The results file each host has open, so a new process opens it again (none after `close`). */
  private readonly opened = new Map<ResultsHostName, string>();
  /** The re-opens a new process runs before any other results read reaches it. */
  private replay: { child: LoaderChild; done: Promise<unknown> } | null = null;
  /** The progress listener of each running scan, by host and scan id. */
  private readonly progress = new Map<string, (p: ScanProgress) => void>();

  constructor(spawn: () => LoaderChild) {
    this.spawn = spawn;
  }

  /** The model and its zones. Rejects with the reader's message when the model cannot be read. */
  model(path: string): Promise<LoaderOps["model"]> {
    return this.call({ op: "model", path, args: [] });
  }

  /** The model's node and element counts. Rejects with the reader's message. */
  modelCounts(path: string): Promise<LoaderOps["modelCounts"]> {
    return this.call({ op: "modelCounts", path, args: [] });
  }

  /** The model's cell count, read from dataset shapes only. Rejects with the reader's message. */
  cells(path: string): Promise<number> {
    return this.call({ op: "cells", path, args: [] });
  }

  /** A /geometry sibling. A stopped loader is an `ok: false` answer, as a reader error is. */
  geometry(path: string): Promise<LoaderOps["geometry"]> {
    return this.call({ op: "geometry", path, args: [] }).catch((err: Error) => ({ ok: false as const, error: err.message }));
  }

  /** A model's /provenance. A stopped loader is an `ok: false` answer, as a reader error is. */
  provenance(path: string): Promise<LoaderOps["provenance"]> {
    return this.call({ op: "provenance", path, args: [] }).catch((err: Error) => ({ ok: false as const, error: err.message }));
  }

  /** A `<stem>.particles.h5`. A stopped loader is an `ok: false` answer, as a reader error is. */
  particleSet(path: string): Promise<LoaderOps["particleSet"]> {
    return this.call({ op: "particleSet", path, args: [] }).catch((err: Error) => ({ ok: false as const, error: err.message }));
  }

  /** VR3-c: a `.user.h5` index and its staleness. A stopped loader is an `ok: false` answer, as a reader error is. */
  userSet(path: string, model: string | null, results: string | null): Promise<LoaderOps["userSet"]> {
    return this.call({ op: "userSet", path, args: [model, results] }).catch((err: Error) => ({ ok: false as const, error: `${path}: ${err.message}` }));
  }

  /** VR3-c: one user result's column. A stopped loader is a `refused` answer naming the file, as a reader error is. */
  userResult(path: string, model: string | null, results: string | null, name: string, component: string): Promise<LoaderOps["userResult"]> {
    return this.call({ op: "userResult", path, args: [model, results, name, component] }).catch((err: Error) => ({ ok: false as const, reason: "refused" as const, detail: `${path}: ${err.message}` }));
  }

  /** VR3-c: one `/spectra` case's values. A stopped loader is a `refused` answer naming the file, as a reader error is. */
  userCase(path: string, name: string, target: SpectrumTarget, label: string): Promise<LoaderOps["userCase"]> {
    return this.call({ op: "userCase", path, args: [name, target, label] }).catch((err: Error) => ({ ok: false as const, reason: "refused" as const, detail: `${path}: ${err.message}` }));
  }

  /** VR3-c: a model's /meta/lineage. A stopped loader is an `ok: false` answer, as a reader error is. */
  lineage(path: string): Promise<LoaderOps["lineage"]> {
    return this.call({ op: "lineage", path, args: [] }).catch((err: Error) => ({ ok: false as const, error: err.message }));
  }

  /**
   * VR3-c: close the loader's handles on `path`, before a writer replaces the file; how many it
   * closed. No process running holds nothing, so none is started for this. Any failure rejects,
   * so the writer refuses rather than replace a file the loader may still hold.
   */
  release(path: string): Promise<number> {
    if (this.child === null) return Promise.resolve(0);
    return this.call({ op: "release", path, args: [] });
  }

  /** VR3-c: the measure harness's read row of one results file. Rejects with the reader's message. */
  measureReadRow(path: string, kind: "ladruno" | "native"): Promise<LoaderOps["measureReadRow"]> {
    return this.call({ op: "measureReadRow", path, args: [kind] });
  }

  /** VR3-c: `--mode=measure-results` on an `.mpco`. Rejects with the reader's message. */
  measureMpco(path: string, dataset: string): Promise<LoaderOps["measureMpco"]> {
    return this.call({ op: "measureMpco", path, args: [dataset] });
  }

  /** VR3-c: `--mode=measure-results` on a results.h5; the loader holds it open until `measureClose`. Rejects with the reader's message. */
  measureResults(path: string): Promise<LoaderOps["measureResults"]> {
    return this.call({ op: "measureResults", path, args: [] });
  }

  /** VR3-c: one step of the file `measureResults` holds open. Rejects with the reader's message. */
  measureStep(path: string, kind: "nodal" | "gauss", step: number): Promise<LoaderOps["measureStep"]> {
    return this.call({ op: "measureStep", path, args: [kind, step] });
  }

  /** VR3-c: close the file `measureResults` holds open. A stopped loader held nothing: `false`. */
  measureClose(path: string): Promise<boolean> {
    return this.call({ op: "measureClose", path, args: [] }).catch(() => false);
  }

  /** One of the loader's two results hosts. */
  results(host: ResultsHostName): RemoteResults {
    const r = <A extends ResultsAsk>(ask: A) => this.resultsCall(host, ask);
    return {
      open: (path) => {
        // Recorded after the call has started a process (if none ran), so that process's replay does not open it twice.
        const answer = r({ call: "open", args: [path] });
        this.opened.set(host, path);
        return answer.catch((err) => ({ ok: false as const, error: why(err) }));
      },
      readStep: (req) => r({ call: "readStep", args: [req] }).catch((err) => ({ ok: false as const, seq: req.seq, error: why(err) })),
      readHingeHistory: (req) => r({ call: "readHingeHistory", args: [req] }).catch((err) => ({ ok: false as const, seq: req.seq, error: why(err) })),
      readNodeHistory: (req) => r({ call: "readNodeHistory", args: [req] }).catch((err) => ({ ok: false as const, error: why(err) })),
      stepRange: (req) => r({ call: "stepRange", args: [req] }).catch((err) => ({ ok: false as const, error: why(err) })),
      stepCounts: () => r({ call: "stepCounts", args: [] }).catch(() => null),
      scan: (req, progress, opts = {}) => {
        const key = `${host}:${req.scanId}`;
        this.progress.set(key, progress);
        return r({ call: "scan", args: [req, opts] })
          .catch((err) => ({ ok: false as const, scanId: req.scanId, error: why(err) }))
          .finally(() => {
            if (this.progress.get(key) === progress) this.progress.delete(key);
          });
      },
      // A cancel of a scan in a stopped process has nothing left to stop.
      cancelScan: (scanId) => void r({ call: "cancelScan", args: [scanId] }).catch(() => undefined),
      particleIndex: (path) => r({ call: "particleIndex", args: [path] }).catch((err) => ({ ok: false as const, error: why(err) })),
      readParticleOutput: (req) => r({ call: "readParticleOutput", args: [req] }).catch((err) => ({ ok: false as const, seq: req.seq, error: why(err) })),
      close: () => {
        this.opened.delete(host);
        // No process, nothing open: a new one opens only what it is asked to.
        if (this.child !== null) void r({ call: "close", args: [] }).catch(() => undefined);
      },
    };
  }

  /** Start the process now, if none is running, so the first read does not wait for it to start. */
  warm(): void {
    if (this.child === null) this.start();
  }

  /** How many reads are waiting for an answer. */
  waiting(): number {
    return this.pending.size;
  }

  private call<A extends LoaderOpAsk>(ask: A): Promise<LoaderOps[A["op"]]> {
    return this.send<LoaderOps[A["op"]]>(this.child ?? this.start(), (id) => ({ id, ...ask }));
  }

  private async resultsCall<A extends ResultsAsk>(host: ResultsHostName, ask: A): Promise<ResultsCalls[A["call"]]["answer"]> {
    const child = this.child ?? this.start();
    // An `open` replaces what a replay opens; any other call waits for the replay to finish.
    if (ask.call !== "open" && this.replay?.child === child) await this.replay.done;
    return this.send<ResultsCalls[A["call"]]["answer"]>(child, (id) => ({ id, op: "results", host, ...ask }));
  }

  /**
   * Post the request `request` builds with its id, and answer its reply's value. `V` is what the
   * request's op or call answers: `call` and `resultsCall` name it from the same op or call they
   * build the request from.
   */
  private send<V extends LoaderValue>(child: LoaderChild, request: (id: number) => LoaderRequest): Promise<V> {
    const id = this.next++;
    return new Promise<V>((resolve, reject) => {
      this.pending.set(id, {
        child,
        // The id is all that links a reply to its request, and only here is the request's op known:
        // the loader answers each request with its op's value (process.ts posts a `LoaderReply`), so
        // the value this id's reply carries is `V`. A reply to another id never reaches this read.
        settle: (m) => (m.ok ? resolve(m.value as V) : reject(new Error(m.error))),
        fail: reject,
      });
      child.postMessage(request(id));
    });
  }

  private start(): LoaderChild {
    const child = this.spawn();
    this.child = child;
    child.onMessage((m) => {
      if ("event" in m) {
        this.progress.get(`${m.host}:${m.progress.scanId}`)?.(m.progress);
        return;
      }
      const p = this.pending.get(m.id);
      if (p === undefined || p.child !== child) return;
      this.pending.delete(m.id);
      p.settle(m);
    });
    child.onExit((code) => {
      if (this.child === child) this.child = null;
      if (this.replay?.child === child) this.replay = null;
      for (const [id, p] of this.pending) {
        if (p.child !== child) continue;
        this.pending.delete(id);
        p.fail(new Error(stopped(code)));
      }
    });
    // A new process after a stopped one: open again the results files the old one had open.
    const again = [...this.opened].map(([host, path]) =>
      this.send<ResultsCalls["open"]["answer"]>(child, (id) => ({ id, op: "results", host, call: "open", args: [path] })).catch(() => undefined),
    );
    this.replay = again.length ? { child, done: Promise.all(again) } : null;
    return child;
  }
}
