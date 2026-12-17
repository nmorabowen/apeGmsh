// The results file's index read, as a Job (ADR 0145 D5, S9j): what `Effects.openResults` did by hand with
// `resultsToken` (the latest open wins), `readingResults` (a re-read waits for the read in flight) and a
// `finally` that read once more when the file changed during the read.
//
// The request is the store's: `fileOpened` marks `artifacts.results` as being read (`opened`, or `reading` on a path
// read again), and the job reads the path it names. The artifact is the job's status slot (being read = loading,
// ready, failed with its error), so the job
// dispatches no `jobStatus`; its outcome is `resultsLoaded` or `fileFailed`, the events that always were.
// Nothing is kept: the index lives in `s.results`, and a path asked again is read again, never served from a
// value kept for a read that has since been closed or replaced (`cache: false`).
//
// Rules that changed with the port, each toward "A -> B -> A equals a fresh run at A":
// - an open of another path, or a close, stops the read in flight: its answer never lands (it did before, by the
//   token) and, when main has not been asked yet, main is not asked (a burst in one tick reads the last path only);
// - the same path asked again while it is being read is that read: one answer serves both (it read twice before);
// - a reader that throws, or a build with no reader, ends `failed` with its reason; nothing is left "opened";
// - the blobs the index put in the BlobStore go with the results (`Effects` retains on every results replacement),
//   where a closed or failed results file kept them until the next model read.

import type { Store } from "../state/store.ts";
import type { BlobStore } from "../state/blobs.ts";
import type { Event, JobStatus, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { Refusal, type JobSpec } from "./job.ts";

export type ResultsOpened = Extract<Awaited<ReturnType<NonNullable<Bridge["openResults"]>>>, { ok: true }>;

/** Whether a read of the results file is asked for and has not landed: `opened`, or a path read again (`reading`, its data kept until the new read lands). */
export function resultsReading(s: State): boolean {
  const r = s.artifacts.results;
  return r !== null && r !== undefined && (r.status === "opened" || r.reading === true);
}

/** Whether the file changed on disk and no read of it is out: its index is to be read again (the job asks, past the listener). */
function resultsStale(s: State): boolean {
  const r = s.artifacts.results;
  return r !== null && r !== undefined && r.stale && !resultsReading(s);
}

/** The results file to be read: the path of `artifacts.results` while it is being read, or changed and not yet read again; else none. */
function resultsOpenKey(s: State): string | null {
  return resultsReading(s) || resultsStale(s) ? s.artifacts.results!.path : null;
}

/** The artifact's own status, as a job reports it. */
function statusOf(s: State): JobStatus | null {
  const r = s.artifacts.results;
  if (!r) return null;
  return resultsReading(s) ? { key: r.path, status: "loading" } : r.status === "ready" ? { key: r.path, status: "ready" } : { key: r.path, status: "failed", reason: r.error ?? "the read failed" };
}

const caught = (err: unknown): string => (err instanceof Error ? err.message : String(err));

export function resultsOpenJob(store: Store, blobs: BlobStore, bridge: Bridge): JobSpec<ResultsOpened> {
  /** The read out, stopped when its path stops being wanted. */
  let active: { key: string; cancelled: boolean } | null = null;
  return {
    name: "resultsOpen",
    // `resultsOpenKey`'s reads; the run reads nothing of the state: the key names the file (probed in resultsOpen.test.ts).
    reads: ["artifacts.results.path", "artifacts.results.status", "artifacts.results.reading", "artifacts.results.stale"],
    // The request is the path: a flag turning (stale, then reading, by `begin`) is the same request, not a new one.
    invalidatedBy: ["artifacts.results.path"],
    key: resultsOpenKey,
    cache: false,
    // The store holds the outcome unless a read is still wanted: asked, or the file changed since.
    landed: (s) => !resultsReading(s) && !resultsStale(s),
    run: (_s, path) => {
      const me = { key: path, cancelled: false };
      active = me;
      return (async (): Promise<ResultsOpened> => {
        // Past the listener, as the read always started: a burst of opens in one tick asks main for the last path only.
        await undefined;
        if (me.cancelled) throw new Refusal("the results read was stopped");
        if (typeof bridge.openResults !== "function") throw new Refusal("this build has no results reader");
        const res = await bridge.openResults(path).catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the results read was stopped");
        if (!res.ok) throw new Refusal(res.error);
        return res;
      })();
    },
    // One try: a file main refused is the artifact's `failed` status; a change on disk marks it stale and it is opened again.
    attempts: 1,
    what: "the results read threw",
    slot: statusOf,
    // A file changed on disk is opened again: the artifact says so (`fileOpened` clears `stale`), once the request is made.
    begin: (path) => (resultsReading(store.get()) ? [] : [{ type: "fileOpened", artifact: "results", path }]),
    deliver: (path, o): Event[] => {
      if (!o.ok) return [{ type: "fileFailed", artifact: "results", path, error: o.reason }];
      const res = o.value;
      try {
        for (const w of res.warnings) console.warn(w);
        // V4c1: each stage's nodal `_ids` into the BlobStore; the store holds the ref.
        // V4c2a: each gauss group's element ids too (main sends them for a verified file only).
        const stages = res.meta.stages.map((st) => {
          const ids = res.nodeIds?.[st.id];
          const eids = res.elementIds?.[st.id];
          const gauss = st.gauss.map((g) => {
            const e = eids?.[g.id];
            return e ? { ...g, elementIds: blobs.put(`results/${st.id}/gauss/${g.id}/elementIds`, e) } : g;
          });
          // Layer groups: their element rows, frames and thickness (a verified .ladruno's only).
          const larr = res.layers?.[st.id];
          const layers = st.layers?.map((g) => {
            const a = larr?.[g.id];
            if (!a) return g;
            const at = `results/${st.id}/layers/${g.id}`;
            return {
              ...g,
              elementIds: blobs.put(`${at}/elementIds`, a.elementIds),
              quaternions: blobs.put(`${at}/quaternions`, a.quaternions),
              recorded: blobs.put(`${at}/recorded`, a.recorded),
              unframed: a.recorded.reduce((n, r) => n + (r ? 0 : 1), 0),
              ...(a.thickness ? { thickness: blobs.put(`${at}/thickness`, a.thickness) } : {}),
            };
          });
          const withLayers = layers ? { gauss, layers } : { gauss };
          return ids ? { ...st, ...withLayers, nodeIds: blobs.put(`results/${st.id}/nodeIds`, ids) } : { ...st, ...withLayers };
        });
        return [{ type: "resultsLoaded", info: { ...res.meta, stages }, sizeBytes: res.sizeBytes, readMs: res.readMs, warnings: res.warnings }];
      } catch (err) {
        // An index the store cannot take is the file's failure, said: never a read left "opened".
        return [{ type: "fileFailed", artifact: "results", path, error: caught(err) }];
      }
    },
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}
