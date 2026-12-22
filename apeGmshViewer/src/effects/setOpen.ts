// The model and its geometry sibling's reads, as one Job (ADR 0145 D5, S9k): what `Effects.open`, `openGeometry` and
// `reloadSet` did by hand with `openToken` and `geometryToken` (the latest open wins), `reading` and `readingGeometry` (a
// stale file waits for the read in flight), `retries` and `retryPath` (a failed read of a file that changed under it is
// tried again, at most MAX_REREADS times in a row), and `reloadSet` (a set rewritten on disk is read after a window and lands
// in one `setLoaded`).
//
// The request is the store's, as the results read's is: `fileOpened` marks an artifact as being read (`opened`, or
// `reading` on a path read again with its data kept), and a `fileChanged` marks it `stale`. The job wants every artifact
// being read or stale, and reads those paths in ONE request, so a model and a geometry wanted together land together
// (`setLoaded`: the pairing is judged on the new pair only, never a new model next to the old geometry: R1b of S9j). The
// artifacts are the job's status slot, so it dispatches no `jobStatus`; its outcome is `setLoaded`, `fileLoaded` or
// `fileFailed`, the events that always were. Nothing is kept (`cache: false`): the data lives in the store.
//
// Rules, each toward "A -> B -> A equals a fresh run at A":
// - an open of another path, or a close, stops the read in flight; when main has not been asked yet it is not (a burst
//   of opens in one tick reads the last wanted set only);
// - the same path asked again while it is being read is that read (`fileOpened` keeps `stale` when it joins one);
// - a file that changed during its read is read once more after it, never served the pre-change data; a failed read of
//   it is read again at most MAX_REREADS times in a row (`ArtifactInfo.misses`, in the store); a change after that starts
//   a fresh count, and no other event reads a stale file again;
// - a stale file of a loaded set is read after a window (`windowMs`), so the rewrite of both siblings is one read; an
//   explicit open cuts the window short (`hurry`) and reads at once;
// - when one sibling of a pair fails, its failure rides in the other's `setLoaded`, so no state shows a mixed pair.

import type { BlobStore } from "../state/blobs.ts";
import { loadGeometry } from "../state/geometry.ts";
import { loadModel } from "../state/load.ts";
import { spatialNdm } from "../state/deform.ts";
import { MAX_REREADS } from "../state/reduce.ts";
import type { Store } from "../state/store.ts";
import type { ArtifactInfo, Event, JobStatus, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { modelExtras, parseRefusal, provenanceStatus, withNodes } from "./data.ts";
import { Refusal, type JobSpec } from "./job.ts";

type ModelRead = Awaited<ReturnType<Bridge["openModel"]>>;
type GeometryRead = Awaited<ReturnType<NonNullable<Bridge["openGeometry"]>>>;

/** What one request read: the paths it was made over, and each answer (or why there is none). */
export interface SetRead {
  model: { path: string; res: ModelRead } | null;
  geometry: { path: string; res: GeometryRead } | null;
}

/** Whether a read of the artifact is asked for and has not landed. */
export function artifactReading(a: ArtifactInfo | null | undefined): boolean {
  return a !== null && a !== undefined && (a.status === "opened" || a.reading === true);
}

/** A failed read of a file that changed under every try, MAX_REREADS in a row: it waits for the next change. */
const exhausted = (a: ArtifactInfo): boolean => a.status === "failed" && (a.misses ?? 0) > MAX_REREADS;

/** The artifact is to be read: asked and not landed, or changed on disk (unless it keeps failing under its re-reads). */
const wants = (a: ArtifactInfo | null | undefined): a is ArtifactInfo => a !== null && a !== undefined && (artifactReading(a) || (a.stale && !exhausted(a)));

const caught = (err: unknown): string => (err instanceof Error ? err.message : String(err));

export function setOpenJob(store: Store, blobs: BlobStore, bridge: Bridge, opts: { windowMs: number }): JobSpec<SetRead> & { hurry(): void } {
  /** A build with no geometry reader records the sibling and reads nothing of it. */
  const geometryReadable = typeof bridge.openGeometry === "function";
  const geometryWanted = (s: State): boolean => geometryReadable && wants(s.artifacts.geometry);
  /** The request out, stopped when its key stops being wanted. */
  let active: { key: string; cancelled: boolean; stop: (() => void) | null; window: Promise<void> | null } | null = null;
  const key = (s: State): string | null => {
    const parts: string[] = [];
    if (wants(s.artifacts.model)) parts.push(`model:${s.artifacts.model.path}`);
    if (geometryWanted(s)) parts.push(`geometry:${s.artifacts.geometry!.path}`);
    return parts.length ? parts.join("|") : null;
  };
  const failure = (artifact: "model" | "geometry", path: string, error: string): Event[] => {
    const refusal = parseRefusal(error);
    return [...(refusal ? [{ type: "zoneRefused" as const, artifact, ...refusal }] : []), { type: "fileFailed", artifact, path, error }];
  };
  return {
    // An explicit open does not wait out a set's window: the request reads now, over everything it was made for.
    hurry: () => active?.stop?.(),
    name: "setOpen",
    // `key`'s reads, and the set's window reads the same flags; the run reads nothing else of the state (probed in setOpen.test.ts).
    reads: [
      "artifacts.model.path",
      "artifacts.model.status",
      "artifacts.model.reading",
      "artifacts.model.stale",
      "artifacts.model.misses",
      "artifacts.geometry.path",
      "artifacts.geometry.status",
      "artifacts.geometry.reading",
      "artifacts.geometry.stale",
      "artifacts.geometry.misses",
    ],
    // The key names the paths; a flag turning (stale, then reading, by `begin`) is the same request, not a new one.
    invalidatedBy: [],
    key,
    cache: false,
    // What is wanted is asked and not landed: a key that is still wanted after a landing is read again (the file changed during the read).
    landed: () => false,
    run: (s, k) => {
      const me = { key: k, cancelled: false, stop: null as (() => void) | null, window: null as Promise<void> | null };
      active = me;
      const model = wants(s.artifacts.model) ? s.artifacts.model.path : null;
      const geometry = geometryWanted(s) ? s.artifacts.geometry!.path : null;
      const changed = (a: ArtifactInfo | null | undefined): boolean => wants(a) && a.stale && !artifactReading(a);
      // A set rewritten on disk (D1 rewrites both siblings every run) is read once the window has passed, so the model and its geometry land together.
      const windowed = (changed(s.artifacts.model) || changed(s.artifacts.geometry)) && s.artifacts.model?.status === "ready" && s.artifacts.geometry?.status === "ready";
      if (windowed) {
        me.window = new Promise<void>((resolve) => {
          const t = setTimeout(resolve, opts.windowMs);
          me.stop = () => (clearTimeout(t), resolve());
        });
      }
      return (async (): Promise<SetRead> => {
        // Past the listener, as the read always started: a burst of opens in one tick asks main for the last wanted set only.
        if (me.window) await me.window;
        else await undefined;
        if (me.cancelled) throw new Refusal("the read was stopped");
        // A throw of the bridge is the file's failure, said: never a read left "opened".
        const ask = async <R>(f: () => Promise<R>): Promise<R | { ok: false; error: string }> => {
          try {
            return await f();
          } catch (err) {
            return { ok: false, error: caught(err) };
          }
        };
        const [m, g] = await Promise.all([
          model !== null ? ask(() => bridge.openModel(model)) : null,
          geometry !== null ? ask(() => bridge.openGeometry!(geometry)) : null,
        ]);
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the read was stopped");
        return { model: model !== null && m ? { path: model, res: m } : null, geometry: geometry !== null && g ? { path: geometry, res: g } : null };
      })();
    },
    // One try: a failed read of a file that changed under it is read again by the stale re-look, counted in the store.
    attempts: 1,
    what: "the model read threw",
    slot: (s): JobStatus | null => {
      const k = key(s);
      return k === null ? null : { key: k, status: "loading" };
    },
    // A windowed request is not being read until its window has passed: a change in the window is part of it, not a change during the read.
    start: (k) => (active?.key === k ? active.window : null),
    // The artifacts say they are being read (`fileOpened` clears `stale`), once the request is made: a file that changed on disk is opened again.
    begin: () => {
      const s = store.get();
      const out: Event[] = [];
      if (wants(s.artifacts.model) && !artifactReading(s.artifacts.model)) out.push({ type: "fileOpened", artifact: "model", path: s.artifacts.model.path });
      if (geometryWanted(s) && !artifactReading(s.artifacts.geometry)) out.push({ type: "fileOpened", artifact: "geometry", path: s.artifacts.geometry!.path });
      return out;
    },
    deliver: (_k, o): Event[] => {
      if (!o.ok) {
        // The request itself threw (not the bridge): every artifact it was for is failed with the reason.
        const s = store.get();
        const out: Event[] = [];
        if (wants(s.artifacts.model)) out.push(...failure("model", s.artifacts.model.path, o.reason));
        if (geometryWanted(s)) out.push(...failure("geometry", s.artifacts.geometry!.path, o.reason));
        return out;
      }
      const out: Event[] = [];
      /** The siblings that failed. A refusal replaces neither mesh nor geometry, so it goes ahead; beside a landing, the failure rides in its event. */
      const failed: Extract<Event, { type: "fileFailed" }>[] = [];
      const fail = (artifact: "model" | "geometry", path: string, error: string): void => {
        for (const e of failure(artifact, path, error)) e.type === "fileFailed" ? failed.push(e) : out.push(e);
      };
      let model: Extract<Event, { type: "fileLoaded"; artifact: "model" }>["load"] | null = null;
      let geometry: Extract<Event, { type: "fileLoaded"; artifact: "geometry" }>["load"] | null = null;
      const m = o.value.model;
      if (m) {
        if (!m.res.ok) fail("model", m.path, m.res.error);
        else {
          try {
            const res = m.res;
            const prov = res.provenance;
            // V4d: the model's spatial dimension rides with the load (state/deform.ts `spatialNdm`).
            model = {
              ...withNodes(loadModel(res.model, blobs, prov?.ok ? prov.zone : null, prov && !prov.ok ? provenanceStatus(prov) : null, modelExtras(res)), res.model, blobs),
              ndm: spatialNdm(res.model.meta, res.model.neutralVersion),
            };
            for (const w of model.info.warnings) console.warn(w);
            // One line per read, so a double load shows in the Electron log.
            console.info(`apeGmshViewer: loaded ${m.path} (read ${Math.round(model.info.readMs)} ms)`);
          } catch (err) {
            fail("model", m.path, caught(err));
          }
        }
      }
      const g = o.value.geometry;
      if (g) {
        if (!g.res.ok) fail("geometry", g.path, g.res.error);
        else if (!g.res.geometry) fail("geometry", g.path, "the file has no /geometry zone");
        else {
          try {
            geometry = loadGeometry(g.res.geometry, blobs, g.res.sizeBytes, g.res.readMs);
            for (const w of geometry.info.warnings) console.warn(w);
          } catch (err) {
            fail("geometry", g.path, caught(err));
          }
        }
      }
      // The pair lands in one event, so the pairing is judged on the new pair only, and every listener (the blob retain too) sees the final state only.
      const [lost] = failed;
      if (lost && (model || geometry)) {
        out.push({ type: "setLoaded", model, geometry, failed: { artifact: lost.artifact as "model" | "geometry", path: lost.path, error: lost.error } });
      } else if (model && geometry) out.push({ type: "setLoaded", model, geometry });
      else if (model) out.push({ type: "fileLoaded", artifact: "model", load: model });
      else if (geometry) out.push({ type: "fileLoaded", artifact: "geometry", load: geometry });
      else out.push(...failed);
      return out;
    },
    abandon: (k) => {
      if (active?.key !== k) return;
      active.cancelled = true;
      active.stop?.();
      active = null;
    },
  };
}
