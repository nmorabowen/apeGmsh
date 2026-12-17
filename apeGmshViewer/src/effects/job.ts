// ADR 0145 D5: an async derivation the effects make for the state shown. One
// primitive owns what each effect used to hand-roll (a latest-wins counter, a
// set of keys in flight, a remembered last key, a retry count, a kept value):
//
// - the key is a function of declared store reads, listed as data (`reads`,
//   dotted paths). The full key is the value at each read, compared with
//   `===`: the cache and the request in flight are reused only for it;
// - whether to run is read from the store, never remembered: the job runs
//   whenever the store does not hold an outcome for the current key, so a
//   reducer that drops the outcome (a pick that left the field) is answered
//   again, and A -> B -> A equals a fresh run at A;
// - latest wins: only the request for the current key lands; an older one that
//   finishes later is dropped, and one that fails is not tried again. A
//   superseded success is not cached either: the one entry belongs to the
//   outcome the store shows, and a late older run would evict it (the store's
//   current key would then be run again);
// - a key that becomes null clears the job's status, so A -> nothing -> A asks
//   for A again, and nothing is left "loading" for a request no one wants;
// - a retry policy (`attempts` tries in a row), then the request fails with the
//   error as its reason: every request settles, ready or failed, and none is
//   left "loading" because its producer threw;
// - a one-entry cache of the last value that landed, on the full key. Failures
//   are never kept: a key asked again is tried again, as a fresh run would be.
//   The entry is dropped as soon as one of its object reads is replaced, so a
//   closed model is not kept alive by it;
// - the store holds `{ key, status, reason? }` (the `jobStatus` event); the
//   value stays here and is served only for the store's current key, unless
//   the spec delivers a small value to its own slot (`deliver`).
//
// `sync` is a store listener. It never dispatches: the outcome lands after an
// `await`, past the listener that asked for it.

import type { Store } from "../state/store.ts";
import type { Event, JobName, JobStatus, State } from "../state/types.ts";

/** A store path, dotted (`contour.field`, `phase.at.stage`). Deeper paths read primitives, so a change elsewhere in the object is not a change of key. */
type StatePath = string;

/** What one request ended as. */
type Outcome<V> = { ok: true; value: V } | { ok: false; reason: string };

/** A request given up between tries because a newer one replaced it. */
const ABANDONED = null;

export interface JobSpec<V> {
  /** The store slot its status is reported to (`s.jobs[name]`). */
  name: JobName;
  /** Every store path `key` and `run` read, as data. The full key is the value at each; test/contract/effects.test.ts probes them. */
  reads: readonly StatePath[];
  /** The key the store sees; null when nothing is wanted. A function of `reads` only. */
  key(s: State): string | null;
  /** Make the value for `key`, synchronously or not. A throw or a rejection is a failed try. */
  run(s: State, key: string): V | Promise<V>;
  /** Tries in a row before the request fails. */
  attempts: number;
  /** Named in the log of each failed try. */
  what: string;
  /** Events that put an outcome in the spec's own store slot, dispatched before the status. */
  deliver?(key: string, outcome: Outcome<V>): Event[];
  /** Whether the store holds an outcome for `key`; by default its status, ready (with the value kept) or failed. */
  landed?(s: State, key: string): boolean;
}

/** One request: the key asked for, the full key it was asked under, and whether its producer is still out (async). */
interface Req {
  key: string;
  full: readonly unknown[];
  async: boolean;
}

/**
 * VR5-j4 (#3329): a thrown value as a reason, its name and message. Never
 * itself a throw: a value with no `toString` (`Object.create(null)`) or a
 * throwing getter falls back to the name, then to "unknown error".
 */
export function thrownText(err: unknown): string {
  try {
    return err instanceof Error ? `${err.name}: ${err.message}` : `thrown ${String(err)}`;
  } catch {
    try {
      if (err instanceof Error && typeof err.name === "string") return err.name;
    } catch {
      // falls through to the last resort
    }
    return "unknown error";
  }
}

/** VR5-j4: log a throw an effect caught (its stack, when it has one); the log itself never throws. */
export function logThrown(where: string, err: unknown): void {
  try {
    console.error(`apeGmshViewer: ${where}:`, err);
  } catch {
    console.error(`apeGmshViewer: ${where}: ${thrownText(err)}`);
  }
}

/** The value at a dotted path; undefined past a missing step. */
function readPath(s: State, path: StatePath): unknown {
  let v: unknown = s;
  for (const k of path.split(".")) {
    if (v === null || typeof v !== "object") return undefined;
    v = (v as Record<string, unknown>)[k];
  }
  return v;
}

const sameFull = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

const isThenable = <V>(r: V | Promise<V>): r is Promise<V> => typeof (r as { then?: unknown } | null)?.then === "function";

export class Job<V> {
  private readonly spec: JobSpec<V>;
  private readonly store: Store;
  /** The request whose outcome may land; null when the store holds the outcome, or nothing is wanted. */
  private current: Req | null = null;
  /** Requests asked and not yet settled: a request asked again waits on its producer instead of running twice. */
  private readonly pending: Req[] = [];
  /** The last value that landed, with its full key. */
  private cache: { full: readonly unknown[]; key: string; value: V } | null = null;
  private disposed = false;

  constructor(spec: JobSpec<V>, store: Store) {
    this.spec = spec;
    this.store = store;
  }

  /** The value for the store's current key: null unless it landed ready and its full key still holds. */
  value(s: State): V | null {
    const c = this.cache;
    const st = s.jobs[this.spec.name];
    return c && st?.status === "ready" && st.key === c.key && sameFull(c.full, this.fullKey(s)) ? c.value : null;
  }

  /** The store listener: ask for the current key's outcome unless the store holds it or it is already asked. */
  sync(s: State): void {
    if (this.disposed) return;
    const full = this.fullKey(s);
    // An object read replaced (a model closed or read again) drops the entry, so it is not kept alive.
    if (this.cache && this.cache.full.some((x, i) => x !== full[i] && typeof x === "object" && x !== null)) this.cache = null;
    const key = this.spec.key(s);
    if (key === null || this.landed(s, key)) {
      this.current = null;
      if (key === null && s.jobs[this.spec.name]) void this.clear();
      return;
    }
    if (this.current && sameFull(this.current.full, full)) return;
    const waiting = this.pending.find((r) => sameFull(r.full, full));
    if (waiting) {
      this.current = waiting;
      if (waiting.async) void this.loading(waiting);
      return;
    }
    const hit = this.cache && sameFull(this.cache.full, full) ? this.cache : null;
    const req: Req = { key, full, async: false };
    this.current = req;
    this.pending.push(req);
    const made = hit ? { ok: true as const, value: hit.value } : this.produce(s, req, 0, null);
    req.async = isThenable(made);
    if (req.async) void this.loading(req);
    void this.serve(req, made);
  }

  /** Stop: nothing asked lands after this. */
  dispose(): void {
    this.disposed = true;
    this.current = null;
    this.cache = null;
  }

  private fullKey(s: State): unknown[] {
    return this.spec.reads.map((p) => readPath(s, p));
  }

  private landed(s: State, key: string): boolean {
    if (this.spec.landed) return this.spec.landed(s, key);
    const st = s.jobs[this.spec.name];
    if (st?.key !== key) return false;
    return st.status === "failed" || (st.status === "ready" && this.cache?.key === key && sameFull(this.cache.full, this.fullKey(s)));
  }

  /**
   * Run the tries from `from`: the first outcome made, or the last failure. A
   * synchronous run is tried synchronously; an asynchronous one is tried again
   * only while its request is still the current one.
   */
  private produce(s: State, req: Req, from: number, last: unknown): Outcome<V> | typeof ABANDONED | Promise<Outcome<V> | typeof ABANDONED> {
    for (let i = from; i < this.spec.attempts; i++) {
      let r: V | Promise<V>;
      try {
        r = this.spec.run(s, req.key);
      } catch (err) {
        logThrown(this.spec.what, err);
        last = err;
        continue;
      }
      if (!isThenable(r)) return { ok: true, value: r };
      return r.then(
        (value): Outcome<V> => ({ ok: true, value }),
        (err: unknown) => {
          logThrown(this.spec.what, err);
          return this.disposed || this.current !== req ? ABANDONED : this.produce(s, req, i + 1, err);
        },
      );
    }
    return { ok: false, reason: thrownText(last) };
  }

  /** Report a request whose producer is out as loading, past the listener that asked for it, if it is still current. */
  private async loading(req: Req): Promise<void> {
    await undefined;
    if (!this.disposed && this.current === req) this.report({ key: req.key, status: "loading" });
  }

  /** Clear the job's status once nothing is wanted, past the listener that saw it, unless something is wanted again by then. */
  private async clear(): Promise<void> {
    await undefined;
    const s = this.store.get();
    if (!this.disposed && this.current === null && this.spec.key(s) === null && s.jobs[this.spec.name]) this.report(null);
  }

  /** Land a request's outcome if it is still the current one (latest wins). */
  private async serve(req: Req, made: Outcome<V> | typeof ABANDONED | Promise<Outcome<V> | typeof ABANDONED>): Promise<void> {
    // Past the listener that asked: the effects never dispatch from inside one.
    const outcome = await made;
    this.pending.splice(this.pending.indexOf(req), 1);
    if (this.disposed) return;
    if (outcome === ABANDONED) {
      // Given up while superseded; asked again since, it is asked afresh.
      if (this.current === req) {
        this.current = null;
        this.sync(this.store.get());
      }
      return;
    }
    if (this.current !== req) return;
    if (outcome.ok) this.cache = { full: req.full, key: req.key, value: outcome.value };
    for (const e of this.spec.deliver?.(req.key, outcome) ?? []) this.store.dispatch(e);
    this.report(outcome.ok ? { key: req.key, status: "ready" } : { key: req.key, status: "failed", reason: outcome.reason });
    if (this.current === req) this.current = null;
  }

  private report(status: JobStatus | null): void {
    this.store.dispatch({ type: "jobStatus", job: this.spec.name, status });
  }
}
