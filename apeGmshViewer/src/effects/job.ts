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
//   left "loading" because its producer threw. A failure stands while its full
//   key holds (a read replaced, as a results file indexed again, asks afresh) and
//   is forgotten once a different key (or none) is wanted, so A -> B -> A tries A again, as a fresh run at A would;
//   a `Refusal` is a failure whose message is the reason as it is shown;
// - a one-entry cache of the last value that landed, on the full key. Failures
//   are never kept: a key asked again is tried again, as a fresh run would be.
//   The entry is dropped as soon as one of its object reads is replaced, so a
//   closed model is not kept alive by it;
// - a request still out that stops being wanted (another key asked, nothing wanted, the job disposed) is told so
//   (`abandon`: a scan cancelled in main) and is forgotten: a key asked again runs afresh, never waits on it;
// - the store holds `{ key, status, reason? }` (the `jobStatus` event); the
//   value stays here and is served only for the store's current key, unless
//   the spec delivers a small value to its own slot (`deliver`). A spec whose
//   slot already carries the status (`slot`) dispatches no `jobStatus`, and
//   clearing the status when its key goes null is then the slot's reducer's job
//   (for `resultStep`, `withPhase` resets it when the phase leaves the step).
// - `run` may read only what `key` reads plus `invalidatedBy` (all of `reads`
//   by default): a read outside them could change the value with no new request.
//   test/contract/effects.test.ts and stepRead.test.ts probe it.
// - a key may name an object the request was made over only for some keys (`identity`: the results a
//   particle index was read from matters to the index of the results' particles, not to a seeded set's), so
//   that object's replacement drops the kept value for those keys alone.
//
// `sync` is a store listener. It never dispatches: the outcome lands after an
// `await`, past the listener that asked for it.

import type { Store } from "../state/store.ts";
import type { Event, JobName, JobStatus, State } from "../state/types.ts";

/** A store path, dotted (`contour.field`, `phase.at.stage`). Deeper paths read primitives, so a change elsewhere in the object is not a change of key. */
type StatePath = string;

/** What one request ended as. */
type Outcome<V> = { ok: true; value: V } | { ok: false; reason: string; cause: unknown };

/** A failure whose message is the reason to show as it is (a reader's refusal), not an exception to log with its name. */
export class Refusal extends Error {}

/** A request given up between tries because a newer one replaced it. */
const ABANDONED = null;

export interface JobSpec<V> {
  /** The store slot its status is reported to (`s.jobs[name]`); a spec with a `slot` reports to that instead, and only names itself. */
  name: JobName | "resultStep" | "deform" | "contourRange" | "contourScan" | "lineRange" | "lineScan" | "particleIndex" | "particleFrame" | "particlePick" | "particleHistory" | "aemIndex" | "aemFrame" | "resultsOpen" | "setOpen";
  /** Every store path `key` and `run` read, as data. The full key is the value at each; test/contract/effects.test.ts probes them. */
  reads: readonly StatePath[];
  /**
   * Which reads' replacement drops the kept value and starts a new run, beside the key itself; by default all of `reads`.
   * A spec whose key already names the whole request lists only what the key cannot (a file read again).
   */
  invalidatedBy?: readonly StatePath[];
  /**
   * An object (or value) the request for `key` was made over, whose replacement drops the kept value, beside `invalidatedBy`:
   * one that depends on the key (null for a key it does not matter to). A read it makes is a declared read.
   */
  identity?(s: State, key: string | null): unknown;
  /** The key the store sees; null when nothing is wanted. A function of `reads` only. */
  key(s: State): string | null;
  /** Make the value for `key`, synchronously or not. A throw or a rejection is a failed try. */
  run(s: State, key: string): V | Promise<V>;
  /** Tries in a row before the request fails. */
  attempts: number;
  /**
   * `false`: nothing is kept. A request whose outcome lives in the store (a file read into its artifact, a size chosen) is
   * made afresh each time it is asked: a value kept for its full key would be served for a file that was closed and opened
   * again, with no read. The job still remembers, apart from any value, the full key that landed ready: a key that stays
   * wanted after it landed is not run again for the same full key (a spec that wants a re-read says so in `landed`), and
   * once its outcome landed the job looks again (`serve`) at what is wanted, past the listener.
   */
  cache?: false;
  /** Named in the log of each failed try. */
  what: string;
  /** Events that put the request in the spec's own store slot (it is loading), dispatched with the loading status. */
  begin?(key: string): Event[];
  /** Events that put an outcome in the spec's own store slot, dispatched before the status. */
  deliver?(key: string, outcome: Outcome<V>): Event[];
  /** Whether the store holds an outcome for `key`; by default its status, ready (with the value kept) or failed. */
  landed?(s: State, key: string): boolean;
  /**
   * The spec's own store slot holds the job's status (a slot the effects already report to, which a reducer may reset):
   * the job then dispatches no `jobStatus`, and `begin` and `deliver` carry the status in their events.
   */
  slot?(s: State): JobStatus | null;
  /** Events that take the spec's own slot out of loading when nothing is wanted any more (a slot's status is not cleared by the job). */
  clear?(s: State): Event[];
  /**
   * A request that waits before it begins (a window that coalesces the changes of a set): resolves once it has waited, and
   * `begin` is made after it, so nothing is marked as being read, and a change in the wait is not one during a read. Null: no wait.
   */
  start?(key: string): Promise<void> | null;
  /** A request still out is no longer wanted (another key is, or none): stop its producer. Its outcome never lands; asked again, the key runs afresh. */
  abandon?(key: string): void;
}

/** One request: the key asked for, the full key it was asked under, and whether its producer is still out (async). */
interface Req {
  key: string;
  full: readonly unknown[];
  async: boolean;
  /** The value of a synchronous run that succeeded: served from the moment it is made, until its outcome lands. */
  made: { value: unknown } | null;
  /** An event the job did not dispatch reached `sync` while the request was out: what is wanted may have moved under it. */
  touched: boolean;
}

/**
 * VR5-j4 (#3329): a thrown value as a reason, its name and message. Never
 * itself a throw: a value with no `toString` (`Object.create(null)`) or a
 * throwing getter falls back to the name, then to "unknown error".
 */
export function thrownText(err: unknown): string {
  try {
    if (err instanceof Refusal) return err.message;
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
  /**
   * The last request that failed, with its full key: its failure stands while that holds, and until another key (or none)
   * is wanted (`forgotten`). A failure the store holds that this job did not make stands as it is: the store is the truth.
   */
  private failed: { full: readonly unknown[]; key: string; forgotten: boolean } | null = null;
  /** For a `cache: false` spec: the full key that last landed ready (no value), so a key that stays wanted is not run again for it. */
  private done: { full: readonly unknown[]; key: string } | null = null;
  /** Depth of the job's own dispatches (its `begin`, `deliver`, status and `clear`): the events it makes are not news to it. */
  private own = 0;
  private keyed: { s: State; key: string | null } | null = null;
  private disposed = false;

  constructor(spec: JobSpec<V>, store: Store) {
    this.spec = spec;
    this.store = store;
  }

  /**
   * The value for the store's current key: null unless it landed ready and its full key still holds. The value of a
   * synchronous run is served from the moment it is made (the request is still the current one), as the effect
   * that held it in a field served it: the outcome lands past the listener, and nothing waits on that for a value
   * that is already here.
   */
  value(s: State): V | null {
    const cur = this.current;
    if (cur?.made && cur.key === this.keyOf(s) && sameFull(cur.full, this.fullKey(s))) return cur.made.value as V;
    const c = this.cache;
    const st = this.status(s);
    return c && st?.status === "ready" && st.key === c.key && sameFull(c.full, this.fullKey(s)) ? c.value : null;
  }

  /** The store listener: ask for the current key's outcome unless the store holds it or it is already asked. */
  sync(s: State): void {
    if (this.disposed) return;
    const full = this.fullKey(s);
    // An object read replaced (a model closed or read again) drops the entry, so it is not kept alive.
    if (this.cache && this.cache.full.some((x, i) => x !== full[i] && typeof x === "object" && x !== null)) this.cache = null;
    const key = this.keyOf(s);
    // A failure is forgotten once another key is wanted, or none: the key asked again is tried again, as a fresh run at it would be.
    if (this.failed && (key === null || !sameFull(this.failed.full, full))) this.failed.forgotten = true;
    if (key === null) this.done = null;
    if (key === null || this.landed(s, key)) {
      this.release(null);
      if (key === null && this.status(s)) void this.clear();
      return;
    }
    if (this.current && sameFull(this.current.full, full)) {
      if (this.own === 0) this.current.touched = true;
      return;
    }
    const waiting = this.pending.find((r) => sameFull(r.full, full));
    if (waiting) {
      this.release(waiting);
      if (waiting.async) void this.loading(waiting);
      return;
    }
    const hit = this.spec.cache !== false && this.cache && sameFull(this.cache.full, full) ? this.cache : null;
    const req: Req = { key, full, async: false, made: null, touched: false };
    this.release(req);
    this.pending.push(req);
    const made = hit ? { ok: true as const, value: hit.value } : this.produce(s, req, 0, null);
    req.async = isThenable(made);
    // Only a value freshly made: a cache hit is served once its outcome lands, as the step's data is.
    if (!hit && !isThenable(made) && made !== ABANDONED && made.ok) req.made = { value: made.value };
    if (req.async) void this.loading(req);
    void this.serve(req, made);
  }

  /** Make `next` the current request; a request still out that it replaces is abandoned (the spec's `abandon`), when the spec has one. */
  private release(next: Req | null): void {
    const old = this.current;
    this.current = next;
    if (!old || old === next || !this.spec.abandon || !old.async) return;
    const at = this.pending.indexOf(old);
    if (at < 0) return;
    this.pending.splice(at, 1);
    this.spec.abandon(old.key);
  }

  /** Stop: nothing asked lands after this. */
  dispose(): void {
    this.release(null);
    this.disposed = true;
    this.cache = null;
    this.keyed = null;
  }

  /** The status the store holds for this job: its slot's, or `jobs`'. */
  private status(s: State): JobStatus | null {
    return (this.spec.slot ? this.spec.slot(s) : s.jobs[this.spec.name as JobName]) ?? null;
  }

  private fullKey(s: State): unknown[] {
    const by = this.spec.invalidatedBy;
    const full = by ? [this.keyOf(s), ...by.map((p) => readPath(s, p))] : this.spec.reads.map((p) => readPath(s, p));
    return this.spec.identity ? [...full, this.spec.identity(s, this.keyOf(s))] : full;
  }

  /** `spec.key` of a state, once per state: `value` asks it as often as the effects read the value. */
  private keyOf(s: State): string | null {
    if (this.keyed?.s !== s) this.keyed = { s, key: this.spec.key(s) };
    return this.keyed.key;
  }

  private landed(s: State, key: string): boolean {
    if (this.spec.landed) return this.spec.landed(s, key);
    const st = this.status(s);
    if (st?.key !== key) return false;
    // A failure this job did not make (`f` is another key's or none) stands: it honours another writer of the slot. Tests inject failures that way; no production writer does today.
    const f = this.failed;
    return (st.status === "failed" && (f?.key !== key || (!f.forgotten && sameFull(f.full, this.fullKey(s))))) || (st.status === "ready" && (this.spec.cache === false ? this.done : this.cache)?.key === key && sameFull((this.spec.cache === false ? this.done : this.cache)!.full, this.fullKey(s)));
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
        if (!(err instanceof Refusal)) logThrown(this.spec.what, err);
        last = err;
        continue;
      }
      if (!isThenable(r)) return { ok: true, value: r };
      return r.then(
        (value): Outcome<V> => ({ ok: true, value }),
        (err: unknown) => {
          if (!(err instanceof Refusal)) logThrown(this.spec.what, err);
          return this.disposed || this.current !== req ? ABANDONED : this.produce(s, req, i + 1, err);
        },
      );
    }
    return { ok: false, reason: thrownText(last), cause: last };
  }

  /** Report a request whose producer is out as loading, past the listener that asked for it, if it is still current. */
  private async loading(req: Req): Promise<void> {
    await undefined;
    if (this.disposed || this.current !== req) return;
    const waiting = this.spec.start?.(req.key) ?? null;
    if (waiting) {
      await waiting;
      if (this.disposed || this.current !== req) return;
    }
    this.dispatchOwn(this.spec.begin?.(req.key) ?? []);
    this.report({ key: req.key, status: "loading" });
  }

  /** Clear the job's status once nothing is wanted, past the listener that saw it, unless something is wanted again by then. */
  private async clear(): Promise<void> {
    await undefined;
    const s = this.store.get();
    if (this.disposed || this.current !== null || this.keyOf(s) !== null || !this.status(s)) return;
    if (!this.spec.slot) this.report(null);
    else this.dispatchOwn(this.spec.clear?.(s) ?? []);
  }

  /** Land a request's outcome if it is still the current one (latest wins). */
  private async serve(req: Req, made: Outcome<V> | typeof ABANDONED | Promise<Outcome<V> | typeof ABANDONED>): Promise<void> {
    // Past the listener that asked: the effects never dispatch from inside one.
    const outcome = await made;
    const at = this.pending.indexOf(req);
    if (at >= 0) this.pending.splice(at, 1);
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
    if (outcome.ok && this.spec.cache !== false) this.cache = { full: req.full, key: req.key, value: outcome.value };
    if (outcome.ok && this.spec.cache === false) this.done = { full: req.full, key: req.key };
    this.failed = outcome.ok ? null : { full: req.full, key: req.key, forgotten: false };
    this.dispatchOwn(this.spec.deliver?.(req.key, outcome) ?? []);
    this.report(outcome.ok ? { key: req.key, status: "ready" } : { key: req.key, status: "failed", reason: outcome.reason });
    if (this.current === req) {
      this.current = null;
      // A key still wanted whose outcome the store does not hold (a file that changed during its read, an event the job did not make) is asked now, not at the next event; a request nothing touched is not asked again, so a spec whose outcome never turns `landed` cannot loop.
      if (this.spec.cache === false && req.touched) this.sync(this.store.get());
    }
  }

  private report(status: JobStatus | null): void {
    if (this.spec.slot) return;
    this.dispatchOwn([{ type: "jobStatus", job: this.spec.name as JobName, status }]);
  }

  private dispatchOwn(events: readonly Event[]): void {
    this.own++;
    try {
      for (const e of events) this.store.dispatch(e);
    } finally {
      this.own--;
    }
  }
}
