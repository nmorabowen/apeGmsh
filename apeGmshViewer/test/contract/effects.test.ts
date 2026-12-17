// ADR 0145 D5 (S9a): the effects' contract for async derivations, held by
// src/effects/job.ts and checked here on the element join (the effect behind
// f28d49f41, 9b8374b6b, fc8a7b9a1, a37d95917 and 934579112) and on the Job
// itself:
//
// (a) path independence: after A -> B -> A settles, the join's state equals a
//     fresh store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2-3 overlapping requests,
//     only the latest request's outcome lands;
// (c) an injected read failure ends `failed` with a reason: nothing is left
//     "loading" at quiescence;
// (d) ratchets: the hand-rolled deferrals (`queueMicrotask(`) and latest-wins
//     counters (`private *Seq` / `*Token`) in the effects may only go down;
// (e) declared reads: the join's key and run read only the store paths its spec
//     declares (the probe ADR 0145 D2 asks for, on a job).
//
// The oracles are the state and its selectors; nothing here reads a private
// field of the effects.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { elementJoinJob } from "../../src/effects/elementJoin.ts";
import { Job, type JobSpec } from "../../src/effects/job.ts";
import { Store } from "../../src/state/store.ts";
import { contourView, elementJoinKey } from "../../src/state/selectors.ts";
import type { Blob } from "../../src/state/blobs.ts";
import type { BlobRef, JobStatus, State } from "../../src/state/types.ts";
import { harness, tick, until } from "../contour/harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const SOLID_RESULTS = fx("elem_solid.results.h5");
const STAGED = fx("contour_staged.h5");
const STAGED_ELEMENTS = fx("elem_staged.results.h5");

type H = ReturnType<typeof harness>;
type Fault = ((ref: BlobRef, real: (r: BlobRef) => Blob) => Blob) | null;

// ---- the element join through the real Effects ------------------------------------------------

/**
 * Open `model` and `results` in a fresh store and fresh effects, go to results stage 0 and colour
 * by contour. `fault` (when set) decides what reading one of the results' element-id blobs does.
 */
async function open(model: string, results: string, fault: { now: Fault } = { now: null }): Promise<H> {
  const h = harness();
  if (!(await h.effects.open(model))) throw new Error(`model ${model} did not load`);
  if (!(await h.effects.openResults(results))) throw new Error(`results ${results} did not load`);
  const ids = new Set((h.store.get().results?.stages ?? []).flatMap((st) => st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds.id] : []))));
  const real = h.blobs.get.bind(h.blobs);
  h.blobs.get = (ref: BlobRef) => (fault.now && ids.has(ref.id) ? fault.now(ref, real) : real(ref));
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  return h;
}

const pickF = (h: H) => h.store.dispatch({ type: "setContourField", field: "stress", component: "stress_xx", source: "element" });
const pickNodal = (h: H) => h.store.dispatch({ type: "setContourField", field: "displacement", component: "displacement_x", source: "nodal" });
const stage = (h: H, n: number) => h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: n, step: 0 } });

/** Quiescence: no step read loading, no scan running for the view shown, and every queued landing landed. */
async function quiesce(h: H): Promise<void> {
  const busy = () => {
    const s = h.store.get();
    const shown = (contourView(s) as { keys?: { scan: string } }).keys?.scan;
    return s.resultStep?.status === "loading" || (s.contour.scan?.status === "running" && s.contour.scan.key === shown);
  };
  for (let round = 0; round < 3; round++) {
    await until(() => !busy(), "the step reads and scans to finish").catch((e: Error) => {
      const s = h.store.get();
      throw new Error(`${e.message}: step ${JSON.stringify(s.resultStep)}, scan ${JSON.stringify(s.contour.scan)}`);
    });
    for (let i = 0; i < 10; i++) await tick();
  }
}

/** The join's observable state: its key, the verdict held, the job's status and what the view says of it. */
function joinState(s: State) {
  const v = contourView(s) as { state: string; code?: string; reason?: string };
  return { key: elementJoinKey(s), join: s.contour.join, job: s.jobs?.elementJoin ?? null, view: { state: v.state, code: v.code ?? null, reason: v.reason ?? null } };
}

/** Run `walk` on fresh effects, then go straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(model: string, results: string, walk: (h: H, fault: { now: Fault }) => Promise<void>, fresh: (h: H) => void) {
  const fault: { now: Fault } = { now: null };
  const a = await open(model, results, fault);
  const b = await open(model, results);
  try {
    await walk(a, fault);
    await quiesce(a);
    fresh(b);
    await quiesce(b);
    return { path: joinState(a.store.get()), fresh: joinState(b.store.get()) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
}

const throwing: Fault = () => {
  throw new RangeError("id blob evicted");
};

test("(a) element F -> nodal -> F equals a fresh run at F", async () => {
  const r = await pathVsFresh(
    SOLID,
    SOLID_RESULTS,
    async (h) => {
      pickF(h);
      await quiesce(h);
      pickNodal(h);
      await quiesce(h);
      pickF(h);
    },
    pickF,
  );
  assert.equal(r.fresh.view.state, "element", `the fresh run draws F: ${JSON.stringify(r.fresh.view)}`);
  assert.deepEqual(r.path, r.fresh);
});

test("(a) stage 0 -> stage 1 -> stage 0 with F picked equals a fresh run at stage 0 (the one entry holds stage 1)", async () => {
  const r = await pathVsFresh(
    STAGED,
    STAGED_ELEMENTS,
    async (h) => {
      pickF(h);
      await quiesce(h);
      stage(h, 1);
      await quiesce(h);
      stage(h, 0);
    },
    pickF,
  );
  assert.equal(r.fresh.view.state, "element");
  assert.deepEqual(r.path, r.fresh);
});

test("(a) F refused by a fault that then clears -> nodal -> F equals a fresh run at F: no refusal outlives its request", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const r = await pathVsFresh(
    SOLID,
    SOLID_RESULTS,
    async (h, fault) => {
      fault.now = throwing;
      pickF(h);
      await quiesce(h);
      // Two events that keep F's key: before the Job, a first throw was retried only on a later event.
      h.store.dispatch({ type: "setContourGauss", mode: "cell_averaged" });
      h.store.dispatch({ type: "setContourGauss", mode: "cell" });
      await quiesce(h);
      assert.equal(joinState(h.store.get()).view.code, "join-failed", "F is refused while the fault holds");
      fault.now = null;
      pickNodal(h);
      await quiesce(h);
      pickF(h);
    },
    pickF,
  );
  assert.equal(r.fresh.view.state, "element");
  assert.deepEqual(r.path, r.fresh);
});

test("(a) element F -> nodal equals a fresh run at nodal: the join's status is cleared", async () => {
  const r = await pathVsFresh(
    SOLID,
    SOLID_RESULTS,
    async (h) => {
      pickF(h);
      await quiesce(h);
      pickNodal(h);
    },
    pickNodal,
  );
  assert.equal(r.path.job, null);
  assert.deepEqual(r.path, r.fresh);
});

test("(c) a persistent read failure ends failed with a reason, never loading, and the view refuses", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const fault: { now: Fault } = { now: null };
  const h = await open(SOLID, SOLID_RESULTS, fault);
  try {
    // Settled first, so no read in flight lands after the pick: the pick is the last event.
    await quiesce(h);
    fault.now = throwing;
    pickF(h);
    await quiesce(h);
    const s = h.store.get();
    const key = elementJoinKey(s);
    assert.ok(key);
    const j = joinState(s);
    assert.equal(j.view.state, "refused", `not "being joined": ${JSON.stringify(j.view)}`);
    assert.equal(j.view.code, "join-failed");
    assert.match(j.view.reason ?? "", /\(RangeError: id blob evicted\)/);
    assert.deepEqual(s.jobs.elementJoin, { key, status: "failed", reason: "RangeError: id blob evicted" } satisfies JobStatus);
  } finally {
    h.effects.dispose();
  }
});

// ---- the Job itself, on a real store ---------------------------------------------------------

/** A held reply: the test settles it when it chooses. */
interface Held {
  key: string;
  resolve: (v: string) => void;
  reject: (e: unknown) => void;
}

/** A job keyed on the deform scale, whose runs wait until the test settles them. */
function heldJob(opts: { attempts?: number; run?: (key: string) => string } = {}) {
  const store = new Store();
  const runs: Held[] = [];
  const spec: JobSpec<string> = {
    name: "elementJoin",
    reads: ["deform.scale"],
    key: (s) => (s.deform.scale === 1 ? null : `scale ${s.deform.scale}`),
    run: (_s, key) => opts.run?.(key) ?? new Promise<string>((resolve, reject) => runs.push({ key, resolve, reject })),
    attempts: opts.attempts ?? 1,
    what: "the held job threw",
  };
  const job = new Job(spec, store);
  const seen: JobStatus[] = [];
  store.subscribe((s, prev) => {
    if (s.jobs.elementJoin !== prev.jobs.elementJoin) seen.push(s.jobs.elementJoin!);
  });
  store.subscribe((s) => job.sync(s));
  const ask = (scale: number) => store.dispatch({ type: "setDeformScale", scale });
  return { store, job, runs, seen, ask };
}

const flush = async () => {
  for (let i = 0; i < 5; i++) await tick();
};

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

for (const scales of [
  [2, 3],
  [2, 3, 4],
  [2, 3, 2],
  [2, 2.5, 3],
]) {
  const latest = `scale ${scales.at(-1)}`;
  for (const order of permutations(scales.map((_, i) => i))) {
    test(`(b) latest wins: asked ${scales.join(" -> ")}, runs settled in order ${order.join(",")}`, async () => {
      const { store, job, runs, seen, ask } = heldJob();
      for (const x of scales) {
        ask(x);
        await flush();
      }
      // A key asked again while its run is out waits on that run: 2 -> 3 -> 2 makes two runs.
      assert.equal(runs.length, new Set(scales).size);
      for (const i of order) {
        const run = runs[i];
        if (run) run.resolve(`value of ${run.key}`);
        await flush();
      }
      const s = store.get();
      assert.deepEqual(s.jobs.elementJoin, { key: latest, status: "ready" });
      assert.equal(job.value(s), `value of ${latest}`);
      const landed = seen.filter((x) => x.status !== "loading");
      assert.deepEqual(landed, [{ key: latest, status: "ready" }], `only the latest request lands: ${JSON.stringify(seen)}`);
    });
  }
}

test("(b) a value that landed is served again from the one entry, and dropped from it for another key's", async () => {
  const { store, job, runs, ask } = heldJob();
  ask(2);
  await flush();
  runs[0]!.resolve("two");
  await flush();
  ask(3);
  await flush();
  assert.equal(job.value(store.get()), null, "no value for a key still loading");
  runs[1]!.resolve("three");
  await flush();
  ask(1);
  ask(3);
  await flush();
  assert.equal(runs.length, 2, "3 -> nothing -> 3 is served from the entry");
  assert.equal(job.value(store.get()), "three");
  ask(2);
  await flush();
  assert.equal(runs.length, 3, "2 left the entry when 3 landed, so it runs again");
});

test("(a) A fails -> nothing wanted -> the fault clears -> A equals a fresh run at A", async (t) => {
  t.mock.method(console, "error", () => undefined);
  let fault = true;
  const run = () => {
    if (fault) throw new RangeError("read fault");
    return "ok";
  };
  const path = heldJob({ run });
  path.ask(2);
  await flush();
  assert.deepEqual(path.store.get().jobs.elementJoin, { key: "scale 2", status: "failed", reason: "RangeError: read fault" });
  fault = false;
  path.ask(1);
  await flush();
  assert.equal(path.store.get().jobs.elementJoin, undefined, "nothing wanted: the status is cleared");
  path.ask(2);
  await flush();
  const fresh = heldJob({ run });
  fresh.ask(2);
  await flush();
  assert.deepEqual(path.store.get().jobs, fresh.store.get().jobs);
  assert.equal(path.job.value(path.store.get()), "ok");
});

test("(c) a request loading when nothing is wanted any more settles to no status, as a fresh store at nothing", async () => {
  const { store, runs, ask } = heldJob();
  ask(2);
  await flush();
  assert.deepEqual(store.get().jobs.elementJoin, { key: "scale 2", status: "loading" });
  ask(1);
  await flush();
  runs[0]!.resolve("late");
  await flush();
  assert.deepEqual(store.get().jobs, {}, "no job left loading at quiescence");
});

test("(b) a superseded run that fails is not tried again; asked again later, it runs afresh", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { store, runs, ask } = heldJob({ attempts: 3 });
  ask(2);
  ask(3);
  await flush();
  assert.equal(runs.length, 2);
  runs[0]!.reject(new Error("A's first try"));
  await flush();
  assert.equal(runs.length, 2, "A, superseded by B, is not retried");
  runs[1]!.resolve("three");
  await flush();
  assert.deepEqual(store.get().jobs.elementJoin, { key: "scale 3", status: "ready" });
  ask(2);
  await flush();
  assert.equal(runs.length, 3, "A asked again runs afresh");
  assert.equal(runs[2]!.key, "scale 2");
});

test("(c) a run that rejects is retried, then fails with its reason; nothing stays loading", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { store, job, runs, seen, ask } = heldJob({ attempts: 2 });
  ask(2);
  await flush();
  assert.deepEqual(store.get().jobs.elementJoin, { key: "scale 2", status: "loading" });
  runs[0]!.reject(new Error("first"));
  await flush();
  assert.equal(runs.length, 2, "retried");
  runs[1]!.reject(new RangeError("second"));
  await flush();
  assert.deepEqual(store.get().jobs.elementJoin, { key: "scale 2", status: "failed", reason: "RangeError: second" });
  assert.equal(job.value(store.get()), null);
  assert.deepEqual(
    seen.map((x) => x.status),
    ["loading", "failed"],
  );
  // A key asked again is tried again (failures are never kept), as a fresh run would be. S9d: also when another key was asked
  // in between and never answered (the failure of 2 did not outlive 3's request), so 3 and the second 2 are two runs, not one.
  ask(3);
  ask(2);
  await flush();
  assert.equal(runs.length, 4);
  assert.deepEqual(
    runs.slice(2).map((r) => r.key),
    ["scale 3", "scale 2"],
  );
});

// ---- the ratchets ----------------------------------------------------------------------------

const SRC = fileURLToPath(new URL("../../src/", import.meta.url));
const effectFiles = (): string[] => ["effects.ts", ...readdirSync(`${SRC}effects`).filter((f) => f.endsWith(".ts")).map((f) => `effects/${f}`)];
const count = (re: RegExp) => effectFiles().reduce((n, f) => n + (readFileSync(`${SRC}${f}`, "utf8").match(re)?.length ?? 0), 0);

/**
 * Baselines at S9k, after the model and geometry reads moved onto one Job (`openToken` and `geometryToken` gone): before S9a,
 * 26 `queueMicrotask(` calls and 14 latest-wins fields (S9a: 25 and 14; S9b: 24 and 13; S9c: 23 and 13; S9d: 18 and 13; S9e: 14 and 12; S9f: 12 and 11; S9g: 9 and 9; S9h: 7 and 8; S9i: 4 and 6; S9j: 0 and 5; S9k: 0 and 3). Each port onto a Job lowers them; a PR that
 * removes one lowers its baseline here. Raising one is a maintainer gate (ADR 0145 D8). S9e removed four `queueMicrotask(` and `scanSeq`: the scan ids main
 * echoes (the contour's scan and the line diagram's share one source, so a progress report is never taken for the other's) are now handed out by `scanIds()`
 * (effects/lineDiagram.ts), one allocator the two jobs are given, not a counter an effect bumps.
 */
const QUEUE_MICROTASK_BASELINE = 0;
const LATEST_WINS_FIELDS_BASELINE = 3;

test("(d) hand-rolled deferrals in the effects may only go down", () => {
  const n = count(/queueMicrotask\(/g);
  assert.ok(n <= QUEUE_MICROTASK_BASELINE, `${n} queueMicrotask( calls in src/effects.ts and src/effects/*.ts, baseline ${QUEUE_MICROTASK_BASELINE}: an async derivation is a Job (src/effects/job.ts, ADR 0145 D5)`);
});

test("(d) hand-rolled latest-wins counters in the effects may only go down", () => {
  const n = count(/private (?:readonly )?\w+(?:Seq|Token)\b/g);
  assert.ok(n <= LATEST_WINS_FIELDS_BASELINE, `${n} private *Seq/*Token fields in src/effects.ts and src/effects/*.ts, baseline ${LATEST_WINS_FIELDS_BASELINE}: latest-wins is a Job's (src/effects/job.ts, ADR 0145 D5)`);
});

// ---- declared reads --------------------------------------------------------------------------

/** A recording view of `s`: every property read is a dotted path. Typed arrays and other non-plain objects are not wrapped. */
function recording(s: State): { state: State; paths: Set<string> } {
  const paths = new Set<string>();
  const proxies = new WeakMap<object, object>();
  const wrap = (v: unknown, path: string): unknown => {
    if (v === null || typeof v !== "object" || ArrayBuffer.isView(v)) return v;
    const proto = Object.getPrototypeOf(v);
    if (proto !== Object.prototype && proto !== Array.prototype && proto !== null) return v;
    const had = proxies.get(v);
    if (had) return had;
    const p = new Proxy(v, {
      get(target, prop, receiver) {
        const value = Reflect.get(target, prop, receiver);
        if (typeof prop === "symbol") {
          paths.add(`${path}.*`);
          return value;
        }
        const at = path === "" ? prop : `${path}.${/^\d+$/.test(prop) ? "#" : prop}`;
        paths.add(at);
        return typeof value === "function" ? value : wrap(value, at);
      },
      has(target, prop) {
        paths.add(`${path}.*`);
        return Reflect.has(target, prop);
      },
      ownKeys(target) {
        paths.add(`${path}.*`);
        return Reflect.ownKeys(target);
      },
    });
    proxies.set(v, p);
    return p;
  };
  return { state: wrap(s, "") as State, paths };
}

test("(e) the element join's key and run read only the store paths its spec declares", async () => {
  const h = await open(SOLID, SOLID_RESULTS);
  try {
    pickF(h);
    await quiesce(h);
    const spec = elementJoinJob(h.blobs);
    const { state, paths } = recording(h.store.get());
    const key = spec.key(state);
    assert.ok(key, "an element field is picked");
    const v = await spec.run(state, key);
    assert.equal(v.ok, true);
    const declared = spec.reads;
    // A path is declared when a declared read is it or holds it, or when it is a step on the way to one.
    const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
    assert.deepEqual(undeclared, [], `the join reads store paths its spec does not declare: add them to elementJoinJob's reads`);
  } finally {
    h.effects.dispose();
  }
});
