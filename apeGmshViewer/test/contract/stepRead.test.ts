// ADR 0145 D5 (S9b): the results step read is a Job (src/effects/step.ts). The four
// properties test/contract/effects.test.ts holds for the element join, on the step the
// phase names, through the real Effects over a reader whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (steps 3 -> 7 -> 3, and across stages),
//     the step's state (`resultStep` and the data `currentStep()` serves) equals a fresh
//     store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2-3 held reads, only the latest
//     request's outcome lands (no `ready` for any other step ever reaches the store);
// (c) a persistent read failure ends `failed` with its reason, never `loading`, and the
//     timeline says so; a read that throws is the same;
// (e) declared reads: the step job's key and run read only the store paths its spec
//     declares (the probe ADR 0145 D2 asks for, on a job).
//
// (d), the ratchets, are in effects.test.ts. The oracles are the state and what the
// effects serve; nothing here reads a private field of the effects.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import type { Bridge } from "../../src/effects.ts";
import { timelineOf } from "../../src/state/selectors/timeline.ts";
import type { State } from "../../src/state/types.ts";
import { harness, opened, tick, until } from "../contour/harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const HINGES = [fx("ladruno_hinges3d.h5"), fx("ladruno_hinges3d.ladruno")] as const;
const STAGED = [fx("contour_staged.h5"), fx("contour_staged.results.h5")] as const;

type H = ReturnType<typeof harness>;
type Answer = Awaited<ReturnType<H["host"]["readStep"]>>;
type Req = Parameters<H["host"]["readStep"]>[0];

/** Hold every step read: the test answers each when it chooses (really, or with a failure). */
function holding(h: H) {
  const real = h.host.readStep.bind(h.host);
  const held: { req: Req; answer: (a?: Answer) => void }[] = [];
  h.host.readStep = (req: Req) => new Promise<Answer>((resolve) => held.push({ req, answer: (a) => resolve(a ?? real(req)) })) as unknown as Answer;
  return held;
}

/** Every read answered at once from the real reader unless `fault.now` says how it fails. */
function faulting(h: H) {
  const fault: { now: ((req: Req) => Answer | Promise<Answer>) | null } = { now: null };
  const real = h.host.readStep.bind(h.host);
  h.host.readStep = (req: Req) => (fault.now ? (fault.now(req) as Answer) : real(req));
  return fault;
}

const at = (h: H, stage: number, step: number) => h.store.dispatch({ type: "setPhase", at: { kind: "results", stage, step } });
const goto = (h: H, step: number) => h.store.dispatch({ type: "setResultStep", step });

async function flush() {
  for (let i = 0; i < 6; i++) await tick();
}

/** Quiescence: no step read loading, and every queued landing landed. */
async function quiesce(h: H) {
  await until(() => h.store.get().resultStep?.status !== "loading" && h.store.get().resultStep !== null, "the step read to settle");
  await flush();
}

/** The step's observable state: the slot every selector reads, and the data the effects serve for it. */
function stepState(h: H) {
  const d = h.effects.currentStep();
  return {
    resultStep: h.store.get().resultStep,
    data: d && { stage: d.stage, step: d.step, element: d.element, nodal: Object.fromEntries(Object.entries(d.nodal).map(([k, v]) => [k, [...v]])) },
  };
}

async function open(model: string, results: string): Promise<H> {
  const h = await opened(model, results);
  return h;
}

/** `walk` on fresh effects, then straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(files: readonly [string, string], walk: (h: H) => Promise<void>, fresh: (h: H) => void) {
  const a = await open(...files);
  const b = await open(...files);
  try {
    await walk(a);
    await quiesce(a);
    fresh(b);
    await quiesce(b);
    return { path: stepState(a), fresh: stepState(b) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
}

// ---- (a) path independence ------------------------------------------------------------------

test("(a) step 3 -> 7 -> 3 equals a fresh run at step 3", async () => {
  const r = await pathVsFresh(
    HINGES,
    async (h) => {
      at(h, 0, 3);
      await quiesce(h);
      goto(h, 7);
      await quiesce(h);
      goto(h, 3);
    },
    (h) => at(h, 0, 3),
  );
  assert.equal(r.fresh.resultStep?.status, "ready");
  assert.equal(r.fresh.data?.step, 3);
  assert.deepEqual(r.path, r.fresh);
});

test("(a) stage 0 step 2 -> stage 1 step 1 -> stage 0 step 2 equals a fresh run at stage 0 step 2 (the one entry holds stage 1)", async () => {
  const r = await pathVsFresh(
    STAGED,
    async (h) => {
      at(h, 0, 2);
      await quiesce(h);
      at(h, 1, 1);
      await quiesce(h);
      at(h, 0, 2);
    },
    (h) => at(h, 0, 2),
  );
  assert.equal(r.fresh.data?.stage, 0);
  assert.deepEqual(r.path, r.fresh);
});

test("(a) A -> B -> A without a settle at B (B asked, never answered) equals a fresh run at A", async () => {
  const r = await pathVsFresh(
    HINGES,
    async (h) => {
      at(h, 0, 3);
      await quiesce(h);
      goto(h, 7);
      goto(h, 3);
    },
    (h) => at(h, 0, 3),
  );
  assert.deepEqual(r.path, r.fresh);
});

test("(a) a read that fails, then clears, then A again after B equals a fresh run at A: no failure outlives its request", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const fault: { h: ReturnType<typeof faulting> | null } = { h: null };
  const r = await pathVsFresh(
    HINGES,
    async (h) => {
      fault.h = faulting(h);
      fault.h.now = (req) => ({ ok: false, seq: req.seq, error: "disk read fault" }) as Answer;
      at(h, 0, 3);
      await until(() => h.store.get().resultStep?.status === "failed", "the failed read");
      fault.h.now = null;
      goto(h, 7);
      await quiesce(h);
      goto(h, 3);
    },
    (h) => at(h, 0, 3),
  );
  assert.equal(r.fresh.resultStep?.status, "ready");
  assert.deepEqual(r.path, r.fresh);
});

// ---- (b) latest wins ------------------------------------------------------------------------

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

for (const steps of [
  [1, 2],
  [1, 2, 3],
  [1, 2, 1],
]) {
  const latest = steps.at(-1)!;
  const distinct = new Set(steps).size;
  for (const order of permutations(Array.from({ length: distinct }, (_, i) => i))) {
    test(`(b) latest wins: asked steps ${steps.join(" -> ")}, reads answered in order ${order.join(",")}`, async () => {
      const h = await open(...HINGES);
      try {
        const held = holding(h);
        const ready: number[] = [];
        h.store.subscribe((s, prev) => {
          if (s.resultStep !== prev.resultStep && s.resultStep?.status === "ready") ready.push(s.resultStep.step);
        });
        at(h, 0, steps[0]!);
        await flush();
        for (const k of steps.slice(1)) {
          goto(h, k);
          await flush();
        }
        // A step asked again while its read is out waits on that read: 1 -> 2 -> 1 makes two reads.
        assert.equal(held.length, distinct, `one read per distinct step: ${JSON.stringify(held.map((x) => x.req.step))}`);
        for (const i of order) {
          held[i]?.answer();
          await flush();
        }
        const s = h.store.get();
        assert.equal(s.resultStep?.status, "ready");
        assert.equal(s.resultStep?.step, latest);
        assert.equal(h.effects.currentStep()?.step, latest, "the data served is the latest request's");
        assert.deepEqual(ready, [latest], `only the latest request lands: ${JSON.stringify(ready)}`);
      } finally {
        h.effects.dispose();
      }
    });
  }
}

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) a persistent read failure ends failed with its reason, never loading, and the timeline says so", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(...HINGES);
  try {
    const fault = faulting(h);
    fault.now = (req) => ({ ok: false, seq: req.seq, error: "truncated dataset" }) as Answer;
    at(h, 0, 4);
    await quiesce(h);
    const s = h.store.get();
    assert.equal(s.resultStep?.status, "failed");
    assert.equal(s.resultStep?.error, "truncated dataset");
    assert.equal(h.effects.currentStep(), null, "no data for a step that failed");
    assert.equal(timelineOf(s)?.fetch, "failed: truncated dataset");
    // The same key asked again (a card toggled and back) is tried again, as a fresh run would be.
    fault.now = null;
    goto(h, 5);
    await quiesce(h);
    goto(h, 4);
    await quiesce(h);
    assert.equal(h.store.get().resultStep?.status, "ready");
  } finally {
    h.effects.dispose();
  }
});

test("(c) a reader that throws, and one that answers another request, are failed reads with a reason", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(...HINGES);
  const real = h.host.readStep.bind(h.host);
  try {
    const fault = faulting(h);
    fault.now = () => Promise.reject(new RangeError("ipc channel closed")) as unknown as Answer;
    at(h, 0, 4);
    await quiesce(h);
    assert.deepEqual({ status: h.store.get().resultStep?.status, error: h.store.get().resultStep?.error }, { status: "failed", error: "ipc channel closed" });
    fault.now = (req) => ({ ...(real({ ...req }) as Answer), seq: req.seq + 1000 }) as Answer;
    goto(h, 5);
    await quiesce(h);
    assert.equal(h.store.get().resultStep?.status, "failed");
    assert.match(h.store.get().resultStep?.error ?? "", /answered request/);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a build with no results reader fails the step with that reason", async () => {
  const h = harness();
  // Only the step door is missing.
  const bridge = (h.effects as unknown as { bridge: Partial<Bridge> }).bridge;
  assert.ok(bridge);
  assert.ok(await h.effects.open(HINGES[0]));
  assert.ok(await h.effects.openResults(HINGES[1]));
  delete bridge.readResultsStep;
  try {
    at(h, 0, 1);
    await quiesce(h);
    assert.deepEqual({ status: h.store.get().resultStep?.status, error: h.store.get().resultStep?.error }, { status: "failed", error: "this build has no results reader" });
  } finally {
    h.effects.dispose();
  }
});

// ---- (e) declared reads ---------------------------------------------------------------------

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
        const here = path === "" ? prop : `${path}.${/^\d+$/.test(prop) ? "#" : prop}`;
        paths.add(here);
        return typeof value === "function" ? value : wrap(value, here);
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

test("(e) the step job's key and run read only the store paths its spec declares", async () => {
  const { stepJob } = await import("../../src/effects/step.ts");
  const h = await open(...HINGES);
  try {
    // Every card that adds a read, and an element contour, on one stage that has them.
    for (const e of [
      { type: "setHinges", on: true },
      { type: "setSprings", on: true },
      { type: "setPrincipal", on: true },
      { type: "setCracks", on: true },
      { type: "setGaussPoints", on: true },
      { type: "setColourBy", by: "contour" },
    ] as const) {
      h.store.dispatch(e as never);
    }
    at(h, 0, 2);
    await quiesce(h);
    const bridge = { readResultsStep: async (req: Req) => h.host.readStep(req) } as unknown as Bridge;
    const spec = stepJob(h.store, h.blobs, bridge);
    const { state, paths } = recording(h.store.get());
    const key = spec.key(state);
    assert.ok(key, "a results step is shown");
    const v = await spec.run(state, key);
    assert.equal(v.step, 2);
    const declared = spec.reads;
    // A path is declared when a declared read is it or holds it, or when it is a step on the way to one.
    const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
    assert.deepEqual(undeclared, [], "the step read reads store paths its spec does not declare: add them to stepJob's reads");
    for (const p of spec.invalidatedBy ?? []) assert.ok(declared.includes(p), `${p} invalidates the kept value, so it is a declared read`);
  } finally {
    h.effects.dispose();
  }
});

test("(e) the key follows the declared reads only: a contour scan or range update does not read the step again", async () => {
  const h = await open(...HINGES);
  try {
    const calls: number[] = [];
    const real = h.host.readStep.bind(h.host);
    h.host.readStep = (req: Req) => (calls.push(req.step), real(req));
    at(h, 0, 2);
    await quiesce(h);
    const n = calls.length;
    assert.equal(n, 1);
    const jobKey = h.store.get().resultStep?.key;
    h.store.dispatch({ type: "setContourUnits", unit: "kN" } as never);
    h.store.dispatch({ type: "setNodeSize", size: 3, auto: false });
    await flush();
    assert.equal(calls.length, n, "no read for an event that changes nothing the key names");
    assert.equal(h.store.get().resultStep?.key, jobKey);
  } finally {
    h.effects.dispose();
  }
});

// ---- invalidatedBy ----------------------------------------------------------------------------

test("(a) the results file read again is read again for the same key; the model read again, with the same key, is not", async () => {
  const h = await open(...HINGES);
  try {
    const calls: number[] = [];
    const real = h.host.readStep.bind(h.host);
    h.host.readStep = (req: Req) => (calls.push(req.step), real(req));
    at(h, 0, 2);
    await quiesce(h);
    const first = h.effects.currentStep();
    assert.ok(first);
    assert.equal(calls.length, 1);
    // `results` is the key's one invalidating read: its replacement never serves the old data.
    assert.ok(await h.effects.openResults(HINGES[1]));
    await quiesce(h);
    await until(() => h.effects.currentStep() !== null && h.effects.currentStep() !== first, "the step read again from the new index");
    assert.equal(calls.length, 2, "one more read for the results read again");
    const second = h.effects.currentStep();
    // The model read again changes `decls`, which the key already names (the plane digest, when it matters): the same key is not a new read.
    assert.ok(await h.effects.open(HINGES[0]));
    await quiesce(h);
    await flush();
    assert.equal(calls.length, 2, "the model read again does not read the step again");
    assert.equal(h.effects.currentStep(), second, "and the data kept is still served");
  } finally {
    h.effects.dispose();
  }
});

test("(a) a step served from the one entry is served once its status lands, never before (A, B held, A again)", async () => {
  const h = await open(...HINGES);
  try {
    at(h, 0, 3);
    await quiesce(h);
    const first = h.effects.currentStep();
    assert.ok(first);
    const fault = faulting(h);
    fault.now = () => new Promise<Answer>(() => undefined) as unknown as Answer;
    goto(h, 7);
    await flush();
    assert.equal(h.effects.currentStep(), null);
    const seen: (unknown | null)[] = [];
    h.store.subscribe((s) => {
      if (s.resultStep?.status === "loading") seen.push("loading");
      else seen.push(h.effects.currentStep());
    });
    goto(h, 3);
    await flush();
    assert.equal(seen[0], null, "in the pass that asks A again, its data is not served: its status has not landed");
    assert.equal(h.effects.currentStep(), first, "and once it lands, the one entry's data is");
  } finally {
    h.effects.dispose();
  }
});
