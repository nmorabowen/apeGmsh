// ADR 0145 D5 (S9f): the Hinges card's history is a Job (src/effects/hinges.ts). The properties
// stepRead.test.ts and lineRange.test.ts hold for the step and the line diagram, on one hinged
// element's `hingeSummary`, through the real Effects over a reader whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (the hinge picked in the viewport, the element
//     the menu chose, the card off and on, the phase left and back, the file read again), the
//     plot and the status equal a fresh store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2-3 held reads, only the latest request's
//     history lands; a burst of picks in one tick asks main for the last element only;
// (c) a persistent failure ends `failed` with its reason, nothing is left "loading" at
//     quiescence, and a request that stops being wanted leaves no stale status;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (e) declared reads: the spec's key and run read only the store paths they declare, and
//     `results` (the one read the key does not name) is a replacement that asks afresh;
// (f) no unrelated gesture reads the history again, and a history that landed is not read again
//     for a card turned off and on, or a model read again.
//
// The ratchets are in effects.test.ts. The oracles are the state and its selectors (`hingeViewOf`):
// nothing here reads a private field of the effects; the probe of (e) reads the spec the effects built.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import type { Bridge } from "../../src/effects.ts";
import type { JobSpec } from "../../src/effects/job.ts";
import { hingeHistoryWanted, hingeViewOf } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, tick, until } from "../contour/harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const FILES = [fx("ladruno_hinges3d.h5"), fx("ladruno_hinges3d.ladruno")] as const;
const FBC = "mesh/element/7";
const DBC = "mesh/element/8";
const IMK = "mesh/element/6";

type H = Awaited<ReturnType<typeof opened>>;
type Req = Parameters<H["host"]["readHingeHistory"]>[0];
type Answer = ReturnType<H["host"]["readHingeHistory"]>;

const dispatchAll = (h: H, es: readonly Event[]) => es.forEach((e) => h.store.dispatch(e));
const menu = (element: string): Event => ({ type: "setHinges", element });
const select = (decl: string): Event => ({ type: "select", pick: { decl, at: null, nodes: null } });
const results = (step = 0): Event => ({ type: "setPhase", at: { kind: "results", stage: 0, step } });

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

/** The files opened in a fresh store and fresh effects, on results step 0 with the Hinges card on, plotting `element`. */
async function open(element: string = FBC, events: readonly Event[] = []): Promise<H> {
  const h = await opened(...FILES);
  dispatchAll(h, [results(), { type: "setHinges", on: true }, menu(element), ...events]);
  return h;
}

/** Whether a read of the history shown is still out: the reader's call is not answered, or its answer has not landed. Read off the plot and the reader, never the job's status, so the oracle holds for any producer. */
function busy(h: H): boolean {
  const s = h.store.get();
  const w = hingeHistoryWanted(s);
  if (!w || "refused" in w) return s.hinges.history !== null;
  const hist = s.hinges.history;
  const landed = hist !== null && hist.stage === w.stage && hist.element === w.element;
  return !landed && hingeViewOf(s).notes.every((n) => !n.startsWith("The hinge history was not read"));
}

/** Quiescence: nothing wanted is still out, and every queued landing landed (a few turns of the loop either way: a producer that is slow is not mistaken for one that is done). */
async function quiesce(h: H): Promise<void> {
  for (let round = 0; round < 3; round++) {
    await until(() => !busy(h), "the hinge history to settle");
    await flush();
  }
}

/** What the card, the plot and the status say of the history. */
function observed(s: State) {
  const v = hingeViewOf(s);
  const h = s.hinges.history;
  return {
    job: s.jobs.hingeHistory ?? null,
    stored: h && { stage: h.stage, element: h.element, steps: h.time.length, sum: h.values.reduce((a, b) => a + b, 0) },
    chart: v.chart && { name: v.chart.curve.momentName, moment: [...v.chart.curve.moment], rotation: [...v.chart.curve.rotation], step: v.chart.step, capacity: v.chart.capacity },
    notes: v.notes,
    notice: s.hinges.notice,
  };
}

/** `walk` on fresh effects, then straight to its last state on other fresh effects; both settled. */
async function pathVsFresh(first: string, walk: (h: H) => Promise<void>, last: string = first, fresh: (h: H) => Promise<void> | void = () => undefined) {
  const a = await open(first);
  const b = await open(last);
  try {
    await quiesce(a);
    await walk(a);
    await quiesce(a);
    await fresh(b);
    await quiesce(b);
    return { path: observed(a.store.get()), fresh: observed(b.store.get()) };
  } finally {
    a.effects.dispose();
    b.effects.dispose();
  }
}

/** Hold every read main is asked for: the test answers each when it chooses (really, or with a failure). */
function holding(h: H) {
  const real = h.host.readHingeHistory.bind(h.host);
  const held: { req: Req; answer: (a?: Answer) => void }[] = [];
  h.host.readHingeHistory = ((req: Req) => new Promise<Answer>((resolve) => held.push({ req, answer: (a) => resolve(a ?? real(req)) }))) as unknown as typeof h.host.readHingeHistory;
  return held;
}

/** Count the reads main is asked for; `fault.now` (when set) says how they fail. */
function counting(h: H) {
  const real = h.host.readHingeHistory.bind(h.host);
  const seen = { reads: [] as number[], fault: null as ((req: Req) => Answer | Promise<Answer>) | null };
  h.host.readHingeHistory = ((req: Req) => {
    seen.reads.push(req.element);
    return seen.fault ? seen.fault(req) : real(req);
  }) as typeof h.host.readHingeHistory;
  return seen;
}

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

/** The histories the store held, in order. */
function recorded(h: H) {
  const seen: { stage: number; element: number }[] = [];
  h.store.subscribe((s, prev) => {
    if (s.hinges.history !== prev.hinges.history && s.hinges.history) seen.push({ stage: s.hinges.history.stage, element: s.hinges.history.element });
  });
  return seen;
}

// ---- (a) path independence ------------------------------------------------------------------

test("(a) the element the menu chose, fbc -> dbc -> fbc, equals a fresh run at fbc", async () => {
  const res = await pathVsFresh(FBC, async (h) => {
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    assert.equal(h.store.get().hinges.history?.element, 8, "dbc was read");
    h.store.dispatch(menu(FBC));
  });
  assert.equal(res.fresh.job?.status, "ready");
  assert.ok(res.fresh.chart, "the fresh run plots fbc");
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the hinge picked in the viewport, dbc -> imk -> dbc, equals a fresh run at dbc", async () => {
  const res = await pathVsFresh(FBC, async (h) => {
    h.store.dispatch(select(DBC));
    await quiesce(h);
    h.store.dispatch(select(IMK));
    await quiesce(h);
    h.store.dispatch(select(DBC));
  }, FBC, (h) => h.store.dispatch(select(DBC)));
  assert.equal(res.fresh.stored?.element, 8);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the card off -> on, and the results phase left -> back, equal a fresh run", async () => {
  const off = await pathVsFresh(FBC, async (h) => {
    h.store.dispatch({ type: "setHinges", on: false });
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory, undefined, "nothing wanted: no status stands");
    assert.equal(h.store.get().hinges.history, null, "and no history for a card that is off");
    h.store.dispatch({ type: "setHinges", on: true });
  });
  assert.equal(off.fresh.job?.status, "ready");
  assert.deepEqual(off.path, off.fresh, "card off -> on");
  const phase = await pathVsFresh(FBC, async (h) => {
    h.store.dispatch({ type: "setPhase", at: { kind: "mesh" } });
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory, undefined);
    h.store.dispatch(results());
  });
  assert.deepEqual(phase.path, phase.fresh, "phase left -> back");
});

test("(a) the end and the axis (the card's own choices) and the step on screen do not change what is read or shown beyond the plot", async () => {
  const res = await pathVsFresh(FBC, async (h) => {
    dispatchAll(h, [{ type: "setHinges", end: "j" }, results(7)]);
    await quiesce(h);
    dispatchAll(h, [{ type: "setHinges", end: "i" }, results(0)]);
  });
  assert.ok(res.fresh.chart);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the file read again equals a fresh run at the same element, and reads the history again once", async () => {
  const h = await open(FBC);
  const f = await open(FBC);
  try {
    await quiesce(h);
    await quiesce(f);
    const seen = counting(h);
    assert.ok(await h.effects.openResults(FILES[1]));
    h.store.dispatch(results());
    await quiesce(h);
    assert.deepEqual(seen.reads, [7], "the file read again reads the element's history again, once");
    assert.deepEqual(observed(h.store.get()), observed(f.store.get()));
  } finally {
    h.effects.dispose();
    f.effects.dispose();
  }
});

// ---- (b) latest wins ------------------------------------------------------------------------

const ELEMENT_ID: Record<string, number> = { [FBC]: 7, [DBC]: 8, [IMK]: 6 };
for (const els of [[FBC, DBC], [FBC, DBC, IMK], [FBC, DBC, FBC]] as const) {
  const latest = els.at(-1)!;
  const asked = els.slice(1).filter((e, i, all) => e !== els[0] && all.indexOf(e) === i);
  for (const order of permutations(asked.map((_, i) => i))) {
    test(`(b) latest wins: elements asked ${els.map((e) => ELEMENT_ID[e]).join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const h = await open(els[0]);
      try {
        await quiesce(h);
        const held = holding(h);
        const seen = recorded(h);
        for (const e of els.slice(1)) {
          h.store.dispatch(menu(e));
          await flush();
        }
        // A pick back to the element on screen is served from the one entry; the others were asked once each.
        assert.equal(held.length, asked.length, `one read per element asked: ${JSON.stringify(held.map((x) => x.req.element))}`);
        for (const i of order) {
          held[i]?.answer();
          await flush();
        }
        await quiesce(h);
        const s = h.store.get();
        assert.equal(s.jobs.hingeHistory?.status, "ready");
        assert.equal(s.hinges.history?.element, ELEMENT_ID[latest]);
        assert.ok(seen.every((x) => x.element === ELEMENT_ID[latest]), `only the latest request lands: ${JSON.stringify(seen)}`);
        const fresh = await open(latest);
        try {
          await quiesce(fresh);
          assert.deepEqual(observed(s), observed(fresh.store.get()));
        } finally {
          fresh.effects.dispose();
        }
      } finally {
        h.effects.dispose();
      }
    });
  }
}

test("(b) a read superseded and answered with a failure is not asked again, and never shows", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FBC);
  try {
    await quiesce(h);
    const held = holding(h);
    h.store.dispatch(menu(DBC));
    await flush();
    h.store.dispatch(menu(IMK));
    await flush();
    assert.equal(held.length, 2);
    held[0]!.answer({ ok: false, seq: held[0]!.req.seq, error: "gone" } as Awaited<Answer>);
    await flush();
    assert.equal(held.length, 2, "a superseded read that failed is not tried again");
    assert.equal(h.store.get().jobs.hingeHistory?.status, "loading", "and it did not settle the request shown");
    held[1]!.answer();
    await quiesce(h);
    assert.equal(h.store.get().hinges.history?.element, 6);
    assert.deepEqual(hingeViewOf(h.store.get()).notes, []);
  } finally {
    h.effects.dispose();
  }
});

test("(b) a read asked, then not wanted, never lands: no status is left loading, and it is asked afresh when wanted again", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const held = holding(h);
    h.store.dispatch(menu(DBC));
    await flush();
    assert.equal(held.length, 1);
    assert.equal(h.store.get().jobs.hingeHistory?.status, "loading");
    h.store.dispatch({ type: "setHinges", on: false });
    await flush();
    assert.equal(h.store.get().jobs.hingeHistory, undefined, "no stale loading status for a card that is off");
    held[0]!.answer();
    await flush();
    assert.equal(h.store.get().hinges.history, null, "the stopped read never lands");
    assert.equal(h.store.get().jobs.hingeHistory, undefined);
    h.store.dispatch({ type: "setHinges", on: true });
    await flush();
    assert.equal(held.length, 2, "asked afresh");
    held[1]!.answer();
    await quiesce(h);
    assert.equal(h.store.get().hinges.history?.element, 8);
  } finally {
    h.effects.dispose();
  }
});

test("(b) a burst of picks in one tick asks main for the last element only", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    // Ends where it began: the history on screen is the last one wanted, and main is asked for nothing.
    for (const e of [DBC, IMK, FBC, DBC, IMK, FBC]) h.store.dispatch(menu(e));
    await quiesce(h);
    assert.deepEqual(seen.reads, [], "fbc is shown already, and every other pick was left before main was asked");
    assert.equal(h.store.get().hinges.history?.element, 7);
    // Ends elsewhere: that element only.
    for (const e of [DBC, IMK, FBC, DBC]) h.store.dispatch(menu(e));
    await quiesce(h);
    assert.deepEqual(seen.reads, [8], "one read, of the last pick");
    assert.equal(h.store.get().hinges.history?.element, 8);
  } finally {
    h.effects.dispose();
  }
});

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) a read main refuses ends failed with its reason, never loading, and asked again later it is tried again", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    seen.fault = (req) => ({ ok: false, seq: req.seq, error: "truncated history" }) as Awaited<Answer>;
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    const s = h.store.get();
    const w = hingeHistoryWanted(s) as { key: string };
    assert.deepEqual(s.jobs.hingeHistory, { key: w.key, status: "failed", reason: "truncated history" });
    assert.equal(s.hinges.history, null);
    const v = hingeViewOf(s);
    assert.equal(v.chart, null);
    assert.deepEqual(v.notes, ["The hinge history was not read: truncated history"]);
    assert.deepEqual(seen.reads, [8], "one try: a refusal is the request's outcome");
    // The failure stands for its key; another key, and back, is a fresh run.
    seen.fault = null;
    h.store.dispatch(menu(FBC));
    await quiesce(h);
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory?.status, "ready");
    assert.deepEqual(hingeViewOf(h.store.get()).notes, [], "the failure is forgotten with its key: no stale note");
    assert.ok(hingeViewOf(h.store.get()).chart);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a read that throws is the same, and a history that cannot be read does not hide the others", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    seen.fault = () => Promise.reject(new RangeError("door closed")) as unknown as Answer;
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory?.status, "failed");
    assert.deepEqual(hingeViewOf(h.store.get()).notes, ["The hinge history was not read: door closed"]);
    assert.deepEqual(seen.reads, [8]);
  } finally {
    h.effects.dispose();
  }
});

test("(c) a build whose bridge has no hinge history door fails the key with its reason, never loading", async () => {
  const h = await opened(...FILES, { bridge: { readHingeHistory: undefined } as Partial<Bridge> });
  try {
    dispatchAll(h, [results(), { type: "setHinges", on: true }, menu(FBC)]);
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory?.status, "failed");
    assert.match(hingeViewOf(h.store.get()).notes.join("|"), /no hinge history read/);
  } finally {
    h.effects.dispose();
  }
});

// ---- (d) a transient failure, then a request that never lands ---------------------------------

test("(d) A fails once, B is asked and never lands, then A equals a fresh run at A", async () => {
  const h = await opened(...FILES);
  const f = await open(FBC);
  try {
    const real = h.host.readHingeHistory.bind(h.host);
    const seen = counting(h);
    let n = 0;
    seen.fault = (req) => (n++ === 0 ? ({ ok: false, seq: req.seq, error: "transient" } as Awaited<Answer>) : real(req));
    dispatchAll(h, [results(), { type: "setHinges", on: true }, menu(FBC)]);
    await quiesce(h);
    assert.equal(h.store.get().jobs.hingeHistory?.status, "failed");
    // B is asked and held forever.
    const held: Req[] = [];
    const counted = h.host.readHingeHistory;
    h.host.readHingeHistory = ((req: Req) => (req.element === 8 ? (held.push(req), new Promise(() => undefined)) : counted(req))) as unknown as typeof h.host.readHingeHistory;
    h.store.dispatch(menu(DBC));
    await flush();
    assert.equal(held.length, 1, "B was asked");
    h.store.dispatch(menu(FBC));
    await quiesce(h);
    await quiesce(f);
    assert.deepEqual(observed(h.store.get()), observed(f.store.get()));
    assert.equal(h.store.get().jobs.hingeHistory?.status, "ready");
  } finally {
    h.effects.dispose();
    f.effects.dispose();
  }
});

// ---- (e) declared reads ----------------------------------------------------------------------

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

test("(e) the hinge history's key and run read only the store paths its spec declares", async () => {
  const { hingeHistoryJob } = (await import("../../src/effects/hinges.ts")) as { hingeHistoryJob: (b: Bridge) => JobSpec<unknown> };
  const h = await open(FBC);
  try {
    await quiesce(h);
    const spec = hingeHistoryJob({ readHingeHistory: async (req: Req) => h.host.readHingeHistory(req) } as unknown as Bridge);
    // Every way the element is chosen: the menu, a pick, a selection of declarations; and a wanted read that does not join.
    const states: State[] = [h.store.get()];
    for (const e of [select(DBC), menu(IMK), { type: "setHinges", end: "j" } as Event, { type: "setPhase", at: { kind: "mesh" } } as Event]) {
      h.store.dispatch(e);
      states.push(h.store.get());
    }
    const paths = new Set<string>();
    for (const s of states) {
      const rec = recording(s);
      const key = spec.key(rec.state);
      if (key !== null) await spec.run(rec.state, key);
      rec.paths.forEach((p) => paths.add(p));
    }
    assert.ok(paths.size > 5, "the probe saw the reads");
    const declared = spec.reads;
    // A path is declared when a declared read is it or holds it, or when it is a step on the way to one.
    const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
    assert.deepEqual(undeclared, [], `the history reads store paths its spec does not declare: add them to hingeHistoryJob's reads`);
  } finally {
    h.effects.dispose();
  }
});

// ---- (f) no unrelated gesture reads again ------------------------------------------------------

test("(f) the step, the end, the axis, the colouring, the size and a pick of the same element read nothing again", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    dispatchAll(h, [results(5), { type: "setHinges", end: "j" }, { type: "setHinges", axis: "y" }, { type: "setHinges", colorBy: "moment" }, { type: "setHinges", size: 9 }, select(FBC), select(FBC), results(11)]);
    await quiesce(h);
    assert.deepEqual(seen.reads, [], "none of them is a different history");
    assert.equal(h.store.get().jobs.hingeHistory?.status, "ready");
    assert.ok(hingeViewOf(h.store.get()).chart);
  } finally {
    h.effects.dispose();
  }
});

test("(f) a card turned off and on again shows the history that landed without asking main", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    const before = observed(h.store.get());
    dispatchAll(h, [{ type: "setHinges", on: false }]);
    await quiesce(h);
    dispatchAll(h, [{ type: "setHinges", on: true }]);
    await quiesce(h);
    assert.deepEqual(seen.reads, [], "the history that landed is kept for its key");
    assert.deepEqual(observed(h.store.get()), before);
  } finally {
    h.effects.dispose();
  }
});

test("(f) a model read again shows the history that landed again, without asking main", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    assert.ok(hingeViewOf(h.store.get()).chart, "the plot is up");
    // The model read again drops the plot with its outcome (the reducer); the history is shown again from the one entry.
    assert.ok(await h.effects.open(FILES[0]));
    await quiesce(h);
    assert.ok(hingeViewOf(h.store.get()).chart, "the plot is back");
    assert.deepEqual(seen.reads, [], "and main was not asked");
  } finally {
    h.effects.dispose();
  }
});

test("(c) main's guard refusing (seq -1) fails the key with its reason, not a mismatched echo", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    seen.fault = () => ({ ok: false, seq: -1, error: "request refused by main" }) as Awaited<Answer>;
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    assert.deepEqual(hingeViewOf(h.store.get()).notes, ["The hinge history was not read: request refused by main"]);
  } finally {
    h.effects.dispose();
  }
});

test("(f) fbc -> dbc -> fbc reads the history again: the one entry holds the last that landed", async () => {
  const h = await open(FBC);
  try {
    await quiesce(h);
    const seen = counting(h);
    h.store.dispatch(menu(DBC));
    await quiesce(h);
    h.store.dispatch(menu(FBC));
    await quiesce(h);
    assert.deepEqual(seen.reads, [8, 7]);
  } finally {
    h.effects.dispose();
  }
});
