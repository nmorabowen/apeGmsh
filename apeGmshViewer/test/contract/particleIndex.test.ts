// ADR 0145 D5 (S9h): the particle index read is a Job (src/effects/particles.ts `particleIndexJob`): the index the
// set calls for, the results' particle stages or the seeded set read whole, with the read generation and the
// seeded set the three particle jobs (S9g) read from what it landed. The properties particles.test.ts holds for
// the frame, picks and history, here for the index, through the real Effects over the fork's particle fixtures
// (tests/fixtures/mpm, read by main's own reader) whose doors the test holds, counts and faults.
//
// This file asks the effects and the state only (the files opened, the particles the state holds, the frame
// drawn, the doors main was asked), so it runs unchanged on the effects before the port: which of it is red there
// is behaviour the port changed. What reads the new spec itself is in particleIndexSpec.test.ts.
//
// (a) path independence: A -> B -> A (another results file, the seeded set, the file closed, the file read
//     again) equals a fresh store and effects that went straight to A;
// (b) latest wins: under every completion order of 2 and 3 held index reads, only the latest request's index lands;
// (c) a persistent failure ends failed with its reason in one try and stands while its file holds; a door the
//     bridge lacks, one that throws, and a file that changed on disk are the same;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (f) no unrelated gesture reads again: the look, the output, the picks, and (a seeded set) the results read again;
// (g) a burst in one tick asks main for the last index only;
// (l) closing the particles: a read still out never lands, nothing is left loading, and what was read is not kept.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import v8 from "node:v8";
import vm from "node:vm";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge, type FrameTarget } from "../../src/effects.ts";
import { particleFrameKey } from "../../src/effects/particles.ts";
import { readParticleSet, ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import type { ParticleFrame } from "../../src/renderer/particles.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { Event, State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
const ALL = repo("tests/fixtures/mpm/particles_v1m2.ladruno");
const MIXED = repo("tests/fixtures/mpm/particles_mixed_v1m2.ladruno");
const QUAD = repo("tests/fixtures/ladruno/quad2d.ladruno");
const SET = repo("tests/fixtures/mpm/particle_set_v1.h5");

interface OpenedSet {
  model: null;
  geometry: null;
  results: string | null;
  particles: string | null;
}
const files = (results: string | null, particles: string | null = null): OpenedSet => ({ model: null, geometry: null, results, particles });
const A = files(ALL);
const B = files(MIXED);
const SEEDED = files(null, SET);
const CLOSED = files(null);

type Door = "idx" | "set" | "out";
type Held = { args: unknown[]; answer: (a?: unknown) => void };

// Taking arrays through a WeakRef tells whether anything kept them: `gc` is the engine's, made reachable here.
v8.setFlagsFromString("--expose-gc");
const gc = vm.runInNewContext("gc") as () => void;
const sleep = (ms: number) => new Promise((x) => setTimeout(x, ms));

/** A fresh store and effects over main's own reader, whose index doors the test can hold, count and fault. */
function rig(opts: { record?: boolean; noDoors?: Door[]; watch?: WeakRef<object>[]; extra?: Record<string, unknown> } = {}) {
  const store = new Store();
  const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
  const frames: (ParticleFrame | null)[] = [];
  const seen: Record<Door, unknown[][]> = { idx: [], set: [], out: [] };
  const held: Record<Door, Held[]> = { idx: [], set: [], out: [] };
  const hold: Record<Door, boolean> = { idx: false, set: false, out: false };
  const fault: Record<Door, ((...args: never[]) => unknown) | null> = { idx: null, set: null, out: null };
  const door = (d: Door, real: (...args: never[]) => unknown) => (...args: never[]) => {
    seen[d].push(args);
    if (fault[d]) return Promise.resolve(fault[d]!(...args));
    if (hold[d]) return new Promise((resolve) => held[d].push({ args, answer: (a) => resolve(a ?? real(...args)) }));
    return Promise.resolve(real(...args));
  };
  const watch = <T,>(res: T): T => {
    const positions = (res as { positions?: Float64Array }).positions;
    if (opts.watch && positions) opts.watch.push(new WeakRef(positions));
    return res;
  };
  const bridge: Record<string, unknown> = {
    openModel: async () => ({ ok: false, error: "no model in this test" }),
    openResults: (path: string) => host.open(path),
    particleIndex: door("idx", (path: string) => host.particleIndex(path) as never),
    particleSet: door("set", () => readParticleSet(H5, h5wasm.ready, SET).then(watch) as never),
    readParticleOutput: door("out", (r: Parameters<ResultsHost["readParticleOutput"]>[0]) => watch(host.readParticleOutput(r)) as never),
    readParticlePick: (r: Parameters<ResultsHost["readParticlePick"]>[0]) => Promise.resolve(host.readParticlePick(r)),
    readParticleHistory: (r: Parameters<ResultsHost["readParticleHistory"]>[0]) => Promise.resolve(host.readParticleHistory(r)),
    ...opts.extra,
  };
  for (const d of opts.noDoors ?? []) delete bridge[{ idx: "particleIndex", set: "particleSet", out: "readParticleOutput" }[d]];
  const effects = new Effects(store, new BlobStore(), bridge as unknown as Bridge);
  const target: FrameTarget = { frameTo: () => {}, showParticles: (f) => void (opts.record === false ? undefined : frames.push(f)) };
  effects.setFrameTarget(target);
  effects.setThemeTarget({ documentElement: { style: { setProperty() {} }, dataset: {}, setAttribute() {} }, getElementById: () => ({}) } as unknown as Document);
  return { store, host, effects, frames, seen, held, hold, fault, dispatch: (...es: Event[]) => es.forEach((e) => store.dispatch(e)) };
}
type R = ReturnType<typeof rig>;

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000 && !cond(); i++) await sleep(5);
  assert.ok(cond(), what);
}

/** The particles read and drawn: ready, and the frame the state names is the one the store holds ready. */
function drawn(s: State): boolean {
  const p = s.particles;
  if (p?.status !== "ready") return false;
  const key = particleFrameKey(s);
  return key === null || (p.frame?.status === "ready" && p.frame.key === key);
}

/** Quiescence: the particles are drawn, and every queued landing landed (a few turns of the loop either way). */
async function settle(r: R): Promise<void> {
  for (let round = 0; round < 3; round++) {
    await until(() => drawn(r.store.get()), `the particles did not settle: ${JSON.stringify(r.store.get().particles?.status)} ${JSON.stringify(r.store.get().particles?.error)}`);
    await flush();
  }
}

async function open(set: OpenedSet, opts: Parameters<typeof rig>[0] = {}): Promise<R> {
  const r = rig(opts);
  r.effects.openSet(set);
  await settle(r);
  return r;
}

function done(...rs: R[]) {
  for (const r of rs) {
    r.effects.dispose();
    r.host.close();
  }
}

/** What the frame drawn last says, without what is the effects' own (the camera fit, the generation in the stage key). */
function frameOf(f: ParticleFrame | null) {
  if (f === null) return null;
  const { fit: _fit, stageKey: _stageKey, ...rest } = f;
  return { ...rest, positions: Array.from(rest.positions), ids: Array.from(rest.ids), scalar: rest.scalar && Array.from(rest.scalar), rgb: rest.rgb && Array.from(rest.rgb) };
}

/** What the state and the viewport say of the particles read. */
function observed(r: R) {
  return { particles: r.store.get().particles, frame: frameOf(r.frames.at(-1) ?? null) };
}

/** The index doors main was asked, as (door, file) in the order asked. */
const asked = (r: R) => [...r.seen.idx.map((a) => ["idx", a[0]]), ...r.seen.set.map(() => ["set", null])];

function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

// ---- (a) path independence ------------------------------------------------------------------

/** `walk` on effects that opened `A`, then straight to `end` on other fresh effects; both settled. */
async function walkVsFresh(walk: (r: R) => Promise<void>, end: OpenedSet = A) {
  const a = await open(A);
  const b = await open(end);
  try {
    await walk(a);
    await settle(a);
    return { path: observed(a), fresh: observed(b), a };
  } finally {
    done(a, b);
  }
}

test("(a) the results' particles, A -> another results file -> A, equal a fresh run at A; the particles of A stay while the other file is read", async () => {
  const res = await walkVsFresh(async (r) => {
    // The results being read (the other file has no state yet) hold the particles as they are: they never close and open again.
    const closes: number[] = [];
    r.store.subscribe((s) => void (s.particles === null && closes.push(1)));
    r.effects.openSet(B);
    await until(() => r.store.get().particles?.path === MIXED && r.store.get().particles?.status === "ready", "the other file's particles opened");
    assert.equal(r.store.get().particles!.stages[0]!.id, "stage_1");
    assert.deepEqual(closes, [], "A's particles were held until the other file's replaced them");
    r.effects.openSet(A);
  });
  assert.equal(res.fresh.particles?.stages[0]?.id, "stage_0");
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the results' particles, A -> the seeded set -> A, and A -> closed -> A, equal a fresh run at A", async () => {
  const seeded = await walkVsFresh(async (r) => {
    r.effects.openSet(SEEDED);
    await until(() => r.store.get().particles?.source === "set" && r.store.get().particles?.status === "ready", "the seeded set opened");
    r.effects.openSet(A);
  });
  assert.deepEqual(seeded.path, seeded.fresh);
  const closed = await walkVsFresh(async (r) => {
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().particles === null, "the particles closed");
    assert.equal(r.frames.at(-1), null, "nothing is drawn once they are closed");
    r.effects.openSet(A);
  });
  assert.deepEqual(closed.path, closed.fresh);
});

test("(a) the seeded set, then another file and back, equals a fresh run at the set: no door asked beyond the set's", async () => {
  const a = await open(SEEDED);
  const b = await open(SEEDED);
  try {
    a.effects.openSet(A);
    await until(() => a.store.get().particles?.source === "results" && drawn(a.store.get()), "the results' particles opened");
    a.effects.openSet(SEEDED);
    await settle(a);
    assert.deepEqual(observed(a), observed(b));
    assert.equal(a.seen.set.length, 2, "the set is read once each time it is opened");
  } finally {
    done(a, b);
  }
});

test("(a) the seeded set, closed and opened again, equals a fresh run at the set, and is read again (its arrays are not kept)", async () => {
  const a = await open(SEEDED);
  const b = await open(SEEDED);
  try {
    a.effects.openSet(CLOSED);
    await until(() => a.store.get().particles === null, "closed");
    await flush();
    a.effects.openSet(SEEDED);
    await settle(a);
    assert.deepEqual(observed(a), observed(b));
    assert.equal(a.seen.set.length, 2, "read again, as a fresh run at the set would");
  } finally {
    done(a, b);
  }
});

test("(a) the seeded set, then results asked and begun, then the seeded set again, equals a fresh run at the set", async () => {
  const a = await open(SEEDED);
  const b = await open(SEEDED);
  try {
    a.hold.idx = true;
    a.effects.openSet(A);
    await until(() => a.held.idx.length === 1 && a.store.get().particles?.path === ALL, "the results' index was asked and begun");
    a.effects.openSet(SEEDED);
    await flush();
    a.held.idx[0]!.answer();
    a.hold.idx = false;
    await settle(a);
    await sleep(60);
    assert.deepEqual(observed(a), observed(b));
    assert.equal(a.store.get().particles!.source, "set");
    assert.equal(a.seen.set.length, 2);
  } finally {
    done(a, b);
  }
});

test("(a) the file read again keeps the picks and the colour, reads the index once more, and equals a fresh run at the same state", async () => {
  const state: Event[] = [{ type: "setParticleColour", colour: { field: "STATE_eqPlasticStrain", component: 0 } }, { type: "pickParticles", ids: [10, 11], mode: "replace" }];
  const a = await open(A);
  const b = await open(A);
  try {
    a.dispatch(...state);
    b.dispatch(...state);
    await settle(a);
    await settle(b);
    const n = a.seen.idx.length;
    assert.ok(await a.effects.openResults(ALL));
    await settle(a);
    assert.equal(a.seen.idx.length - n, 1, "the results' particles are indexed again, once");
    assert.deepEqual(a.store.get().particles!.picked, [10, 11], "the picks stay across the file read again");
    assert.deepEqual(observed(a), observed(b));
  } finally {
    done(a, b);
  }
});

// ---- (b) latest wins ------------------------------------------------------------------------

/** One ask: the files opened, and the door whose read it holds. */
interface Ask {
  name: string;
  set: OpenedSet;
  door: Door;
}
const ASKS: Ask[][] = [
  [{ name: "A", set: A, door: "idx" }, { name: "the seeded set", set: SEEDED, door: "set" }],
  [{ name: "A", set: A, door: "idx" }, { name: "the seeded set", set: SEEDED, door: "set" }, { name: "B", set: B, door: "idx" }],
];
for (const asks of ASKS) {
  for (const order of permutations(asks.map((_, i) => i))) {
    test(`(b) latest wins: index reads asked ${asks.map((a) => a.name).join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const r = rig();
      const fresh = await open(asks.at(-1)!.set);
      try {
        r.hold.idx = r.hold.set = true;
        const landed: string[] = [];
        r.store.subscribe((s, prev) => {
          if (s.particles?.status === "ready" && s.particles.stages !== prev.particles?.stages) landed.push(s.particles.path);
        });
        const heldAt: Record<Door, number> = { idx: 0, set: 0, out: 0 };
        const mine: Held[] = [];
        for (const a of asks) {
          r.effects.openSet(a.set);
          await until(() => r.held[a.door].length > heldAt[a.door], `${a.name} asked its index`);
          mine.push(r.held[a.door][heldAt[a.door]++]!);
          await flush();
        }
        for (const i of order) {
          mine[i]!.answer();
          await flush();
        }
        r.hold.idx = r.hold.set = false;
        await settle(r);
        assert.deepEqual(observed(r), observed(fresh));
        const wanted = fresh.store.get().particles!.path;
        assert.ok(landed.every((p) => p === wanted), `only the latest request's index lands: ${JSON.stringify(landed)}`);
      } finally {
        done(r, fresh);
      }
    });
  }
}

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) an index main refuses ends failed with its reason in one try, stands while its file holds, and A -> B -> A tries it again", async () => {
  const r = rig();
  try {
    r.fault.idx = () => ({ ok: false, error: "truncated index" });
    r.effects.openSet(A);
    await until(() => r.store.get().particles?.status === "failed", "the index failed");
    assert.equal(r.store.get().particles!.error, "truncated index");
    assert.equal(r.seen.idx.length, 1, "one try: a refusal is the request's outcome");
    r.dispatch({ type: "setTheme", theme: "light" } as Event, { type: "setContourCmap", cmap: "viridis" } as Event);
    await sleep(60);
    await flush();
    assert.equal(r.seen.idx.length, 1, "it is not asked again for what is not the file");
    assert.equal(r.store.get().particles!.status, "failed", "and is not left loading");
    r.fault.idx = null;
    r.effects.openSet(B);
    await settle(r);
    r.effects.openSet(A);
    await settle(r);
    assert.equal(r.store.get().particles!.error, null, "the failure is forgotten with its key");
    assert.equal(r.seen.idx.length, 3, "A is asked again, as a fresh run at A would");
  } finally {
    done(r);
  }
});

test("(c) a seeded set main refuses, a door that throws and a bridge with no door fail the key with their reasons, never loading", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const set = rig();
  try {
    set.fault.set = () => ({ ok: false, error: "NUM_PARTICLES is 0" });
    set.effects.openSet(SEEDED);
    await until(() => set.store.get().particles?.status === "failed", "the set failed");
    assert.equal(set.store.get().particles!.error, "NUM_PARTICLES is 0");
    assert.equal(set.seen.set.length, 1);
  } finally {
    done(set);
  }
  const thrown = rig();
  try {
    thrown.fault.idx = () => Promise.reject(new RangeError("door closed"));
    thrown.effects.openSet(A);
    await until(() => thrown.store.get().particles?.status === "failed", "the thrown door failed the index");
    assert.equal(thrown.store.get().particles!.error, "door closed");
  } finally {
    done(thrown);
  }
  for (const [door, set, reason] of [["idx", A, /no particle reader/], ["set", SEEDED, /no particle-set reader/]] as const) {
    const none = rig({ noDoors: [door] });
    try {
      none.effects.openSet(set);
      await until(() => none.store.get().particles?.status === "failed", `no ${door} door fails the index`);
      assert.match(none.store.get().particles!.error!, reason);
    } finally {
      done(none);
    }
  }
});

test("(c) a file that changed on disk fails the read and is indexed again: the answer's `changed`, then the particles read after", async () => {
  const r = rig();
  try {
    let once = true;
    r.fault.idx = (path: string) => {
      if (once) {
        once = false;
        return { ok: false, changed: true, error: "changed on disk" };
      }
      return r.host.particleIndex(path);
    };
    r.effects.openSet(A);
    await settle(r);
    assert.equal(r.store.get().particles!.status, "ready", "indexed again once the file is read again");
    assert.equal(r.store.get().particles!.error, null);
    assert.ok(r.seen.idx.length >= 2);
  } finally {
    done(r);
  }
});

// ---- (d) a transient failure, then a request that never lands ---------------------------------

test("(d) A fails once, B is asked and never lands, then A equals a fresh run at A", async () => {
  const r = rig();
  const f = await open(A);
  try {
    let n = 0;
    r.fault.idx = (path: string) => (n++ === 0 ? { ok: false, error: "transient" } : r.host.particleIndex(path));
    r.effects.openSet(A);
    await until(() => r.store.get().particles?.status === "failed", "A failed");
    r.hold.set = true;
    r.effects.openSet(SEEDED);
    await until(() => r.held.set.length === 1, "B was asked");
    r.effects.openSet(A);
    await settle(r);
    assert.deepEqual(observed(r), observed(f));
    assert.equal(r.store.get().particles!.status, "ready");
    r.held.set[0]!.answer();
    await flush();
    assert.deepEqual(observed(r), observed(f), "B never lands");
  } finally {
    done(r, f);
  }
});

// ---- (f) no unrelated gesture reads again ------------------------------------------------------

test("(f) the look, the output, the colour, a pick and the points off and on read no index again", async () => {
  const r = await open(A);
  try {
    const n = asked(r).length;
    r.dispatch(
      { type: "setTheme", theme: "light" } as Event,
      { type: "setContourCmap", cmap: "viridis" } as Event,
      { type: "setParticleOutput", output: 0 },
      { type: "setParticleColour", colour: { field: "POSITION", component: 1 } },
      { type: "pickParticles", ids: [10], mode: "replace" },
      { type: "setParticleGrid", on: true },
    );
    await settle(r);
    r.dispatch({ type: "setParticlesOn", on: false });
    await settle(r);
    r.dispatch({ type: "setParticlesOn", on: true });
    await settle(r);
    assert.equal(asked(r).length - n, 0);
  } finally {
    done(r);
  }
});

test("(f) the results read again do not read a seeded set again (it is not theirs): the particles stay as they are, nothing flickers", async () => {
  const r = await open(files(QUAD, SET));
  try {
    assert.equal(r.store.get().particles!.source, "set");
    r.dispatch({ type: "pickParticles", ids: [3], mode: "replace" });
    await settle(r);
    const before = r.store.get().particles!;
    const pushed = r.frames.length;
    assert.ok(await r.effects.openResults(QUAD));
    await settle(r);
    await sleep(40);
    await flush();
    assert.equal(r.seen.set.length, 1, "the set was read once");
    assert.equal(r.store.get().particles!.stages, before.stages, "the index the state holds is the one read");
    assert.deepEqual(r.frames.slice(pushed), [], "no frame was taken off or drawn again");
    assert.deepEqual(r.store.get().particles!.picked, [3]);
  } finally {
    done(r);
  }
});

// ---- (g) a burst in one tick -----------------------------------------------------------------

test("(g) a burst of sets in one tick asks main for the last index only, and none when it ends where it began", async () => {
  const r = rig();
  try {
    r.effects.openSet(SEEDED);
    r.effects.openSet(CLOSED);
    r.effects.openSet(SEEDED);
    await settle(r);
    assert.equal(r.seen.set.length, 1, "one read, of the last set");
    r.effects.openSet(CLOSED);
    r.effects.openSet(SEEDED);
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().particles === null, "closed");
    await flush();
    assert.equal(r.seen.set.length, 1, "closed before main was asked again");
  } finally {
    done(r);
  }
});

// ---- (l) closing the particles --------------------------------------------------------------------

test("(l) a read still out when the particles close never lands, and nothing is left loading or asked afterwards", async () => {
  const r = rig();
  try {
    r.hold.idx = true;
    r.effects.openSet(A);
    await until(() => r.held.idx.length === 1, "the index was asked");
    await until(() => r.store.get().particles?.status === "loading", "and is loading");
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().particles === null, "closing takes the loading particles with it");
    r.held.idx[0]!.answer();
    await flush();
    await sleep(40);
    assert.equal(r.store.get().particles, null, "the stopped read never lands");
    assert.equal(r.seen.idx.length, 1, "and nothing asks again");
    assert.equal(r.frames.at(-1) ?? null, null);
    // Asked again when wanted again.
    r.effects.openSet(A);
    await until(() => r.held.idx.length === 2, "asked afresh");
    r.hold.idx = false;
    r.held.idx[1]!.answer();
    await settle(r);
    assert.equal(r.store.get().particles!.status, "ready");
  } finally {
    done(r);
  }
});

/** Collect until every array watched is gone (the engine decides when: a few turns of its loop). */
async function collected(refs: WeakRef<object>[]): Promise<boolean> {
  for (let i = 0; i < 40; i++) {
    await sleep(10);
    gc();
    if (refs.every((x) => x.deref() === undefined)) return true;
  }
  return false;
}

for (const [name, set, wantSource] of [["a seeded set", SEEDED, "set"], ["the results' particles", A, "results"]] as const) {
  test(`(l) closing the particles keeps none of what was read: ${name}'s arrays are collected`, async () => {
    const watch: WeakRef<object>[] = [];
    // No frame is recorded and no door holds a read: the test itself keeps nothing.
    const r = await open(set, { record: false, watch });
    try {
      assert.equal(r.store.get().particles!.source, wantSource);
      assert.ok(watch.length > 0, "the particles were read");
      r.effects.openSet(CLOSED);
      await until(() => r.store.get().particles === null, "closed");
      await flush();
      assert.ok(await collected(watch), "the positions read were still held after the particles closed");
    } finally {
      done(r);
    }
  });
}
