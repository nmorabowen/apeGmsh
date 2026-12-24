// ADR 0145 D5 (S9g): the particle reads are Jobs (src/effects/particles.ts): the frame the state names (one
// output of one stage, coloured by a field), the picked particles at the output shown, and their history. The
// properties stepRead.test.ts and hingeHistory.test.ts hold for the step and the hinge history, through the real
// Effects over the fork's particle fixture (tests/fixtures/mpm, read by main's own reader) whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (the output shown, the colour field, the picked particles, the
//     hidden bodies, the points off and on, the file read again) the frame drawn, the frame's slot, the picks and the
//     history equal a fresh store and fresh effects that went straight to A;
// (b) latest wins: under every completion order of 2 and 3 held reads, only the latest request's answer lands;
// (c) a persistent failure ends failed with its reason (main's guard refusal keeps its own), one try, nothing is
//     left "loading" at quiescence, and a read for a frame no longer wanted leaves no stale status;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (e) declared reads: each spec's key and run read only the store paths it declares;
// (f) no unrelated gesture reads again: the colormap, the theme, the grid, the bodies shown, the picks, the points
//     off and on, and the output shown (for a history) are served from what was read, which the counts prove;
// (g) a burst in one tick asks main for the last request only.
//
// The ratchets are in effects.test.ts. The oracles are the state, the frame the viewport was handed and main's own
// reader; the probe of (e) reads the specs the effects build.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge, type FrameTarget } from "../../src/effects.ts";
import type { JobSpec } from "../../src/effects/job.ts";
import { particleFrameJob, particleFrameKey, particleHistoryJob, particleHistoryKey, particlePickJob, particlePickKey } from "../../src/effects/particles.ts";
import { readParticleSet, ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import type { ParticleFrame } from "../../src/renderer/particles.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { Event, ParticleStageInfo, State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
const ALL = repo("tests/fixtures/mpm/particles_v1m2.ladruno");
const SET = repo("tests/fixtures/mpm/particle_set_v1.h5");

type Door = "out" | "pick" | "hist";
type OutReq = Parameters<NonNullable<Bridge["readParticleOutput"]>>[0];
type HistReq = Parameters<NonNullable<Bridge["readParticleHistory"]>>[0];
const EPS = { field: "STATE_eqPlasticStrain", component: 0 };
const POS_Y = { field: "POSITION", component: 1 };

/** A fresh store and effects over main's own reader, whose three read doors the test can hold, count and fault. */
function rig(opts: { noDoors?: Door[]; source?: "results" | "set"; extra?: Record<string, unknown> } = {}) {
  const store = new Store();
  const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
  const frames: (ParticleFrame | null)[] = [];
  const seen: Record<Door, unknown[]> = { out: [], pick: [], hist: [] };
  const held: Record<Door, { req: unknown; answer: (a?: unknown) => void }[]> = { out: [], pick: [], hist: [] };
  const hold: Record<Door, boolean> = { out: false, pick: false, hist: false };
  const fault: Record<Door, ((req: never) => unknown) | null> = { out: null, pick: null, hist: null };
  const door = <R>(d: Door, real: (r: R) => unknown) => (req: R) => {
    seen[d].push(req);
    if (fault[d]) return Promise.resolve(fault[d]!(req as never));
    if (hold[d]) return new Promise((resolve) => held[d].push({ req, answer: (a) => resolve(a ?? real(req)) }));
    return Promise.resolve(real(req));
  };
  const bridge = {
    openModel: async () => ({ ok: false, error: "no model in this test" }),
    openResults: (path: string) => host.open(path),
    particleIndex: async (path: string) => host.particleIndex(path),
    readParticleOutput: door<OutReq>("out", (r) => host.readParticleOutput(r)),
    readParticlePick: door<Parameters<ResultsHost["readParticlePick"]>[0]>("pick", (r) => host.readParticlePick(r)),
    readParticleHistory: door<HistReq>("hist", (r) => host.readParticleHistory(r)),
    particleSet: () => readParticleSet(H5, h5wasm.ready, SET),
    ...opts.extra,
  } as unknown as Record<string, unknown>;
  for (const d of opts.noDoors ?? []) delete bridge[{ out: "readParticleOutput", pick: "readParticlePick", hist: "readParticleHistory" }[d]];
  const effects = new Effects(store, new BlobStore(), bridge as unknown as Bridge);
  const target: FrameTarget = { frameTo: () => {}, showParticles: (f) => frames.push(f) };
  effects.setFrameTarget(target);
  effects.setThemeTarget({ documentElement: { style: { setProperty() {} }, dataset: {}, setAttribute() {} }, getElementById: () => ({}) } as unknown as Document);
  return { store, host, effects, frames, seen, held, hold, fault, dispatch: (...es: Event[]) => es.forEach((e) => store.dispatch(e)) };
}
type R = ReturnType<typeof rig>;

/** What the frame drawn last says, without what is the effects' own (the camera fit, the generation in the stage key). */
function drawn(f: ParticleFrame | null) {
  if (f === null) return null;
  const { fit: _fit, stageKey: _stageKey, ...rest } = f;
  return { ...rest, positions: Array.from(rest.positions), ids: Array.from(rest.ids), scalar: rest.scalar && Array.from(rest.scalar), rgb: rest.rgb && Array.from(rest.rgb) };
}

/** What the state and the viewport say of the particles read. */
function observed(r: R) {
  const p = r.store.get().particles;
  return { frame: p?.frame ?? null, pick: p?.pickInfo ?? null, history: p?.historyData ?? null, drawn: drawn(r.frames.at(-1) ?? null) };
}

/** Whether a read the state wants is still out: its slot does not hold the key wanted, or holds it loading. */
function busy(s: State): boolean {
  const p = s.particles;
  if (!p) return true;
  const out = (key: string | null, slot: { key?: string; status: string } | null | undefined) => key !== null && (slot?.key !== key || slot.status === "loading");
  if (p.status !== "ready") return p.status === "loading";
  return out(particleFrameKey(s), p.frame) || out(particlePickKey(s), p.pickInfo) || out(particleHistoryKey(s), p.historyData);
}

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

/** Quiescence: nothing wanted is still out, and every queued landing landed (a few turns of the loop either way: a slow producer is not mistaken for a done one). */
async function quiesce(r: R): Promise<void> {
  for (let round = 0; round < 3; round++) {
    for (let i = 0; i < 1000 && busy(r.store.get()); i++) await new Promise((x) => setTimeout(x, 5));
    assert.ok(!busy(r.store.get()), `a read is still out: ${JSON.stringify(r.store.get().particles?.frame)}`);
    await flush();
  }
}

/** The results opened as a set, the particles settled, then `events`, settled. */
async function open(events: readonly Event[] = [], opts: Parameters<typeof rig>[0] = {}): Promise<R> {
  const r = rig(opts);
  r.effects.openSet({ model: null, geometry: null, results: opts.source === "set" ? null : ALL, particles: opts.source === "set" ? SET : null });
  for (let i = 0; i < 1000 && r.store.get().particles?.status !== "ready"; i++) await new Promise((x) => setTimeout(x, 5));
  assert.equal(r.store.get().particles?.status, "ready", `the particles did not open: ${JSON.stringify(r.store.get().particles)}`);
  r.dispatch(...events);
  await quiesce(r);
  return r;
}

function done(...rs: R[]) {
  for (const r of rs) {
    r.effects.dispose();
    r.host.close();
  }
}

const out = (output: number): Event => ({ type: "setParticleOutput", output });
const colour = (c: { field: string; component: number } | null): Event => ({ type: "setParticleColour", colour: c });
const pick = (...ids: number[]): Event => ({ type: "pickParticles", ids, mode: "replace" });
const history = (h: { field: string; component: number } | null): Event => ({ type: "setParticleHistory", history: h });

/** `walk` on fresh effects, then straight to the state it ends in on other fresh effects; both settled. */
async function pathVsFresh(first: readonly Event[], walk: (r: R) => Promise<void> | void, last: readonly Event[] = first, opts: Parameters<typeof rig>[0] = {}) {
  const a = await open(first, opts);
  const b = await open(last, opts);
  try {
    await walk(a);
    await quiesce(a);
    return { path: observed(a), fresh: observed(b), a, b };
  } finally {
    done(a, b);
  }
}

/** Every ordering of `xs`. */
function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

// ---- (a) path independence ------------------------------------------------------------------

test("(a) the output shown, 2 -> 0 -> 2, equals a fresh run at 2; the particles drawn are the output's", async () => {
  const res = await pathVsFresh([colour(EPS)], async (r) => {
    r.dispatch(out(0));
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame!.count, 12, "output 0 was read and drawn");
    r.dispatch(out(2));
  });
  assert.equal(res.fresh.frame?.status, "ready");
  assert.equal(res.fresh.frame?.count, 11);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the colour field, position -> eqPlasticStrain -> position, equals a fresh run at position", async () => {
  const res = await pathVsFresh([], async (r) => {
    r.dispatch(colour(EPS));
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame!.noValue, 3, "the block has no value");
    r.dispatch(colour(POS_Y));
  });
  assert.equal(res.fresh.frame?.noValue, 0);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the picked particles, [10] -> [10,11] -> [10], equal a fresh run at [10]: the pick and its history", async () => {
  const res = await pathVsFresh([pick(10), history(POS_Y)], async (r) => {
    r.dispatch(pick(10, 11));
    await quiesce(r);
    assert.equal(r.store.get().particles!.pickInfo!.rows.length, 2);
    r.dispatch(pick(10));
  });
  assert.equal(res.fresh.pick?.status, "ready");
  assert.equal(res.fresh.history?.status, "ready");
  assert.deepEqual(res.fresh.drawn?.picked, [10], "the frame marks the pick");
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the picked particles' output, 2 -> 0 -> 2, equals a fresh run at 2: the pick is read at the output shown", async () => {
  const res = await pathVsFresh([pick(10, 11)], async (r) => {
    r.dispatch(out(0));
    await quiesce(r);
    assert.equal(r.store.get().particles!.pickInfo!.rows[1]!.present, true, "particle 11 is there at output 0");
    r.dispatch(out(2));
  });
  assert.equal(res.fresh.pick?.rows[1]?.present, false);
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the body filter and body colour, shown -> hidden -> shown and by body -> field, equal a fresh run", async () => {
  const hide = await pathVsFresh([], async (r) => {
    r.dispatch({ type: "setParticleBodyShown", body: 1, shown: false });
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame!.count, 8);
    r.dispatch({ type: "setParticleBodyShown", body: 1, shown: true });
  });
  assert.deepEqual(hide.path, hide.fresh, "hidden -> shown");
  const body = await pathVsFresh([colour(EPS)], async (r) => {
    r.dispatch({ type: "setParticleByBody", on: true });
    await quiesce(r);
    assert.ok(r.frames.at(-1)!.rgb, "drawn by body");
    r.dispatch({ type: "setParticleByBody", on: false });
  });
  assert.equal(body.fresh.drawn?.rgb, null);
  assert.deepEqual(body.path, body.fresh, "by body -> field");
});

test("(a) the points off -> on, and the stage's colormap and theme and the grid there and back, equal a fresh run", async () => {
  const res = await pathVsFresh([colour(EPS)], async (r) => {
    r.dispatch({ type: "setParticlesOn", on: false });
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame, null, "nothing drawn: no frame is reported");
    assert.equal(r.frames.at(-1), null);
    r.dispatch({ type: "setParticlesOn", on: true });
  });
  assert.equal(res.fresh.frame?.status, "ready");
  assert.deepEqual(res.path, res.fresh);
  const look = await pathVsFresh([], async (r) => {
    const cmap = r.store.get().contour.cmap;
    r.dispatch({ type: "setParticleGrid", on: true }, { type: "setTheme", theme: "light" } as Event, { type: "setContourCmap", cmap: "viridis" } as Event);
    await quiesce(r);
    r.dispatch({ type: "setParticleGrid", on: false }, { type: "setTheme", theme: "dark" } as Event, { type: "setContourCmap", cmap } as Event);
  });
  assert.deepEqual(look.path.frame, look.fresh.frame);
});

test("(a) the file read again equals a fresh run at the same output, and reads the output, the pick and the history again once", async () => {
  const a = await open([colour(EPS), pick(10, 11), history(POS_Y)]);
  const b = await open([colour(EPS), pick(10, 11), history(POS_Y)]);
  try {
    const before = { out: a.seen.out.length, pick: a.seen.pick.length, hist: a.seen.hist.length };
    assert.ok(await a.effects.openResults(ALL));
    await quiesce(a);
    assert.deepEqual({ out: a.seen.out.length - before.out, pick: a.seen.pick.length - before.pick, hist: a.seen.hist.length - before.hist }, { out: 1, pick: 1, hist: 1 }, "each is read again, once");
    assert.deepEqual(observed(a), observed(b));
  } finally {
    done(a, b);
  }
});

test("(a) a seeded set (read whole): the colour field and the picks there and back equal a fresh run, with no door asked", async () => {
  const res = await pathVsFresh([pick(3)], async (r) => {
    r.dispatch(colour({ field: "DENSITY", component: 0 }), pick(3, 4));
    await quiesce(r);
    r.dispatch(colour(POS_Y), pick(3));
  }, [pick(3)], { source: "set" });
  assert.equal(res.fresh.pick?.status, "ready");
  assert.deepEqual(res.path, res.fresh);
  assert.deepEqual([res.a.seen.out.length, res.a.seen.pick.length, res.a.seen.hist.length], [0, 0, 0], "main is asked for nothing: the set is read whole");
});

// ---- (b) latest wins ------------------------------------------------------------------------

const ASKS: { name: string; events: Event[] }[][] = [
  [{ name: "output 0", events: [out(0)] }, { name: "output 1", events: [out(1)] }],
  [{ name: "output 0", events: [out(0)] }, { name: "output 1", events: [out(1)] }, { name: "eqPlasticStrain at output 1", events: [colour(EPS)] }],
];
for (const asks of ASKS) {
  for (const order of permutations(asks.map((_, i) => i))) {
    test(`(b) latest wins: frames asked ${asks.map((a) => a.name).join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const r = await open();
      const fresh = await open(asks.flatMap((a) => a.events));
      try {
        r.hold.out = true;
        const before = r.frames.length;
        for (const a of asks) {
          r.dispatch(...a.events);
          await flush();
        }
        assert.equal(r.held.out.length, asks.length, "one read per request asked");
        for (const i of order) {
          r.held.out[i]!.answer();
          await flush();
        }
        r.hold.out = false;
        await quiesce(r);
        assert.deepEqual(observed(r), observed(fresh));
        const pushed = r.frames.slice(before).map(drawn);
        assert.ok(pushed.every((f) => JSON.stringify(f) === JSON.stringify(observed(fresh).drawn)), "only the latest request's frame was ever drawn");
      } finally {
        done(r, fresh);
      }
    });
  }
}

for (const n of [2, 3]) {
  const lists = [[10], [10, 11], [8, 10, 11]].slice(0, n);
  for (const order of permutations(lists.map((_, i) => i))) {
    test(`(b) latest wins: picks asked ${lists.map((l) => `[${l}]`).join(" -> ")}, pick and history answered in order ${order.join(",")}`, async () => {
      const r = await open([history(POS_Y)]);
      const fresh = await open([history(POS_Y), pick(...lists.at(-1)!)]);
      try {
        r.hold.pick = r.hold.hist = true;
        const landed: unknown[] = [];
        r.store.subscribe((s, prev) => {
          if (s.particles?.pickInfo !== prev.particles?.pickInfo && s.particles?.pickInfo?.status === "ready") landed.push(s.particles.pickInfo.ids);
          if (s.particles?.historyData !== prev.particles?.historyData && s.particles?.historyData?.status === "ready") landed.push(s.particles.historyData.ids);
        });
        for (const l of lists) {
          r.dispatch(pick(...l));
          await flush();
        }
        assert.equal(r.held.pick.length, n);
        assert.equal(r.held.hist.length, n);
        for (const i of order) {
          r.held.pick[i]!.answer();
          r.held.hist[i]!.answer();
          await flush();
        }
        r.hold.pick = r.hold.hist = false;
        await quiesce(r);
        assert.deepEqual(observed(r), observed(fresh));
        assert.ok(landed.every((ids) => JSON.stringify(ids) === JSON.stringify(lists.at(-1))), `only the latest pick list lands: ${JSON.stringify(landed)}`);
      } finally {
        done(r, fresh);
      }
    });
  }
}

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) an output main refuses ends failed with its reason, in one try, never loading; asked again later it is tried again", async () => {
  const r = await open();
  try {
    r.fault.out = (req: OutReq) => ({ ok: false, seq: req.seq, error: "truncated output" });
    const n = r.seen.out.length;
    r.dispatch(out(0));
    await quiesce(r);
    const f = r.store.get().particles!.frame!;
    assert.deepEqual([f.status, f.error, f.output], ["failed", "truncated output", 0]);
    assert.equal(r.seen.out.length - n, 1, "one try: a refusal is the request's outcome");
    assert.equal(r.frames.at(-1)!.scalar!.length, 11, "the frame drawn before stays: nothing of the refused output was drawn");
    r.fault.out = null;
    r.dispatch(out(1));
    await quiesce(r);
    r.dispatch(out(0));
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame!.status, "ready", "the failure is forgotten with its key");
    assert.equal(r.store.get().particles!.frame!.error, null);
    assert.equal(r.store.get().particles!.frame!.count, 12);
  } finally {
    done(r);
  }
});

test("(c) main's guard refusing (seq -1) fails the key with its reason, not a mismatched echo: the frame, and the history", async () => {
  const r = await open([pick(10)]);
  try {
    r.fault.out = () => ({ ok: false, seq: -1, error: "request refused by main" });
    r.fault.hist = () => ({ ok: false, seq: -1, error: "history refused by main" });
    r.dispatch(out(0), history({ field: "STRESS", component: 0 }));
    await quiesce(r);
    const p = r.store.get().particles!;
    assert.equal(p.frame!.error, "request refused by main");
    assert.equal(p.historyData!.error, "history refused by main");
  } finally {
    done(r);
  }
});

test("(c) a read that throws or answers out of turn is the same: failed with its reason; and a bridge with no door fails the key, never loading", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const r = await open([pick(10)]);
  try {
    r.fault.out = () => Promise.reject(new RangeError("door closed"));
    r.fault.pick = () => ({ ok: false, error: "pick refused" });
    r.fault.hist = (req: HistReq) => ({ ok: true, seq: req.seq + 99, stage: req.stage, field: req.field, ids: req.ids, nComp: 1, values: [] });
    r.dispatch(out(0), pick(10, 11), history({ field: "STRESS", component: 0 }));
    await quiesce(r);
    const p = r.store.get().particles!;
    assert.deepEqual([p.frame!.status, p.frame!.error], ["failed", "door closed"]);
    assert.deepEqual([p.pickInfo!.status, p.pickInfo!.error], ["failed", "pick refused"]);
    assert.equal(p.historyData!.status, "failed");
    assert.match(p.historyData!.error!, /main answered request \d+ to request \d+/);
  } finally {
    done(r);
  }
  const none = await open([pick(10)], { noDoors: ["out", "pick", "hist"] });
  try {
    none.dispatch(out(0));
    await quiesce(none);
    const p = none.store.get().particles!;
    assert.match(p.frame!.error!, /no particle reader/);
    assert.match(p.pickInfo!.error!, /no particle pick/);
    assert.match(p.historyData!.error!, /no particle history/);
    assert.ok([p.frame, p.pickInfo, p.historyData].every((x) => x!.status === "failed"));
  } finally {
    done(none);
  }
});

test("(c) a file that changed on disk fails the key and is read again: the answer's `changed` reindexes, and the frame is read after", async () => {
  const r = await open();
  try {
    let once = true;
    r.fault.out = (req: OutReq) => {
      if (once) {
        once = false;
        return { ok: false, seq: req.seq, changed: true, error: "changed on disk" };
      }
      return r.host.readParticleOutput(req);
    };
    r.dispatch(out(1));
    await quiesce(r);
    const p = r.store.get().particles!;
    assert.equal(p.frame!.status, "ready", "read again once the file is indexed again");
    assert.equal(p.frame!.output, 1);
    assert.equal(r.seen.out.length >= 2, true);
  } finally {
    done(r);
  }
});

test("(c) a read asked, then not wanted (the points off), never lands: no frame is left loading, and it is asked afresh when wanted again", async () => {
  const r = await open();
  try {
    r.hold.out = true;
    r.dispatch(out(0));
    await flush();
    assert.equal(r.held.out.length, 1);
    assert.equal(r.store.get().particles!.frame!.status, "loading");
    r.dispatch({ type: "setParticlesOn", on: false });
    await flush();
    assert.equal(r.store.get().particles!.frame, null, "no stale loading frame for points that are off");
    r.held.out[0]!.answer();
    await flush();
    assert.equal(r.store.get().particles!.frame, null, "the stopped read never lands");
    assert.equal(r.frames.at(-1), null, "and is never drawn");
    r.dispatch({ type: "setParticlesOn", on: true });
    await flush();
    assert.equal(r.held.out.length, 2, "asked afresh");
    r.held.out[1]!.answer();
    await quiesce(r);
    assert.equal(r.store.get().particles!.frame!.count, 12);
  } finally {
    done(r);
  }
});

test("(c) the pick list emptied with its reads out leaves no pick or history status behind", async () => {
  const r = await open();
  try {
    r.hold.pick = r.hold.hist = true;
    r.dispatch(pick(10));
    await flush();
    assert.deepEqual([r.store.get().particles!.pickInfo?.status, r.store.get().particles!.historyData?.status], ["loading", "loading"]);
    r.dispatch(pick());
    await flush();
    const p = r.store.get().particles!;
    assert.deepEqual([p.pickInfo, p.historyData], [null, null]);
    r.held.pick[0]!.answer();
    r.held.hist[0]!.answer();
    await flush();
    assert.deepEqual([r.store.get().particles!.pickInfo, r.store.get().particles!.historyData], [null, null], "neither lands");
  } finally {
    done(r);
  }
});

// ---- (d) a transient failure, then a request that never lands ---------------------------------

test("(d) A fails once, B is asked and never lands, then A equals a fresh run at A", async () => {
  const r = rig();
  const f = await open();
  try {
    let n = 0;
    r.fault.out = (req: OutReq) => (n++ === 0 ? { ok: false, seq: req.seq, error: "transient" } : r.host.readParticleOutput(req));
    r.effects.openSet({ model: null, geometry: null, results: ALL, particles: null });
    for (let i = 0; i < 1000 && r.store.get().particles?.frame?.status !== "failed"; i++) await new Promise((x) => setTimeout(x, 5));
    assert.equal(r.store.get().particles!.frame!.status, "failed");
    // B is asked and held forever.
    r.fault.out = (req: OutReq) => (req.output === 0 ? new Promise(() => undefined) : r.host.readParticleOutput(req));
    r.dispatch(out(0));
    await flush();
    assert.equal(r.seen.out.filter((q) => (q as OutReq).output === 0).length, 1, "B was asked");
    r.dispatch(out(2));
    await quiesce(r);
    assert.deepEqual(observed(r), observed(f));
    assert.equal(r.store.get().particles!.frame!.status, "ready");
  } finally {
    done(r, f);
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

test("(e) each particle job's key and run read only the store paths its spec declares; a path the key reads but the full key leaves out is the key's", async () => {
  const r = await open([colour(EPS), pick(10, 11)]);
  const set = await open([pick(3)], { source: "set" });
  try {
    const reader = {
      readParticleOutput: async (q: OutReq) => r.host.readParticleOutput(q),
      readParticlePick: async (q: Parameters<ResultsHost["readParticlePick"]>[0]) => r.host.readParticlePick(q),
      readParticleHistory: async (q: HistReq) => r.host.readParticleHistory(q),
    } as unknown as Bridge;
    const seeded = await readParticleSet(H5, h5wasm.ready, SET);
    assert.ok(seeded.ok);
    const setData = { path: set.store.get().particles!.path, ids: seeded.ids, positions: seeded.positions, values: seeded.values };
    // The landing of the index the state holds (the probe hands the jobs a recording view of the stages, so any stages are the ones landed): the seeded set is read by the set's state only.
    const inputs = { index: { of: (stages: ParticleStageInfo[]) => ({ stages, gen: 1, setData }) }, target: () => null };
    const specs: { name: string; spec: JobSpec<unknown> }[] = [
      { name: "frame", spec: particleFrameJob(r.store, reader, inputs) as JobSpec<unknown> },
      { name: "pick", spec: particlePickJob(r.store, reader, inputs) as JobSpec<unknown> },
      { name: "history", spec: particleHistoryJob(r.store, reader, inputs) as JobSpec<unknown> },
    ];
    // Every way each key is asked: the output, the colour, the look, the pick list, the history field, the points off.
    const states: State[] = [r.store.get()];
    for (const e of [out(0), colour(null), colour(POS_Y), { type: "setParticleByBody", on: true } as Event, { type: "setParticleBodyShown", body: 1, shown: false } as Event, history(EPS), pick(10), { type: "setParticleGrid", on: true } as Event, { type: "setParticlesOn", on: false } as Event, { type: "setTheme", theme: "light" } as Event]) {
      r.dispatch(e);
      states.push(r.store.get());
    }
    for (const { name, spec } of specs) {
      const paths = new Set<string>();
      for (const s of [...states, set.store.get()]) {
        const rec = recording(s);
        const key = spec.key(rec.state);
        if (key !== null) await spec.run(rec.state, key);
        rec.paths.forEach((p) => paths.add(p));
      }
      assert.ok(paths.size > 5, `the probe saw the ${name} reads`);
      const declared = spec.reads;
      // A path is declared when a declared read is it or holds it, or when it is a step on the way to one.
      const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
      assert.deepEqual(undeclared, [], `the ${name} job reads store paths its spec does not declare: add them to its reads`);
      // The index read again is the one replacement the key does not name.
      assert.deepEqual(spec.invalidatedBy, ["particles.stages"]);
    }
  } finally {
    done(r, set);
  }
});

// ---- (f) no unrelated gesture reads again ------------------------------------------------------

test("(f) the colormap, the theme, the grid, the bodies shown, by body, a pick and the points off and on read no output again", async () => {
  const r = await open([colour(EPS)]);
  try {
    const n = r.seen.out.length;
    r.dispatch(
      { type: "setParticleGrid", on: true },
      { type: "setTheme", theme: "light" } as Event,
      { type: "setParticleBodyShown", body: 1, shown: false },
      { type: "setParticleByBody", on: true },
      { type: "setParticleByBody", on: false },
      pick(10),
    );
    await quiesce(r);
    r.dispatch({ type: "setParticlesOn", on: false });
    await quiesce(r);
    r.dispatch({ type: "setParticlesOn", on: true });
    await quiesce(r);
    assert.equal(r.seen.out.length - n, 0, "every one is a look at what was read");
    assert.equal(r.store.get().particles!.frame!.status, "ready");
    assert.equal(r.store.get().particles!.frame!.count, 8, "the filter is drawn");
  } finally {
    done(r);
  }
});

test("(f) the output shown and the colour component do not read the history again; a pick of the same list reads nothing", async () => {
  const r = await open([pick(10, 11)]);
  try {
    const n = { pick: r.seen.pick.length, hist: r.seen.hist.length };
    r.dispatch(out(0), out(1), history({ field: "POSITION", component: 0 }), pick(10, 11));
    await quiesce(r);
    assert.equal(r.seen.hist.length - n.hist, 0, "the history is of every output: the output shown is not its key");
    assert.equal(r.seen.pick.length - n.pick, 1, "the picks are read at the output shown: output 1, once");
    assert.equal((r.seen.pick.at(-1) as { output: number }).output, 1);
  } finally {
    done(r);
  }
});

test("(f) the picked particles' output and the frame read it was: the same picks at an output seen again are read again (one entry)", async () => {
  const r = await open([pick(10)]);
  try {
    const n = r.seen.pick.length;
    r.dispatch(out(0));
    await quiesce(r);
    r.dispatch(out(2));
    await quiesce(r);
    assert.equal(r.seen.pick.length - n, 2, "2 -> 0 -> 2 reads the pick twice: the one entry holds the last that landed");
  } finally {
    done(r);
  }
});

// ---- (g) a burst in one tick -----------------------------------------------------------------

test("(g) a burst of scrubs in one tick asks main for the last output only, and none when it ends where it began", async () => {
  const r = await open();
  try {
    const n = r.seen.out.length;
    r.dispatch(out(0), out(1), out(0), out(1), out(2));
    await quiesce(r);
    assert.equal(r.seen.out.length - n, 0, "output 2 is shown already, and every other was left before main was asked");
    r.dispatch(out(0), out(1), out(0));
    await quiesce(r);
    assert.deepEqual(r.seen.out.slice(n).map((q) => (q as OutReq).output), [0], "one read, of the last output");
    assert.equal(r.store.get().particles!.frame!.output, 0);
  } finally {
    done(r);
  }
});

test("(g) a burst of picks in one tick reads the last pick list's rows and history only", async () => {
  const r = await open([history(POS_Y)]);
  try {
    r.dispatch(pick(10), pick(10, 11), pick(8, 10, 11));
    await quiesce(r);
    assert.deepEqual(r.seen.pick.map((q) => (q as { ids: number[] }).ids), [[8, 10, 11]]);
    assert.deepEqual(r.seen.hist.map((q) => (q as HistReq).ids), [[8, 10, 11]]);
    assert.deepEqual(r.store.get().particles!.pickInfo!.ids, [8, 10, 11]);
  } finally {
    done(r);
  }
});

// ---- the particle harness waits for the frame of the key it asked ---------------------------------

test("(h) the capture harness waits for the frame of the look it set, not the previous key's ready frame", async () => {
  const g = globalThis as { requestAnimationFrame?: (f: () => void) => number };
  const had = g.requestAnimationFrame;
  g.requestAnimationFrame = (f) => setTimeout(f, 0) as unknown as number;
  let shown: ParticleFrame | null = null;
  let still!: () => void;
  const stilled = new Promise<void>((res) => (still = res));
  const ref: { r?: R } = {};
  const r = rig({ extra: { particleHarnessDone: async () => undefined, particleHarnessStill: async () => { shown = ref.r!.frames.at(-1) ?? null; still(); } } });
  ref.r = r;
  try {
    // A slow read: the colour the capture asks for is not on screen when the previous key's frame is.
    r.fault.out = async (req: OutReq) => {
      await new Promise((x) => setTimeout(x, 300));
      return r.host.readParticleOutput(req);
    };
    const job = { op: "capture", set: { model: null, geometry: null, results: ALL, particles: null }, colour: EPS, output: null, grid: false, byBody: false, hidden: [], picked: [], history: null, relative: false, t0: Date.now(), scrubMs: 0 };
    await r.effects.runParticleHarness(job as unknown as Parameters<Effects["runParticleHarness"]>[0]);
    await stilled;
    const f = shown as ParticleFrame | null;
    assert.equal(f?.scalar?.[0], 2e-4, "coloured by the field the capture asked, not the default one");
  } finally {
    g.requestAnimationFrame = had;
    done(r);
  }
});
