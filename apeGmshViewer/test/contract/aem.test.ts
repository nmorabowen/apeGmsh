// ADR 0145 D5 (S9i): the AEM reads are Jobs (src/effects/aem.ts): the index the open results file calls for
// (its ON_AEM_BLOCKS stages), and the frame the state names (the static model of a stage, the step of an output,
// the look), through the real Effects over the fork's AEM fixtures (tests/fixtures/aem, read by main's own
// reader) whose doors the test holds, counts and faults. A second and third stage are the second and third
// fixture's, answered through the same doors (the fixtures hold one stage each).
//
// This file asks the effects and the state only (the files opened, the AEM the state holds, the frame drawn, the doors
// main was asked), so it runs unchanged on the effects before the port; which of it is red there is behaviour the
// port changed. The one thing it needs from the new code, the key the frame wanted, is looked up when it exists: on
// the old code the wait is status-blind (the frame ready for the stage and the output shown). What reads the new
// specs themselves is in aemJobs.test.ts.
//
// (a) path independence: A -> B -> A (the stage, the output, another file, the file closed, the file read again, B
//     begun and never landed) equals a fresh store and effects that went straight to A;
// (b) latest wins: under every completion order of 2 and 3 held reads, at each level (the file's index, a stage's
//     model, an output's step), only the latest request lands;
// (c) a persistent failure ends failed with its reason in one try and stands while its key holds: a refusal, a door
//     that throws, a bridge with no door, a file that changed on disk; (i) and an answer to another request;
// (d) A fails once, B is asked and never lands, then A equals a fresh run at A;
// (e) a superseded request that fails is not tried again;
// (f) no unrelated gesture reads again; (h) what a cache holds is not asked for: the model while the output moves;
// (g) a burst in one tick asks main for the last request only;
// (k) the harness waits for the key it asked for;
// (n) a frame turned off leaves no status behind, loading or stale;
// (l) closing the AEM: a read still out never lands, nothing is left loading, and what was read is not kept.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import v8 from "node:v8";
import vm from "node:vm";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge, type FrameTarget } from "../../src/effects.ts";
import { ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import type { AemFrame } from "../../src/renderer/aem.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { Event, State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
/** The 2-D fixture (12 outputs, interfaces), a 3-D one (6 outputs) and a longer 2-D one (40 outputs). */
const P = repo("tests/fixtures/aem/fork_9b0265edc_v1m4/aem_2d_v1m4.ladruno");
const Q = repo("tests/fixtures/aem/fork_9b0265edc_v1m4/aem_3d_v1m4.ladruno");
const R = repo("tests/fixtures/aem/fork_9b0265edc_v1m4/aem_2d_v1m4_transient.ladruno");
const QUAD = repo("tests/fixtures/ladruno/quad2d.ladruno");

interface OpenedSet {
  model: null;
  geometry: null;
  results: string | null;
  particles: null;
}
const files = (results: string | null): OpenedSet => ({ model: null, geometry: null, results, particles: null });
const A = files(P);
const B = files(Q);
const C = files(R);
const CLOSED = files(null);

type Door = "idx" | "model" | "out";
type Held = { args: unknown[]; answer: (a?: unknown) => void };

// The key the frame wanted, when the code has one to say (the port's `aemFrameKey`); status-blind before it (k).
const frameKeyOf: ((s: State) => string | null) | undefined = ((await import("../../src/effects/aem.ts")) as { aemFrameKey?: (s: State) => string | null }).aemFrameKey;

// Taking arrays through a WeakRef tells whether anything kept them: `gc` is the engine's, made reachable here.
v8.setFlagsFromString("--expose-gc");
const gc = vm.runInNewContext("gc") as () => void;
const sleep = (ms: number) => new Promise((x) => setTimeout(x, ms));

/** The stages of the first file after its own: the second and third fixture's, answered through the same doors. */
const EXTRA = [Q, R];

/**
 * A fresh store and effects over main's own reader, whose AEM doors the test can hold, count and fault. `stages` is
 * how many stages the first fixture's index tells (1 to 3): the others are read from the other fixtures.
 */
async function rig(opts: { record?: boolean; stages?: 1 | 2 | 3; noDoors?: Door[]; watch?: WeakRef<object>[] } = {}) {
  const store = new Store();
  const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
  const stages = opts.stages ?? 1;
  const extra = await Promise.all(
    EXTRA.slice(0, stages - 1).map(async (file) => {
      const h = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
      await h.open(file);
      return { file, host: h };
    }),
  );
  const frames: (AemFrame | null)[] = [];
  const seen: Record<Door, unknown[][]> = { idx: [], model: [], out: [] };
  const held: Record<Door, Held[]> = { idx: [], model: [], out: [] };
  const hold: Record<Door, boolean> = { idx: false, model: false, out: false };
  const fault: Record<Door, ((...args: never[]) => unknown) | null> = { idx: null, model: null, out: null };
  const door = (d: Door, real: (...args: never[]) => unknown) => (...args: never[]) => {
    seen[d].push(args);
    if (fault[d]) return Promise.resolve(fault[d]!(...args));
    if (hold[d]) return new Promise((resolve) => held[d].push({ args, answer: (a) => resolve(a ?? real(...args)) }));
    return Promise.resolve(real(...args));
  };
  /** Copies of the arrays an answer carries, so what is watched is the effects' own and not the reader's. */
  const copy = <T,>(res: T): T => {
    const r = res as { ok?: boolean; model?: { centroid0: Float64Array }; displacement?: Float64Array };
    if (r.ok !== true) return res;
    if (r.model) r.model = { ...r.model, centroid0: Float64Array.from(r.model.centroid0) };
    if (r.displacement) r.displacement = Float64Array.from(r.displacement);
    if (opts.watch) {
      if (r.model) opts.watch.push(new WeakRef(r.model.centroid0));
      if (r.displacement) opts.watch.push(new WeakRef(r.displacement));
    }
    return res;
  };
  const owner = (stage: string) => (stage === "stage_0" ? null : extra[Number(stage.slice(6)) - 1]!);
  const bridge: Record<string, unknown> = {
    openModel: async () => ({ ok: false, error: "no model in this test" }),
    openResults: (path: string) => host.open(path),
    aemIndex: door("idx", async (path: string) => {
      const real = await host.aemIndex(path);
      if (!real.ok || path !== P || extra.length === 0) return real;
      const more = await Promise.all(
        extra.map(async (x, i) => {
          const ix = await x.host.aemIndex(x.file);
          if (!ix.ok) throw new Error(ix.error);
          return { ...ix.stages[0]!, id: `stage_${i + 1}`, name: `stage ${i + 1}` };
        }),
      );
      return { ...real, stages: [...real.stages, ...more] } as never;
    }),
    readAemModel: door("model", async (req: { path: string; stage: string }) => {
      const o = owner(req.stage);
      return copy(await (o ? o.host.readAemModel({ path: o.file, stage: "stage_0" }) : host.readAemModel(req))) as never;
    }),
    readAemOutput: door("out", async (req: { path: string; stage: string; output: number; seq: number }) => {
      const o = owner(req.stage);
      return copy(await (o ? o.host.readAemOutput({ ...req, path: o.file, stage: "stage_0" }) : host.readAemOutput(req))) as never;
    }),
  };
  for (const d of opts.noDoors ?? []) delete bridge[{ idx: "aemIndex", model: "readAemModel", out: "readAemOutput" }[d]];
  const effects = new Effects(store, new BlobStore(), bridge as unknown as Bridge);
  const target: FrameTarget = { frameTo: () => {}, showAem: (f) => void (opts.record === false ? undefined : frames.push(f)) };
  effects.setFrameTarget(target);
  effects.setThemeTarget({ documentElement: { style: { setProperty() {} }, dataset: {}, setAttribute() {} }, getElementById: () => ({}) } as unknown as Document);
  return { store, host, extra, effects, frames, seen, held, hold, fault, dispatch: (...es: Event[]) => es.forEach((e) => store.dispatch(e)) };
}
type Rig = Awaited<ReturnType<typeof rig>>;

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000 && !cond(); i++) await sleep(5);
  assert.ok(cond(), what);
}

/** The AEM read and drawn: ready, and the frame the state names is the one the store holds ready (its key, when the code says it). */
function drawn(s: State): boolean {
  const a = s.aem;
  if (a?.status !== "ready") return false;
  const key = frameKeyOf ? frameKeyOf(s) : "any";
  if (key === null) return true;
  const f = a.frame;
  if (f?.status !== "ready" || f.stage !== a.stage || f.output !== a.output) return false;
  return frameKeyOf ? f.key === key : true;
}

/** Quiescence: the AEM is drawn, and every queued landing landed (a few turns of the loop either way). */
async function settle(r: Rig): Promise<void> {
  for (let round = 0; round < 3; round++) {
    await until(() => drawn(r.store.get()), `the AEM did not settle: ${JSON.stringify(r.store.get().aem?.status)} ${JSON.stringify(r.store.get().aem?.error)} ${JSON.stringify(r.store.get().aem?.frame)}`);
    await flush();
  }
}

async function open(set: OpenedSet, opts: Parameters<typeof rig>[0] = {}): Promise<Rig> {
  const r = await rig(opts);
  r.effects.openSet(set);
  await settle(r);
  return r;
}

function done(...rs: Rig[]) {
  for (const r of rs) {
    r.effects.dispose();
    r.host.close();
    r.extra.forEach((x) => x.host.close());
  }
}

/** What the frame drawn last says, without what is the effects' own (the camera fit, the generation in the stage key). */
function frameOf(f: AemFrame | null) {
  if (f === null) return null;
  const { fit: _fit, stageKey: _stageKey, ...rest } = f;
  return rest;
}

/** What the state and the viewport say of the AEM read. */
function observed(r: Rig) {
  return { aem: r.store.get().aem, frame: frameOf(r.frames.at(-1) ?? null) };
}

/** The doors main was asked, counted. */
const asked = (r: Rig) => ({ idx: r.seen.idx.length, model: r.seen.model.length, out: r.seen.out.length });

function permutations<T>(xs: readonly T[]): T[][] {
  if (xs.length <= 1) return [[...xs]];
  return xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p]));
}

/** The stage and output of every frame the state reported ready, as they landed. */
function landings(r: Rig): string[] {
  const landed: string[] = [];
  r.store.subscribe((s, prev) => {
    const f = s.aem?.frame;
    if (f?.status === "ready" && f !== prev.aem?.frame) landed.push(`${f.stage}/${f.output}`);
  });
  return landed;
}

const stage = (n: number): Event => ({ type: "setAemStage", stage: n });
const output = (n: number): Event => ({ type: "setAemOutput", output: n });

// ---- (a) path independence ------------------------------------------------------------------

/** `walk` on effects that opened `A`, then straight to the end state on other fresh effects; both settled. */
async function walkVsFresh(walk: (r: Rig) => Promise<void>, opts: { stages?: 1 | 2 | 3; end?: Event[] } = {}) {
  const a = await open(A, { stages: opts.stages });
  const b = await open(A, { stages: opts.stages });
  try {
    b.dispatch(...(opts.end ?? []));
    await walk(a);
    await settle(a);
    await settle(b);
    return { path: observed(a), fresh: observed(b) };
  } finally {
    done(a, b);
  }
}

test("(a) the output, A -> B -> A, equals a fresh run at A", async () => {
  const res = await walkVsFresh(
    async (r) => {
      r.dispatch(output(3));
      await settle(r);
      r.dispatch(output(7));
      await settle(r);
      r.dispatch(output(3));
    },
    { end: [output(3)] },
  );
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the stage, A -> B -> A, equals a fresh run at A", async () => {
  const res = await walkVsFresh(
    async (r) => {
      r.dispatch(stage(1));
      await settle(r);
      assert.equal(r.store.get().aem!.frame!.stage, 1);
      r.dispatch(stage(0));
    },
    { stages: 2 },
  );
  assert.deepEqual(res.path, res.fresh);
});

test("(a) the colour and the look, A -> B -> A, equal a fresh run at A", async () => {
  const res = await walkVsFresh(async (r) => {
    r.dispatch({ type: "setAemColour", colour: "KE" }, { type: "setDeformScale", scale: 3 });
    await settle(r);
    r.dispatch({ type: "setAemColour", colour: "|u|" }, { type: "setDeformScale", scale: 1 });
  });
  assert.deepEqual(res.path, res.fresh);
});

test("(a) A -> another file -> A, and A -> closed -> A, equal a fresh run at A, and the file is read again each time", async () => {
  const other = await walkVsFresh(async (r) => {
    // The results being read (the other file has no state yet) hold the AEM as it is: it never closes and opens again.
    const closes: number[] = [];
    r.store.subscribe((s) => void (s.aem === null && closes.push(1)));
    r.effects.openSet(B);
    await until(() => r.store.get().aem?.path === Q && r.store.get().aem?.status === "ready", "the other file opened");
    assert.equal(r.store.get().aem!.stages[0]!.ndm, 3);
    assert.deepEqual(closes, [], "A's AEM was held until the other file's replaced it");
    r.effects.openSet(A);
  });
  assert.deepEqual(other.path, other.fresh);
  const closed = await walkVsFresh(async (r) => {
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().aem === null, "the AEM closed");
    assert.equal(r.frames.at(-1), null, "nothing is drawn once it is closed");
    r.effects.openSet(A);
  });
  assert.deepEqual(closed.path, closed.fresh);
  // The reopened file draws again, and the camera fits again: a fresh open.
  const a = await open(A);
  try {
    a.effects.openSet(CLOSED);
    await until(() => a.store.get().aem === null, "closed");
    await flush();
    const n = asked(a);
    a.effects.openSet(A);
    await settle(a);
    const m = asked(a);
    assert.deepEqual([m.idx - n.idx, m.model - n.model, m.out - n.out], [1, 1, 1], "read again, as a fresh run at A would");
    assert.equal(a.frames.filter((f) => f?.fit === true).length, 2, "the camera fits the file each time it is opened");
  } finally {
    done(a);
  }
});

test("(a) the file read again keeps the output and the colour, reads the index once more, and equals a fresh run at the same state", async () => {
  const state: Event[] = [output(4), { type: "setAemColour", colour: "KE" }];
  const a = await open(A);
  const b = await open(A);
  try {
    a.dispatch(...state);
    b.dispatch(...state);
    await settle(a);
    await settle(b);
    const n = a.seen.idx.length;
    assert.ok(await a.effects.openResults(P));
    await settle(a);
    assert.equal(a.seen.idx.length - n, 1, "the AEM is indexed again, once");
    assert.equal(a.store.get().aem!.output, 4, "the output stays across the file read again");
    assert.deepEqual(observed(a), observed(b));
  } finally {
    done(a, b);
  }
});

test("(a) the file read again reads the model and the step of its stage again, and the viewport is told the stage buffers are others", async () => {
  const r = await open(A);
  try {
    const key = r.frames.at(-1)!.stageKey;
    const n = asked(r);
    assert.ok(await r.effects.openResults(P));
    await settle(r);
    const m = asked(r);
    assert.deepEqual([m.idx - n.idx, m.model - n.model, m.out - n.out], [1, 1, 1], "the index, the model and the step, each once");
    assert.notEqual(r.frames.at(-1)!.stageKey, key, "the geometry the viewport built is for another read");
  } finally {
    done(r);
  }
});

test("(a) A -> B begun and never landed -> A: the index, the stage and the output equal a fresh run at A", async () => {
  // The index: another file asked and held, the first reopened.
  const idx = await open(A);
  const idxFresh = await open(A);
  try {
    idx.hold.idx = true;
    idx.effects.openSet(B);
    await until(() => idx.held.idx.length === 1, "B's index was asked");
    idx.effects.openSet(A);
    // The file is read again (its results are another object), so A's index is asked too; B's answer, late, lands nowhere.
    await until(() => idx.held.idx.length === 2, "A's index was asked again");
    idx.hold.idx = false;
    idx.held.idx[1]!.answer();
    await flush();
    idx.held.idx[0]!.answer();
    await settle(idx);
    await sleep(60);
    assert.deepEqual(observed(idx), observed(idxFresh));
    assert.equal(idx.store.get().aem!.path, P);
  } finally {
    done(idx, idxFresh);
  }
  // The stage: its model asked and held, the first stage shown again.
  const st = await open(A, { stages: 2 });
  const stFresh = await open(A, { stages: 2 });
  try {
    st.hold.model = true;
    st.dispatch(stage(1));
    await until(() => st.held.model.length === 1, "the other stage's model was asked");
    const n = asked(st);
    st.dispatch(stage(0));
    await flush();
    st.held.model[0]!.answer();
    st.hold.model = false;
    await settle(st);
    await sleep(60);
    assert.deepEqual(observed(st), observed(stFresh));
    assert.equal(st.store.get().aem!.stage, 0);
    assert.equal(asked(st).idx, n.idx, "the index is not read again");
    assert.deepEqual(asked(st), n, "the stopped model read goes no further: no step is asked for it");
    // And it did not take the model kept for the stage shown: scrubbing there asks the step alone.
    st.dispatch(output(5));
    await settle(st);
    const m = asked(st);
    assert.deepEqual([m.model - n.model, m.out - n.out], [0, 1], "the model of the stage shown was kept");
  } finally {
    done(st, stFresh);
  }
  // The output: its step asked and held, the first output shown again, from what was read: no door is asked.
  const out = await open(A);
  const outFresh = await open(A);
  try {
    const last = out.store.get().aem!.output;
    out.hold.out = true;
    out.dispatch(output(2));
    await until(() => out.held.out.length === 1, "the other output's step was asked");
    const n = asked(out);
    out.dispatch(output(last));
    await flush();
    out.held.out[0]!.answer();
    out.hold.out = false;
    await settle(out);
    await sleep(60);
    assert.deepEqual(observed(out), observed(outFresh));
    assert.deepEqual(asked(out), n, "the output that was shown is drawn again from what was read");
  } finally {
    done(out, outFresh);
  }
});

// ---- (b) latest wins ------------------------------------------------------------------------

/** One ask: what moves the state to it, and the door whose read it holds. */
interface Ask {
  name: string;
  go: (r: Rig) => void;
  door: Door;
}
const openAsk = (name: string, set: OpenedSet): Ask => ({ name, go: (r) => r.effects.openSet(set), door: "idx" });
const stageAsk = (n: number): Ask => ({ name: `stage ${n}`, go: (r) => r.dispatch(stage(n)), door: "model" });
const outputAsk = (n: number): Ask => ({ name: `output ${n}`, go: (r) => r.dispatch(output(n)), door: "out" });
const LEVELS: { level: string; stages?: 1 | 2 | 3; asks: Ask[]; end: Event[]; endSet: OpenedSet }[] = [
  { level: "the index", asks: [openAsk("B", B), openAsk("C", C)], end: [], endSet: C },
  { level: "the index", asks: [openAsk("B", B), openAsk("C", C), openAsk("A", A)], end: [], endSet: A },
  { level: "a model", stages: 2, asks: [stageAsk(1)], end: [stage(1)], endSet: A },
  { level: "a model", stages: 3, asks: [stageAsk(1), stageAsk(2)], end: [stage(2)], endSet: A },
  { level: "a step", asks: [outputAsk(2), outputAsk(5)], end: [output(5)], endSet: A },
  { level: "a step", asks: [outputAsk(2), outputAsk(5), outputAsk(7)], end: [output(7)], endSet: A },
];
for (const L of LEVELS) {
  const asks = L.asks;
  for (const order of permutations(asks.map((_, i) => i))) {
    test(`(b) latest wins at ${L.level}: ${asks.map((a) => a.name).join(" -> ")}, answered in order ${order.join(",")}`, async () => {
      const r = await open(A, { stages: L.stages });
      const fresh = await open(L.endSet, { stages: L.stages });
      try {
        fresh.dispatch(...L.end);
        await settle(fresh);
        const landed = landings(r);
        r.hold[asks[0]!.door] = true;
        const heldAt = { idx: 0, model: 0, out: 0 };
        const mine: Held[] = [];
        for (const a of asks) {
          a.go(r);
          await until(() => r.held[a.door].length > heldAt[a.door], `${a.name} asked its read`);
          mine.push(r.held[a.door][heldAt[a.door]++]!);
          await flush();
        }
        for (const i of order) {
          mine[i]!.answer();
          await flush();
        }
        r.hold[asks[0]!.door] = false;
        await settle(r);
        await sleep(30);
        assert.deepEqual(observed(r), observed(fresh));
        const f = fresh.store.get().aem!.frame!;
        assert.ok(landed.every((l) => l === `${f.stage}/${f.output}`), `only the latest request's frame lands: ${JSON.stringify(landed)} (wanted ${f.stage}/${f.output})`);
      } finally {
        done(r, fresh);
      }
    });
  }
}

// ---- (c) a persistent failure ---------------------------------------------------------------

test("(c) an index main refuses ends failed with its reason in one try, stands while its file holds, and A -> B -> A tries it again", async () => {
  const r = await rig();
  try {
    r.fault.idx = () => ({ ok: false, error: "truncated index" });
    r.effects.openSet(A);
    await until(() => r.store.get().aem?.status === "failed", "the index failed");
    assert.equal(r.store.get().aem!.error, "truncated index");
    assert.equal(r.seen.idx.length, 1, "one try: a refusal is the request's outcome");
    r.dispatch({ type: "setTheme", theme: "light" } as Event, { type: "setContourCmap", cmap: "viridis" } as Event);
    await sleep(60);
    await flush();
    assert.equal(r.seen.idx.length, 1, "it is not asked again for what is not the file");
    assert.equal(r.store.get().aem!.status, "failed", "and is not left loading");
    r.fault.idx = null;
    r.effects.openSet(B);
    await settle(r);
    r.effects.openSet(A);
    await settle(r);
    assert.equal(r.store.get().aem!.error, null, "the failure is forgotten with its key");
    assert.equal(r.seen.idx.length, 3, "A is asked again, as a fresh run at A would");
  } finally {
    done(r);
  }
});

test("(c) a model or a step main refuses fails the frame with its reason in one try, never loading; its key asked again is tried again", async () => {
  for (const door of ["model", "out"] as const) {
    const r = await rig();
    try {
      const refuse = (error: string) => (req: { seq?: number }) => ({ ok: false, seq: req.seq, error });
      r.fault[door] = refuse(`no ${door}`) as never;
      r.effects.openSet(A);
      await until(() => r.store.get().aem?.frame?.status === "failed", `the ${door} read failed the frame`);
      assert.equal(r.store.get().aem!.frame!.error, `no ${door}`);
      assert.equal(r.seen[door].length, 1, "one try");
      r.dispatch({ type: "setTheme", theme: "light" } as Event);
      await sleep(60);
      await flush();
      assert.equal(r.seen[door].length, 1, "not asked again for what is not the frame");
      assert.equal(r.store.get().aem!.frame!.status, "failed", "and not left loading");
      // Another output reads (the model door does not ask again for the same stage: its answer is the first output's); then the output that failed is asked again.
      const failedOutput = r.store.get().aem!.output;
      r.fault[door] = null;
      r.dispatch(output(1));
      await settle(r);
      r.fault[door] = refuse("again") as never;
      r.dispatch(output(failedOutput));
      // The model is kept, so only the step door can fail it again.
      if (door === "out") await until(() => r.store.get().aem?.frame?.status === "failed" && r.store.get().aem?.frame?.error === "again", "it fails again with the new reason");
      else await settle(r);
    } finally {
      done(r);
    }
  }
});

test("(c) a door that throws, a bridge with no door, and a file that changed on disk fail the key with their reasons, never loading", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const thrown = await rig();
  try {
    thrown.fault.idx = () => Promise.reject(new RangeError("door closed"));
    thrown.effects.openSet(A);
    await until(() => thrown.store.get().aem?.status === "failed", "the thrown door failed the index");
    assert.equal(thrown.store.get().aem!.error, "door closed");
  } finally {
    done(thrown);
  }
  const thrownOut = await rig();
  try {
    thrownOut.fault.out = () => Promise.reject(new RangeError("step door closed"));
    thrownOut.effects.openSet(A);
    await until(() => thrownOut.store.get().aem?.frame?.status === "failed", "the thrown door failed the frame");
    assert.equal(thrownOut.store.get().aem!.frame!.error, "step door closed");
  } finally {
    done(thrownOut);
  }
  for (const [door, reason, onFrame] of [["idx", /no AEM reader/, false], ["model", /no AEM model reader/, true], ["out", /no AEM output reader/, true]] as const) {
    const none = await rig({ noDoors: [door] });
    try {
      none.effects.openSet(A);
      await until(() => (onFrame ? none.store.get().aem?.frame?.status === "failed" : none.store.get().aem?.status === "failed"), `no ${door} door fails its read`);
      assert.match((onFrame ? none.store.get().aem!.frame!.error : none.store.get().aem!.error)!, reason);
    } finally {
      done(none);
    }
  }
  for (const door of ["idx", "model", "out"] as const) {
    const r = await rig();
    try {
      let once = true;
      r.fault[door] = (...args: never[]) => {
        if (once) {
          once = false;
          return { ok: false, changed: true, seq: (args[0] as { seq?: number } | undefined)?.seq, error: "changed on disk" };
        }
        return door === "idx" ? r.host.aemIndex(args[0] as never) : door === "model" ? r.host.readAemModel(args[0] as never) : r.host.readAemOutput(args[0] as never);
      };
      r.effects.openSet(A);
      await settle(r);
      assert.equal(r.store.get().aem!.status, "ready", `indexed again once the file is read again (${door})`);
      assert.ok(r.seen.idx.length >= 2, `the file changed under ${door}: the file is indexed again`);
    } finally {
      done(r);
    }
  }
});

test("(i) an answer to another request: a refusal carrying another seq fails the frame with main's reason; an ok answer to another seq fails it with its own, never loading", async () => {
  const refused = await rig();
  try {
    refused.fault.out = () => ({ ok: false, seq: 99999, error: "refused by main" });
    refused.effects.openSet(A);
    await until(() => refused.store.get().aem?.frame?.status === "failed", "the refusal settled the frame");
    assert.equal(refused.store.get().aem!.frame!.error, "refused by main");
  } finally {
    done(refused);
  }
  const echoed = await rig();
  try {
    echoed.fault.out = (req: { seq: number; path: string; stage: string; output: number }) => echoed.host.readAemOutput({ ...req, seq: req.seq + 1000 });
    echoed.effects.openSet(A);
    await until(() => echoed.store.get().aem?.frame?.status === "failed", "the answer to another request settled the frame");
    assert.match(echoed.store.get().aem!.frame!.error!, /answered request/);
  } finally {
    done(echoed);
  }
});

// ---- (d) a transient failure, then a request that never lands ---------------------------------

test("(d) A fails once, B is asked and never lands, then A equals a fresh run at A", async () => {
  const r = await rig();
  const f = await open(A);
  try {
    let n = 0;
    r.fault.out = (req: { seq: number }) => (n++ === 0 ? { ok: false, seq: req.seq, error: "transient" } : r.host.readAemOutput(req as never));
    r.effects.openSet(A);
    await until(() => r.store.get().aem?.frame?.status === "failed", "A failed");
    const a = r.store.get().aem!.output;
    r.hold.out = true;
    r.fault.out = null;
    r.dispatch(output(1));
    await until(() => r.held.out.length === 1, "B was asked");
    r.dispatch(output(a));
    r.hold.out = false;
    await settle(r);
    assert.deepEqual(observed(r), observed(f));
    assert.equal(r.store.get().aem!.frame!.status, "ready");
    r.held.out[0]!.answer();
    await flush();
    assert.deepEqual(observed(r), observed(f), "B never lands");
  } finally {
    done(r, f);
  }
});

// ---- (e) a superseded request that fails is not tried again -----------------------------------

test("(e) a request that is superseded and then fails is not tried again, and does not take the frame of the one that replaced it", async () => {
  const r = await open(A);
  try {
    r.hold.out = true;
    r.dispatch(output(2));
    await until(() => r.held.out.length === 1, "output 2 was asked");
    r.dispatch(output(5));
    await until(() => r.held.out.length === 2, "output 5 was asked");
    const n = asked(r);
    r.held.out[0]!.answer({ ok: false, seq: (r.held.out[0]!.args[0] as { seq: number }).seq, error: "superseded and failed" });
    await flush();
    r.hold.out = false;
    r.held.out[1]!.answer();
    await settle(r);
    await sleep(40);
    assert.deepEqual(asked(r), n, "no door was asked again for the request that was replaced");
    assert.equal(r.store.get().aem!.frame!.status, "ready");
    assert.equal(r.store.get().aem!.frame!.output, 5);
  } finally {
    done(r);
  }
});

// ---- (f) no unrelated gesture reads again, and what a cache holds is not asked for -----------------

test("(f) the look, the colour, a theme and the blocks off and on read no door again", async () => {
  const r = await open(A);
  try {
    const n = asked(r);
    r.dispatch(
      { type: "setTheme", theme: "light" } as Event,
      { type: "setContourCmap", cmap: "viridis" } as Event,
      { type: "setDeformScale", scale: 5 },
      { type: "setOpacity", value: 0.5 } as Event,
      { type: "setCracks", minDamage: 0.2 },
      { type: "setAemColour", colour: "KE" },
    );
    await settle(r);
    r.dispatch({ type: "setAemOn", on: false });
    await sleep(20);
    await flush();
    r.dispatch({ type: "setAemOn", on: true });
    await settle(r);
    assert.deepEqual(asked(r), n);
  } finally {
    done(r);
  }
});

test("(h) the model of a stage is read once while its outputs are scrubbed, and another stage's is read when it is shown", async () => {
  const r = await open(A, { stages: 2 });
  try {
    assert.deepEqual(asked(r), { idx: 1, model: 1, out: 1 });
    for (const k of [0, 3, 5]) {
      r.dispatch(output(k));
      await settle(r);
    }
    assert.deepEqual(asked(r), { idx: 1, model: 1, out: 4 }, "each output asked once; the model never again");
    r.dispatch(stage(1));
    await settle(r);
    assert.equal(asked(r).model, 2, "the other stage's model is read");
  } finally {
    done(r);
  }
});

// ---- (g) a burst in one tick -----------------------------------------------------------------

test("(o) a frame is pushed once per value: what is not the frame pushes none, and a target attached late is given the frame drawn", async () => {
  const r = await open(A);
  try {
    const n = r.frames.length;
    r.dispatch({ type: "setTheme", theme: "light" } as Event);
    r.dispatch({ type: "setTheme", theme: "dark" } as Event);
    await flush();
    assert.equal(r.frames.length - n, 0, "a theme is not a frame");
    const late: (AemFrame | null)[] = [];
    r.effects.setFrameTarget(null);
    r.effects.setFrameTarget({ frameTo: () => {}, showAem: (f) => void late.push(f) });
    assert.equal(late.length, 1, "the frame drawn is pushed to the target attached after it");
    assert.notEqual(late[0], null);
  } finally {
    done(r);
  }
});

test("(g) a burst of outputs in one tick asks main for the last output only, and none when it ends where it began", async () => {
  const r = await open(A);
  try {
    const n = asked(r);
    r.dispatch(output(1), output(2), output(3));
    await settle(r);
    assert.equal(asked(r).out - n.out, 1, "one read, of the last output");
    assert.equal((r.seen.out.at(-1)![0] as { output: number }).output, 3);
    const m = asked(r);
    r.dispatch(output(7), output(8), output(3));
    await settle(r);
    assert.deepEqual(asked(r), m, "back where it began before main was asked: nothing is read");
    assert.equal(r.store.get().aem!.output, 3);
  } finally {
    done(r);
  }
});

test("(g) a burst of files in one tick asks main for the last index only, and none when it ends where it began", async () => {
  const r = await rig();
  try {
    r.effects.openSet(A);
    r.effects.openSet(CLOSED);
    r.effects.openSet(A);
    await settle(r);
    assert.equal(r.seen.idx.length, 1, "one read, of the last file");
    r.effects.openSet(CLOSED);
    r.effects.openSet(A);
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().aem === null, "closed");
    await flush();
    assert.equal(r.seen.idx.length, 1, "closed before main was asked again");
  } finally {
    done(r);
  }
});

test("(g) a file read again twice in one tick asks main for its index once, and the frame is the one of the file as it ended", async () => {
  const r = await open(A);
  try {
    const n = asked(r);
    const info = r.store.get().results!;
    const again = () => ({ type: "resultsLoaded", info: { ...info }, sizeBytes: 0, readMs: 0, warnings: [] }) as Event;
    r.dispatch(again(), again());
    await settle(r);
    await sleep(40);
    const m = asked(r);
    assert.deepEqual([m.idx - n.idx, m.model - n.model, m.out - n.out], [1, 1, 1], "the index, the model and the step, each asked once for the file as it ended");
    assert.equal(r.store.get().aem!.frame!.status, "ready");
  } finally {
    done(r);
  }
});

// ---- (n) a frame turned off leaves no status behind -----------------------------------------------

test("(n) the blocks turned off take the frame's status with them, loading or stale, and on again they are drawn as a fresh run would", async () => {
  const r = await open(A);
  const f = await open(A);
  try {
    assert.equal(r.store.get().aem!.frame!.status, "ready");
    r.dispatch({ type: "setAemOn", on: false });
    await flush();
    assert.equal(r.store.get().aem!.frame, null, "no stale frame is left for blocks that are not drawn");
    assert.equal(r.frames.at(-1), null, "and nothing is drawn");
    // Off while a read is out: it is not left loading.
    r.hold.out = true;
    r.dispatch({ type: "setAemOn", on: true }, output(2));
    await until(() => r.held.out.length === 1, "the step was asked");
    await until(() => r.store.get().aem?.frame?.status === "loading", "and is loading");
    r.dispatch({ type: "setAemOn", on: false });
    await flush();
    assert.equal(r.store.get().aem!.frame, null, "turned off while loading: not left loading");
    r.held.out[0]!.answer();
    await flush();
    assert.equal(r.store.get().aem!.frame, null, "the stopped read never lands");
    r.hold.out = false;
    r.dispatch({ type: "setAemOn", on: true });
    f.dispatch(output(2));
    await settle(r);
    await settle(f);
    assert.deepEqual(observed(r), observed(f));
  } finally {
    done(r, f);
  }
});

// ---- (l) closing the AEM --------------------------------------------------------------------------

test("(l) a read still out when the AEM closes never lands, and nothing is left loading or asked afterwards", async () => {
  const r = await rig();
  try {
    r.hold.idx = true;
    r.effects.openSet(A);
    await until(() => r.held.idx.length === 1, "the index was asked");
    await until(() => r.store.get().aem?.status === "loading", "and is loading");
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().aem === null, "closing takes the loading AEM with it");
    r.held.idx[0]!.answer();
    await flush();
    await sleep(40);
    assert.equal(r.store.get().aem, null, "the stopped read never lands");
    assert.equal(r.seen.idx.length, 1, "and nothing asks again");
    assert.equal(r.frames.at(-1) ?? null, null);
    // Asked again when wanted again.
    r.effects.openSet(A);
    await until(() => r.held.idx.length === 2, "asked afresh");
    r.hold.idx = false;
    r.held.idx[1]!.answer();
    await settle(r);
    assert.equal(r.store.get().aem!.status, "ready");
  } finally {
    done(r);
  }
  // A frame read out when the file closes.
  const s = await open(A);
  try {
    s.hold.out = true;
    s.dispatch(output(2));
    await until(() => s.held.out.length === 1, "the step was asked");
    s.effects.openSet(CLOSED);
    await until(() => s.store.get().aem === null, "closed");
    s.held.out[0]!.answer();
    await flush();
    await sleep(40);
    assert.equal(s.store.get().aem, null);
    assert.equal(s.frames.at(-1) ?? null, null, "the frame of a closed file is never drawn");
  } finally {
    done(s);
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

test("(l) closing the AEM keeps none of what was read: the model and the steps of every stage shown are collected", async () => {
  const watch: WeakRef<object>[] = [];
  // No frame is recorded and no door holds a read: the test itself keeps nothing.
  const r = await open(A, { record: false, watch, stages: 2 });
  try {
    r.dispatch(output(1));
    await settle(r);
    r.dispatch(stage(1));
    await settle(r);
    assert.ok(watch.length >= 4, `the model and steps were read (${watch.length})`);
    r.effects.openSet(CLOSED);
    await until(() => r.store.get().aem === null, "closed");
    await flush();
    assert.ok(await collected(watch), "the arrays read were still held after the AEM closed");
  } finally {
    done(r);
  }
});

test("(l) another file's index begun drops what the first file's index read, though main never answers", async () => {
  const watch: WeakRef<object>[] = [];
  const r = await open(A, { record: false, watch });
  try {
    assert.ok(watch.length >= 2);
    r.hold.idx = true;
    r.effects.openSet(B);
    await until(() => r.held.idx.length === 1 && r.store.get().aem?.path === Q, "the other file's index began");
    await flush();
    assert.ok(await collected(watch), "the arrays read for the first file were still held while the other's index was out");
  } finally {
    done(r);
  }
});

test("(l) a file read again drops what the old index read: the old model and step are collected", async () => {
  const watch: WeakRef<object>[] = [];
  const r = await open(A, { record: false, watch });
  try {
    const old = watch.splice(0);
    assert.ok(old.length >= 2);
    assert.ok(await r.effects.openResults(P));
    await settle(r);
    assert.ok(await collected(old), "the arrays read for the index before it was read again were still held");
    assert.ok(watch.length >= 2, "and the file's blocks were read again");
  } finally {
    done(r);
  }
});

test("(a) a results file with no AEM stages closes the AEM, and the AEM is read again when its file comes back", async () => {
  const r = await open(A);
  try {
    r.effects.openSet(files(QUAD));
    await until(() => r.store.get().aem === null, "a results file with no AEM closes it");
    assert.equal(r.frames.at(-1), null);
    r.effects.openSet(A);
    await settle(r);
    assert.equal(r.store.get().aem!.path, P);
  } finally {
    done(r);
  }
});
