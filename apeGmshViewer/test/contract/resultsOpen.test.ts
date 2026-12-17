// ADR 0145 D5 (S9j): the results file's index read is a Job (src/effects/resultsOpen.ts). The properties the other
// ports hold, on `Effects.openResults`, through the real Effects over a reader whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (with B read, with B begun and never landed, with the file closed in
//     between), the artifact and the index equal a fresh store and fresh effects that went straight to A, and A is read
//     again each time (nothing is kept for a path that was closed or replaced);
// (b) latest wins: under every completion order of 2 and 3 held reads, only the latest open lands;
// (c) a persistent failure (a refusal, a throw, a build with no reader) ends `failed` with its reason; nothing is left opened;
// (d) a burst of opens in one tick asks main for the last path only; the same path asked again is the read in flight;
// (e) declared reads: the key reads only what the spec declares, and the run reads nothing of the state;
// (f) an unrelated gesture reads nothing; a file that changed during the read is read once more;
// (g) closing keeps none of what was read: the blobs of a closed (or failed) index leave the BlobStore.
//
// The oracles are the state; nothing here reads a private field of the effects. The ratchets are in effects.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import type { Bridge } from "../../src/effects.ts";
import { ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import type { BlobRef, State } from "../../src/state/types.ts";
import { harness, NODATA_RESULTS, opened, STAGED_RESULTS, tick, until } from "../contour/harness.ts";
import { fileURLToPath } from "node:url";

const SOLID_RESULTS = fileURLToPath(new URL("../../fixtures/elem_solid.results.h5", import.meta.url));
const A = STAGED_RESULTS;
const B = NODATA_RESULTS;
const C = SOLID_RESULTS;

/** A reader that records every ask, and holds the answers the test says to hold until it releases them. */
function reader(hold: boolean) {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const asked: string[] = [];
  const held: { path: string; release: () => void }[] = [];
  const openResults = async (path: string) => {
    asked.push(path);
    if (hold) await new Promise<void>((release) => held.push({ path, release }));
    return host.open(path);
  };
  return { asked, held, openResults, close: () => host.close() };
}

function open(hold: boolean, extra: Partial<Bridge> = {}) {
  const r = reader(hold);
  const h = harness({ bridge: { openResults: r.openResults, ...extra } });
  return { ...h, ...r, done: () => (h.effects.dispose(), r.close()) };
}

/** What the store and the effects show of the results: the artifact, the index, and the status the job reports. */
function observed(s: State) {
  const a = s.artifacts.results;
  return {
    artifact: a ? { path: a.path, status: a.status, error: a.error, stale: a.stale, reading: a.reading ?? false } : null,
    stages: s.results?.stages.map((st) => st.name) ?? null,
    path: s.results?.path ?? null,
  };
}

const refsOf = (s: State): BlobRef[] => (s.results?.stages ?? []).flatMap((st) => [...(st.nodeIds ? [st.nodeIds] : []), ...st.gauss.flatMap((g) => (g.elementIds ? [g.elementIds] : []))]);

test("(a) A -> B -> A equals a fresh run at A, and A is read again", async () => {
  const x = open(false);
  const fresh = open(false);
  try {
    assert.equal(await x.effects.openResults(A), true);
    assert.equal(await x.effects.openResults(B), true);
    assert.equal(await x.effects.openResults(A), true);
    assert.equal(await fresh.effects.openResults(A), true);
    assert.deepEqual(observed(x.store.get()), observed(fresh.store.get()));
    assert.equal(observed(x.store.get()).path, A);
    assert.deepEqual(x.asked, [A, B, A], "A is read each time it is opened");
  } finally {
    x.done();
    fresh.done();
  }
});

test("(a) A, B begun and never landed, then A: the late B never lands, and the result equals a fresh run at A", async () => {
  const x = open(true);
  const fresh = open(false);
  try {
    const pA = x.effects.openResults(A);
    await tick();
    x.held.shift()!.release();
    assert.equal(await pA, true);
    const pB = x.effects.openResults(B);
    await tick();
    assert.equal(x.asked.length, 2, "B was asked of main");
    const pA2 = x.effects.openResults(A);
    await tick();
    assert.equal(x.asked.length, 3, "A is read again, not served from the first read");
    x.held[1]!.release();
    assert.equal(await pA2, true);
    x.held[0]!.release();
    assert.equal(await pB, false, "B was replaced before it landed");
    for (let i = 0; i < 5; i++) await tick();
    assert.equal(await fresh.effects.openResults(A), true);
    assert.deepEqual(observed(x.store.get()), observed(fresh.store.get()));
  } finally {
    x.done();
    fresh.done();
  }
});

test("(a) A, closed, A reads A again and equals a fresh run", async () => {
  const x = open(false);
  const fresh = open(false);
  try {
    assert.equal(await x.effects.openResults(A), true);
    x.store.dispatch({ type: "fileClosed", artifact: "results" });
    assert.equal(await x.effects.openResults(A), true);
    assert.equal(await fresh.effects.openResults(A), true);
    assert.deepEqual(x.asked, [A, A], "the file closed and opened again is read again");
    assert.deepEqual(observed(x.store.get()), observed(fresh.store.get()));
  } finally {
    x.done();
    fresh.done();
  }
});

const permutations = <T>(xs: T[]): T[][] => (xs.length <= 1 ? [xs] : xs.flatMap((x, i) => permutations([...xs.slice(0, i), ...xs.slice(i + 1)]).map((p) => [x, ...p])));

for (const paths of [[A, B], [A, B, C]]) {
  test(`(b) latest wins: ${paths.length} held opens land only the last, in every completion order`, async () => {
    for (const order of permutations(paths.map((_, i) => i))) {
      const x = open(true);
      try {
        const ps = paths.map((p) => x.effects.openResults(p));
        await tick();
        // A burst in one tick asked main for the last path only (d); the earlier ones were never asked.
        assert.deepEqual(x.asked, [paths.at(-1)], "only the last path is asked of main");
        for (const i of order) x.held[i]?.release();
        const settled = await Promise.all(ps);
        for (let i = 0; i < 6; i++) await tick();
        assert.deepEqual(settled, paths.map((_, i) => i === paths.length - 1), `order ${order}`);
        assert.equal(observed(x.store.get()).path, paths.at(-1), `order ${order}`);
        assert.equal(x.store.get().artifacts.results?.status, "ready");
      } finally {
        x.done();
      }
    }
  });
}

test("(b) latest wins when each read is asked after the last one left main: the late older answer is dropped", async () => {
  for (const order of [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]) {
    const x = open(true);
    try {
      const ps: Promise<boolean>[] = [];
      for (const p of [A, B, C]) {
        ps.push(x.effects.openResults(p));
        await tick();
      }
      assert.equal(x.asked.length, 3, "each was asked, a tick apart");
      for (const i of order) x.held[i]!.release();
      const settled = await Promise.all(ps);
      for (let i = 0; i < 6; i++) await tick();
      assert.deepEqual(settled, [false, false, true], `order ${order}`);
      assert.equal(observed(x.store.get()).path, C, `order ${order}`);
    } finally {
      x.done();
    }
  }
});

test("(c) a refusal, a throw and a build with no reader end failed with their reasons, never opened", async () => {
  let refusals = 0;
  const refused = open(false, {
    openResults: async () => {
      refusals++;
      return { ok: false, error: "the file is not a results file" };
    },
  });
  const thrown = open(false, {
    openResults: () => {
      throw new RangeError("reader gave up");
    },
  });
  const none = harness({ bridge: { openResults: undefined } });
  try {
    assert.equal(await refused.effects.openResults(A), false);
    assert.deepEqual(observed(refused.store.get()).artifact, { path: A, status: "failed", error: "the file is not a results file", stale: false, reading: false });
    assert.equal(await thrown.effects.openResults(A), false);
    assert.match(thrown.store.get().artifacts.results?.error ?? "", /reader gave up/);
    assert.equal(thrown.store.get().artifacts.results?.status, "failed");
    assert.equal(await none.effects.openResults(A), false);
    assert.equal(none.store.get().artifacts.results?.error, "this build has no results reader");
    for (let i = 0; i < 4; i++) await tick();
    // Failed once, asked once: a failure stands until the path is opened again.
    assert.equal(refusals, 1);
    assert.equal(observed(refused.store.get()).artifact?.status, "failed");
    // ... and the same path opened again tries again, as a fresh run would.
    assert.equal(await refused.effects.openResults(A), false);
    assert.equal(refusals, 2);
  } finally {
    refused.done();
    thrown.done();
    none.effects.dispose();
  }
});

test("(c) a failure of A, B asked and never landing, then A: A equals a fresh run at A", async () => {
  let fail = true;
  const r = reader(true);
  const x = harness({ bridge: { openResults: (p) => (fail && p === A ? Promise.resolve({ ok: false as const, error: "half written" }) : r.openResults(p)) } });
  const fresh = open(false);
  try {
    assert.equal(await x.effects.openResults(A), false);
    const pB = x.effects.openResults(B);
    await tick();
    fail = false;
    const pA = x.effects.openResults(A);
    await tick();
    r.held.at(-1)!.release();
    assert.equal(await pA, true);
    r.held[0]!.release();
    assert.equal(await pB, false);
    assert.equal(await fresh.effects.openResults(A), true);
    assert.deepEqual(observed(x.store.get()), observed(fresh.store.get()));
  } finally {
    x.effects.dispose();
    r.close();
    fresh.done();
  }
});

test("(d) a burst of opens in one tick asks main once, for the last path; the same path asked again is the read in flight", async () => {
  const x = open(false);
  try {
    const ps = [x.effects.openResults(A), x.effects.openResults(B), x.effects.openResults(C)];
    assert.deepEqual(await Promise.all(ps), [false, false, true]);
    assert.deepEqual(x.asked, [C], "the first two were never asked of main");
    const again = [x.effects.openResults(A), x.effects.openResults(A)];
    assert.deepEqual(await Promise.all(again), [true, true], "one read answers both");
    assert.deepEqual(x.asked, [C, A], "A is read once for the two opens");
  } finally {
    x.done();
  }
});

test("(e) the job's key reads only the store paths its spec declares, and its run reads none", async () => {
  const x = open(false);
  try {
    await x.effects.openResults(A);
    // Imported here, so the other cases run (and fail on their own) on code that has no such module.
    const { resultsOpenJob } = await import("../../src/effects/resultsOpen.ts");
    const spec = resultsOpenJob(x.store, new BlobStore(), { openResults: async () => ({ ok: false, error: "x" }) } as unknown as Bridge);
    const opened: State = { ...x.store.get(), artifacts: { ...x.store.get().artifacts, results: { ...x.store.get().artifacts.results!, status: "opened" } } };
    const reading: State = { ...x.store.get(), artifacts: { ...x.store.get().artifacts, results: { ...x.store.get().artifacts.results!, reading: true } } };
    const paths = new Set<string>();
    const record = (s: State): string | null => {
      const seen = new Set<string>();
      const wrap = (v: unknown, path: string): unknown => {
        if (v === null || typeof v !== "object" || ArrayBuffer.isView(v)) return v;
        return new Proxy(v, {
          get(target, prop, receiver) {
            const value = Reflect.get(target, prop, receiver);
            if (typeof prop === "symbol") return value;
            const at = path === "" ? prop : `${path}.${prop}`;
            seen.add(at);
            return wrap(value, at);
          },
        });
      };
      const key = spec.key(wrap(s, "") as State);
      seen.forEach((p) => paths.add(p));
      return key;
    };
    assert.equal(record(x.store.get()), null, "a file not being read asks nothing");
    assert.equal(record(opened), A);
    assert.equal(record(reading), A, "a path read again (its data kept) is being read");
    assert.equal(record({ ...x.store.get(), artifacts: { ...x.store.get().artifacts, results: null } }), null);
    const undeclared = [...paths].filter((p) => !spec.reads.some((d) => p === d || p.startsWith(`${d}.`) || d.startsWith(`${p}.`)));
    assert.deepEqual(undeclared, [], "the results-open key reads store paths its spec does not declare: add them to its reads");
    assert.ok(paths.size >= 3, "the probe saw the reads");
    // The run names the file by its key and reads nothing of the state.
    const touched: string[] = [];
    const trap = new Proxy({}, { get: (_t, p) => (touched.push(String(p)), undefined) }) as State;
    await Promise.resolve(spec.run(trap, A)).catch(() => undefined);
    assert.deepEqual(touched, []);
  } finally {
    x.done();
  }
});

test("(f) an unrelated gesture reads nothing; a file that changed during the read is read once more, and only once", async () => {
  const x = open(true);
  try {
    const p = x.effects.openResults(A);
    await tick();
    x.store.dispatch({ type: "fileChanged", path: A });
    for (const on of [true, false, true]) x.store.dispatch({ type: "setPlaying", on });
    assert.equal(x.asked.length, 1, "the change and the gestures do not start a second read while one runs");
    x.held[0]!.release();
    assert.equal(await p, true);
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(x.asked.length, 2, "one more read for the change");
    x.held[1]!.release();
    for (let i = 0; i < 8; i++) await tick();
    assert.equal(x.asked.length, 2, "and only one");
    assert.deepEqual(observed(x.store.get()).artifact, { path: A, status: "ready", error: null, stale: false, reading: false });
    x.store.dispatch({ type: "setPlaying", on: false });
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(x.asked.length, 2, "an unrelated gesture reads nothing");
  } finally {
    x.done();
  }
});

test("(g) closing keeps none of what was read: the index's blobs leave the BlobStore on a close and on a failed read", async () => {
  const x = open(false);
  try {
    assert.equal(await x.effects.openResults(A), true);
    const refs = refsOf(x.store.get());
    assert.ok(refs.length > 0, "the index put blobs");
    assert.ok(refs.every((r) => x.blobs.has(r)));
    x.store.dispatch({ type: "fileClosed", artifact: "results" });
    assert.deepEqual(refs.filter((r) => x.blobs.has(r)), [], "a closed results file keeps none of its blobs");
    assert.equal(await x.effects.openResults(A), true);
    const again = refsOf(x.store.get());
    x.store.dispatch({ type: "fileFailed", artifact: "results", path: A, error: "gone" });
    assert.deepEqual(again.filter((r) => x.blobs.has(r)), [], "a failed read keeps none either");
  } finally {
    x.done();
  }
});

test("(g) a read still out when the file is closed never lands, and keeps nothing", async () => {
  const x = open(true);
  try {
    const p = x.effects.openResults(A);
    await tick();
    x.store.dispatch({ type: "fileClosed", artifact: "results" });
    x.held[0]!.release();
    assert.equal(await p, false);
    for (let i = 0; i < 6; i++) await tick();
    assert.deepEqual(observed(x.store.get()), { artifact: null, stages: null, path: null });
  } finally {
    x.done();
  }
});

test("(f) a model left stale after its retries ran out is read again only by a change of the file, never by an event that touches nothing of it", async () => {
  const reads: { release: () => void }[] = [];
  const x = harness({
    bridge: {
      openModel: () =>
        new Promise((resolve) => {
          reads.push({ release: () => resolve({ ok: false as const, error: "/nodes is missing" }) });
        }),
    },
  });
  const model = fileURLToPath(new URL("../../fixtures/elem_solid.h5", import.meta.url));
  try {
    const p = x.effects.open(model);
    await tick(); // main is asked past the tick of the open (S9k)
    x.store.dispatch({ type: "fileChanged", path: model });
    reads[0]!.release();
    assert.equal(await p, false);
    // A broken file that keeps changing under every read: the retries stop after MAX_RETRIES.
    for (let k = 1; k <= 3; k++) {
      await tick();
      x.store.dispatch({ type: "fileChanged", path: model });
      reads[k]!.release();
      await tick();
      await tick();
    }
    assert.equal(reads.length, 4, "the first read and its three retries");
    assert.equal(x.store.get().artifacts.model?.status, "failed");
    assert.equal(x.store.get().artifacts.model?.stale, true, "the last change is still unread");
    for (const on of [true, false, true]) x.store.dispatch({ type: "setPlaying", on });
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(reads.length, 4, "an event that touches nothing of the model does not read it again");
    x.store.dispatch({ type: "fileChanged", path: model });
    await tick();
    assert.equal(reads.length, 5, "a change of the file does");
  } finally {
    x.effects.dispose();
  }
});

test("(g) the beam stations read from the results go with them: a results file read again has none until its step is read", async () => {
  const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
  const CANTILEVER_RESULTS = fixture("line_oracle_cantilever3d.ladruno");
  const h = await opened(fixture("line_oracle_cantilever3d.h5"), CANTILEVER_RESULTS);
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    h.store.dispatch({ type: "setGaussPoints", on: true });
    await until(() => h.effects.stationsOfStep() !== null, "cantilever stations");
    assert.equal(await h.effects.openResults(CANTILEVER_RESULTS), true);
    assert.equal(h.effects.stationsOfStep(), null, "the stations of the index replaced are not shown for the new one");
    await until(() => h.effects.stationsOfStep() !== null, "the stations of the step read again");
  } finally {
    h.effects.dispose();
  }
});

test("(f) a geometry changed during a failed read is read once more at its end; then only a change of the file reads it, never an event that touches nothing of it", async () => {
  const reads: { release: () => void }[] = [];
  const x = harness({
    bridge: {
      openGeometry: () =>
        new Promise((resolve) => {
          reads.push({ release: () => resolve({ ok: false as const, error: "half written" }) });
        }),
    },
  });
  const geometry = "G.geometry.h5";
  try {
    const p = x.effects.openGeometry(geometry);
    await tick(); // main is asked past the tick of the open (S9k)
    x.store.dispatch({ type: "fileChanged", path: geometry });
    reads[0]!.release();
    assert.equal(await p, false);
    await tick();
    assert.equal(reads.length, 2, "the change that arrived during the read is read at its end");
    reads[1]!.release();
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(x.store.get().artifacts.geometry?.stale, false);
    for (const on of [true, false, true]) x.store.dispatch({ type: "setPlaying", on });
    for (let i = 0; i < 4; i++) await tick();
    assert.equal(reads.length, 2, "an event that touches nothing of the geometry does not read it again");
    x.store.dispatch({ type: "fileChanged", path: geometry });
    await tick();
    assert.equal(reads.length, 3, "a change of the file does");
  } finally {
    x.effects.dispose();
  }
});

test("(g) disposing the effects settles an open still waiting for its read, false", async () => {
  const x = open(true);
  try {
    const p = x.effects.openResults(A);
    await tick();
    x.effects.dispose();
    const r = await Promise.race([p, new Promise<string>((res) => setTimeout(() => res("hung"), 500))]);
    assert.equal(r, false, "the open does not wait for a read that can no longer land");
  } finally {
    x.done();
  }
});

test("(c) an index the store cannot take is the file's failure, said, and nothing is left reading", async () => {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const x = harness({
    bridge: {
      openResults: async (path: string) => {
        const res = await host.open(path);
        // An id array the BlobStore refuses (no length): the index cannot be put.
        return res.ok ? { ...res, nodeIds: Object.fromEntries(res.meta.stages.map((st) => [st.id, {} as Float64Array])) } : res;
      },
    },
  });
  try {
    assert.equal(await Promise.race([x.effects.openResults(A), new Promise<string>((res) => setTimeout(() => res("hung"), 3000))]), false);
    const a = x.store.get().artifacts.results;
    assert.equal(a?.status, "failed");
    assert.equal(a?.reading, false);
    assert.ok(a?.error, "the failure says why");
  } finally {
    x.effects.dispose();
    host.close();
  }
});

test("(j) a job that keeps no value asks a key that stays wanted once, not at every event", async () => {
  const { Store } = await import("../../src/state/store.ts");
  const { Job } = await import("../../src/effects/job.ts");
  const store = new Store();
  let runs = 0;
  const job = new Job<number>(
    { name: "nodeSize", reads: ["theme"], key: () => "k", run: () => ++runs, attempts: 1, what: "toy", cache: false },
    store,
  );
  store.subscribe((s) => job.sync(s));
  for (let i = 0; i < 6; i++) {
    store.dispatch({ type: "setPlaying", on: i % 2 === 0 });
    await tick();
  }
  assert.equal(runs, 1, "the full key that landed is not run again");
  assert.deepEqual(store.get().jobs.nodeSize, { key: "k", status: "ready" });
  job.dispose();
});

test("(j) a job whose outcome never turns `landed` is asked once, not again after each landing", async () => {
  const { Store } = await import("../../src/state/store.ts");
  const { Job } = await import("../../src/effects/job.ts");
  const store = new Store();
  let runs = 0;
  const job = new Job<number>(
    // A guard of the test, not of the job: past 50 runs nothing is wanted, so a runaway ends instead of hanging the process.
    { name: "nodeSize", reads: ["theme"], key: () => (runs > 50 ? null : "k"), run: async () => ++runs, attempts: 1, what: "toy", cache: false, slot: () => null },
    store,
  );
  store.subscribe((s) => job.sync(s));
  store.dispatch({ type: "setPlaying", on: true });
  for (let i = 0; i < 20; i++) await tick();
  assert.equal(runs, 1, "one landing, one run");
  job.dispose();
});

test("(j) a request an event reached while it was out is asked again once it lands", async () => {
  const { Store } = await import("../../src/state/store.ts");
  const { Job } = await import("../../src/effects/job.ts");
  const store = new Store();
  let runs = 0;
  let wanted = true;
  const job = new Job<number>(
    { name: "nodeSize", reads: ["theme"], key: () => (runs > 50 ? null : "k"), run: async () => ++runs, attempts: 1, what: "toy", cache: false, slot: () => null, landed: () => runs >= 2 || !wanted },
    store,
  );
  store.subscribe((s) => job.sync(s));
  store.dispatch({ type: "setPlaying", on: true });
  store.dispatch({ type: "setPlaying", on: false });
  for (let i = 0; i < 20; i++) await tick();
  assert.equal(runs, 2, "the event that arrived during the first run asks for a second at its landing");
  job.dispose();
});

test("(j) a key that goes away and comes back right after a landing is asked again", async () => {
  const { Store } = await import("../../src/state/store.ts");
  const { Job } = await import("../../src/effects/job.ts");
  const store = new Store();
  let runs = 0;
  const job = new Job<number>(
    { name: "nodeSize", reads: ["playing"], key: (s) => (s.playing ? "k" : null), run: () => ++runs, attempts: 1, what: "toy", cache: false },
    store,
  );
  store.subscribe((s) => job.sync(s));
  store.dispatch({ type: "setPlaying", on: true });
  for (let i = 0; i < 6; i++) await tick();
  assert.equal(runs, 1);
  store.dispatch({ type: "setPlaying", on: false });
  store.dispatch({ type: "setPlaying", on: true });
  for (let i = 0; i < 6; i++) await tick();
  assert.equal(runs, 2, "A, nothing, A asks for A again");
  job.dispose();
});

test("(j) the events a job delivers are not news to it: a landing that dispatches does not ask again", async () => {
  const { Store } = await import("../../src/state/store.ts");
  const { Job } = await import("../../src/effects/job.ts");
  const store = new Store();
  let runs = 0;
  const job = new Job<number>(
    {
      name: "nodeSize",
      reads: ["theme"],
      key: () => (runs > 50 ? null : "k"),
      run: async () => ++runs,
      attempts: 1,
      what: "toy",
      cache: false,
      slot: () => null,
      deliver: () => [{ type: "setPlaying", on: !store.get().playing }],
    },
    store,
  );
  store.subscribe((s) => job.sync(s));
  store.dispatch({ type: "setPlaying", on: true });
  for (let i = 0; i < 20; i++) await tick();
  assert.equal(runs, 1, "its own delivery did not reach the request as news");
  job.dispose();
});
