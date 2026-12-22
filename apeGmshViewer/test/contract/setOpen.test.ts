// ADR 0145 D5 (S9k): the model and its geometry sibling's reads are one Job (src/effects/setOpen.ts). The properties the other
// ports hold, on `Effects.open`, `openGeometry` and `openSet`, through the real Effects over a bridge whose answers the test holds:
//
// (a) path independence: after A -> B -> A settles (B read, B begun and never landed, the file closed in between), the artifacts
//     equal a fresh store and fresh effects that went straight to A, and A is read again each time;
// (b) latest wins: under every completion order of 2 and 3 held reads, only the latest open lands;
// (c) a persistent failure (a refusal, a throw, a reject) ends `failed` with its reason; a model that fails after the file changed
//     under it is read again MAX_REREADS times, a geometry too, then no more; the one that failed does not stop the other landing;
// (d) a burst of opens in one tick asks main for the last only; a set lands in one event; the same path asked again is the read in flight;
// (e) declared reads: the key and the run read only what the spec declares;
// (f) an unrelated gesture reads nothing; a file that changed during its read is read once more, and only once;
// (g) closing keeps none of what was read: the blobs of a closed model leave the BlobStore, and a read out at the close never lands.
//
// The oracles are the state; nothing here reads a private field of the effects. The ratchets are in effects.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as h5wasm from "h5wasm/node";
import { Effects, blobRefsOf, type Bridge } from "../../src/effects.ts";
import { readGeometry } from "../../src/reader/geometry.ts";
import { openModel } from "../../src/reader/node.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { reduce } from "../../src/state/reduce.ts";
import { Store } from "../../src/state/store.ts";
import type { State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "fixtures");
await h5wasm.ready;
const geometry = readGeometry(h5wasm as unknown as Parameters<typeof readGeometry>[0], join(fixtures, "zones.geometry.h5"))!;
const model = await openModel(join(fixtures, "zones.h5"));
const A = "A.h5";
const B = "B.h5";
const C = "C.h5";
const GA = "A.geometry.h5";
const GB = "B.geometry.h5";
const flush = async () => { for (let i = 0; i < 8; i++) await tick(); };

type Answer = "ok" | "refuse" | "throw" | "reject";

/** A bridge that records every ask, holds the answers of the paths the test says to hold, and answers the rest at once. */
function rig(opts: { hold?: string[]; windowMs?: number; model?: Answer; geometry?: Answer } = {}) {
  const hold = new Set(opts.hold ?? []);
  /** What each sibling answers now; a test may change it between reads. */
  const mode = { model: opts.model, geometry: opts.geometry };
  const asked: string[] = [];
  const held: { path: string; release: () => void }[] = [];
  const answer = <T,>(path: string, kind: Answer | undefined, ok: T, bad: unknown): Promise<T> => {
    asked.push(path);
    const settle = (): Promise<T> => {
      if (kind === "throw") throw new Error(`${path} blew up`);
      if (kind === "reject") return Promise.reject(new Error(`${path} was rejected`));
      return Promise.resolve(kind === "refuse" ? (bad as T) : ok);
    };
    if (!hold.has(path)) return settle();
    return new Promise<T>((resolve, reject) => held.push({ path, release: () => settle().then(resolve, reject) }));
  };
  const bridge = {
    openModel: (p: string) => answer(p, mode.model, { ok: true as const, model: { ...model, path: p }, provenance: { ok: true as const, zone: null } }, { ok: false as const, error: `${p} is broken` }),
    openGeometry: (p: string) => answer(p, mode.geometry, { ok: true as const, geometry: { ...geometry, path: p }, sizeBytes: 1, readMs: 1 }, { ok: false as const, error: `${p} is broken` }),
  } as unknown as Bridge;
  const store = new Store();
  const blobs = new BlobStore();
  const effects = new Effects(store, blobs, bridge, { setWindowMs: opts.windowMs ?? 5 });
  return { asked, held, mode, store, blobs, effects, done: () => effects.dispose() };
}

/** What the store shows of the two artifacts. */
function observed(s: State) {
  const of = (a: State["artifacts"]["model"]) => (a ? { path: a.path, status: a.status, error: a.error, stale: a.stale, reading: a.reading ?? false, misses: a.misses ?? 0 } : null);
  return { model: of(s.artifacts.model), geometry: of(s.artifacts.geometry), mesh: s.mesh !== null, geometryData: s.geometry !== null };
}

test("(a) A -> B -> A equals a fresh run at A, with B read, with B begun and never landed, and with the file closed between", async () => {
  const fresh = rig();
  assert.equal(await fresh.effects.open(A), true);
  const want = observed(fresh.store.get());
  fresh.done();
  for (const how of ["B read", "B never landed", "closed"] as const) {
    const x = rig({ hold: how === "B never landed" ? [B] : [] });
    try {
      assert.equal(await x.effects.open(A), true);
      if (how === "closed") x.store.dispatch({ type: "fileClosed", artifact: "model" });
      else {
        const pb = x.effects.open(B);
        await tick();
        if (how === "B read") assert.equal(await pb, true);
      }
      assert.equal(await x.effects.open(A), true, how);
      assert.deepEqual(observed(x.store.get()), want, how);
      assert.equal(x.asked.filter((p) => p === A).length, 2, `${how}: A is read again, not kept for the path that was left`);
    } finally {
      x.done();
    }
  }
});

test("(a) the same for the geometry sibling", async () => {
  const x = rig({ hold: [GB] });
  try {
    assert.equal(await x.effects.openGeometry(GA), true);
    void x.effects.openGeometry(GB);
    await tick();
    assert.equal(await x.effects.openGeometry(GA), true);
    assert.equal(x.store.get().artifacts.geometry?.path, GA);
    assert.deepEqual(x.asked, [GA, GB, GA]);
  } finally {
    x.done();
  }
});

const orders = (n: number): number[][] => (n === 1 ? [[0]] : orders(n - 1).flatMap((o) => Array.from({ length: n }, (_, i) => [...o.slice(0, i), n - 1, ...o.slice(i)])));

test("(b) under every completion order of 2 and 3 held reads, only the latest open lands", async () => {
  for (const paths of [[A, B], [A, B, C]]) {
    for (const order of orders(paths.length)) {
      const x = rig({ hold: paths });
      try {
        // Each open asks main past its tick: the latest replaces the reads still out.
        const ps: Promise<boolean>[] = [];
        for (const p of paths) {
          ps.push(x.effects.open(p));
          await tick();
        }
        const last = paths.length - 1;
        assert.equal(x.asked.length, paths.length, "a read held at each open");
        for (const i of order) {
          x.held.find((h) => h.path === paths[i])!.release();
          await flush();
        }
        const results = await Promise.all(ps);
        assert.deepEqual(results, paths.map((_, i) => i === last), `order ${order.join("")}`);
        assert.equal(x.store.get().artifacts.model?.path, paths[last]);
        assert.equal(x.store.get().artifacts.model?.status, "ready");
        assert.equal(x.store.get().mesh !== null, true);
      } finally {
        x.done();
      }
    }
  }
});

test("(c) a refusal, a throw and a reject end failed with their reason; nothing is left reading, and the failed path is read again when asked again", async () => {
  for (const kind of ["refuse", "throw", "reject"] as const) {
    const x = rig({ model: kind, geometry: kind });
    try {
      assert.equal(await x.effects.open(A), false, kind);
      const m = x.store.get().artifacts.model!;
      assert.deepEqual({ status: m.status, reading: m.reading ?? false }, { status: "failed", reading: false }, kind);
      assert.match(m.error ?? "", kind === "refuse" ? /A\.h5 is broken/ : /A\.h5 (blew up|was rejected)/);
      assert.equal(await x.effects.openGeometry(GA), false, kind);
      assert.equal(x.store.get().artifacts.geometry?.status, "failed");
      assert.match(x.store.get().artifacts.geometry?.error ?? "", kind === "refuse" ? /broken/ : /blew up|was rejected/);
      assert.equal(await x.effects.open(A), false);
      assert.deepEqual(x.asked, [A, GA, A], `${kind}: a failure is not retried unless the file changed, and asked again it is read again`);
    } finally {
      x.done();
    }
  }
});

test("(c) a model that fails after its file changed under every try is read MAX_REREADS more times, a geometry too, then no more", async () => {
  for (const artifact of ["model", "geometry"] as const) {
    const x = rig({ hold: [artifact === "model" ? A : GA], model: "refuse", geometry: "refuse" });
    const path = artifact === "model" ? A : GA;
    try {
      const p = artifact === "model" ? x.effects.open(path) : x.effects.openGeometry(path);
      await tick();
      for (let k = 0; k <= Effects.MAX_RETRIES; k++) {
        x.store.dispatch({ type: "fileChanged", path });
        x.held[k]!.release();
        await flush();
      }
      assert.equal(await p, false);
      assert.equal(x.asked.length, Effects.MAX_RETRIES + 1, `${artifact}: the first read and its re-reads`);
      assert.equal(x.store.get().artifacts[artifact]?.stale, true, "the last change is still unread");
      for (const on of [true, false, true]) x.store.dispatch({ type: "setPlaying", on });
      await flush();
      assert.equal(x.asked.length, Effects.MAX_RETRIES + 1, "an event that touches nothing of the file does not read it");
      x.store.dispatch({ type: "fileChanged", path });
      await flush();
      assert.equal(x.asked.length, Effects.MAX_RETRIES + 2, "a change of the file starts a fresh count");
    } finally {
      x.done();
    }
  }
});

test("(c) a geometry that fails does not stop the model landing, and the reverse", async () => {
  const x = rig({ geometry: "refuse" });
  try {
    x.effects.openSet({ model: A, geometry: GA, results: null });
    await flush();
    const o = observed(x.store.get());
    assert.equal(o.model?.status, "ready");
    assert.equal(o.geometry?.status, "failed");
    assert.equal(o.mesh, true);
  } finally {
    x.done();
  }
  for (const model of ["refuse", "throw", "reject"] as const) {
    const y = rig({ model });
    try {
      y.effects.openSet({ model: A, geometry: GA, results: null });
      await flush();
      const o = observed(y.store.get());
      assert.equal(o.model?.status, "failed", model);
      assert.match(y.store.get().artifacts.model?.error ?? "", /^A\.h5 /, `${model}: the model's own reason, not the set's`);
      assert.equal(o.geometry?.status, "ready", model);
      assert.equal(o.geometryData, true, model);
    } finally {
      y.done();
    }
  }
});

test("(d) a burst of opens in one tick asks main for the last only; the same path asked again is the read in flight", async () => {
  const x = rig({ hold: [C, A] });
  try {
    const ps = [x.effects.open(A), x.effects.open(B), x.effects.open(C)];
    await flush();
    assert.deepEqual(x.asked, [C], "A and B were never asked of main");
    const again = x.effects.open(C);
    await flush();
    assert.deepEqual(x.asked, [C], "C asked again is the read in flight");
    x.held[0]!.release();
    assert.deepEqual(await Promise.all([...ps, again]), [false, false, true, true]);
  } finally {
    x.done();
  }
});

test("(d) a set opened lands in one event: no state shows the model without its geometry, or the reverse; each is read once", async () => {
  const x = rig();
  const seen: string[] = [];
  x.store.subscribe((s) => seen.push(`${s.mesh !== null}/${s.geometry !== null}`));
  try {
    x.effects.openSet({ model: A, geometry: GA, results: null });
    await flush();
    assert.deepEqual(x.asked, [A, GA]);
    assert.ok(seen.includes("true/true"));
    assert.ok(!seen.includes("true/false") && !seen.includes("false/true"), `a half-landed set was shown: ${seen.join(" ")}`);
  } finally {
    x.done();
  }
});

test("(d) a burst of changes in one tick costs one read", async () => {
  const x = rig();
  try {
    await x.effects.open(A);
    for (let i = 0; i < 5; i++) x.store.dispatch({ type: "fileChanged", path: A });
    await flush();
    assert.deepEqual(x.asked, [A, A], "one read for the burst");
  } finally {
    x.done();
  }
});

test("(d) the rewrite of both siblings in a window is one read each, landed together", async () => {
  const x = rig({ windowMs: 40 });
  try {
    x.effects.openSet({ model: A, geometry: GA, results: null });
    await flush();
    await new Promise((r) => setTimeout(r, 30));
    const before = x.store.get();
    const seen: string[] = [];
    x.store.subscribe((s) => seen.push(`${s.mesh === before.mesh}/${s.geometry === before.geometry}`));
    x.store.dispatch({ type: "fileChanged", path: A });
    await new Promise((r) => setTimeout(r, 15));
    x.store.dispatch({ type: "fileChanged", path: GA });
    await new Promise((r) => setTimeout(r, 120));
    assert.deepEqual(x.asked, [A, GA, A, GA], "each sibling read once for its rewrite");
    assert.ok(!seen.includes("false/true") && !seen.includes("true/false"), `the new model was shown beside the old geometry: ${seen.join(" ")}`);
    assert.equal(x.store.get().artifacts.model?.stale, false);
    assert.equal(x.store.get().artifacts.geometry?.stale, false);
  } finally {
    x.done();
  }
});

test("(e) the key and the run read only the store paths the spec declares", async () => {
  const x = rig();
  try {
    await x.effects.open(A);
    await x.effects.openGeometry(GA);
    // Imported here, so the other cases run (and fail on their own) on code that has no such module.
    const { setOpenJob } = await import("../../src/effects/setOpen.ts");
    const spec = setOpenJob(x.store, new BlobStore(), { openModel: async () => ({ ok: false, error: "x" }), openGeometry: async () => ({ ok: false, error: "x" }) } as unknown as Bridge, { windowMs: 0 });
    const s0 = x.store.get();
    const art = (k: "model" | "geometry", patch: object): State => ({ ...s0, artifacts: { ...s0.artifacts, [k]: { ...s0.artifacts[k]!, ...patch } } });
    const states: State[] = [s0, art("model", { stale: true }), art("geometry", { stale: true }), art("model", { reading: true }), art("model", { status: "opened" }), art("model", { status: "failed", stale: true, misses: 9 }), { ...s0, artifacts: { ...s0.artifacts, model: null, geometry: null } }];
    const paths = new Set<string>();
    const watch = <R,>(s: State, f: (w: State) => R): R => {
      const wrap = (v: unknown, path: string): unknown => {
        if (v === null || typeof v !== "object" || ArrayBuffer.isView(v)) return v;
        return new Proxy(v, {
          get(target, prop, receiver) {
            const value = Reflect.get(target, prop, receiver);
            if (typeof prop === "symbol") return value;
            const at = path === "" ? prop : `${path}.${prop}`;
            paths.add(at);
            return wrap(value, at);
          },
        });
      };
      return f(wrap(s, "") as State);
    };
    const keys = states.map((s) => watch(s, (w) => spec.key(w)));
    assert.deepEqual(keys, [null, `model:${A}`, `geometry:${GA}`, `model:${A}`, `model:${A}`, null, null]);
    for (const s of states) {
      const k = spec.key(s);
      if (k !== null) await Promise.resolve(watch(s, (w) => spec.run(w, k))).catch(() => undefined);
    }
    const undeclared = [...paths].filter((p) => !spec.reads.some((d) => p === d || p.startsWith(`${d}.`) || d.startsWith(`${p}.`)));
    assert.deepEqual(undeclared, [], "the set-open key or run reads store paths its spec does not declare: add them to its reads");
    assert.ok(paths.size >= 8, "the probe saw the reads");
  } finally {
    x.done();
  }
});

test("(f) an unrelated gesture reads nothing; a file that changed during its read is read once more, and only once", async () => {
  const x = rig({ hold: [A] });
  try {
    const p = x.effects.open(A);
    await tick();
    x.store.dispatch({ type: "fileChanged", path: A });
    for (const on of [true, false, true]) x.store.dispatch({ type: "setPlaying", on });
    assert.equal(x.asked.length, 1, "the change and the gestures do not start a second read while one runs");
    x.held[0]!.release();
    assert.equal(await p, true);
    await flush();
    assert.equal(x.asked.length, 2, "one more read for the change");
    x.held[1]?.release();
    await flush();
    assert.equal(x.asked.length, 2, "and only one");
    assert.deepEqual(observed(x.store.get()).model, { path: A, status: "ready", error: null, stale: false, reading: false, misses: 0 });
    x.store.dispatch({ type: "setPlaying", on: false });
    await flush();
    assert.equal(x.asked.length, 2, "an unrelated gesture reads nothing");
  } finally {
    x.done();
  }
});

test("(f) a change during the read of a model asked again is read: the second open joins the read that predates the change", async () => {
  const x = rig({ hold: [A] });
  try {
    const p1 = x.effects.open(A);
    await tick();
    x.store.dispatch({ type: "fileChanged", path: A });
    const p2 = x.effects.open(A);
    await tick();
    assert.equal(x.asked.length, 1, "the same path asked again is that read");
    x.held[0]!.release();
    assert.deepEqual(await Promise.all([p1, p2]), [true, true]);
    await flush();
    x.held[1]?.release();
    await flush();
    assert.equal(x.asked.length, 2, "the change is read once more");
    assert.equal(x.store.get().artifacts.model?.stale, false);
  } finally {
    x.done();
  }
});

test("(g) closing keeps none of what was read: the blobs of a closed model leave the BlobStore; a read out at the close never lands", async () => {
  const x = rig({ hold: [B] });
  try {
    assert.equal(await x.effects.open(A), true);
    const refs = blobRefsOf(x.store.get());
    assert.ok(refs.length > 0 && refs.every((r) => x.blobs.has(r)));
    x.store.dispatch({ type: "fileClosed", artifact: "model" });
    assert.deepEqual(refs.filter((r) => x.blobs.has(r)), [], "a closed model keeps none of its blobs");
    const p = x.effects.open(B);
    await tick();
    x.store.dispatch({ type: "fileClosed", artifact: "model" });
    x.held[0]!.release();
    assert.equal(await p, false);
    await flush();
    assert.deepEqual(observed(x.store.get()), { model: null, geometry: null, mesh: false, geometryData: false });
  } finally {
    x.done();
  }
});

test("(g) disposing the effects settles an open still waiting for its read, false", async () => {
  const x = rig({ hold: [A] });
  const p = x.effects.open(A);
  await tick();
  x.done();
  assert.equal(await Promise.race([p, new Promise<string>((res) => setTimeout(() => res("hung"), 500))]), false);
});

test("(g) disposing the effects clears the window a rewrite of a set is waiting in", async () => {
  const x = rig({ windowMs: 60_000 });
  const cleared: unknown[] = [];
  const real = globalThis.clearTimeout;
  try {
    x.effects.openSet({ model: A, geometry: GA, results: null });
    await flush();
    x.store.dispatch({ type: "fileChanged", path: A });
    await flush();
    globalThis.clearTimeout = ((t: Parameters<typeof clearTimeout>[0]) => (cleared.push(t), real(t))) as typeof clearTimeout;
    x.done();
    assert.equal(cleared.length > 0, true, "the window's timer is cleared, not left to fire after the effects are gone");
  } finally {
    globalThis.clearTimeout = real;
    x.done();
  }
});

test("(c) a build with no geometry reader records the sibling and reads nothing of it", async () => {
  const bare = new Store();
  const fx = new Effects(bare, new BlobStore(), { openModel: async () => ({ ok: false, error: "x" }) } as unknown as Bridge);
  try {
    assert.equal(await fx.openGeometry(GA), false);
    assert.equal(bare.get().artifacts.geometry?.path, GA);
    await flush();
    assert.equal(bare.get().artifacts.geometry?.status, "opened", "recorded, not failed: nothing was asked of a reader that is not there");
  } finally {
    fx.dispose();
  }
});

test("the store counts a failed read of a changed file, and a change after the re-reads ran out starts the count again", () => {
  let s = reduce(reduce(new Store().get(), { type: "fileOpened", artifact: "model", path: A }), { type: "fileChanged", path: A });
  const fail = (t: State): State => reduce(t, { type: "fileFailed", artifact: "model", path: A, error: "x" });
  s = fail(s);
  assert.equal(s.artifacts.model?.misses, 1);
  for (let k = 2; k <= Effects.MAX_RETRIES + 1; k++) s = fail(reduce(reduce(s, { type: "fileOpened", artifact: "model", path: A }), { type: "fileChanged", path: A }));
  assert.equal(s.artifacts.model?.misses, Effects.MAX_RETRIES + 1);
  s = reduce(s, { type: "fileChanged", path: A });
  assert.equal(s.artifacts.model?.misses, 0, "a change after the re-reads ran out");
  const calm = fail(reduce(reduce(s, { type: "fileOpened", artifact: "model", path: A }), { type: "fileOpened", artifact: "model", path: A }));
  assert.equal(calm.artifacts.model?.misses, 0, "a failure the file did not change under is not counted");
});

test("(g) a loaded set reloaded with one sibling failing keeps the blobs of the sibling that loaded", async () => {
  for (const failing of ["model", "geometry"] as const) {
    const x = rig({ windowMs: 10 });
    try {
      x.effects.openSet({ model: A, geometry: GA, results: null });
      await flush();
      assert.equal(x.store.get().artifacts.geometry?.status, "ready");
      x.mode[failing] = "refuse";
      x.store.dispatch({ type: "fileChanged", path: A });
      x.store.dispatch({ type: "fileChanged", path: GA });
      await new Promise((r) => setTimeout(r, 80));
      assert.equal(x.store.get().artifacts[failing]?.status, "failed", failing);
      const refs = blobRefsOf(x.store.get());
      assert.ok(refs.length > 0);
      assert.deepEqual(refs.filter((r) => !x.blobs.has(r)).map((r) => r.id), [], `${failing} failed: every blob the state holds is in the store`);
    } finally {
      x.done();
    }
  }
});

test("(d) changes inside the window of a loaded set cost the reads the window coalesces, and nothing is being read until it has passed", async () => {
  const cases: [string, string[], string[]][] = [
    ["A,A", [A, A], [A]],
    ["A,GA,A", [A, GA, A], [A, GA]],
    ["A,GA,GA", [A, GA, GA], [A, GA]],
  ];
  for (const [name, changes, extra] of cases) {
    const x = rig({ windowMs: 80 });
    try {
      x.effects.openSet({ model: A, geometry: GA, results: null });
      await flush();
      const base = x.asked.length;
      for (let i = 0; i < changes.length; i++) {
        x.store.dispatch({ type: "fileChanged", path: changes[i]! });
        await new Promise((r) => setTimeout(r, 15));
        const a = x.store.get().artifacts;
        assert.deepEqual([a.model?.reading ?? false, a.geometry?.reading ?? false], [false, false], `${name}: not read while the window waits`);
      }
      await new Promise((r) => setTimeout(r, 400));
      assert.deepEqual(x.asked.slice(base), extra, name);
      assert.equal(x.store.get().artifacts.model?.stale, false);
      assert.equal(x.store.get().artifacts.geometry?.stale, false);
    } finally {
      x.done();
    }
  }
});

test("(d) a set reloaded with one sibling failing shows no state that pairs a new sibling with the one before the reload", async () => {
  for (const failing of ["model", "geometry"] as const) {
    const x = rig({ windowMs: 10 });
    try {
      x.effects.openSet({ model: A, geometry: GA, results: null });
      await flush();
      const before = x.store.get();
      const mixed: string[] = [];
      x.store.subscribe((s) => {
        const newModel = s.mesh !== null && s.mesh !== before.mesh;
        const newGeometry = s.geometry !== null && s.geometry !== before.geometry;
        if ((newModel && s.geometry === before.geometry) || (newGeometry && s.mesh === before.mesh)) mixed.push(`${newModel}/${newGeometry}`);
      });
      x.mode[failing] = "refuse";
      x.store.dispatch({ type: "fileChanged", path: A });
      x.store.dispatch({ type: "fileChanged", path: GA });
      await new Promise((r) => setTimeout(r, 80));
      assert.equal(x.store.get().artifacts[failing]?.status, "failed", failing);
      assert.equal(x.store.get().artifacts[failing === "model" ? "geometry" : "model"]?.status, "ready", failing);
      assert.deepEqual(mixed, [], `${failing} failed: a mixed pair was shown`);
    } finally {
      x.done();
    }
  }
});

test("(d) an explicit open during a set's pending window reads at once, and once", async () => {
  for (const which of ["model", "geometry"] as const) {
    const path = which === "model" ? A : GA;
    const x = rig({ windowMs: 60_000 });
    try {
      x.effects.openSet({ model: A, geometry: GA, results: null });
      await flush();
      const base = x.asked.length;
      x.store.dispatch({ type: "fileChanged", path });
      await tick();
      const p = which === "model" ? x.effects.open(path) : x.effects.openGeometry(path);
      assert.equal(await Promise.race([p, new Promise<string>((res) => setTimeout(() => res("still waiting"), 500))]), true, which);
      await flush();
      assert.deepEqual(x.asked.slice(base), [path], which);
      assert.equal(x.store.get().artifacts[which]?.stale, false);
    } finally {
      x.done();
    }
  }
});
