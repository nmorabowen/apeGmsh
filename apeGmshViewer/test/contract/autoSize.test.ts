// ADR 0145 D5 (S9j): the automatic marker sizes (src/effects/autoSize.ts) and the workspace save's preview
// (src/effects/workspacePreview.ts) are Jobs. Through the real Effects over the real readers:
//
// (a) path independence: the size after a model is read again with another extent (A -> B -> A) equals a fresh run at A;
//     the preview after a selection A -> B -> A equals a fresh run at A, and both equal the pure function of the state;
// (b) latest wins: a mesh replaced in the tick a size was asked gets its own size, never the replaced mesh's;
// (c) a persistent failure (a blob released) ends `failed` with its reason in `s.jobs`, is asked once, and never throws
//     out of a dispatch that has nothing to do with it;
// (e) declared reads: each key and run read only the store paths their spec declares.
//
// The oracles are the state and the pure functions (`smartNodeSize`, `membersOf`); nothing here reads a private field
// of the effects. The ratchets are in effects.test.ts.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { openModel } from "../../src/reader/node.ts";
import { loadModel } from "../../src/state/load.ts";
import { smartNodeSize } from "../../src/state/nodes.ts";
import { membersOf, setKindOf } from "../../src/state/workspace.ts";
import type { BlobRef, Event, State } from "../../src/state/types.ts";
import { harness, tick } from "../contour/harness.ts";

const fx = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SOLID = fx("elem_solid.h5");
const HINGES = fx("ladruno_hinges3d.h5");

async function flush() {
  for (let i = 0; i < 8; i++) await tick();
}

type H = ReturnType<typeof harness>;

async function loaded(path: string): Promise<H> {
  const h = harness();
  assert.equal(await h.effects.open(path), true);
  await flush();
  return h;
}

/** The model read again with the extent scaled: another mesh of the same path, as a re-read of a rewritten file lands. */
async function rewritten(h: H, path: string, scale: number): Promise<Event> {
  const load = loadModel(await openModel(path), h.blobs);
  return { type: "fileLoaded", artifact: "model", load: { ...load, mesh: { ...load.mesh, radius: load.mesh.radius * scale } } };
}

/** The size the node markers should have on the mesh shown: the pure function over its segments (no window in Node: 900 px). */
function nodeSizeOf(h: H, s: State): number {
  const edges = h.blobs.f32(s.mesh!.edgePositions);
  return smartNodeSize(edges.length ? edges : h.blobs.f32(s.mesh!.linePositions), s.mesh!.radius, 900);
}

test("(b) a mesh replaced in the tick its size was asked gets its own size, not the replaced mesh's", async () => {
  const h = await loaded(SOLID);
  try {
    const first = nodeSizeOf(h, h.store.get());
    const reread = await rewritten(h, SOLID, 25);
    h.store.dispatch({ type: "setNodes", on: true });
    // One tick: the size of the mesh just shown was asked for; before it lands the model is read again, with another extent.
    h.store.dispatch(reread);
    await flush();
    const s = h.store.get();
    const want = nodeSizeOf(h, s);
    assert.notEqual(want, first, "the two extents are told apart by the size (the test is not vacuous)");
    assert.equal(s.nodes.size, want, "the size is the shown mesh's");
    assert.equal(s.nodes.auto, true);
  } finally {
    h.effects.dispose();
  }
});

test("(a) the size after a model read again with another extent, A -> B -> A, equals a fresh run at A", async () => {
  const x = await loaded(SOLID);
  const fresh = await loaded(SOLID);
  try {
    for (const h of [x, fresh]) h.store.dispatch({ type: "setNodes", on: true });
    await flush();
    for (const scale of [25, 1]) {
      x.store.dispatch(await rewritten(x, SOLID, scale));
      await flush();
    }
    assert.equal(x.store.get().nodes.size, fresh.store.get().nodes.size);
    assert.equal(x.store.get().nodes.size, nodeSizeOf(x, x.store.get()));
    // Nothing is left in `s.jobs` for a size that landed.
    assert.deepEqual(Object.keys(x.store.get().jobs).filter((k) => k.endsWith("Size")), []);
  } finally {
    x.effects.dispose();
    fresh.effects.dispose();
  }
});

test("(a) a size the user chose is never asked again, and a size set back to automatic is measured again", async () => {
  const h = await loaded(SOLID);
  try {
    h.store.dispatch({ type: "setNodes", on: true });
    await flush();
    const auto = h.store.get().nodes.size;
    h.store.dispatch({ type: "setNodeSize", size: 9 });
    await flush();
    assert.equal(h.store.get().nodes.size, 9);
    h.store.dispatch({ type: "setNodeSize", size: null, auto: true });
    await flush();
    assert.equal(h.store.get().nodes.size, auto);
  } finally {
    h.effects.dispose();
  }
});

/** The hinge model with the card on and a fault in the node coordinates its size is measured from. */
async function faulty(): Promise<{ h: H; faults: () => number }> {
  const h = await loaded(HINGES);
  let n = 0;
  const real = h.blobs.get.bind(h.blobs);
  h.blobs.get = (ref: BlobRef) => {
    if (new Error().stack!.includes("buildNodeCoordsMap")) {
      n++;
      throw new RangeError("node blob evicted");
    }
    return real(ref);
  };
  return { h, faults: () => n };
}

test("(c) a hinge size that cannot be measured ends failed with its reason, is asked once, and no dispatch throws", async () => {
  const { h, faults } = await faulty();
  try {
    let thrown = 0;
    const send = (e: Event) => {
      try {
        h.store.dispatch(e);
      } catch {
        thrown++;
      }
    };
    send({ type: "setHinges", on: true });
    await flush();
    for (const on of [true, false, true, false, true]) send({ type: "setPlaying", on });
    await flush();
    assert.equal(thrown, 0, "an event that has nothing to do with the size does not throw for it");
    assert.equal(faults(), 1, "the size is asked once for the mesh shown, not by every event after it");
    const job = h.store.get().jobs.hingeSize;
    assert.equal(job?.status, "failed");
    assert.match(job?.reason ?? "", /node blob evicted/);
    assert.equal(h.store.get().hinges.size, null, "no size landed");
  } finally {
    h.effects.dispose();
  }
});

/** The state's own element declarations that carry OpenSees tags. */
const elementDecls = (s: State): string[] => Object.entries(s.decls).filter(([, d]) => (d.element?.metas ?? []).length > 0).map(([p]) => p);

function previewOf(h: H, s: State) {
  const kind = setKindOf(s);
  const table = s.mesh?.nodes ? { ids: h.blobs.get(s.mesh.nodes.ids) as ArrayLike<number>, xyz: h.blobs.get(s.mesh.nodes.xyz) as ArrayLike<number> } : null;
  const m = membersOf(s, kind, table);
  return m.ok ? { kind, ids: m.ids, notes: m.notes } : { kind, reason: m.reason };
}

test("(a, b) the preview after a selection A -> B -> A equals a fresh run at A and the function of the state; two selections in one tick land the last", async () => {
  const x = await loaded(HINGES);
  const fresh = await loaded(HINGES);
  try {
    const [pa, pb] = elementDecls(x.store.get());
    assert.ok(pa && pb && pa !== pb, "the model has two elements with OpenSees tags");
    const pick = (decls: string[]): Event => ({ type: "selectDecls", decls });
    x.store.dispatch(pick([pa]));
    await flush();
    x.store.dispatch(pick([pb]));
    await flush();
    const b = x.store.get().workspace.preview;
    // Two in one tick: only the last lands.
    x.store.dispatch(pick([pa]));
    x.store.dispatch(pick([pb]));
    await flush();
    assert.deepEqual(x.store.get().workspace.preview, b, "the burst lands the last selection's members");
    x.store.dispatch(pick([pa]));
    await flush();
    fresh.store.dispatch(pick([pa]));
    await flush();
    assert.deepEqual(x.store.get().workspace.preview, fresh.store.get().workspace.preview);
    assert.deepEqual(x.store.get().workspace.preview, previewOf(x, x.store.get()));
    assert.ok("ids" in x.store.get().workspace.preview!, "the selection gave members");
  } finally {
    x.effects.dispose();
    fresh.effects.dispose();
  }
});

test("(c) the preview's status is its constant key, ready once it landed (the status shape, apart from the behaviour above)", async () => {
  const h = await loaded(HINGES);
  try {
    h.store.dispatch({ type: "selectDecls", decls: [elementDecls(h.store.get())[0]!] });
    await flush();
    assert.deepEqual(h.store.get().jobs.workspacePreview, { key: "preview", status: "ready" });
  } finally {
    h.effects.dispose();
  }
});

test("(c) a preview that cannot be made ends failed with its reason, and throws nowhere", async () => {
  const h = await loaded(HINGES);
  const real = h.blobs.get.bind(h.blobs);
  h.blobs.get = (ref: BlobRef) => {
    if (/nodeTable|workspacePreview/.test(new Error().stack!)) throw new RangeError("node table evicted");
    return real(ref);
  };
  try {
    const [pa] = elementDecls(h.store.get());
    h.store.dispatch({ type: "selectDecls", decls: [pa!] });
    await flush();
    const job = h.store.get().jobs.workspacePreview;
    assert.equal(job?.status, "failed");
    assert.match(job?.reason ?? "", /node table evicted/);
  } finally {
    h.effects.dispose();
  }
});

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

const undeclared = (paths: Iterable<string>, declared: readonly string[]): string[] =>
  [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));

test("(e) each job's key and run read only the store paths its spec declares", async () => {
  // Imported here, so the other cases run (and fail on their own) on code that has no such modules.
  const { gaussSizeJob, hingeSizeJob, nodeSizeJob } = await import("../../src/effects/autoSize.ts");
  const { workspacePreviewJob } = await import("../../src/effects/workspacePreview.ts");
  const h = await loaded(HINGES);
  try {
    const on: State = { ...h.store.get(), nodes: { ...h.store.get().nodes, on: true, size: null }, hinges: { ...h.store.get().hinges, on: true, size: null }, gaussPoints: { ...h.store.get().gaussPoints, on: true, size: null } };
    const [pa] = elementDecls(on);
    const picked: State = { ...on, selection: { ...on.selection, decls: [pa!] } };
    for (const spec of [nodeSizeJob(h.blobs), hingeSizeJob(h.blobs), gaussSizeJob(h.blobs), workspacePreviewJob(h.blobs)]) {
      const k = recording(picked);
      const key = spec.key(k.state);
      assert.ok(key, `${spec.name} is wanted in the state probed`);
      const r = recording(picked);
      assert.notEqual(await spec.run(r.state, key), undefined);
      assert.ok(r.paths.size > 0 && (spec.name === "workspacePreview" || k.paths.size > 0), `${spec.name}: the probe saw reads (the preview's key is one constant)`);
      assert.deepEqual(undeclared(k.paths, spec.reads), [], `${spec.name}'s key reads store paths its spec does not declare`);
      assert.deepEqual(undeclared(r.paths, spec.reads), [], `${spec.name}'s run reads store paths its spec does not declare`);
    }
    // The key of a size is none when its markers are off, a size was chosen, or no mesh is shown.
    for (const [spec, off] of [
      [nodeSizeJob(h.blobs), { ...on, nodes: { ...on.nodes, on: false } }],
      [nodeSizeJob(h.blobs), { ...on, nodes: { ...on.nodes, size: 5 } }],
      [hingeSizeJob(h.blobs), { ...on, hinges: { ...on.hinges, size: 5 } }],
      [gaussSizeJob(h.blobs), { ...on, mesh: null }],
    ] as const) assert.equal(spec.key(off), null, spec.name);
  } finally {
    h.effects.dispose();
  }
});

test("(a) a size is measured against the window it is asked in: nothing is kept for a mesh asked again at another window size", async () => {
  const h = await loaded(SOLID);
  const g = globalThis as { window?: unknown };
  try {
    h.store.dispatch({ type: "setNodes", on: true });
    await flush();
    const wide = h.store.get().nodes.size;
    g.window = { innerWidth: 120, innerHeight: 120 };
    h.store.dispatch({ type: "setNodeSize", size: null, auto: true });
    await flush();
    const s = h.store.get();
    const edges = h.blobs.f32(s.mesh!.edgePositions);
    const want = smartNodeSize(edges.length ? edges : h.blobs.f32(s.mesh!.linePositions), s.mesh!.radius, 120);
    assert.notEqual(want, wide, "the two window sizes are told apart by the size (the test is not vacuous)");
    assert.equal(s.nodes.size, want);
  } finally {
    delete g.window;
    h.effects.dispose();
  }
});
