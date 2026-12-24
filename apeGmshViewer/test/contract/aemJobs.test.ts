// ADR 0145 D5 (S9i): the specs of the AEM jobs (src/effects/aem.ts `aemIndexJob`, `aemFrameJob`), read as data.
// The behaviour is in aem.test.ts, through the effects; here what the specs declare:
//
// (e) declared reads: the key, the identity and the run read only the store paths the spec declares;
// (c) the key reads the store alone: each declared read moves it (or is the status or the stages it is made over), and
//     what is not declared (the theme, the camera) does not;
// (i) the index key: the open results file's path when it holds AEM stages, else none; the results being read hold the index;
// (j) what a replacement of the results does to the kept index: it drops it, and a key that is none has no object.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge } from "../../src/effects.ts";
import { aemFrameJob, aemFrameKey, aemIndexJob, aemIndexWaits } from "../../src/effects/aem.ts";
import { ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
const P = repo("tests/fixtures/aem/fork_9b0265edc_v1m4/aem_2d_v1m4.ladruno");
const QUAD = repo("tests/fixtures/ladruno/quad2d.ladruno");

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

/** The state after opening `results` on real effects, with the AEM read when the file holds one. */
async function stateOf(results: string): Promise<{ s: State; done: () => void }> {
  const store = new Store();
  const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
  const bridge = {
    openModel: async () => ({ ok: false, error: "no model" }),
    openResults: (path: string) => host.open(path),
    aemIndex: async (path: string) => host.aemIndex(path),
    readAemModel: async (r: Parameters<ResultsHost["readAemModel"]>[0]) => host.readAemModel(r),
    readAemOutput: async (r: Parameters<ResultsHost["readAemOutput"]>[0]) => host.readAemOutput(r),
  } as unknown as Bridge;
  const effects = new Effects(store, new BlobStore(), bridge);
  effects.openSet({ model: null, geometry: null, results, particles: null });
  const settled = (s: State) => s.artifacts.results?.status === "ready" && (results === QUAD || (s.aem?.status === "ready" && s.aem.frame?.status === "ready"));
  for (let i = 0; i < 1000 && !settled(store.get()); i++) await new Promise((x) => setTimeout(x, 5));
  for (let i = 0; i < 8; i++) await tick();
  return { s: store.get(), done: () => (effects.dispose(), host.close()) };
}

const undeclared = (paths: Iterable<string>, declared: readonly string[]): string[] =>
  [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));

test("(e) the index job's key, identity and run read only the store paths its spec declares", async () => {
  const states = [await stateOf(P), await stateOf(QUAD)];
  try {
    const { spec } = aemIndexJob(new Store(), {} as Bridge);
    const paths = new Set<string>();
    for (const { s } of states) {
      const rec = recording(s);
      const key = spec.key(rec.state);
      spec.identity!(rec.state, key);
      rec.paths.forEach((p) => paths.add(p));
      // The run reads nothing of the state: the key names the file.
      const run = recording(s);
      if (key !== null) await Promise.resolve(spec.run(run.state, key)).catch(() => undefined);
      assert.deepEqual([...run.paths], [], "the run reads the key, not the state");
    }
    assert.ok(paths.size > 3, "the probe saw the reads");
    assert.deepEqual(undeclared(paths, spec.reads), [], "the index job reads store paths its spec does not declare: add them to its reads");
    assert.deepEqual(spec.invalidatedBy, [], "what replaces the kept index is the identity, which depends on the key");
  } finally {
    states.forEach((x) => x.done());
  }
});

test("(e) the frame job's key and run read only the store paths its spec declares, and every state the run reads from is in its key's reads or its invalidation", async () => {
  const { s, done } = await stateOf(P);
  try {
    const off = { ...s, aem: { ...s.aem!, on: false } };
    const colourless = { ...s, aem: { ...s.aem!, colour: null } };
    // A bridge that answers from the fixture, so the run reaches `build` and what it reads there is recorded.
    const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
    await host.open(P);
    const bridge = { readAemModel: async (r: Parameters<ResultsHost["readAemModel"]>[0]) => host.readAemModel(r), readAemOutput: async (r: Parameters<ResultsHost["readAemOutput"]>[0]) => host.readAemOutput(r) } as unknown as Bridge;
    const spec = aemFrameJob(new Store(), bridge, { index: { of: (stages) => ({ stages, gen: 1 }) } });
    const paths = new Set<string>();
    const runPaths = new Set<string>();
    for (const state of [s, off, colourless]) {
      const rec = recording(state);
      const key = spec.key(rec.state);
      rec.paths.forEach((p) => paths.add(p));
      const run = recording(state);
      if (key !== null) assert.ok((await spec.run(run.state, key)).frame, "the run built its frame");
      run.paths.forEach((p) => runPaths.add(p));
    }
    host.close();
    assert.ok([...runPaths].some((p) => p.startsWith("springs.")), "the probe reached build, where the look is read");
    assert.ok(paths.size > 10, "the probe saw the reads");
    assert.ok(runPaths.size > 10, "and the run's");
    // A read of the key or of the run is declared; the invalidation is declared reads too (the key's full value includes it).
    assert.deepEqual(undeclared(paths, spec.reads), [], "the frame key reads store paths its spec does not declare: add them to its reads");
    assert.deepEqual(undeclared(runPaths, spec.reads), [], "the frame run reads store paths its spec does not declare: add them to its reads");
    assert.ok(spec.invalidatedBy!.every((p) => spec.reads.includes(p)), "what replaces the kept frame is a declared read");
    assert.deepEqual(spec.invalidatedBy, ["aem.stages"], "the key does not name the index read again: its stages do");
  } finally {
    done();
  }
});

test("(c) each read the frame job declares moves its key (or is the status or the stages it is made over), and what it does not declare does not", async () => {
  const { s, done } = await stateOf(P);
  try {
    const spec = aemFrameJob(new Store(), {} as Bridge, { index: { of: (stages) => ({ stages, gen: 1 }) } });
    const a = s.aem!;
    const st = a.stages[0]!;
    const key = spec.key(s);
    assert.ok(key, "the frame is wanted");
    const moves: [string, State][] = [
      ["aem.path", { ...s, aem: { ...a, path: "other.ladruno" } }],
      ["aem.stage", { ...s, aem: { ...a, stages: [st, { ...st, id: "stage_1" }], stage: 1 } }],
      ["aem.output", { ...s, aem: { ...a, output: a.output - 1 } }],
      ["aem.colour", { ...s, aem: { ...a, colour: a.colour === "KE" ? "|u|" : "KE" } }],
      ["contour.cmap", { ...s, contour: { ...s.contour, cmap: s.contour.cmap === "viridis" ? "turbo" : "viridis" } }],
      ["deform.on", { ...s, deform: { ...s.deform, on: !s.deform.on } }],
      ["deform.scale", { ...s, deform: { ...s.deform, scale: s.deform.scale + 1 } }],
      ["deform.ghost", { ...s, deform: { ...s.deform, ghost: !s.deform.ghost } }],
      ["cracks.on", { ...s, cracks: { ...s.cracks, on: !s.cracks.on } }],
      ["cracks.aemField", { ...s, cracks: { ...s.cracks, aemField: s.cracks.aemField === "damage" ? "crack_width" : "damage" } }],
      ["cracks.cmap", { ...s, cracks: { ...s.cracks, cmap: s.cracks.cmap === "viridis" ? "turbo" : "viridis" } }],
      ["cracks.minDamage", { ...s, cracks: { ...s.cracks, minDamage: s.cracks.minDamage + 0.1 } }],
      ["cracks.minOpening", { ...s, cracks: { ...s.cracks, minOpening: s.cracks.minOpening + 0.1 } }],
      ["springs.on", { ...s, springs: { ...s.springs, on: !s.springs.on } }],
      ["springs.scale", { ...s, springs: { ...s.springs, scale: s.springs.scale + 1 } }],
      ["springs.headSize", { ...s, springs: { ...s.springs, headSize: s.springs.headSize + 1 } }],
      ["springs.colorBy", { ...s, springs: { ...s.springs, colorBy: s.springs.colorBy === "mono" ? "magnitude" : "mono" } }],
      ["springs.thin", { ...s, springs: { ...s.springs, thin: !s.springs.thin } }],
      ["visibility.opacity", { ...s, visibility: { ...s.visibility, opacity: s.visibility.opacity / 2 } }],
      ["visibility.edges", { ...s, visibility: { ...s.visibility, edges: !s.visibility.edges } }],
    ];
    for (const [path, moved] of moves) assert.notEqual(spec.key(moved), key, `${path} does not move the key`);
    // What the key is made over, beside them: nothing wanted when the blocks are off, are loading, or have no output.
    assert.equal(spec.key({ ...s, aem: { ...a, on: false } }), null, "aem.on");
    assert.equal(spec.key({ ...s, aem: { ...a, status: "loading" } }), null, "aem.status");
    assert.equal(spec.key({ ...s, aem: { ...a, stages: [{ ...st, nOutputs: 0, steps: [], time: [] }] } }), null, "aem.stages (an output)");
    const covered = new Set([...moves.map(([p]) => p), "aem.on", "aem.status", "aem.stages"]);
    assert.deepEqual(spec.reads.filter((r) => !covered.has(r)), [], "every declared read is shown to matter");
    // What it does not declare does not move it: the theme, the camera, the mesh, the selection.
    assert.equal(spec.key({ ...s, theme: s.theme === "light" ? "dark" : "light" }), key, "the theme");
    assert.equal(spec.key({ ...s, aem: { ...a, frame: null, lastCounts: null } }), key, "the frame reported");
    assert.equal(aemFrameKey(s), key);
  } finally {
    done();
  }
});

test("(i) the index key: the open results file's path when it holds AEM stages, else none; the results being read hold the index", async () => {
  const withAem = await stateOf(P);
  const without = await stateOf(QUAD);
  try {
    const { spec } = aemIndexJob(new Store(), {} as Bridge);
    assert.equal(spec.key(withAem.s), P);
    assert.equal(spec.key(without.s), null);
    assert.equal(aemIndexWaits(withAem.s), false);
    const opened = { ...withAem.s, artifacts: { ...withAem.s.artifacts, results: { ...withAem.s.artifacts.results!, status: "opened" as const } } };
    const stale = { ...withAem.s, artifacts: { ...withAem.s.artifacts, results: { ...withAem.s.artifacts.results!, stale: true } } };
    assert.deepEqual([aemIndexWaits(opened), aemIndexWaits(stale)], [true, true]);
    assert.equal(spec.key(opened), null, "a file being read is not indexed");
  } finally {
    withAem.done();
    without.done();
  }
});

test("(j) the results replaced drop the kept index, and no key has no object", async () => {
  const withAem = await stateOf(P);
  const without = await stateOf(QUAD);
  try {
    const { spec } = aemIndexJob(new Store(), {} as Bridge);
    const job = (s: State) => spec.identity!(s, spec.key(s));
    const reread = (s: State): State => ({ ...s, results: { ...s.results! } });
    assert.notEqual(job(reread(withAem.s)), job(withAem.s), "the AEM's blocks follow the results object");
    assert.equal(job(without.s), null, "nothing wanted names no object");
  } finally {
    withAem.done();
    without.done();
  }
});
