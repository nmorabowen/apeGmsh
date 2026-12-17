// ADR 0145 D5 (S9h): the spec of the particle index job (src/effects/particles.ts `particleIndexJob`), read as data.
// The behaviour is in particleIndex.test.ts, through the effects; here what the spec declares:
//
// (e) declared reads: the key, the identity and the run read only the store paths the spec declares;
// (i) the key: the results' particle stages, else the seeded set, else none; the results being read hold the index;
// (j) what a replacement of the results does to the kept index: it drops the results' own, never a seeded set's.

import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as h5wasm from "h5wasm/node";
import { Effects, type Bridge } from "../../src/effects.ts";
import { particleIndexJob, particleIndexKey, particleIndexWaits } from "../../src/effects/particles.ts";
import { readParticleSet, ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { Store } from "../../src/state/store.ts";
import type { State } from "../../src/state/types.ts";
import { tick } from "../contour/harness.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as ResultsH5;
const repo = (rel: string) => fileURLToPath(new URL(`../../../${rel}`, import.meta.url));
const ALL = repo("tests/fixtures/mpm/particles_v1m2.ladruno");
const QUAD = repo("tests/fixtures/ladruno/quad2d.ladruno");
const SET = repo("tests/fixtures/mpm/particle_set_v1.h5");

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

/** The state after opening `set` on real effects, with the particles read, or none when the set has none. */
async function stateOf(results: string | null, particles: string | null): Promise<{ s: State; done: () => void }> {
  const store = new Store();
  const host = new ResultsHost(H5, h5wasm.ready, { idleMs: 5 });
  const bridge = {
    openModel: async () => ({ ok: false, error: "no model" }),
    openResults: (path: string) => host.open(path),
    particleIndex: async (path: string) => host.particleIndex(path),
    particleSet: () => readParticleSet(H5, h5wasm.ready, SET),
  } as unknown as Bridge;
  const effects = new Effects(store, new BlobStore(), bridge);
  effects.openSet({ model: null, geometry: null, results, particles });
  const settled = (s: State) => (results === null || s.artifacts.results?.status === "ready") && (results === QUAD && particles === null ? true : particles === null && results === null ? true : s.particles?.status === "ready");
  for (let i = 0; i < 1000 && !settled(store.get()); i++) await new Promise((x) => setTimeout(x, 5));
  for (let i = 0; i < 8; i++) await tick();
  return { s: store.get(), done: () => (effects.dispose(), host.close()) };
}

test("(e) the key, the identity and the run read only the store paths the spec declares", async () => {
  const states = [await stateOf(ALL, null), await stateOf(null, SET), await stateOf(QUAD, SET), await stateOf(QUAD, null)];
  try {
    const store = new Store();
    let setPath: string | null = null;
    const { spec } = particleIndexJob(store, {} as Bridge, { setPath: () => setPath });
    const paths = new Set<string>();
    for (const [i, { s }] of states.entries()) {
      setPath = i === 1 || i === 2 ? SET : null;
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
    const declared = spec.reads;
    const undeclared = [...paths].filter((p) => !declared.some((d) => p === d || p.startsWith(`${d}.`) || (d.startsWith(`${p}.`) && !p.endsWith(".*"))));
    assert.deepEqual(undeclared, [], "the index job reads store paths its spec does not declare: add them to its reads");
    assert.deepEqual(spec.invalidatedBy, [], "what replaces the kept index is the identity, which depends on the key");
  } finally {
    states.forEach((x) => x.done());
  }
});

test("(i) the key: the results' particle stages, else the seeded set, else none; the results being read hold the index", async () => {
  const withParticles = await stateOf(ALL, null);
  const noParticles = await stateOf(QUAD, null);
  try {
    assert.equal(particleIndexKey(withParticles.s, null), JSON.stringify(["results", ALL]));
    assert.equal(particleIndexKey(withParticles.s, SET), JSON.stringify(["results", ALL]), "the results' own stages are drawn before a set");
    assert.equal(particleIndexKey(noParticles.s, SET), JSON.stringify(["set", SET]));
    assert.equal(particleIndexKey(noParticles.s, null), null);
    assert.equal(particleIndexWaits(withParticles.s), false);
    const opened = { ...withParticles.s, artifacts: { ...withParticles.s.artifacts, results: { ...withParticles.s.artifacts.results!, status: "opened" as const } } };
    const stale = { ...withParticles.s, artifacts: { ...withParticles.s.artifacts, results: { ...withParticles.s.artifacts.results!, stale: true } } };
    assert.deepEqual([particleIndexWaits(opened), particleIndexWaits(stale)], [true, true]);
  } finally {
    withParticles.done();
    noParticles.done();
  }
});

test("(j) the results replaced drop the kept index of the results' particles and never a seeded set's", async () => {
  const withParticles = await stateOf(ALL, null);
  const seeded = await stateOf(QUAD, SET);
  try {
    const job = (s: State, setPath: string | null) => {
      const store = new Store();
      return particleIndexJob(store, {} as Bridge, { setPath: () => setPath }).spec.identity!(s, particleIndexKey(s, setPath));
    };
    const reread = (s: State): State => ({ ...s, results: { ...s.results! } });
    assert.notEqual(job(reread(withParticles.s), null), job(withParticles.s, null), "the results' particles follow the results object");
    assert.equal(job(reread(seeded.s), SET), job(seeded.s, SET), "a seeded set does not");
    assert.equal(job(seeded.s, SET), null);
  } finally {
    withParticles.done();
    seeded.done();
  }
});
