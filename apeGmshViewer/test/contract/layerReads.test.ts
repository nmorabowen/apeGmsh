// O4, declared reads (ADR 0145 D2, D7), over every layer of the registry (src/renderer/layers/registry.ts). The
// registry keys a layer on what its spec declares it reads, so a read the spec leaves out is a stale layer, and a
// declaration it never reads is a sync for nothing. Here every registered layer is synced through recording proxies of
// the state, of its SceneInputs and of the viewport's inputs, on every fixture, after every dispatch of the atomic
// moves and seeded walks (test/contract/moves.ts) and at every settled state, both as one layer synced along the way
// (its incremental paths: a held step, a kept build) and as a new layer each time (its full build). Then, per layer:
//
// - undeclared: a path it read that no declaration covers (a declared path is it or holds it; a step on the way to a
//   declared path is not a read of its own) fails, naming the path;
// - unused: a declared path it never read (neither it nor anything under it) fails, naming the declaration.
//
// Probe coverage is the paths these moves take (ADR 0145 "Not established"): a branch no move reaches is not seen.
// The self-test plants one undeclared read and one unused declaration and requires both to be named.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import * as THREE from "three";
import { fileURLToPath } from "node:url";
import type { StepValues } from "../../src/renderer/contour.ts";
import { LAYER_SPECS, LayerSet, type Drawing, type LayerContext, type LayerSpec } from "../../src/renderer/layers/registry.ts";
import { nextSceneInputs, type HeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { deformView } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { atomic, seedFor, walk, type Move } from "./moves.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

/** layers.test.ts's fixtures: every registered overlay draws on one of them. */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno"],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
].map(([m, r]) => [fixture(m!), fixture(r!)] as [string, string]);
const tmp = mkdtempSync(join(tmpdir(), "agv-o4-"));
const reactionSet = await makeReactionSet(join(tmp, "set"));
FIXTURES.push([reactionSet.model, reactionSet.results]);
after(() => rmSync(tmp, { recursive: true, force: true }));

type H = Awaited<ReturnType<typeof opened>>;

// ---------------------------------------------------------------------------
// The recording proxies.

/**
 * Records every property read under a root as a dotted path (an array index is `#`; `has`, `ownKeys` and a symbol are
 * `<path>.*`). A proxy is made once per (path, object) and kept, so a layer synced again sees the same objects where
 * the state kept them: its own identity keys and the selectors' memos behave as they do live, and a read a memo answers
 * was recorded the first time. One recorder per layer: a memo filled through another layer's proxies never hides a
 * read from this one. `depth` stops the wrapping (SceneInputs is recorded to its fields and the held data's).
 */
class Recorder {
  readonly paths = new Set<string>();
  private readonly made = new Map<string, WeakMap<object, object>>();

  wrap<T>(v: T, path: string, depth: number): T {
    if (depth <= 0 || v === null || typeof v !== "object" || ArrayBuffer.isView(v)) return v;
    const proto = Object.getPrototypeOf(v);
    if (proto !== Object.prototype && proto !== Array.prototype && proto !== null) return v;
    let byObject = this.made.get(path);
    if (!byObject) this.made.set(path, (byObject = new WeakMap()));
    const had = byObject.get(v);
    if (had) return had as T;
    // A frozen object (SceneInputs is) cannot answer a proxy of its field: the proxy reads a copy, which is immutable too.
    const target = Object.isFrozen(v) ? (Array.isArray(v) ? [...v] : { ...v }) : v;
    const paths = this.paths;
    const at = (prop: string) => (path === "" ? prop : `${path}.${/^\d+$/.test(prop) ? "#" : prop}`);
    const p = new Proxy(target as object, {
      get: (t, prop, receiver) => {
        const value = Reflect.get(t, prop, receiver);
        if (typeof prop === "symbol") {
          paths.add(path === "" ? "*" : `${path}.*`);
          return value;
        }
        paths.add(at(prop));
        return typeof value === "function" ? value : this.wrap(value, at(prop), depth - 1);
      },
      has: (t, prop) => {
        paths.add(path === "" ? "*" : `${path}.*`);
        return Reflect.has(t, prop);
      },
      ownKeys: (t) => {
        paths.add(path === "" ? "*" : `${path}.*`);
        return Reflect.ownKeys(t);
      },
    });
    byObject.set(v, p);
    return p as T;
  }
}

/** What one layer read, by where: the store, its SceneInputs, the viewport's inputs. */
interface Probe {
  state: Recorder;
  scene: Recorder;
  viewport: Recorder;
}
const newProbe = (): Probe => ({ state: new Recorder(), scene: new Recorder(), viewport: new Recorder() });

/** `spec`'s sync of `layer` through `probe`'s proxies. */
function syncRecorded(spec: LayerSpec, layer: Drawing, probe: Probe, s: State, x: SceneInputs, blobs: H["blobs"]): void {
  const v = probe.viewport.wrap({ dragging: false }, "", 2);
  const c: LayerContext = { blobs, report: () => {}, get dragging() {
    return v.dragging;
  } };
  spec.sync(layer, probe.state.wrap(s, "", Infinity), probe.scene.wrap(x, "", 2), c);
}

// ---------------------------------------------------------------------------
// The findings.

/** A read is declared when a declaration is it or holds it, or when it is a step on the way to one. */
const covered = (read: string, declared: readonly string[]): boolean =>
  declared.some((d) => read === d || read.startsWith(`${d}.`) || (d.startsWith(`${read}.`) && !read.endsWith(".*")));
/** A declaration is read when it, or anything under it, was. */
const readUnder = (d: string, reads: ReadonlySet<string>): boolean => [...reads].some((p) => p === d || p.startsWith(`${d}.`));

interface Findings {
  undeclared: string[];
  unused: string[];
}

/**
 * The undeclared reads as a short list to declare: each cut at its first key that is data (a record key, an index, an
 * enumeration) and at three steps, and a path dropped when a longer one is listed (it was a step on the way).
 */
function compact(paths: readonly string[]): string[] {
  const cut = new Set<string>();
  for (const p of paths) {
    const [side, ...rest] = p.split(".");
    const keep: string[] = [];
    for (const k of rest) {
      if (keep.length === 3 || k === "#" || k === "*" || /[/:]/.test(k)) break;
      keep.push(k);
    }
    if (keep.length) cut.add([side, ...keep].join("."));
  }
  return [...cut].filter((p) => ![...cut].some((q) => q.startsWith(`${p}.`))).sort();
}

function findingsOf(spec: LayerSpec, probe: Probe): Findings {
  const sides: [string, Recorder, readonly string[]][] = [
    ["s", probe.state, spec.reads],
    ["x", probe.scene, spec.uses],
    ["viewport", probe.viewport, spec.viewport],
  ];
  const undeclared: string[] = [];
  const unused: string[] = [];
  for (const [side, rec, declared] of sides) {
    for (const p of [...rec.paths].sort()) if (!covered(p, declared)) undeclared.push(`${side}.${p}`);
    for (const d of declared) if (!readUnder(d, rec.paths)) unused.push(`${side}.${d}`);
  }
  return { undeclared, unused };
}

// ---------------------------------------------------------------------------
// The walk.

/** The held data as app.ts wires the viewport's sources to the effects. */
const sourcesOf = (h: H): HeldSources => ({
  step: () => h.effects.currentStep() as unknown as StepValues | null,
  displacement: () => h.effects.currentDisplacement(),
  lineDiagram: () => h.effects.currentLineDiagram(),
  combination: () => null,
  userResult: () => null,
  difference: () => null,
  stations: () => h.effects.stationsOfStep(),
});

/** The step shown is fully here: its read settled and, while the deformed shape shows, its displacement computed. */
function settled(h: H): boolean {
  const s = h.store.get();
  const at = s.phase.at;
  if (at?.kind !== "results") return true;
  const d = h.effects.currentStep();
  if (!d || d.stage !== at.stage || d.step !== at.step) return s.resultStep?.status === "failed";
  if (s.resultStep?.status === "loading") return false;
  const v = deformView(s);
  if (v.state === "loading" || v.state === "ready" || v.state === "partial") {
    if (h.effects.currentDisplacement()?.key !== v.keys.disp) return false;
    if (v.state === "loading") return false;
  }
  return true;
}

/** Every card the registry names on, a section plane through the column (the caps), the deformed shape on. */
function turnOn(h: H, specs: Readonly<Record<string, LayerSpec>>): void {
  for (const sp of Object.values(specs)) if (sp.card) h.store.dispatch({ type: sp.card, on: true } as Event);
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  h.store.dispatch({ type: "setClipOffset", id: "plane-1", offset: 0.5 });
  h.store.dispatch({ type: "setDeform", on: true });
}

const WALKS: [number, number][] = [[21, 14], [22, 14]];

/**
 * Probe `specs` on one fixture: each layer synced along the moves (after every dispatch) and a new one at every
 * settled state, through its probe in `probes`; then the other theme and back (a layer reads it from SceneInputs).
 */
async function probeOn(h: H, name: string, specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>, moves: (state: () => State) => Iterable<Move>): Promise<number> {
  turnOn(h, specs);
  const live = Object.fromEntries(Object.entries(specs).map(([n, sp]) => [n, sp.make()])) as Record<string, Drawing>;
  let x: SceneInputs | null = null;
  const probe = (n: string) => probes.get(n) ?? probes.set(n, newProbe()).get(n)!;
  const syncLive = (s: State = h.store.get()) => {
    x = nextSceneInputs(x, s, h.blobs, sourcesOf(h));
    for (const [n, sp] of Object.entries(specs)) syncRecorded(sp, live[n]!, probe(n), s, x, h.blobs);
  };
  const syncFresh = (s: State = h.store.get()) => {
    const fx = nextSceneInputs(null, s, h.blobs, sourcesOf(h));
    for (const [n, sp] of Object.entries(specs)) {
      const l = sp.make() as Drawing;
      syncRecorded(sp as LayerSpec, l, probe(n), s, fx, h.blobs);
      l.dispose();
    }
  };
  let ran = 0;
  syncLive();
  for (const m of moves(() => h.store.get())) {
    for (const e of m.events) {
      h.store.dispatch(e);
      syncLive();
    }
    await until(() => settled(h), `${name}: ${m.what}`);
    syncLive();
    syncFresh();
    ran++;
  }
  // The other theme and back, as states (the effects style a page on setTheme, and there is none here).
  const s = h.store.get();
  for (const theme of [s.theme === "dark" ? "light" : "dark", s.theme] as const) {
    syncLive({ ...s, theme });
    syncFresh({ ...s, theme });
  }
  for (const l of Object.values(live)) l.dispose();
  return ran;
}

const all = (state: () => State, name: string): Iterable<Move> =>
  (function* () {
    yield* atomic(state);
    for (const [seed, n] of WALKS) yield* walk(seedFor(seed, name), n, state);
  })();

/** The first `n` moves of a lazy script (each drawn after the one before it was applied). */
function* take(moves: Iterable<Move>, n: number): Generator<Move> {
  if (n <= 0) return;
  for (const m of moves) {
    yield m;
    if (--n <= 0) return;
  }
}

const opens: H[] = [];
after(() => {
  for (const h of opens) {
    h.effects.dispose();
    h.host.close();
  }
});

// ---------------------------------------------------------------------------

test("O4: every registered layer reads exactly what its spec declares", async (t) => {
  const probes = new Map<string, Probe>();
  for (const [model, results] of FIXTURES) {
    const name = results.split(/[\\/]/).pop()!;
    const h = await opened(model, results);
    opens.push(h);
    const t0 = performance.now();
    const ran = await probeOn(h, name, LAYER_SPECS, probes, (state) => all(state, name));
    t.diagnostic(`${name}: ${ran} moves, ${Math.round(performance.now() - t0)} ms`);
  }
  const failures: string[] = [];
  for (const [n, sp] of Object.entries(LAYER_SPECS) as [string, LayerSpec][]) {
    const p = probes.get(n);
    assert.ok(p && p.state.paths.size > 0, `${n}: the probe never synced it`);
    const f = findingsOf(sp, p);
    if (f.undeclared.length) failures.push(`${n} reads what its spec does not declare (add to reads/uses/viewport): ${compact(f.undeclared).join(", ")}`);
    if (f.unused.length) failures.push(`${n} declares what it never reads (remove it): ${f.unused.join(", ")}`);
  }
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O4 self-test: a planted undeclared read and a planted unused declaration are both named", async () => {
  const base = LAYER_SPECS.hinges as unknown as LayerSpec;
  assert.ok(!base.reads.includes("hover") && !base.reads.includes("materialTest"), "the planted paths are not the hinges' own");
  const planted: LayerSpec = {
    ...base,
    reads: [...base.reads, "materialTest"],
    sync: (l, s, x, c) => {
      void s.hover;
      return base.sync(l, s, x, c);
    },
  };
  const [model, results] = FIXTURES[0]!;
  const h = await opened(model, results);
  opens.push(h);
  const probes = new Map<string, Probe>();
  await probeOn(h, "self-test", { hinges: planted as LayerSpec }, probes, (state) => take(atomic(state), 6));
  const f = findingsOf(planted as LayerSpec, probes.get("hinges")!);
  assert.ok(f.undeclared.includes("s.hover"), `the planted read of s.hover is named: ${f.undeclared.join(", ")}`);
  assert.ok(f.unused.includes("s.materialTest"), `the planted declaration of materialTest is named: ${f.unused.join(", ")}`);
});

test("LayerSet: a layer syncs when a declared read is replaced, not on an undeclared one; a sync that threw runs again", () => {
  let calls = 0;
  let fail = false;
  const counted: LayerSpec = {
    card: null,
    reads: ["hinges"],
    uses: ["theme"],
    viewport: ["dragging"],
    make: () => ({ root: new THREE.Group(), dispose: () => {} }),
    sync: () => {
      calls++;
      if (fail) throw new Error("planted");
      return true;
    },
  };
  const set = new LayerSet({ counted });
  const c = (dragging: boolean): LayerContext => ({ blobs: undefined as never, dragging, report: () => {} });
  const s = { hinges: { on: false }, hover: null } as unknown as State;
  const x = { theme: "dark" } as unknown as SceneInputs;
  assert.equal(set.sync(s, x, c(false)), true, "the first pass syncs");
  assert.equal(set.sync(s, x, c(false)), false, "nothing replaced: no sync");
  set.sync({ ...s, hover: { id: 1 } } as unknown as State, x, c(false));
  assert.equal(calls, 1, "an undeclared path replaced: no sync");
  set.sync({ ...s, hinges: { on: false } } as unknown as State, x, c(false));
  assert.equal(calls, 2, "a declared store path replaced (an equal value, a new object): a sync");
  const s2 = { ...s, hinges: { on: true } } as unknown as State;
  set.sync(s2, { theme: "light" } as unknown as SceneInputs, c(false));
  assert.equal(calls, 3, "a declared store path and a SceneInputs field replaced together: one sync");
  set.sync(s2, { theme: "light" } as unknown as SceneInputs, c(true));
  assert.equal(calls, 4, "a viewport input changed: a sync");
  fail = true;
  const s3 = { ...s2, hinges: { on: false } } as unknown as State;
  assert.throws(() => set.sync(s3, { theme: "light" } as unknown as SceneInputs, c(true)), /planted/);
  fail = false;
  set.sync(s3, { theme: "light" } as unknown as SceneInputs, c(true));
  assert.equal(calls, 6, "the sync that threw runs again on the next pass");
});
