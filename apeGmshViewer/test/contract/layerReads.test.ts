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
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import * as h5wasm from "h5wasm/node";
import * as THREE from "three";
import { fileURLToPath } from "node:url";
import { LAYER_SPECS, LayerSet, type Drawing, type LayerContext, type LayerSpec } from "../../src/renderer/layers/registry.ts";
import { nextSceneInputs, type HeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { fieldsOf } from "../../src/state/contour.ts";
import { combinationFieldsOf, contourView, deformView } from "../../src/state/selectors.ts";
import { reduce, userEventOf } from "../../src/state/reduce.ts";
import { readUserFile, readUserResultColumn, readUserSet, type UserH5 } from "../../src/reader/userFile.ts";
import { CombinationFeed, UserResultFeed, VariantRunner, type StepValues, type VariantDoor } from "../../src/renderer/contour.ts";
import { userCombinationColumn } from "../../src/effects.ts";
import { compareStagesOf } from "../../src/main/compareStages.ts";
import { ResultsHost } from "../../src/main/results.ts";
import type { ResultsH5 } from "../../src/reader/results.ts";
import { readCaseValues } from "../../src/reader/userSpectra.ts";
import type { CompareIn, Event, State, VariantsIn } from "../../src/state/types.ts";
import { harness, opened, tick, until, withThemeTarget } from "../contour/harness.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { atomic, GENERATORS, MOVES, rngOf, seedFor, VIEWPORT, walk, type Move } from "./moves.ts";

await h5wasm.ready;
const H5 = h5wasm as unknown as UserH5;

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
  ["office_building.h5", "office_building.ladruno"],
  // Its stage erect draws nodes with no displacement (the missing-displacement markers, ADR 0145 S8a).
  ["contour_nodata.h5", "contour_nodata.results.h5"],
].map(([m, r]) => [fixture(m!), fixture(r!)] as [string, string]);
/** Where a fixture's probe starts, when not at its first step: contour_nodata's nodes with no displacement are drawn on stage erect. */
const START: Readonly<Record<string, Event[]>> = {
  "contour_nodata.results.h5": [{ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }],
};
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

/** Wait until `settled`, judged once the effects have answered what was dispatched (test/contract/layers.test.ts `settle`, #3426). */
async function settle(h: H, what: string): Promise<void> {
  await tick();
  await until(() => settled(h), what);
}

/**
 * Every card the registry names on, a section plane through the column (the caps), the deformed shape on, and the
 * surfaces coloured by a nodal contour (the caps colour by it, and the deformed shape reads its source).
 */
function turnOn(h: H, specs: Readonly<Record<string, LayerSpec>>): void {
  for (const sp of Object.values(specs)) if (sp.card) h.store.dispatch({ type: sp.card, on: true } as Event);
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  h.store.dispatch({ type: "setClipOffset", id: "plane-1", offset: 0.5 });
  h.store.dispatch({ type: "setDeform", on: true });
  // The reference ghost's switch is the deformed shape's, not a card (ADR 0145 S8a).
  h.store.dispatch({ type: "setReferenceGhost", on: true });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  // The first nodal field component of a results stage (every fixture here has one).
  const f = (h.store.get().results?.stages ?? []).map((st) => fieldsOf(st)[0]).find((x) => x !== undefined);
  if (!f) throw new Error("turnOn: the fixture has no results stage with a nodal field");
  h.store.dispatch({ type: "setContourField", field: f.name, component: f.components[0]!.key });
  for (const e of START[h.store.get().artifacts.results?.path.split(/[\\/]/).pop() ?? ""] ?? []) h.store.dispatch(e);
}

/**
 * The compare user result, as a state: no fixture has a compare variant's .user.h5 to show one from. Over vu10's open
 * compare set (`probeVariants`) its branch reads past the compare set; whether it draws right is its own tests'.
 */
const variantStates = (s: State): State[] => [
  { ...s, visibility: { ...s.visibility, colourBy: "contour" }, variants: { ...s.variants, shown: { name: "probe", component: "probe" } } } as State,
];

const WALKS: [number, number][] = [[21, 14], [22, 14]];

/** The value at a dotted path; undefined past a missing step (layers/registry.ts keys on the same). */
function readPath(root: unknown, path: string): unknown {
  let v: unknown = root;
  for (const k of path.split(".")) {
    if (v === null || typeof v !== "object") return undefined;
    v = (v as Record<string, unknown>)[k];
  }
  return v;
}

/**
 * D7: the declared reads a move replaced, as `s.<path>` and `x.<path>` (the state before the move against the state it
 * settled to, the effects' answers included), over every probe run.
 */
const replaced = new Set<string>();

/**
 * Syncs `specs` through their probes in `probes`: one live layer each, synced along the way, and a new one on demand.
 * `states(s)` syncs `s` in the other theme and back (as states, wherever the walks are; setTheme is also a move), then the
 * compare user result, then `s` again. `src` is where the held columns come from (the effects', or a feed's).
 */
function syncer(h: H, specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>, src: HeldSources = sourcesOf(h)) {
  const live = Object.fromEntries(Object.entries(specs).map(([n, sp]) => [n, sp.make()])) as Record<string, Drawing>;
  let x: SceneInputs | null = null;
  const probe = (n: string) => probes.get(n) ?? probes.set(n, newProbe()).get(n)!;
  const syncLive = (s: State = h.store.get()): SceneInputs => {
    x = nextSceneInputs(x, s, h.blobs, src);
    for (const [n, sp] of Object.entries(specs)) syncRecorded(sp, live[n]!, probe(n), s, x, h.blobs);
    return x;
  };
  const syncFresh = (s: State = h.store.get()) => {
    const fx = nextSceneInputs(null, s, h.blobs, src);
    for (const [n, sp] of Object.entries(specs)) {
      const l = sp.make() as Drawing;
      syncRecorded(sp as LayerSpec, l, probe(n), s, fx, h.blobs);
      l.dispose();
    }
  };
  const both = (s: State) => {
    syncLive(s);
    syncFresh(s);
  };
  const states = (s: State) => {
    for (const theme of [s.theme === "dark" ? "light" : "dark", s.theme] as const) both({ ...s, theme });
    for (const vs of variantStates(s)) both(vs);
    syncLive(s);
  };
  /** Note which declared reads `before` → `after` replaced (D7). */
  const note = (before: State, xb: SceneInputs | null, after: State, xa: SceneInputs) => {
    for (const sp of Object.values(specs)) {
      for (const p of sp.reads) if (readPath(before, p) !== readPath(after, p)) replaced.add(`s.${p}`);
      for (const p of sp.uses) if (!xb || readPath(xb, p) !== readPath(xa, p)) replaced.add(`x.${p}`);
    }
  };
  const dispose = () => {
    for (const l of Object.values(live)) l.dispose();
  };
  return { live: syncLive, fresh: syncFresh, both, states, note, dispose, x: () => x };
}

/**
 * Probe `specs` on one fixture: each layer synced along the moves (after every dispatch) and a new one at every
 * settled state, through its probe in `probes`; at the state everything is turned on and at the end, as states.
 */
async function probeOn(h: H, name: string, specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>, moves: (state: () => State) => Iterable<Move>): Promise<number> {
  turnOn(h, specs);
  const sy = syncer(h, specs, probes);
  let ran = 0;
  await settle(h, `${name}: turned on`);
  sy.live();
  // Where every card, the plane and the contour are on (the walks may turn them off).
  sy.states(h.store.get());
  for (const m of moves(() => h.store.get())) {
    const before = h.store.get();
    const xb = sy.x();
    for (const e of m.events) {
      h.store.dispatch(e);
      sy.live();
    }
    await settle(h, `${name}: ${m.what}`);
    const xa = sy.live();
    sy.note(before, xb, h.store.get(), xa);
    sy.fresh();
    ran++;
  }
  sy.states(h.store.get());
  sy.dispose();
  return ran;
}

const PLATE = fileURLToPath(new URL("../fixtures/vu16/plate.h5", import.meta.url));
const PLATE_USER = fileURLToPath(new URL("../fixtures/vu16/plate.user.h5", import.meta.url));
const COMBINATIONS = fileURLToPath(new URL("../fixtures/vu7b/sanramon_case.user.h5", import.meta.url));
const list = (d: string) => readdirSync(d);

/**
 * The column contours on real files: vu16's plate with its footfall user result read (test/contour/columnFeed.test.ts's
 * set), every card and a section plane on; then vu7b's User Combination shown over it (its staleness against this mesh
 * cleared, as columnFeed's `combinationState` does): the branches of the contour no contract fixture reaches.
 */
async function probeColumns(specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>): Promise<void> {
  const h = withThemeTarget(harness());
  opens.push(h);
  if (!(await h.effects.open(PLATE))) throw new Error(`plate did not load: ${h.store.get().artifacts.model?.error}`);
  const userFeed = new UserResultFeed(h.store, async (req) => readUserResultColumn(H5, req.path, PLATE, null, list, req.name, req.component));
  const combinationFeed = new CombinationFeed(h.store, (req) =>
    userCombinationColumn({ readUserCase: async (r) => readCaseValues(H5, r.path, readUserFile(H5, r.path, null).spectra, r.case, r.target, r.label) }, req),
  );
  const sy = syncer(h, specs, probes, { ...sourcesOf(h), userResult: () => userFeed.held, combination: () => combinationFeed.held });
  /** Dispatch `events`, let `settle` read what they ask, and note what they replaced (D7). */
  const step = async (events: Event[], settle: () => Promise<void> | null = () => null) => {
    const before = h.store.get();
    const xb = sy.x();
    for (const e of events) {
      h.store.dispatch(e);
      sy.live();
    }
    await settle();
    const xa = sy.live();
    sy.note(before, xb, h.store.get(), xa);
    sy.fresh();
  };
  h.store.dispatch({ type: "userOpened", path: PLATE_USER });
  h.store.dispatch(userEventOf(PLATE_USER, readUserSet(H5, PLATE_USER, PLATE, null, list)));
  for (const sp of Object.values(specs)) if (sp.card) h.store.dispatch({ type: sp.card, on: true } as Event);
  h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
  h.store.dispatch({ type: "setColourBy", by: "contour" });
  sy.live();
  // The plate's footfall user result, read.
  await step([{ type: "setContourField", field: "footfall", component: "footfall_ratio", source: "user" }], () => userFeed.check());
  assert.equal(h.store.get().userResult?.status, "ready", "precondition: the user result was read");
  sy.states(h.store.get());
  // vu7b's User Combination over the plate, evaluated.
  const read = readUserSet(H5, COMBINATIONS, null, null, list);
  if (!read.ok) throw new Error(read.error);
  const current = { ...read, staleness: { ...read.staleness, combinations: [], zones: { ...read.staleness.zones, spectra: { stale: false, reason: "" } } } };
  h.store.dispatch({ type: "userOpened", path: COMBINATIONS });
  h.store.dispatch(userEventOf(COMBINATIONS, current));
  const name = "CQC Ex";
  const f = combinationFieldsOf(reduce(h.store.get(), { type: "setPhase", at: { kind: "combination", name } }), name);
  if (!f.ok) throw new Error(`precondition: the combination offers a field: ${f.reason}`);
  await step(
    [
      { type: "setPhase", at: { kind: "combination", name } },
      { type: "setContourField", field: f.fields[0]!.name, component: f.fields[0]!.components[0]!.key },
    ],
    () => combinationFeed.check(),
  );
  assert.ok(h.store.get().combination !== null, "precondition: the combination was asked for and answered");
  sy.states(h.store.get());
  sy.dispose();
}

const VU10 = (p: string) => fileURLToPath(new URL(`../fixtures/vu10/${p}`, import.meta.url));
const CRACKED = VU10("cracked/plate_cracked.ladruno");
const STUDY: VariantsIn = {
  manifest: VU10("study.variants.json"),
  version: "1.0.0",
  newer: null,
  rows: [
    { index: 0, label: "Uncracked", path: "plate_uncracked.h5", params: { "Ie/Ig": 1 } },
    { index: 1, label: "Cracked", path: "cracked/plate_cracked.h5", params: { "Ie/Ig": 0.35 } },
  ],
  refused: [],
  active: 0,
  compare: null,
};

/** A VariantDoor over a second results host, as main's compare door answers (test/variants/difference.test.ts's). */
function compareDoor(): { door: VariantDoor; close: () => void } {
  const host = new ResultsHost(h5wasm as unknown as ResultsH5, h5wasm.ready, { idleMs: 50 });
  const door: VariantDoor = {
    variantsSwitch: async () => ({ ok: false, reason: "not in this probe" }),
    variantsCompare: async (index, label) => {
      const a = await host.open(CRACKED);
      if (!a.ok) return { ok: false, reason: a.error };
      const compare: CompareIn = { index, label, results: CRACKED, femHash: a.meta.lineage?.femHash ?? null, stages: compareStagesOf(a.meta) };
      return { ok: true, compare, nodeIds: a.nodeIds };
    },
    compareClose: async () => host.close(),
    readCompareStep: async (req) => {
      const r = host.readStep({ ...req, path: CRACKED });
      return r.ok ? { ok: true, seq: r.seq, nodal: r.nodal } : { ok: false, seq: r.seq, error: r.error };
    },
    compareModel: async () => ({ ok: false, slot: null, reason: "not in this probe" }),
    compareUserRead: async () => ({ slot: null, path: null, read: { ok: false, error: "not in this probe" } }),
    compareUserReadResult: async () => ({ slot: null, read: { ok: false, reason: "refused", detail: "not in this probe" } }),
  };
  return { door, close: () => host.close() };
}

/**
 * The variants difference on vu10's pair (test/variants/difference.test.ts's set): the window set open, the compare set
 * opened through a VariantRunner, and the move table's setDifference on, a step on, and off, each read to the end.
 */
async function probeVariants(specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>): Promise<void> {
  const h = withThemeTarget(await opened(VU10("plate_uncracked.h5"), VU10("plate_uncracked.ladruno")));
  opens.push(h);
  const { door, close } = compareDoor();
  const runner = new VariantRunner(h.store, h.blobs, door, () => h.effects.currentStep(), { current: null });
  const off = runner.start();
  try {
    for (const sp of Object.values(specs)) if (sp.card) h.store.dispatch({ type: sp.card, on: true } as Event);
    h.store.dispatch({ type: "variantsRead", study: STUDY });
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
    h.store.dispatch({ type: "setColourBy", by: "contour" });
    h.store.dispatch({ type: "setContourField", field: "DISPLACEMENT", component: "DISPLACEMENT/Uy" });
    h.store.dispatch({ type: "variantCompare", row: { index: 1, label: "Cracked" } });
    await until(() => h.store.get().variants.compare?.status === "open" && settled(h), "the compare set");
    const sy = syncer(h, specs, probes, { ...sourcesOf(h), difference: () => runner.heldDifference });
    sy.live();
    const rng = rngOf(0x10);
    const gen = MOVES.setDifference;
    assert.equal(typeof gen, "function", "setDifference is a move");
    const moves: Move[] = [];
    const on = (gen as (c: { state: State; rng: () => number }) => Move | null)({ state: h.store.get(), rng });
    assert.ok(on, "setDifference applies with the compare set open");
    moves.push(on, { what: "step 1", events: [{ type: "setResultStep", step: 1 }] } as Move);
    for (const m of moves) {
      const before = h.store.get();
      const xb = sy.x();
      for (const e of m.events) {
        h.store.dispatch(e);
        sy.live();
      }
      await until(() => contourView(h.store.get()).state === "difference" && settled(h) && runner.heldDifference?.key === (contourView(h.store.get()) as { key?: string }).key, `vu10: ${m.what}`);
      const xa = sy.live();
      sy.note(before, xb, h.store.get(), xa);
      sy.fresh();
    }
    sy.states(h.store.get());
    const offMove = (gen as (c: { state: State; rng: () => number }) => Move | null)({ state: h.store.get(), rng });
    assert.ok(offMove, "setDifference turns the difference off");
    const before = h.store.get();
    const xb = sy.x();
    for (const e of offMove.events) h.store.dispatch(e);
    await settle(h, "vu10: difference off");
    sy.note(before, xb, h.store.get(), sy.live());
    sy.fresh();
    sy.dispose();
  } finally {
    off();
    close();
  }
}

/**
 * A step whose read failed (#3412), which no move reaches: the caps then ask why (selectors `stepReadFailure`), and
 * that follows the results file, so the file's change and its read again are synced too, as states of the reducer's own.
 */
async function probeFailedStep(specs: Readonly<Record<string, LayerSpec>>, probes: Map<string, Probe>): Promise<void> {
  const [model, results] = FIXTURES.find(([, r]) => r.endsWith("contour_staged.results.h5"))!;
  const h = withThemeTarget(await opened(model, results));
  opens.push(h);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  turnOn(h, specs);
  const sy = syncer(h, specs, probes);
  await settle(h, "failed step: turned on");
  sy.live();
  const real = h.host.readStep.bind(h.host);
  h.host.readStep = ((req: Parameters<typeof real>[0]) => ({ ok: false, seq: req.seq, error: "truncated" })) as unknown as typeof real;
  h.store.dispatch({ type: "setResultStep", step: 1 });
  await until(() => h.store.get().resultStep?.status === "failed", "the step read to fail");
  sy.live();
  sy.fresh();
  const path = h.store.get().artifacts.results!.path;
  let was = h.store.get();
  for (const e of [{ type: "fileChanged", path }, { type: "fileOpened", artifact: "results", path }] as Event[]) {
    const next = reduce(was, e);
    sy.note(was, sy.x(), next, sy.x()!);
    sy.both(next);
    was = next;
  }
  sy.dispose();
}

/** Every generator of the move table once, in the table's order, each made for the state it starts from (D7). */
function* everyMove(state: () => State): Generator<Move> {
  const rng = rngOf(0xd7);
  for (const [, gen] of GENERATORS) {
    const m = gen({ state: state(), rng });
    if (m) yield m;
  }
}

const all = (state: () => State, name: string): Iterable<Move> =>
  (function* () {
    yield* atomic(state);
    for (const [seed, n] of WALKS) yield* walk(seedFor(seed, name), n, state);
    yield* everyMove(state);
  })();

/** The ways a declared read changes that no move of a fixture produces (D7), by `s.<path>` or `x.<path>`. */
const FILE = "set when a file is read (the fixtures are fixed here; S1's re-read moves open them again)";
const COMPARE_USER = "a compare user result needs a compare variant's .user.h5, and no fixture has one (variantStates probes it as a state, over vu10's open compare set)";
const NOT_MOVED: Readonly<Record<string, string>> = {
  "s.mesh": FILE,
  "s.artifacts.model": FILE,
  "s.lineage": FILE,
  "s.results": FILE,
  "s.decls": FILE,
  "s.blocks": FILE,
  "s.definitions": FILE,
  "s.ndm": FILE,
  "s.neutralLoads": FILE,
  "s.sequence": FILE,
  "s.stageElements": FILE,
  "s.user": FILE,
  "s.contour.declaredUnits": FILE,
  "s.contour.reads": "counts the results re-reads (resultsLoaded): " + FILE,
  "s.variants.shown": COMPARE_USER,
};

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
    const h = withThemeTarget(await opened(model, results));
    opens.push(h);
    const t0 = performance.now();
    const ran = await probeOn(h, name, LAYER_SPECS, probes, (state) => all(state, name));
    t.diagnostic(`${name}: ${ran} moves, ${Math.round(performance.now() - t0)} ms`);
  }
  await probeColumns(LAYER_SPECS, probes);
  await probeVariants(LAYER_SPECS, probes);
  await probeFailedStep(LAYER_SPECS, probes);
  const failures: string[] = [];
  for (const [n, sp] of Object.entries(LAYER_SPECS) as [string, LayerSpec][]) {
    const p = probes.get(n);
    assert.ok(p && p.state.paths.size > 0, `${n}: the probe never synced it`);
    const f = findingsOf(sp, p);
    if (f.undeclared.length) failures.push(`${n} reads what its spec does not declare (add to reads/uses/viewport): ${compact(f.undeclared).join(", ")}`);
    if (f.unused.length) failures.push(`${n} declares what it never reads (remove it): ${f.unused.join(", ")}`);
    // D7: a declared read no move replaces is a key the walks never turn.
    const still = [...sp.reads.map((r) => `s.${r}`), ...sp.uses.map((u) => `x.${u}`)].filter((r) => !replaced.has(r) && !(r in NOT_MOVED));
    if (still.length) failures.push(`${n} declares what no move replaces (D7: give it a move in test/contract/moves.ts, or say in NOT_MOVED why none can): ${still.join(", ")}`);
  }
  const stale = Object.keys(NOT_MOVED).filter((r) => replaced.has(r));
  assert.deepEqual(stale, [], "NOT_MOVED names a read a move replaced: take it out");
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
  const h = withThemeTarget(await opened(model, results));
  opens.push(h);
  const probes = new Map<string, Probe>();
  await probeOn(h, "self-test", { hinges: planted as LayerSpec }, probes, (state) => take(atomic(state), 6));
  const f = findingsOf(planted as LayerSpec, probes.get("hinges")!);
  assert.ok(f.undeclared.includes("s.hover"), `the planted read of s.hover is named: ${f.undeclared.join(", ")}`);
  assert.ok(f.unused.includes("s.materialTest"), `the planted declaration of materialTest is named: ${f.unused.join(", ")}`);
});

test("LayerSet: a layer syncs when a declared read is replaced, not on an undeclared one; one that threw runs again when a read is replaced", () => {
  let calls = 0;
  let fail = false;
  const counted: LayerSpec = {
    label: "counted",
    card: null,
    reads: ["hinges"],
    uses: ["theme"],
    viewport: ["dragging"],
    cursor: [],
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
  set.sync(s, x, c(false));
  assert.equal(calls, 1, "the first pass syncs");
  set.sync(s, x, c(false));
  assert.equal(calls, 1, "nothing replaced: no sync");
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
  assert.deepEqual([calls, set.failures], [6, [{ layer: "counted", why: "planted" }]], "it threw, and again when told to forget");
  fail = false;
  set.sync(s3, { theme: "light" } as unknown as SceneInputs, c(true));
  assert.equal(calls, 6, "nothing replaced: the same inputs would throw again, so no sync");
  set.sync({ ...s3, hinges: { on: true } } as unknown as State, { theme: "light" } as unknown as SceneInputs, c(true));
  assert.deepEqual([calls, set.failures], [8, []], "a read replaced: it forgets, then syncs");
});

test("LayerSet (ADR 0145 S7a): a structure read replaced builds, only cursor reads replaced updates, and an undeclared cursor entry is refused", () => {
  const spec: LayerSpec = {
    label: "planted",
    card: null,
    reads: ["hinges", "phase"],
    uses: ["drawn", "positions"],
    viewport: [],
    cursor: ["phase.at.step", "positions"],
    make: () => ({ root: new THREE.Group(), dispose: () => {} }),
    sync: () => true,
  };
  const set = new LayerSet({ spec });
  const c: LayerContext = { blobs: undefined as never, dragging: false, report: () => {} };
  const tally = () => ({ ...set.tally.spec });
  const hinges = { on: true }, axis: unknown[] = [];
  const at = (stage: number, step: number, ax = axis) => ({ hinges, phase: { axis: ax, at: { kind: "results", stage, step } } }) as unknown as State;
  const drawn = {}, p0 = {}, p1 = {};
  set.sync(at(0, 0), { drawn, positions: p0 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 1, update: 0 }, "the first sync builds");
  set.sync(at(0, 1), { drawn, positions: p1 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 1, update: 1 }, "a step and its positions (cursor reads) replaced: an update");
  set.sync(at(0, 1), { drawn, positions: p1 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 1, update: 1 }, "nothing replaced: skipped");
  set.sync(at(0, 1), { drawn, positions: p1 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 1, update: 1 }, "a new phase object equal but for nothing: skipped (the mask compares primitives)");
  set.sync(at(1, 2), { drawn, positions: p0 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 2, update: 1 }, "another stage under `phase` (its unmasked part) with the cursor reads: a build");
  set.sync(at(1, 2, []), { drawn, positions: p0 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 3, update: 1 }, "`phase.axis` replaced: a build");
  set.sync(at(1, 2), { drawn: {}, positions: p0 } as unknown as SceneInputs, c);
  assert.deepEqual(tally(), { build: 4, update: 1 }, "a SceneInputs structure read replaced: a build");
  assert.throws(() => new LayerSet({ spec: { ...spec, cursor: ["resultStep"] } }), /spec's cursor names resultStep, which its reads and uses do not declare/);
  assert.throws(() => new LayerSet({ spec: { ...spec, cursor: ["phases.at"] } }), /spec's cursor names phases\.at/);
  // A whole structure read named as a cursor (review of #3431: the hinges' cursor given "hinges", "mesh" and "drawn"
  // left O7 green, as every build counted as an update): refused, outside the cursor's domain.
  for (const whole of ["mesh", "drawn", "phase"]) {
    assert.throws(() => new LayerSet({ spec: { ...spec, reads: [...spec.reads, whole] as typeof spec.reads, cursor: [...spec.cursor, whole] as typeof spec.cursor } }), new RegExp(`spec's cursor names ${whole}, which is not a cursor read`));
  }
});

/**
 * A sample of each event the move table skips as viewport-drawn (test/contract/moves.ts `VIEWPORT`): the skip says it
 * writes no path a registered layer declares, and this holds it to that. A new viewport-drawn skip needs a sample here.
 */
// ADR 0145 S8c: the last one, selectNodes, is a move: the highlight layer draws the node selection.
const VIEWPORT_SAMPLES: Readonly<Partial<Record<Event["type"], (s: State) => Event>>> = {};

test("C1: an event the move table skips as viewport-drawn writes no path a registered layer declares", async () => {
  const skipped = (Object.entries(MOVES) as [Event["type"], (typeof MOVES)[Event["type"]]][])
    .filter(([, m]) => typeof m !== "function" && m.skip.startsWith(VIEWPORT))
    .map(([type]) => type)
    .sort();
  assert.deepEqual(skipped, Object.keys(VIEWPORT_SAMPLES).sort(), "every viewport-drawn skip has a sample here, and every sample is one");
  const [model, results] = FIXTURES[FIXTURES.length - 2]!;
  const h = withThemeTarget(await opened(model, results));
  opens.push(h);
  h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 0 } });
  await settle(h, "step 0");
  const s0 = h.store.get();
  const x0 = nextSceneInputs(null, s0, h.blobs, sourcesOf(h));
  const writes: string[] = [];
  for (const [type, sample] of Object.entries(VIEWPORT_SAMPLES)) {
    const s1 = reduce(s0, sample!(s0));
    assert.notEqual(s1, s0, `${type}: the sample changes the state`);
    const x1 = nextSceneInputs(x0, s1, h.blobs, sourcesOf(h));
    for (const [n, sp] of Object.entries(LAYER_SPECS) as [string, LayerSpec][]) {
      for (const p of sp.reads) if (readPath(s0, p) !== readPath(s1, p)) writes.push(`${type} writes s.${p}, which ${n} reads`);
      for (const p of sp.uses) if (readPath(x0, p) !== readPath(x1, p)) writes.push(`${type} replaces x.${p}, which ${n} uses`);
    }
  }
  assert.deepEqual(writes, [], "a viewport-drawn skip writes a declared read: make it a move (test/contract/moves.ts)");
});
