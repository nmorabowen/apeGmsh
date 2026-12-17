// The scene oracles of ADR 0145 (D7), on a real `Viewport` driven through
// `onState` in Node (the `ViewportHost` seam, test/contract/headless.ts):
//
// O1 path independence: after every settled move of a walk, the live scene
//    equals the scene of a fresh run that replays only the state reached: a
//    new store, new effects, new blobs and a new viewport, in this process.
//    It is fresh because no memo in src/renderer or src/state is a module
//    slot (ADR 0145 D2, S2b): each is keyed by an object of its run (its
//    declarations, mesh, blobs, node ids, positions), or is a pure function
//    of a key that is its whole input (the colormap textures by name). The
//    module-level state left is pinned in scripts/adr0145-baseline.json, and
//    test/contract/moduleState.test.ts fails on a new entry, so a memo that
//    could hand the live run's value to the fresh run cannot come back
//    unseen (the string-keyed plan slot of state/extrapolation.ts was the
//    last: moduleState.test.ts holds it). At each walk's end the same check
//    also runs in a worker thread, with its own module instances.
// O2 no silent change: after every dispatch, and on every look while a move
//    settles, the scene differs from the scene of the last frame drawn only
//    if a frame is pending.
// O3 one writer: within one sync pass (one `onState`), each object's
//    `visible` and each buffer's `needsUpdate` is written by one method.
//    Scope: only `Object3D.visible` and the `needsUpdate` of `BufferAttribute`
//    and `InterleavedBuffer` are intercepted (not material properties,
//    uniforms, draw ranges or instance counts), and a write is attributed to
//    the method `onScene` called, so two sites under one callee count as one
//    writer (e.g. rebuild's ghost.visible, reached through applyVisibility).
//
// O2's other half, no frame asked for when nothing changed: the scripted
// walk's count of such frames is pinned per fixture in IDLE_PIN (the
// baseline's `idle`). The guarded requestRender calls over-asked on every
// fixture; ADR 0145 S7a's digest scheduler (renderer/sceneDigest.ts) lowered
// every pin to 0, and the pins hold it there.
//
// "Settled" is the ADR's: no read in flight in the state, the step shown read
// (and its displacement, while the deformed shape shows), no drag.
//
// What fails today and cannot be fixed in this slice is in KNOWN, which may
// only shrink: a divergence not in it fails (an O3 case must match an entry
// exactly, so a third writer of a known pair is new), and an entry no run
// observes fails too (it was fixed: delete it). KNOWN_PIN equals KNOWN's
// length: deleting an entry lowers it, and adding one is a visible pin bump,
// a maintainer gate (ADR 0145 D8).
//
// Budget (per PR): DEFAULT_SEEDS = 4 random walks of WALK_LENGTH moves per
// fixture (drawn from test/contract/moves.ts MOVES) beside the scripted walk, about 30 s for this file on the
// maintainer's machine (2 walks: 20 s; 20 walks: 120 s). Set
// APEGMSH_SCENE_SEEDS for a wider run (nightly).

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { LAYER_SPECS } from "../../src/renderer/layers/registry.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, tick, withThemeTarget } from "../contour/harness.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { drawnBy, fieldNames, freshHere, freshScene, movedState, sceneOf, settle, viewportOver, type Fresh, type Opened } from "./headless.ts";
import { BASELINE } from "./baseline.ts";
import { GENERATORS, rngOf, seedFor } from "./moves.ts";
import { differences, digest, snapshot, type SceneSnapshot } from "./sceneSnapshot.ts";

// ---------------------------------------------------------------------------
// The ledger.

export interface Known {
  /** the oracle and what it observes, exactly as the test names it */
  case: string;
  /** the issue to file (or filed) for it */
  issue: string;
  reason: string;
}

/**
 * Divergences observed today that this slice does not fix. May only shrink.
 * The three O3 entries are evidence section 2's "writers per quantity": in a
 * pass that changes both what is drawn and the deformed shape, applyVisibility
 * (through rebuild) and redeform both write the visibility of the edges and of
 * the ghost's children. They agree today, so nothing is drawn wrong, but a
 * frame guard on either would be the reference-ghost bug again. ADR 0145 S8a
 * (ghost and markers) and S8c (surfaces, lines, edges) make each one layer's.
 */
export const KNOWN: readonly Known[] = [
  {
    case: "O3 edges.visible: Viewport.applyVisibility + Viewport.redeform",
    issue: "#3406 (ADR 0145 S8c): the mesh edges' visibility has two writers",
    reason: "edgesShown() is applied by rebuild (via applyVisibility) and again by redeform in the same pass",
  },
  {
    case: "O3 ghost/LineSegments.visible: Viewport.applyVisibility + Viewport.redeform",
    issue: "#3406 (ADR 0145 S8a): the reference ghost's children have two visibility writers",
    reason: "applyGhostVisibility() runs in rebuild (via applyVisibility) and again in redeform in the same pass",
  },
  {
    case: "O3 ghost/Mesh.visible: Viewport.applyVisibility + Viewport.redeform",
    issue: "#3406 (ADR 0145 S8a): the reference ghost's children have two visibility writers",
    reason: "as the ghost's edges: applyGhostVisibility() in rebuild and in redeform",
  },
];

/** KNOWN's length, exactly (scripts/adr0145-baseline.json `known`): lowering it with a fixed entry is welcome, raising it is a maintainer gate (ADR 0145 D8). */
const KNOWN_PIN = BASELINE.known;

/** A failure KNOWN holds: an O3 case exactly, an O1 or O2 case followed by its detail. */
function isKnown(failure: string): boolean {
  return KNOWN.some((k) => failure === k.case || failure.startsWith(`${k.case} (`));
}

/**
 * O2's other half (ADR 0145 D4): frames the scripted walk asks for while the
 * scene has not changed, at most, per fixture (scripts/adr0145-baseline.json
 * `idle`). Measured on 9e6143d3; S7 lowers each to 0. Exceeded fails the
 * walk; beaten prints a diagnostic only (lower it by hand). Its keys are
 * exactly FIXTURES' results names (the test below). Raising one is a
 * maintainer gate.
 */
const IDLE_PIN: Readonly<Record<string, number>> = BASELINE.idle;

// ---------------------------------------------------------------------------
// Fixtures, cards and moves.

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

/** [model, results] pairs: test/contract/layers.test.ts's, so every overlay draws on one. */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno"],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
];
const tmp = mkdtempSync(join(tmpdir(), "agv-scene-"));
const reactionSet = await makeReactionSet(join(tmp, "set"));
FIXTURES.push([reactionSet.model, reactionSet.results]);
after(() => rmSync(tmp, { recursive: true, force: true }));
const path = (name: string) => (/[\\/]/.test(name) ? name : fixture(name));

test("IDLE_PIN names exactly the fixtures the walk runs: a key for no fixture, or a fixture with no key, fails", () => {
  const walked = FIXTURES.map(([, r]) => r.split(/[\\/]/).pop()!).sort();
  const pinned = Object.keys(IDLE_PIN).sort();
  assert.deepEqual(
    { unknown: pinned.filter((k) => !walked.includes(k)), unpinned: walked.filter((k) => !pinned.includes(k)) },
    { unknown: [], unpinned: [] },
    "scripts/adr0145-baseline.json `idle`: delete a key no fixture walks; a new fixture needs its measured pin (a maintainer gate)",
  );
});

/**
 * Registered layers whose card the walks here do not start with, and why. O1's drawn walks replay only REPLAYED moves,
 * so they never switch it either; O4's (layerReads.test.ts) and C3's (layers.test.ts) walks do (test/contract/moves.ts).
 */
const NOT_AT_SETUP: Partial<Record<Event["type"], string>> = {
  // Started on, O1 finds its offsets at step 0 of the scripted walk differ between the live and a fresh viewport on the
  // frame fixtures (frame3d [15]: 0.4847 live, 0.1600 fresh), identical on main: a finding of its own (#3424).
  setLineDiagram: "O1 path dependence of the line diagram's offsets when started on (pre-existing on main, #3424)",
};

/**
 * Every registered layer's card on (src/renderer/layers/registry.ts: a new layer is walked from its first commit, unless
 * NOT_AT_SETUP says why not), the deformed shape and its reference ghost on, and a section plane (the caps): the state each
 * walk starts from.
 */
const SETUP: Event[] = [
  ...Object.values(LAYER_SPECS).flatMap((spec): Event[] => (spec.card && !(spec.card in NOT_AT_SETUP) ? [{ type: spec.card, on: true } as Event] : [])),
  { type: "setDeform", on: true },
  { type: "setReferenceGhost", on: true },
  // A section plane, so the walks compare the caps (contour_staged's column is x in 0..1; elsewhere it trims the model).
  { type: "addClipPlane", normal: [1, 0, 0] },
  { type: "setClipOffset", id: "plane-1", offset: 0.5 },
];

/** A move of the state, applied, optionally without waiting for it to settle (playback skipping). */
interface Move {
  what: string;
  events: Event[];
  wait: boolean;
}

// The scripted walk (walk 0): every step, a skip, the deformed shape, and the viewport-drawn controls test/contract/
// moves.ts skips as "viewport-drawn" (the reference ghost, edges, opacity, node markers: they join MOVES in S6/S8), on
// which IDLE_PIN and KNOWN are measured. The random walks draw from MOVES (see `drawnWalk`).
function movePool(s: State): Move[] {
  const stage = 0;
  const steps = s.results!.stages[stage]!.time.length;
  const last = steps - 1;
  const at = (k: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step: k } });
  const groups = Object.entries(s.decls).filter(([, d]) => d.kind === "physical_group").map(([p]) => p);
  const scale = s.deform.scale;
  const moves: Move[] = [];
  for (let k = 0; k < steps; k++) moves.push({ what: `step ${k}`, events: [at(k)], wait: true });
  if (steps > 3) {
    moves.push({ what: "skip to 1", events: [at(1)], wait: false });
    moves.push({ what: "skip to 2", events: [at(2)], wait: false });
    moves.push({ what: `skip to ${last}`, events: [at(last)], wait: true });
  }
  moves.push({ what: "scale x2", events: [{ type: "setDeformScale", scale: scale * 2 }], wait: true });
  moves.push({ what: "scale x1", events: [{ type: "setDeformScale", scale }], wait: true });
  moves.push({ what: "deformed shape off", events: [{ type: "setDeform", on: false }], wait: true });
  moves.push({ what: "deformed shape on", events: [{ type: "setDeform", on: true }], wait: true });
  moves.push({ what: "reference ghost off", events: [{ type: "setReferenceGhost", on: false }], wait: true });
  moves.push({ what: "reference ghost on", events: [{ type: "setReferenceGhost", on: true }], wait: true });
  moves.push({ what: "edges off", events: [{ type: "setEdges", on: false }], wait: true });
  moves.push({ what: "edges on", events: [{ type: "setEdges", on: true }], wait: true });
  moves.push({ what: "opacity 0.5", events: [{ type: "setOpacity", value: 0.5 }], wait: true });
  moves.push({ what: "opacity 1", events: [{ type: "setOpacity", value: 1 }], wait: true });
  // A theme switch mid-walk and back: a layer's own theme cache must follow it as a fresh layer does.
  const theme = s.theme === "dark" ? "light" : "dark";
  moves.push({ what: `theme ${theme}`, events: [{ type: "setTheme", theme }], wait: true });
  moves.push({ what: `theme ${s.theme}`, events: [{ type: "setTheme", theme: s.theme }], wait: true });
  moves.push({ what: "node markers on", events: [{ type: "setNodes", on: true }], wait: true });
  moves.push({ what: "node markers off", events: [{ type: "setNodes", on: false }], wait: true });
  if (groups.length >= 2) {
    moves.push({ what: `hide ${groups[0]}`, events: [{ type: "setHidden", hidden: true, decls: [groups[0]!] }], wait: true });
    moves.push({
      what: `show ${groups[0]}, hide ${groups[1]}`,
      events: [{ type: "setHidden", hidden: false, decls: [groups[0]!] }, { type: "setHidden", hidden: true, decls: [groups[1]!] }],
      wait: true,
    });
    moves.push({ what: `isolate ${groups[1]}`, events: [{ type: "isolate", decls: [groups[1]!] }], wait: true });
    moves.push({ what: "show all", events: [{ type: "showAll" }], wait: true });
  }
  moves.push({ what: "back to step 0", events: [at(0)], wait: true });
  return moves;
}

/** The events that take a just-opened set straight to `s` (as far as the moves change it): O1's fresh path. */
function replayOf(s: State): Event[] {
  return [
    ...SETUP,
    { type: "setTheme", theme: s.theme },
    { type: "setPhase", at: s.phase.at! },
    { type: "setDeformScale", scale: s.deform.scale },
    { type: "setDeform", on: s.deform.on },
    { type: "setReferenceGhost", on: s.deform.ghost },
    { type: "setEdges", on: s.visibility.edges },
    { type: "setOpacity", value: s.visibility.opacity },
    { type: "setNodes", on: s.nodes.on },
    ...(s.visibility.hidden.length ? [{ type: "setHidden", hidden: true, decls: [...s.visibility.hidden] } as Event] : []),
  ];
}

const DEFAULT_SEEDS = 4;
const SCENE_SEEDS = Number(process.env["APEGMSH_SCENE_SEEDS"] ?? DEFAULT_SEEDS);
const WALK_LENGTH = 8;

/**
 * MOVES' generators whose state `replayOf` carries (the phase and step, the deformed shape, what is hidden, the theme), so O1's
 * fresh run reaches the walk's state. The cards', the contour units' and the stage selection's moves need a replay of
 * the whole state (movedState and replayOf grown to every MOVES dimension): ADR 0145 S2b.
 */
const REPLAYED: ReadonlySet<Event["type"]> = new Set(["setPhase", "setResultStep", "setDeform", "setDeformScale", "setHidden", "isolate", "showAll", "setTheme"]);
const DRAWN = GENERATORS.filter(([type]) => REPLAYED.has(type));

/**
 * Walk n > 0: WALK_LENGTH moves drawn from MOVES' replayed generators with seed n, each made for the state it starts
 * from. A move none of 40 draws applies to is dropped, and `note` says so (the walk is shorter than asked).
 */
function* drawnWalk(seed: number, fixture: string, state: () => State, note: (what: string) => void): Generator<Move> {
  const r = rngOf(seedFor(seed, fixture));
  for (let i = 0; i < WALK_LENGTH; i++) {
    let drawn = false;
    for (let tries = 0; tries < 40 && !drawn; tries++) {
      const m = DRAWN[Math.floor(r() * DRAWN.length)]![1]({ state: state(), rng: r });
      if (m) {
        drawn = true;
        yield { ...m, wait: true };
      }
    }
    if (!drawn) note(`walk ${seed}: move ${i + 1} of ${WALK_LENGTH} dropped, no generator applied in 40 draws`);
  }
}

// ---------------------------------------------------------------------------
// O2: the frame watcher.

/** Watches one viewport: after every dispatch and on every look, a changed scene must have a frame pending. */
function watchFrames(h: Opened, v: ReturnType<typeof viewportOver>) {
  const scene = sceneOf(v.viewport);
  let lastDrawn: string | null = null;
  let lastEvent = "(open)";
  const silent: string[] = [];
  let idle = 0;
  v.renderer.onRender = (s) => {
    if (s === scene) lastDrawn = digest(snapshot(scene));
  };
  const check = (where: string) => {
    const now = digest(snapshot(scene));
    if (now !== lastDrawn && !v.frames.pending) silent.push(where);
    else if (now === lastDrawn && v.frames.pending) idle++;
    v.frames.flush();
  };
  const dispatch = h.store.dispatch.bind(h.store);
  h.store.dispatch = (e: Event) => {
    lastEvent = e.type;
    dispatch(e);
  };
  // Subscribed after the viewport's listener, so it runs once the viewport has synced.
  const off = h.store.subscribe(() => check(`after ${lastEvent}`));
  v.frames.flush();
  return {
    /** a look between dispatches (while a move settles) */
    look: () => check(`between dispatches (last ${lastEvent})`),
    silent,
    /** frames asked for while the scene had not changed (ADR 0145 D4's other half, reported only until S7) */
    get idle() {
      return idle;
    },
    off,
  };
}

// ---------------------------------------------------------------------------
// O3: the write interceptors. Installed once, before any viewport, so every
// object built here writes `visible` through them; they record only inside a
// sync pass of the O3 test.

const visibleOf = new WeakMap<THREE.Object3D, boolean>();
let recording: ((target: object, prop: string) => void) | null = null;
Object.defineProperty(THREE.Object3D.prototype, "visible", {
  configurable: true,
  get(this: THREE.Object3D) {
    return visibleOf.get(this) ?? true;
  },
  set(this: THREE.Object3D, on: boolean) {
    recording?.(this, "visible");
    visibleOf.set(this, on);
  },
});
for (const proto of [THREE.BufferAttribute.prototype, THREE.InterleavedBuffer.prototype]) {
  const d = Object.getOwnPropertyDescriptor(proto, "needsUpdate")!;
  Object.defineProperty(proto, "needsUpdate", {
    ...d,
    set(this: object, on: boolean) {
      recording?.(this, "needsUpdate");
      d.set!.call(this, on);
    },
  });
}

/** The method a write came from: the frame `onScene` (or `onState`) called, or null for a write inside three itself (a constructor, a copy). */
function writerOf(stack: string): string | null {
  const frames = stack.split("\n").slice(3); // the Error line, the recorder, the setter
  if (/node_modules[\\/]three/.test(frames[0] ?? "")) return null;
  const i = frames.findIndex((l) => /\bViewport\.(onScene|onState) /.test(l));
  const at = i > 0 ? frames[i - 1]! : i === 0 ? frames[0]! : "(outside onState)";
  return /at (?:new )?([\w.$<>]+)/.exec(at)?.[1] ?? at.trim();
}

/** A readable name of a scene object: the viewport field (or layer) that holds it or its ancestor, and its type. */
function namer(v: Viewport): (target: object) => string | null {
  const roots = fieldNames(v);
  const owner = new Map<object, { o: THREE.Object3D; name: string }>();
  const objects = new Set<THREE.Object3D>();
  sceneOf(v).traverse((o) => {
    objects.add(o);
    const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (!g?.attributes) return;
    for (const [name, a] of [...Object.entries(g.attributes), ...(g.index ? [["(index)", g.index] as const] : [])]) {
      owner.set(a, { o, name });
      const data = (a as THREE.InterleavedBufferAttribute).data;
      if (data) owner.set(data, { o, name });
    }
  });
  const label = (o: THREE.Object3D): string => {
    const parts: string[] = [];
    for (let x: THREE.Object3D | null = o; x; x = x.parent) {
      const r = roots.get(x);
      if (r) return [r, ...parts.reverse()].join("/");
      parts.push(x.type);
    }
    return ["scene", ...parts.reverse().slice(1)].join("/");
  };
  return (t) => {
    if (t instanceof THREE.Object3D) return objects.has(t) ? label(t) : null;
    const at = owner.get(t);
    return at ? `${label(at.o)}:${at.name}` : null;
  };
}

// ---------------------------------------------------------------------------

const opens: { h: Opened; v: ReturnType<typeof viewportOver> }[] = [];
after(() => {
  for (const { h, v } of opens) {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
});

/** Each failure's case name: the oracle, then what it observed. Matched against KNOWN. */
const observed = new Set<string>();
const timings: string[] = [];
/** the oracle tests that ran to the end: the ledger check needs them all */
let ran = 0;

for (const [model, results] of FIXTURES) {
  const name = results.split(/[\\/]/).pop()!;
  test(`${name}: O1 path independence and O2 no silent change, over ${1 + SCENE_SEEDS} walks`, async (t) => {
    const t0 = performance.now();
    const failures: string[] = [];
    const record = (c: string, detail: string) => {
      if (!observed.has(c)) failures.push(`${c} (${detail})`);
      observed.add(c);
    };
    /** O1: the fresh run reaches the same state and draws what the live viewport drew there. */
    const compare = (live: SceneSnapshot, final: State, fresh: Fresh, where: string) => {
      assert.deepEqual(fresh.state, movedState(final), `${where}: the replay reaches the walk's state`);
      for (const d of differences(live, fresh.scene)) record(`O1 ${name}: ${d.at}`, `${where}; ${d.what}`);
    };
    const workers: Promise<void>[] = [];
    let checks = 0;
    for (let seed = 0; seed <= SCENE_SEEDS; seed++) {
      const h = withThemeTarget(await opened(path(model), path(results)));
      const v = viewportOver(h);
      opens.push({ h, v });
      const watch = watchFrames(h, v);
      for (const e of SETUP) h.store.dispatch(e);
      await settle(h, v.viewport, "the setup", watch.look);
      const walk = seed === 0 ? movePool(h.store.get()) : drawnWalk(seed, name, () => h.store.get(), (w) => t.diagnostic(w));
      const done: string[] = [];
      for (const m of walk) {
        for (const e of m.events) h.store.dispatch(e);
        done.push(m.what);
        if (!m.wait) continue;
        await settle(h, v.viewport, m.what, watch.look);
        // O1 at every settled prefix, in this process: no module memo carries the live run's values (see the header).
        v.frames.flush();
        const final = h.store.get();
        compare(drawnBy(v.viewport), final, await freshHere(path(model), path(results), replayOf(final)), `walk ${seed}: ${done.join(" → ")}`);
        checks++;
      }
      await settle(h, v.viewport, "the walk", watch.look);
      // A last look after the queued microtasks (the viewport's own follow-up dispatches) have run.
      await tick();
      watch.look();
      for (const w of new Set(watch.silent)) record(`O2 ${name}: the scene changed with no frame pending, ${w}`, `walk ${seed}: ${done.join(" → ")}`);
      t.diagnostic(`walk ${seed}: ${done.length} moves, ${watch.idle} frames asked for with no change`);
      if (seed === 0) {
        const pin = IDLE_PIN[name];
        if (pin === undefined) failures.push(`O2 ${name}: no IDLE_PIN entry (the scripted walk asked for ${watch.idle} frames with no change)`);
        else if (watch.idle > pin) failures.push(`O2 ${name}: the scripted walk asked for ${watch.idle} frames with no change, past its pin ${pin} (ADR 0145 D4)`);
        else if (watch.idle < pin) t.diagnostic(`the scripted walk asked for ${watch.idle} idle frames, under its pin ${pin}: lower IDLE_PIN`);
      }
      watch.off();
      // O1 at the walk's end in a worker too, with its own module instances; it runs beside the next walk.
      v.frames.flush();
      const live = drawnBy(v.viewport);
      const final = h.store.get();
      workers.push(freshScene(path(model), path(results), replayOf(final)).then((f) => compare(live, final, f, `walk ${seed} (worker): ${done.join(" → ")}`)));
    }
    await Promise.all(workers);
    ran++;
    timings.push(`${name}: ${(performance.now() - t0).toFixed(0)} ms, ${checks} in-process and ${workers.length} worker O1 checks`);
    const unknown = failures.filter((f) => !isKnown(f));
    assert.deepEqual(unknown, [], unknown.join("\n"));
  });
}

/** O3 over one fixture's scripted moves: every case of a property written by more than one method in one pass. `plant` may add a writer first (the self-test). */
async function o3Cases(model: string, results: string, plant: (v: Viewport) => void = () => {}): Promise<Set<string>> {
  const cases = new Set<string>();
  const h = withThemeTarget(await opened(path(model), path(results)));
  const v = viewportOver(h);
  opens.push({ h, v });
  plant(v.viewport);
  const vp = v.viewport as unknown as { onState(s: State, prev: State | null): void };
  const onState = vp.onState;
  vp.onState = (s, prev) => {
    const writes = new Map<object, Map<string, Set<string>>>();
    const limit = Error.stackTraceLimit;
    Error.stackTraceLimit = 60;
    recording = (target, prop) => {
      const w = writerOf(new Error().stack ?? "");
      if (w === null) return;
      let m = writes.get(target);
      if (!m) writes.set(target, (m = new Map()));
      let ws = m.get(prop);
      if (!ws) m.set(prop, (ws = new Set()));
      ws.add(w);
    };
    try {
      onState.call(v.viewport, s, prev);
    } finally {
      recording = null;
      Error.stackTraceLimit = limit;
    }
    const label = namer(v.viewport);
    for (const [target, props] of writes) {
      for (const [prop, ws] of props) {
        if (ws.size < 2) continue;
        const at = label(target);
        if (at === null) continue; // no longer in the scene: a disposed object
        cases.add(`O3 ${at}.${prop}: ${[...ws].sort().join(" + ")}`);
      }
    }
  };
  for (const e of SETUP) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup");
  for (const m of movePool(h.store.get())) {
    for (const e of m.events) h.store.dispatch(e);
    if (m.wait) await settle(h, v.viewport, m.what);
  }
  return cases;
}

test("O3 one writer: within one sync pass, each object's visible and each buffer's needsUpdate has one writer", async () => {
  const failures: string[] = [];
  for (const [model, results] of FIXTURES) {
    for (const c of await o3Cases(model, results)) {
      if (!observed.has(c)) failures.push(c);
      observed.add(c);
    }
  }
  ran++;
  const unknown = failures.filter((f) => !isKnown(f));
  assert.deepEqual(unknown, [], unknown.join("\n"));
});

test("O3 self-test: a third writer of a known two-writer property is a new case, not a known one", async () => {
  // Planted under onScene's last callee (the registry's sync, ADR 0145 S6): it rewrites the edges' visibility (to the same value) in every pass.
  const plant = (vp: Viewport) => {
    const v = vp as unknown as Record<string, unknown> & { edges: THREE.Object3D | null; syncLayers: (...a: unknown[]) => unknown };
    const orig = v.syncLayers;
    v.syncLayers = function zPlantedWriter(this: typeof v, ...a: unknown[]) {
      if (this.edges) this.edges.visible = this.edges.visible;
      return orig.apply(this, a);
    };
  };
  const known = KNOWN.find((k) => k.case.startsWith("O3 edges.visible:"))!;
  const [model, results] = FIXTURES.find(([, r]) => r === "contour_staged.results.h5")!;
  const cases = [...(await o3Cases(model, results, plant))];
  const third = cases.filter((c) => c.startsWith(`${known.case} + `));
  assert.ok(third.length > 0, `the planted writer joins the known pair: ${cases.join("; ")}`);
  for (const c of third) assert.equal(isKnown(c), false, `${c} must not pass as the known ${known.case}`);
});

test("KNOWN only shrinks: every entry is still observed, and the ledger's length is its pin", (t) => {
  for (const line of timings) t.diagnostic(line);
  assert.equal(KNOWN.length, KNOWN_PIN, `KNOWN has ${KNOWN.length} entries, its pin is ${KNOWN_PIN}: a fixed entry lowers the pin; growing it is a maintainer gate (ADR 0145 D8)`);
  if (ran < FIXTURES.length + 1) return t.skip("the oracle tests did not all run (a name filter?): an entry's staleness is not known");
  const stale = KNOWN.filter((k) => !observed.has(k.case));
  assert.deepEqual(stale.map((k) => k.case), [], "fixed: delete these from KNOWN and lower KNOWN_PIN");
});
