// The overlay-layer contract: every layer drawn over the mesh obeys the same
// rules, checked here over every registered layer and every fixture, so a new
// layer (or a new state field a layer forgets) fails here instead of in the
// app. The rules need no knowledge of what a layer draws:
//
// C1 registry: every layer class under src/renderer is made by the layer
//    registry (src/renderer/layers/registry.ts, which LAYERS below is derived
//    from), or is in NOT_A_MESH_OVERLAY with the reason it is not one.
// C2 coverage: every registered layer draws on at least one fixture, so no
//    rule below holds vacuously.
// C3 fresh = incremental: after any sequence of moves (test/contract/moves.ts,
//    one generator per store event: the atomic moves, which rewrite the whole
//    hidden list in one dispatch (isolate, a same-size swap), then seeded
//    random walks), a layer draws exactly what a new layer synced once to the
//    last state draws. Any stale cache key (a state field the key leaves out)
//    fails here.
// C4 follows the deformed shape: what a layer places on the model moves
//    with it, linearly in the scale: p(2s) - p(0) = 2 (p(s) - p(0)), and
//    p(s) != p(0) where the displacement is not zero. A layer that does not
//    move linearly names the property it holds instead (`turnsWithChord`,
//    `slicesMovedSolid`): the contract checks the property.
// C5 the mesh's own channels: every position channel the undeformed mesh
//    carries (FullPositions) is moved by deformFull.

import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import type { StepValues } from "../../src/renderer/contour.ts";
import { basePositions, overlayInputs } from "../../src/renderer/deform.ts";
import { LAYER_SPECS, type LayerSpec } from "../../src/renderer/layers/registry.ts";
import { deformFull } from "../../src/renderer/positions.ts";
import { nextSceneInputs, type HeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { capHalfSpacesOf } from "../../src/state/clip.ts";
import { deformView } from "../../src/state/selectors.ts";
import { shownCells, solidTable, subsetOf } from "../../src/renderer/caps.ts";
import { buildNodeCoordsMap } from "../../src/state/kernels/nodeCoords.ts";
import { sliceSolids } from "../../src/state/slice.ts";
import type { BlobStore } from "../../src/state/blobs.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, tick, until, withThemeTarget } from "../contour/harness.ts";
import { BASELINE } from "./baseline.ts";
import { CONTRACTS, type Contract, exemptionDrift, type LayerName, nodalDisplacement, nodeLookup, POSITION_ATTRS } from "./layerContracts.ts";
import { atomic, digest, MOVES, seedFor, walk, type Move } from "./moves.ts";
import { LARGE } from "./largeModel.ts";
import { makeReactionSet } from "../spec/reactions.ts";
import { drew as drewFrom } from "../sceneFeed.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const SRC_RENDERER = fileURLToPath(new URL("../../src/renderer/", import.meta.url));

/** A layer as the contract drives it: synced from the viewport's SceneInputs, as the registry syncs it (no plane held, nothing reported). */
interface Layer {
  readonly root: THREE.Object3D;
  sync(s: State, blobs: BlobStore, x: SceneInputs): boolean;
  dispose(): void;
}

/** A registered layer made and synced through its spec. */
const fromSpec = (spec: LayerSpec): Layer => {
  const l = spec.make();
  return { root: l.root, sync: (s, blobs, x) => drewFrom(l.root, () => spec.sync(l, s, x, { blobs, dragging: false, report: () => {} })), dispose: () => l.dispose() };
};

interface Registered extends Contract {
  make: () => Layer;
  /** the events that turn the layer on: its card's switch, then the contract's own */
  on: Event[];
}

/** C1-C4's layers: the registry's mesh overlays, by registry name, each made through its spec. */
const LAYERS: Record<string, Registered> = Object.fromEntries(
  (Object.entries(LAYER_SPECS) as [LayerName, LayerSpec][]).flatMap(([name, spec]) => {
    const c = CONTRACTS[name];
    if ("notAMeshOverlay" in c) return [];
    const on: Event[] = [...(spec.card ? [{ type: spec.card, on: true } as Event] : []), ...(c.on ?? [])];
    return [[name, { ...c, make: () => fromSpec(spec), on }]];
  }),
);

/** C1: the classes the registry makes. */
const REGISTERED_CLASSES = new Set(
  Object.values(LAYER_SPECS).map((spec) => {
    const l = (spec as LayerSpec).make();
    l.dispose();
    return l.constructor.name;
  }),
);

/** C1: layer classes the registry does not make, and why. May only shrink (`layerExemptions.notMadeByTheRegistry`). */
const NOT_A_MESH_OVERLAY: Record<string, string> = {
  AemLayer: "draws its own rigid blocks from an AEM frame, deformed by the frame's scale (renderer/aem.ts)",
  AemArrowsLayer: "AEM frame glyphs, from the AEM frame",
  ParticleLayer: "MPM particles, from the particle frame",
  SectionClip: "clip planes",
  PlaneGizmos: "clip-plane handles",
  BuildingMarks: "building levels and grids (undeformed reference)",
  BuildingCamera: "camera only",
  ViewportCamera: "camera only",
  ArrowLayer: "base class",
  StepGlyphLayer: "base class",
  ArcGlyphs: "part of StepGlyphLayer",
};

/** The fixtures every layer is checked on: [model, results]. */
const FIXTURES: [string, string][] = [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
  ["ladruno_springs3d.h5", "ladruno_springs3d.ladruno"],
  ["ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno"],
  ["ladruno_quad2d.h5", "ladruno_quad2d.ladruno"],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno"],
  ["ladruno_shells3d.h5", "ladruno_shells3d.ladruno"],
  ["contour_staged.h5", "contour_staged.results.h5"],
  ["office_building.h5", "office_building.ladruno"],
  // Its stage erect draws nodes with no displacement: the fixture that draws the missing-displacement markers.
  ["contour_nodata.h5", "contour_nodata.results.h5"],
];
/** Where a fixture's walks start, when not at its first step: contour_nodata's nodes with no displacement are drawn on stage erect. */
const START: Readonly<Record<string, Event[]>> = {
  "contour_nodata.results.h5": [{ type: "setPhase", at: { kind: "results", stage: 1, step: 0 } }],
};
// contour_staged with reaction forces at its held nodes (test/spec/reactions.ts): the fixture that draws reactions.
const tmp = mkdtempSync(join(tmpdir(), "agv-contract-"));
const reactionSet = await makeReactionSet(join(tmp, "set"));
FIXTURES.push([reactionSet.model, reactionSet.results], ...LARGE);
after(() => rmSync(tmp, { recursive: true, force: true }));
const path = (name: string) => (/[\\/]/.test(name) ? name : fixture(name));

// ---------------------------------------------------------------------------
// What a layer draws, read from its scene graph alone.

type Attr = THREE.BufferAttribute | THREE.InterleavedBufferAttribute;
const isInstanced = (a: Attr): boolean =>
  (a as THREE.InstancedBufferAttribute).isInstancedBufferAttribute === true ||
  ((a as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute === true && (a as THREE.InterleavedBufferAttribute).data instanceof THREE.InstancedInterleavedBuffer);

function values(a: Attr, from: number, to: number): number[] {
  const out: number[] = [];
  for (let i = from; i < to; i++) for (let c = 0; c < a.itemSize; c++) out.push(a.getComponent(i, c));
  return out;
}

/** Every visible drawable's attributes, in the counts it draws; `positions` keeps only the placement attributes. */
function drawn(root: THREE.Object3D, positions = false): Map<string, number[]> {
  const out = new Map<string, number[]>();
  const walk = (o: THREE.Object3D, path: string) => {
    if (!o.visible) return;
    const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (g) {
      const inst = (g as THREE.InstancedBufferGeometry).isInstancedBufferGeometry ? (g as THREE.InstancedBufferGeometry).instanceCount : null;
      for (const [name, a] of Object.entries(g.attributes) as [string, Attr][]) {
        if (positions && !POSITION_ATTRS.has(name)) continue;
        let from = 0, to = a.count;
        if (isInstanced(a)) to = Math.min(a.count, inst ?? a.count);
        else if (inst === null || inst === Infinity) {
          from = Math.min(g.drawRange.start, a.count);
          to = Math.min(a.count, g.drawRange.start + g.drawRange.count);
        } else if (positions) continue; // the per-vertex template of an instanced glyph does not move
        out.set(`${path}:${name}`, values(a, from, to));
      }
    }
    o.children.forEach((c, i) => walk(c, `${path}/${c.name || c.type}#${i}`));
  };
  walk(root, "root");
  return out;
}

function sameDrawing(a: Map<string, number[]>, b: Map<string, number[]>, what: string): void {
  assert.deepEqual([...a.keys()].sort(), [...b.keys()].sort(), `${what}: the same objects are drawn`);
  for (const [k, va] of a) {
    const vb = b.get(k)!;
    assert.equal(va.length, vb.length, `${what}: ${k} draws ${va.length / 1} values, a new layer ${vb.length}`);
    for (let i = 0; i < va.length; i++) {
      const x = va[i]!, y = vb[i]!;
      if (!(Object.is(x, y) || Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(y)))) {
        assert.fail(`${what}: ${k}[${i}] is ${x}, a new layer draws ${y}`);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The app's inputs to a layer, as the viewport hands them over.

type H = Awaited<ReturnType<typeof opened>>;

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

/** A layer synced from SceneInputs, as the viewport syncs it. */
const syncFrom = (l: Layer, s: State, h: H, x: SceneInputs) => l.sync(s, h.blobs, x);

/** The step shown is fully here: its read settled and, while the deformed shape shows, its displacement computed. */
function settled(h: H): boolean {
  const s = h.store.get();
  const at = s.phase.at;
  if (at?.kind !== "results") return true;
  const d = h.effects.currentStep();
  if (!d || d.stage !== at.stage || d.step !== at.step) return false;
  if (s.resultStep?.status === "loading") return false;
  const v = deformView(s);
  if (v.state === "loading" || v.state === "ready" || v.state === "partial") {
    if (h.effects.currentDisplacement()?.key !== v.keys.disp) return false;
    if (v.state === "loading") return false;
  }
  return true;
}

/**
 * Wait until the step shown is fully here (`settled`), judged once the effects have answered what was dispatched. A
 * job reports its request past the store listener that asked for it (src/effects/job.ts: a synchronous run's outcome
 * and an asynchronous one's `loading` both land after an `await`), so the state right after a dispatch does not show
 * the work it started: an element contour pick's join is not in it yet, nor the step read again with the component the
 * join lets it ask for (#3426). Every such report is a microtask, so one macrotask later they have all landed.
 */
async function settle(h: H, what: string): Promise<void> {
  await tick();
  await until(() => settled(h), what);
}

/** One float32 ulp at 1. */
const F32 = 2 ** -23;

/**
 * `slicesMovedSolid`: each cap's vertices at scale `sc` are the cut of the solid table with every node at x + sc u of
 * the displacement the effects hold, computed here (the layer's own deformation is not consulted).
 */
function slicedMovedSolid(h: H, s: State, name: string, at: readonly (readonly [number, Map<string, number[]>])[]): string[] {
  const t = solidTable(s, h.blobs);
  if ("none" in t) return [`${name}: the fixture has no solid cell to cap`];
  // The cells the mesh draws (SceneInputs.drawn.shown, not the layer's own idea of them).
  const sub = subsetOf(t, shownCells(nextSceneInputs(null, s, h.blobs, sourcesOf(h)).drawn!.shown, t));
  const u = nodalDisplacement(h);
  const { capped, uncapped } = capHalfSpacesOf(s.clip);
  const out: string[] = [];
  for (const [sc, drawnAt] of at) {
    const xyz = new Float64Array(t.xyz.length);
    for (let n = 0; n < t.ids.length; n++) {
      const d = u(t.ids[n]!);
      for (let c = 0; c < 3; c++) xyz[3 * n + c] = t.xyz[3 * n + c]! + sc * d[c]!;
    }
    capped.forEach((cut, i) => {
      const want = sliceSolids(sub.solids, xyz, null, cut, [...capped.filter((_, j) => j !== i), ...uncapped]);
      const got = drawnAt.get(`root/section cap#${2 * i}:position`);
      if (!want) {
        if (got && got.length > 0) out.push(`${name}: at s = ${sc} the plane cuts no cell, and a cap is drawn`);
        return;
      }
      if (!got || got.length !== want.positions.length) {
        out.push(`${name}: at s = ${sc} the cap of plane ${i} has ${got?.length ?? 0} coordinates, the cut of the moved solid ${want.positions.length}`);
        return;
      }
      for (let k = 0; k < got.length; k++) {
        if (Math.abs(got[k]! - want.positions[k]!) > F32 * 8 * Math.max(1, Math.abs(want.positions[k]!))) {
          out.push(`${name}: at s = ${sc} cap vertex coordinate ${k} is ${got[k]}, the cut of the solid moved by s u gives ${want.positions[k]}`);
          break;
        }
      }
    });
  }
  return out;
}

// ---------------------------------------------------------------------------

test("C1: every layer class under src/renderer is registered, or named as no mesh overlay", () => {
  const classes = readdirSync(SRC_RENDERER)
    .filter((f) => f.endsWith(".ts"))
    .flatMap((f) => [...readFileSync(SRC_RENDERER + f, "utf8").matchAll(/^(?:export )?(?:abstract )?class (\w+)/gm)].map((m) => m[1]!))
    .filter((c) => /Layer$|Glyphs$|Clip$|Gizmos$|Marks$|Camera$/.test(c));
  const unknown = classes.filter((c) => !REGISTERED_CLASSES.has(c) && !(c in NOT_A_MESH_OVERLAY));
  assert.deepEqual(unknown, [], "a new layer joins the registry (src/renderer/layers/registry.ts, and so every rule here), or says in NOT_A_MESH_OVERLAY why it is not a mesh overlay");
  const both = [...REGISTERED_CLASSES].filter((c) => c in NOT_A_MESH_OVERLAY);
  assert.deepEqual(both, [], "a registered layer is not also named as one the registry does not make");
});

test("the exemptions are the ones scripts/adr0145-baseline.json `layerExemptions` names", () => {
  assert.deepEqual(exemptionDrift(CONTRACTS), []);
  assert.deepEqual(Object.keys(NOT_A_MESH_OVERLAY).sort(), [...BASELINE.layerExemptions.notMadeByTheRegistry].sort(), "delete there the class that went; a new one is a maintainer gate (ADR 0145 D8)");
});

test("self-test: an exemption past the file, one that went and a new kind of one are each named", () => {
  const drift = (over: Record<string, object>) => exemptionDrift({ ...CONTRACTS, ...over }).map((d) => d.split(":").slice(0, 2).join(":"));
  assert.deepEqual(drift({ nodes: { staysUndeformed: "x" } }), ["new staysUndeformed: nodes"]);
  assert.deepEqual(drift({ hinges: { notAMeshOverlay: "x" } }), ["new notAMeshOverlay: hinges"]);
  assert.deepEqual(drift({ gauss: { skipsC4: true } }), ["new skipsC4: gauss"]);
  assert.deepEqual(drift({ caps: {} }), ["gone slicesMovedSolid: caps"]);
  assert.deepEqual(drift({ lineDiagram: { turnsWithChord: { risers: "/LineSegments#1:position" } } }), ["new turnsWithChord: lineDiagram/LineSegments#1", "gone turnsWithChord: lineDiagram/LineSegments#2"]);
});

test("C1: every registered layer's card is a move of the walks (test/contract/moves.ts), never a skip", () => {
  const skipped = Object.entries(LAYER_SPECS)
    .filter(([, spec]) => spec.card !== null && typeof MOVES[spec.card] !== "function")
    .map(([name, spec]) => `${name}: ${spec.card}`);
  assert.deepEqual(skipped, [], "a registered layer's card needs a generator in MOVES, so the walks switch it and set its controls");
});

const drew = new Set<string>();
const opens: H[] = [];
after(() => {
  for (const h of opens) {
    h.effects.dispose();
    h.host.close();
  }
});

/** The seeded walks C3 replays after the atomic moves: [seed, moves]. */
const WALKS: [number, number][] = [[11, 14], [12, 14], [13, 14]];

/** The cards on and the deformed shape on: the state every fixture starts from. */
function turnOn(h: H, name: string): void {
  for (const r of Object.values(LAYERS)) for (const e of r.on) h.store.dispatch(e);
  h.store.dispatch({ type: "setDeform", on: true });
  for (const e of START[name] ?? []) h.store.dispatch(e);
}

/**
 * The thick shell's points: `v0` near a node each, then drawn at each scale: every one still as far from that node, moved
 * by the scale times its displacement, and off it along the normal of the faces there as they are drawn: the mean over
 * the node's faces within 30 degrees of one of them (renderer/shellSlab.ts `cornerNormals`, worked out here again).
 */
function keepsStandOff(h: H, s: State, what: string, v0: readonly number[], drawnAt: readonly (readonly [number, readonly number[]])[]): string[] {
  const at = new Map<number, [number, number, number]>();
  const id = h.blobs.get(s.mesh!.vertexNodes.tri) as ArrayLike<number>, x = h.blobs.f32(s.mesh!.triPositions);
  for (let i = 0; i < id.length; i++) at.set(id[i]!, [x[3 * i]!, x[3 * i + 1]!, x[3 * i + 2]!]);
  const u = nodalDisplacement(h);
  const facesAt = new Map<number, number[]>();
  // The faces drawn at this stage alone: a storey not yet built bends nothing.
  for (const t of nextSceneInputs(null, s, h.blobs, sourcesOf(h)).drawn!.triMap) for (const k of [0, 1, 2]) facesAt.set(id[3 * t + k]!, [...(facesAt.get(id[3 * t + k]!) ?? []), t]);
  const unit = (v: THREE.Vector3) => v.divideScalar(v.length() || 1);
  /** the directions a point of `node` may stand off along, one per face there taken as its own */
  const directions = (node: number, scale: number): THREE.Vector3[] => {
    const moved = (n: number) => new THREE.Vector3(...([0, 1, 2].map((c) => at.get(n)![c]! + scale * u(n)[c]!) as [number, number, number]));
    const normals = facesAt.get(node)!.map((t) => {
      const [a, b, c] = [0, 1, 2].map((k) => moved(id[3 * t + k]!)) as [THREE.Vector3, THREE.Vector3, THREE.Vector3];
      return unit(b.sub(a).cross(c.sub(a)));
    });
    return normals.map((own) => {
      const mean = new THREE.Vector3();
      for (const n of normals) if (Math.abs(n.dot(own)) >= Math.cos(Math.PI / 6)) mean.addScaledVector(n, Math.sign(n.dot(own)));
      return unit(mean);
    });
  };
  const known = new Map<string, THREE.Vector3[]>();
  const list = [...at].filter(([n]) => facesAt.has(n));
  let bad = 0, worst = "";
  for (let i = 0; i + 2 < v0.length; i += 3) {
    let own = list[0]!, d0 = Infinity;
    for (const n of list) {
      const d = Math.hypot(v0[i]! - n[1][0], v0[i + 1]! - n[1][1], v0[i + 2]! - n[1][2]);
      if (d < d0) (own = n), (d0 = d);
    }
    const d = u(own[0]);
    for (const [scale, v] of drawnAt) {
      const off = new THREE.Vector3(...([0, 1, 2].map((c) => v[i + c]! - own[1][c]! - scale * d[c]!) as [number, number, number])), now = off.length();
      const key = `${own[0]}@${scale}`;
      if (!known.has(key)) known.set(key, directions(own[0], scale));
      const turn = Math.min(...known.get(key)!.map((n) => Math.asin(Math.min(1, off.clone().cross(n).length() / (now || 1)))));
      if (turn > 1e-3 && !bad++) worst = `point ${i / 3} stands ${turn} rad off the normal of the faces at node ${own[0]} at scale ${scale}`;
      if (Math.abs(now - d0) > 1e-4 * Math.max(1, d0) && !bad++) worst = `point ${i / 3} is ${d0} from node ${own[0]} undeformed and ${now} at scale ${scale}`;
    }
  }
  return bad ? [`${what}: ${bad} points do not stand off their node as the faces do; ${worst}`] : [];
}

for (const [model, results] of FIXTURES) {
  const name = results.split(/[\\/]/).pop();

  // C3 makes every layer again after each of some 200 moves: hours at 100k cells, so the large model is C4's alone.
  if (!LARGE.some(([m]) => m === model)) test(`${name}: C3 fresh = incremental, for every layer, over the atomic moves and seeded walks`, async (t) => {
    const h = withThemeTarget(await opened(path(model), path(results)));
    opens.push(h);
    turnOn(h, name!);
    const live = Object.fromEntries(Object.entries(LAYERS).map(([n, r]) => [n, r.make()]));
    // The live side derives SceneInputs incrementally, as the viewport does; the fresh side derives it from nothing.
    let x: SceneInputs | null = null;
    const syncAll = () => {
      const s = h.store.get();
      x = nextSceneInputs(x, s, h.blobs, sourcesOf(h));
      for (const l of Object.values(live)) syncFrom(l, s, h, x);
    };
    const failures: string[] = [];
    const ran: string[] = [];
    let changed = 0;
    const t0 = performance.now();
    const state = () => h.store.get();
    const script = function* (): Generator<Move> {
      yield* atomic(state);
      for (const [seed, n] of WALKS) yield* walk(seedFor(seed, name!), n, state);
    };
    for (const m of script()) {
      const before = digest(h.store.get());
      ran.push(m.what);
      for (const e of m.events) {
        h.store.dispatch(e);
        syncAll();
      }
      if (digest(h.store.get()) !== before) changed++;
      await settle(h, m.what);
      syncAll();
      // C3: what each live layer draws now is what a new one draws.
      const s = h.store.get();
      for (const [name, r] of Object.entries(LAYERS)) {
        const fresh = r.make();
        syncFrom(fresh, s, h, nextSceneInputs(null, s, h.blobs, sourcesOf(h)));
        try {
          sameDrawing(drawn(live[name]!.root), drawn(fresh.root), `${name} after "${m.what}"`);
        } catch (e) {
          failures.push((e as Error).message.split("\n")[0]!);
        }
        if (fresh.root.visible) drew.add(name);
        fresh.dispose();
      }
    }
    t.diagnostic(`${ran.length} moves, ${changed} changed the state, ${Math.round(performance.now() - t0)} ms`);
    t.diagnostic(`moves: ${ran.join(" → ")}`);
    // A walk that mostly proposes what is already there tests nothing (a value digest of what the moves target, not identity).
    assert.ok(changed >= 0.7 * ran.length, `only ${changed} of ${ran.length} moves changed the state: a generator proposes the current value`);
    assert.deepEqual(failures, [], failures.join("\n"));
  });

  test(`${name}: C4 follows the deformed shape, for every layer`, async (t) => {
    const h = withThemeTarget(await opened(path(model), path(results)));
    opens.push(h);
    turnOn(h, name!);
    const failures: string[] = [];
    const scale = h.store.get().deform.scale;
    // Every stage: a later one draws what the first does not (elements it activates, cracks).
    for (const [stage, { time }] of h.store.get().results!.stages.entries()) {
      // C4, at the stage's last step (its largest displacement): p(0), p(s), p(2s) of a new layer each.
      h.store.dispatch({ type: "setPhase", at: { kind: "results", stage, step: time.length - 1 } });
      h.store.dispatch({ type: "setDeformScale", scale });
      await settle(h, `the last step of stage ${stage}`);
      const s1 = h.store.get();
      const at = (s: State, deformed: boolean): State => ({ ...s, deform: { ...s.deform, on: deformed } });
      const placed = (r: Registered, s: State) => {
        const l = r.make();
        syncFrom(l, s, h, nextSceneInputs(null, s, h.blobs, sourcesOf(h)));
        const p = drawn(l.root, true);
        l.dispose();
        return p;
      };
      h.store.dispatch({ type: "setDeformScale", scale: 2 * scale });
      await settle(h, "scale 2s");
      const s2 = h.store.get();
      const nodeAt = nodeLookup(h, s1);
      const u = nodalDisplacement(h);
      // Where the overlays take each node to be, by its tag, so coincident nodes cannot answer for each other.
      const ids = h.blobs.get(s2.mesh!.nodes!.ids) as Float64Array, xyz = h.blobs.get(s2.mesh!.nodes!.xyz) as Float64Array;
      const coords = buildNodeCoordsMap(s2, h.blobs, overlayInputs(nextSceneInputs(null, s2, h.blobs, sourcesOf(h)).positions, s2.mesh, h.blobs));
      ids.forEach((id, i) => {
        const p = coords.get(id)!, d = u(id);
        const off = Math.max(...[0, 1, 2].map((c) => Math.abs(p[c]! - xyz[3 * i + c]! - 2 * scale * d[c]!) / Math.max(1, Math.abs(p[c]!), Math.abs(xyz[3 * i + c]!))));
        if (off > F32 * 8 && failures.length < 20) failures.push(`stage ${stage}: the overlays take node ${id} to be at [${p}], not its own x + s u (u = [${d}], s = ${2 * scale})`);
      });
      for (const [name, r] of Object.entries(LAYERS)) {
        if (r.staysUndeformed) continue;
        const p0 = placed(r, at(s1, false)), p1 = placed(r, s1), p2 = placed(r, s2);
        if (p0.size === 0) continue;
        if (r.slicesMovedSolid) {
          failures.push(...slicedMovedSolid(h, s1, name, [[0, p0], [scale, p1], [2 * scale, p2]]));
          t.diagnostic(`C4 ${name}: the cap is the cut of the solid moved by s u, at s = 0, ${scale} and ${2 * scale}`);
          continue;
        }
        let onNodes = 0, wrong = 0;
        const slab = new Map<string, number[]>();
        for (const [k, v0] of p0) {
          const v1 = p1.get(k), v2 = p2.get(k);
          if (!v1 || !v2 || v1.length !== v0.length || v2.length !== v0.length) {
            failures.push(`${name}: ${k} is not drawn the same way deformed (${v0.length} / ${v1?.length} / ${v2?.length} values)`);
            continue;
          }
          // A layer whose offsets turn with the chord: each (base, top) pair keeps its length.
          if (r.turnsWithChord && k.endsWith(r.turnsWithChord.risers)) {
            const len = (v: number[], i: number) => Math.hypot(v[i + 3]! - v[i]!, v[i + 4]! - v[i + 1]!, v[i + 5]! - v[i + 2]!);
            let pairs = 0, bad = 0;
            for (let i = 0; i + 5 < v0.length; i += 6) {
              pairs++;
              const l0 = len(v0, i);
              if (Math.abs(len(v1, i) - l0) > 1e-4 * Math.max(1, l0) || Math.abs(len(v2, i) - l0) > 1e-4 * Math.max(1, l0)) {
                if (bad++ < 3) failures.push(`${name}: ${k} pair ${i / 6} is ${l0} long at 0, ${len(v1, i)} at s and ${len(v2, i)} at 2s: the offset stretches with the scale`);
              }
            }
            t.diagnostic(`C4 ${name}: ${pairs} (base, top) pairs, ${bad} change length`);
            assert.ok(pairs > 0, `${name}: ${k} has no (base, top) pairs, so the property would be vacuous`);
          }
          // The thick shell's faces stand off along its normal, which turns as it bends: held below, on a shape that bends visibly.
          if (k.includes("/shellSlab")) {
            slab.set(k, v0);
            continue;
          }
          // Linear in the scale, to float32 rounding of the point: by its largest coordinate, since a mark laid across a panel
          // (a crack's ribbon) has each coordinate computed from all three. 100k cells over 45 m measured 3.9 units, of the 8 allowed.
          for (let i = 0; i < v0.length && !r.turnsWithChord; i++) {
            const d1 = v1[i]! - v0[i]!, d2 = v2[i]! - v0[i]!;
            const j = i - (i % 3);
            if (Math.abs(d2 - 2 * d1) > F32 * 8 * Math.max(1, ...[j, j + 1, j + 2].flatMap((c) => [Math.abs(v0[c]!), Math.abs(v2[c]!)]))) {
              failures.push(`${name}: ${k}[${i}] moves ${d1} at scale s and ${d2} at 2s, not linearly`);
              break;
            }
          }
          // A point that sits on a node moves by exactly s u of that node (any of coincident nodes).
          for (let i = 0; i + 2 < v0.length; i += 3) {
            const here = nodeAt(v0[i]!, v0[i + 1]!, v0[i + 2]!);
            if (!here.length) continue;
            const moving = r.onMovingNode ? here.filter((id) => u(id).some((x) => x !== 0)) : [];
            const ids = moving.length ? moving : here;
            onNodes++;
            const fits = ids.some((id) => {
              const d = u(id);
              return [0, 1, 2].every((c) => Math.abs(v1[i + c]! - v0[i + c]! - scale * d[c]!) <= F32 * 8 * Math.max(1, Math.abs(v0[i + c]!), Math.abs(v1[i + c]!)));
            });
            if (!fits && wrong++ < 3) {
              const d = u(ids[0]!);
              failures.push(
                `${name}: ${k} point ${i / 3} sits on node ${ids.join("/")} but moves [${[0, 1, 2].map((c) => v1[i + c]! - v0[i + c]!)}], not s u = [${d.map((x) => scale * x)}]`,
              );
            }
          }
        }
        if (slab.size) {
          let largest = 0;
          for (const id of ids) largest = Math.max(largest, Math.hypot(...u(id)));
          // Not further: a flat panel bent past 30 degrees gets a wall at the fold, and the points no longer pair up.
          const far = (0.1 * s1.mesh!.radius) / largest;
          h.store.dispatch({ type: "setDeformScale", scale: far });
          await settle(h, "a scale that bends the shell visibly");
          const p3 = placed(r, h.store.get());
          for (const [k, v0] of slab) failures.push(...keepsStandOff(h, s1, `${name}: ${k}`, v0, [[scale, p1.get(k)!], [2 * scale, p2.get(k)!], [far, p3.get(k)!]]));
          t.diagnostic(`C4 stage ${stage} ${name}: ${slab.size} drawings of the thick shell stand off along its normal, up to scale ${far}`);
          h.store.dispatch({ type: "setDeformScale", scale: 2 * scale });
          await settle(h, "scale 2s again");
        }
        t.diagnostic(`C4 stage ${stage} ${name}: ${onNodes} points on nodes, ${wrong} placed wrong`);
      }
    }
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

// #3426: the smallest walks that tripped C3, on ladruno_quad2d (shrunk from a 218-move walk). An element contour pick
// is answered in two turns: the join of its rows to the mesh lands past the store listener (src/effects/job.ts), and
// only then does the step shown ask for the component, so the step is read again. The comparison must wait for both:
// while that read is out the live layers hold the last step's drawing on purpose (a scrub never flashes), and a new
// layer has no step to draw.
const ELEMENT_PICK: Event[] = [
  { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
  { type: "setColourBy", by: "contour" },
  { type: "setContourField", source: "element", field: "strain", component: "strain/eta22" },
];
const ELEMENT_PICK_CASES: [string, Event[]][] = [
  ["the vectors on", [{ type: "setVectors", on: true }]],
  ["the Gauss points on the deformed shape", [{ type: "setGaussPoints", on: true }, { type: "setDeform", on: true }]],
];
for (const [what, on] of ELEMENT_PICK_CASES) {
  test(`ladruno_quad2d.ladruno: C3 holds once an element contour pick is answered, with ${what} (#3426)`, async () => {
    const h = withThemeTarget(await opened(fixture("ladruno_quad2d.h5"), fixture("ladruno_quad2d.ladruno")));
    opens.push(h);
    const live = Object.fromEntries(Object.entries(LAYERS).map(([n, r]) => [n, r.make()]));
    let x: SceneInputs | null = null;
    const syncAll = () => {
      const s = h.store.get();
      x = nextSceneInputs(x, s, h.blobs, sourcesOf(h));
      for (const l of Object.values(live)) syncFrom(l, s, h, x);
    };
    for (const e of [...on, ...ELEMENT_PICK]) {
      h.store.dispatch(e);
      syncAll();
      await settle(h, e.type);
      syncAll();
    }
    const s = h.store.get();
    // Settled is the pick answered: the step shown was read with the element component picked.
    const element = h.effects.currentStep()?.element;
    const failures: string[] = element === "strain/eta22" ? [] : [`settled with the step shown read for the element component ${element}, not strain/eta22`];
    for (const [name, r] of Object.entries(LAYERS)) {
      const fresh = r.make();
      syncFrom(fresh, s, h, nextSceneInputs(null, s, h.blobs, sourcesOf(h)));
      try {
        sameDrawing(drawn(live[name]!.root), drawn(fresh.root), `${name} after the element pick`);
      } catch (e) {
        failures.push((e as Error).message.split("\n")[0]!);
      }
      fresh.dispose();
      live[name]!.dispose();
    }
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

test("C2: every registered layer draws on at least one fixture", () => {
  const never = Object.keys(LAYERS).filter((n) => !drew.has(n));
  assert.deepEqual(never, [], "a layer no fixture draws is not checked by C3 or C4: add a fixture that draws it");
});

test("C5: deformFull moves every position channel the undeformed mesh carries", async () => {
  for (const [model, results] of FIXTURES) {
    const h = opens.find((x) => x.store.get().artifacts.model?.path === path(model)) ?? withThemeTarget(await opened(path(model), path(results)));
    const s = h.store.get();
    const disp = h.effects.currentDisplacement();
    if (!disp || !s.mesh) continue;
    const base = basePositions(s.mesh, h.blobs);
    const def = deformFull(base, disp, 1, "contract");
    for (const [k, v] of Object.entries(base)) {
      if (!(v instanceof Float32Array) || v.length === 0) continue;
      const d = (def as unknown as Record<string, unknown>)[k];
      assert.ok(d instanceof Float32Array, `${model}: the channel ${k} is in the mesh but deformFull drops it`);
      assert.equal(d.length, v.length, `${model}: ${k}`);
    }
  }
});
