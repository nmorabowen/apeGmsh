// ADR 0145 D7, O5: mechanics and metamorphic rules over `SceneInputs`. Unlike O1-O3 (the live scene against a scene
// the same code built fresh) these expectations are independent of the implementation: each is a statement that holds
// of the mechanics or of the rule's own algebra, so a derivation that is consistently wrong (every path scales by s
// squared, a sign that does not invert) still fails.
//
// Mechanics (the expected value is a closed form, not a second run of the code):
//   M1 every drawn node, and every node of the model, is at x + s u, with u the generator's closed form
//      (fixtures/contour_staged.*, scripts/make_viewer_results_fixtures.py `contour_values`);
//   M2 deformation off draws the base, and so does a scale too small to move a float32 (the scale must be > 0:
//      `setDeformScale` refuses 0, so "s = 0" is the toggle and the limit);
//   M3 a segment of zero reference length stays zero-length when deformed (#3138);
//   M4 isolate(G) draws only G's elements, those of G the stage has active; the isolates of the active groups
//      partition what is drawn with nothing isolated;
//   M5 a section plane and its flip partition the model (every node is kept by exactly one, but for those on the
//      plane) and cut one and the same face; a plane that keeps every node is no plane.
// Metamorphic rules (two runs related by a transformation whose effect is known):
//   L1 positions at scale 2s minus the base are 2 (positions at s minus the base);
//   L2 hide all, then show all, is never hidden; flipping a plane twice is leaving it;
//   L3 independent events give the same inputs in any order;
//   L4 an element the step deactivates (and one the stage has not activated) is absent from the drawn set, and no
//      drawn primitive belongs to it.
//
// Each checker is also run on data it must refuse (the "negative controls" at the end): a checker that cannot fail
// would pass whatever the viewer did. The mutation each family was shown red on is in the PR that added this file.
//
// Not covered here (ADR 0145 D7 names it for O5; the slice defers it): "every colour mode colours every drawable
// kind". O6 (test/contract/golden.test.ts) is the Python side's own computation of the same positions.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { StepValues } from "../../src/renderer/contour.ts";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import type { Viewport } from "../../src/renderer/viewport.ts";
import { halfSpacesOf, isClipped } from "../../src/state/clip.ts";
import { deformedPositions } from "../../src/state/kernels/deform.ts";
import type { DeclPath, Event } from "../../src/state/types.ts";
import { closedForm, opened, STAGED, STAGED_RESULTS, STAGES } from "../contour/harness.ts";
import { drawnBy, settle, viewportOver, type Opened } from "./headless.ts";
import { differences } from "./sceneSnapshot.ts";

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));

// ---------------------------------------------------------------------------
// The rig: a real (headless) Viewport over a fixture, and the inputs it derived.

interface Rig {
  h: Opened;
  v: ReturnType<typeof viewportOver>;
  /** the viewport's SceneInputs (private to the class; the contract tests read it whole) */
  x(): SceneInputs;
  /** dispatch, then wait until the viewport has settled (ADR 0145 D7) */
  send(...e: Event[]): Promise<void>;
  /** every element decl, in the store's order */
  elements(): DeclPath[];
  groups(): DeclPath[];
  close(): void;
}

const rigs: Rig[] = [];
after(() => rigs.forEach((r) => r.close()));

async function open(model: string, results: string): Promise<Rig> {
  const h = await opened(model, results);
  const v = viewportOver(h);
  const r: Rig = {
    h,
    v,
    x: () => (v.viewport as unknown as { x: SceneInputs }).x,
    async send(...e) {
      for (const ev of e) h.store.dispatch(ev);
      await settle(h, v.viewport, "the events");
    },
    elements: () => Object.values(h.store.get().decls).filter((d) => d.kind === "element").map((d) => d.path),
    groups: () => Object.values(h.store.get().decls).filter((d) => d.kind === "physical_group").map((d) => d.path),
    close() {
      v.dispose();
      h.effects.dispose();
      h.host.close();
    },
  };
  rigs.push(r);
  return r;
}

const staged = () => open(STAGED, STAGED_RESULTS);

const at = (stage: number, step: number): Event => ({ type: "setPhase", at: { kind: "results", stage, step } });
const scaleOf = (scale: number): Event => ({ type: "setDeformScale", scale });
const deformOn: Event = { type: "setDeform", on: true };

const rowsOf = (r: Rig): { n: number; base: Float64Array; ids: Float64Array } => {
  const info = r.h.store.get().mesh!;
  const ids = r.h.blobs.get(info.nodes!.ids) as Float64Array;
  const base = r.h.blobs.get(info.nodes!.xyz) as Float64Array;
  return { n: ids.length, ids, base };
};

type Xyz = readonly [number, number, number];

/** Where the drawn primitives put each node: every distinct position of every vertex that carries the node. */
function drawnNodes(r: Rig): Map<number, Xyz[]> {
  const info = r.h.store.get().mesh!;
  const p = r.x().positions!;
  const out = new Map<number, Xyz[]>();
  const add = (pos: Float32Array, nodes: Float64Array) => {
    for (let i = 0; i < nodes.length; i++) {
      const q: Xyz = [pos[3 * i]!, pos[3 * i + 1]!, pos[3 * i + 2]!];
      const seen = out.get(nodes[i]!) ?? [];
      if (!seen.some((o) => o[0] === q[0] && o[1] === q[1] && o[2] === q[2])) seen.push(q);
      out.set(nodes[i]!, seen);
    }
  };
  add(p.line, r.h.blobs.get(info.vertexNodes.line) as Float64Array);
  add(p.tri, r.h.blobs.get(info.vertexNodes.tri) as Float64Array);
  add(p.edge, r.h.blobs.get(info.vertexNodes.edge) as Float64Array);
  return out;
}

/** Every drawn array of the positions the viewport drew (the ones every fixture has, by name). */
function arraysOf(x: SceneInputs): [string, Float32Array][] {
  const p = x.positions!;
  return [["line", p.line], ["tri", p.tri], ["edge", p.edge]];
}

// ---------------------------------------------------------------------------
// The checkers. Each takes plain data, so the negative controls below can hand it data it must refuse.

/** M1: `got` (node -> positions drawn) is `base + s u` of the closed form `u(x, y, z)`, for every node with a position. */
function checkMoved(got: ReadonlyMap<number, readonly Xyz[]>, ids: Float64Array, base: Float64Array, scale: number, u: (p: Xyz) => Xyz, what: string, tol = 2e-5): number {
  let checked = 0;
  for (let i = 0; i < ids.length; i++) {
    const seen = got.get(ids[i]!);
    if (!seen) continue;
    const b: Xyz = [base[3 * i]!, base[3 * i + 1]!, base[3 * i + 2]!];
    const d = u(b);
    const want: Xyz = [b[0] + scale * d[0], b[1] + scale * d[1], b[2] + scale * d[2]];
    assert.equal(seen.length, 1, `${what}: node ${ids[i]} is drawn at ${seen.length} places (${JSON.stringify(seen)})`);
    for (let c = 0; c < 3; c++) {
      if (Math.abs(seen[0]![c]! - want[c]!) > tol * (1 + Math.abs(want[c]!))) {
        assert.fail(`${what}: node ${ids[i]} axis ${c} is drawn at ${seen[0]![c]}, x + s u gives ${want[c]} (x ${b[c]}, s ${scale}, u ${d[c]})`);
      }
    }
    checked++;
  }
  return checked;
}

/** L1: `two - base` is `2 (one - base)`, coordinate by coordinate, where `two` was drawn at twice the scale of `one`. Returns the largest displacement seen (the non-vacuity of the comparison). */
function checkLinear(base: Float32Array, one: Float32Array, two: Float32Array, what: string): number {
  assert.equal(one.length, base.length, `${what}: one length`);
  assert.equal(two.length, base.length, `${what}: two length`);
  let big = 0;
  let span = 1;
  for (let i = 0; i < base.length; i++) span = Math.max(span, Math.abs(two[i]!));
  const tol = 1e-6 * span;
  for (let i = 0; i < base.length; i++) {
    const d1 = one[i]! - base[i]!, d2 = two[i]! - base[i]!;
    big = Math.max(big, Math.abs(d2));
    if (Math.abs(d2 - 2 * d1) > 3 * tol) assert.fail(`${what}: coordinate ${i} moved ${d2} at twice the scale, twice the displacement at the scale is ${2 * d1} (base ${base[i]})`);
  }
  return big;
}

/**
 * M3: a segment whose reference ends coincide is zero-length drawn deformed. `d` is the displacement of each vertex (3
 * per vertex, the effects' `disp.line.d`): a segment whose J end has one is a spring the kernel had to hold in place,
 * so the count of those is what makes the comparison able to fail.
 */
function checkZeroLength(base: Float32Array, drawn: Float32Array, d: Float64Array, what: string): { zero: number; pulled: number } {
  assert.equal(drawn.length, base.length, `${what}: lengths`);
  let zero = 0, pulled = 0;
  for (let o = 0; o < base.length; o += 6) {
    if (base[o] === base[o + 3] && base[o + 1] === base[o + 4] && base[o + 2] === base[o + 5]) {
      zero++;
      for (let c = 0; c < 3; c++) assert.equal(drawn[o + 3 + c], drawn[o + c], `${what}: segment ${o / 6} had zero reference length and is ${drawn[o + c]} to ${drawn[o + 3 + c]} on axis ${c} deformed`);
      if (d[o + 3] !== d[o] || d[o + 4] !== d[o + 1] || d[o + 5] !== d[o + 2]) pulled++;
    }
  }
  return { zero, pulled };
}

/** What `x` holds, as a value: the inputs two runs must agree on (the identity of each field is its version, and is not a value). */
function valueOf(x: SceneInputs): unknown {
  const d = x.drawn;
  return {
    drawn: d && { lineMap: [...d.lineMap], triMap: [...d.triMap], edgeMask: d.edgeMask && [...d.edgeMask], elements: [...d.elements].sort() },
    positions: x.positions && { arrays: arraysOf(x).map(([k, a]) => [k, [...a]]), scale: x.positions.scale ?? null },
    planes: x.planes,
    theme: x.theme,
  };
}

/** The elements the primitives drawn belong to, read from the mesh's own per-primitive element index. */
function primitiveElements(r: Rig): Set<DeclPath> {
  const info = r.h.store.get().mesh!;
  const d = r.x().drawn!;
  const out = new Set<DeclPath>();
  const lineEl = r.h.blobs.i32(info.lineElement), triEl = r.h.blobs.i32(info.triElement);
  for (const i of d.lineMap) out.add(info.elements[lineEl[i]!]!);
  for (const i of d.triMap) out.add(info.elements[triEl[i]!]!);
  return out;
}

const nameOf = (g: DeclPath) => g.split("/").at(-1)!;

// ---------------------------------------------------------------------------
// M1: points on nodes at x + s u.

const stagedU = (stage: number, step: number) => (p: Xyz): Xyz => closedForm(p[0], p[2], stage, step, STAGES[stage]!.T);

test("M1: every drawn node is at x + s u of the closed form, at several stages, steps and scales", async () => {
  const r = await staged();
  await r.send(deformOn);
  let nodes = 0;
  for (const [stage, step, scale] of [[0, 0, 1], [0, 2, 40], [1, 1, 7.5], [2, 3, 100], [2, 0, 0.25]] as const) {
    await r.send(scaleOf(scale), at(stage, step));
    const { ids, base } = rowsOf(r);
    nodes += checkMoved(drawnNodes(r), ids, base, scale, stagedU(stage, step), `stage ${stage} step ${step} scale ${scale}`);
  }
  assert.ok(nodes > 5 * 100, `only ${nodes} node placements were checked`);
});

test("M1: every node of the model, interior ones too, is at x + s u (SceneInputs.points.nodes)", async () => {
  const r = await staged();
  await r.send(deformOn, scaleOf(30), at(2, 2));
  const { ids, base } = rowsOf(r);
  const moved = r.x().points!.nodes(ids, base);
  const got = new Map<number, Xyz[]>();
  for (let i = 0; i < ids.length; i++) got.set(ids[i]!, [[moved[3 * i]!, moved[3 * i + 1]!, moved[3 * i + 2]!]]);
  const n = checkMoved(got, ids, base, 30, stagedU(2, 2), "the node table");
  assert.equal(n, ids.length);
  const drawn = drawnNodes(r).size;
  assert.ok(n > drawn, `the table has ${n} nodes, the primitives carry ${drawn}: the interior nodes are what this checks`);
});

// ---------------------------------------------------------------------------
// M2: no deformation draws the base.

test("M2: deformation off draws the base, and a scale too small to move a float32 draws it too", async () => {
  const r = await staged();
  await r.send(at(1, 1));
  const baseArrays = arraysOf(r.x()).map(([k, a]) => [k, Float32Array.from(a)] as const);
  assert.equal(r.x().positions!.key, "base");
  const baseScene = drawnBy(r.v.viewport);

  await r.send(deformOn, scaleOf(50));
  const bent = arraysOf(r.x());
  assert.ok(bent.some(([, a], i) => a.some((v, j) => v !== baseArrays[i]![1][j])), "scale 50 moves something, so the comparison below could tell");
  assert.notEqual(r.x().positions!.key, "base");

  await r.send(scaleOf(1e-12));
  for (const [k, a] of arraysOf(r.x())) {
    const want = baseArrays.find(([n]) => n === k)![1];
    assert.equal(a.length, want.length);
    for (let i = 0; i < a.length; i++) if (Math.abs(a[i]! - want[i]!) > 1e-9) assert.fail(`${k}: coordinate ${i} is ${a[i]} at scale 1e-12, the base has ${want[i]}`);
  }
  const tiny = differences(drawnBy(r.v.viewport), baseScene);
  assert.deepEqual(tiny, [], `scale 1e-12 draws the scene deformation off draws: ${JSON.stringify(tiny)}`);

  await r.send({ type: "setDeform", on: false });
  assert.equal(r.x().positions!.key, "base");
  assert.deepEqual(differences(drawnBy(r.v.viewport), baseScene), [], "deformation off again draws the scene it drew before the toggle");
});

test("M2: the kernel at scale 0 returns the base", () => {
  const base = Float32Array.from([1, 2, 3, 4, 5, 6.5]);
  assert.deepEqual([...deformedPositions(base, Float64Array.from([9, 9, 9, 9, 9, 9]), 0)], [...base]);
});

// ---------------------------------------------------------------------------
// L1: positions are linear in the scale.

const LINEAR: [string, string, number, number][] = [
  // fixture model, results, step to show, the displacement scale pair (s, 2s)
  [STAGED, STAGED_RESULTS, 3, 40],
  [fixture("ladruno_frame3d.h5"), fixture("ladruno_frame3d.ladruno"), -1, 500],
  [fixture("ladruno_shells3d.h5"), fixture("ladruno_shells3d.ladruno"), -1, 1],
];

for (const [model, results, step, s] of LINEAR) {
  test(`L1: positions at 2s minus the base are twice those at s (${model.split(/[\\/]/).at(-1)})`, async () => {
    const r = await open(model, results);
    const stages = r.h.store.get().results!.stages;
    const stage = stages.length - 1;
    const k = step >= 0 ? step : stages[stage]!.time.length - 1;
    await r.send(at(stage, k));
    const base = arraysOf(r.x()).map(([n, a]) => [n, Float32Array.from(a)] as const);
    await r.send(deformOn, scaleOf(s));
    const one = arraysOf(r.x()).map(([n, a]) => [n, Float32Array.from(a)] as const);
    await r.send(scaleOf(2 * s));
    const two = arraysOf(r.x()).map(([n, a]) => [n, Float32Array.from(a)] as const);
    let big = 0;
    for (const [n, b] of base) {
      if (b.length === 0) continue;
      const doubled = two.find(([m]) => m === n)![1];
      big = Math.max(big, checkLinear(b, one.find(([m]) => m === n)![1], doubled, n));
    }
    assert.ok(big > 1e-2, `the largest displacement at 2s is ${big}: the comparison would not tell s from s squared`);
  });
}

// ---------------------------------------------------------------------------
// M3: zero-length stays zero-length.

test("M3: a zero-length spring stays zero-length when deformed (#3138)", async () => {
  const r = await open(fixture("ladruno_springs3d.h5"), fixture("ladruno_springs3d.ladruno"));
  const stages = r.h.store.get().results!.stages;
  await r.send(at(0, stages[0]!.time.length - 1));
  const base = Float32Array.from(r.x().positions!.line);
  await r.send(deformOn, scaleOf(500));
  const { zero, pulled } = checkZeroLength(base, r.x().positions!.line, r.x().positions!.disp!.line.d, "springs3d");
  assert.ok(zero > 0, "the fixture has zero-length segments");
  assert.ok(pulled > 0, "and their two nodes move by different amounts, so a segment moved end by end would be a stub");
});

// ---------------------------------------------------------------------------
// M4: isolate(G) draws G's active elements.

/** The groups the generator's program has active at a stage (scripts/make_viewer_results_fixtures.py `staged_model`): Col from the start; Top activated by `erect`; Prop removed by `unprop`. */
const ACTIVE: Record<number, string[]> = { 0: ["Col", "Prop"], 1: ["Col", "Prop", "Top"], 2: ["Col", "Top"] };

/**
 * The elements of group `g` that carry a primitive, read from the mesh's own unfiltered index (every line and triangle
 * the mesh builder made, before any hidden set or activity): an interior element of a solid carries none and is never
 * drawn, so the members of the group are not the expectation.
 */
function groupPrimitiveElements(r: Rig, g: DeclPath): Set<DeclPath> {
  const info = r.h.store.get().mesh!;
  const decls = r.h.store.get().decls;
  const out = new Set<DeclPath>();
  for (const idx of [r.h.blobs.i32(info.lineElement), r.h.blobs.i32(info.triElement)]) {
    for (const e of idx) {
      const p = info.elements[e]!;
      if (decls[p]!.element!.groups.includes(g)) out.add(p);
    }
  }
  return out;
}

test("M4: isolate(G) draws all of G's elements that carry a primitive when the stage has G active, and nothing otherwise; the isolates partition the drawn set", async () => {
  const r = await staged();
  for (const stage of [0, 1, 2]) {
    await r.send(at(stage, 0), { type: "showAll" });
    const all = new Set(r.x().drawn!.elements);
    const union = new Set<DeclPath>();
    const expectedUnion = new Set<DeclPath>();
    for (const g of r.groups()) {
      const name = nameOf(g);
      const active = ACTIVE[stage]!.includes(name);
      const want = active ? groupPrimitiveElements(r, g) : new Set<DeclPath>();
      if (active) assert.ok(want.size > 0, `stage ${stage}: ${name} carries primitives in the mesh, so the expectation is not vacuous`);
      await r.send({ type: "isolate", decls: [g] });
      const drawn = primitiveElements(r);
      assert.deepEqual([...drawn].sort(), [...want].sort(), `stage ${stage}: isolating ${name} (${active ? "active" : "not active, the program"}) draws these elements, the mesh's index says these`);
      assert.deepEqual([...r.x().drawn!.elements].sort(), [...drawn].sort(), `stage ${stage}: ${name}: drawn.elements is the elements of the drawn primitives`);
      for (const e of drawn) {
        assert.ok(!union.has(e), `stage ${stage}: ${e} is drawn by the isolate of two groups`);
        union.add(e);
      }
      for (const e of want) expectedUnion.add(e);
    }
    assert.deepEqual([...union].sort(), [...expectedUnion].sort(), `stage ${stage}: the isolates draw the active groups' primitive elements`);
    assert.deepEqual([...union].sort(), [...all].sort(), `stage ${stage}: and those are what is drawn with nothing isolated`);
  }
});

// ---------------------------------------------------------------------------
// L2: hide all and show all; a double flip.

test("L2: hide all then show all draws what was drawn when nothing was hidden", async () => {
  const r = await staged();
  await r.send(deformOn, scaleOf(20), at(1, 1));
  const before = valueOf(r.x());
  const scene = drawnBy(r.v.viewport);
  assert.ok((before as { drawn: { triMap: number[] } }).drawn.triMap.length > 0);
  await r.send({ type: "setHidden", hidden: true, decls: r.groups() });
  const none = r.x().drawn!;
  assert.equal(none.triMap.length + none.lineMap.length, 0, "everything hidden draws no primitive");
  assert.equal(none.elements.size, 0, "everything hidden draws no element");
  assert.ok(differences(drawnBy(r.v.viewport), scene).length > 0, "the hidden scene differs from the shown one, so the comparison below could tell");
  await r.send({ type: "showAll" });
  assert.deepEqual(valueOf(r.x()), before, "show all after hide all is never hidden: the inputs");
  assert.deepEqual(differences(drawnBy(r.v.viewport), scene), [], "show all after hide all is never hidden: the scene");
});

test("L2: flipping a section plane twice leaves it as it was", async () => {
  const r = await staged();
  await r.send({ type: "addClipPlane", normal: [1, 0, 0] });
  const id = r.h.store.get().clip.planes.at(-1)!.id;
  await r.send({ type: "setClipOffset", id, offset: 0.5 });
  const before = valueOf(r.x());
  const scene = drawnBy(r.v.viewport);
  const cap = r.v.viewport.caps.drawn.map((c) => [...c.slice.positions]);
  assert.equal(r.v.viewport.capCount, 1);
  await r.send({ type: "setClipFlipped", id, flipped: true });
  assert.notDeepEqual(valueOf(r.x()), before, "one flip changes the planes, so the comparison below could tell");
  await r.send({ type: "setClipFlipped", id, flipped: false });
  assert.deepEqual(valueOf(r.x()), before, "two flips: the inputs");
  assert.deepEqual(differences(drawnBy(r.v.viewport), scene), [], "two flips: the scene");
  assert.deepEqual(r.v.viewport.caps.drawn.map((c) => [...c.slice.positions]), cap, "two flips: the cut face");
});

// ---------------------------------------------------------------------------
// M5: a section plane and its flip.

test("M5: a plane and its flip keep complementary halves of the nodes and cut the same face", async () => {
  const r = await staged();
  await r.send(deformOn, scaleOf(10), at(2, 3));
  await r.send({ type: "addClipPlane", normal: [1, 0, 0] });
  const id = r.h.store.get().clip.planes.at(-1)!.id;
  await r.send({ type: "setClipOffset", id, offset: 0.5 });
  const { ids, base } = rowsOf(r);
  const moved = r.x().points!.nodes(ids, base);
  const keptBy = (): boolean[] => {
    const hs = halfSpacesOf(r.x().planes);
    assert.equal(hs.length, 1, "one plane cuts");
    return Array.from({ length: ids.length }, (_, i) => !isClipped(hs, [moved[3 * i]!, moved[3 * i + 1]!, moved[3 * i + 2]!], 1e-9));
  };
  const a = keptBy();
  const faceA = r.v.viewport.caps.drawn.map((c) => ({ area: c.slice.area, n: c.slice.positions.length }));
  await r.send({ type: "setClipFlipped", id, flipped: true });
  const b = keptBy();
  const faceB = r.v.viewport.caps.drawn.map((c) => ({ area: c.slice.area, n: c.slice.positions.length }));
  let onPlane = 0, onlyA = 0, onlyB = 0;
  for (let i = 0; i < ids.length; i++) {
    if (a[i] && b[i]) onPlane++;
    else if (a[i]) onlyA++;
    else if (b[i]) onlyB++;
    else assert.fail(`node ${ids[i]} at x ${moved[3 * i]} is kept by neither the plane nor its flip`);
  }
  assert.ok(onlyA > 0 && onlyB > 0, `the plane splits the nodes (${onlyA} and ${onlyB})`);
  assert.equal(onlyA + onlyB + onPlane, ids.length);
  assert.ok(onPlane < ids.length / 4, `only the nodes on the plane (within 1e-9) are kept by both (${onPlane})`);
  assert.equal(faceA.length, 1);
  assert.equal(faceB.length, 1, "the flipped plane cuts a face too");
  assert.ok(Math.abs(faceA[0]!.area - faceB[0]!.area) <= 1e-9 * Math.max(1, faceA[0]!.area), `the cut face has area ${faceA[0]!.area} and ${faceB[0]!.area} on the two sides`);
  assert.ok(faceA[0]!.area > 0.1, "the face is a face");
});

/** The planes' offsets this oracle cannot take to the viewport: a plane beyond the model's box (more than about 0.01 of it) makes `PlaneGizmos.place` throw (#3419; once its fix lands, the viewport test above can take -1e9 and this constant goes). */
const KERNEL_ONLY_OFFSET = -1e9;

test("M5: a plane every node survives is no plane, flipped or not (a plane just outside the model, in the viewport)", async () => {
  const r = await staged();
  await r.send(at(1, 1));
  const none = drawnBy(r.v.viewport);
  const noneValue = valueOf(r.x());
  await r.send({ type: "addClipPlane", normal: [1, 0, 0] });
  const id = r.h.store.get().clip.planes.at(-1)!.id;
  await r.send({ type: "setClipOffset", id, offset: -1e-3 });
  const { ids, base } = rowsOf(r);
  const hs = halfSpacesOf(r.x().planes);
  assert.equal(hs.length, 1);
  for (let i = 0; i < ids.length; i++) assert.ok(!isClipped(hs, [base[3 * i]!, base[3 * i + 1]!, base[3 * i + 2]!]), `node ${ids[i]} is clipped by a plane 1e-3 outside the model`);
  assert.equal(r.v.viewport.capCount, 0, "a plane that cuts nothing cuts no face");
  // The plane's own trace is drawn (its gizmo); the model and every overlay are as drawn with no plane.
  assert.deepEqual(differences(drawnBy(r.v.viewport), none, 50).filter((d) => !d.at.includes("gizmo:")), [], "the scene is the scene with no plane");
  // The same plane seen from the other side keeps nothing: every node is clipped.
  await r.send({ type: "setClipFlipped", id, flipped: true });
  const gone = halfSpacesOf(r.x().planes);
  for (let i = 0; i < ids.length; i++) assert.ok(isClipped(gone, [base[3 * i]!, base[3 * i + 1]!, base[3 * i + 2]!]), `node ${ids[i]} survives the flip of a plane outside the model`);
  await r.send({ type: "removeClipPlane", id });
  assert.deepEqual({ ...(valueOf(r.x()) as object), planes: null }, { ...(noneValue as object), planes: null }, "removing the plane gives back the inputs of no plane");
});

test("M5: a plane at infinity keeps every node and its flip keeps none (the planes the store hands the kernel, no viewport)", async () => {
  const h = await opened(STAGED, STAGED_RESULTS);
  try {
    h.store.dispatch({ type: "addClipPlane", normal: [0.6, 0, 0.8] });
    const id = h.store.get().clip.planes.at(-1)!.id;
    h.store.dispatch({ type: "setClipOffset", id, offset: KERNEL_ONLY_OFFSET });
    const info = h.store.get().mesh!;
    const xyz = h.blobs.get(info.nodes!.xyz) as Float64Array;
    const pts = Array.from({ length: xyz.length / 3 }, (_, i) => [xyz[3 * i]!, xyz[3 * i + 1]!, xyz[3 * i + 2]!]);
    assert.ok(pts.every((q) => !isClipped(halfSpacesOf(h.store.get().clip), q)), "no node is clipped");
    h.store.dispatch({ type: "setClipFlipped", id, flipped: true });
    assert.ok(pts.every((q) => isClipped(halfSpacesOf(h.store.get().clip), q)), "every node is clipped by the flip");
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});

// ---------------------------------------------------------------------------
// L3: independent events commute.

test("L3: independent events give the same inputs and scene in any order", async () => {
  const [col, prop] = (await staged()).groups();
  const perms: number[][] = [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 0, 4, 1, 5, 3], [3, 5, 0, 2, 4, 1]];
  let first: { value: unknown; scene: ReturnType<typeof drawnBy>; order: number[] } | null = null;
  for (const order of perms) {
    const r = await staged();
    await r.send(deformOn, at(2, 2));
    const list: Event[] = [
      scaleOf(15),
      { type: "setHidden", hidden: true, decls: [col!] },
      { type: "setTheme", theme: "dark" } as Event,
      { type: "addClipPlane", normal: [0, 1, 0] },
      { type: "setNodeSize", size: 9 } as Event,
      { type: "setHidden", hidden: true, decls: [prop!] },
    ];
    for (const i of order) await r.send(list[i]!);
    // The plane's id is handed out in order, whatever came before it: the offset is set on it afterwards.
    const id = r.h.store.get().clip.planes.at(-1)!.id;
    await r.send({ type: "setClipOffset", id, offset: 0.4 });
    const now = { value: valueOf(r.x()), scene: drawnBy(r.v.viewport), order };
    if (!first) {
      first = now;
      continue;
    }
    assert.deepEqual(now.value, first.value, `events in order ${now.order} and in order ${first.order} give other inputs`);
    assert.deepEqual(differences(now.scene, first.scene), [], `events in order ${now.order} and in order ${first.order} draw other scenes`);
  }
});

// ---------------------------------------------------------------------------
// L4: an element the step (or the stage) leaves out is in no layer's drawn set.

test("L4: elements the step deactivates, and those the stage has not activated, are in no drawn set", async () => {
  const r = await staged();
  const decls = () => r.h.store.get().decls;
  const idsOf = (paths: readonly DeclPath[]) => paths.flatMap((p) => [decls()[p]!.element!.femId!, ...decls()[p]!.element!.metas.map((m) => m.tag)]);
  const col = r.groups().find((g) => nameOf(g) === "Col")!;
  const inCol = r.elements().filter((p) => decls()[p]!.element!.groups.includes(col));
  // The step's own mask, as the file's `ON_ELEMENTS/ACTIVE` would carry it: half of Col's elements off.
  const dead = new Set(idsOf(inCol.filter((_, i) => i % 2 === 0)));
  const every = Float64Array.from(new Set(idsOf(r.elements())));
  r.v.viewport.setStepSource(() => {
    const step = r.h.effects.currentStep() as unknown as StepValues | null;
    return step && { ...step, elementActive: { ids: every, active: Uint8Array.from(every, (id) => (dead.has(id) ? 0 : 1)) } };
  });
  await r.send(at(1, 0), { type: "setNodeSize", size: 7 });
  const x = r.x().drawn!;
  const deadPaths = new Set(inCol.filter((_, i) => i % 2 === 0));
  let off = 0;
  for (const p of r.elements()) {
    const e = decls()[p]!.element!;
    const byStep = dead.has(e.femId!) || e.metas.some((m) => dead.has(m.tag));
    if (!byStep) continue;
    off++;
    assert.ok(!x.elements.has(p), `${p} is deactivated by the step and is in the drawn elements`);
    assert.ok(!x.shown.has(p), `${p} is deactivated by the step and the shown rule shows it`);
  }
  assert.ok(off >= deadPaths.size && off > 0, "the step deactivates some elements");
  for (const p of primitiveElements(r)) assert.ok(!dead.has(decls()[p]!.element!.femId!), `a drawn primitive belongs to ${p}, which the step deactivates`);
  assert.ok(x.elements.size > 0 && x.elements.size < r.x().drawn!.elements.size + off, "and others are still drawn");
  // The stage: Top is not activated at stage 0, Prop is removed at stage 2 (the program).
  r.v.viewport.setStepSource(() => r.h.effects.currentStep());
  for (const [stage, absent] of [[0, "Top"], [2, "Prop"]] as const) {
    await r.send(at(stage, 0), { type: "setNodeSize", size: 6 + stage });
    const group = r.groups().find((g) => nameOf(g) === absent)!;
    for (const p of r.elements().filter((q) => decls()[q]!.element!.groups.includes(group))) {
      assert.ok(!r.x().drawn!.elements.has(p), `stage ${stage}: ${p} of ${absent} is drawn`);
      assert.ok(!r.x().drawn!.shown.has(p), `stage ${stage}: the shown rule shows ${p} of ${absent}`);
    }
    assert.equal(primitiveElements(r).size, r.x().drawn!.elements.size, `stage ${stage}: drawn.elements are the elements of the drawn primitives`);
  }
});

// ---------------------------------------------------------------------------
// The negative controls: each checker refuses the wrong answer it exists to refuse.

test("negative controls: every checker fails on data it must refuse", () => {
  // M1/L1: displacements scaled by s squared (a deform kernel that squares the scale).
  const base = Float32Array.from([0, 0, 0, 1, 1, 1, 2, 0, 3]);
  const d = Float64Array.from([0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3]);
  // The expected motion is restated here, not taken from the kernel the oracle checks.
  const move = (s: number) => Float32Array.from(base, (b, i) => b + s * d[i]!);
  const at = (s: number) => move(s);
  const squared = (s: number) => move(s * s);
  // The largest coordinate at 2s moves by 20 * 0.3 = 6.
  assert.ok(Math.abs(checkLinear(base, at(10), at(20), "linear") - 6) < 1e-5);
  assert.throws(() => checkLinear(base, squared(10), squared(20), "squared"), /twice the displacement/);
  const ids = Float64Array.from([1, 2, 3]);
  const closed = (): Xyz => [0.1, 0.2, 0.3];
  const place = (a: Float32Array) => new Map(Array.from(ids, (id, i) => [id, [[a[3 * i]!, a[3 * i + 1]!, a[3 * i + 2]!] as Xyz]] as const));
  assert.equal(checkMoved(place(at(10)), ids, Float64Array.from(base), 10, closed, "moved"), 3);
  assert.throws(() => checkMoved(place(squared(10)), ids, Float64Array.from(base), 10, closed, "squared"), /x \+ s u gives/);
  // M3: a spring stretched into a stub by moving only its I end.
  const seg = Float32Array.from([1, 1, 1, 1, 1, 1]);
  const u = Float64Array.from([1, 0, 0, 3, 0, 0]);
  assert.deepEqual(checkZeroLength(seg, Float32Array.from([2, 1, 1, 2, 1, 1]), u, "collapsed"), { zero: 1, pulled: 1 });
  assert.throws(() => checkZeroLength(seg, Float32Array.from([2, 1, 1, 4, 1, 1]), u, "stub"), /zero reference length/);
});
