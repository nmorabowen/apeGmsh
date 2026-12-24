// ADR 0143 S3: the building view in the store (state/buildingView.ts, the
// builders in state/clip.ts). The oracles are closed forms on a registration
// built here: three levels at 0, 4 and 7, a family X of two lines 6 apart, a
// family S of two lines at 30 degrees 2 apart, and the design brief's §3.5.4
// table cell by cell (criterion 12).

import assert from "node:assert/strict";
import { test } from "node:test";
import { buildingState } from "../../src/state/building.ts";
import { clipForBuilding, composeView, cutOfView, defaultDepth, buildingReferences, reduceBuildingView, whereLine, type ViewParts } from "../../src/state/buildingView.ts";
import { activeCount, bandCut, boxCut, capHalfSpacesOf, gridPlane, halfSpacesOf, initialClip, isClipped, kernelProblem, levelPlane, MAX_ACTIVE_PLANES, reduceClip, slabCut } from "../../src/state/clip.ts";
import type { BuildingPart, BuildingState, BuildingView, ClipState } from "../../src/state/types.ts";

const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
const B = buildingState({
  status: "ready",
  version: "1",
  registration: {
    up: "+z",
    tol: 1e-3,
    levels: [
      { name: "Base", elevation: 0 },
      { name: "L1", elevation: 4 },
      { name: "L2", elevation: 7 },
    ],
    grids: [
      { name: "A", family: "X", p0: [0, 0], p1: [10, 0] },
      { name: "B", family: "X", p0: [0, 6], p1: [10, 6] },
      // Two lines along (cos 30, sin 30), 2 apart across it.
      { name: "S1", family: "S", p0: [0, 0], p1: [10 * C30, 10 * S30] },
      { name: "S2", family: "S", p0: [-2 * S30, 2 * C30], p1: [-2 * S30 + 10 * C30, 2 * C30 + 10 * S30] },
    ],
  },
});
type Ready = Extract<BuildingState, { status: "ready" }>;
const R = B as Ready;
const DIAG = 20;
const loaded = (): ClipState => clipForBuilding(initialClip, B, false);
const choose = (c: ClipState, part: BuildingPart) => reduceBuildingView(c, { type: "chooseBuildingView", part }, B, DIAG);
const story = (index: number): BuildingPart => ({ kind: "story", index });
const plan = (level: string): BuildingPart => ({ kind: "plan", level });
const grid = (name: string): BuildingPart => ({ kind: "grid", name });

test("builders: a level and a grid line as reference planes, and the band, slab and box cuts (closed form)", () => {
  assert.deepEqual(levelPlane("L2", 7), { id: "level:L2", source: "level", name: "L2", normal: [0, 0, 1], offset: 7 });
  // n = up x (p1 - p0): for a line along +x, n = +y; offset n . p0.
  const a = gridPlane("B", [0, 6, 0], [10, 6, 0]);
  assert.deepEqual([a.id, a.source, a.normal, a.offset], ["grid:B", "grid", [0, 1, 0], 6]);
  const s = gridPlane("S1", [0, 0, 0], [C30, S30, 0]);
  assert.ok(Math.abs(s.normal[0] + S30) < 1e-12 && Math.abs(s.normal[1] - C30) < 1e-12 && s.offset === 0);
  // The band keeps tol above the lower level up to tol above the upper one (§3.2, building.py's free-body rule).
  const band = bandCut("story:2", levelPlane("L1", 4), levelPlane("L2", 7), 1e-3);
  const c: ClipState = { ...initialClip, references: [levelPlane("L1", 4), levelPlane("L2", 7)], cuts: [band] };
  for (const [z, kept] of [[4, false], [4 + 2e-3, true], [7, true], [7 + 0.5e-3, true], [7 + 2e-3, false]] as const) {
    assert.equal(!isClipped(halfSpacesOf(c), [0, 0, z]), kept, `z = ${z}`);
  }
  const slab = slabCut("plan:L1", levelPlane("L1", 4), 0.5, 0.25);
  assert.deepEqual(slab.planes, [{ ref: "level:L1", offset: -0.25, side: 1 }, { ref: "level:L1", offset: 0.75, side: -1 }]);
  const box = boxCut("box:2:B", band, slabCut("elevation:B", a, 1));
  assert.equal(box.kind, "box");
  assert.equal(box.planes.length, 4);
});

test("criterion 12: the §3.5.4 composition table, every cell", () => {
  const v = (story: number | null, plan: string | null, grid: string | null): ViewParts => ({ story, plan, grid });
  const none = null;
  const s1 = v(1, null, null), pL1 = v(null, "L1", null), eA = v(null, null, "A"), box1A = v(1, null, "A");
  const cells: [ViewParts | null, BuildingPart, ViewParts | null][] = [
    // none
    [none, story(1), s1], [none, plan("L1"), pL1], [none, grid("A"), eA],
    // story i: same i none, other story; plan replaces; a line boxes
    [s1, story(1), none], [s1, story(2), v(2, null, null)], [s1, plan("L1"), pL1], [s1, grid("A"), box1A],
    // plan k: a story replaces; same k none, other plan; a line replaces
    [pL1, story(1), s1], [pL1, plan("L1"), none], [pL1, plan("L2"), v(null, "L2", null)], [pL1, grid("A"), eA],
    // elevation g: a story boxes; plan replaces; same g none, other elevation
    [eA, story(1), box1A], [eA, plan("L1"), pL1], [eA, grid("A"), none], [eA, grid("B"), v(null, null, "B")],
    // box i x g: same i elevation g, other box; plan replaces; same g story i, other box
    [box1A, story(1), eA], [box1A, story(2), v(2, null, "A")], [box1A, plan("L1"), pL1], [box1A, grid("A"), s1], [box1A, grid("B"), v(1, null, "B")],
  ];
  for (const [cur, part, want] of cells) assert.deepEqual(composeView(cur, part), want, `${JSON.stringify(cur)} + ${JSON.stringify(part)}`);
  // Through the reducer, the cuts follow: a box is one cut of four planes; a plan, one of two; a story, one of two.
  let c = choose(loaded(), story(1));
  assert.deepEqual(c.cuts.map((k) => [k.id, k.planes.length]), [["story:1", 2]]);
  c = choose(c, grid("A"));
  assert.deepEqual(c.cuts.map((k) => [k.id, k.kind, k.planes.length]), [["box:1:A", "box", 4]]);
  c = choose(c, plan("L2"));
  assert.deepEqual(c.cuts.map((k) => [k.id, k.planes.length]), [["plan:L2", 2]]);
  c = reduceBuildingView(c, { type: "clearBuildingView" }, B, DIAG);
  assert.deepEqual([c.view, c.cuts], [null, []]);
});

test("Amendment 2's default depths: a quarter of the smaller story height, of the nearest parallel spacing, else 1 % of the diagonal", () => {
  const p = (plan: string | null, grid: string | null): ViewParts => ({ story: null, plan, grid });
  assert.equal(defaultDepth(R, p("L1", null), DIAG), 0.25 * 3, "L1: stories of 4 and 3");
  assert.equal(defaultDepth(R, p("Base", null), DIAG), 0.25 * 4, "the base has one story above it");
  assert.equal(defaultDepth(R, p(null, "A"), DIAG), 0.25 * 6);
  assert.ok(Math.abs(defaultDepth(R, p(null, "S2"), DIAG)! - 0.25 * 2) < 1e-12, "the skew family's spacing across its lines");
  const lone = buildingState({ status: "ready", version: "1", registration: { up: "+z", tol: 1e-3, levels: [{ name: "G", elevation: 0 }], grids: [{ name: "Q", family: "F", p0: [0, 0], p1: [1, 0] }] } }) as Ready;
  assert.equal(defaultDepth(lone, p("G", null), DIAG), 0.01 * DIAG);
  assert.equal(defaultDepth(lone, p(null, "Q"), DIAG), 0.01 * DIAG);
  assert.equal(defaultDepth(lone, p(null, "Q"), null), null, "no neighbour and no model: no depth to give");
});

test("refusals at the event: an unknown part, a plan with no depth, the budget; the view shown stays and halfSpacesOf never throws", () => {
  const c0 = choose(loaded(), story(2));
  for (const part of [story(0), story(3), story(1.5), plan("Roof"), grid("Z")]) {
    const c = choose(c0, part);
    assert.equal(c.view, c0.view, `${JSON.stringify(part)} keeps the view`);
    assert.ok(c.notice, `${JSON.stringify(part)} says why`);
    assert.doesNotThrow(() => halfSpacesOf(c));
  }
  // Three section planes and a box (four) pass the six the renderer guarantees.
  let c = loaded();
  for (let i = 0; i < 3; i++) c = reduceClip(c, { type: "addClipPlane", normal: [0, 0, 1] }, [0, 0, 0]);
  const boxed = choose(choose(c, story(1)), grid("A"));
  assert.equal(boxed.view?.grid ?? null, null, "the box is refused");
  assert.match(boxed.notice ?? "", /past the 6/);
  assert.ok(activeCount(boxed) <= MAX_ACTIVE_PLANES);
  // No event the card sends reaches an unstampable kernel.
  assert.equal(kernelProblem(boxed), null);
  assert.throws(() => reduceBuildingView(loaded(), { type: "setBuildingOtherSide", on: "yes" as unknown as boolean }, B, DIAG), RangeError);
  const bad = reduceBuildingView(choose(loaded(), grid("A")), { type: "setBuildingDepth", depth: -1 }, B, DIAG);
  assert.match(bad.notice ?? "", /positive finite/);
  // A model with no registration refuses every choice.
  const none = reduceBuildingView(initialClip, { type: "chooseBuildingView", part: story(1) }, { status: "absent" }, DIAG);
  assert.equal(none.view, null);
  assert.match(none.notice ?? "", /no building registration/);
});

test("criterion 11: one budget, the section planes' header counts a box's four planes beside a user plane (5 / 6)", () => {
  let c = reduceClip(loaded(), { type: "addClipPlane", normal: [1, 0, 0] }, [0, 0, 0]);
  c = choose(choose(c, story(1)), grid("A"));
  assert.equal(activeCount(c), 5);
  assert.equal(`${activeCount(c)} / ${MAX_ACTIVE_PLANES} cutting`, "5 / 6 cutting");
  // A sixth plane fits, a seventh is refused by the section planes' own reducer.
  c = reduceClip(c, { type: "addClipPlane", normal: [0, 1, 0] }, [0, 0, 0]);
  assert.equal(activeCount(c), 6);
  const over = reduceClip(c, { type: "addClipPlane", normal: [0, 0, 1] }, [0, 0, 0]);
  assert.equal(activeCount(over), 6);
  // The caps: only the section planes are capped; the box's four only trim (Amendment 2).
  const { capped, uncapped } = capHalfSpacesOf(c);
  assert.equal(capped.length, 2);
  assert.equal(uncapped.length, 4);
  assert.deepEqual([...capped, ...uncapped], halfSpacesOf(c));
});

test("nudges: depth and offset move the slab; Other side is an elevation's only; a nudge holds while the slab stays", () => {
  let c = choose(loaded(), grid("A"));
  c = reduceBuildingView(c, { type: "setBuildingDepth", depth: 0.5 }, B, DIAG);
  c = reduceBuildingView(c, { type: "setBuildingOffset", offset: 1 }, B, DIAG);
  c = reduceBuildingView(c, { type: "setBuildingOtherSide", on: true }, B, DIAG);
  // The slab about A (y = 0) moved to y = 1, half-thickness 0.5.
  for (const [y, kept] of [[0.4, false], [0.6, true], [1.4, true], [1.6, false]] as const) assert.equal(!isClipped(halfSpacesOf(c), [5, y, 3]), kept, `y = ${y}`);
  // A story added keeps A's slab and its nudge (a box), a story removed too.
  const boxed = choose(c, story(1));
  assert.deepEqual([boxed.view?.depth, boxed.view?.offset, boxed.view?.otherSide], [0.5, 1, true]);
  // Another line is another slab: the default again.
  const other = choose(c, grid("B"));
  assert.deepEqual([other.view?.depth, other.view?.offset, other.view?.otherSide], [1.5, 0, false]);
  assert.match(reduceBuildingView(choose(loaded(), story(1)), { type: "setBuildingOtherSide", on: true }, B, DIAG).notice ?? "", /Only an elevation/);
});

test("a load: references from the registration; a re-read keeps a valid view and the slice itself; another model drops it", () => {
  const c = loaded();
  assert.deepEqual(c.references.map((r) => r.id), ["level:Base", "level:L1", "level:L2", "grid:A", "grid:B", "grid:S1", "grid:S2"]);
  assert.deepEqual(c.references, buildingReferences(R));
  const shown = choose(c, story(2));
  assert.equal(clipForBuilding(shown, B, true), shown, "a re-read of the same registration keeps the slice itself");
  assert.equal(clipForBuilding(shown, B, false).view, null, "another model opens on the full model");
  // A re-read whose registration lost the story clears the view and says so.
  const fewer = buildingState({ status: "ready", version: "1", registration: { ...R.registration, levels: R.registration.levels.slice(0, 2) } });
  const gone = clipForBuilding(shown, fewer, true);
  assert.equal(gone.view, null);
  assert.match(gone.notice ?? "", /cleared/);
  // A model with no registration: no references, and a slice with none is left as it is.
  assert.equal(clipForBuilding(initialClip, { status: "absent" }, false), initialClip);
  // A registration whose planes collide is shown as none (the reader refuses duplicate names; this is the seam's own check).
  const dup = buildingState({ status: "ready", version: "1", registration: { ...R.registration, grids: [R.registration.grids[0]!, R.registration.grids[0]!] } });
  const refused = clipForBuilding(initialClip, dup, false);
  assert.deepEqual(refused.references, []);
  assert.match(refused.notice ?? "", /were not loaded/);
});

test("the where-you-are line and the cut's id name the view", () => {
  const at = (view: BuildingView | null) => whereLine(view, B);
  const v = (story: number | null, plan: string | null, grid: string | null): BuildingView => ({ story, plan, grid, depth: plan || grid ? 1 : null, offset: 0, otherSide: false });
  assert.equal(at(null), "Full model");
  assert.equal(at(v(2, null, null)), "Story 2 · L1 → L2");
  assert.equal(at(v(null, "L1", null)), "Plan L1");
  assert.equal(at(v(null, null, "A")), "Grid A, elevation");
  assert.equal(at(v(2, null, "A")), "Story 2 · Grid A, elevation");
  assert.equal(cutOfView(v(2, null, "A"), R, buildingReferences(R)).id, "box:2:A");
});
