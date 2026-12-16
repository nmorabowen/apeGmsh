// ADR 0143 S3: the Building card's pure parts (panels/building.ts; design
// brief §3.5.2). The ladder lists the levels top first with the base row's
// body inert and the selected story bracketed (criterion 2, 3, 10); the plan
// diagram is 208 x 208 with e1 right and e2 up, as the plan camera shows it
// (criterion 6), thins crowded bubbles and hits the nearer line; the lists
// give a parallel family's offsets and a skew family's angle.

import assert from "node:assert/strict";
import { test } from "node:test";
import { diagramHit, diagramLayout, DIAGRAM_PX, familyFolded, familyGroups, FILTER_ABOVE, ladderRows, signed } from "../../src/panels/building.ts";
import { buildingState } from "../../src/state/building.ts";
import type { BuildingState, BuildingView } from "../../src/state/types.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;
const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
const B = buildingState({
  status: "ready",
  version: "1",
  registration: {
    up: "+z",
    tol: 1e-3,
    levels: [{ name: "Base", elevation: 0 }, { name: "L1", elevation: 4.25 }, { name: "L2", elevation: 8.5 }, { name: "Roof", elevation: 12 }],
    grids: [
      { name: "A", family: "Letters", p0: [0, 0], p1: [40, 0] },
      { name: "B", family: "Letters", p0: [0, 8], p1: [40, 8] },
      { name: "1", family: "Numbers", p0: [0, 0], p1: [0, 8] },
      { name: "2", family: "Numbers", p0: [20, 0], p1: [20, 8] },
      { name: "S1", family: "Skew", p0: [10, 0], p1: [10 + 8 * C30, 8 * S30] },
    ],
  },
}) as Ready;
const view = (p: Partial<BuildingView>): BuildingView => ({ story: null, plan: null, grid: null, depth: null, offset: 0, otherSide: false, ...p });

test("signed elevations and offsets: two decimals, a sign, and ±0.00", () => {
  assert.deepEqual([signed(12), signed(0), signed(-4.25), signed(1e-4)], ["+12.00", "±0.00", "-4.25", "±0.00"]);
});

test("the ladder: Roof on top, the base row inert, a story bracketed by its top (selected) and floor rows, a plan's button on", () => {
  const rows = ladderRows(B, null);
  assert.deepEqual(rows.map((r) => r.level), ["Roof", "L2", "L1", "Base"]);
  assert.deepEqual(rows.map((r) => r.story), [3, 2, 1, null], "the base row's body chooses nothing");
  assert.equal(rows[0]!.elevation, "+12.00");
  assert.equal(rows[3]!.elevation, "±0.00");
  assert.equal(rows[1]!.title, "Story 2: L1 → L2, h = 4.25");
  const s3 = ladderRows(B, view({ story: 3 }));
  assert.deepEqual(s3.map((r) => r.mark), ["story", "floor", null, null], "story 3: Roof selected, L2 its floor");
  const p = ladderRows(B, view({ plan: "L1", depth: 1 }));
  assert.deepEqual(p.map((r) => r.planOn), [false, false, true, false]);
});

test("criterion 6: the diagram is 208 px square with e1 right and e2 up; the model's rectangle is drawn under the lines", () => {
  assert.equal(DIAGRAM_PX, 208);
  const L = diagramLayout(B, { lo: [0, 0, 0], hi: [40, 8, 12] }, null, null);
  const a = L.lines.find((l) => l.name === "A")!, b = L.lines.find((l) => l.name === "B")!;
  assert.ok(a.b[0] > a.a[0] && Math.abs(a.b[1] - a.a[1]) < 1e-9, "A runs left to right, as on the plan camera");
  assert.ok(b.a[1] < a.a[1], "B (y = 8) above A");
  // 40 m across 208 - 2 x 16 px: one scale for both axes.
  assert.ok(Math.abs(a.b[0] - a.a[0] - 176) < 1e-9);
  assert.ok(L.rect && Math.abs(L.rect.w - 176) < 1e-9 && Math.abs(L.rect.h - (176 * 8) / 40) < 1e-9);
  for (const l of L.lines) for (const p of [l.a, l.b]) assert.ok(p[0] >= 0 && p[0] <= 208 && p[1] >= 0 && p[1] <= 208);
  assert.equal(L.lines.find((l) => l.name === "S1")!.caption, "Grid S1 · 30°");
  assert.equal(a.caption, "Grid A", "no angle on the plan axes");
});

test("the diagram's hit test: the nearer line within 6 px, a bubble within 9 px, nothing past them", () => {
  const L = diagramLayout(B, null, null, null);
  const a = L.lines.find((l) => l.name === "A")!;
  // Three quarters along A (x = 30 m), clear of every other line.
  const mid: [number, number] = [a.a[0] + 0.75 * (a.b[0] - a.a[0]), a.a[1]];
  assert.equal(diagramHit(L, [mid[0], mid[1] - 5])?.name, "A");
  assert.equal(diagramHit(L, [mid[0], mid[1] - 7]), null);
  // At the crossing of A and grid 2 (x = 20 m), 5 px off A along 2: the nearer line, 2, never the intersection.
  const x2 = L.lines.find((l) => l.name === "2")!.a[0];
  assert.equal(diagramHit(L, [x2, a.a[1] - 5])?.name, "2");
  const bubbled = L.lines.find((l) => l.bubble)!;
  // 8 px below A's bubble (left of the frame): inside the bubble's 9 px, more than 6 px from every line.
  assert.equal(bubbled.name, "A");
  assert.equal(diagramHit(L, [bubbled.bubble![0], bubbled.bubble![1] + 8])?.name, "A");
  assert.equal(diagramHit(L, [bubbled.bubble![0], bubbled.bubble![1] + 10]), null);
});

test("crowded bubbles thin out, keeping the first, the last, the hovered and the selected", () => {
  const grids = Array.from({ length: 40 }, (_, i) => ({ name: `G${i}`, family: "F", p0: [i * 0.5, 0] as [number, number], p1: [i * 0.5, 10] as [number, number] }));
  const many = buildingState({ status: "ready", version: "1", registration: { up: "+z", tol: 1e-3, levels: [], grids } }) as Ready;
  const L = diagramLayout(many, null, "G7", "G13");
  const kept = L.lines.filter((l) => l.bubble).map((l) => l.name);
  assert.ok(kept.length < 40, `${kept.length} bubbles kept`);
  for (const n of ["G0", "G39", "G7", "G13"]) assert.ok(kept.includes(n), `${n} keeps its bubble`);
});

test("F4: a thinned family's kept bubbles never overlap: a k-th bubble within one diameter of the last (or the hovered, the selected) is dropped", () => {
  for (const [n, step] of [[15, 1], [15, 1.3], [40, 0.5], [12, 0.3]] as const) {
    const grids = Array.from({ length: n }, (_, i) => ({ name: `G${i}`, family: "F", p0: [i * step, 0] as [number, number], p1: [i * step, 10] as [number, number] }));
    const fam = buildingState({ status: "ready", version: "1", registration: { up: "+z", tol: 1e-3, levels: [], grids } }) as Ready;
    for (const [hov, sel] of [[null, null], [`G${n - 3}`, null], [null, "G4"]] as const) {
      const kept = diagramLayout(fam, null, hov, sel).lines.filter((l) => l.bubble);
      assert.ok(kept.length < n, `${n} x ${step}: thinned`);
      for (const want of ["G0", `G${n - 1}`, hov, sel]) if (want) assert.ok(kept.some((l) => l.name === want), `${want} keeps its bubble`);
      // The first, the last, the hovered and the selected may touch each other; no other kept bubble touches anything.
      const must = new Set(["G0", `G${n - 1}`, hov, sel]);
      for (const a of kept) for (const b of kept) {
        if (a === b || (must.has(a.name) && must.has(b.name))) continue;
        const d = Math.hypot(a.bubble![0] - b.bubble![0], a.bubble![1] - b.bubble![1]);
        assert.ok(d >= 2 * 7 - 1e-9, `${n} x ${step} (${hov}, ${sel}): ${a.name} and ${b.name} are ${d.toFixed(1)} px apart`);
      }
    }
  }
});

test("the lists: a parallel family's offsets from its first line, a skew family's angle, the selection, the filter and the folds", () => {
  const g = familyGroups(B, view({ grid: "2", depth: 1 }), "");
  assert.deepEqual(g.map((f) => [f.name, f.count, f.angle]), [["Letters", 2, null], ["Numbers", 2, null], ["Skew", 1, "∠ 30°"]]);
  assert.deepEqual(g[0]!.rows.map((r) => r.detail), ["±0.00", "+8.00"]);
  assert.deepEqual(g[1]!.rows.map((r) => [r.name, r.detail, r.selected]), [["1", "±0.00", false], ["2", "-20.00", true]]);
  assert.deepEqual(familyGroups(B, null, "s1").map((f) => f.count), [0, 0, 1]);
  // Up to FILTER_ABOVE lines every family is open; the user's fold flips it.
  assert.ok(B.registration.grids.length <= FILTER_ABOVE);
  assert.equal(familyFolded(B, null, "Letters", new Set(), 2), false);
  assert.equal(familyFolded(B, null, "Letters", new Set(["Letters"]), 2), true);
  assert.equal(familyFolded(B, null, "Letters", new Set(), 0), true, "a family the filter empties folds");
});
