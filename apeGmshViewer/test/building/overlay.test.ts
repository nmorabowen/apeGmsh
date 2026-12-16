// ADR 0143 S4, the building overlay (design brief §3.4): what it draws for
// each view (`overlayGeometry`, closed forms on a small registration) and
// where its labels go (`overlayLayout`, on an exact plan projection, so every
// pixel position is a closed form): bubbles tangent 10 px past a line's end,
// sliding into the free canvas, stepping out and hiding on a collision by
// priority, level tags with their ▽ and signed elevation, the kept set frozen
// through a tween, and the same layout for the same inputs.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { SectionClip } from "../../src/renderer/clip.ts";
import { BuildingOverlay, bubbleReach, OVERLAY, overlayGeometry, overlayLayout, segmentCross, worldPerPx, type OverlayFrame, type OverlayGeometry } from "../../src/renderer/buildingOverlay.ts";
import { buildingState } from "../../src/state/building.ts";
import type { Box } from "../../src/state/clip.ts";
import type { BuildingState, BuildingView, Vec3 } from "../../src/state/types.ts";

const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
const B = buildingState({
  status: "ready",
  version: "1",
  registration: {
    up: "+z",
    tol: 1e-3,
    levels: [{ name: "Base", elevation: 0 }, { name: "L1", elevation: 4 }, { name: "L2", elevation: 7 }, { name: "Roof", elevation: 10 }],
    grids: [
      { name: "A", family: "X", p0: [0, 0], p1: [10, 0] },
      { name: "B", family: "X", p0: [0, 3], p1: [10, 3] },
      { name: "C", family: "X", p0: [0, 6], p1: [10, 6] },
      { name: "1", family: "Y", p0: [2, -1], p1: [2, 7] },
      { name: "2", family: "Y", p0: [8, -1], p1: [8, 7] },
      { name: "S2", family: "S", p0: [1, 1], p1: [1 + 10 * C30, 1 + 10 * S30] },
    ],
  },
}) as Extract<BuildingState, { status: "ready" }>;
const BOX: Box = { lo: [0, 0, 0], hi: [10, 6, 10] };
const view = (p: Partial<BuildingView>): BuildingView => ({ story: null, plan: null, grid: null, depth: null, offset: 0, otherSide: false, ...p });

/** A plan projection: 20 px a metre, the origin at (100, 500), y up the world is up the screen. */
const K = 20, X0 = 100, Y0 = 500;
const plan = (p: Vec3): [number, number] => [X0 + K * p[0], Y0 - K * p[1]];
/** An elevation projection looking along +y: x right, z up. */
const elev = (p: Vec3): [number, number] => [X0 + K * p[0], Y0 - K * p[2]];
const WIDE = { left: 0, top: 0, right: 2000, bottom: 2000 };
const frame = (project: (p: Vec3) => [number, number], free = WIDE, measure: OverlayFrame["measure"] = (t) => 6 * t.length, clipped: OverlayFrame["clipped"] = () => false): OverlayFrame => ({ project, free, size: [2000, 2000], measure, clipped });
const near = (a: readonly number[], b: readonly number[], tol = 1e-9) => a.every((v, i) => Math.abs(v - b[i]!) <= tol);

test("geometry: nothing without a view and with Show grid off; Show grid draws every line at the base and the level rule, cut like the model", () => {
  assert.equal(overlayGeometry(null, false, B, BOX), null);
  const g = overlayGeometry(null, true, B, BOX)!;
  assert.equal(g.exempt, false, "over the full model the section planes cut the overlay like the model");
  assert.deepEqual(g.grids.map((l) => l.name), ["A", "B", "C", "1", "2", "S2"]);
  assert.ok(g.grids.every((l) => l.a[2] === 0 && l.b[2] === 0 && l.ends === "both"), "every line at the lowest level, bubbles at both ends");
  assert.deepEqual(g.grids.filter((l) => l.end).map((l) => l.name), ["A", "C", "1", "2", "S2"], "each family's first and last line");
  assert.equal(g.levels.kind, "rule");
  if (g.levels.kind === "rule") assert.deepEqual(g.levels.levels.map((l) => [l.name, l.end]), [["Base", true], ["L1", false], ["L2", false], ["Roof", true]]);
});

test("geometry: a plan draws every line at the slab's top plane and no level; a story at its floor with its two level traces selected; both exempt", () => {
  const p = overlayGeometry(view({ plan: "L1", depth: 0.75, offset: 0.25 }), false, B, BOX)!;
  assert.equal(p.exempt, true);
  assert.ok(p.grids.every((l) => l.a[2] === 4 + 0.25 + 0.75 && l.b[2] === 5), "at the slab's top, above everything the slab keeps");
  assert.equal(p.levels.kind, "none");
  const s = overlayGeometry(view({ story: 2 }), false, B, BOX)!;
  assert.equal(s.exempt, true, "the band's lower plane sits tol above its floor: the floor's grids are the view's datums, not cut");
  assert.ok(s.grids.every((l) => l.a[2] === 4), "at the band's floor level");
  assert.equal(s.levels.kind, "traces");
  if (s.levels.kind === "traces") assert.deepEqual(s.levels.traces.map((t) => [t.level.name, t.level.selected, t.poly.length]), [["L1", true, 4], ["L2", true, 4]]);
  assert.throws(() => overlayGeometry(view({ plan: "L1" }), false, B, BOX), /a plan with no depth/, "fails closed: a plan with no depth");
  assert.throws(() => overlayGeometry(view({ plan: "L9", depth: 1 }), false, B, BOX), /no level "L9"/);
});

test("geometry: an elevation draws the other families' lines that cross it within both segments, vertical on the slab's near face, top bubbles only, and every level", () => {
  // Grid B (y = 3, x from 0 to 10), depth 0.5, offset 0.2: n = (0, 1); the camera on -n, so the near face is y = 3 + 0.2 - 0.5.
  const e = overlayGeometry(view({ grid: "B", depth: 0.5, offset: 0.2 }), false, B, BOX)!;
  assert.equal(e.exempt, true);
  const y = 3 + 0.2 - 0.5;
  // 1 (x = 2) and 2 (x = 8) cross B; S2 does too, at its own x on the near face: 1 + (y - 1) / tan 30°.
  assert.deepEqual(e.grids.map((l) => l.name), ["1", "2", "S2"]);
  const xs2 = 1 + (y - 1) * (C30 / S30);
  assert.ok(near(e.grids[2]!.a, [xs2, y, 0], 1e-9), `S2 meets the near face at ${e.grids[2]!.a}`);
  assert.ok(e.grids.every((l) => l.ends === "top" && l.a[2] === 0 && l.b[2] === 10 && l.a[1] === y), "vertical, base to roof, on the near face");
  assert.equal(e.levels.kind, "lines");
  if (e.levels.kind === "lines") assert.deepEqual(e.levels.lines.map((l) => [l.level.name, l.a, l.b]), B.registration.levels.map((l) => [l.name, [0, y, l.elevation], [10, y, l.elevation]]));
  // The other side: the near face is the slab's other face.
  const o = overlayGeometry(view({ grid: "B", depth: 0.5, offset: 0.2, otherSide: true }), false, B, BOX)!;
  assert.ok(o.grids.every((l) => Math.abs(l.a[1] - (3 + 0.2 + 0.5)) < 1e-12));
  // A box: only the band's two levels, both selected, and the crossing lines span the band.
  const box = overlayGeometry(view({ story: 2, grid: "B", depth: 0.5 }), false, B, BOX)!;
  assert.ok(box.grids.every((l) => l.a[2] === 4 && l.b[2] === 7));
  if (box.levels.kind === "lines") assert.deepEqual(box.levels.lines.map((l) => [l.level.name, l.level.selected]), [["L1", true], ["L2", true]]);
  // A line that does not reach the elevation's segment is not drawn: C (y = 6) has no crossing with 1 cut short.
  assert.equal(segmentCross([0, 6], [10, 6], [2, -1], [2, 5]), null);
});

test("layout (criterion 1): a bubble is Ø 22, tangent to its line 10 px past each end; a name over 3 characters is a pill of its text + 12", () => {
  const g = overlayGeometry(view({ plan: "L1", depth: 0.5 }), false, B, BOX)!;
  const L = overlayLayout(g, frame(plan), null, null);
  const a0 = L.bubbles.find((b) => b.key === "b:A:0")!, a1 = L.bubbles.find((b) => b.key === "b:A:1")!;
  // A runs from x = 0 to x = 10 at y = 0: px 100 -> 300 at y 500; centres 10 + 11 px past each end.
  assert.deepEqual([a0.c, a0.w, a1.c, a1.w], [[100 - 21, 500], 22, [300 + 21, 500], 22]);
  const one = L.bubbles.find((b) => b.key === "b:1:1")!;
  assert.deepEqual(one.c, [140, 500 - 7 * K - 21], "up the screen past 1's top end");
  // The drawn line runs exactly 10 px past each end (the world extension, at 1/20 m a px).
  const seg = L.grid.find((s) => s[0][1] === 0 && s[1][1] === 0)!;
  assert.ok(near(seg[0], [-10 / K, 0, 4.5]) && near(seg[1], [10 + 10 / K, 0, 4.5]), `A drawn ${JSON.stringify(seg)}`);
  // A pill: its stadium reaches w / 2 along the line, so it is still tangent 10 px past the end.
  const long = buildingState({ status: "ready", version: "1", registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: [{ name: "AA-1", family: "X", p0: [0, 0], p1: [10, 0] }] } }) as Extract<BuildingState, { status: "ready" }>;
  const P = overlayLayout(overlayGeometry(null, true, long, BOX)!, frame(plan), null, null);
  const pill = P.bubbles.find((b) => b.key === "b:AA-1:1")!;
  assert.equal(pill.w, 6 * 4 + 12);
  assert.deepEqual(pill.c, [300 + 10 + pill.w / 2, 500]);
  assert.equal(bubbleReach(18, [0, 1]), 11, "across a pill: its radius");
  assert.ok(Math.abs(bubbleReach(18, [C30, S30]) - (C30 * 7 + Math.sqrt(121 - 49 * S30 * S30))) < 1e-12);
});

test("layout (criteria 5, 6): a bubble outside the free canvas slides inward along its line; past 120 px it is not drawn; a line wholly outside draws none", () => {
  const g = overlayGeometry(view({ plan: "L1", depth: 0.5 }), false, B, BOX)!;
  // The right edge of the free canvas at x = 300: A's right bubble (centre 321) must end up with its right edge <= 300.
  const free = { left: 0, top: 0, right: 300, bottom: 2000 };
  const L = overlayLayout(g, frame(plan, free), null, null);
  const a1 = L.bubbles.find((b) => b.key === "b:A:1")!;
  assert.deepEqual(a1.c, [289, 500], "slid 32 px in, 11 px clear of the free edge (which keeps 8 px from the card)");
  // The slid bubble pulls its line's overshoot back with it: the line now ends at the bubble's tangent point, 22 px short of the overshoot.
  const seg = L.grid.find((s) => s[0][1] === 0 && s[1][1] === 0)!;
  assert.ok(near(seg[1], [10 + (10 - 32) / K, 0, 4.5]), `A's right end ${seg[1]}`);
  // 2 (x = 8 -> px 260) is inside; its bubbles stay where they are.
  assert.ok(L.bubbles.some((b) => b.key === "b:2:1"));
  // Free canvas ending at x = 150: A's right bubble would slide 21 + 150 + 11 px: not drawn; 2's line (px 260) is wholly outside: none.
  const M = overlayLayout(g, frame(plan, { left: 0, top: 0, right: 150, bottom: 2000 }), null, null);
  assert.equal(M.bubbles.some((b) => b.key === "b:A:1"), false);
  assert.deepEqual(M.missing.filter((m) => m.key.startsWith("b:A:1") || m.key.startsWith("b:2:")), [{ key: "b:A:1", why: "slide" }, { key: "b:2:0", why: "outside" }, { key: "b:2:1", why: "outside" }]);
  for (const b of M.bubbles) assert.ok(b.c[0] + b.w / 2 <= 150, `${b.key} reaches past the free edge`);
});

test("layout (§3.4.4): a colliding bubble steps out 26 px along its line with a leader, else it is hidden; family ends are placed first", () => {
  // Two lines of one family 0.5 m (10 px) apart: their left bubbles collide.
  const two = (n: number) =>
    buildingState({
      status: "ready",
      version: "1",
      registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: Array.from({ length: n }, (_, i) => ({ name: `G${i}`, family: "X", p0: [i * 0.5, 0] as [number, number], p1: [i * 0.5, 10] as [number, number] })) },
    }) as Extract<BuildingState, { status: "ready" }>;
  const g = overlayGeometry(null, true, two(3), BOX)!;
  const L = overlayLayout(g, frame(plan), null, null);
  // G0 and G2 are the family's ends, placed first; G2 sits 20 px from G0 (Ø 22 + 2 gap = 24 needed): it steps out 26 px.
  const at = (k: string) => L.bubbles.find((b) => b.key === k);
  assert.deepEqual(at("b:G0:0")!.c, [100, 521]);
  assert.deepEqual(at("b:G2:0")!.c, [120, 521 + 26], "stepped out once along its line");
  assert.deepEqual(at("b:G2:0")!.leader, [[120, 510], [120, 536]], "the leader runs from the old tangent point to the new");
  // G1 (the middle, placed last) collides where it stands and where it would step to: hidden, its line still drawn.
  assert.equal(at("b:G1:0"), undefined);
  assert.ok(L.missing.some((m) => m.key === "b:G1:0" && m.why === "collision"));
  assert.equal(L.grid.length, 3);
  // Hovered wins over the family ends: G1 hovered is placed, and G0 steps out.
  const H = overlayLayout(g, frame(plan), "G1", null);
  assert.deepEqual(H.bubbles.find((b) => b.key === "b:G1:0")!.c, [110, 521]);
  assert.equal(H.bubbles.find((b) => b.key === "b:G1:0")!.hovered, true);
  assert.equal(H.hot.length, 1, "the hovered line is drawn hot");
  // No two drawn bubbles overlap (2 px gap kept).
  for (const M of [L, H]) {
    for (const a of M.bubbles) for (const b of M.bubbles) if (a !== b) assert.ok(Math.abs(a.c[0] - b.c[0]) >= (a.w + b.w) / 2 + 2 || Math.abs(a.c[1] - b.c[1]) >= 24, `${a.key} overlaps ${b.key}`);
  }
});

test("layout (§3.4.3, criterion 3): a level tag's ▽ is 8 × 7 with its point on the line 6 px past its end, the name 4 px after it, the elevation signed with two decimals", () => {
  const g = overlayGeometry(view({ grid: "B", depth: 0.5 }), false, B, BOX)!;
  const L = overlayLayout(g, frame(elev), null, null);
  const roof = L.tags.find((t) => t.name === "Roof")!, base = L.tags.find((t) => t.name === "Base")!;
  // Levels run x = 0 .. 10 (px 100 .. 300), 12 px past each end: the right end at 312.
  assert.deepEqual(roof.at, [312, 500 - 10 * K]);
  assert.deepEqual(roof.glyph, [[314, 293], [322, 293], [318, 300]]);
  assert.equal(roof.nameX, 318 + 4 + 4);
  assert.equal(roof.elevX, roof.nameX + 6 * 4 + 6);
  assert.deepEqual([roof.elevation, base.elevation, L.tags.find((t) => t.name === "L1")!.elevation], ["+10.00", "±0.00", "+4.00"]);
  assert.equal(roof.pill.bottom - roof.pill.top, 18);
  // The crossing lines have top bubbles only.
  assert.ok(L.bubbles.length > 0 && L.bubbles.every((b) => b.key.endsWith(":1")));
});

test("layout (§3.4.4 rules 4, 5; criterion 4): tags that collide are hidden bottom up, base and top kept, ≥ 20 px apart; a column slides together", () => {
  // 30 levels 0.25 m (5 px) apart: the scan keeps every fourth.
  const many = buildingState({
    status: "ready",
    version: "1",
    registration: { up: "+z", tol: 1e-3, levels: Array.from({ length: 30 }, (_, i) => ({ name: i ? `L${i}` : "Base", elevation: i * 0.25 })), grids: [{ name: "A", family: "X", p0: [0, 0], p1: [10, 0] }, { name: "1", family: "Y", p0: [5, -1], p1: [5, 1] }] },
  }) as Extract<BuildingState, { status: "ready" }>;
  const g = overlayGeometry(view({ grid: "A", depth: 0.5 }), false, many, { lo: [0, 0, 0], hi: [10, 1, 8] })!;
  // The free canvas ends at x = 380, which the widest tags overrun: they slide by one amount, so they stay in one column.
  const L = overlayLayout(g, frame(elev, { left: 0, top: 0, right: 380, bottom: 2000 }), null, null);
  const names = L.tags.map((t) => t.name);
  assert.ok(names.includes("Base") && names.includes("L29"), `base and top kept: ${names.join(" ")}`);
  const ys = L.tags.map((t) => t.at[1]).sort((a, b) => a - b);
  for (let i = 1; i < ys.length; i++) assert.ok(ys[i]! - ys[i - 1]! >= 20, `kept tags ${ys[i]! - ys[i - 1]!} px apart`);
  assert.equal(new Set(L.tags.map((t) => t.at[0])).size, 1, "one column");
  assert.ok(L.tags.every((t) => t.pill.right <= 380));
  assert.ok(L.tags.some((t) => t.at[0] < 312), "the column slid in from the lines' right end (312)");
  // A level line whose tag slid ends at the tag.
  const top = L.tags.find((t) => t.name === "L29")!;
  const line = L.level.find((s) => Math.abs(s[0][2] - 29 * 0.25) < 1e-9)!;
  assert.ok(Math.abs(elev(line[1])[0] - top.at[0]) < 1e-9, `the line ends at ${elev(line[1])[0]}, the tag hangs at ${top.at[0]}`);
});

test("layout (rule 6, criterion 9): a frozen kept set holds through a tween; the same inputs give the same layout", () => {
  const g = overlayGeometry(view({ plan: "L1", depth: 0.5 }), false, B, BOX)!;
  const L = overlayLayout(g, frame(plan), null, null);
  assert.deepEqual(overlayLayout(g, frame(plan), null, null), L, "deterministic");
  // Mid-tween the camera moves so far that A's right bubble would slide out of the canvas: frozen, it stays kept and only moves.
  const shifted = (p: Vec3): [number, number] => [plan(p)[0] + 5, plan(p)[1]];
  const free = { left: 0, top: 0, right: 300, bottom: 2000 };
  const F = overlayLayout(g, frame(shifted, free), null, L.kept);
  assert.deepEqual(new Set(F.bubbles.map((b) => b.key)), new Set(L.bubbles.map((b) => b.key)), "the kept set is frozen");
  // A label not in the frozen set stays hidden until the tween lands.
  const partial = new Map([...L.kept].filter(([k]) => k !== "b:A:0"));
  assert.equal(overlayLayout(g, frame(plan), null, partial).bubbles.some((b) => b.key === "b:A:0"), false);
});

test("the dash is held in CSS px: world units a px from the orthographic frustum, or the perspective at the target's depth", () => {
  const o = new THREE.OrthographicCamera(-50, 50, 40, -40, 0.1, 100);
  o.zoom = 2;
  assert.equal(worldPerPx(o, 800, new THREE.Vector3()), 80 / 2 / 800);
  const p = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  p.position.set(0, 0, 10);
  p.updateMatrixWorld();
  assert.ok(Math.abs(worldPerPx(p, 500, new THREE.Vector3(0, 0, 0)) - (2 * 10 * Math.tan(Math.PI / 12)) / 500) < 1e-12);
});

test("D1: without a registration the overlay draws nothing, Show grid or not; with one, Show grid off and no view draws nothing", () => {
  const ov = new BuildingOverlay();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  for (const [b, show] of [[{ status: "absent" } as BuildingState, true], [B, false]] as const) {
    ov.sync(null, show, b, BOX);
    ov.frame(cam, 800, 600, { left: 0, top: 0, right: 800, bottom: 600 }, new THREE.Vector3(), false, new SectionClip());
    assert.equal(ov.shown, false);
    assert.equal(ov.last, null);
    let drawn = 0;
    ov.root.traverse((o) => void (o.visible && (o as THREE.Mesh).isMesh && drawn++));
    assert.equal(drawn, 0, "no line in the scene");
  }
  // Show grid on: the lines in the cut set (the full model is cut like the model), none in the datums' set.
  ov.sync(null, true, B, BOX);
  ov.frame(cam, 800, 600, { left: 0, top: 0, right: 800, bottom: 600 }, new THREE.Vector3(), false, new SectionClip());
  const [cut, datums] = ov.root.children as THREE.Group[];
  assert.equal(cut!.userData["clipExempt"], undefined);
  assert.equal(cut!.userData["clipUserPlanes"], undefined);
  assert.equal(datums!.userData["clipExempt"], undefined, "the datums are cut by the section planes (ruling on #3396)");
  assert.equal(datums!.userData["clipUserPlanes"], true);
  assert.ok(cut!.children.some((c) => c.visible) && !datums!.children.some((c) => c.visible));
  ov.dispose();
});

test("geometry is a pure function of its inputs (no hidden state between views)", () => {
  const a: OverlayGeometry = overlayGeometry(view({ grid: "B", depth: 0.5 }), false, B, BOX)!;
  overlayGeometry(view({ plan: "L1", depth: 0.5 }), false, B, BOX);
  assert.deepEqual(overlayGeometry(view({ grid: "B", depth: 0.5 }), false, B, BOX), a);
  assert.equal(OVERLAY.bubbleR * 2, 22);
});

// ---- review of #3396: rules a mutation survived, each pinned by its own test ----

/** Four lines of one family 1 m apart (x = 0 … 3, y from 0 to 10), and one level. */
const FOUR_LINES = buildingState({
  status: "ready",
  version: "1",
  registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: [0, 1, 2, 3].map((i) => ({ name: `G${i}`, family: "X", p0: [i, 0] as [number, number], p1: [i, 10] as [number, number] })) },
}) as Extract<BuildingState, { status: "ready" }>;

test("§3.4.4 rule 6 (the class): through a tween the kept set holds, though the camera crowds or drops its labels; it is re-made when the tween lands", () => {
  const ov = new BuildingOverlay();
  const clip = new SectionClip();
  const full = { left: 0, top: 0, right: 800, bottom: 600 };
  // Straight down; at zoom 1, 50 px a metre (the lines 50 px apart); at zoom 1/4, 12.5 px. Crowded, the rules place the
  // family's ends G0 and G3, step G1 out, and hide G2 (it collides where it stands and where it would step to).
  const camera = (zoom: number, x: number) => {
    const cam = new THREE.OrthographicCamera(-8, 8, 6, -6, 0.1, 100);
    cam.position.set(x, 5, 50);
    cam.up.set(0, 1, 0);
    cam.lookAt(x, 5, 0);
    cam.zoom = zoom;
    cam.updateMatrixWorld();
    cam.updateProjectionMatrix();
    return cam;
  };
  const shown = () => ov.last!.bubbles.map((b) => `${b.key}${b.leader ? " stepped" : ""}`).sort();
  const all = ["b:G0:0", "b:G0:1", "b:G1:0", "b:G1:1", "b:G2:0", "b:G2:1", "b:G3:0", "b:G3:1"];
  const at = (zoom: number, x: number, moving: boolean) => ov.frame(camera(zoom, x), 800, 600, full, new THREE.Vector3(x, 5, 0), moving, clip);
  ov.sync(null, true, FOUR_LINES, { lo: [0, 0, 0], hi: [3, 10, 0] });
  at(1, 1.5, false);
  assert.deepEqual(shown(), all, "at rest, room for every bubble, none stepped");
  // The tween zooms out: frozen, every kept bubble stays where the set had it (none stepped, none hidden).
  at(0.25, 1.5, true);
  assert.deepEqual(shown(), all, "mid-tween, the kept set holds");
  // It pans the lines off the canvas (nothing can be drawn), then back: the set it froze is still the one it holds.
  at(0.25, 66.5, true);
  assert.deepEqual(shown(), []);
  at(0.25, 1.5, true);
  assert.deepEqual(shown(), all, "a frame that drew nothing did not replace the frozen set");
  // Landed: the rules again.
  at(0.25, 1.5, false);
  assert.deepEqual(shown(), ["b:G0:0", "b:G0:1", "b:G1:0 stepped", "b:G1:1 stepped", "b:G3:0", "b:G3:1"]);
  ov.dispose();
});

test("§3.4.4 rule 4: tags are scanned bottom up, so the kept middle tags are those 20 px up from the base, not down from the top", () => {
  // 30 levels 0.25 m (5 px) apart: base and top placed first, then every fourth from the base up.
  const many = buildingState({
    status: "ready",
    version: "1",
    registration: { up: "+z", tol: 1e-3, levels: Array.from({ length: 30 }, (_, i) => ({ name: i ? `L${i}` : "Base", elevation: i * 0.25 })), grids: [{ name: "A", family: "X", p0: [0, 0], p1: [10, 0] }, { name: "1", family: "Y", p0: [5, -1], p1: [5, 1] }] },
  }) as Extract<BuildingState, { status: "ready" }>;
  const g = overlayGeometry(view({ grid: "A", depth: 0.5 }), false, many, { lo: [0, 0, 0], hi: [10, 1, 8] })!;
  const L = overlayLayout(g, frame(elev), null, null);
  const kept = L.tags.map((t) => t.name).sort((a, b) => (a === "Base" ? -1 : b === "Base" ? 1 : Number(a.slice(1)) - Number(b.slice(1))));
  assert.deepEqual(kept, ["Base", "L4", "L8", "L12", "L16", "L20", "L24", "L29"], "top down would keep L5 … L25");
});

test("§3.4.4: a colliding bubble steps out only where the stepped bubble still fits the free canvas; else it is hidden", () => {
  const two = buildingState({
    status: "ready",
    version: "1",
    registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: [0, 1, 2].map((i) => ({ name: `G${i}`, family: "X", p0: [i * 0.5, 0] as [number, number], p1: [i * 0.5, 10] as [number, number] })) },
  }) as Extract<BuildingState, { status: "ready" }>;
  // G2's lower bubble (120, 521) collides with G0's; stepped out it would stand at (120, 547), its bottom at 558: past the free canvas's 545.
  const free = { left: 0, top: 0, right: 2000, bottom: 545 };
  const L = overlayLayout(overlayGeometry(null, true, two, BOX)!, frame(plan, free), null, null);
  assert.equal(L.bubbles.some((b) => b.key === "b:G2:0"), false);
  assert.ok(L.missing.some((m) => m.key === "b:G2:0" && m.why === "collision"));
  for (const b of L.bubbles) assert.ok(b.c[1] + 11 <= 545, `${b.key} reaches past the free canvas`);
});

test("§3.4.2: a bubble keeps 8 px inside the canvas's own edge, where no card is", () => {
  // A from px 20 to 220 at y 500: tangent, its left bubble's centre would stand at -1; the free canvas is the whole of it.
  const shifted = (p: Vec3): [number, number] => [20 + K * p[0], Y0 - K * p[1]];
  const L = overlayLayout(overlayGeometry(view({ plan: "L1", depth: 0.5 }), false, B, BOX)!, frame(shifted), null, null);
  assert.deepEqual(L.bubbles.find((b) => b.key === "b:A:0")!.c, [8 + 11, 500], "slid in until its left edge is 8 px from the canvas's");
});

test("§3.4.3: the level rule stands on the box's screen-rightmost vertical edge, its 8 px ticks drawn rightward, each tag at a tick's end", () => {
  // An oblique view: screen x = x - y/2 (metres), so the box's corners land at x 0, -3, 10, 7: (10, 0) is rightmost.
  const oblique = (p: Vec3): [number, number] => [X0 + K * (p[0] - 0.5 * p[1]), Y0 - K * (p[2] + 0.3 * p[1])];
  const L = overlayLayout(overlayGeometry(null, true, B, BOX)!, frame(oblique), null, null);
  assert.deepEqual(L.level, [[[10, 0, 0], [10, 0, 10]]]);
  assert.deepEqual(L.ticks, B.registration.levels.map((l) => [oblique([10, 0, l.elevation]), [oblique([10, 0, l.elevation])[0] + 8, oblique([10, 0, l.elevation])[1]]]));
  for (const t of L.tags) assert.deepEqual(t.at, L.ticks[B.registration.levels.findIndex((l) => l.name === t.name)]![1]);
});

test("ruling on #3396 (layout): a level whose tag point is cut away, and a crossing line whose top is, draw no label; their lines still do", () => {
  // Elevation B, the points x > 5 cut away: the levels' right ends (x = 10) and line 2's top (x = 8).
  const g = overlayGeometry(view({ grid: "B", depth: 0.5 }), false, B, BOX)!;
  const L = overlayLayout(g, frame(elev, WIDE, undefined, (p) => p[0] > 5), null, null);
  assert.deepEqual(L.tags, []);
  assert.deepEqual(L.missing.filter((m) => m.why === "clipped").map((m) => m.key).sort(), ["b:2:1", "t:Base", "t:L1", "t:L2", "t:Roof"]);
  assert.ok(L.bubbles.some((b) => b.key === "b:1:1") && L.bubbles.some((b) => b.key === "b:S2:1"), "line 1 (x = 2) and S2 (x ≈ 3.6 on the near face) keep theirs");
  assert.equal(L.level.length, 4, "the level lines are drawn; the planes cut them");
});

test("§3.4.4 (pinned, review of #3396): bubbles 23 px apart collide (Ø 22 + the 2 px gap), 24 px apart do not", () => {
  const pair = (dx: number) =>
    buildingState({
      status: "ready",
      version: "1",
      registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }], grids: [0, dx / K].map((x, i) => ({ name: `G${i}`, family: "X", p0: [x, 0] as [number, number], p1: [x, 10] as [number, number] })) },
    }) as Extract<BuildingState, { status: "ready" }>;
  assert.equal(OVERLAY.labelGap, 2);
  const stepped = (dx: number) => overlayLayout(overlayGeometry(null, true, pair(dx), BOX)!, frame(plan), null, null).bubbles.find((b) => b.key === "b:G1:0")!;
  assert.deepEqual(stepped(23).c, [123, 521 + 26], "1 px short of the gap: G1 steps out");
  assert.deepEqual([stepped(24).c, stepped(24).leader], [[124, 521], null], "the gap kept: G1 stands where it is");
});

test("§3.4.4 rule 1 (pinned, review of #3396): a tag slides at most 120 px to fit; one that needs 121 is not drawn", () => {
  const g = overlayGeometry(view({ grid: "B", depth: 0.5 }), false, B, BOX)!;
  const right = overlayLayout(g, frame(elev), null, null).tags.find((t) => t.name === "Roof")!.pill.right;
  const at = (r: number) => overlayLayout(g, frame(elev, { left: 0, top: 0, right: r, bottom: 2000 }), null, null);
  const why = (r: number) => at(r).missing.find((m) => m.key === "t:Roof")?.why ?? null;
  assert.equal(OVERLAY.slideMax, 120);
  assert.notEqual(why(right - 120), "slide", "120 px: slides in");
  assert.equal(why(right - 121), "slide", "121 px: not drawn");
});

test("the dash (pinned, review of #3396): 12 px on, 4 px off, in world units of the frame's px", () => {
  const ov = new BuildingOverlay();
  const clip = new SectionClip();
  const cam = new THREE.OrthographicCamera(-8, 8, 6, -6, 0.1, 100);
  cam.position.set(5, 3, 50);
  cam.lookAt(5, 3, 0);
  cam.updateMatrixWorld();
  ov.sync(null, true, B, BOX);
  ov.frame(cam, 800, 600, { left: 0, top: 0, right: 800, bottom: 600 }, new THREE.Vector3(5, 3, 0), false, clip);
  const perPx = 12 / 600;
  const dashed: { dashSize: number; gapSize: number }[] = [];
  ov.root.traverse((o) => {
    const m = (o as THREE.Mesh).material as unknown as { dashed?: boolean; dashSize: number; gapSize: number } | undefined;
    if (m?.dashed) dashed.push(m);
  });
  assert.equal(dashed.length, 4, "the grid and hot lines of both sets");
  assert.deepEqual([OVERLAY.dash, OVERLAY.gap], [12, 4]);
  for (const m of dashed) assert.ok(Math.abs(m.dashSize - 12 * perPx) < 1e-12 && Math.abs(m.gapSize - 4 * perPx) < 1e-12, `${m.dashSize} / ${m.gapSize}`);
  ov.dispose();
});

test("maintainer ruling on #3396: an elevation's (and a box's) level lines start 24 px left of the screen-leftmost crossing grid line, not at the drawing's edge", () => {
  // Elevation B: the levels run along the near face, x 0 … 10 (px 100 … 300); the crossing lines stand at x = 2 (1),
  // ≈ 3.6 (S2) and 8 (2). The leftmost is 1, at px 140: every level line starts at px 116, and still ends 12 px past x = 10.
  for (const v of [view({ grid: "B", depth: 0.5 }), view({ story: 1, grid: "B", depth: 0.5 })]) {
    const L = overlayLayout(overlayGeometry(v, false, B, BOX)!, frame(elev), null, null);
    assert.ok(L.level.length >= 2);
    for (const [a, b] of L.level) {
      assert.ok(Math.abs(elev(a)[0] - (140 - OVERLAY.levelPastGrid)) < 1e-9, `${v.story ? "box" : "elevation"}: a level starts at px ${elev(a)[0]}`);
      assert.ok(Math.abs(elev(b)[0] - (300 + OVERLAY.levelOvershoot)) < 1e-9);
    }
  }
  assert.equal(OVERLAY.levelPastGrid, 24);
  // No line crosses: the level keeps its 12 px past its own left end (px 88).
  const lone = buildingState({
    status: "ready",
    version: "1",
    registration: { up: "+z", tol: 1e-3, levels: [{ name: "Base", elevation: 0 }, { name: "L1", elevation: 4 }], grids: [{ name: "A", family: "X", p0: [0, 0], p1: [10, 0] }, { name: "B", family: "X", p0: [0, 3], p1: [10, 3] }] },
  }) as Extract<BuildingState, { status: "ready" }>;
  const N = overlayLayout(overlayGeometry(view({ grid: "B", depth: 0.5 }), false, lone, BOX)!, frame(elev), null, null);
  assert.equal(N.level.length, 2);
  for (const [a] of N.level) assert.ok(Math.abs(elev(a)[0] - (100 - OVERLAY.levelOvershoot)) < 1e-9, `no crossing: starts at px ${elev(a)[0]}`);
});
