// ADR 0143 S1b (D5): the cut visuals of a user section plane, against closed
// forms (design_apegmshviewer_building_grid.md §3.0, §3.1, §5 S1b).
//
// - the trace: the plane's section of the reference box grown by 1 % of its
//   diagonal (a rectangle, a hexagon, nothing when the plane misses);
// - the pixel contract (§3.1.2): a 48 px arrow and a knob 13 px past its tip
//   wherever the normal lies in the screen, at any zoom, orthographic or
//   perspective; 48·sin θ foreshortened; the face-on glyph below 14 px;
// - the hit areas (6 px shaft, 9 px head, 10 px knob) and the trace looks;
// - the fades (§3.1.3, §3.1.4): a hover's grace of 400 ms, a 120 ms handle
//   fade, the drag fill at alpha 0.07 fading out over 150 ms, no fill at rest;
// - the free-rect anchor (§3.4.4), the §3.0 tokens in both themes, and the
//   cap outline (criterion 9);
// - "edit" is exclusive (criterion 11).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { sliceOutline } from "../../src/renderer/caps.ts";
import {
  CUT_FILL_ALPHA, FILL_FADE_MS, freeRectOf, gizmoGeometry, HANDLE, HANDLE_FADE_MS, HANDLE_GRACE_MS, handleHit, handleLayout,
  PlaneGizmos, tracePolygon, traceLook, type GizmoView,
} from "../../src/renderer/gizmo.ts";
import type { ViewCamera } from "../../src/renderer/navigation.ts";
import type { Box } from "../../src/state/clip.ts";
import { initialState, reduce } from "../../src/state/reduce.ts";
import type { ClipPlane, ClipState } from "../../src/state/types.ts";
import { DARK, DARK_ROLE, LIGHT, LIGHT_ROLE, themeTokens } from "../../src/theme/tokens.ts";

const W = 800, H = 600;
const BOX: Box = { lo: [0, 0, 0], hi: [3, 2, 2] };
const near = (a: number, b: number, tol: number, msg?: string) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ""}: ${a} vs ${b}`);

function planeOf(over: Partial<ClipPlane> = {}): ClipPlane {
  return { id: "plane-1", normal: [0, 0, 1], offset: 1, flipped: false, active: true, gizmo: true, ...over };
}

function clipOf(planes: ClipPlane[], over: Partial<ClipState> = {}): Pick<ClipState, "planes" | "applyCuts" | "showGizmos"> {
  return { planes, applyCuts: true, showGizmos: true, ...over };
}

/** A camera at `eye` looking at `target`, z up (y up when looking along z). */
function camera(kind: "persp" | "ortho", eye: readonly number[], target: readonly number[], zoom = 1): ViewCamera {
  const c = kind === "persp" ? new THREE.PerspectiveCamera(40, W / H, 0.01, 1000) : new THREE.OrthographicCamera(-4, 4, 3, -3, 0.01, 1000);
  if (kind === "ortho") (c as THREE.OrthographicCamera).zoom = zoom;
  const along = Math.abs(eye[0]! - target[0]!) < 1e-12 && Math.abs(eye[1]! - target[1]!) < 1e-12;
  c.up.set(...((along ? [0, 1, 0] : [0, 0, 1]) as [number, number, number]));
  c.position.set(eye[0]!, eye[1]!, eye[2]!);
  c.lookAt(target[0]!, target[1]!, target[2]!);
  c.updateMatrixWorld();
  (c as THREE.PerspectiveCamera).updateProjectionMatrix();
  return c;
}

const view = (cam: ViewCamera): GizmoView => ({ camera: cam, width: W, height: H });
const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!);

// ---- the trace -------------------------------------------------------------------

test("trace: a Z plane cuts the grown box in its rectangle; a diagonal plane in a hexagon; a plane off the box in nothing", () => {
  const g = 0.01 * Math.hypot(3, 2, 2);
  const rect = tracePolygon([0, 0, 1], 1, BOX);
  assert.equal(rect.length, 4);
  const xs = rect.map((p) => p[0]).sort((a, b) => a - b), ys = rect.map((p) => p[1]).sort((a, b) => a - b);
  near(xs[0]!, -g, 1e-12, "x lo"), near(xs[3]!, 3 + g, 1e-12, "x hi"), near(ys[0]!, -g, 1e-12, "y lo"), near(ys[3]!, 2 + g, 1e-12, "y hi");
  for (const p of rect) near(p[2], 1, 1e-12, "on the plane");
  // In order: consecutive corners differ in one coordinate (the rectangle's sides, never its diagonals).
  for (let i = 0; i < 4; i++) {
    const a = rect[i]!, b = rect[(i + 1) % 4]!;
    assert.equal([0, 1].filter((k) => Math.abs(a[k]! - b[k]!) > 1e-9).length, 1, "a side, not a diagonal");
  }
  // The unit cube's x + y + z = 1.5 section is the regular hexagon through its six edge midpoints.
  const cube: Box = { lo: [0, 0, 0], hi: [1, 1, 1] };
  const n = 1 / Math.sqrt(3);
  const hex = tracePolygon([n, n, n], 1.5 * n, cube);
  assert.equal(hex.length, 6, "a hexagon");
  const c = [0.5, 0.5, 0.5];
  const r = hex.map((p) => Math.hypot(p[0] - c[0]!, p[1] - c[1]!, p[2] - c[2]!));
  const gc = 0.01 * Math.sqrt(3);
  for (const x of r) near(x, (1 + 2 * gc) / Math.SQRT2, 1e-9, "regular: every corner at the grown cube's edge-midpoint radius");
  for (let i = 0; i < 6; i++) near(Math.hypot(...[0, 1, 2].map((k) => hex[i]![k]! - hex[(i + 1) % 6]![k]!)), (1 + 2 * gc) / Math.SQRT2, 1e-9, "equal sides, in order");
  assert.deepEqual(tracePolygon([0, 0, 1], 5, BOX), [], "a plane above the box: no trace");
});

// ---- the pixel contract ---------------------------------------------------------------

test("pixel contract: the arrow is 48 px and the knob 61 px from the anchor with the normal in the screen, orthographic and perspective, at any zoom", () => {
  const g = gizmoGeometry(planeOf(), BOX);
  const c = g.centre;
  for (const [kind, eyes] of [["persp", [[c[0], c[1] - 6, c[2]], [c[0], c[1] - 1.5, c[2]], [c[0], c[1] - 24, c[2]]]], ["ortho", [[c[0], c[1] - 6, c[2]]]]] as const) {
    for (const eye of eyes) {
      for (const zoom of kind === "ortho" ? [1, 4, 0.25] : [1]) {
        const l = handleLayout(g, view(camera(kind, eye, c, zoom)));
        const label = `${kind} eye ${eye.map((x) => x.toFixed(1))} zoom ${zoom}`;
        assert.equal(l.faceOn, false, label);
        near(l.length, HANDLE.arrow, 1e-6, `${label}: the arrow`);
        near(dist(l.knobPx, l.anchorPx), HANDLE.arrow + HANDLE.knobPast, 1e-6, `${label}: the knob`);
        near(l.dirPx[1], -1, 1e-9, `${label}: pointing up the screen (the kept side, +z)`);
      }
    }
  }
});

test("pixel contract: tilted by θ from the normal the arrow draws 48·sin θ, and below 14 px it is the face-on glyph (dot toward the eye, else a cross)", () => {
  const g = gizmoGeometry(planeOf(), BOX);
  const c = g.centre;
  for (const deg of [90, 60, 30, 20]) {
    const t = (deg * Math.PI) / 180;
    const l = handleLayout(g, view(camera("ortho", [c[0], c[1] - 6 * Math.sin(t), c[2] + 6 * Math.cos(t)], c)));
    near(l.length, HANDLE.arrow * Math.sin(t), 1e-6, `θ = ${deg}°`);
    assert.equal(l.faceOn, false, `θ = ${deg}°: still an arrow (${l.length.toFixed(1)} px)`);
  }
  // sin θ < 14/48: the glyph.
  const t = Math.asin(13 / 48);
  const steep = handleLayout(g, view(camera("ortho", [c[0], c[1] - 6 * Math.sin(t), c[2] + 6 * Math.cos(t)], c)));
  assert.equal(steep.faceOn, true, "13 px of arrow: the glyph");
  const down = handleLayout(g, view(camera("ortho", [c[0], c[1], c[2] + 6], c)));
  assert.deepEqual([down.faceOn, down.towardEye], [true, true], "the kept side (+z) faces the eye: a dot");
  near(dist(down.knobPx, down.anchorPx), HANDLE.faceOnKnob, 1e-6, "the face-on knob beside the glyph");
  const flipped = handleLayout(gizmoGeometry(planeOf({ flipped: true }), BOX), view(camera("ortho", [c[0], c[1], c[2] + 6], c)));
  assert.deepEqual([flipped.faceOn, flipped.towardEye], [true, false], "the kept side faces away: a cross");
});

test("hit areas: a 6 px shaft, a 9 px head and a 10 px knob; nothing past them", () => {
  const g = gizmoGeometry(planeOf(), BOX);
  const c = g.centre;
  const l = handleLayout(g, view(camera("ortho", [c[0], c[1] - 6, c[2]], c)));
  const [ax, ay] = l.anchorPx;
  // The arrow points up the screen (dirPx = [0, -1]): a point s px along it, x px to its side.
  const p = (s: number, x: number): [number, number] => [ax + x, ay - s];
  assert.equal(handleHit(l, p(20, 6)), "arrow", "6 px off the shaft");
  assert.equal(handleHit(l, p(20, 6.5)), null, "6.5 px off the shaft");
  const centroid = HANDLE.arrow - (2 * HANDLE.head) / 3;
  assert.equal(handleHit(l, p(centroid, 9)), "arrow", "9 px from the head's centroid");
  assert.equal(handleHit(l, p(centroid, 9.5)), null, "9.5 px from it");
  const knob = HANDLE.arrow + HANDLE.knobPast;
  assert.equal(handleHit(l, p(knob + 10, 0)), "knob", "10 px from the knob");
  assert.equal(handleHit(l, p(knob, 10)), "knob");
  assert.equal(handleHit(l, p(knob + 10.5, 0)), null, "10.5 px from the knob");
  // The plane's interior is nobody's: the anchor's surroundings off the shaft (criterion 8).
  assert.equal(handleHit(l, p(0, -30)), null);
});

test("layout: a camera moved since its last render is laid out where it is now, not where it was", () => {
  const g = gizmoGeometry(planeOf(), BOX);
  const c = g.centre;
  const cam = camera("persp", [c[0], c[1] - 6, c[2]], c);
  const fresh = handleLayout(g, view(camera("persp", [c[0] + 2, c[1] - 6, c[2] + 1], c)));
  // Moved as the navigator moves it: position and orientation, no matrix update (the render does that).
  cam.position.set(c[0] + 2, c[1] - 6, c[2] + 1);
  cam.lookAt(c[0], c[1], c[2]);
  const moved = handleLayout(g, view(cam));
  near(dist(moved.anchorPx, fresh.anchorPx), 0, 1e-6, "the anchor");
  near(dist(moved.knobPx, fresh.knobPx), 0, 1e-6, "the knob");
});

// ---- the trace looks and the fades ----------------------------------------------------

test("trace looks: hot while worked on; nothing with Show traces off; dashed while not cutting; else at rest", () => {
  const on = { applyCuts: true, showGizmos: true };
  assert.equal(traceLook({ active: true }, on, false), "rest");
  assert.equal(traceLook({ active: false }, on, false), "idle", "unchecked: dashed");
  assert.equal(traceLook({ active: true }, { ...on, applyCuts: false }, false), "idle", "Apply cuts off: dashed");
  assert.equal(traceLook({ active: true }, { ...on, showGizmos: false }, false), null, "Show traces off: no trace");
  assert.equal(traceLook({ active: false }, { applyCuts: false, showGizmos: false }, true), "hot", "worked on: hot, whatever else");
});

/** The plane's drawn parts, found by type (the fill is the plain mesh, the trace the fat line). */
function partsOf(gizmos: PlaneGizmos) {
  const fill = gizmos.root.children.find((o) => (o as THREE.Mesh).isMesh && !(o as LineSegments2).isLineSegments2) as THREE.Mesh;
  const trace = gizmos.root.children.find((o) => (o as LineSegments2).isLineSegments2) as LineSegments2;
  const handles = gizmos.hud.children[0] as THREE.Group;
  const rim = handles.children[0] as THREE.Mesh;
  return { fill, trace, handles, opacity: () => (rim.material as THREE.MeshBasicMaterial).opacity };
}

test("fades: a hover shows the handles over 120 ms; off them, they stay 400 ms, then fade; edit shows them at once", () => {
  let now = 1000;
  const gizmos = new PlaneGizmos(() => now);
  const p = planeOf({ gizmo: false });
  gizmos.sync(clipOf([p]), BOX);
  const g = gizmoGeometry(p, BOX);
  const v = view(camera("ortho", [g.centre[0], g.centre[1] - 6, g.centre[2] + 4], g.centre));
  const parts = partsOf(gizmos);
  gizmos.frame(v);
  assert.equal(parts.handles.visible, false, "at rest: no handles");
  assert.equal(gizmos.handleCount, 0);
  // Onto the trace: the first side's midpoint.
  const l = handleLayout(g, v);
  const mid: [number, number] = [(l.tracePx[0]![0] + l.tracePx[1]![0]) / 2, (l.tracePx[0]![1] + l.tracePx[1]![1]) / 2];
  assert.equal(gizmos.pointerAt(mid[0] + 5, mid[1], v).changed, true, "5 px from the trace: hovered");
  assert.equal(gizmos.handleCount, 1);
  now += HANDLE_FADE_MS / 2;
  assert.equal(gizmos.frame(v), true, "fading in: another frame wanted");
  near(parts.opacity(), 0.5, 1e-9, "half way in");
  now += HANDLE_FADE_MS;
  gizmos.frame(v);
  near(parts.opacity(), 1, 0, "in");
  // Far from the trace and the handles: the grace.
  gizmos.pointerAt(1, 1, v);
  now += HANDLE_GRACE_MS - 1;
  gizmos.frame(v);
  assert.equal(gizmos.handleCount, 1, "within the grace: still shown");
  near(parts.opacity(), 1, 0);
  now += 2;
  gizmos.frame(v);
  assert.equal(gizmos.handleCount, 0, "after the grace: going");
  now += HANDLE_FADE_MS + 1;
  gizmos.frame(v);
  assert.equal(parts.handles.visible, false, "gone");
  // Edit: at once, no fade.
  gizmos.sync(clipOf([planeOf()]), BOX);
  gizmos.frame(v);
  assert.deepEqual([parts.handles.visible, parts.opacity()], [true, 1], "edit: shown at once");
});

test("fill: none at rest, in edit or on hover; alpha 0.07 once a drag moves, fading out over 150 ms on release; the slider shows it too", () => {
  let now = 0;
  const gizmos = new PlaneGizmos(() => now);
  gizmos.sync(clipOf([planeOf()]), BOX);
  const g = gizmoGeometry(planeOf(), BOX);
  const v = view(camera("persp", [g.centre[0] + 3, g.centre[1] - 6, g.centre[2] + 4], g.centre));
  const { fill, trace } = partsOf(gizmos);
  gizmos.frame(v);
  assert.equal(fill.visible, false, "edit at rest: no fill (criterion 1)");
  assert.equal(trace.visible, true);
  gizmos.setDrag({ id: "plane-1", part: "arrow", moved: false });
  gizmos.frame(v);
  assert.equal(fill.visible, false, "a press within the click slop: no fill");
  gizmos.setDrag({ id: "plane-1", part: "arrow", moved: true });
  gizmos.frame(v);
  assert.equal(fill.visible, true);
  near((fill.material as THREE.MeshBasicMaterial).opacity, CUT_FILL_ALPHA, 0, "alpha 0.07");
  assert.equal(CUT_FILL_ALPHA, 0.07);
  gizmos.setDrag(null);
  now += FILL_FADE_MS / 2;
  gizmos.frame(v);
  near((fill.material as THREE.MeshBasicMaterial).opacity, CUT_FILL_ALPHA / 2, 1e-12, "half way out");
  now += FILL_FADE_MS / 2 + 1;
  gizmos.frame(v);
  assert.equal(fill.visible, false, "out after 150 ms");
  gizmos.setSlide("plane-1");
  gizmos.frame(v);
  near((fill.material as THREE.MeshBasicMaterial).opacity, CUT_FILL_ALPHA, 0, "the panel slider shows the fill as a drag does");
  gizmos.setSlide(null);
  assert.ok(gizmos.root.children.every((o) => !(o as THREE.Mesh).isMesh || o.raycast !== THREE.Mesh.prototype.raycast), "no part answers a raycast");
});

test("hud: a hidden root (the geometry phase) draws no handle, as it draws no trace", () => {
  const gizmos = new PlaneGizmos(() => 0);
  gizmos.sync(clipOf([planeOf()]), BOX);
  const g = gizmoGeometry(planeOf(), BOX);
  gizmos.frame(view(camera("ortho", [g.centre[0], g.centre[1] - 6, g.centre[2] + 4], g.centre)));
  let renders = 0;
  const renderer = { autoClear: true, clearDepth: () => {}, render: () => void renders++ };
  gizmos.root.visible = false;
  gizmos.renderHud(renderer);
  assert.equal(renders, 0, "hidden: no handle pass");
  gizmos.root.visible = true;
  gizmos.renderHud(renderer);
  assert.equal(renders, 1, "shown: the plane in edit draws its handles");
  assert.equal(renderer.autoClear, true, "and the renderer's autoClear is given back");
});

// ---- the free canvas ----------------------------------------------------------------

test("free rect: each obstacle trims its cheapest side with 8 px clearance; an anchor under chrome moves onto the plane under the free centre", () => {
  const free = freeRectOf(1600, 1000, [
    { left: 16, top: 16, right: 900, bottom: 50 }, // the header: the top
    { left: 1100, top: 16, right: 1580, bottom: 450 }, // the right rail: the right side
  ]);
  assert.deepEqual(free, { left: 0, top: 58, right: 1092, bottom: 1000 });
  assert.deepEqual(freeRectOf(100, 100, [{ left: 0, top: 0, right: 100, bottom: 100 }]), { left: 0, top: 0, right: 100, bottom: 100 }, "chrome over everything: the whole canvas");
  // A plane whose box centre lands at the canvas centre; a free rect on the left half moves the anchor there.
  const p = planeOf();
  const g = gizmoGeometry(p, BOX);
  const v = view(camera("ortho", [g.centre[0], g.centre[1] - 6, g.centre[2] + 6], g.centre));
  const at = handleLayout(g, v);
  near(at.anchorPx[0], W / 2, 1e-6), near(at.anchorPx[1], H / 2, 1e-6);
  // 100 px per unit (an 8-unit frustum over 800 px): the grown trace spans x = 250 - 100 g .. 550 + 100 g on screen.
  const grow = 0.01 * Math.hypot(3, 2, 2);
  const band = { left: 300, top: 0, right: 380, bottom: H };
  const moved = handleLayout(g, v, band);
  near(moved.anchor[2], p.offset, 1e-9, "still on the plane");
  near(moved.anchorPx[0], 340, 1e-6, "under the free canvas's centre");
  near(moved.anchorPx[1], H / 2, 1e-6);
  const left = { left: 0, top: 0, right: 200, bottom: H };
  const clamped = handleLayout(g, v, left);
  near(clamped.anchor[2], p.offset, 1e-9, "on the plane");
  near(clamped.anchorPx[0], 250 - 100 * grow, 1e-6, "the free centre is off the trace: clamped onto its edge");
  assert.deepEqual(handleLayout(g, v, { left: 0, top: 0, right: W, bottom: H }).anchor, g.centre, "an anchor already free stays");
});

// ---- the tokens --------------------------------------------------------------------

test("tokens: the §3.0 cut table in both themes, light colours its own", () => {
  for (const [mode, t, role, rim] of [["dark", DARK, DARK_ROLE, DARK.edge], ["light", LIGHT, LIGHT_ROLE, LIGHT.bg1]] as const) {
    const k = themeTokens(mode);
    assert.equal(k, t);
    assert.deepEqual(
      [k.cutTrace, k.cutTraceHot, k.cutTraceIdle, k.cutFill, k.handle, k.handleRim, k.handleHot, k.capFill, k.capEdge],
      [t.muted, t.text, t.dropBorder, t.text, t.text, rim, t.selection, role.concrete, t.edge],
      mode,
    );
  }
  assert.notEqual(LIGHT.handle, DARK.handle, "light handles are not the dark ones");
  assert.notEqual(LIGHT.capFill, DARK.capFill);
  // Criterion 10: the gizmo and the caps read their colours from the tokens, never a theme constant.
  for (const f of ["src/renderer/gizmo.ts", "src/renderer/caps.ts"]) {
    const src = readFileSync(new URL(`../../${f}`, import.meta.url), "utf8");
    assert.doesNotMatch(src, /\b(DARK|LIGHT)(_[A-Z]+)?\b/, `${f} names no theme constant`);
  }
});

// ---- the cap outline ------------------------------------------------------------------

test("cap outline: two cells' sections side by side outline their union, never the shared side or a fan diagonal", () => {
  // Two unit squares at z = 1 sharing x = 1, each a two-triangle fan; the shared side's ends computed apart (1 + 1e-12).
  const sq = (x0: number, e: number) => [
    x0, 0, 1, x0 + 1 + e, 0, 1, x0 + 1 + e, 1, 1,
    x0, 0, 1, x0 + 1 + e, 1, 1, x0, 1, 1,
  ];
  const out = sliceOutline(Float64Array.from([...sq(0, 1e-12), ...sq(1, 0)]), 2);
  assert.equal(out.length / 6, 6, "six boundary edges");
  let perimeter = 0;
  for (let i = 0; i < out.length; i += 6) perimeter += Math.hypot(out[i + 3]! - out[i]!, out[i + 4]! - out[i + 1]!, out[i + 5]! - out[i + 2]!);
  near(perimeter, 6, 1e-6, "the 2 x 1 union's perimeter");
  for (let i = 0; i < out.length; i += 6) assert.ok(!(Math.abs(out[i]! - 1) < 1e-6 && Math.abs(out[i + 3]! - 1) < 1e-6), "not the shared side");
});

// ---- edit -----------------------------------------------------------------------------

test("edit is exclusive (criterion 11): a new plane enters edit, the others leave it; edit on one turns the rest off", () => {
  let s = initialState;
  s = reduce(s, { type: "addClipPlane", normal: [0, 0, 1] });
  s = reduce(s, { type: "addClipPlane", normal: [1, 0, 0] });
  s = reduce(s, { type: "addClipPlane", normal: [0, 1, 0] });
  const edits = () => s.clip.planes.filter((p) => p.gizmo).map((p) => p.id);
  assert.deepEqual(edits(), ["plane-3"]);
  s = reduce(s, { type: "setClipGizmo", id: "plane-1", visible: true });
  assert.deepEqual(edits(), ["plane-1"]);
  s = reduce(s, { type: "setClipGizmo", id: "plane-2", visible: false });
  assert.deepEqual(edits(), ["plane-1"], "edit off for a plane not in edit changes nothing");
  s = reduce(s, { type: "setClipGizmo", id: "plane-1", visible: false });
  assert.deepEqual(edits(), []);
});
