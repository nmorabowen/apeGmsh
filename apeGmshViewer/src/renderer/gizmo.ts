// The section-plane visuals and their gestures (V4e2, #1903; restyled by ADR
// 0143 S1b, D5: internal_docs/design_apegmshviewer_building_grid.md §3.1).
// A plane at rest draws no fill: it shows as its *trace*, the polygon where it
// meets the reference box grown by TRACE_GROW of the diagonal, a thin
// depth-tested line. Its *handles* (an arrow along the normal and a rotate
// knob past its tip) have a constant screen size, the §3.1.2 pixel contract,
// and show only while the plane is in edit (`ClipPlane.gizmo`), under the
// pointer, or dragged. A faint fill covers the trace polygon during a drag.
//
// - **Two layers.** The traces and the drag fill live in `root`, in the
//   model's scene: clip-exempt (renderer/clip.ts skips the subtree) and depth
//   tested, so the part behind the model hides. The handles live in `hud`, a
//   scene in CSS pixels drawn over the frame (`renderHud`): every size is CSS
//   px, so a DPR 2 canvas draws them at twice the device pixels.
// - **Unpickable.** No object here answers a raycast. A press is hit-tested
//   in screen space against the layout that is drawn (`handleHit`); only the
//   handles grab. A press on the plane's interior is the model's pick.
// - **Colours** are the active theme's tokens (`cutTrace*`, `cutFill`,
//   `handle*`), never a fixed table.
//
// The interactor (`GizmoInteractor`) listens on the canvas ahead of the
// navigator (viewport.ts `wireInput`): a left press on a shown handle is
// claimed (`stopImmediatePropagation`, so the navigator never sees it); a miss
// is not touched. A press released within the click slop is a click, handed
// to the model pick. Past the slop, the arrow's drag dispatches one
// `setClipOffset` per move (the mouse ray projected on the normal axis), and
// the knob's one `setClipPose` per move (a trackball about the frozen anchor,
// the offset re-anchored so the plane pivots there). The drag holds pointer
// capture, so it survives the pointer leaving the canvas (#1919); cancel or a
// lost capture ends it, and so does pointer-leave when the capture could not
// be taken. An overlapping legend or panel wins the press (`chromeAt`).

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { Box, Vec3 } from "../state/clip.ts";
import type { ClipPlane, ClipState, Event } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode, type ThemeTokens } from "../theme/tokens.ts";
import { CLICK_SLOP_PX, isSelectAdd, selectModeOf, type SelectMode } from "./bindings.ts";
import type { ListenTarget, ViewCamera } from "./navigation.ts";

/** The trace runs on the reference box grown by this fraction of its diagonal on every side, so it never lies on a facade's edges. */
const TRACE_GROW = 0.01;
/** Trace widths (CSS px): at rest and inactive, and hot (hover, edit, drag). */
const TRACE_REST_PX = 1.25;
const TRACE_HOT_PX = 1.5;
/** An inactive trace's dash and gap (CSS px). */
const TRACE_DASH_PX = 6;
const TRACE_GAP_PX = 4;
/** The drag-time fill's alpha (both themes; its colour is `cutFill`). */
export const CUT_FILL_ALPHA = 0.07;
/** Fades (ms): the fill after a release; the handles in and out; the grace before a hover's handles fade. */
export const FILL_FADE_MS = 150;
export const HANDLE_FADE_MS = 120;
export const HANDLE_GRACE_MS = 400;

/** The handles' pixel contract (CSS px, §3.1.2). */
export const HANDLE = {
  /** the arrow from the anchor to the tip of its head, before foreshortening */
  arrow: 48,
  shaftWidth: 2,
  shaftHotWidth: 3,
  head: 12,
  headWidth: 9,
  /** the knob's centre past the tip: 8 px of gap plus the ring's radius (61 px from the anchor) */
  knobPast: 13,
  knobDiameter: 10,
  knobStroke: 1.5,
  rim: 1.5,
  glyphDiameter: 14,
  glyphStroke: 2,
  dotDiameter: 4,
  cross: 8,
  /** below this drawn length the arrow becomes the face-on glyph */
  faceOnBelow: 14,
  /** the knob beside the face-on glyph, to its screen-right */
  faceOnKnob: 22,
} as const;

/** Hit areas (CSS px): about the shaft's axis, the head's centroid, the knob, the face-on glyph; the trace's hover band; the distance the hover keeps its handles. */
export const HIT = { shaft: 6, head: 9, knob: 10, glyph: 10, trace: 6, stay: 24 } as const;

/**
 * The drag projection's floor on `1 - (n·d)^2` (sin^2 14 degrees; the Qt S2
 * review's C1): looking nearly along the normal, the gain saturates instead
 * of throwing the plane off the model; exactly along it, the drag is dead.
 */
export const DRAG_MIN_SEPARATION = 0.06;

export type GizmoMode = "translate" | "rotate";
/** The handle part a pointer is over: the arrow (shaft, head or face-on glyph) or the knob. */
type HandlePart = "arrow" | "knob";

type Px = readonly [number, number];

/** One plane's world geometry against the reference box. */
export interface GizmoGeometry {
  id: string;
  /** the box centre projected onto the plane: the anchor unless it falls off the free canvas */
  centre: Vec3;
  /** the stored unit normal: the axis a drag slides along */
  normal: Vec3;
  /** the arrow's direction: the kept side (the flip folded in) */
  direction: Vec3;
  /** the trace: the plane's section of the grown box, in order (3 to 6 corners; none when the plane misses the box) */
  trace: Vec3[];
}

const dot = (a: readonly number[], b: readonly number[]): number => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
const sub = (a: readonly number[], b: readonly number[]): Vec3 => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
const along = (a: readonly number[], d: readonly number[], t: number): Vec3 => [a[0]! + t * d[0]!, a[1]! + t * d[1]!, a[2]! + t * d[2]!];
const cross = (a: readonly number[], b: readonly number[]): Vec3 => [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
const unit = (a: readonly number[]): Vec3 => {
  const m = Math.hypot(a[0]!, a[1]!, a[2]!);
  return m > 0 ? [a[0]! / m, a[1]! / m, a[2]! / m] : [1, 0, 0];
};

/** The plane's in-plane orthonormal pair. */
function planeBasis(n: Vec3): [Vec3, Vec3] {
  const ref: Vec3 = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
  const u = unit(cross(n, ref));
  return [u, cross(n, u)];
}

const BOX_EDGES: readonly (readonly [number, number])[] = [
  [0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7],
];

/**
 * The plane `n·x = offset` cut by `box` grown by TRACE_GROW of its diagonal on
 * every side: the corners where it crosses the box's edges, in order about
 * their centroid. Empty when the plane misses the box.
 */
export function tracePolygon(normal: Vec3, offset: number, box: Box): Vec3[] {
  const diag = Math.hypot(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]) || 1;
  const g = TRACE_GROW * diag;
  const lo = box.lo.map((v) => v - g), hi = box.hi.map((v) => v + g);
  const corners: Vec3[] = [];
  for (let i = 0; i < 8; i++) corners.push([i & 1 ? hi[0]! : lo[0]!, i & 2 ? hi[1]! : lo[1]!, i & 4 ? hi[2]! : lo[2]!]);
  const d = corners.map((c) => dot(normal, c) - offset);
  const pts: Vec3[] = [];
  const tol = 1e-9 * diag;
  for (const [a, b] of BOX_EDGES) {
    const da = d[a]!, db = d[b]!;
    if ((da > 0 && db > 0) || (da < 0 && db < 0)) continue;
    const p = da === db ? corners[a]! : along(corners[a]!, sub(corners[b]!, corners[a]!), da / (da - db));
    if (!pts.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) <= tol)) pts.push(p);
  }
  if (pts.length < 3) return [];
  const c: Vec3 = [0, 1, 2].map((k) => pts.reduce((s, p) => s + p[k]!, 0) / pts.length) as unknown as Vec3;
  const [u, v] = planeBasis(normal);
  return pts.map((p) => ({ p, a: Math.atan2(dot(sub(p, c), v), dot(sub(p, c), u)) })).sort((x, y) => x.a - y.a).map((x) => x.p);
}

/** The geometry of `plane` against the reference box (the one the offset slider maps). */
export function gizmoGeometry(plane: ClipPlane, box: Box): GizmoGeometry {
  const n = unit(plane.normal);
  const d: Vec3 = plane.flipped ? [-n[0], -n[1], -n[2]] : n;
  const b: Vec3 = [(box.lo[0] + box.hi[0]) / 2, (box.lo[1] + box.hi[1]) / 2, (box.lo[2] + box.hi[2]) / 2];
  const centre = along(b, n, -(dot(b, n) - plane.offset));
  return { id: plane.id, centre, normal: n, direction: d, trace: tracePolygon(n, plane.offset, box) };
}

/** A world ray (`direction` need not be unit). */
export interface Ray {
  origin: readonly number[];
  direction: readonly number[];
}

/**
 * The signed distance along the axis of its point nearest the ray (the
 * translate gesture in one number); null when the ray runs along the axis.
 * With `minSeparation`, the denominator `1 - (n·d)^2` is floored to it and
 * the result is never null (the drag passes DRAG_MIN_SEPARATION).
 */
export function axisParam(point: readonly number[], axis: readonly number[], ray: Ray, minSeparation?: number): number | null {
  const n = unit(axis), d = unit(ray.direction);
  const w = sub(point, ray.origin);
  const b = dot(n, d);
  let denom = 1 - b * b;
  if (minSeparation !== undefined) denom = Math.max(denom, minSeparation);
  else if (denom < 1e-12) return null;
  return (b * dot(w, d) - dot(w, n)) / denom;
}

/**
 * Where the ray meets the trackball about `centre`: the near intersection
 * when it pierces the sphere, else the ray's closest approach (the rotate
 * keeps working as the cursor slides off the silhouette); null when the
 * sphere is behind the ray's origin.
 */
export function spherePoint(centre: readonly number[], radius: number, ray: Ray): Vec3 | null {
  const d = unit(ray.direction);
  const w = sub(centre, ray.origin);
  const tca = dot(w, d);
  if (tca <= 0) return null;
  const dist2 = dot(w, w) - tca * tca;
  const r2 = radius * radius;
  const t = dist2 < r2 ? tca - Math.sqrt(r2 - dist2) : tca;
  return along(ray.origin, d, t);
}

/**
 * `v` turned by the rotation that takes the direction `from` onto `to`
 * (Rodrigues): the trackball's swing, applied to the plane's normal. Null
 * when the two are opposite (no unique turn) or not finite.
 */
function swing(v: Vec3, from: readonly number[], to: readonly number[]): Vec3 | null {
  if (![...v, ...from, ...to].every(Number.isFinite)) return null;
  const a = unit(from), b = unit(to);
  const k = cross(a, b);
  const s = Math.hypot(k[0], k[1], k[2]), c = dot(a, b);
  if (!Number.isFinite(s) || !Number.isFinite(c)) return null;
  if (s < 1e-12) return c > 0 ? v : null;
  const ku = [k[0] / s, k[1] / s, k[2] / s];
  const kv = cross(ku, v), kd = dot(ku, v);
  return [0, 1, 2].map((i) => v[i]! * c + kv[i]! * s + ku[i]! * kd * (1 - c)) as unknown as Vec3;
}

// ---- the screen layout (the pixel contract) --------------------------------------

/** A rectangle in canvas CSS px. */
interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** The camera and the canvas a layout is made for; `left`/`top` place the canvas in client coordinates. */
export interface GizmoView {
  camera: ViewCamera;
  width: number;
  height: number;
  left?: number;
  top?: number;
}

/** One plane's handles on screen, in canvas CSS px: what is drawn and what a press is tested against. */
export interface HandleLayout {
  id: string;
  /** the anchor (world) and its pixel */
  anchor: Vec3;
  anchorPx: Px;
  /** the arrow's screen direction (unit) and drawn length, foreshortened */
  dirPx: Px;
  length: number;
  /** looking (nearly) along the normal: the arrow is the face-on glyph */
  faceOn: boolean;
  /** the kept side faces the eye: the glyph is a dot (else a cross) */
  towardEye: boolean;
  knobPx: Px;
  /** the knob's world distance from the anchor: the trackball's radius */
  knobRadius: number;
  /** the trace's corners on screen */
  tracePx: Px[];
  /** world units per CSS px at the anchor */
  perPx: number;
}

/**
 * The free canvas: the canvas minus the chrome over it, with 8 px clearance
 * (§3.4.4). A deterministic rule: each obstacle, in order, trims the one side
 * (left, right, top or bottom) that costs the least area, so a wide header
 * trims the top and a rail of cards the side it stands on.
 */
export function freeRectOf(width: number, height: number, obstacles: readonly Rect[]): Rect {
  const r = { left: 0, top: 0, right: width, bottom: height };
  for (const o of obstacles) {
    if (o.right <= r.left || o.left >= r.right || o.bottom <= r.top || o.top >= r.bottom || o.right <= o.left || o.bottom <= o.top) continue;
    const w = r.right - r.left, h = r.bottom - r.top;
    const trims = [
      { side: "left", area: (o.right + 8 - r.left) * h },
      { side: "right", area: (r.right - (o.left - 8)) * h },
      { side: "top", area: (o.bottom + 8 - r.top) * w },
      { side: "bottom", area: (r.bottom - (o.top - 8)) * w },
    ] as const;
    const best = trims.reduce((a, b) => (b.area < a.area ? b : a));
    if (best.side === "left") r.left = o.right + 8;
    else if (best.side === "right") r.right = o.left - 8;
    else if (best.side === "top") r.top = o.bottom + 8;
    else r.bottom = o.top - 8;
  }
  // Chrome that leaves no free canvas: the whole canvas, rather than nowhere.
  return r.right - r.left < 16 || r.bottom - r.top < 16 ? { left: 0, top: 0, right: width, bottom: height } : r;
}

/**
 * The chrome the free canvas avoids (§3.4.4: the left-rail cards, the rail, the ViewCube, the header, the phase bar, the scale stack;
 * S3 review F6: the selection bar, the Windows menu and the open windows), in canvas px; none without a DOM. Each is read when the
 * rect is asked for, so a bar mounted, shown or hidden since counts as it stands; a hidden or absent one is skipped.
 */
const CHROME_IDS = ["left-rail", "rail", "viewcube", "header", "phase", "scale-stack", "selection-bar", "windows-menu", "windows"] as const;
export function chromeRects(doc: Pick<Document, "getElementById">, view: Pick<GizmoView, "left" | "top">): Rect[] {
  if (typeof doc.getElementById !== "function") return [];
  const out: Rect[] = [];
  const add = (el: Element) => {
    if ((el as HTMLElement).hidden) return;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) out.push({ left: r.left - (view.left ?? 0), top: r.top - (view.top ?? 0), right: r.right - (view.left ?? 0), bottom: r.bottom - (view.top ?? 0) });
  };
  for (const id of CHROME_IDS) {
    const el = doc.getElementById(id);
    if (!el) continue;
    // The rails and the windows' column are columns of cards: each shown card is an obstacle, never the column's empty height.
    if (id === "left-rail" || id === "rail" || id === "windows") for (const c of Array.from(el.children)) add(c);
    else add(el);
  }
  return out;
}

/** A world point's canvas pixel. */
function pixelOf(camera: THREE.Camera, p: readonly number[], width: number, height: number): Px {
  const v = new THREE.Vector3(p[0], p[1], p[2]).project(camera);
  return [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height];
}

const pxDist = (a: Px, b: Px): number => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** The distance from `p` to the segment a-b, in px. */
function segmentDistance(p: Px, a: Px, b: Px): number {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

/** The point of the trace polygon (world, on the plane) nearest `p` when `p` lies outside it; `p` itself inside. */
function clampIntoPolygon(p: Vec3, poly: readonly Vec3[], n: Vec3): Vec3 {
  if (poly.length < 3) return p;
  const [u, v] = planeBasis(n);
  const o = poly[0]!;
  const q = (x: Vec3): Px => [dot(sub(x, o), u), dot(sub(x, o), v)];
  const pp = q(p), pq = poly.map(q);
  let inside = true, sign = 0;
  for (let i = 0; i < pq.length; i++) {
    const a = pq[i]!, b = pq[(i + 1) % pq.length]!;
    const c = (b[0] - a[0]) * (pp[1] - a[1]) - (b[1] - a[1]) * (pp[0] - a[0]);
    if (c !== 0) {
      if (sign === 0) sign = Math.sign(c);
      else if (Math.sign(c) !== sign) inside = false;
    }
  }
  if (inside) return p;
  let best = p, bd = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i]!, b = poly[(i + 1) % poly.length]!;
    const ab = sub(b, a);
    const t = Math.min(1, Math.max(0, dot(sub(p, a), ab) / (dot(ab, ab) || 1)));
    const c = along(a, ab, t);
    const dd = Math.hypot(...sub(c, p));
    if (dd < bd) {
      bd = dd;
      best = c;
    }
  }
  return best;
}

/**
 * The handles of `g` on screen (§3.1.2). The anchor is the box centre on the
 * plane, unless its pixel falls outside the free canvas: then the point of
 * the plane under the free canvas's centre, clamped into the trace. The arrow
 * is the 48 px world-length arrow at the anchor's depth, projected (so its
 * drawn length is 48·√(1 − (n·v)²)); below 14 px it is the face-on glyph.
 */
export function handleLayout(g: GizmoGeometry, view: GizmoView, free: Rect | null = null): HandleLayout {
  const { camera, width, height } = view;
  // The layout runs before the frame's render, which is what refreshes the camera's matrices: a camera moved since
  // the last render (a hidden capture window runs no animation frames) would place the handles where it was.
  camera.updateMatrixWorld();
  const px = (p: readonly number[]) => pixelOf(camera, p, width, height);
  let anchor = g.centre;
  let anchorPx = px(anchor);
  if (free && (anchorPx[0] < free.left || anchorPx[0] > free.right || anchorPx[1] < free.top || anchorPx[1] > free.bottom)) {
    const rc = new THREE.Raycaster();
    const fx = (free.left + free.right) / 2, fy = (free.top + free.bottom) / 2;
    rc.setFromCamera(new THREE.Vector2((fx / width) * 2 - 1, 1 - (fy / height) * 2), camera);
    const o = rc.ray.origin.toArray(), d = rc.ray.direction.toArray();
    const denom = dot(d, g.normal);
    if (Math.abs(denom) > 1e-9) {
      const t = (dot(g.centre, g.normal) - dot(o, g.normal)) / denom;
      anchor = clampIntoPolygon(along(o, d, t), g.trace, g.normal);
      anchorPx = px(anchor);
    }
  }
  // World units per CSS px at the anchor: one camera-right unit's pixel length there (perspective, orthographic, a view offset alike).
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion).toArray() as unknown as Vec3;
  const perPx = 1 / (pxDist(px(along(anchor, right, 1)), anchorPx) || 1);
  const tipPx = px(along(anchor, g.direction, HANDLE.arrow * perPx));
  const length = pxDist(tipPx, anchorPx);
  const faceOn = !(length >= HANDLE.faceOnBelow);
  const dirPx: Px = faceOn ? [1, 0] : [(tipPx[0] - anchorPx[0]) / length, (tipPx[1] - anchorPx[1]) / length];
  const camPos = camera.getWorldPosition(new THREE.Vector3()).toArray();
  const look = (camera as THREE.OrthographicCamera).isOrthographicCamera ? camera.getWorldDirection(new THREE.Vector3()).toArray() : sub(anchor, camPos);
  const towardEye = dot(g.direction, look) < 0;
  let knobWorld: Vec3;
  if (faceOn) knobWorld = along(anchor, right, HANDLE.faceOnKnob * perPx);
  else knobWorld = along(anchor, g.direction, (HANDLE.arrow * perPx * (length + HANDLE.knobPast)) / length);
  return {
    id: g.id, anchor, anchorPx, dirPx, length, faceOn, towardEye,
    knobPx: px(knobWorld),
    knobRadius: Math.hypot(...sub(knobWorld, anchor)),
    tracePx: g.trace.map(px),
    perPx,
  };
}

const at = (l: HandleLayout, t: number): Px => [l.anchorPx[0] + t * l.dirPx[0], l.anchorPx[1] + t * l.dirPx[1]];

/** The head's centroid: a third of its length past its base. */
const headCentroid = (l: HandleLayout): Px => at(l, l.length - (2 * HANDLE.head) / 3);

/** The part a press at `p` grabs, or null: the knob wins over the arrow (§3.1.2). */
export function handleHit(l: HandleLayout, p: Px): HandlePart | null {
  if (pxDist(p, l.knobPx) <= HIT.knob) return "knob";
  if (l.faceOn) return pxDist(p, l.anchorPx) <= HIT.glyph ? "arrow" : null;
  if (segmentDistance(p, l.anchorPx, at(l, Math.max(0, l.length - HANDLE.head))) <= HIT.shaft) return "arrow";
  return pxDist(p, headCentroid(l)) <= HIT.head ? "arrow" : null;
}

/** How far `p` is from any drawn handle part (the hover keeps its handles within HIT.stay). */
export function handleDistance(l: HandleLayout, p: Px): number {
  const knob = Math.max(0, pxDist(p, l.knobPx) - HANDLE.knobDiameter / 2);
  if (l.faceOn) return Math.min(knob, Math.max(0, pxDist(p, l.anchorPx) - HANDLE.glyphDiameter / 2));
  return Math.min(knob, segmentDistance(p, l.anchorPx, at(l, l.length)));
}

/** How far `p` is from the trace's polygon on screen (Infinity with no trace). */
function traceDistance(l: HandleLayout, p: Px): number {
  let d = Infinity;
  const t = l.tracePx;
  for (let i = 0; i < t.length; i++) d = Math.min(d, segmentDistance(p, t[i]!, t[(i + 1) % t.length]!));
  return d;
}

// ---- the 2-D shapes of the handles (triangles, CSS px) ----------------------------

/** A rectangle along a-b, `w` wide, reaching `ext` past a (triangles). */
function bar(out: number[], a: Px, b: Px, w: number, ext = 0): void {
  const L = pxDist(a, b) || 1;
  const dx = (b[0] - a[0]) / L, dy = (b[1] - a[1]) / L;
  const ax = a[0] - ext * dx, ay = a[1] - ext * dy, bx = b[0] + ext * dx, by = b[1] + ext * dy;
  const nx = (-dy * w) / 2, ny = (dx * w) / 2;
  out.push(ax + nx, ay + ny, ax - nx, ay - ny, bx + nx, by + ny, bx + nx, by + ny, ax - nx, ay - ny, bx - nx, by - ny);
}

function ring(out: number[], c: Px, r0: number, r1: number, seg = 40): void {
  for (let i = 0; i < seg; i++) {
    const a = (2 * Math.PI * i) / seg, b = (2 * Math.PI * (i + 1)) / seg;
    const p0: Px = [c[0] + r0 * Math.cos(a), c[1] + r0 * Math.sin(a)], p1: Px = [c[0] + r1 * Math.cos(a), c[1] + r1 * Math.sin(a)];
    const q0: Px = [c[0] + r0 * Math.cos(b), c[1] + r0 * Math.sin(b)], q1: Px = [c[0] + r1 * Math.cos(b), c[1] + r1 * Math.sin(b)];
    out.push(...p0, ...p1, ...q1, ...p0, ...q1, ...q0);
  }
}

const disc = (out: number[], c: Px, r: number): void => ring(out, c, 0, r, 24);

/** A triangle, grown by `grow` px along each edge's outward normal (the rim). */
function triangle(out: number[], pts: readonly Px[], grow = 0): void {
  if (grow === 0) {
    for (const p of pts) out.push(p[0], p[1]);
    return;
  }
  const cx = (pts[0]![0] + pts[1]![0] + pts[2]![0]) / 3, cy = (pts[0]![1] + pts[1]![1] + pts[2]![1]) / 3;
  // Each edge line moved out by `grow`; each corner where its two edge lines meet.
  const lines = pts.map((a, i) => {
    const b = pts[(i + 1) % 3]!;
    const L = pxDist(a, b) || 1;
    let nx = -(b[1] - a[1]) / L, ny = (b[0] - a[0]) / L;
    if ((a[0] - cx) * nx + (a[1] - cy) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    return { p: [a[0] + grow * nx, a[1] + grow * ny] as Px, d: [b[0] - a[0], b[1] - a[1]] as Px };
  });
  for (let i = 0; i < 3; i++) {
    const l1 = lines[(i + 2) % 3]!, l2 = lines[i]!;
    const det = l1.d[0] * -l2.d[1] - l1.d[1] * -l2.d[0];
    const t = ((l2.p[0] - l1.p[0]) * -l2.d[1] - (l2.p[1] - l1.p[1]) * -l2.d[0]) / (det || 1);
    out.push(l1.p[0] + t * l1.d[0], l1.p[1] + t * l1.d[1]);
  }
}

/** The handles' triangles in three colours: the rim under everything, the core, and the hot part. */
function handleShapes(l: HandleLayout, hot: HandlePart | null): { rim: number[]; core: number[]; hot: number[] } {
  const rim: number[] = [], core: number[] = [], hotOut: number[] = [];
  const R = HANDLE.rim;
  const arrowOut = hot === "arrow" ? hotOut : core;
  const knobOut = hot === "knob" ? hotOut : core;
  if (l.faceOn) {
    const r = HANDLE.glyphDiameter / 2, s = HANDLE.glyphStroke / 2;
    ring(rim, l.anchorPx, r - s - R, r + s + R);
    ring(arrowOut, l.anchorPx, r - s, r + s);
    if (l.towardEye) {
      disc(rim, l.anchorPx, HANDLE.dotDiameter / 2 + R);
      disc(arrowOut, l.anchorPx, HANDLE.dotDiameter / 2);
    } else {
      const h = HANDLE.cross / 2 / Math.SQRT2;
      for (const [dx, dy] of [[1, 1], [1, -1]] as const) {
        const a: Px = [l.anchorPx[0] - h * dx, l.anchorPx[1] - h * dy], b: Px = [l.anchorPx[0] + h * dx, l.anchorPx[1] + h * dy];
        bar(rim, a, b, HANDLE.glyphStroke + 2 * R, R);
        bar(arrowOut, a, b, HANDLE.glyphStroke);
      }
    }
  } else {
    const base = at(l, Math.max(0, l.length - HANDLE.head));
    const w = hot === "arrow" ? HANDLE.shaftHotWidth : HANDLE.shaftWidth;
    bar(rim, l.anchorPx, base, w + 2 * R, R);
    bar(arrowOut, l.anchorPx, base, w);
    const nx = -l.dirPx[1] * (HANDLE.headWidth / 2), ny = l.dirPx[0] * (HANDLE.headWidth / 2);
    const head: Px[] = [at(l, l.length), [base[0] + nx, base[1] + ny], [base[0] - nx, base[1] - ny]];
    triangle(rim, head, R);
    triangle(arrowOut, head);
  }
  const kr = HANDLE.knobDiameter / 2, ks = HANDLE.knobStroke / 2;
  ring(rim, l.knobPx, kr - ks - R, kr + ks + R);
  ring(knobOut, l.knobPx, kr - ks, kr + ks);
  return { rim, core, hot: hotOut };
}

// ---- the drawn planes ------------------------------------------------------------

/** How a plane's trace is drawn: at rest, inactive (dashed), hot, or not at all. */
type TraceLook = "rest" | "idle" | "hot" | null;

/**
 * A plane's trace (§3.1.1): hot while worked on (edit, hover, drag); else
 * nothing with "Show traces" off; dashed while it does not cut (unchecked, or
 * "Apply cuts" off); else at rest.
 */
export function traceLook(p: Pick<ClipPlane, "active">, c: Pick<ClipState, "applyCuts" | "showGizmos">, workedOn: boolean): TraceLook {
  if (workedOn) return "hot";
  if (!c.showGizmos) return null;
  return p.active && c.applyCuts ? "rest" : "idle";
}

/** A fade: a value moving linearly from `from` at `t0` toward `to` over `ms`. */
interface Fade {
  from: number;
  to: number;
  t0: number;
  ms: number;
}
const fadeAt = (f: Fade, now: number): number => (f.ms <= 0 || now >= f.t0 + f.ms ? f.to : f.from + ((f.to - f.from) * Math.max(0, now - f.t0)) / f.ms);
const fadeTo = (f: Fade, to: number, now: number, ms: number): Fade => (f.to === to ? f : { from: fadeAt(f, now), to, t0: now, ms });

/** The objects of one plane. */
interface Drawn {
  trace: LineSegments2;
  traceMat: LineMaterial;
  fill: THREE.Mesh;
  fillMat: THREE.MeshBasicMaterial;
  handles: THREE.Group;
  rim: THREE.Mesh;
  core: THREE.Mesh;
  hot: THREE.Mesh;
  look: TraceLook;
  handleFade: Fade;
  fillFade: Fade;
}

/** One plane as synced: its geometry and what the state says of it. */
interface Synced {
  geom: GizmoGeometry;
  active: boolean;
  edit: boolean;
}

/** A gizmo under the pointer: the plane, the gesture, and what the drag freezes at the press. */
export interface GizmoHit {
  id: string;
  mode: GizmoMode;
  part: HandlePart;
  /** the anchor: the translate's axis point and the rotate's pivot */
  anchor: Vec3;
  /** the knob's world distance from the anchor: the trackball's radius */
  radius: number;
}

/** No raycast reaches a gizmo object (three.js's idiom for an unpickable object). */
const NO_RAYCAST = (): void => {};

/** The drawn planes of one viewport: a projection of the store's planes plus the pointer's hover and drag; it holds no plane state. */
export class PlaneGizmos {
  /** The traces and the drag fill, in the model's scene: clip-exempt (renderer/clip.ts skips it), unpickable. */
  readonly root = new THREE.Group();
  /** The handles, in CSS px, drawn over the frame (`renderHud`). */
  readonly hud = new THREE.Scene();
  private readonly hudCamera = new THREE.OrthographicCamera(0, 1, 0, 1, -1, 1);
  private readonly drawn = new Map<string, Drawn>();
  private synced = new Map<string, Synced>();
  private clipLook: Pick<ClipState, "applyCuts" | "showGizmos"> = { applyCuts: true, showGizmos: true };
  private key = "";
  private rev = 0;
  private tokens: ThemeTokens = themeTokens("dark");
  private hovered: string | null = null;
  /** when a hover that left its handles lets them go (the grace) */
  private leaveAt: number | null = null;
  private hoverPart: { id: string; part: HandlePart } | null = null;
  private drag: { id: string; part: HandlePart; moved: boolean } | null = null;
  private slide: string | null = null;
  private free: Rect | null = null;
  private size: [number, number] = [1, 1];
  private readonly clock: () => number;

  constructor(clock: () => number = () => performance.now()) {
    this.clock = clock;
    this.root.name = "plane-gizmos";
    this.root.userData["clipExempt"] = true;
    // ADR 0145 D4: laid out each frame (`frame`), outside the scene digest; the viewport asks for the frames their state needs.
    this.root.userData["frameDriven"] = true;
    this.root.raycast = NO_RAYCAST;
    this.hud.name = "plane-handles";
  }

  /** The geometry of each synced plane, by id. */
  geometries(): ReadonlyMap<string, GizmoGeometry> {
    return new Map([...this.synced].map(([id, s]) => [id, s.geom]));
  }

  /** How many planes draw something (a trace, or handles shown); a fade in flight counts as its end state. */
  get count(): number {
    let n = 0;
    for (const [id, d] of this.drawn) if (d.trace.visible || this.shown(id)) n++;
    return n;
  }

  /** How many planes show their handles (edit, hover, drag); a fade in flight counts as its end state. */
  get handleCount(): number {
    let n = 0;
    for (const id of this.drawn.keys()) if (this.shown(id)) n++;
    return n;
  }

  /** The planes whose handles show (target state, fading in or held): edit, the hovered one, the dragged one. */
  private shown(id: string): boolean {
    const s = this.synced.get(id);
    return !!s && (s.edit || this.hovered === id || this.drag?.id === id);
  }

  /** The plane worked on: its trace is hot. */
  private workedOn(id: string): boolean {
    return this.shown(id) || this.slide === id;
  }

  /**
   * Counts what the handles' own state has changed (the planes followed, a hover, a drag, a slide): the handles are a
   * frame-driven subtree the scene digest leaves out, so the viewport mixes this into it as an extra (ADR 0145 D4).
   */
  get version(): number {
    return this.rev;
  }

  /** Follow the clip state against `box` (no planes without a box). */
  sync(clip: Pick<ClipState, "planes" | "applyCuts" | "showGizmos">, box: Box | null): void {
    const want = box ? clip.planes.map((p) => ({ geom: gizmoGeometry(p, box), active: p.active, edit: p.gizmo })) : [];
    const key = JSON.stringify([want, clip.applyCuts, clip.showGizmos]);
    if (key === this.key) return;
    this.key = key;
    this.clipLook = { applyCuts: clip.applyCuts, showGizmos: clip.showGizmos };
    this.synced = new Map(want.map((w) => [w.geom.id, w]));
    for (const [id, d] of this.drawn) {
      if (this.synced.has(id)) continue;
      this.root.remove(d.trace, d.fill);
      this.hud.remove(d.handles);
      for (const x of [d.trace.geometry, d.traceMat, d.fill.geometry, d.fillMat, d.rim.geometry, d.core.geometry, d.hot.geometry, d.rim.material as THREE.Material, d.core.material as THREE.Material, d.hot.material as THREE.Material]) x.dispose();
      this.drawn.delete(id);
    }
    if (this.hovered && !this.synced.has(this.hovered)) this.hovered = null;
    for (const w of want) this.place(this.drawn.get(w.geom.id) ?? this.make(w.geom.id), w.geom);
    this.restyle();
  }

  /** The theme's colours on every part. */
  setTheme(mode: ThemeMode): void {
    this.tokens = themeTokens(mode);
    for (const d of this.drawn.values()) this.paint(d);
  }

  /** A drag on the canvas: the plane, the part, and whether it passed the click slop (the fill shows past it); null when it ends. */
  setDrag(drag: { id: string; part: HandlePart; moved: boolean } | null): void {
    const was = this.drag;
    this.drag = drag;
    if (!drag && was) this.leaveAt = null;
    this.restyle();
  }

  /** The panel's offset slider is moving `id` (null when released): its fill shows as for a drag. */
  setSlide(id: string | null): void {
    if (this.slide === id) return;
    this.slide = id;
    this.restyle();
  }

  /** The layout of each plane whose handles show, for `view` (hit tests, the harness). */
  layouts(view: GizmoView): Map<string, HandleLayout> {
    const out = new Map<string, HandleLayout>();
    for (const [id, s] of this.synced) if (this.shown(id)) out.set(id, handleLayout(s.geom, view, this.free));
    return out;
  }

  /** The layout of one plane for `view`, shown or not. */
  layoutOf(id: string, view: GizmoView): HandleLayout | null {
    const s = this.synced.get(id);
    return s ? handleLayout(s.geom, view, this.free) : null;
  }

  /** The shown handle a press at client (x, y) grabs, or null; the knob wins, then the nearer plane's part. */
  hitAt(x: number, y: number, view: GizmoView): GizmoHit | null {
    const p: Px = [x - (view.left ?? 0), y - (view.top ?? 0)];
    let best: { l: HandleLayout; part: HandlePart; d: number } | null = null;
    for (const l of this.layouts(view).values()) {
      const part = handleHit(l, p);
      if (!part) continue;
      const d = part === "knob" ? pxDist(p, l.knobPx) - 1e3 : pxDist(p, l.anchorPx);
      if (!best || d < best.d) best = { l, part, d };
    }
    if (!best) return null;
    return { id: best.l.id, mode: best.part === "knob" ? "rotate" : "translate", part: best.part, anchor: best.l.anchor, radius: best.l.knobRadius };
  }

  /**
   * The pointer moved to client (x, y) with no button held (§3.1.3): a trace
   * within HIT.trace px or a handle shows that plane's handles; they stay
   * while the pointer is within HIT.stay px of a handle part, then go after
   * HANDLE_GRACE_MS. Returns the handle under the pointer (the cursor) and
   * whether anything drawn changed.
   */
  pointerAt(x: number, y: number, view: GizmoView): { hit: GizmoHit | null; changed: boolean } {
    const now = this.clock();
    const p: Px = [x - (view.left ?? 0), y - (view.top ?? 0)];
    const before = JSON.stringify([this.hovered, this.leaveAt !== null, this.hoverPart]);
    const hit = this.hitAt(x, y, view);
    let next: string | null = hit?.id ?? null;
    if (!next && this.hovered) {
      const s = this.synced.get(this.hovered);
      if (s && handleDistance(handleLayout(s.geom, view, this.free), p) <= HIT.stay) next = this.hovered;
    }
    if (!next) {
      let bd: number = HIT.trace;
      for (const [id, s] of this.synced) {
        const l = handleLayout(s.geom, view, this.free);
        const d = traceDistance(l, p);
        if (d <= bd) {
          bd = d;
          next = id;
        }
      }
    }
    if (next) {
      this.hovered = next;
      this.leaveAt = null;
    } else if (this.hovered && this.leaveAt === null) this.leaveAt = now + HANDLE_GRACE_MS;
    this.hoverPart = hit ? { id: hit.id, part: hit.part } : null;
    const changed = before !== JSON.stringify([this.hovered, this.leaveAt !== null, this.hoverPart]);
    if (changed) this.restyle();
    return { hit, changed };
  }

  /** The pointer left the canvas: the hover's handles go after the grace. */
  pointerLeave(): void {
    this.hoverPart = null;
    if (this.hovered && this.leaveAt === null) this.leaveAt = this.clock() + HANDLE_GRACE_MS;
    this.restyle();
  }

  /**
   * Before a frame: the grace and the fades advanced, the line widths and
   * dashes sized for `view`, the handles laid out in CSS px. `free` is the
   * free canvas (§3.4.4) the anchors keep inside. True while something is
   * still fading (the viewport asks for another frame).
   */
  frame(view: GizmoView, free: Rect | null = null): boolean {
    const now = this.clock();
    this.free = free;
    if (this.leaveAt !== null && now >= this.leaveAt) {
      this.hovered = null;
      this.leaveAt = null;
      this.restyle();
    }
    if (this.size[0] !== view.width || this.size[1] !== view.height) {
      this.size = [view.width, view.height];
      for (const d of this.drawn.values()) d.traceMat.resolution.set(view.width, view.height);
    }
    const cam = this.hudCamera;
    if (cam.right !== view.width || cam.bottom !== view.height) {
      cam.right = view.width;
      cam.bottom = view.height;
      cam.updateProjectionMatrix();
    }
    let animating = this.leaveAt !== null;
    for (const [id, d] of this.drawn) {
      const s = this.synced.get(id)!;
      const ha = fadeAt(d.handleFade, now), fa = fadeAt(d.fillFade, now);
      if (ha !== d.handleFade.to || fa !== d.fillFade.to) animating = true;
      const l = handleLayout(s.geom, view, free);
      if (d.traceMat.dashed) {
        d.traceMat.dashSize = TRACE_DASH_PX * l.perPx;
        d.traceMat.gapSize = TRACE_GAP_PX * l.perPx;
      }
      d.fill.visible = fa > 0 && s.geom.trace.length >= 3;
      d.fillMat.opacity = fa;
      d.handles.visible = ha > 0;
      if (!d.handles.visible) continue;
      const part = this.drag?.id === id ? this.drag.part : this.hoverPart?.id === id ? this.hoverPart.part : null;
      const shapes = handleShapes(l, part);
      for (const [mesh, xy] of [[d.rim, shapes.rim], [d.core, shapes.core], [d.hot, shapes.hot]] as const) {
        const pos = new Float32Array((xy.length / 2) * 3);
        for (let i = 0, j = 0; i < xy.length; i += 2, j += 3) {
          pos[j] = xy[i]!;
          pos[j + 1] = xy[i + 1]!;
        }
        mesh.geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        mesh.geometry.computeBoundingSphere();
        (mesh.material as THREE.MeshBasicMaterial).opacity = ha;
      }
    }
    return animating;
  }

  /** Draw the handles over the frame just rendered (their own scene, in CSS px, no depth). */
  renderHud(renderer: Pick<THREE.WebGLRenderer, "autoClear" | "render" | "clearDepth">): void {
    // The HUD scene is not under `root`: a hidden root (the geometry phase) hides the handles here, as it hides the traces.
    if (!this.root.visible || ![...this.drawn.values()].some((d) => d.handles.visible)) return;
    const auto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(this.hud, this.hudCamera);
    renderer.autoClear = auto;
  }

  /** Each plane's trace look and fades from the state, the hover and the drag. */
  private restyle(): void {
    this.rev++;
    const now = this.clock();
    for (const [id, d] of this.drawn) {
      const s = this.synced.get(id)!;
      const look = traceLook(s, this.clipLook, this.workedOn(id));
      if (look !== d.look) {
        d.look = look;
        this.paint(d);
      }
      // A hover's handles fade in and out; edit and a drag show them at once.
      const show = this.shown(id);
      const instant = show && (s.edit || this.drag?.id === id) && d.handleFade.to === 0;
      d.handleFade = instant ? { from: 1, to: 1, t0: now, ms: 0 } : fadeTo(d.handleFade, show ? 1 : 0, now, HANDLE_FADE_MS);
      const filling = (this.drag?.id === id && this.drag.moved) || this.slide === id;
      d.fillFade = filling ? { from: CUT_FILL_ALPHA, to: CUT_FILL_ALPHA, t0: now, ms: 0 } : fadeTo(d.fillFade, 0, now, FILL_FADE_MS);
    }
  }

  private make(id: string): Drawn {
    const traceMat = new LineMaterial({ linewidth: TRACE_REST_PX, worldUnits: false, transparent: true });
    traceMat.resolution.set(this.size[0], this.size[1]);
    const trace = new LineSegments2(new LineSegmentsGeometry(), traceMat);
    const fillMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false });
    const fill = new THREE.Mesh(new THREE.BufferGeometry(), fillMat);
    const part = () => new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthTest: false, depthWrite: false }));
    const rim = part(), core = part(), hot = part();
    rim.renderOrder = 0;
    core.renderOrder = 1;
    hot.renderOrder = 2;
    const handles = new THREE.Group();
    handles.add(rim, core, hot);
    handles.visible = false;
    for (const o of [trace, fill, handles, rim, core, hot]) {
      o.raycast = NO_RAYCAST;
      o.name = `gizmo:${id}`;
    }
    // After the model (the fill blends over it); the trace is opaque but drawn late, so the model's depth hides what lies behind.
    trace.renderOrder = fill.renderOrder = 1;
    this.root.add(trace, fill);
    this.hud.add(handles);
    const d: Drawn = { trace, traceMat, fill, fillMat, handles, rim, core, hot, look: "rest", handleFade: { from: 0, to: 0, t0: 0, ms: 0 }, fillFade: { from: 0, to: 0, t0: 0, ms: 0 } };
    this.paint(d);
    this.drawn.set(id, d);
    return d;
  }

  private place(d: Drawn, g: GizmoGeometry): void {
    const t = g.trace;
    const seg: number[] = [];
    for (let i = 0; i < t.length; i++) seg.push(...t[i]!, ...t[(i + 1) % t.length]!);
    d.trace.geometry.dispose();
    const lg = new LineSegmentsGeometry();
    d.trace.geometry = lg;
    // A plane beyond the model's box has an empty trace: no positions, so no line distances (paint hides the line).
    if (seg.length) {
      lg.setPositions(seg);
      d.trace.computeLineDistances();
    }
    const fan: number[] = [];
    for (let i = 1; i + 1 < t.length; i++) fan.push(...t[0]!, ...t[i]!, ...t[i + 1]!);
    d.fill.geometry.dispose();
    d.fill.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(Float32Array.from(fan), 3));
    this.paint(d);
  }

  /** A plane's colours and line style for its look and the theme. */
  private paint(d: Drawn): void {
    const t = this.tokens;
    const look = d.look;
    d.trace.visible = look !== null && d.trace.geometry.getAttribute("instanceStart") !== undefined;
    const colour = look === "hot" ? t.cutTraceHot : look === "idle" ? t.cutTraceIdle : t.cutTrace;
    const { rgb, alpha } = parseColour(colour);
    d.traceMat.color.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
    d.traceMat.opacity = alpha;
    d.traceMat.linewidth = look === "hot" ? TRACE_HOT_PX : TRACE_REST_PX;
    d.traceMat.dashed = look === "idle";
    d.traceMat.needsUpdate = true;
    d.fillMat.color.setHex(toHexNumber(t.cutFill));
    (d.rim.material as THREE.MeshBasicMaterial).color.setHex(toHexNumber(t.handleRim));
    (d.core.material as THREE.MeshBasicMaterial).color.setHex(toHexNumber(t.handle));
    (d.hot.material as THREE.MeshBasicMaterial).color.setHex(toHexNumber(t.handleHot));
  }

  /** Release every geometry and material. */
  dispose(): void {
    this.synced = new Map();
    this.sync({ planes: [], applyCuts: true, showGizmos: true }, null);
    this.key = "";
    this.root.clear();
    this.hud.clear();
  }
}

/** A token as sRGB (0..1) and alpha: a six-digit hex token or an rgba token; anything else raises (never a silent black). */
export function parseColour(c: string): { rgb: [number, number, number]; alpha: number } {
  const hex = /^#([0-9a-f]{6})$/i.exec(c);
  if (hex) {
    const v = parseInt(hex[1]!, 16);
    return { rgb: [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255], alpha: 1 };
  }
  const m = /^rgba\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)$/.exec(c);
  if (m) return { rgb: [Number(m[1]) / 255, Number(m[2]) / 255, Number(m[3]) / 255], alpha: Number(m[4]) };
  throw new RangeError(`gizmo: not a colour token: ${c}`);
}

/** What the interactor needs of the viewport. */
export interface GizmoHost {
  /** the canvas: pointer events and their capture (the cursor shows the hover) */
  readonly element: ListenTarget & {
    readonly style?: { cursor: string };
    setPointerCapture(id: number): void;
    releasePointerCapture(id: number): void;
  };
  /** the world ray through a client point */
  rayAt(clientX: number, clientY: number): Ray;
  /** the shown handle a press at a client point grabs (PlaneGizmos.hitAt) */
  hit(clientX: number, clientY: number): GizmoHit | null;
  /** the pointer moved with no drag: the hover (PlaneGizmos.pointerAt); returns the handle under it */
  hover(clientX: number, clientY: number): GizmoHit | null;
  /** the pointer left the canvas */
  leave(): void;
  /** the drag in flight changed (the fill and the hot part); null when it ends */
  dragging(d: { id: string; part: HandlePart; moved: boolean } | null): void;
  /** the plane as the store holds it now */
  plane(id: string): ClipPlane | undefined;
  dispatch(e: Event): void;
  /** HTML chrome (the legend, a panel) is over this client point: it wins the press */
  chromeAt(clientX: number, clientY: number): boolean;
  /** a click on a handle goes through to the model pick */
  select(clientX: number, clientY: number, mode?: SelectMode): void;
}

/** The gesture in flight, frozen at the press. */
type Drag =
  | { id: string; part: HandlePart; pointer: number; x0: number; y0: number; moved: boolean; mode: "translate"; axisPoint: Vec3; axisDir: Vec3; s0: number; offset0: number }
  | { id: string; part: HandlePart; pointer: number; x0: number; y0: number; moved: boolean; mode: "rotate"; centre: Vec3; radius: number; grab: Vec3; normal0: Vec3 };

/** Pointer gestures on the handles of one viewport (listen before the navigator: `wireInput`). */
export class GizmoInteractor {
  private readonly host: GizmoHost;
  private drag: Drag | null = null;
  /** the pointer whose capture the drag holds */
  private captured: number | null = null;
  private cursor = "";
  private readonly off: (() => void)[] = [];

  constructor(host: GizmoHost) {
    this.host = host;
    const on = (type: string, fn: (e: PointerEvent) => void) => {
      const listener = fn as unknown as (e: globalThis.Event) => void;
      host.element.addEventListener(type, listener);
      this.off.push(() => host.element.removeEventListener(type, listener));
    };
    on("pointerdown", (e) => this.onDown(e));
    on("pointermove", (e) => this.onMove(e));
    on("pointerup", (e) => this.onUp(e));
    // The release may never come (a lost press, a capture taken away): the drag must not outlive it.
    // A captured drag gets its release wherever the pointer is, so only an uncaptured one ends on leaving.
    on("pointerleave", () => {
      if (this.captured === null) this.endDrag();
      if (!this.drag) this.host.leave();
    });
    on("pointercancel", () => this.endDrag());
    on("lostpointercapture", () => {
      this.captured = null;
      this.endDrag();
    });
  }

  /** A gizmo gesture is in flight. */
  get dragging(): boolean {
    return this.drag !== null;
  }

  /** The gesture in flight, if any (for tests and the capture). */
  get mode(): GizmoMode | null {
    return this.drag?.mode ?? null;
  }

  dispose(): void {
    for (const f of this.off.splice(0)) f();
    this.endDrag();
  }

  private claim(e: PointerEvent): void {
    e.stopImmediatePropagation();
    e.preventDefault();
  }

  private onDown(e: PointerEvent): void {
    if (e.button !== 0 || isSelectAdd(e) || this.drag) return;
    if (this.host.chromeAt(e.clientX, e.clientY)) return;
    const hit = this.host.hit(e.clientX, e.clientY);
    if (!hit) return; // a miss: untouched, the navigator and the pick see it as before
    const plane = this.host.plane(hit.id);
    if (!plane) return;
    const ray = this.host.rayAt(e.clientX, e.clientY);
    const base = { id: hit.id, part: hit.part, pointer: e.pointerId, x0: e.clientX, y0: e.clientY, moved: false };
    if (hit.mode === "rotate") {
      // The pivot and the grabbed point are frozen at the press: re-deriving them from the moving plane would walk them sideways.
      const d: Vec3 = plane.flipped ? [-plane.normal[0], -plane.normal[1], -plane.normal[2]] : [...plane.normal];
      const grab = spherePoint(hit.anchor, hit.radius, ray) ?? along(hit.anchor, d, hit.radius);
      this.drag = { ...base, mode: "rotate", centre: hit.anchor, radius: hit.radius, grab, normal0: [...plane.normal] };
    } else {
      // Floored: a press that hit always becomes a drag, near face-on too (Qt S2 review C1).
      const s0 = axisParam(hit.anchor, plane.normal, ray, DRAG_MIN_SEPARATION)!;
      this.drag = { ...base, mode: "translate", axisPoint: hit.anchor, axisDir: [...plane.normal], s0, offset0: plane.offset };
    }
    this.claim(e);
    this.host.dragging({ id: hit.id, part: hit.part, moved: false });
    try {
      this.host.element.setPointerCapture(e.pointerId);
      this.captured = e.pointerId;
    } catch {
      // The pointer is already gone: the drag runs uncaptured, and leaving the canvas ends it.
    }
  }

  private onMove(e: PointerEvent): void {
    const d = this.drag;
    if (!d) return this.hover(e.clientX, e.clientY);
    if (e.pointerId !== d.pointer) return;
    this.claim(e);
    if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) <= CLICK_SLOP_PX) return;
    if (!d.moved) {
      d.moved = true;
      this.host.dragging({ id: d.id, part: d.part, moved: true });
    }
    const plane = this.host.plane(d.id);
    // The plane went away mid-drag (deleted from the panel, the file closed): the gesture ends with it.
    if (!plane) return this.endDrag();
    const ray = this.host.rayAt(e.clientX, e.clientY);
    const event = this.eventFor(d, ray);
    if (!event) return;
    try {
      this.host.dispatch(event);
    } catch (err) {
      // A raise ends the gesture: no half-applied drag keeps following the cursor.
      this.endDrag();
      throw err;
    }
  }

  /** The one event a move makes: the offset (translate) or the whole pose (rotate). */
  private eventFor(d: Drag, ray: Ray): Event | null {
    if (d.mode === "translate") {
      const s = axisParam(d.axisPoint, d.axisDir, ray, DRAG_MIN_SEPARATION)!;
      return { type: "setClipOffset", id: d.id, offset: d.offset0 + (s - d.s0) };
    }
    const p = spherePoint(d.centre, d.radius, ray);
    if (!p) return null;
    // The trackball's swing from the grabbed point to the cursor's, applied to the normal at the press; a press on
    // the knob along the arrow makes the arrow follow the cursor, as the tip did. A degenerate swing (a non-finite
    // ray, the cursor through the pivot) reaches the reducer as a zero normal, which it refuses, keeping the pose.
    const normal = swing(d.normal0, sub(d.grab, d.centre), sub(p, d.centre)) ?? ([0, 0, 0] as Vec3);
    // Through the frozen anchor: the plane pivots there, not about the world origin.
    return { type: "setClipPose", id: d.id, normal, offset: dot(d.centre, normal) };
  }

  private onUp(e: PointerEvent): void {
    const d = this.drag;
    if (!d || e.pointerId !== d.pointer) return;
    this.claim(e);
    this.endDrag();
    // A press and release within the slop is a click: the model under the handle is picked through it.
    if (!d.moved) this.host.select(e.clientX, e.clientY, selectModeOf(e));
  }

  private endDrag(): void {
    const had = this.drag !== null;
    this.drag = null;
    if (had) this.host.dragging(null);
    const id = this.captured;
    if (id === null) return;
    this.captured = null;
    try {
      this.host.element.releasePointerCapture(id);
    } catch {
      // The browser already released it (the pointer went away).
    }
  }

  private hover(x: number, y: number): void {
    // Chrome over the point (the legend, a panel) hides the canvas there: the pointer has left the handles.
    const overChrome = this.host.chromeAt(x, y);
    if (overChrome) this.host.leave();
    const hit = overChrome ? null : this.host.hover(x, y);
    const style = this.host.element.style;
    if (!style) return;
    const cursor = hit ? (hit.mode === "rotate" ? "grab" : "move") : "";
    if (cursor === this.cursor) return;
    this.cursor = cursor;
    style.cursor = cursor;
  }
}
