// The building overlay (ADR 0143 D6, S4; design brief §3.4): the grid lines,
// their bubbles and the level tags over a building view, or over the full
// model while the Building card's Show grid is on. Hidden without a
// registration (D1): no line in the scene and the layer not displayed, so a
// model with no `/building` renders as it did before S4.
//
// Lines are drawn in three.js, in the model's scene and depth-tested like the
// model: grid lines 1 px dashed 12 / 4 `gridLine` (the dash held in CSS px:
// exact in an orthographic view, at the orbit target's depth in a perspective
// one), level lines and the level rule 1 px `levelLine`. Over the full model
// they are cut by the section planes like the model. In a building view they
// are the view's own datums (a story's or a plan's grids, an elevation's
// crossing grids and levels), which lie on or past the cut's own planes, so
// the view's cut never removes them (§3.4.1); a section plane still does
// (renderer/clip.ts `userPlanes`, ruling on #3396). A label whose point is
// cut away is not drawn. A line runs its overshoot past each end in CSS px,
// so its world ends are moved every frame.
//
// Bubbles and tags are SVG in `#building-overlay`, inside the viewport's host
// (so a `data-still-chrome="model"` still shows them, §3.4.1), laid out in
// CSS px each rendered frame by `overlayLayout`, a pure function of the
// projection, the free canvas and the text widths, so one camera and one
// state give one still (§3.4.4). A bubble is tangent to its line 10 px past
// the line's end; it slides inward along the line into the free canvas
// (gizmo.ts `freeRectOf`: the canvas the cards leave, with 8 px clearance) or
// is not drawn; labels are placed by priority (selected, hovered, a family's
// first and last line and the base and top level, the rest), a bubble that
// collides steps out once 26 px along its line with a dashed leader, and is
// hidden if it still collides; a tag that collides is hidden. While the
// camera tweens, the kept set is frozen and only positions move.

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { signed } from "../panels/building.ts";
import type { Box } from "../state/clip.ts";
import type { BuildingLevel } from "../model/types.ts";
import type { BuildingState, BuildingView, Vec3 } from "../state/types.ts";
import { themeTokens, type ThemeMode, type ThemeTokens } from "../theme/tokens.ts";
import type { SectionClip } from "./clip.ts";
import { parseColour, tracePolygon, type Rect } from "./gizmo.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;
type Px = [number, number];
type Seg = [Vec3, Vec3];

/** The overlay's sizes, CSS px (§3.4.2, §3.4.3, §3.4.4). */
export const OVERLAY = {
  /** grid line width, dash and gap; the hovered line's width */
  line: 1,
  dash: 12,
  gap: 4,
  hotLine: 1.5,
  /** a grid line runs this far past its end before its bubble */
  overshoot: 10,
  /** a level line's overshoot (an elevation), the level rule's tick */
  levelOvershoot: 12,
  /** an elevation's level line starts this far left of the screen-leftmost crossing grid line (maintainer ruling on #3396) */
  levelPastGrid: 24,
  ruleTick: 8,
  /** the bubble: radius (Ø 22 outside its stroke), stroke, the hovered or selected stroke, a pill's text padding */
  bubbleR: 11,
  bubbleStroke: 1.25,
  bubbleStrokeHot: 2,
  pillPad: 6,
  /** names longer than this are pills */
  circleChars: 3,
  /** a bubble stays this far inside the canvas's edge (the free canvas already keeps it from the cards); it slides at most this far to get there */
  inset: 8,
  slideMax: 120,
  /** a colliding bubble steps out this far along its line; the gap two labels keep */
  stepOut: 26,
  labelGap: 2,
  /** the label font size */
  font: 12,
  /** the level tag: the ▽ point this far past the line's end, 8 wide × 7 tall, the name 4 px after it, the elevation 6 px after the name */
  tagGlyphPast: 6,
  tagTriWide: 8,
  tagTriTall: 7,
  tagNameGap: 4,
  tagElevGap: 6,
  tagPadX: 6,
  tagH: 18,
  tagR: 4,
} as const;

/** One grid line the overlay draws, in world coordinates; `ends` says where its bubbles go. */
interface OverlayGrid {
  name: string;
  family: string;
  a: Vec3;
  b: Vec3;
  /** both ends (a plan, a story, the full model), or only `b`, the top (an elevation's crossing lines) */
  ends: "both" | "top";
  selected: boolean;
  /** the first or last drawn line of its family (§3.4.4 priority) */
  end: boolean;
  /** its family's index in registration order, then its own row: the placing order */
  familyIndex: number;
  row: number;
}

/** One level the overlay labels. */
interface OverlayLevel {
  name: string;
  elevation: number;
  selected: boolean;
  /** the base or the top level drawn (§3.4.4 priority) */
  end: boolean;
}

/** How the levels show (§3.4.3's table). */
type OverlayLevels =
  | { kind: "none" }
  | { kind: "rule"; levels: OverlayLevel[]; box: Box }
  | { kind: "traces"; traces: { level: OverlayLevel; poly: Vec3[] }[] }
  | { kind: "lines"; lines: { level: OverlayLevel; a: Vec3; b: Vec3 }[] };

/** What the overlay draws for one state, in world coordinates. */
export interface OverlayGeometry {
  /** the view's own datums: never cut by the view's own cut, only by the section planes (§3.4.1; ruling on #3396) */
  exempt: boolean;
  grids: OverlayGrid[];
  levels: OverlayLevels;
}

const fail = (what: string): never => {
  throw new Error(`building overlay: ${what}`);
};

/** Where two plan segments cross, as the parameter along the first, or null when they do not cross within both. */
export function segmentCross(a0: readonly number[], a1: readonly number[], b0: readonly number[], b1: readonly number[]): number | null {
  const rx = a1[0]! - a0[0]!, ry = a1[1]! - a0[1]!, sx = b1[0]! - b0[0]!, sy = b1[1]! - b0[1]!;
  const den = rx * sy - ry * sx;
  const scale = Math.hypot(rx, ry) * Math.hypot(sx, sy);
  if (!(scale > 0) || Math.abs(den) <= 1e-12 * scale) return null;
  const qx = b0[0]! - a0[0]!, qy = b0[1]! - a0[1]!;
  const t = (qx * sy - qy * sx) / den, u = (qx * ry - qy * rx) / den;
  const e = 1e-9;
  return t >= -e && t <= 1 + e && u >= -e && u <= 1 + e ? t : null;
}

/**
 * The overlay of `view` (null: the full model, drawn only with `showGrid`)
 * over the registration `b` and the reference model's box (§3.4.2 and
 * §3.4.3's tables), or null when nothing is shown.
 */
export function overlayGeometry(view: BuildingView | null, showGrid: boolean, b: Ready, box: Box): OverlayGeometry | null {
  if (view === null && !showGrid) return null;
  const reg = b.registration;
  const families: string[] = [];
  for (const g of reg.grids) if (!families.includes(g.family)) families.push(g.family);
  const ends = (out: OverlayGrid[]): OverlayGrid[] => {
    for (const f of families) {
      const of = out.filter((g) => g.family === f);
      if (of.length) of[0]!.end = of.at(-1)!.end = true;
    }
    return out;
  };
  const flat = (z: number): OverlayGrid[] =>
    ends(reg.grids.map((g, i) => ({ name: g.name, family: g.family, a: [g.p0[0], g.p0[1], z], b: [g.p1[0], g.p1[1], z], ends: "both", selected: false, end: false, familyIndex: families.indexOf(g.family), row: i })));
  const level = (l: BuildingLevel, selected: boolean, end: boolean): OverlayLevel => ({ name: l.name, elevation: l.elevation, selected, end });

  if (view === null) {
    // The full model: every line at the lowest level, and the level rule.
    const n = reg.levels.length;
    const grids = flat(reg.levels[0]?.elevation ?? box.lo[2]);
    return { exempt: false, grids, levels: n ? { kind: "rule", box, levels: reg.levels.map((l, i) => level(l, false, i === 0 || i === n - 1)) } : { kind: "none" } };
  }
  if (view.plan !== null) {
    // A plan: every line at the slab's top plane, above everything the slab keeps; no level line.
    const l = reg.levels.find((x) => x.name === view.plan) ?? fail(`no level ${JSON.stringify(view.plan)}`);
    if (view.depth === null) fail("a plan with no depth");
    return { exempt: true, grids: flat(l.elevation + view.offset + view.depth!), levels: { kind: "none" } };
  }
  const st = view.story !== null ? (b.stories[view.story - 1] ?? fail(`no story ${view.story}`)) : null;
  if (view.grid === null) {
    // A story band: every line at the band's floor, the two level traces (§3.2) tagged.
    if (!st) return fail("a view with no part");
    const traces = [st.bottom, st.top].map((l) => ({ level: level(l, true, true), poly: tracePolygon([0, 0, 1], l.elevation, box) })).filter((t) => t.poly.length >= 3);
    return { exempt: true, grids: flat(st.bottom.elevation), levels: { kind: "traces", traces } };
  }
  // An elevation (or a box): the lines of other families crossing it, vertical on the slab's near face, and its levels.
  const g = reg.grids.find((x) => x.name === view.grid) ?? fail(`no grid line ${JSON.stringify(view.grid)}`);
  if (view.depth === null) fail("an elevation with no depth");
  const dx = g.p1[0] - g.p0[0], dy = g.p1[1] - g.p0[1], m = Math.hypot(dx, dy);
  const n: [number, number] = [-dy / m, dx / m];
  // The camera stands on −n (+n on the other side), so the near face is the slab's face on that side.
  const near = view.offset - (view.otherSide ? -1 : 1) * view.depth!;
  const q0: [number, number] = [g.p0[0] + near * n[0], g.p0[1] + near * n[1]];
  const q1: [number, number] = [g.p1[0] + near * n[0], g.p1[1] + near * n[1]];
  const drawn = st ? [st.bottom, st.top] : reg.levels;
  let zLo = drawn[0]?.elevation ?? box.lo[2], zHi = drawn.at(-1)?.elevation ?? box.hi[2];
  if (!(zHi > zLo)) [zLo, zHi] = [Math.min(zLo, box.lo[2]), Math.max(zHi, box.hi[2])];
  const crossing: OverlayGrid[] = [];
  reg.grids.forEach((h, i) => {
    if (h.family === g.family || segmentCross(g.p0, g.p1, h.p0, h.p1) === null) return;
    // Where h meets the near face's line (h is not parallel to g: it crosses it).
    const t = segmentCross(q0, q1, h.p0, h.p1) ?? lineParam(q0, q1, h.p0, h.p1);
    if (t === null) return;
    const x = q0[0] + t * (q1[0] - q0[0]), y = q0[1] + t * (q1[1] - q0[1]);
    crossing.push({ name: h.name, family: h.family, a: [x, y, zLo], b: [x, y, zHi], ends: "top", selected: false, end: false, familyIndex: families.indexOf(h.family), row: i });
  });
  const lines = drawn.map((l, i) => ({ level: level(l, st !== null, i === 0 || i === drawn.length - 1), a: [q0[0], q0[1], l.elevation] as Vec3, b: [q1[0], q1[1], l.elevation] as Vec3 }));
  return { exempt: true, grids: ends(crossing), levels: lines.length ? { kind: "lines", lines } : { kind: "none" } };
}

/** The parameter along a0→a1 where it meets the infinite line through b0, b1; null when parallel. */
function lineParam(a0: readonly number[], a1: readonly number[], b0: readonly number[], b1: readonly number[]): number | null {
  const rx = a1[0]! - a0[0]!, ry = a1[1]! - a0[1]!, sx = b1[0]! - b0[0]!, sy = b1[1]! - b0[1]!;
  const den = rx * sy - ry * sx;
  if (Math.abs(den) <= 1e-12 * Math.hypot(rx, ry) * Math.hypot(sx, sy)) return null;
  return ((b0[0]! - a0[0]!) * sy - (b0[1]! - a0[1]!) * sx) / den;
}

// ---- the screen layout ------------------------------------------------------------

/** What a layout is made for: the projection (CSS px, y down; null behind the eye), the free canvas, and the text widths. */
export interface OverlayFrame {
  project: (p: Vec3) => Px | null;
  free: Rect;
  /** the canvas, CSS px: a bubble keeps 8 px inside its edge */
  size: [number, number];
  measure: (text: string, weight: number) => number;
  /**
   * Whether a world point is cut away by the planes that cut the lines it would label: every plane over the full
   * model, the section planes alone for a view's datums (ruling on #3396). A label on a cut-away point is not drawn.
   */
  clipped: (p: Vec3) => boolean;
}

/** A label not drawn this frame, and why (§3.4.2, §3.4.4): the tests and the harness read it. */
interface OverlayMissing {
  key: string;
  why: "end-on" | "outside" | "clipped" | "slide" | "collision" | "frozen";
}

export interface BubbleLayout {
  key: string;
  name: string;
  /** the centre and the outer width (22, or a pill's text + 12) */
  c: Px;
  w: number;
  selected: boolean;
  hovered: boolean;
  /** the dashed leader from where the bubble stood to where it stepped out to */
  leader: [Px, Px] | null;
}

interface TagLayout {
  key: string;
  name: string;
  elevation: string;
  /** the line's end the tag hangs on */
  at: Px;
  selected: boolean;
  pill: Rect;
  /** the ▽: its two top corners and its point (on the line) */
  glyph: [Px, Px, Px];
  nameX: number;
  elevX: number;
}

export interface OverlayLayout {
  /** the world segments drawn this frame, overshoot included */
  grid: Seg[];
  hot: Seg[];
  level: Seg[];
  /** the level rule's ticks */
  ticks: [Px, Px][];
  bubbles: BubbleLayout[];
  tags: TagLayout[];
  /** the labels kept, each with whether it stepped out: what a tween freezes */
  kept: Map<string, boolean>;  /** the labels not drawn, and why */
  missing: OverlayMissing[];
}

const unit2 = (x: number, y: number): Px => {
  const m = Math.hypot(x, y);
  return m > 0 ? [x / m, y / m] : [0, 0];
};

/** How far a bubble of outer half-width `hw` (a stadium of radius 11) reaches from its centre along the unit `u`. */
export function bubbleReach(hw: number, u: Px): number {
  const r = OVERLAY.bubbleR, l = Math.max(0, hw - r);
  const ax = Math.abs(u[0]), ay = Math.abs(u[1]);
  if (l === 0) return r;
  if (ay > 1e-12 && (r * ax) / ay <= l) return r / ay;
  return ax * l + Math.sqrt(Math.max(0, r * r - l * l * ay * ay));
}

/** The bubble's outer width for `name` (§3.4.2: a circle up to 3 characters, else a pill of the text + 12). */
function bubbleWidth(name: string, weight: number, measure: OverlayFrame["measure"]): number {
  return name.length > OVERLAY.circleChars ? Math.max(2 * OVERLAY.bubbleR, Math.round(measure(name, weight)) + 2 * OVERLAY.pillPad) : 2 * OVERLAY.bubbleR;
}

/** Whether the screen segment a-b has any part inside `r` (Liang–Barsky). */
function segmentInRect(a: Px, b: Px, r: Rect): boolean {
  let t0 = 0, t1 = 1;
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const edges: [number, number][] = [[-dx, a[0] - r.left], [dx, r.right - a[0]], [-dy, a[1] - r.top], [dy, r.bottom - a[1]]];
  for (const [p, q] of edges) {
    if (p === 0) {
      if (q < 0) return false;
      continue;
    }
    const t = q / p;
    if (p < 0) t0 = Math.max(t0, t);
    else t1 = Math.min(t1, t);
    if (t0 > t1) return false;
  }
  return true;
}

/** A level tag hung on the line end `at` (§3.4.3): the ▽, the name, the elevation, and the pill behind them. */
function tagAt(key: string, l: OverlayLevel, at: Px, measure: OverlayFrame["measure"]): TagLayout {
  const o = OVERLAY;
  const gx = at[0] + o.tagGlyphPast;
  const glyph: [Px, Px, Px] = [[gx - o.tagTriWide / 2, at[1] - o.tagTriTall], [gx + o.tagTriWide / 2, at[1] - o.tagTriTall], [gx, at[1]]];
  const elevation = signed(l.elevation);
  const nameX = gx + o.tagTriWide / 2 + o.tagNameGap;
  const elevX = nameX + Math.round(measure(l.name, l.selected ? 700 : 600)) + o.tagElevGap;
  const right = elevX + Math.round(measure(elevation, 400)) + o.tagPadX;
  return { key, name: l.name, elevation, at, selected: l.selected, glyph, nameX, elevX, pill: { left: at[0], right, top: at[1] - o.tagH / 2, bottom: at[1] + o.tagH / 2 } };
}

/** A world segment and how its ends look on screen: the pixels, the outward screen directions, and world units per px along it. */
interface Ends {
  A: Px;
  B: Px;
  ua: Px;
  ub: Px;
  /** world units per px along the line at each end */
  ka: number;
  kb: number;
  dir: Vec3;
}

function endsOf(a: Vec3, b: Vec3, project: OverlayFrame["project"]): Ends | null {
  const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  if (!(len > 0)) return null;
  const dir: Vec3 = [(b[0] - a[0]) / len, (b[1] - a[1]) / len, (b[2] - a[2]) / len];
  const eps = 1e-3 * len;
  const A = project(a), B = project(b);
  const Ae = project([a[0] - eps * dir[0], a[1] - eps * dir[1], a[2] - eps * dir[2]]);
  const Be = project([b[0] + eps * dir[0], b[1] + eps * dir[1], b[2] + eps * dir[2]]);
  if (!A || !B || !Ae || !Be) return null;
  const pa = Math.hypot(Ae[0] - A[0], Ae[1] - A[1]), pb = Math.hypot(Be[0] - B[0], Be[1] - B[1]);
  // Seen end-on (under a pixel across the whole line): no overshoot and no bubble.
  if (Math.hypot(B[0] - A[0], B[1] - A[1]) < 1 || !(pa > 0) || !(pb > 0)) return null;
  return { A, B, ua: unit2(Ae[0] - A[0], Ae[1] - A[1]), ub: unit2(Be[0] - B[0], Be[1] - B[1]), ka: eps / pa, kb: eps / pb, dir };
}

/** `a`-`b` run `pa` and `pb` CSS px past its ends (a negative run pulls the end in). */
function extended(a: Vec3, b: Vec3, e: Ends | null, pa: number, pb: number): Seg {
  if (!e) return [a, b];
  const sa = pa * e.ka, sb = pb * e.kb, d = e.dir;
  return [[a[0] - sa * d[0], a[1] - sa * d[1], a[2] - sa * d[2]], [b[0] + sb * d[0], b[1] + sb * d[1], b[2] + sb * d[2]]];
}

interface Candidate {
  key: string;
  cls: number;
  kind: 0 | 1;
  order: number[];
  /** a bubble: where it stands after any slide, where it steps out to, its rect, its tangent point, and what placing it trims */
  bubble?: { b: Omit<BubbleLayout, "leader">; rect: (c: Px) => Rect; step: Px; tangent: (c: Px) => Px; fits: (c: Px) => boolean; placed: () => void };
  /** a tag, after any slide, and what placing it trims */
  tag?: { t: TagLayout; placed: () => void };
}

/**
 * Lay the overlay out for one frame. `hovered` names the grid line the card
 * hovers; `frozen` is the kept set to hold (a camera tween in flight), or
 * null to place by the rules.
 */
export function overlayLayout(g: OverlayGeometry, f: OverlayFrame, hovered: string | null, frozen: ReadonlyMap<string, boolean> | null): OverlayLayout {
  const o = OVERLAY;
  const F = f.free;
  const out: OverlayLayout = { grid: [], hot: [], level: [], ticks: [], bubbles: [], tags: [], kept: new Map(), missing: [] };
  const cands: Candidate[] = [];
  // Inside the free canvas (which keeps 8 px from every card), and 8 px inside the canvas's own edge.
  const inFree = (r: Rect) => r.left >= F.left && r.right <= F.right && r.top >= F.top && r.bottom <= F.bottom;
  const bubbleFits = (r: Rect) => inFree(r) && r.left >= o.inset && r.top >= o.inset && r.right <= f.size[0] - o.inset && r.bottom <= f.size[1] - o.inset;
  const bubbleRect = (c: Px, w: number): Rect => ({ left: c[0] - w / 2, right: c[0] + w / 2, top: c[1] - o.bubbleR, bottom: c[1] + o.bubbleR });

  // The grid lines: each end's bubble a candidate; a bubble that slid inward pulls its line's overshoot back to it.
  const lines: { line: OverlayGrid; e: Ends | null; hot: boolean; pull: [number, number] }[] = [];
  for (const line of g.grids) {
    const e = endsOf(line.a, line.b, f.project);
    const hot = line.name === hovered;
    const info = { line, e, hot, pull: [0, 0] as [number, number] };
    lines.push(info);
    const which = line.ends === "both" ? [0, 1] : [1];
    const miss = (why: OverlayMissing["why"]) => which.forEach((k) => out.missing.push({ key: `b:${line.name}:${k}`, why }));
    // A line seen end-on, or wholly outside the free canvas, draws no bubble.
    if (!e) {
      miss("end-on");
      continue;
    }
    if (!segmentInRect(e.A, e.B, F)) {
      miss("outside");
      continue;
    }
    const weight = line.selected ? 700 : 600;
    const w = bubbleWidth(line.name, weight, f.measure);
    for (const k of which) {
      const key = `b:${line.name}:${k}`;
      // A bubble whose end the cut removed is not drawn (its line is cut there too).
      if (f.clipped(k === 0 ? line.a : line.b)) {
        out.missing.push({ key, why: "clipped" });
        continue;
      }
      const [E, u] = k === 0 ? [e.A, e.ua] : [e.B, e.ub];
      const reach = bubbleReach(w / 2, u);
      // Tangent to the line's end, overshoot past the projected endpoint.
      const tip: Px = [E[0] + o.overshoot * u[0], E[1] + o.overshoot * u[1]];
      const fits = (c: Px) => bubbleFits(bubbleRect(c, w));
      let c: Px | null = null, slid = 0;
      // Outside the free canvas, it slides inward along its line, at most 120 px.
      for (let s = 0; s <= o.slideMax; s++) {
        const at: Px = [Math.round(tip[0] + (reach - s) * u[0]), Math.round(tip[1] + (reach - s) * u[1])];
        if (fits(at)) {
          [c, slid] = [at, s];
          break;
        }
      }
      if (!c) {
        out.missing.push({ key, why: "slide" });
        continue;
      }
      cands.push({
        key,
        cls: line.selected ? 0 : hot ? 1 : line.end ? 2 : 3,
        kind: 0,
        order: [line.familyIndex, line.row, k],
        bubble: {
          b: { key, name: line.name, c, w, selected: line.selected, hovered: hot },
          rect: (p) => bubbleRect(p, w),
          step: [Math.round(c[0] + o.stepOut * u[0]), Math.round(c[1] + o.stepOut * u[1])],
          tangent: (p) => [p[0] - reach * u[0], p[1] - reach * u[1]],
          fits,
          placed: () => {
            info.pull[k] = slid;
          },
        },
      });
    }
  }

  const levels = g.levels;
  /**
   * The tags hang at their lines' right ends; outside the free canvas they slide left along their lines, at most
   * 120 px, as a bubble does (§3.4.4 rule 1). A column of tags slides together, by the most any of them needs, so
   * it stays aligned; a tag that cannot fit is dropped alone.
   */
  const hung: { l: OverlayLevel; i: number; at: Px; slid: (s: number) => void }[] = [];
  const tagCand = (l: OverlayLevel, i: number, at: Px, slid: (s: number) => void = () => {}) => hung.push({ l, i, at, slid });
  const hangTags = () => {
    const tagAtSlide = (h: (typeof hung)[number], s: number) => tagAt(`t:${h.l.name}`, h.l, [Math.round(h.at[0] - s), Math.round(h.at[1])], f.measure);
    const need = hung.map((h) => {
      for (let s = 0; s <= o.slideMax; s++) if (bubbleFits(tagAtSlide(h, s).pill)) return s;
      return null;
    });
    const common = Math.max(0, ...need.filter((s): s is number => s !== null));
    hung.forEach((h, k) => {
      const key = `t:${h.l.name}`;
      if (need[k] === null) return void out.missing.push({ key, why: "slide" });
      const s = bubbleFits(tagAtSlide(h, common).pill) ? common : need[k]!;
      cands.push({ key, cls: h.l.selected ? 0 : h.l.end ? 2 : 3, kind: 1, order: [h.l.elevation, h.i], tag: { t: tagAtSlide(h, s), placed: () => h.slid(s) } });
    });
  };
  const levelLines: { a: Vec3; b: Vec3; e: Ends | null; right: 0 | 1; pull: number; left: number }[] = [];
  if (levels.kind === "rule") {
    // The level rule: the reference box's vertical edge that projects furthest to screen-right, 8 px ticks to the right.
    const b = levels.box, ls = levels.levels;
    const z0 = ls[0]!.elevation, z1 = ls.at(-1)!.elevation;
    let best: [number, number] | null = null, bestX = -Infinity;
    for (const x of [b.lo[0], b.hi[0]]) {
      for (const y of [b.lo[1], b.hi[1]]) {
        const p = f.project([x, y, (z0 + z1) / 2]);
        if (p && p[0] > bestX + 1e-9) [best, bestX] = [[x, y], p[0]];
      }
    }
    if (best) {
      if (z1 > z0) out.level.push([[best[0], best[1], z0], [best[0], best[1], z1]]);
      ls.forEach((l, i) => {
        const w: Vec3 = [best![0], best![1], l.elevation];
        // A level whose point on the rule is cut away draws no tick and no tag.
        if (f.clipped(w)) return void out.missing.push({ key: `t:${l.name}`, why: "clipped" });
        const p = f.project(w);
        if (!p) return;
        const end: Px = [p[0] + o.ruleTick, p[1]];
        out.ticks.push([p, end]);
        tagCand(l, i, end);
      });
    }
  } else if (levels.kind === "traces") {
    // A story band: each trace's screen-rightmost corner.
    levels.traces.forEach((t, i) => {
      const pts = t.poly.flatMap((w) => {
        const p = f.project(w);
        return p ? [{ w, p }] : [];
      });
      if (!pts.length) return;
      const right = pts.reduce((a, q) => (q.p[0] > a.p[0] + 1e-9 ? q : a));
      if (f.clipped(right.w)) return void out.missing.push({ key: `t:${t.level.name}`, why: "clipped" });
      tagCand(t.level, i, right.p);
    });
  } else if (levels.kind === "lines") {
    // An elevation: each level a horizontal line across the drawing, its tag 12 px past its right end. Its left end
    // stops 24 px past the screen-leftmost crossing grid line, or with no crossing line, 12 px past its own end.
    levels.lines.forEach((ln, i) => {
      const e = endsOf(ln.a, ln.b, f.project);
      const info = { a: ln.a, b: ln.b, e, right: 1 as 0 | 1, pull: 0, left: o.levelOvershoot as number };
      levelLines.push(info);
      if (!e) return;
      const ea: Px = [e.A[0] + o.levelOvershoot * e.ua[0], e.A[1] + o.levelOvershoot * e.ua[1]];
      const eb: Px = [e.B[0] + o.levelOvershoot * e.ub[0], e.B[1] + o.levelOvershoot * e.ub[1]];
      info.right = eb[0] > ea[0] ? 1 : 0;
      // The crossing lines' distances along the level line from a (world; the lines are vertical, the level horizontal).
      const along = g.grids.map((h) => (h.a[0] - ln.a[0]) * e.dir[0] + (h.a[1] - ln.a[1]) * e.dir[1] + (h.a[2] - ln.a[2]) * e.dir[2]);
      if (along.length) {
        const len = Math.hypot(ln.b[0] - ln.a[0], ln.b[1] - ln.a[1], ln.b[2] - ln.a[2]);
        info.left = info.right ? o.levelPastGrid - Math.min(...along) / e.ka : o.levelPastGrid - (len - Math.max(...along)) / e.kb;
      }
      if (f.clipped(info.right ? ln.b : ln.a)) return void out.missing.push({ key: `t:${ln.level.name}`, why: "clipped" });
      // A tag that slid in pulls its line's right end back to it.
      tagCand(ln.level, i, info.right ? eb : ea, (s) => (info.pull = s));
    });
  }

  hangTags();

  // Priority (§3.4.4): selected > hovered > family ends (base, top) > the rest; bubbles before tags in a class; then family and line order (tags bottom up).
  cands.sort((a, b) => a.cls - b.cls || a.kind - b.kind || cmp(a.order, b.order));
  const placed: Rect[] = [];
  const hits = (r: Rect) => placed.some((p) => r.left < p.right + o.labelGap && r.right + o.labelGap > p.left && r.top < p.bottom + o.labelGap && r.bottom + o.labelGap > p.top);
  for (const c of cands) {
    if (c.bubble) {
      const k = c.bubble;
      let at: Px | null = null, stepped = false;
      if (frozen) {
        if (!frozen.has(c.key)) {
          out.missing.push({ key: c.key, why: "frozen" });
          continue;
        }
        stepped = frozen.get(c.key)!;
        at = stepped ? k.step : k.b.c;
      } else if (!hits(k.rect(k.b.c))) at = k.b.c;
      else if (k.fits(k.step) && !hits(k.rect(k.step))) [at, stepped] = [k.step, true];
      if (!at) {
        out.missing.push({ key: c.key, why: "collision" });
        continue;
      }
      placed.push(k.rect(at));
      k.placed();
      out.kept.set(c.key, stepped);
      out.bubbles.push({ ...k.b, c: at, leader: stepped ? [k.tangent(k.b.c), k.tangent(at)] : null });
    } else if (c.tag) {
      const t = c.tag.t;
      const why = frozen ? (frozen.has(c.key) ? null : "frozen") : hits(t.pill) ? "collision" : null;
      if (why) {
        out.missing.push({ key: c.key, why });
        continue;
      }
      placed.push(t.pill);
      c.tag.placed();
      out.kept.set(c.key, false);
      out.tags.push(t);
    }
  }
  for (const { a, b, e, right, pull, left } of levelLines) {
    const half = e ? 0.45 * Math.hypot(e.B[0] - e.A[0], e.B[1] - e.A[1]) : 0;
    const run = Math.max(o.levelOvershoot - pull, -half), start = Math.max(left, -half);
    out.level.push(extended(a, b, e, right ? start : run, right ? run : start));
  }
  // The lines, each end run its overshoot past the endpoint, or pulled back to the bubble that slid onto it.
  for (const { line, e, hot, pull } of lines) {
    const half = e ? 0.45 * Math.hypot(e.B[0] - e.A[0], e.B[1] - e.A[1]) : 0;
    const run = (k: 0 | 1) => Math.max(o.overshoot - pull[k], -half);
    (hot ? out.hot : out.grid).push(extended(line.a, line.b, e, run(0), run(1)));
  }
  return out;
}

const cmp = (a: readonly number[], b: readonly number[]): number => {
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i]! - b[i]!;
  return a.length - b.length;
};

// ---- the drawing ------------------------------------------------------------------

const SVG = "http://www.w3.org/2000/svg";
const NO_RAYCAST = (): void => {};
/** Text widths before a font has loaded, and outside a DOM: an estimate, never cached. */
const ESTIMATE_PX = 6.5;

/** One set of fat lines: a width, solid or dashed. */
class Lines {
  readonly mat: LineMaterial;
  readonly obj: LineSegments2;
  private key = "";

  constructor(width: number, dashed: boolean) {
    this.mat = new LineMaterial({ linewidth: width, worldUnits: false, transparent: true, dashed });
    this.obj = new LineSegments2(new LineSegmentsGeometry(), this.mat);
    this.obj.raycast = NO_RAYCAST;
    this.obj.visible = false;
  }

  set(segs: readonly Seg[]): void {
    const key = JSON.stringify(segs);
    if (key === this.key) return;
    this.key = key;
    this.obj.geometry.dispose();
    const g = new LineSegmentsGeometry();
    if (segs.length) g.setPositions(segs.flatMap(([a, b]) => [...a, ...b]));
    this.obj.geometry = g;
    if (segs.length && this.mat.dashed) this.obj.computeLineDistances();
    this.obj.visible = segs.length > 0;
  }

  paint(colour: string): void {
    const c = parseColour(colour);
    this.mat.color.setRGB(c.rgb[0], c.rgb[1], c.rgb[2], THREE.SRGBColorSpace);
    this.mat.opacity = c.alpha;
  }

  dispose(): void {
    this.obj.geometry.dispose();
    this.mat.dispose();
  }
}

/** One set of the overlay's lines: grid, hovered grid, levels; `datums` cut by the section planes alone (renderer/clip.ts `userPlanes`). */
class LineSet {
  readonly group = new THREE.Group();
  readonly grid = new Lines(OVERLAY.line, true);
  readonly hot = new Lines(OVERLAY.hotLine, true);
  readonly level = new Lines(OVERLAY.line, false);

  constructor(name: string, datums: boolean) {
    this.group.name = name;
    if (datums) this.group.userData["clipUserPlanes"] = true;
    this.group.raycast = NO_RAYCAST;
    this.group.add(this.grid.obj, this.hot.obj, this.level.obj);
  }

  get all(): Lines[] {
    return [this.grid, this.hot, this.level];
  }
}

/** The overlay of one viewport: a projection of the store's building view, Show grid and the card's hover; it holds no view state. */
export class BuildingOverlay {
  /** The overlay's lines, in the model's scene: a set cut like the model, and the view's datums, cut by the section planes alone (renderer/clip.ts). */
  readonly root = new THREE.Group();
  /** The bubbles and tags, in CSS px over the canvas; null outside a DOM (Node tests). */
  readonly layer: SVGSVGElement | null;
  private readonly cut = new LineSet("building-overlay-cut", false);
  private readonly kept = new LineSet("building-overlay-datums", true);
  private readonly draw: SVGGElement | null;
  private readonly probe: SVGTextElement | null;
  private geom: OverlayGeometry | null = null;
  private hovered: string | null = null;
  private tokens: ThemeTokens = themeTokens("dark");
  private key = "";
  private frozen: Map<string, boolean> | null = null;
  /** the on-plane band for a label's point (1e-6 of the reference box's diagonal, as a pick's) */
  private tol = 0;
  private readonly widths = new Map<string, number>();
  /** The last frame's layout (the harness and the tests read it); null while nothing is shown. */
  last: OverlayLayout | null = null;

  constructor() {
    this.root.name = "building-overlay";
    this.root.raycast = NO_RAYCAST;
    this.root.add(this.cut.group, this.kept.group);
    if (typeof document === "undefined") {
      this.layer = this.draw = this.probe = null;
    } else {
      this.layer = document.createElementNS(SVG, "svg");
      this.layer.id = "building-overlay";
      this.layer.setAttribute("aria-hidden", "true");
      // Not displayed until something is drawn: a model with no registration looks exactly as it did before S4.
      this.layer.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;overflow:visible;display:none";
      this.draw = document.createElementNS(SVG, "g");
      const measuring = document.createElementNS(SVG, "g");
      measuring.setAttribute("visibility", "hidden");
      this.probe = document.createElementNS(SVG, "text");
      measuring.append(this.probe);
      this.layer.append(measuring, this.draw);
    }
    this.paint();
  }

  /** Follow the store's view, Show grid, and registration against the reference model's box; true when what is drawn changed. */
  sync(view: BuildingView | null, showGrid: boolean, b: BuildingState, box: Box | null): boolean {
    const ready = b.status === "ready" ? b : null;
    const key = JSON.stringify([view, showGrid, ready?.registration ?? null, box]);
    if (key === this.key) return false;
    this.key = key;
    this.geom = ready && box ? overlayGeometry(view, showGrid, ready, box) : null;
    this.tol = box ? 1e-6 * Math.hypot(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]) : 0;
    this.frozen = null;
    return true;
  }

  /** The grid line the Building card hovers (a list row, a diagram line), or null; true when it changed. */
  setHover(name: string | null): boolean {
    if (name === this.hovered) return false;
    this.hovered = name;
    this.frozen = null;
    return this.geom !== null;
  }

  /** Whether anything is shown (the harness and the tests). */
  get shown(): boolean {
    return this.geom !== null;
  }

  setTheme(mode: ThemeMode): void {
    this.tokens = themeTokens(mode);
    this.paint();
  }

  private paint(): void {
    for (const s of [this.cut, this.kept]) {
      s.grid.paint(this.tokens.gridLine);
      s.hot.paint(this.tokens.bubbleInk);
      s.level.paint(this.tokens.levelLine);
    }
  }

  /** A text's width in CSS px, at the label font and `weight`: the SVG's own measure, cached once the fonts have loaded. */
  private measure = (text: string, weight: number): number => {
    const k = `${weight}|${text}`;
    const hit = this.widths.get(k);
    if (hit !== undefined) return hit;
    const p = this.probe;
    if (!p || typeof p.getComputedTextLength !== "function") return ESTIMATE_PX * text.length;
    p.setAttribute("style", labelStyle(weight));
    p.textContent = text;
    const w = p.getComputedTextLength();
    if (document.fonts?.status === "loaded" && w > 0) this.widths.set(k, w);
    return w > 0 ? w : ESTIMATE_PX * text.length;
  };

  /**
   * Lay the overlay out for this camera and canvas (CSS px), before the frame
   * is drawn: the lines' overshoot and dash, the bubbles and the tags. `free`
   * is the canvas the chrome leaves; `target` the orbit target (the dash is
   * held in CSS px at its depth); `moving` a camera tween in flight (the kept
   * set is frozen); `clip` the viewport's planes, which drop the labels of
   * cut-away points (every plane over the full model, the section planes
   * alone for a view's datums).
   */
  frame(camera: THREE.Camera, width: number, height: number, free: Rect, target: THREE.Vector3, moving: boolean, clip: SectionClip): void {
    for (const s of [this.cut, this.kept]) for (const l of s.all) l.mat.resolution.set(width, height);
    const g = this.geom, layer = this.layer;
    if (!g) {
      for (const s of [this.cut, this.kept]) for (const l of s.all) l.set([]);
      this.last = null;
      if (layer && layer.style.display !== "none") {
        this.draw!.replaceChildren();
        layer.style.display = "none";
      }
      return;
    }
    // The dash in CSS px: world units per px at the orbit target's depth (exact in orthographic).
    const perPx = worldPerPx(camera, height, target);
    for (const s of [this.cut, this.kept]) {
      for (const l of [s.grid, s.hot]) {
        l.mat.dashSize = OVERLAY.dash * perPx;
        l.mat.gapSize = OVERLAY.gap * perPx;
      }
    }
    if (layer) layer.style.display = "";
    const v = new THREE.Vector3();
    const project = (p: Vec3): Px | null => {
      v.set(p[0], p[1], p[2]).project(camera);
      if (!(v.z >= -1 && v.z <= 1)) return null;
      return [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height];
    };
    const w = new THREE.Vector3(), tol = this.tol;
    const clipped = (p: Vec3): boolean => (w.set(p[0], p[1], p[2]), g.exempt ? clip.userClipped(w, tol) : clip.clipped(w, tol));
    const L = overlayLayout(g, { project, free, size: [width, height], measure: this.measure, clipped }, this.hovered, moving ? this.frozen : null);
    if (!moving || !this.frozen) this.frozen = L.kept;
    this.last = L;
    const on = g.exempt ? this.kept : this.cut, off = g.exempt ? this.cut : this.kept;
    for (const l of off.all) l.set([]);
    on.grid.set(L.grid);
    on.hot.set(L.hot);
    on.level.set(L.level);
    if (layer) this.drawLabels(L);
  }

  private drawLabels(L: OverlayLayout): void {
    const t = this.tokens, o = OVERLAY;
    const el = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] => {
      const e = document.createElementNS(SVG, tag);
      for (const [k, val] of Object.entries(attrs)) e.setAttribute(k, String(val));
      return e;
    };
    const n = (x: number) => Number(x.toFixed(2));
    const out: SVGElement[] = [];
    for (const [a, b] of L.ticks) out.push(el("line", { x1: n(a[0]), y1: n(a[1]), x2: n(b[0]), y2: n(b[1]), stroke: t.levelLine, "stroke-width": o.line }));
    for (const b of L.bubbles) {
      if (b.leader) {
        const [p, q] = b.leader;
        out.push(el("line", { x1: n(p[0]), y1: n(p[1]), x2: n(q[0]), y2: n(q[1]), stroke: b.hovered ? t.bubbleInk : t.gridLine, "stroke-width": b.hovered ? o.hotLine : o.line, "stroke-dasharray": `${o.dash} ${o.gap}` }));
      }
      const sw = b.selected || b.hovered ? o.bubbleStrokeHot : o.bubbleStroke;
      // The stroke sits inside the outer size: Ø 22 is the bubble's outside edge.
      out.push(
        el("rect", {
          class: "overlay-bubble" + (b.selected ? " selected" : b.hovered ? " hot" : ""),
          "data-name": b.name,
          x: n(b.c[0] - b.w / 2 + sw / 2),
          y: n(b.c[1] - o.bubbleR + sw / 2),
          width: n(b.w - sw),
          height: n(2 * o.bubbleR - sw),
          rx: n(o.bubbleR - sw / 2),
          fill: t.bubbleFill,
          stroke: b.selected ? t.bubbleSelected : t.bubbleInk,
          "stroke-width": sw,
        }),
      );
      const text = el("text", { x: b.c[0], y: b.c[1], fill: t.bubbleInk, "text-anchor": "middle", "dominant-baseline": "central", style: labelStyle(b.selected ? 700 : 600) });
      text.textContent = b.name;
      out.push(text);
    }
    for (const g of L.tags) {
      const p = g.pill;
      out.push(el("rect", { class: "overlay-tag" + (g.selected ? " selected" : ""), "data-name": g.name, x: n(p.left + 0.5), y: n(p.top + 0.5), width: n(p.right - p.left - 1), height: n(p.bottom - p.top - 1), rx: o.tagR, fill: t.bubbleFill, stroke: t.line, "stroke-width": 1 }));
      const glyph = el("polygon", { points: g.glyph.map((q) => `${n(q[0])},${n(q[1])}`).join(" "), fill: g.selected ? t.bubbleSelected : t.bubbleInk });
      if (g.selected) {
        glyph.setAttribute("stroke", t.bubbleInk);
        glyph.setAttribute("stroke-width", "1");
        glyph.setAttribute("stroke-linejoin", "round");
      }
      out.push(glyph);
      const name = el("text", { x: n(g.nameX), y: n(g.at[1]), fill: t.bubbleInk, "dominant-baseline": "central", style: labelStyle(g.selected ? 700 : 600) });
      name.textContent = g.name;
      const elev = el("text", { x: n(g.elevX), y: n(g.at[1]), fill: t.muted, "dominant-baseline": "central", style: labelStyle(400) });
      elev.textContent = g.elevation;
      out.push(name, elev);
    }
    this.draw!.replaceChildren(...out);
  }

  dispose(): void {
    for (const s of [this.cut, this.kept]) for (const l of s.all) l.dispose();
    this.layer?.remove();
  }
}

/** The label font (§3.4.2, §3.4.3): Archivo Narrow 12 px at `weight`, tabular numerals. */
function labelStyle(weight: number): string {
  return `font: ${weight} ${OVERLAY.font}px var(--font); font-variant-numeric: tabular-nums`;
}

/** World units per CSS px: the orthographic frustum's, or the perspective's at the orbit target's depth. */
export function worldPerPx(camera: THREE.Camera, height: number, target: THREE.Vector3): number {
  const h = Math.max(height, 1);
  if ((camera as THREE.OrthographicCamera).isOrthographicCamera) {
    const c = camera as THREE.OrthographicCamera;
    return (c.top - c.bottom) / (c.zoom || 1) / h;
  }
  const c = camera as THREE.PerspectiveCamera;
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(c.quaternion);
  const depth = Math.max(target.clone().sub(c.position).dot(forward), 1e-9);
  return (2 * depth * Math.tan(((c.fov ?? 30) * Math.PI) / 360)) / (c.zoom || 1) / h;
}
