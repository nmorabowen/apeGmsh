// The building cut's marks (ADR 0143 D5, S3; design brief §3.2, §3.3).
//
// A building view draws no plane. A story band shows as its two level
// traces, 1 px `levelLine`, on the reference box grown 1 % (`tracePolygon`,
// as a user plane's trace): lines in the model's scene, depth-tested like
// the traces of the section planes, and exempt from the clip (the lower
// level's trace lies below the band's lower plane). A box view shows its
// band's two traces as well.
//
// A plan or an elevation is looked at along its own planes, so on its own
// camera it draws nothing more. Seen from more than 2° off its axis, it
// shows as the mark a drawing uses (§3.3), laid out in CSS px each frame in
// an SVG layer over the canvas: an elevation's grid segment at the lowest
// level (a box: its floor) extended 12 px past each end, 2 px `markLine`;
// at each end a 14 px stub toward the look direction ending in an 8 × 7
// triangle in `bubbleSelected` with a 1 px `bubbleInk` edge, and the line's
// bubble in the selected style; the slab's bounds at ±t, 1 px `levelLine`.
// A plan's mark is its level trace, 2 px `markLine`, with two downward ticks
// at the trace's screen-extreme corners. The level tags and the overlay's
// grid lines are S4's (§3.4).

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { Box } from "../state/clip.ts";
import type { BuildingState, BuildingView, Vec3 } from "../state/types.ts";
import { themeTokens, type ThemeMode, type ThemeTokens } from "../theme/tokens.ts";
import { parseColour, tracePolygon } from "./gizmo.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;
type Px = [number, number];

/** Past this angle between the view direction and the view's own axis the cut shows as its mark (§3.3). */
export const OFF_AXIS_DEG = 2;
/** The mark's sizes, CSS px (§3.3). */
export const MARK = { line: 2, extend: 12, stub: 14, triLong: 8, triWide: 7, bounds: 1, trace: 1 } as const;
/** The bubble at a mark's end (§3.4.2's selected bubble): Ø 22, a pill above 3 characters. */
const BUBBLE = { r: 11, stroke: 2, pad: 6 } as const;

const NO_RAYCAST = (): void => {};

/** The story band's level traces (§3.2): the band's bottom and top levels, each on the reference box grown 1 %. */
export function storyTraces(view: BuildingView, b: Ready, box: Box): Vec3[][] {
  if (view.story === null) return [];
  const st = b.stories[view.story - 1];
  if (!st) throw new Error(`building marks: no story ${view.story}`);
  return [st.bottom.elevation, st.top.elevation].map((z) => tracePolygon([0, 0, 1], z, box)).filter((t) => t.length >= 3);
}

/** The direction a plan or an elevation looks along (its axis), or null for a story alone. */
export function viewAxis(view: BuildingView, b: Ready): Vec3 | null {
  if (view.plan !== null) return [0, 0, -1];
  if (view.grid === null) return null;
  const { n } = lineOf(b, view.grid);
  const s = view.otherSide ? -1 : 1;
  return [s * n[0], s * n[1], 0];
}

/** The angle between a view direction and an axis, in degrees. */
export function angleDeg(forward: Vec3, axis: Vec3): number {
  const f = Math.hypot(...forward) || 1, a = Math.hypot(...axis) || 1;
  const c = (forward[0] * axis[0] + forward[1] * axis[1] + forward[2] * axis[2]) / (f * a);
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

function lineOf(b: Ready, name: string): { p0: Vec3; p1: Vec3; n: Vec3 } {
  const g = b.registration.grids.find((x) => x.name === name);
  if (!g) throw new Error(`building marks: no grid line ${JSON.stringify(name)}`);
  const dx = g.p1[0] - g.p0[0], dy = g.p1[1] - g.p0[1], m = Math.hypot(dx, dy);
  return { p0: [g.p0[0], g.p0[1], 0], p1: [g.p1[0], g.p1[1], 0], n: [-dy / m, dx / m, 0] };
}

/** What a plan's or an elevation's mark is drawn from, in world coordinates. */
type MarkGeometry =
  | { kind: "elevation"; name: string; a: Vec3; b: Vec3; look: Vec3; bounds: [Vec3, Vec3][] }
  | { kind: "plan"; trace: Vec3[]; look: Vec3 };

/** The mark of `view` (§3.3), or null for a story alone. */
export function markGeometry(view: BuildingView, b: Ready, box: Box): MarkGeometry | null {
  if (view.depth === null) return null;
  if (view.plan !== null) {
    const level = b.registration.levels.find((l) => l.name === view.plan);
    if (!level) throw new Error(`building marks: no level ${JSON.stringify(view.plan)}`);
    return { kind: "plan", trace: tracePolygon([0, 0, 1], level.elevation + view.offset, box), look: [0, 0, -1] };
  }
  if (view.grid === null) return null;
  const { p0, p1, n } = lineOf(b, view.grid);
  // The lowest level's elevation; a box's floor.
  const st = view.story !== null ? b.stories[view.story - 1] : null;
  const z = st ? st.bottom.elevation : (b.registration.levels[0]?.elevation ?? box.lo[2]);
  const at = (p: Vec3, s: number): Vec3 => [p[0] + s * n[0], p[1] + s * n[1], z];
  const o = view.offset, t = view.depth;
  return {
    kind: "elevation",
    name: view.grid,
    a: at(p0, o),
    b: at(p1, o),
    look: viewAxis(view, b)!,
    bounds: [o - t, o + t].map((s) => [at(p0, s), at(p1, s)] as [Vec3, Vec3]),
  };
}

/** The mark's shapes on screen (CSS px): what the SVG layer draws. */
interface MarkShapes {
  /** the 2 px mark line(s): an elevation's segment, or a plan's closed trace */
  mark: Px[][];
  closed: boolean;
  /** the 1 px slab bounds */
  bounds: [Px, Px][];
  /** each tick: the stub's two ends and the triangle's three corners */
  ticks: { stub: [Px, Px]; tri: [Px, Px, Px] }[];
  /** the selected bubbles at an elevation's ends */
  bubbles: { c: Px; name: string }[];
}

const unit2 = (x: number, y: number): Px => {
  const m = Math.hypot(x, y) || 1;
  return [x / m, y / m];
};

/** A tick at `e` toward the screen direction `w` (unit): the stub, then the triangle whose base sits at the stub's end. */
function tick(e: Px, w: Px): { stub: [Px, Px]; tri: [Px, Px, Px] } {
  const s: Px = [e[0] + MARK.stub * w[0], e[1] + MARK.stub * w[1]];
  const p: Px = [-w[1], w[0]];
  const h = MARK.triWide / 2;
  return {
    stub: [e, s],
    tri: [[s[0] + h * p[0], s[1] + h * p[1]], [s[0] - h * p[0], s[1] - h * p[1]], [s[0] + MARK.triLong * w[0], s[1] + MARK.triLong * w[1]]],
  };
}

/**
 * Lay a mark out on screen. `project` maps a world point to CSS px (y down).
 * An elevation's ticks stand perpendicular to its line on screen, on the side
 * the look direction projects to; a plan's two ticks point down the screen's
 * projection of −up at the trace's leftmost and rightmost corners.
 */
export function markShapes(m: MarkGeometry, project: (p: Vec3) => Px): MarkShapes {
  const toward = (p: Vec3, d: Vec3): Px => {
    const a = project(p), b = project([p[0] + d[0], p[1] + d[1], p[2] + d[2]]);
    return unit2(b[0] - a[0], b[1] - a[1]);
  };
  if (m.kind === "plan") {
    const pts = m.trace.map(project);
    if (pts.length < 3) return { mark: [], closed: true, bounds: [], ticks: [], bubbles: [] };
    let li = 0, ri = 0;
    pts.forEach((p, i) => {
      if (p[0] < pts[li]![0]) li = i;
      if (p[0] > pts[ri]![0]) ri = i;
    });
    const scale = Math.hypot(...m.trace[0]!.map((v, k) => v - m.trace[1]![k]!)) || 1;
    const ticks = [li, ri].map((i) => tick(pts[i]!, toward(m.trace[i]!, [0, 0, -scale])));
    return { mark: [pts], closed: true, bounds: [], ticks, bubbles: [] };
  }
  const A = project(m.a), B = project(m.b);
  const u = unit2(B[0] - A[0], B[1] - A[1]);
  const ext = (p: Px, s: number): Px => [p[0] + s * u[0], p[1] + s * u[1]];
  const A2 = ext(A, -MARK.extend), B2 = ext(B, MARK.extend);
  // The look direction's side of the line on screen.
  const span = Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1]) || 1;
  const l = toward(m.a, [m.look[0] * span, m.look[1] * span, m.look[2] * span]);
  const perp: Px = [-u[1], u[0]];
  const w: Px = perp[0] * l[0] + perp[1] * l[1] >= 0 ? perp : [-perp[0], -perp[1]];
  const bounds = m.bounds.map(([a, b]): [Px, Px] => {
    const pa = project(a), pb = project(b);
    const v = unit2(pb[0] - pa[0], pb[1] - pa[1]);
    return [[pa[0] - MARK.extend * v[0], pa[1] - MARK.extend * v[1]], [pb[0] + MARK.extend * v[0], pb[1] + MARK.extend * v[1]]];
  });
  const r = BUBBLE.r;
  return {
    mark: [[A2, B2]],
    closed: false,
    bounds,
    ticks: [tick(A2, w), tick(B2, w)],
    bubbles: [{ c: ext(A2, -r), name: m.name }, { c: ext(B2, r), name: m.name }],
  };
}

const SVG = "http://www.w3.org/2000/svg";

/** The marks of one viewport: a projection of the store's building view; it holds no view state. */
export class BuildingMarks {
  /** The story band's level traces, in the model's scene: clip-exempt (renderer/clip.ts skips it), unpickable. */
  readonly root = new THREE.Group();
  /** The off-axis mark, in CSS px over the canvas; null outside a DOM (Node tests). */
  readonly layer: SVGSVGElement | null;
  private readonly traceMat = new LineMaterial({ linewidth: MARK.trace, worldUnits: false, transparent: true });
  private readonly traces = new LineSegments2(new LineSegmentsGeometry(), this.traceMat);
  private mark: MarkGeometry | null = null;
  private axis: Vec3 | null = null;
  private tokens: ThemeTokens = themeTokens("dark");
  private key = "";
  private rev = 0;
  /** Whether the last frame drew the off-axis mark (for the harness and the tests). */
  shown = false;

  constructor() {
    this.root.name = "building-marks";
    this.root.userData["clipExempt"] = true;
    this.root.raycast = NO_RAYCAST;
    this.traces.raycast = NO_RAYCAST;
    this.traces.visible = false;
    this.root.add(this.traces);
    this.layer = typeof document === "undefined" ? null : document.createElementNS(SVG, "svg");
    if (this.layer) {
      this.layer.id = "building-marks";
      this.layer.setAttribute("aria-hidden", "true");
      // Not displayed until a mark is drawn: an empty layer over the canvas changes how the page composites it,
      // and a model with no building view must look exactly as it did before S3 (a still diff of zero).
      this.layer.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;overflow:visible;display:none";
    }
    this.paintTraces();
  }

  /**
   * Counts what `sync` has redrawn. The mark is an SVG the scene digest cannot see, so the viewport mixes this into it
   * as an extra (ADR 0145 D4): a changed cut draws a frame.
   */
  get version(): number {
    return this.rev;
  }

  /** Follow the store's building view against the reference model's box. */
  sync(view: BuildingView | null, b: BuildingState, box: Box | null): void {
    const ready = b.status === "ready" ? b : null;
    const key = JSON.stringify([view, ready?.registration ?? null, box]);
    if (key === this.key) return;
    this.key = key;
    this.rev++;
    const traces = view && ready && box ? storyTraces(view, ready, box) : [];
    const pos: number[] = [];
    for (const t of traces) {
      for (let i = 0; i < t.length; i++) {
        const a = t[i]!, c = t[(i + 1) % t.length]!;
        pos.push(...a, ...c);
      }
    }
    this.traces.geometry.dispose();
    const g = new LineSegmentsGeometry();
    if (pos.length) g.setPositions(pos);
    this.traces.geometry = g;
    this.traces.visible = pos.length > 0;
    this.mark = view && ready && box ? markGeometry(view, ready, box) : null;
    this.axis = view && ready ? viewAxis(view, ready) : null;
  }

  /** How many level traces are drawn (the story band's two, or none). */
  get traceCount(): number {
    const p = this.traces.geometry.getAttribute("instanceStart");
    return this.traces.visible && p ? p.count : 0;
  }

  setTheme(mode: ThemeMode): void {
    this.tokens = themeTokens(mode);
    this.paintTraces();
  }

  private paintTraces(): void {
    const c = parseColour(this.tokens.levelLine);
    this.traceMat.color.setRGB(c.rgb[0], c.rgb[1], c.rgb[2], THREE.SRGBColorSpace);
    this.traceMat.opacity = c.alpha;
  }

  /** Lay the mark out for this camera and canvas (CSS px); hidden while the view is looked at along its axis. */
  frame(camera: THREE.Camera, width: number, height: number): void {
    this.traceMat.resolution.set(width, height);
    const layer = this.layer;
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    const off = this.mark !== null && this.axis !== null && angleDeg([forward.x, forward.y, forward.z], this.axis) > OFF_AXIS_DEG;
    this.shown = off;
    if (!layer) return;
    if (!off || !this.mark) {
      if (layer.childNodes.length) layer.replaceChildren();
      layer.style.display = "none";
      return;
    }
    const v = new THREE.Vector3();
    const project = (p: Vec3): Px => {
      v.set(p[0], p[1], p[2]).project(camera);
      return [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height];
    };
    this.draw(markShapes(this.mark, project));
  }

  private draw(s: MarkShapes): void {
    const t = this.tokens;
    const el = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] => {
      const e = document.createElementNS(SVG, tag);
      for (const [k, val] of Object.entries(attrs)) e.setAttribute(k, String(val));
      return e;
    };
    const pts = (p: readonly Px[]) => p.map((q) => `${q[0].toFixed(2)},${q[1].toFixed(2)}`).join(" ");
    const out: SVGElement[] = [];
    for (const [a, b] of s.bounds) out.push(el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: t.levelLine, "stroke-width": MARK.bounds }));
    for (const m of s.mark) out.push(el(s.closed ? "polygon" : "polyline", { points: pts(m), fill: "none", stroke: t.markLine, "stroke-width": MARK.line, "stroke-linejoin": "round" }));
    for (const k of s.ticks) {
      out.push(el("line", { x1: k.stub[0][0], y1: k.stub[0][1], x2: k.stub[1][0], y2: k.stub[1][1], stroke: t.markLine, "stroke-width": MARK.line }));
      out.push(el("polygon", { points: pts(k.tri), fill: t.bubbleSelected, stroke: t.bubbleInk, "stroke-width": 1, "stroke-linejoin": "round" }));
    }
    for (const b of s.bubbles) {
      const pill = b.name.length > 3;
      const w = pill ? Math.max(2 * BUBBLE.r, 7.5 * b.name.length + 2 * BUBBLE.pad) : 2 * BUBBLE.r;
      out.push(el("rect", { x: b.c[0] - w / 2, y: b.c[1] - BUBBLE.r, width: w, height: 2 * BUBBLE.r, rx: BUBBLE.r, fill: t.bubbleFill, stroke: t.bubbleSelected, "stroke-width": BUBBLE.stroke }));
      const text = el("text", { x: b.c[0], y: b.c[1], fill: t.bubbleInk, "text-anchor": "middle", "dominant-baseline": "central", "font-size": 12, "font-weight": 700, "font-family": "var(--font)" });
      text.textContent = b.name;
      out.push(text);
    }
    this.layer!.replaceChildren(...out);
    this.layer!.style.display = "";
  }

  dispose(): void {
    this.traces.geometry.dispose();
    this.traceMat.dispose();
    this.layer?.remove();
  }
}
