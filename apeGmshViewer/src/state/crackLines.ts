// The Cracks card's traced crack lines on layered shells (CRACK_PLOTS_SPEC.md §3.3): the shells are grouped into
// planar panels (a wall, a slab level); in each panel and on each face, the outer concrete layer's widest crack (C1)
// gives a trace direction and an opening at every Gauss point (state/shellCracks.ts's frame and face rules), the
// tracer draws the lines (state/crackTrace.ts), and each line vertex is located in its element as natural
// coordinates (xi, eta), so the renderer places it through the element's own shape functions, deformed or not, and
// never re-traces for a deformation scale. Pure: tested without a window.

import { PointGrid, traceCracks, traceParamsFor } from "./crackTrace.ts";
import { crackedPoints, FACE_RGB, shellFramesOf, type ShellFace, type ShellFrames, type ShellPointIndex, type ShellTickGroup } from "./shellCracks.ts";

/** The face of a line: the face toward the positive global axis (`plus`, red) or the other. */
export type LineFace = "plus" | "minus";

export interface CrackLineInput {
  /** each Gauss point's reference (undeformed) position, 3 per point */
  base: Float32Array;
  points: ShellPointIndex;
  groups: readonly ShellTickGroup[];
  /** each group's element ids, in row order */
  elementIds: readonly Float64Array[];
  /** an element's four corners, reference positions, corners in gmsh quad order; null for any other cell */
  corners: (elementId: number) => Float64Array | null;
}

export interface CrackLineOptions {
  face: ShellFace;
  /** an opening below this is uncracked for the tracer */
  minOpening: number;
  /** the Gauss pitch, the unit of every tracing length */
  pitch: number;
  /** the hair a line sits off its face */
  eps: number;
}

/** The traced lines of one step, as vertices located in their elements. */
export interface CrackLines {
  /** per vertex: the element id, its natural coordinates (2), its lift off the mid-surface (3), its opening */
  elementId: Float64Array;
  xi: Float64Array;
  lift: Float32Array;
  w: Float32Array;
  /** per line: its first vertex (and one past the last at the end), and its face */
  lineStart: Int32Array;
  face: LineFace[];
  /** the panels traced, and the Gauss points left out for want of a frame or a quad */
  panels: number;
  skipped: number;
  maxOpening: number;
}

/** Of the traced points, every this many is drawn (the trace step is 0.1 x the pitch). */
const DRAW_EVERY = 4;

/**
 * The natural coordinates of (x, y) in a quad with corners `c` (4 x 2, from its entry `o`), by Newton on the bilinear
 * map; null when it does not converge.
 */
export function invertQuad(c: ArrayLike<number>, x: number, y: number, o = 0): [number, number] | null {
  const x0 = c[o]!, y0 = c[o + 1]!, x1 = c[o + 2]!, y1 = c[o + 3]!, x2 = c[o + 4]!, y2 = c[o + 5]!, x3 = c[o + 6]!, y3 = c[o + 7]!;
  let xi = 0, eta = 0;
  for (let it = 0; it < 12; it++) {
    const n0 = 0.25 * (1 - xi) * (1 - eta), n1 = 0.25 * (1 + xi) * (1 - eta), n2 = 0.25 * (1 + xi) * (1 + eta), n3 = 0.25 * (1 - xi) * (1 + eta);
    const fx = -x + n0 * x0 + n1 * x1 + n2 * x2 + n3 * x3, fy = -y + n0 * y0 + n1 * y1 + n2 * y2 + n3 * y3;
    // dN/dxi: -p, p, q, -q; dN/deta: -r, -s, s, r
    const p = 0.25 * (1 - eta), q = 0.25 * (1 + eta), r = 0.25 * (1 - xi), s = 0.25 * (1 + xi);
    const a = -p * x0 + p * x1 + q * x2 + -q * x3, b = -r * x0 + -s * x1 + s * x2 + r * x3;
    const cc = -p * y0 + p * y1 + q * y2 + -q * y3, d = -r * y0 + -s * y1 + s * y2 + r * y3;
    const det = a * d - b * cc;
    if (!(Math.abs(det) > 0)) return null;
    const sx = (d * fx - b * fy) / det, sy = (-cc * fx + a * fy) / det;
    xi -= sx;
    eta -= sy;
    if (Math.abs(sx) + Math.abs(sy) < 1e-12) break;
  }
  return Number.isFinite(xi) && Number.isFinite(eta) ? [xi, eta] : null;
}

/** Two unit vectors spanning the plane normal to the unit n. */
function basisOf(n: readonly number[]): { u: number[]; v: number[] } {
  const ax = Math.abs(n[0]!), ay = Math.abs(n[1]!), az = Math.abs(n[2]!);
  const e = ax <= ay && ax <= az ? [1, 0, 0] : ay <= az ? [0, 1, 0] : [0, 0, 1];
  let u = [n[1]! * e[2]! - n[2]! * e[1]!, n[2]! * e[0]! - n[0]! * e[2]!, n[0]! * e[1]! - n[1]! * e[0]!];
  const l = Math.hypot(u[0]!, u[1]!, u[2]!);
  u = u.map((x) => x / l);
  return { u, v: [n[1]! * u[2]! - n[2]! * u[1]!, n[2]! * u[0]! - n[0]! * u[2]!, n[0]! * u[1]! - n[1]! * u[0]!] };
}

const dot3 = (a: ArrayLike<number>, b: ArrayLike<number>, bo = 0) => a[0]! * b[bo]! + a[1]! * b[bo + 1]! + a[2]! * b[bo + 2]!;

/** One plane of shells: its Gauss points and their elements, in its plane. */
interface CrackPanel {
  /** the Gauss points in it (rows of `ShellPointIndex`) */
  readonly pts: Int32Array;
  /** the plane's axes, and the points' coordinates along them, 2 per point */
  readonly u: readonly number[];
  readonly v: readonly number[];
  readonly P2: Float64Array;
  /** each point's element, as a place in `corners`: its four corners in the plane, 8 per element */
  readonly element: Int32Array;
  readonly corners: Float64Array;
  /** the points in the tracer's grid, and in the one that locates a line's vertices */
  readonly field: PointGrid;
  readonly near: PointGrid;
}

/** What tracing reads of the shells that no step changes: computed once per stage (renderer/cracks.ts), never per step. */
export interface CrackPanels {
  readonly frames: ShellFrames;
  readonly panels: readonly CrackPanel[];
  /** each Gauss point's panel (-1 when left out) and its place in the panel's `pts` */
  readonly panelOf: Int32Array;
  readonly placeOf: Int32Array;
  /** the Gauss points left out for want of a frame or a quad */
  readonly skipped: number;
}

/** The shells in panels: those in one plane (the normal's direction, sign-free, and its offset to the half pitch `h`). */
export function crackPanelsOf(input: CrackLineInput, h: number): CrackPanels {
  const { base, points, groups, elementIds } = input;
  const frames = shellFramesOf(groups);
  // Each element's corners, looked up once; null for one that is not traced.
  const cornersAt = groups.map((): Map<number, Float64Array | null> => new Map());
  const cornersOf = (gi: number, e: number): Float64Array | null => {
    let c = cornersAt[gi]!.get(e);
    if (c === undefined) {
      c = groups[gi]!.recorded[e] ? input.corners(elementIds[gi]![e]!) : null;
      if (c && c.length !== 12) c = null;
      cornersAt[gi]!.set(e, c);
    }
    return c;
  };
  const found = new Map<string, { u: number[]; v: number[]; pts: number[] }>();
  let skipped = 0;
  for (let i = 0; i < points.group.length; i++) {
    const gi = points.group[i]!, e = points.element[i]!;
    if (!cornersOf(gi, e) || !Number.isFinite(base[3 * i]!)) {
      skipped++;
      continue;
    }
    const e3 = frames.rows[gi]!.subarray(9 * e + 6, 9 * e + 9);
    const k = [0, 1, 2].reduce((a, b) => (Math.abs(e3[b]!) > Math.abs(e3[a]!) ? b : a), 0);
    const s = e3[k]! < 0 ? -1 : 1;
    const nn = Array.from(e3, (x) => s * x);
    const off = dot3(nn, base, 3 * i);
    const key = `${nn.map((x) => Math.round(x * 50)).join(",")}|${Math.round(off / (0.5 * h))}`;
    let p = found.get(key);
    if (!p) found.set(key, (p = { ...basisOf(nn), pts: [] }));
    p.pts.push(i);
  }
  const { rmax } = traceParamsFor(h, 0);
  const panels = [...found.values()].map(({ u, v, pts }): CrackPanel => {
    const m = pts.length;
    const P2 = new Float64Array(2 * m), element = new Int32Array(m);
    const corners: number[] = [], slot = new Map<string, number>();
    pts.forEach((i, a) => {
      P2[2 * a] = dot3(u, base, 3 * i);
      P2[2 * a + 1] = dot3(v, base, 3 * i);
      const gi = points.group[i]!, e = points.element[i]!;
      const key = `${gi}:${e}`;
      let at = slot.get(key);
      if (at === undefined) {
        slot.set(key, (at = slot.size));
        const c = cornersOf(gi, e)!;
        for (let k = 0; k < 4; k++) corners.push(dot3(u, c, 3 * k), dot3(v, c, 3 * k));
      }
      element[a] = at;
    });
    return { pts: Int32Array.from(pts), u, v, P2, element, corners: Float64Array.from(corners), field: new PointGrid(P2, m, rmax), near: new PointGrid(P2, m, 2 * h, true) };
  });
  const panelOf = new Int32Array(points.group.length).fill(-1), placeOf = new Int32Array(points.group.length);
  panels.forEach((p, k) =>
    p.pts.forEach((i, a) => {
      panelOf[i] = k;
      placeOf[i] = a;
    }),
  );
  return { frames, panels, panelOf, placeOf, skipped };
}

/** Trace the crack lines of one step (see the header); `shells` are the same input's (`crackPanelsOf`, at the pitch of `opts`). */
export function buildCrackLines(input: Pick<CrackLineInput, "points" | "groups" | "elementIds">, opts: CrackLineOptions, shells: CrackPanels): CrackLines {
  const { points, groups, elementIds } = input;
  const { frames, panels } = shells;
  const h = opts.pitch;
  const faces: LineFace[] = opts.face === "both" ? ["plus", "minus"] : [opts.face];
  const elementId: number[] = [], xi: number[] = [], lift: number[] = [], wv: number[] = [], lineStart: number[] = [];
  const lineFace: LineFace[] = [];
  let maxOpening = 0;
  const params = traceParamsFor(h, Math.max(opts.minOpening, 1e-12));
  // The points cracked at this step, by panel: most of a building is not.
  const cracked = panels.map((): number[] => []);
  for (const i of crackedPoints(points, groups)) if (shells.panelOf[i]! >= 0) cracked[shells.panelOf[i]!]!.push(i);
  panels.forEach((p, k) => {
    if (!cracked[k]!.length) return;
    const { pts, u, v, P2 } = p;
    const m = pts.length;
    const hits = new Int32Array(m);
    /** Whether the point's +e3 (last) layer is the one on face `f`. */
    const onLast = (i: number, f: LineFace): boolean => (frames.lastIsPlus[points.group[i]!]![points.element[i]!] === 1) === (f === "plus");
    for (const f of faces) {
      let T2: Float64Array | null = null, W: Float64Array | null = null;
      for (const i of cracked[k]!) {
        const gi = points.group[i]!, e = points.element[i]!;
        const g = groups[gi]!;
        const at = ((e * g.nGauss + points.gauss[i]!) * g.layers.length + (onLast(i, f) ? g.layers.length - 1 : 0)) * 9;
        const cx = g.values[at]!, cy = g.values[at + 1]!, cz = g.values[at + 2]!;
        if (cx === 0 && cy === 0 && cz === 0) continue;
        const w = Math.hypot(cx, cy, cz);
        if (!(w > 0)) continue;
        const r = frames.rows[gi]!, o = 9 * e;
        const e3x = r[o + 6]!, e3y = r[o + 7]!, e3z = r[o + 8]!;
        // The crack normal in world axes, its trace on the surface, and that in the panel's axes.
        const nx = (cx * r[o]! + cy * r[o + 3]! + cz * e3x) / w;
        const ny = (cx * r[o + 1]! + cy * r[o + 4]! + cz * e3y) / w;
        const nz = (cx * r[o + 2]! + cy * r[o + 5]! + cz * e3z) / w;
        const tx = e3y * nz - e3z * ny, ty = e3z * nx - e3x * nz, tz = e3x * ny - e3y * nx;
        const tu = u[0]! * tx + u[1]! * ty + u[2]! * tz, tv = v[0]! * tx + v[1]! * ty + v[2]! * tz;
        const tl = Math.hypot(tu, tv);
        if (!(tl > 1e-9)) continue;
        const a = shells.placeOf[i]!;
        T2 ??= new Float64Array(2 * m);
        W ??= new Float64Array(m);
        T2[2 * a] = tu / tl;
        T2[2 * a + 1] = tv / tl;
        W[a] = w;
      }
      if (!T2 || !W) continue; // no crack on this face
      /** The point whose element holds (x, y), nearest point first, and where in it; null outside every element near. */
      const locate = (x: number, y: number): { a: number; at: [number, number] } | null => {
        const n = p.near.near(x, y, hits);
        const tried: number[] = [];
        for (;;) {
          let best = -1, d = Infinity;
          for (let c = 0; c < n; c++) {
            const a = hits[c]!;
            if (tried.includes(p.element[a]!)) continue;
            const e = (P2[2 * a]! - x) ** 2 + (P2[2 * a + 1]! - y) ** 2;
            if (e < d) {
              d = e;
              best = a;
            }
          }
          if (best < 0) return null;
          const r = invertQuad(p.corners, x, y, 8 * p.element[best]!);
          if (r && Math.abs(r[0]) <= 1 + 1e-6 && Math.abs(r[1]) <= 1 + 1e-6) return { a: best, at: r };
          tried.push(p.element[best]!);
        }
      };
      for (const line of traceCracks(P2, T2, W, params, p.field)) {
        // A vertex outside every element (a line runs up to rmax past the last Gauss point) ends the line there;
        // a line that leaves the mesh and comes back is split. Concrete ends at the mesh's edge, and so does a crack.
        let start = elementId.length;
        const close = () => {
          if (elementId.length - start >= 2) {
            lineStart.push(start);
            lineFace.push(f);
          } else {
            elementId.length = start;
            xi.length = 2 * start;
            lift.length = 3 * start;
            wv.length = start;
          }
          start = elementId.length;
        };
        // Every 4th traced point (0.4 x the pitch apart; the trace step is 0.1), and the last: smooth enough to draw.
        const last = line.w.length - 1;
        for (let k = 0; k <= last; k = k === last ? last + 1 : Math.min(k + DRAW_EVERY, last)) {
          const best = locate(line.xy[2 * k]!, line.xy[2 * k + 1]!);
          if (!best) {
            close();
            continue;
          }
          const i = pts[best.a]!;
          const gi = points.group[i]!, e = points.element[i]!;
          const g = groups[gi]!, r = frames.rows[gi]!, o = 9 * e + 6;
          const off = (onLast(i, f) ? 1 : -1) * ((g.thickness ? g.thickness[e]! / 2 : 0) + opts.eps);
          elementId.push(elementIds[gi]![e]!);
          xi.push(Math.max(-1, Math.min(1, best.at[0])), Math.max(-1, Math.min(1, best.at[1])));
          lift.push(off * r[o]!, off * r[o + 1]!, off * r[o + 2]!);
          wv.push(line.w[k]!);
          maxOpening = Math.max(maxOpening, line.w[k]!);
        }
        close();
      }
    }
  });
  lineStart.push(elementId.length);
  return {
    elementId: Float64Array.from(elementId),
    xi: Float64Array.from(xi),
    lift: Float32Array.from(lift),
    w: Float32Array.from(wv),
    lineStart: Int32Array.from(lineStart),
    face: lineFace,
    panels: panels.length,
    skipped: shells.skipped,
    maxOpening,
  };
}

export interface CrackRibbons {
  /** non-indexed triangles, 3 floats per vertex */
  positions: Float32Array;
  /** sRGB 0..1, 3 per vertex */
  colours: Float32Array;
  segments: number;
  /**
   * The same segments as a hairline along the ribbons' centre, 2 vertices each (3 floats per vertex), and their
   * colours: drawn as screen lines, at least a pixel wide at any zoom, so a ribbon narrower than a pixel (a whole
   * building in view) still reads as a solid line instead of breaking into dashes.
   */
  core: Float32Array;
  coreColours: Float32Array;
}

/**
 * Ribbons along the lines: `at` the lines' vertex positions on the mid-surface (3 per vertex, deformed or not, from
 * the element's shape functions), lifted by `lines.lift`. Each segment is a strip lying in the face, its half-width
 * from the opening on a log scale, `halfMin` at the smallest drawn to `halfMax` at the largest.
 */
export function buildRibbons(lines: CrackLines, at: Float32Array, halfMin: number, halfMax: number, wMin: number): CrackRibbons {
  const { lift, w, lineStart, face } = lines;
  // Room for every segment (one fewer than a line's vertices), trimmed to those drawn.
  const most = Math.max(0, w.length - face.length);
  const pos = new Float32Array(18 * most), col = new Float32Array(18 * most), core = new Float32Array(6 * most), coreCol = new Float32Array(6 * most);
  const lo = Math.max(wMin, lines.maxOpening / 400, 1e-30);
  const span = Math.log(Math.max(lines.maxOpening, lo * 1.0001) / lo);
  const halfOf = (w: number) => halfMin + (halfMax - halfMin) * Math.min(1, Math.max(0, Math.log(Math.max(w, lo) / lo) / span));
  const put = (out: Float32Array, o: number, x: number, y: number, z: number): void => {
    out[o] = x;
    out[o + 1] = y;
    out[o + 2] = z;
  };
  let n = 0;
  for (let l = 0; l + 1 < lineStart.length; l++) {
    const rgb = FACE_RGB[face[l]!];
    for (let v = lineStart[l]!; v + 1 < lineStart[l + 1]!; v++) {
      const o = 3 * v;
      const ax = at[o]! + lift[o]!, ay = at[o + 1]! + lift[o + 1]!, az = at[o + 2]! + lift[o + 2]!;
      const bx = at[o + 3]! + lift[o + 3]!, by = at[o + 4]! + lift[o + 4]!, bz = at[o + 5]! + lift[o + 5]!;
      // Not finite: an end that could not be placed (the sum of the six is finite iff each is).
      if (!Number.isFinite(ax + ay + az + bx + by + bz)) continue;
      const dx = bx - ax, dy = by - ay, dz = bz - az;
      const nl = Math.hypot(lift[o]!, lift[o + 1]!, lift[o + 2]!) || 1;
      const nx = lift[o]! / nl, ny = lift[o + 1]! / nl, nz = lift[o + 2]! / nl;
      const sx = ny * dz - nz * dy, sy = nz * dx - nx * dz, sz = nx * dy - ny * dx;
      const sl = Math.hypot(sx, sy, sz);
      if (!(sl > 0)) continue;
      const ha = halfOf(w[v]!) / sl, hb = halfOf(w[v + 1]!) / sl;
      const p = 18 * n;
      put(pos, p, ax - ha * sx, ay - ha * sy, az - ha * sz);
      put(pos, p + 3, bx - hb * sx, by - hb * sy, bz - hb * sz);
      put(pos, p + 6, bx + hb * sx, by + hb * sy, bz + hb * sz);
      put(pos, p + 9, pos[p]!, pos[p + 1]!, pos[p + 2]!);
      put(pos, p + 12, pos[p + 6]!, pos[p + 7]!, pos[p + 8]!);
      put(pos, p + 15, ax + ha * sx, ay + ha * sy, az + ha * sz);
      for (let k = 0; k < 6; k++) put(col, p + 3 * k, rgb[0]!, rgb[1]!, rgb[2]!);
      put(core, 6 * n, ax, ay, az);
      put(core, 6 * n + 3, bx, by, bz);
      for (let k = 0; k < 2; k++) put(coreCol, 6 * n + 3 * k, rgb[0]!, rgb[1]!, rgb[2]!);
      n++;
    }
  }
  return { positions: pos.slice(0, 18 * n), colours: col.slice(0, 18 * n), segments: n, core: core.slice(0, 6 * n), coreColours: coreCol.slice(0, 6 * n) };
}
