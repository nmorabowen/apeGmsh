// Continuous crack lines from a crack direction field in a plane (CRACK_PLOTS_SPEC.md §3.3): evenly spaced
// streamlines (Jobard & Lefer 1997, "Creating evenly-spaced streamlines of arbitrary density") traced through the
// Gauss points' crack traces, as the maintainer's reference `trace_cracks` does. Pure 2-D: the caller projects a
// panel's points into its plane and lifts the lines back (state/crackLines.ts).
//
// Rules this file keeps (the reference's):
// - a crack direction is an axis, not a vector: each neighbour's T_j is flipped to agree with the travel direction
//   before it is summed;
// - the field at q is the opening-weighted mean of the cracked neighbours' axes within rmax, each weighted
//   W_j / (|P_j - q| + soft), so wide cracks steer and a point right on the path does not dominate;
// - a line stops where the nearest Gauss point is farther than rmax or uncracked (W < wMin): holes and uncracked
//   zones need no special case; where it turns sharper than maxTurn in one step; and within dsep / 2 of another line;
// - a line that comes back to itself ends: heading as it did (within maxTurn) at a point it has passed, and after a whole
//   net turn within dsep / 2 of it, as near as another line may come (a ring, or a spiral with its turns closer than
//   that), or within one step of it whatever the turn (a figure of eight). A ring ends at its start, joined to it unless
//   the join would turn sharper than maxTurn, and is not traced the other way. A hairpin, an S, a line that crosses itself
//   and one that comes back the other way have made no whole turn, or head elsewhere: they go on;
// - seeds are every cracked point, widest first, skipped within dsep of a line already drawn; each is traced both
//   ways and kept when at least minLen long.
// The spacing is a drawing choice, not a predicted crack spacing; the direction and the cracked extent are the model's.

export interface TraceParams {
  /** the minimum spacing between lines */
  dsep: number;
  /** the integration step */
  step: number;
  /** the neighbourhood of the field and of the "inside" test */
  rmax: number;
  /** the largest turn in one step, radians */
  maxTurn: number;
  /** lines shorter than this are discarded */
  minLen: number;
  /** a point opened less than this is uncracked */
  wMin: number;
  /** the distance softening of the weights */
  soft: number;
  /** the most steps one way from a seed (a guard: a line that comes back to itself has ended there) */
  maxSteps?: number;
}

/** The reference's parameters (0.40 / 0.05 / 0.60 / 0.25 m on ~1 m elements) in units of the Gauss pitch `h`. */
export function traceParamsFor(h: number, wMin: number): TraceParams {
  return { dsep: 0.8 * h, step: 0.1 * h, rmax: 1.2 * h, maxTurn: (40 * Math.PI) / 180, minLen: 0.5 * h, wMin, soft: 0.1 * h };
}

/** One traced line: its points (x, y, x, y, ...) and the opening at each (the nearest Gauss point's). */
export interface Polyline {
  xy: number[];
  w: number[];
}

/**
 * A fixed set of points in a uniform grid, cells stored as flat arrays (CSR): the Gauss points the field reads at
 * every step, so a query allocates nothing. A disc of radius <= the cell size around a point lies in its 3 x 3 cells.
 * The cells start at the points' corner, or, `aligned`, at whole multiples of the size from the origin.
 */
export class PointGrid {
  private readonly x0: number;
  private readonly y0: number;
  private readonly ix0: number;
  private readonly iy0: number;
  private readonly nx: number;
  private readonly ny: number;
  private readonly start: Int32Array;
  private readonly ids: Int32Array;
  readonly size: number;
  constructor(P: ArrayLike<number>, n: number, size: number, aligned = false) {
    this.size = size;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      x0 = Math.min(x0, P[2 * i]!);
      y0 = Math.min(y0, P[2 * i + 1]!);
      x1 = Math.max(x1, P[2 * i]!);
      y1 = Math.max(y1, P[2 * i + 1]!);
    }
    if (n === 0) [x0, y0, x1, y1] = [0, 0, 0, 0];
    this.x0 = aligned ? 0 : x0;
    this.y0 = aligned ? 0 : y0;
    this.ix0 = Math.floor((x0 - this.x0) / size);
    this.iy0 = Math.floor((y0 - this.y0) / size);
    this.nx = Math.floor((x1 - this.x0) / size) - this.ix0 + 1;
    this.ny = Math.floor((y1 - this.y0) / size) - this.iy0 + 1;
    const count = new Int32Array(this.nx * this.ny + 1);
    const cell = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      cell[i] = (Math.floor((P[2 * i]! - this.x0) / size) - this.ix0) * this.ny + Math.floor((P[2 * i + 1]! - this.y0) / size) - this.iy0;
      count[cell[i]! + 1]!++;
    }
    for (let c = 0; c < this.nx * this.ny; c++) count[c + 1]! += count[c]!;
    this.start = count;
    this.ids = new Int32Array(n);
    const fill = count.slice(0, this.nx * this.ny);
    for (let i = 0; i < n; i++) this.ids[fill[cell[i]!]!++] = i;
  }
  /** Write every point in the 3 x 3 cells around (x, y) to `out`, cell by cell and in order within one; how many. `out` holds every point at most. */
  near(x: number, y: number, out: Int32Array): number {
    const ix = Math.floor((x - this.x0) / this.size) - this.ix0, iy = Math.floor((y - this.y0) / this.size) - this.iy0;
    const b0 = Math.max(0, iy - 1), b1 = Math.min(this.ny - 1, iy + 1);
    let n = 0;
    if (b0 > b1) return n;
    for (let a = Math.max(0, ix - 1), a1 = Math.min(this.nx - 1, ix + 1); a <= a1; a++) {
      // The cells of one column follow each other, so their points do.
      for (let k = this.start[a * this.ny + b0]!, end = this.start[a * this.ny + b1 + 1]!; k < end; k++) out[n++] = this.ids[k]!;
    }
    return n;
  }
}

/**
 * The points of the lines drawn so far, in a uniform grid: whether one is within a radius <= the cell size. A cell's
 * points are chained from its slot in a table of `slots` or more; cells that share a slot only add distance tests.
 */
class DrawnPoints {
  private readonly last: Int32Array;
  private xy = new Float64Array(1024);
  /** each point's predecessor in its slot, or -1 */
  private before = new Int32Array(512);
  private n = 0;
  private readonly size: number;
  constructor(size: number, slots: number) {
    this.size = size;
    this.last = new Int32Array(2 ** Math.ceil(Math.log2(slots))).fill(-1);
  }
  private slot(ix: number, iy: number): number {
    const h = Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663);
    return (h ^ (h >>> 15)) & (this.last.length - 1);
  }
  add(x: number, y: number): void {
    if (this.n === this.before.length) {
      const xy = new Float64Array(4 * this.n), before = new Int32Array(2 * this.n);
      xy.set(this.xy);
      before.set(this.before);
      [this.xy, this.before] = [xy, before];
    }
    const k = this.slot(Math.floor(x / this.size), Math.floor(y / this.size));
    this.xy[2 * this.n] = x;
    this.xy[2 * this.n + 1] = y;
    this.before[this.n] = this.last[k]!;
    this.last[k] = this.n++;
  }
  within(x: number, y: number, r: number): boolean {
    if (this.n === 0) return false;
    const ix = Math.floor(x / this.size), iy = Math.floor(y / this.size);
    for (let a = ix - 1; a <= ix + 1; a++) {
      for (let b = iy - 1; b <= iy + 1; b++) {
        for (let k = this.last[this.slot(a, b)]!; k >= 0; k = this.before[k]!) {
          const dx = this.xy[2 * k]! - x, dy = this.xy[2 * k + 1]! - y;
          if (dx * dx + dy * dy < r * r) return true;
        }
      }
    }
    return false;
  }
}

/** A uniform grid over points, for neighbourhood queries (a disc of radius <= the cell size). */
class Grid {
  private readonly cells = new Map<number, number[]>();
  readonly size: number;
  constructor(size: number) {
    this.size = size;
  }
  private key(ix: number, iy: number): number {
    return ix * 73856093 + iy * 19349663;
  }
  add(x: number, y: number, id: number): void {
    const k = this.key(Math.floor(x / this.size), Math.floor(y / this.size));
    const c = this.cells.get(k);
    if (c) c.push(id);
    else this.cells.set(k, [id]);
  }
  /** Every id in the cells that a disc of radius `r` (<= size) around (x, y) touches. */
  near(x: number, y: number, out: number[]): number[] {
    out.length = 0;
    const ix = Math.floor(x / this.size), iy = Math.floor(y / this.size);
    for (let a = ix - 1; a <= ix + 1; a++) {
      for (let b = iy - 1; b <= iy + 1; b++) {
        const c = this.cells.get(this.key(a, b));
        if (c) for (const id of c) out.push(id);
      }
    }
    return out;
  }
}

/**
 * Trace the crack lines of one panel. `P` (2 per point) the Gauss points in the panel's plane, `T` (2 per point) each
 * point's crack trace there (unit, sign-free), `W` each point's opening. `pts` is `P` in a grid of `p.rmax`, when the
 * caller keeps it: the points stay from step to step, their openings do not.
 */
export function traceCracks(P: ArrayLike<number>, T: ArrayLike<number>, W: ArrayLike<number>, p: TraceParams, pts = new PointGrid(P, W.length, p.rmax)): Polyline[] {
  const n = W.length;
  const seeds: number[] = [];
  for (let i = 0; i < n; i++) if (W[i]! >= p.wMin) seeds.push(i);
  if (!seeds.length) return [];
  seeds.sort((a, b) => W[b]! - W[a]!);
  const occ = new DrawnPoints(Math.max(p.dsep, 1e-12), n);
  const near = new Int32Array(n);
  const cosTurn = Math.cos(p.maxTurn);
  const r2 = p.rmax * p.rmax;
  const maxSteps = p.maxSteps ?? Math.ceil((1e4 * p.dsep) / p.step);

  /**
   * The field at (qx, qy) given the travel direction (px, py), left in (fx, fy) and `fw`: its unit direction and the
   * nearest point's opening; false outside. One pass over the neighbours: the nearest point, and the opening-weighted
   * sum of the cracked ones' axes.
   */
  let fx = 0, fy = 0, fw = 0;
  const field = (qx: number, qy: number, px: number, py: number): boolean => {
    let i0 = -1, best = Infinity, sx = 0, sy = 0;
    const m = pts.near(qx, qy, near);
    for (let c = 0; c < m; c++) {
      const j = near[c]!;
      const ex = P[2 * j]! - qx, ey = P[2 * j + 1]! - qy;
      const d2 = ex * ex + ey * ey;
      if (d2 < best) {
        best = d2;
        i0 = j;
      }
      if (d2 > r2 || !(W[j]! >= p.wMin)) continue;
      const tx = T[2 * j]!, ty = T[2 * j + 1]!;
      const k = ((tx * px + ty * py < 0 ? -1 : 1) * W[j]!) / (Math.sqrt(d2) + p.soft);
      sx += k * tx;
      sy += k * ty;
    }
    if (i0 < 0 || best > r2 || !(W[i0]! >= p.wMin)) return false;
    const l = Math.hypot(sx, sy);
    if (!(l > 0)) return false;
    fx = sx / l;
    fy = sy / l;
    fw = W[i0]!;
    return true;
  };

  // The line being traced, both ways from its seed (point 0): its points, and its heading there along its first way, counted
  // on from the seed's without a wrap, so that the heading of two points differs by the net turn between them. It cannot
  // come back while it has turned less than 120 degrees in all: every step is then within 60 of one direction, and any two
  // of them carry it a step or more along that. The grid takes its points from there on.
  const beside = 0.5 * p.dsep;
  const buf2: number[] = [];
  let own = new Grid(Math.max(beside, p.step)), inGrid = 0, turned = 0, ownXY: number[] = [], ownHeading: number[] = [];
  /**
   * The nearest point where the line has come back to itself at (x, y), or -1: one it passed the same way, within a step of
   * (x, y), or within `beside` when it has made a whole turn since. The point just left (`left`) is none.
   */
  const met = (x: number, y: number, heading: number, left: number): number => {
    let at = -1, best2 = Infinity;
    if (turned < (2 * Math.PI) / 3) return at;
    for (; inGrid < ownHeading.length; inGrid++) own.add(ownXY[2 * inGrid]!, ownXY[2 * inGrid + 1]!, inGrid);
    for (const k of own.near(x, y, buf2)) {
      const ex = ownXY[2 * k]! - x, ey = ownXY[2 * k + 1]! - y, d2 = ex * ex + ey * ey;
      const net = heading - ownHeading[k]!;
      const r = Math.abs(net) > Math.PI ? beside : p.step;
      if (k !== left && d2 < best2 && d2 < r * r && Math.cos(net) > cosTurn) [best2, at] = [d2, k];
    }
    return at;
  };

  /** One way from the seed (x, y) along (dx, dy): the points after the start, their openings, and whether the line closed. */
  const oneWay = (x: number, y: number, dx: number, dy: number): Polyline & { closed: boolean } => {
    const xy: number[] = [], w: number[] = [];
    let left = 0, heading = 0;
    for (let s = 0; s < maxSteps; s++) {
      if (!field(x, y, dx, dy)) break;
      if (!field(x + 0.5 * p.step * fx, y + 0.5 * p.step * fy, fx, fy) || fx * dx + fy * dy < cosTurn) break;
      const nx = x + p.step * fx, ny = y + p.step * fy;
      // A point that left the field ends the line at the next step's own field evaluation.
      if (occ.within(nx, ny, 0.5 * p.dsep)) break;
      const turn = Math.atan2(dx * fy - dy * fx, dx * fx + dy * fy);
      heading += turn;
      turned += Math.abs(turn);
      x = nx;
      y = ny;
      dx = fx;
      dy = fy;
      xy.push(x, y);
      w.push(fw);
      const k = met(x, y, heading, left);
      if (k >= 0) {
        // Back at its start: a ring, joined there unless the join would turn sharper than a step may.
        const ex = ownXY[0]! - x, ey = ownXY[1]! - y;
        const closed = k === 0 && ex * dx + ey * dy >= cosTurn * Math.hypot(ex, ey);
        if (closed) {
          xy.push(ownXY[0]!, ownXY[1]!);
          w.push(fw);
        }
        return { xy, w, closed };
      }
      left = ownHeading.length;
      ownXY.push(x, y);
      ownHeading.push(heading);
    }
    return { xy, w, closed: false };
  };

  const lines: Polyline[] = [];
  for (const i of seeds) {
    const sx = P[2 * i]!, sy = P[2 * i + 1]!;
    if (occ.within(sx, sy, p.dsep)) continue;
    // An axis has no sign: give the seed's a canonical one (x > 0, else y > 0), so a line never depends on it.
    const flip = T[2 * i]! < 0 || (T[2 * i]! === 0 && T[2 * i + 1]! < 0) ? -1 : 1;
    const tx = flip * T[2 * i]!, ty = flip * T[2 * i + 1]!;
    [own, inGrid, turned, ownXY, ownHeading] = [new Grid(own.size), 0, 0, [sx, sy], [0]];
    const fwd = oneWay(sx, sy, tx, ty);
    const back = fwd.closed ? { xy: [], w: [] } : oneWay(sx, sy, -tx, -ty);
    const xy: number[] = [], w: number[] = [];
    for (let k = back.w.length - 1; k >= 0; k--) {
      xy.push(back.xy[2 * k]!, back.xy[2 * k + 1]!);
      w.push(back.w[k]!);
    }
    xy.push(sx, sy);
    w.push(W[i]!);
    // Not `push(...)`: its arguments go on the stack, which a long line overflows.
    for (let k = 0; k < fwd.w.length; k++) {
      xy.push(fwd.xy[2 * k]!, fwd.xy[2 * k + 1]!);
      w.push(fwd.w[k]!);
    }
    let len = 0;
    for (let k = 1; k < w.length; k++) len += Math.hypot(xy[2 * k]! - xy[2 * k - 2]!, xy[2 * k + 1]! - xy[2 * k - 1]!);
    if (len < p.minLen) continue;
    lines.push({ xy, w });
    for (let k = 0; k < w.length; k++) occ.add(xy[2 * k]!, xy[2 * k + 1]!);
  }
  return lines;
}
