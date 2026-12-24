// Geometry nodes in the deformed shape (opensees 2.41.0, h5-schema.md
// "/opensees/geometry_nodes"), as pure functions: no three.js and no DOM.
//
// A geometry node is a mesh node the deck never declared (the interior of a
// load-only `LadrunoMembrane(pg=...)` slab). No recorder can hold its
// displacement, so it is not "missing" (state/deform.ts): it is placed from
// the analysis nodes, and the step's nodal rows are extended with it before
// any vertex reads them.
//
// - A node in a rigid diaphragm's plane takes the diaphragm's rigid in-plane
//   motion: a translation and a rotation about the plane normal, fitted by
//   least squares to the recorded translations of the diaphragm's master and
//   slaves. The constraint makes those exactly rigid, so the fit is exact (to
//   first order, as the deck's rigidDiaphragm is), and it needs no recorded
//   rotation.
// - Every other component (the out-of-plane one of a held node, all three of
//   a node no diaphragm holds) is interpolated over the mesh graph: each such
//   value is the mean of its neighbours' (a discrete harmonic fill, solved by
//   over-relaxed Gauss-Seidel), with the recorded nodes held. A node joined
//   to no recorded node keeps 0.

/** The geometry nodes of a model, as MeshInfo carries them (f64 arrays). */
export interface GeometryNodeTable {
  tags: ArrayLike<number>;
  /** per node, the index into `diaphragms`, or -1 */
  diaphragm: ArrayLike<number>;
  diaphragms: readonly { perp: 1 | 2 | 3; nodes: ArrayLike<number> }[];
}

/** The step's nodal translation rows and the column of each node in them (state/deform.ts `vertexDisplacements`). */
export interface NodalRows {
  column: ReadonlyMap<number, number>;
  rows: readonly [Float64Array, Float64Array, Float64Array | null];
}

/** The table `column` with the nodes `placed` after its first `n` columns. */
type ExtendColumn = (column: ReadonlyMap<number, number>, n: number, placed: readonly number[]) => ReadonlyMap<number, number>;

const extendColumn: ExtendColumn = (column, n, placed) => {
  const out = new Map(column);
  placed.forEach((id, g) => out.set(id, n + g));
  return out;
};

/**
 * `extendColumn` that hands back its last table while it is the one asked for: the same recorded table and the same nodes
 * placed. Not the stage's: which nodes a step places depends on the values it recorded.
 */
export function columnExtender(): ExtendColumn {
  let last: { from: ReadonlyMap<number, number>; n: number; placed: readonly number[]; column: ReadonlyMap<number, number> } | null = null;
  return (from, n, placed) => {
    if (!last || last.from !== from || last.n !== n || last.placed.length !== placed.length || last.placed.some((id, g) => id !== placed[g])) last = { from, n, placed, column: extendColumn(from, n, placed) };
    return last.column;
  };
}

/** Over-relaxation factor and the sweep cap of the harmonic fill. */
const OMEGA = 1.6;
const MAX_SWEEPS = 2000;

/**
 * The step's rows with every geometry node appended (its column is past the
 * recorded ones). `xyz` gives a node's coordinates (`nodes`: ids, xyz 3 per
 * node); `cells` are the node tags of the drawn triangles, 3 per triangle,
 * whose edges are the graph the fill runs on. A geometry node the results
 * already hold keeps its recorded value. `extend` gives the extended column
 * table: the caller may hand back the last one (`columnExtender`).
 */
export function withGeometryNodes(
  rec: NodalRows,
  geo: GeometryNodeTable,
  nodes: { ids: ArrayLike<number>; xyz: ArrayLike<number> },
  cells: ArrayLike<number>,
  extend: ExtendColumn = extendColumn,
): NodalRows {
  const [rx, ry, rz] = rec.rows;
  const comps = rz ? 3 : 2;
  const recorded = (id: number): number | undefined => {
    const j = rec.column.get(id);
    if (j === undefined) return undefined;
    if (!Number.isFinite(rx[j]!) || !Number.isFinite(ry[j]!) || (rz && !Number.isFinite(rz[j]!))) return undefined;
    return j;
  };
  const rows = [rx, ry, rz] as const;

  // The geometry nodes to place: those the results do not hold.
  const place: number[] = [];
  for (let i = 0; i < geo.tags.length; i++) if (recorded(geo.tags[i]!) === undefined) place.push(i);
  if (!place.length) return rec;
  const slot = new Map<number, number>();
  place.forEach((i, g) => slot.set(geo.tags[i]!, g));
  const G = place.length;
  const value = new Float64Array(3 * G);
  const fixed = new Uint8Array(3 * G);

  const where = new Map<number, number>();
  for (let k = 0; k < nodes.ids.length; k++) where.set(nodes.ids[k]!, k);
  const coord = (id: number, axis: number): number => {
    const k = where.get(id);
    if (k === undefined) throw new RangeError(`geometry nodes: node ${id} is not in the node table`);
    return nodes.xyz[3 * k + axis]!;
  };

  // The diaphragms' rigid in-plane motion.
  for (let d = 0; d < geo.diaphragms.length; d++) {
    const dia = geo.diaphragms[d]!;
    const [a, b] = ([0, 1, 2] as const).filter((x) => x !== dia.perp - 1) as [number, number];
    if (b === 2 && !rz) continue; // a 2-D model has no z: no plane but z = const holds two in-plane axes
    const fit = rigidFit(dia.nodes, recorded, rows, coord, a, b);
    if (!fit) continue;
    for (let g = 0; g < G; g++) {
      const i = place[g]!;
      if (geo.diaphragm[i] !== d) continue;
      const id = geo.tags[i]!;
      const pa = coord(id, a) - fit.ca, pb = coord(id, b) - fit.cb;
      value[3 * g + a] = fit.ua - fit.theta * pb;
      value[3 * g + b] = fit.ub + fit.theta * pa;
      fixed[3 * g + a] = 1;
      fixed[3 * g + b] = 1;
    }
  }

  // The harmonic fill of what is left, over the triangles' edges.
  const nbrs: Set<number>[] = Array.from({ length: G }, () => new Set<number>());
  for (let t = 0; t + 2 < cells.length; t += 3) {
    for (let v = 0; v < 3; v++) {
      const g = slot.get(cells[t + v]!);
      if (g === undefined) continue;
      nbrs[g]!.add(cells[t + ((v + 1) % 3)]!);
      nbrs[g]!.add(cells[t + ((v + 2) % 3)]!);
    }
  }
  // Each neighbour as a geometry slot (>= 0) or a recorded column (-1 - j); unknown real nodes are dropped.
  const links = nbrs.map((set) => {
    const out: number[] = [];
    for (const id of set) {
      const g = slot.get(id);
      if (g !== undefined) out.push(g);
      else {
        const j = recorded(id);
        if (j !== undefined) out.push(-1 - j);
      }
    }
    return out;
  });
  for (let c = 0; c < comps; c++) {
    const row = rows[c]!;
    const free: number[] = [];
    let scale = 0;
    for (let g = 0; g < G; g++) {
      if (fixed[3 * g + c]) {
        scale = Math.max(scale, Math.abs(value[3 * g + c]!));
        continue;
      }
      free.push(g);
      for (const l of links[g]!) if (l < 0) scale = Math.max(scale, Math.abs(row[-1 - l]!));
    }
    if (!free.length) continue;
    const tol = 1e-12 * (scale || 1);
    for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
      let change = 0;
      for (const g of free) {
        const ls = links[g]!;
        if (!ls.length) continue;
        let sum = 0;
        for (const l of ls) sum += l < 0 ? row[-1 - l]! : value[3 * l + c]!;
        const old = value[3 * g + c]!;
        const next = old + OMEGA * (sum / ls.length - old);
        value[3 * g + c] = next;
        change = Math.max(change, Math.abs(next - old));
      }
      if (change <= tol) break;
    }
  }

  // The rows, extended.
  const n = rx.length;
  const grow = (r: Float64Array, c: number): Float64Array => {
    const out = new Float64Array(n + G);
    out.set(r);
    for (let g = 0; g < G; g++) out[n + g] = value[3 * g + c]!;
    return out;
  };
  return { column: extend(rec.column, n, place.map((i) => geo.tags[i]!)), rows: [grow(rx, 0), grow(ry, 1), rz ? grow(rz, 2) : null] };
}

/**
 * The least-squares rigid motion of a plane (axes `a`, `b`) through the
 * recorded nodes of `ids`: `u = (ua, ub) + theta * (-(pb - cb), pa - ca)`.
 * One recorded node gives a translation; none gives null.
 */
export function rigidFit(
  ids: ArrayLike<number>,
  recorded: (id: number) => number | undefined,
  rows: readonly [Float64Array, Float64Array, Float64Array | null],
  coord: (id: number, axis: number) => number,
  a: number,
  b: number,
): { ca: number; cb: number; ua: number; ub: number; theta: number } | null {
  const pts: [number, number, number, number][] = [];
  for (let k = 0; k < ids.length; k++) {
    const id = ids[k]!;
    const j = recorded(id);
    if (j === undefined) continue;
    pts.push([coord(id, a), coord(id, b), rows[a]![j]!, rows[b]![j]!]);
  }
  if (!pts.length) return null;
  const m = pts.length;
  let ca = 0, cb = 0, ua = 0, ub = 0;
  for (const [x, y, u, v] of pts) {
    ca += x / m;
    cb += y / m;
    ua += u / m;
    ub += v / m;
  }
  let num = 0, den = 0;
  for (const [x, y, u, v] of pts) {
    const dx = x - ca, dy = y - cb;
    num += dx * (v - ub) - dy * (u - ua);
    den += dx * dx + dy * dy;
  }
  return { ca, cb, ua, ub, theta: den > 0 ? num / den : 0 };
}
