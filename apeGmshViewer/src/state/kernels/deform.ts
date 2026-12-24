// The deformed-position kernels (ADR 0145 D1): the displacement at every vertex, the vertex positions moved by it,
// and the zero-length rule. Pure (no three.js, no DOM, no state). Their importers are pinned by the
// `kernel-importers` rule of .dependency-cruiser.cjs: a new importer derives what SceneInputs already holds.

/** The displacement at every vertex (3 per vertex) and which vertices have none. */
export interface VertexDisplacement {
  /** f64, 3 per vertex; 0 on a missing vertex (which is drawn undeformed, and flagged) */
  d: Float64Array;
  /** 1 where the vertex's node has no displacement: absent from `_ids`, or not finite on an axis used */
  missing: Uint8Array;
  /** how many vertices are missing */
  count: number;
}

/**
 * The displacement of every vertex, through the vertex's node id and the
 * column of that node in the stage's `_ids`. `rows` are the step's x, y and
 * z datasets; z is null only in a 2-D model, where it is 0 by definition.
 */
export function vertexDisplacements(
  vertexNodes: Float64Array,
  column: ReadonlyMap<number, number>,
  rows: readonly [Float64Array, Float64Array, Float64Array | null],
): VertexDisplacement {
  const n = vertexNodes.length;
  const d = new Float64Array(3 * n);
  const missing = new Uint8Array(n);
  let count = 0;
  const [rx, ry, rz] = rows;
  for (let i = 0; i < n; i++) {
    const j = column.get(vertexNodes[i]!);
    if (j === undefined) {
      missing[i] = 1;
      count++;
      continue;
    }
    const ux = rx[j]!, uy = ry[j]!, uz = rz ? rz[j]! : 0;
    if (!Number.isFinite(ux) || !Number.isFinite(uy) || !Number.isFinite(uz)) {
      missing[i] = 1;
      count++;
      continue;
    }
    d[3 * i] = ux;
    d[3 * i + 1] = uy;
    d[3 * i + 2] = uz;
  }
  return { d, missing, count };
}

/**
 * #3138: segments of zero reference length stay zero-length when deformed. A
 * zeroLength spring joins two coincident nodes; moving each end by its own
 * node's displacement stretched it into a stub from the moved node to its
 * fixed anchor, and 17 793 such stubs drew the piles of a soil-spring model as
 * broken lines. Undeformed such a segment draws nothing, and so it does
 * deformed: its J end is put on its deformed I end. `base` and `deformed` hold
 * 6 floats per segment (I xyz, J xyz); `deformed` is written in place.
 */
export function collapseZeroLength(base: Float32Array, deformed: Float32Array): Float32Array {
  if (base.length !== deformed.length || base.length % 6 !== 0) throw new RangeError(`collapseZeroLength: ${base.length} base and ${deformed.length} deformed coordinates, not 6 per segment`);
  for (let o = 0; o < base.length; o += 6) {
    if (base[o] === base[o + 3] && base[o + 1] === base[o + 4] && base[o + 2] === base[o + 5]) {
      deformed[o + 3] = deformed[o]!;
      deformed[o + 4] = deformed[o + 1]!;
      deformed[o + 5] = deformed[o + 2]!;
    }
  }
  return deformed;
}

/** `base + scale * d`, per coordinate, into `out` (allocated when absent). */
export function deformedPositions(base: Float32Array, d: Float64Array, scale: number, out: Float32Array = new Float32Array(base.length)): Float32Array {
  if (d.length !== base.length) throw new RangeError(`deformedPositions: ${d.length} displacements for ${base.length} coordinates`);
  for (let i = 0; i < base.length; i++) out[i] = base[i]! + scale * d[i]!;
  return out;
}

/**
 * A node table moved by the displacement: `xyz` (3 per node, `ids` the node tags) at x + scale * u of each node's own
 * displacement. A node with no displacement (absent from `column`, or not finite on an axis used) stays put, as it is
 * drawn (`vertexDisplacements`' rule); f64 like the table, and a new array.
 */
export function movedNodes(
  ids: Float64Array,
  xyz: Float64Array,
  column: ReadonlyMap<number, number>,
  rows: readonly [Float64Array, Float64Array, Float64Array | null],
  scale: number,
): Float64Array {
  if (xyz.length !== 3 * ids.length) throw new RangeError(`movedNodes: ${xyz.length} coordinates for ${ids.length} nodes`);
  const { d } = vertexDisplacements(ids, column, rows);
  const out = new Float64Array(xyz.length);
  for (let i = 0; i < xyz.length; i++) out[i] = xyz[i]! + scale * d[i]!;
  return out;
}
