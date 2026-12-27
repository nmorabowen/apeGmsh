// The step shown minus the pinned reference step, by node and element id (state/reference.ts).
//
// A row the reference has no row for (a node or element added after it, in staged construction) keeps its value:
// it is counted from zero, which is where it started. A NaN in either is NaN ("no data"), never a number.
// Only the nodal values, the element component and the tensor components are relative; the layered-shell
// values, the line stations, the springs and the hinges stay as stored.

import type { BlobStore } from "../state/blobs.ts";
import type { BlobRef, ResultsStage } from "../state/types.ts";

/** The values read at the reference step, as the step job asks main for them. */
export interface ReferenceRead {
  nodal: Record<string, Float64Array>;
  gauss: Record<string, Float64Array>;
  tensor?: Record<string, Record<string, Float64Array>>;
}

/** The first row of every id, made once per ids array (a scrub reuses the reference's). */
const ROWS = new WeakMap<object, Map<number, number>>();
function rowsOf(ids: ArrayLike<number>): Map<number, number> {
  const held = ROWS.get(ids);
  if (held) return held;
  const m = new Map<number, number>();
  for (let j = 0; j < ids.length; j++) if (!m.has(ids[j]!)) m.set(ids[j]!, j);
  ROWS.set(ids, m);
  return m;
}

/** Whether two id arrays are the same rows, in the same order. */
function sameIds(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * `cur` minus `ref`, row by row through the ids (`per` values a row: 1 a node, nGauss an element). A row of
 * `ids` that `refIds` lacks keeps its value. `cur` is not changed.
 */
function minusById(cur: Float64Array, ids: ArrayLike<number>, ref: Float64Array, refIds: ArrayLike<number>, per: number): Float64Array {
  if (cur.length !== ids.length * per) throw new RangeError(`reference: ${cur.length} values for ${ids.length} rows of ${per}`);
  if (ref.length !== refIds.length * per) throw new RangeError(`reference: ${ref.length} reference values for ${refIds.length} rows of ${per}`);
  const out = new Float64Array(cur);
  if (sameIds(ids, refIds)) {
    for (let i = 0; i < out.length; i++) out[i]! -= ref[i]!;
    return out;
  }
  const rows = rowsOf(refIds);
  for (let i = 0; i < ids.length; i++) {
    const j = rows.get(ids[i]!);
    if (j === undefined) continue;
    for (let k = 0; k < per; k++) out[i * per + k]! -= ref[j * per + k]!;
  }
  return out;
}

/** A blob's values as ids, or why they cannot be used. */
function idsOf(blobs: BlobStore, ref: BlobRef | undefined, what: string): Float64Array {
  const ids = ref && blobs.has(ref) ? blobs.get(ref) : undefined;
  if (!(ids instanceof Float64Array)) throw new Error(`relative to the reference: the ${what} are not loaded`);
  return ids;
}

/** Every nodal component of `cur` minus the reference's, by node id; a component the reference stage lacks stays as stored. */
export function relativeNodal(cur: Record<string, Float64Array>, st: ResultsStage, ref: Record<string, Float64Array>, refSt: ResultsStage, blobs: BlobStore): Record<string, Float64Array> {
  const out: Record<string, Float64Array> = {};
  const keys = Object.keys(cur);
  if (!keys.length) return out;
  const ids = idsOf(blobs, st.nodeIds, `node ids of stage ${st.name || st.id}`);
  const refIds = Object.keys(ref).length ? idsOf(blobs, refSt.nodeIds, `node ids of the reference stage ${refSt.name || refSt.id}`) : null;
  for (const k of keys) {
    const r = ref[k];
    out[k] = r && refIds ? minusById(cur[k]!, ids, r, refIds, 1) : cur[k]!;
  }
  return out;
}

/** Values by gauss group (`(E * G,)` element-major) minus the reference's, by element id; a group the reference stage lacks stays as stored. */
export function relativeGauss(cur: Record<string, Float64Array>, st: ResultsStage, ref: Record<string, Float64Array>, refSt: ResultsStage, blobs: BlobStore): Record<string, Float64Array> {
  const out: Record<string, Float64Array> = {};
  for (const [id, v] of Object.entries(cur)) {
    const r = ref[id];
    const g = st.gauss.find((x) => x.id === id);
    const rg = refSt.gauss.find((x) => x.id === id);
    if (!r || !g || !rg) {
      out[id] = v;
      continue;
    }
    if (g.nGauss !== rg.nGauss) throw new Error(`relative to the reference: group ${id} has ${g.nGauss} Gauss points per element here and ${rg.nGauss} at the reference`);
    const ids = idsOf(blobs, g.elementIds, `element ids of group ${id}`);
    const refIds = idsOf(blobs, rg.elementIds, `element ids of group ${id} at the reference`);
    out[id] = minusById(v, ids, r, refIds, g.nGauss);
  }
  return out;
}

/** The tensor components (component, then group) minus the reference's. */
export function relativeTensor(
  cur: Record<string, Record<string, Float64Array>>,
  st: ResultsStage,
  ref: Record<string, Record<string, Float64Array>>,
  refSt: ResultsStage,
  blobs: BlobStore,
): Record<string, Record<string, Float64Array>> {
  const out: Record<string, Record<string, Float64Array>> = {};
  for (const [c, groups] of Object.entries(cur)) out[c] = relativeGauss(groups, st, ref[c] ?? {}, refSt, blobs);
  return out;
}
