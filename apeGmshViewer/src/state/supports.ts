// Supports: the supported nodes and the 3-D support glyph builder (split from state/loads.ts, VR4-a).

import { resolveActiveStage } from "./activation.ts";
import type { BlobStore } from "./blobs.ts";
import type { State, Table } from "./types.ts";
import { loadsColourPalette, resolveTargetNodes } from "./loadsCore.ts";
import { ARROW, ARROW_STRIDE, pushArrowToPoint, thinningLevels, type BuildLoads3DOptions, type GlyphBuffers, type Vec3 } from "./loadArrows.ts";
import { buildNodeCoordsMap } from "./kernels/nodeCoords.ts";

/** The supported nodes, memoised on the definitions, the neutral loads and the stage they are read at. */
const supportMemo = new WeakMap<object, { neutral: unknown; stage: number | null; held: ReadonlyMap<number, ReadonlySet<number>>; nodes: ReadonlySet<number>; maskNdf: number }>();

/** A DOF mask as stored (a JSON array, a typed array, or a space- or comma-separated string): its 1-based restrained DOFs, and its length (the node's ndf). */
function maskDofs(mask: unknown): { dofs: number[]; ndf: number } | null {
  const values = Array.isArray(mask) ? mask : ArrayBuffer.isView(mask) ? Array.from(mask as unknown as ArrayLike<number>) : typeof mask === "string" ? mask.split(/[\s,]+/).filter(Boolean) : null;
  if (!values) return null;
  return { dofs: values.flatMap((v, i) => (Number(v) !== 0 ? [i + 1] : [])), ndf: values.length };
}

/**
 * The nodes the model supports at the stage on screen: a node is supported
 * while it keeps a restrained DOF. Restraints come from `fix` rows (their DOF
 * masks), pattern SP rows (homogeneous ones included: they are fixities),
 * support holds (`sp_holds`) and neutral `/loads/sp` cases. The global rows
 * apply first; then each stage up to the one on screen removes its `remove_sp`
 * DOFs and adds its own rows, the order the loads path uses
 * (`removedSpStageMapUpTo`). With no stage resolved, every stage's rows count
 * and none is removed. A reaction recorded anywhere else is a free node's
 * residual or a constraint's force, not a support reaction.
 */
export function supportedNodesOf(s: State): ReadonlySet<number> {
  return supportsOf(s).nodes;
}

/**
 * The supports at the stage on screen, by node: each supported node's restrained DOFs (1-based OpenSees DOFs; 0 for a
 * fix row whose mask could not be read), by the rules of `supportedNodesOf`, the set of nodes that keep one, and the
 * longest fix mask read (its ndf; 0 for none), which tells a 3-D model from a 2-D one when ndm is unknown.
 */
export function supportsOf(s: State): {
  readonly held: ReadonlyMap<number, ReadonlySet<number>>;
  readonly nodes: ReadonlySet<number>;
  readonly maskNdf: number;
} {
  const defs = s.definitions;
  const stage = resolveActiveStage(s).index;
  const key = (defs ?? s) as object;
  const hit = supportMemo.get(key);
  if (hit && hit.neutral === s.neutralLoads && hit.stage === stage) return hit;
  const held = new Map<number, Set<number>>();
  let maskNdf = 0;
  const hold = (node: number, dof: number) => {
    let d = held.get(node);
    if (!d) held.set(node, (d = new Set()));
    d.add(dof);
  };
  const nodesOf = (s0: State, t: Table, row: readonly unknown[]): number[] => {
    const c = t.columns;
    const nodeIdx = ["node_id", "node_tag", "col_0", "[0]", "node"].map((n) => c.indexOf(n)).find((i) => i >= 0) ?? -1;
    const id = nodeIdx >= 0 ? Number(row[nodeIdx]) : Number.NaN;
    if (Number.isInteger(id)) return [id];
    const targetIdx = c.indexOf("target");
    const kindIdx = c.indexOf("target_kind");
    return targetIdx >= 0 ? resolveTargetNodes(s0, kindIdx >= 0 ? String(row[kindIdx] ?? "node") : "node", row[targetIdx]) : [];
  };
  const readFix = (t: Table | null | undefined) => {
    if (!t) return;
    const dofsIdx = t.columns.indexOf("dofs");
    for (const row of t.rows) {
      // A row with no readable mask is a fixity of unknown DOFs: counted as restraining DOF 0.
      const mask = dofsIdx >= 0 ? maskDofs(row[dofsIdx]) : null;
      if (mask) maskNdf = Math.max(maskNdf, mask.ndf);
      if (mask && mask.dofs.length === 0) continue;
      for (const n of nodesOf(s, t, row)) for (const d of mask?.dofs ?? [0]) hold(n, d);
    }
  };
  const readSp = (t: Table | null | undefined) => {
    if (!t) return;
    const c = t.columns;
    const dofIdx = ["dof", "col_1", "[1]"].map((n) => c.indexOf(n)).find((i) => i >= 0) ?? -1;
    for (const row of t.rows) {
      const dof = dofIdx >= 0 ? Number(row[dofIdx]) : 0;
      for (const n of nodesOf(s, t, row)) hold(n, Number.isInteger(dof) ? dof : 0);
    }
  };
  const readRemoved = (t: Table | null | undefined) => {
    if (!t) return;
    const c = t.columns;
    const nCol = c.indexOf("node_tag") >= 0 ? c.indexOf("node_tag") : c.indexOf("target") >= 0 ? c.indexOf("target") : 0;
    const dCol = c.indexOf("dof") >= 0 ? c.indexOf("dof") : 1;
    for (const row of t.rows) held.get(Number(row[nCol]))?.delete(Number(row[dCol]));
  };
  if (defs) {
    readFix(defs.bcs?.fix);
    for (const p of defs.patterns ?? []) {
      readSp(p.tables["sps"]);
      readSp(p.tables["sp_holds"]);
    }
    for (const st of [...(defs.stages ?? [])].sort((a, b) => a.index - b.index)) {
      if (stage !== null && st.index > stage) continue;
      if (stage !== null) readRemoved(st.removeSp);
      readFix(st.bcs?.fix);
      for (const p of st.patterns) {
        readSp(p.tables["sps"]);
        readSp(p.tables["sp_holds"]);
      }
    }
  }
  for (const t of Object.values(s.neutralLoads?.sp ?? {})) readSp(t);
  const kept = new Map([...held].filter(([, d]) => d.size > 0));
  const out = { neutral: s.neutralLoads, stage, held: kept as ReadonlyMap<number, ReadonlySet<number>>, nodes: new Set(kept.keys()) as ReadonlySet<number>, maskNdf };
  supportMemo.set(key, out);
  return out;
}


// ---- Supports (the Display card's BC toggle) -------------------------------------

export interface Supports3D {
  /** One record per restrained translation, `ARROW_STRIDE` floats: into the node along its global axis, the SP bar at the tip. */
  readonly arrows: Float32Array;
  /** One record per restrained rotation: a half circle about its global axis, drawn with no head (a restraint has no sense). */
  readonly arcs: Float32Array;
  /** The supported nodes drawn. */
  readonly nodes: number;
}

/**
 * The BC glyphs: at each supported node (`supportsOf`, at the stage on screen),
 * a short arrow into the node along each restrained translation and a half
 * circle about each restrained rotation, all one length and in the support
 * colour. DOFs are OpenSees's, by the model's ndm: in 2-D, 1 and 2 are x and y
 * and 3 is the rotation about z; otherwise 1 to 3 are x, y, z and 4 to 6 the
 * rotations about them (an unknown ndm reads a model flat in z, restraining no
 * DOF above 3, as 2-D). This is the structural numbering (ndf 3 in 2-D, 6 in
 * 3-D): a u-p element's pressure DOF (ndf 3 in 2-D, 4 in 3-D) would be drawn
 * as a rotation. A DOF
 * the mask did not name (0) draws nothing. Model
 * data: it needs no results, and draws on every phase but the geometry.
 */
/** Whether every point shares one z (to a part in 1e9 of the model's extent). */
function flatInZ(points: readonly Vec3[]): boolean {
  if (points.length === 0) return false;
  let lo = Infinity, hi = -Infinity, ext = 0;
  for (const p of points) {
    lo = Math.min(lo, p[2]);
    hi = Math.max(hi, p[2]);
    ext = Math.max(ext, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
  }
  return hi - lo <= 1e-9 * Math.max(ext, 1);
}

export function buildSupports3D(s: State, blobs: BlobStore, opts?: BuildLoads3DOptions): Supports3D {
  const empty: Supports3D = { arrows: new Float32Array(0), arcs: new Float32Array(0), nodes: 0 };
  if (!s.mesh) return empty;
  const { held, maskNdf } = supportsOf(s);
  if (held.size === 0) return empty;
  const nodeCoords = buildNodeCoordsMap(s, blobs, opts);
  const radius = s.mesh.radius > 0 && Number.isFinite(s.mesh.radius) ? s.mesh.radius : 1;
  const len = Math.max(radius * 0.22, 1e-4) * 0.5 * s.supports.scale;
  const rgb = loadsColourPalette(opts?.theme ?? "dark").sp;
  // ndm as read from the model; when it is unknown, a model whose undeformed nodes all share one z is taken as
  // 2-D unless it shows 3-D DOFs: a restrained DOF above 3, or a fix mask longer than 3 (a flat slab pinned in
  // x, y and z writes [1,1,1,0,0,0]).
  const highDof = maskNdf > 3 || [...held.values()].some((d) => [...d].some((dof) => dof > 3));
  const planar = s.ndm.ndm === 2 || (s.ndm.ndm === null && !highDof && flatInZ([...buildNodeCoordsMap(s, blobs).values()]));
  const AXES: readonly Vec3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const kind = (dof: number): { rotation: boolean; axis: Vec3 } | null => {
    if (planar) return dof === 1 || dof === 2 ? { rotation: false, axis: AXES[dof - 1]! } : dof === 3 ? { rotation: true, axis: AXES[2]! } : null;
    return dof >= 1 && dof <= 3 ? { rotation: false, axis: AXES[dof - 1]! } : dof >= 4 && dof <= 6 ? { rotation: true, axis: AXES[dof - 4]! } : null;
  };
  const arrows: GlyphBuffers = { arrows: [], combs: [] };
  const arcs: GlyphBuffers = { arrows: [], combs: [] };
  // One representative record per node for thinning, then every glyph of the node takes its level.
  // One record per node, written as any record is, so it follows the record layout.
  const perNode: GlyphBuffers = { arrows: [], combs: [] };
  const glyphNode: { arc: boolean; node: number }[] = [];
  let nodes = 0;
  for (const [id, dofs] of held) {
    const tip = nodeCoords.get(id);
    if (!tip) continue;
    let drawn = false;
    for (const dof of [...dofs].sort((a, b) => a - b)) {
      const k = kind(dof);
      if (!k) continue;
      if (k.rotation) {
        pushArrowToPoint(arcs, tip, k.axis, len, rgb, 1);
        glyphNode.push({ arc: true, node: nodes });
      } else {
        pushArrowToPoint(arrows, tip, k.axis, len, rgb, 1, false, true);
        glyphNode.push({ arc: false, node: nodes });
      }
      drawn = true;
    }
    if (!drawn) continue;
    pushArrowToPoint(perNode, tip, [0, 0, 1], len, rgb, 1);
    nodes++;
  }
  const levels = new Float32Array(perNode.arrows);
  thinningLevels(levels, radius);
  const a = new Float32Array(arrows.arrows);
  const c = new Float32Array(arcs.arrows);
  const at = { arrow: 0, arc: 0 };
  for (const g of glyphNode) {
    const buf = g.arc ? c : a;
    const i = g.arc ? at.arc++ : at.arrow++;
    buf[i * ARROW_STRIDE + ARROW.level] = levels[g.node * ARROW_STRIDE + ARROW.level]!;
  }
  return { arrows: a, arcs: c, nodes };
}

