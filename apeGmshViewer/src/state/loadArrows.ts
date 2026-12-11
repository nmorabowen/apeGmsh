// Load arrows: the arrow and comb record layouts and the 3-D load geometry builder (split from state/loads.ts, VR4-a).

import type { ThemeMode } from "../theme/tokens.ts";
import { inactiveElements, inactiveMaskOver } from "./activation.ts";
import { sampleCmap } from "./contour.ts";
import type { BlobStore } from "./blobs.ts";
import { beamLocalAxes, elementTransformVecxzFromState } from "./lineDiagram.ts";
import type { Decl, DeclPath, State } from "./types.ts";
import { collectResolvedPatterns, isNonBeamTarget, joinNotices, loadsColourPalette, loadsUnitsOf, seriesNotice, skippedBeamNotice, undrawnNotice, type LoadsUnitLabels } from "./loadsCore.ts";

export interface Loads3DGeometry {
  /** One record per arrow, `ARROW_STRIDE` floats (see `ARROW`): drawn as instances by renderer/loads.ts. */
  readonly arrows: Float32Array;
  /** One record per comb bar, `COMB_STRIDE` floats: the two arrows whose tails it joins, and its colour. */
  readonly combs: Float32Array;
  /** The reference arrow length (world units): the model's bounding radius × 0.22 × the user scale. */
  readonly refLen: number;
  /** The model's bounding radius, which sets the thinning distances. */
  readonly radius: number;
  readonly nodalForcesCount: number;
  readonly nodalMomentsCount: number;
  readonly beamUniformCount: number;
  readonly beamPointCount: number;
  readonly surfacePressureCount: number;
  readonly spCount: number;
  readonly nodalForceArrows: number;
  readonly nodalMomentArrows: number;
  readonly elementLoadArrows: number;
  readonly spArrows: number;
  readonly skippedUnorientedBeams: number;
  readonly skippedBeamDecls: readonly DeclPath[];
  readonly notice: string | null;
  readonly maxForceMag: number;
  readonly maxMomentMag: number;
  readonly maxElementLoadMag: number;
  readonly maxBeamUniformMag: number;
  readonly maxBeamPointMag: number;
  readonly maxSurfacePressureMag: number;
  readonly maxSpMag: number;
  readonly maxSpTranslationMag: number;
  readonly maxSpRotationMag: number;
  readonly maxBaseExcitationMag: number;
  readonly units: LoadsUnitLabels;
}

export interface BuildLoads3DOptions {
  readonly theme?: ThemeMode;
  /** Optional deformed node coordinates (`nodeId -> [x, y, z]`) when `s.deform.on` is active. */
  readonly deformedNodeCoords?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Optional drawn line segment positions (6 floats per segment, deformed when `s.deform.on` is active). */
  readonly drawnLinePositions?: Float32Array;
  /** Optional drawn triangle positions (9 floats per triangle, deformed when `s.deform.on` is active). */
  readonly drawnTriPositions?: Float32Array;
}

// ---- 3-D Arrow & Comb Primitive Geometry Builder ----------------------------

/**
 * One arrow per record, `ARROW_STRIDE` floats: tip (3), unit direction (3),
 * nominal length in world units (1), sRGB colour (3), head count (1: 1 or 2),
 * mark (1: `BAR`), priority (1: magnitude over its kind's peak),
 * thinning level (1, `thinningLevels`), and anchor (1: `ANCHOR`, whether the
 * point is the arrow's tip or its tail). The renderer draws each record as an
 * instance (renderer/loads.ts): a line shaft and flat 2:1 heads sized in
 * pixels, with the shaft's length capped to a pixel band, so only the shader
 * knows where a tail-anchored arrow's tip lands.
 */
export const ARROW_STRIDE = 15;
export const ARROW = { tip: 0, dir: 3, len: 6, rgb: 7, heads: 10, bar: 11, priority: 12, level: 13, anchor: 14 } as const;
/** The `anchor` field: the record's point is the tip (a load or reaction, pointing at the node) or the tail (a nodal vector or a principal direction, starting at its node or Gauss point). */
export const ANCHOR = { tip: 0, tail: 1 } as const;
/** The `bar` field: no mark, an SP bar across the tip, or a reaction's 45° tick across the tail. */
export const BAR = { none: 0, sp: 1, tick: 2 } as const;

/**
 * One comb bar per record, `COMB_STRIDE` floats: the two arrows whose tails
 * it joins, each as tip (3), direction (3), nominal length (1), then sRGB
 * colour (3). The renderer places each end at its arrow's drawn tail, so the
 * bar follows the arrows' pixel caps. A zero direction pins the end to its tip.
 */
export const COMB_STRIDE = 17;

/** Thinning levels; level k keeps arrows at least `radius * 2^(k - THIN_LEVELS)` apart, the stronger first (level 0 keeps every arrow). */
export const THIN_LEVELS = 12;

export interface GlyphBuffers {
  readonly arrows: number[];
  readonly combs: number[];
}

export type Vec3 = readonly [number, number, number];

/** Push an arrow whose tip touches `tip`, pointing along `dir` (unit), `len` long at its nominal size. */
export function pushArrowToPoint(
  g: GlyphBuffers,
  tip: Vec3,
  dir: Vec3,
  len: number,
  rgb: Vec3,
  priority: number,
  doubleHead = false,
  spCrossbar = false,
): void {
  g.arrows.push(tip[0], tip[1], tip[2], dir[0], dir[1], dir[2], len, rgb[0], rgb[1], rgb[2], doubleHead ? 2 : 1, spCrossbar ? 1 : 0, priority, 0, ANCHOR.tip);
}

/** Push a comb bar joining the tails of two arrows (tip, unit or zero direction, nominal length). */
function pushComb(g: GlyphBuffers, a: { tip: Vec3; dir: Vec3; len: number }, b: { tip: Vec3; dir: Vec3; len: number }, rgb: Vec3): void {
  g.combs.push(a.tip[0], a.tip[1], a.tip[2], a.dir[0], a.dir[1], a.dir[2], a.len, b.tip[0], b.tip[1], b.tip[2], b.dir[0], b.dir[1], b.dir[2], b.len, rgb[0], rgb[1], rgb[2]);
}

/**
 * Write each arrow's thinning level into its record. Level k (1..THIN_LEVELS)
 * keeps, of the arrows kept at level k - 1 and in priority order, each arrow
 * with no stronger kept arrow closer than `radius * 2^(k - THIN_LEVELS)`; an
 * arrow's level is the last level that kept it. A distance, not a grid cell:
 * kept arrows are at least that far apart, and every dropped one has a
 * stronger arrow within it, so a curve thins evenly instead of in the grid's
 * pattern. The renderer shows the arrows whose level reaches the one its zoom
 * needs, so a dense load thins to one arrow per few pixels with no work on the
 * CPU per frame. Done once per rebuild.
 */
export function thinningLevels(arrows: Float32Array, radius: number): void {
  const n = arrows.length / ARROW_STRIDE;
  if (n === 0) return;
  let min = [Infinity, Infinity, Infinity];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) min[c] = Math.min(min[c]!, arrows[i * ARROW_STRIDE + c]!);
  min = min.map((v) => (Number.isFinite(v) ? v : 0));
  // Highest priority first, so a cluster keeps its largest load.
  let alive = Array.from({ length: n }, (_, i) => i).sort((a, b) => arrows[b * ARROW_STRIDE + ARROW.priority]! - arrows[a * ARROW_STRIDE + ARROW.priority]!);
  // Cells twice the distance wide: the ball of radius d around a point lies in the 2×2×2 block of cells on
  // the point's side of its own cell's centre, so 8 cells are searched, not 27.
  // Each cell holds the first kept arrow in it; `next` chains the others (no array per cell).
  const cells = new Map<number, number>();
  const next = new Int32Array(n);
  for (let k = 1; k <= THIN_LEVELS && alive.length > 0; k++) {
    const d = radius * 2 ** (k - THIN_LEVELS);
    const d2 = d * d;
    const w = 2 * d;
    const span = 2 ** (THIN_LEVELS - k + 1) + 4; // cells across the model's bounding box, with margin
    cells.clear();
    const kept: number[] = [];
    for (const i of alive) {
      const o = i * ARROW_STRIDE;
      const x = arrows[o]!, y = arrows[o + 1]!, z = arrows[o + 2]!;
      const fx = (x - min[0]!) / w + 1, fy = (y - min[1]!) / w + 1, fz = (z - min[2]!) / w + 1;
      const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
      const sx = fx - ix < 0.5 ? -1 : 1, sy = fy - iy < 0.5 ? -1 : 1, sz = fz - iz < 0.5 ? -1 : 1;
      let near = false;
      for (let m = 0; m < 8 && !near; m++) {
        for (let j = cells.get(((ix + (m & 1 ? sx : 0)) * span + (iy + (m & 2 ? sy : 0))) * span + (iz + (m & 4 ? sz : 0))) ?? -1; j >= 0; j = next[j]!) {
          const p = j * ARROW_STRIDE;
          const dx = arrows[p]! - x, dy = arrows[p + 1]! - y, dz = arrows[p + 2]! - z;
          if (dx * dx + dy * dy + dz * dz < d2) {
            near = true;
            break;
          }
        }
      }
      if (near) continue;
      const own = (ix * span + iy) * span + iz;
      next[i] = cells.get(own) ?? -1;
      cells.set(own, i);
      kept.push(i);
      arrows[o + ARROW.level] = k;
    }
    alive = kept;
  }
}

/**
 * `thinningLevels` decided per node: one record per node (its strongest glyph,
 * of any kind), then each glyph takes its node's level, so a node's components
 * and its moment show or hide together. `records` are views of one record each
 * (into any buffers), `nodes` the node each belongs to.
 */
export function thinningLevelsByNode(records: readonly Float32Array[], nodes: readonly number[], radius: number): void {
  const firstOf = new Map<number, number>();
  records.forEach((r, i) => {
    const k = firstOf.get(nodes[i]!);
    if (k === undefined || r[ARROW.priority]! > records[k]![ARROW.priority]!) firstOf.set(nodes[i]!, i);
  });
  const reps = [...firstOf.values()];
  const perNode = new Float32Array(reps.length * ARROW_STRIDE);
  reps.forEach((i, j) => perNode.set(records[i]!, j * ARROW_STRIDE));
  thinningLevels(perNode, radius);
  const levelOf = new Map<number, number>();
  reps.forEach((i, j) => levelOf.set(nodes[i]!, perNode[j * ARROW_STRIDE + ARROW.level]!));
  records.forEach((r, i) => (r[ARROW.level] = levelOf.get(nodes[i]!)!));
}

/** Half a reaction tick, in head lengths, along and across the shaft (renderer/loads.ts `TICK`). */
const TICK = Math.SQRT1_2 / 3;

/**
 * The arrows at their nominal size as plain segments and head triangles, a
 * head `headLen` long and lying in a fixed plane: the CPU twin of the
 * renderer's instance shader without its pixel sizing, for tests and probes.
 * The placement itself runs on the GPU (renderer/loads.ts `ARROW_VERTEX` over
 * its shaft and head templates): test/arrowAnchor.test.ts places the layer's
 * own template vertices by the compiled shader's formula and holds this to it.
 */
// test hook: GPU mirror of the arrow instance shader at nominal size
export function expandArrows(geom: Pick<Loads3DGeometry, "arrows" | "combs">, headLen: number): { linePositions: Float32Array; conePositions: Float32Array } {
  const lines: number[] = [];
  const cones: number[] = [];
  const at = (tip: Vec3, dir: Vec3, back: number): [number, number, number] => [tip[0] - dir[0] * back, tip[1] - dir[1] * back, tip[2] - dir[2] * back];
  for (let o = 0; o < geom.arrows.length; o += ARROW_STRIDE) {
    const a = geom.arrows;
    const dir: Vec3 = [a[o + 3]!, a[o + 4]!, a[o + 5]!];
    const len = a[o + ARROW.len]!;
    // A tail-anchored record's point is where the shaft starts: its tip is `len` along it.
    const ahead = a[o + ARROW.anchor] === ANCHOR.tail ? len : 0;
    const tip: Vec3 = [a[o]! + dir[0] * ahead, a[o + 1]! + dir[1] * ahead, a[o + 2]! + dir[2] * ahead];
    const h = Math.min(headLen, len);
    const side: Vec3 = Math.abs(dir[2]) < 0.9 ? [-dir[1], dir[0], 0] : [0, -dir[2], dir[1]];
    const sn = Math.hypot(...side) || 1;
    const across = (p: Vec3, w: number): number[] => [p[0] + (side[0] / sn) * w, p[1] + (side[1] / sn) * w, p[2] + (side[2] / sn) * w];
    if (len > h) lines.push(...at(tip, dir, len), ...at(tip, dir, h));
    for (let k = 0; k < a[o + ARROW.heads]!; k++) {
      const t = at(tip, dir, k * 0.72 * h);
      const b = at(tip, dir, (1 + k * 0.72) * h);
      cones.push(...t, ...across(b, -h / 4), ...across(b, h / 4));
    }
    if (a[o + ARROW.bar] === BAR.sp) lines.push(...across(tip, -h / 2), ...across(tip, h / 2));
    // A reaction's tick: a fifth of the shaft in from its tail, at 45 degrees, 2/3 of a head long.
    if (a[o + ARROW.bar] === BAR.tick) lines.push(...across(at(tip, dir, 0.8 * len - TICK * h), -TICK * h), ...across(at(tip, dir, 0.8 * len + TICK * h), TICK * h));
  }
  for (let o = 0; o < geom.combs.length; o += COMB_STRIDE) {
    const c = geom.combs;
    lines.push(...at([c[o]!, c[o + 1]!, c[o + 2]!], [c[o + 3]!, c[o + 4]!, c[o + 5]!], c[o + 6]!));
    lines.push(...at([c[o + 7]!, c[o + 8]!, c[o + 9]!], [c[o + 10]!, c[o + 11]!, c[o + 12]!], c[o + 13]!));
  }
  return { linePositions: new Float32Array(lines), conePositions: new Float32Array(cones) };
}

export function buildNodeCoordsMap(
  s: State,
  blobs: BlobStore,
  opts?: BuildLoads3DOptions,
): Map<number, [number, number, number]> {
  const out = new Map<number, [number, number, number]>();
  const mesh = s.mesh;
  if (!mesh) return out;

  if (mesh.nodes && blobs.has(mesh.nodes.ids) && blobs.has(mesh.nodes.xyz)) {
    const ids = blobs.get(mesh.nodes.ids) as Float64Array;
    const xyz = blobs.get(mesh.nodes.xyz) as Float64Array;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i]!;
      out.set(id, [xyz[i * 3]!, xyz[i * 3 + 1]!, xyz[i * 3 + 2]!]);
    }
  }

  // Also index drawn vertex nodes (covers synthetic test meshes without `mesh.nodes` and deformed vertex positions)
  const linePos = opts?.drawnLinePositions ?? (blobs.has(mesh.linePositions) ? blobs.f32(mesh.linePositions) : null);
  if (linePos && blobs.has(mesh.vertexNodes.line)) {
    const vNodes = blobs.get(mesh.vertexNodes.line) as Float64Array;
    const nVerts = Math.min(vNodes.length, Math.floor(linePos.length / 3));
    for (let i = 0; i < nVerts; i++) {
      const nid = vNodes[i]!;
      if (opts?.drawnLinePositions || !out.has(nid)) {
        out.set(nid, [linePos[i * 3]!, linePos[i * 3 + 1]!, linePos[i * 3 + 2]!]);
      }
    }
  }
  const triPos = opts?.drawnTriPositions ?? (blobs.has(mesh.triPositions) ? blobs.f32(mesh.triPositions) : null);
  if (triPos && blobs.has(mesh.vertexNodes.tri)) {
    const vNodes = blobs.get(mesh.vertexNodes.tri) as Float64Array;
    const nVerts = Math.min(vNodes.length, Math.floor(triPos.length / 3));
    for (let i = 0; i < nVerts; i++) {
      const nid = vNodes[i]!;
      if (opts?.drawnTriPositions || !out.has(nid)) {
        out.set(nid, [triPos[i * 3]!, triPos[i * 3 + 1]!, triPos[i * 3 + 2]!]);
      }
    }
  }

  if (opts?.deformedNodeCoords) {
    for (const [nid, xyz] of opts.deformedNodeCoords) {
      out.set(nid, [xyz[0], xyz[1], xyz[2]]);
    }
  }
  return out;
}

function isElementVisible(s: State, declPath: DeclPath, hiddenSet: ReadonlySet<DeclPath>, inactiveMask: Uint8Array | null, elemIndexMap: ReadonlyMap<DeclPath, number>): boolean {
  if (hiddenSet.has(declPath)) return false;
  const d = s.decls[declPath];
  if (!d) return false;
  if (d.element && d.element.groups.length > 0 && d.element.groups.every((g) => hiddenSet.has(g))) {
    return false;
  }
  if (inactiveMask) {
    const idx = elemIndexMap.get(declPath);
    if (idx !== undefined && inactiveMask[idx] === 1) return false;
  }
  return true;
}

/**
 * Build the 3-D arrow, moment, comb, surface-pressure, and prescribed-SP
 * geometry for the currently active patterns/cases in `s`.
 */
export function buildLoads3D(
  s: State,
  blobs: BlobStore,
  opts?: BuildLoads3DOptions,
): Loads3DGeometry {
  const units = loadsUnitsOf(s);
  const empty = (): Loads3DGeometry => {
    const z = new Float32Array(0);
    return {
      arrows: z,
      combs: z,
      refLen: 0,
      radius: 0,
      nodalForcesCount: 0,
      nodalMomentsCount: 0,
      beamUniformCount: 0,
      beamPointCount: 0,
      surfacePressureCount: 0,
      spCount: 0,
      nodalForceArrows: 0,
      nodalMomentArrows: 0,
      elementLoadArrows: 0,
      spArrows: 0,
      skippedUnorientedBeams: 0,
      skippedBeamDecls: [],
      notice: null,
      maxForceMag: 0,
      maxMomentMag: 0,
      maxElementLoadMag: 0,
      maxBeamUniformMag: 0,
      maxBeamPointMag: 0,
      maxSurfacePressureMag: 0,
      maxSpMag: 0,
      maxSpTranslationMag: 0,
      maxSpRotationMag: 0,
      maxBaseExcitationMag: 0,
      units,
    };
  };

  if (!s.mesh) return empty();

  const { patterns } = collectResolvedPatterns(s);
  const activePatterns = patterns.filter((p) => p.entry.active);
  if (activePatterns.length === 0) return empty();

  const palette = loadsColourPalette(opts?.theme ?? "dark");
  const nodeCoords = buildNodeCoordsMap(s, blobs, opts);
  const hiddenSet = new Set(s.visibility.hidden);
  // The stage on screen's inactive elements (state/activation.ts, the viewport's own), and on a picked
  // /sequence stage too: their loads are not drawn. A mask of another length than the mesh is refused.
  const inactiveMask = inactiveMaskOver(inactiveElements(s, true), s.mesh.elements.length);
  const elemIndexMap = new Map<DeclPath, number>();
  s.mesh.elements.forEach((p, idx) => elemIndexMap.set(p, idx));

  // Build element lookup maps (by ops_tag, by femId, and by physical_group name)
  const byOpsTag = new Map<number, DeclPath>();
  const byFemId = new Map<number, DeclPath>();
  const byPgName = new Map<string, DeclPath[]>();
  for (const [path, d] of Object.entries(s.decls)) {
    if (d.kind !== "element" || !d.element) continue;
    if (d.element.femId !== null) byFemId.set(d.element.femId, path);
    for (const m of d.element.metas) byOpsTag.set(m.tag, path);
    for (const gPath of d.element.groups) {
      const gName = s.decls[gPath]?.name ?? gPath.split("/").pop() ?? "";
      if (gName) {
        let list = byPgName.get(gName);
        if (!list) {
          list = [];
          byPgName.set(gName, list);
        }
        list.push(path);
      }
    }
  }

  // Index drawn line segments and triangles by DeclPath
  const linePosBlob = opts?.drawnLinePositions ?? (blobs.has(s.mesh.linePositions) ? blobs.f32(s.mesh.linePositions) : new Float32Array(0));
  const lineElemBlob = blobs.has(s.mesh.lineElement) ? blobs.i32(s.mesh.lineElement) : new Int32Array(0);
  const lineSegsByDecl = new Map<DeclPath, { startSeg: number; endSeg: number }>();
  for (let seg = 0; seg < lineElemBlob.length; seg++) {
    const eIdx = lineElemBlob[seg]!;
    const decl = s.mesh.elements[eIdx];
    if (!decl) continue;
    const cur = lineSegsByDecl.get(decl);
    if (cur) cur.endSeg = seg;
    else lineSegsByDecl.set(decl, { startSeg: seg, endSeg: seg });
  }

  const triPosBlob = opts?.drawnTriPositions ?? (blobs.has(s.mesh.triPositions) ? blobs.f32(s.mesh.triPositions) : new Float32Array(0));
  const triElemBlob = blobs.has(s.mesh.triElement) ? blobs.i32(s.mesh.triElement) : new Int32Array(0);
  const trisByDecl = new Map<DeclPath, number[]>();
  for (let tri = 0; tri < triElemBlob.length; tri++) {
    const eIdx = triElemBlob[tri]!;
    const decl = s.mesh.elements[eIdx];
    if (!decl) continue;
    let list = trisByDecl.get(decl);
    if (!list) {
      list = [];
      trisByDecl.set(decl, list);
    }
    list.push(tri);
  }

  // Helper to get element node IDs from connectivity block or inlineNodes
  const elementNodesOf = (d: Decl): number[] => {
    if (!d.element) return [];
    if (d.element.inlineNodes.length > 0) return [...d.element.inlineNodes];
    if (d.element.cell) {
      const blk = s.blocks[d.element.cell.block];
      if (blk && blobs.has(blk.connectivity)) {
        const conn = blobs.get(blk.connectivity) as Float64Array;
        const start = d.element.cell.row * blk.npe;
        const nodes: number[] = [];
        for (let k = 0; k < blk.npe; k++) nodes.push(conn[start + k]!);
        return nodes;
      }
    }
    return [];
  };

  // Characteristic glyph length from model bounding sphere
  const radius = s.mesh.radius > 0 && Number.isFinite(s.mesh.radius) ? s.mesh.radius : 1;
  const baseLen = Math.max(radius * 0.22, 1e-4) * s.loads.scale;
  const is2D = s.ndm.ndm === 2;

  // 1. Aggregate nodal forces and moments by nodeId across active patterns
  const nodalForcesByNode = new Map<number, [number, number, number]>();
  const nodalMomentsByNode = new Map<number, [number, number, number]>();
  const spVecByNode = new Map<number, { trans: [number, number, number]; rot: [number, number, number] }>();
  let maxBaseExcitationMag = 0;

  for (const pat of activePatterns) {
    const factor = pat.entry.seriesFactor;
    if (s.loads.showNodalForces || s.loads.showNodalMoments) {
      for (const nl of pat.nodalLoads) {
        if (!nodeCoords.has(nl.nodeId)) continue;
        if (s.loads.showNodalForces) {
          const fx = nl.force[0] * factor * units.force.factor;
          const fy = nl.force[1] * factor * units.force.factor;
          const fz = nl.force[2] * factor * units.force.factor;
          if (Math.hypot(fx, fy, fz) > 0) {
            const cur = nodalForcesByNode.get(nl.nodeId) ?? [0, 0, 0];
            nodalForcesByNode.set(nl.nodeId, [cur[0] + fx, cur[1] + fy, cur[2] + fz]);
          }
        }
        if (s.loads.showNodalMoments) {
          const mx = nl.moment[0] * factor * units.moment.factor;
          const my = nl.moment[1] * factor * units.moment.factor;
          const mz = nl.moment[2] * factor * units.moment.factor;
          if (Math.hypot(mx, my, mz) > 0) {
            const cur = nodalMomentsByNode.get(nl.nodeId) ?? [0, 0, 0];
            nodalMomentsByNode.set(nl.nodeId, [cur[0] + mx, cur[1] + my, cur[2] + mz]);
          }
        }
      }
    }

    if (s.loads.showSp) {
      for (const sp of pat.sps) {
        if (!nodeCoords.has(sp.nodeId)) continue;
        const entry = spVecByNode.get(sp.nodeId) ?? { trans: [0, 0, 0], rot: [0, 0, 0] };
        const val = sp.value * factor;
        if (is2D) {
          if (sp.dof === 1) entry.trans[0] += val * units.displacement.factor;
          else if (sp.dof === 2) entry.trans[1] += val * units.displacement.factor;
          else if (sp.dof === 3) entry.rot[2] += val * units.rotation.factor;
        } else {
          if (sp.dof >= 1 && sp.dof <= 3) entry.trans[sp.dof - 1]! += val * units.displacement.factor;
          else if (sp.dof >= 4 && sp.dof <= 6) entry.rot[sp.dof - 4]! += val * units.rotation.factor;
        }
        spVecByNode.set(sp.nodeId, entry);
      }
      if (pat.excitationDirection !== null) {
        const excMag = Math.abs(factor) * units.acceleration.factor;
        if (excMag > maxBaseExcitationMag) maxBaseExcitationMag = excMag;
      }
    }
  }

  let maxForceMag = 0;
  for (const f of nodalForcesByNode.values()) {
    const m = Math.hypot(f[0], f[1], f[2]);
    if (m > maxForceMag) maxForceMag = m;
  }
  let maxMomentMag = 0;
  for (const mVec of nodalMomentsByNode.values()) {
    const m = Math.hypot(mVec[0], mVec[1], mVec[2]);
    if (m > maxMomentMag) maxMomentMag = m;
  }
  let maxSpTranslationMag = 0;
  let maxSpRotationMag = 0;
  for (const sp of spVecByNode.values()) {
    const mt = Math.hypot(sp.trans[0], sp.trans[1], sp.trans[2]);
    const mr = Math.hypot(sp.rot[0], sp.rot[1], sp.rot[2]);
    if (mt > maxSpTranslationMag) maxSpTranslationMag = mt;
    if (mr > maxSpRotationMag) maxSpRotationMag = mr;
  }
  const maxSpMag = Math.max(maxSpTranslationMag, maxSpRotationMag, maxBaseExcitationMag);

  const g: GlyphBuffers = { arrows: [], combs: [] };
  // The arrow's colour: one colour for every load (the default), its load type's, or jet over
  // its magnitude relative to its own kind's peak (forces, moments and pressures have different units).
  const mono = palette.mono;
  const colourOf = (typeRgb: readonly [number, number, number], ratio: number): readonly [number, number, number] =>
    s.loads.colorBy === "type" ? typeRgb : s.loads.colorBy === "magnitude" ? sampleCmap("jet", ratio) : mono;

  let nodalForcesCount = 0;
  let nodalMomentsCount = 0;
  let beamUniformCount = 0;
  let beamPointCount = 0;
  let surfacePressureCount = 0;
  let spCount = 0;
  const skippedBeamSet = new Set<DeclPath>();

  // Render Nodal Forces
  if (s.loads.showNodalForces && maxForceMag > 0) {
    for (const [nodeId, f] of nodalForcesByNode) {
      const pt = nodeCoords.get(nodeId);
      if (!pt) continue;
      const mag = Math.hypot(f[0], f[1], f[2]);
      if (mag <= 1e-30) continue;
      const dir: [number, number, number] = [f[0] / mag, f[1] / mag, f[2] / mag];
      const len = baseLen * (0.35 + 0.65 * (mag / maxForceMag));
      pushArrowToPoint(g, pt, dir, len, colourOf(palette.force, mag / maxForceMag), mag / maxForceMag, false, false);
      nodalForcesCount++;
    }
  }

  // Render Nodal Moments (double-headed arrows along moment vector)
  if (s.loads.showNodalMoments && maxMomentMag > 0) {
    for (const [nodeId, mVec] of nodalMomentsByNode) {
      const pt = nodeCoords.get(nodeId);
      if (!pt) continue;
      const mag = Math.hypot(mVec[0], mVec[1], mVec[2]);
      if (mag <= 1e-30) continue;
      const dir: [number, number, number] = [mVec[0] / mag, mVec[1] / mag, mVec[2] / mag];
      const len = baseLen * (0.35 + 0.65 * (mag / maxMomentMag));
      pushArrowToPoint(g, pt, dir, len, colourOf(palette.moment, mag / maxMomentMag), mag / maxMomentMag, true, false);
      nodalMomentsCount++;
    }
  }

  // Render Prescribed Non-Homogeneous SPs & Base Excitation
  if (s.loads.showSp) {
    for (const [nodeId, sp] of spVecByNode) {
      const pt = nodeCoords.get(nodeId);
      if (!pt) continue;
      const tMag = Math.hypot(sp.trans[0], sp.trans[1], sp.trans[2]);
      if (tMag > 1e-30 && maxSpTranslationMag > 0) {
        const dir: [number, number, number] = [sp.trans[0] / tMag, sp.trans[1] / tMag, sp.trans[2] / tMag];
        const len = baseLen * 0.85 * (0.35 + 0.65 * (tMag / maxSpTranslationMag));
        pushArrowToPoint(g, pt, dir, len, colourOf(palette.sp, tMag / maxSpTranslationMag), tMag / maxSpTranslationMag, false, true);
        spCount++;
      }
      const rMag = Math.hypot(sp.rot[0], sp.rot[1], sp.rot[2]);
      if (rMag > 1e-30 && maxSpRotationMag > 0) {
        const dir: [number, number, number] = [sp.rot[0] / rMag, sp.rot[1] / rMag, sp.rot[2] / rMag];
        const len = baseLen * 0.85 * (0.35 + 0.65 * (rMag / maxSpRotationMag));
        pushArrowToPoint(g, pt, dir, len, colourOf(palette.sp, rMag / maxSpRotationMag), rMag / maxSpRotationMag, true, true);
        spCount++;
      }
    }
    // UniformExcitation base motion indicator at model center
    for (const pat of activePatterns) {
      if (pat.excitationDirection !== null) {
        const dIdx = pat.excitationDirection;
        const dir: [number, number, number] =
          dIdx === 1 ? [1, 0, 0] : dIdx === 2 ? [0, 1, 0] : [0, 0, 1];
        pushArrowToPoint(
          g,
          s.mesh.center,
          dir,
          baseLen * 1.1,
          colourOf(palette.sp, 1),
          1,
          false,
          true,
        );
        spCount++;
      }
    }
  }

  // Resolve and Render Distributed Element Loads (1D beamUniform/beamPoint & 2D/3D surfacePressure)
  let maxBeamUniformMag = 0;
  let maxBeamPointMag = 0;
  let maxSurfacePressureMag = 0;
  interface ResolvedBeamLoadItem {
    readonly decl: DeclPath;
    readonly kind: "beamUniform" | "beamPoint";
    readonly pStart: [number, number, number];
    readonly pEnd: [number, number, number];
    readonly worldVec: [number, number, number];
    readonly mag: number;
    /** The load at `span[1]` (a trapezoid); equal to `worldVec` when uniform. */
    readonly worldVecEnd: [number, number, number];
    readonly span: readonly [number, number];
    readonly xL: number;
  }
  interface ResolvedSurfaceLoadItem {
    readonly decl: DeclPath;
    readonly points: readonly [number, number, number][];
    readonly normal: [number, number, number];
    readonly mag: number;
  }

  const beamItems: ResolvedBeamLoadItem[] = [];
  const surfaceItems: ResolvedSurfaceLoadItem[] = [];

  if (s.loads.showElementLoads) {
    for (const pat of activePatterns) {
      const factor = pat.entry.seriesFactor;
      for (const elLoad of pat.elementLoads) {
        const targetDecls: DeclPath[] = [];
        for (const eid of elLoad.elementIds) {
          const decl =
            elLoad.idSpace === "ops_tag"
              ? (byOpsTag.get(eid) ?? byFemId.get(eid))
              : (byFemId.get(eid) ?? byOpsTag.get(eid));
          if (decl) targetDecls.push(decl);
        }
        if (targetDecls.length === 0 && elLoad.pgName) {
          const pgDecls = byPgName.get(elLoad.pgName) ?? [];
          targetDecls.push(...pgDecls);
        }

        for (const decl of targetDecls) {
          if (!isElementVisible(s, decl, hiddenSet, inactiveMask, elemIndexMap)) continue;
          if (isNonBeamTarget(s, elLoad, decl)) continue;
          const d = s.decls[decl];
          if (!d) continue;

          if (elLoad.kind === "beamUniform" || elLoad.kind === "beamPoint") {
            // Find beam endpoints pStart and pEnd
            let pStart: [number, number, number] | null = null;
            let pEnd: [number, number, number] | null = null;
            const segRange = lineSegsByDecl.get(decl);
            if (segRange && linePosBlob.length >= (segRange.endSeg + 1) * 6) {
              const o0 = segRange.startSeg * 6;
              const o1 = segRange.endSeg * 6;
              pStart = [linePosBlob[o0]!, linePosBlob[o0 + 1]!, linePosBlob[o0 + 2]!];
              pEnd = [linePosBlob[o1 + 3]!, linePosBlob[o1 + 4]!, linePosBlob[o1 + 5]!];
            } else {
              const eNodes = elementNodesOf(d);
              if (eNodes.length >= 2) {
                const c0 = nodeCoords.get(eNodes[0]!);
                const c1 = nodeCoords.get(eNodes[eNodes.length - 1]!);
                if (c0 && c1) {
                  pStart = [c0[0], c0[1], c0[2]];
                  pEnd = [c1[0], c1[1], c1[2]];
                }
              }
            }
            if (!pStart || !pEnd) continue;

            const dx = pEnd[0] - pStart[0];
            const dy = pEnd[1] - pStart[1];
            const dz = pEnd[2] - pStart[2];
            const L = Math.hypot(dx, dy, dz);
            if (!Number.isFinite(L) || L < 1e-12) continue;
            const xLocal: [number, number, number] = [dx / L, dy / L, dz / L];

            const unitConv = elLoad.kind === "beamPoint" ? units.force.factor : units.beamLoad.factor;
            let worldVec: [number, number, number];
            let worldVecEnd: [number, number, number] | null = null;

            if (elLoad.globalVector) {
              const g = elLoad.globalVector;
              worldVec = [g[0] * factor * unitConv, g[1] * factor * unitConv, g[2] * factor * unitConv];
              const ge = elLoad.globalVectorEnd;
              if (ge) worldVecEnd = [ge[0] * factor * unitConv, ge[1] * factor * unitConv, ge[2] * factor * unitConv];
            } else {
              const le = elLoad.localEnd ?? null;
              const hasTransverse =
                Math.abs(elLoad.wy) > 0 || Math.abs(elLoad.wz) > 0 || (le !== null && (Math.abs(le[0]) > 0 || Math.abs(le[1]) > 0));
              let yLocal: [number, number, number] = [0, 1, 0];
              let zLocal: [number, number, number] = [0, 0, 1];
              if (hasTransverse) {
                if (is2D) {
                  const axes = beamLocalAxes(xLocal, [0, 0, 1]);
                  if (!axes) {
                    skippedBeamSet.add(decl);
                    continue;
                  }
                  yLocal = axes.yLocal;
                  zLocal = axes.zLocal;
                } else {
                  // Strict fail-closed 3-D beam local frame rule: require explicit non-parallel vecxz
                  const vecxz = elementTransformVecxzFromState(s.decls, d);
                  if (!vecxz) {
                    skippedBeamSet.add(decl);
                    continue;
                  }
                  const vNorm = Math.hypot(vecxz[0], vecxz[1], vecxz[2]);
                  const dot = vecxz[0] * xLocal[0] + vecxz[1] * xLocal[1] + vecxz[2] * xLocal[2];
                  const zx = vecxz[0] - dot * xLocal[0];
                  const zy = vecxz[1] - dot * xLocal[1];
                  const zz = vecxz[2] - dot * xLocal[2];
                  const zNorm = Math.hypot(zx, zy, zz);
                  if (
                    !Number.isFinite(vNorm) ||
                    vNorm < 1e-12 ||
                    !Number.isFinite(zNorm) ||
                    zNorm < 1e-6 ||
                    zNorm < 1e-6 * vNorm
                  ) {
                    skippedBeamSet.add(decl);
                    continue;
                  }
                  const axes = beamLocalAxes(xLocal, vecxz);
                  if (!axes) {
                    skippedBeamSet.add(decl);
                    continue;
                  }
                  yLocal = axes.yLocal;
                  zLocal = axes.zLocal;
                }
              }
              const wx = elLoad.wx * factor * unitConv;
              const wy = elLoad.wy * factor * unitConv;
              const wz = elLoad.wz * factor * unitConv;
              worldVec = [
                wx * xLocal[0] + wy * yLocal[0] + wz * zLocal[0],
                wx * xLocal[1] + wy * yLocal[1] + wz * zLocal[1],
                wx * xLocal[2] + wy * yLocal[2] + wz * zLocal[2],
              ];
              if (le) {
                const [ey, ez, ex] = [le[0] * factor * unitConv, le[1] * factor * unitConv, le[2] * factor * unitConv];
                worldVecEnd = [
                  ex * xLocal[0] + ey * yLocal[0] + ez * zLocal[0],
                  ex * xLocal[1] + ey * yLocal[1] + ez * zLocal[1],
                  ex * xLocal[2] + ey * yLocal[2] + ez * zLocal[2],
                ];
              }
            }

            const mag = Math.hypot(worldVec[0], worldVec[1], worldVec[2]);
            const magEnd = worldVecEnd ? Math.hypot(...worldVecEnd) : mag;
            if (Math.max(mag, magEnd) <= 1e-30) continue;
            if (elLoad.kind === "beamPoint") {
              if (mag > maxBeamPointMag) maxBeamPointMag = mag;
            } else {
              maxBeamUniformMag = Math.max(maxBeamUniformMag, mag, magEnd);
            }
            beamItems.push({
              decl,
              kind: elLoad.kind,
              pStart,
              pEnd,
              worldVec,
              mag,
              worldVecEnd: worldVecEnd ?? worldVec,
              span: elLoad.span,
              xL: elLoad.xL,
            });
          } else if (elLoad.kind === "surfacePressure" || elLoad.kind === "bodyForce") {
            const tris = trisByDecl.get(decl);
            const pts: [number, number, number][] = [];
            let nx = 0, ny = 0, nz = 0;

            if (tris && tris.length > 0 && triPosBlob.length > 0) {
              let cx = 0, cy = 0, cz = 0, nVerts = 0;
              for (const tIdx of tris) {
                const o = tIdx * 9;
                if (o + 8 >= triPosBlob.length) continue;
                const ax = triPosBlob[o]!, ay = triPosBlob[o + 1]!, az = triPosBlob[o + 2]!;
                const bx = triPosBlob[o + 3]!, by = triPosBlob[o + 4]!, bz = triPosBlob[o + 5]!;
                const dx = triPosBlob[o + 6]!, dy = triPosBlob[o + 7]!, dz = triPosBlob[o + 8]!;
                const ux = bx - ax, uy = by - ay, uz = bz - az;
                const vx = dx - ax, vy = dy - ay, vz = dz - az;
                nx += uy * vz - uz * vy;
                ny += uz * vx - ux * vz;
                nz += ux * vy - uy * vx;
                cx += ax + bx + dx;
                cy += ay + by + dy;
                cz += az + bz + dz;
                nVerts += 3;
                pts.push([(ax + bx + dx) / 3, (ay + by + dy) / 3, (az + bz + dz) / 3]);
              }
              if (nVerts > 0) {
                pts.unshift([cx / nVerts, cy / nVerts, cz / nVerts]);
              }
            } else {
              const eNodes = elementNodesOf(d);
              const coords = eNodes.map((nid) => nodeCoords.get(nid)).filter((c): c is [number, number, number] => c !== undefined);
              if (coords.length >= 3) {
                const [a, b, c] = coords as [[number, number, number], [number, number, number], [number, number, number]];
                const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
                const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
                nx = uy * vz - uz * vy;
                ny = uz * vx - ux * vz;
                nz = ux * vy - uy * vx;
                const cx = coords.reduce((acc, p) => acc + p[0], 0) / coords.length;
                const cy = coords.reduce((acc, p) => acc + p[1], 0) / coords.length;
                const cz = coords.reduce((acc, p) => acc + p[2], 0) / coords.length;
                pts.push([cx, cy, cz]);
              }
            }

            if (pts.length === 0) continue;
            let normal: [number, number, number];
            let mag: number;
            if (elLoad.globalVector) {
              const gx = elLoad.globalVector[0] * factor * units.surfacePressure.factor;
              const gy = elLoad.globalVector[1] * factor * units.surfacePressure.factor;
              const gz = elLoad.globalVector[2] * factor * units.surfacePressure.factor;
              mag = Math.hypot(gx, gy, gz);
              if (mag <= 1e-30) continue;
              normal = [gx / mag, gy / mag, gz / mag];
            } else {
              const nNorm = Math.hypot(nx, ny, nz);
              if (!Number.isFinite(nNorm) || nNorm < 1e-12) continue;
              const pVal = elLoad.pressure * factor * units.surfacePressure.factor;
              mag = Math.abs(pVal);
              if (mag <= 1e-30) continue;
              const sign = Math.sign(pVal);
              normal = [(sign * nx) / nNorm, (sign * ny) / nNorm, (sign * nz) / nNorm];
            }
            if (mag > maxSurfacePressureMag) maxSurfacePressureMag = mag;
            surfaceItems.push({ decl, points: pts.slice(0, 5), normal, mag });
          }
        }
      }
    }

    // Emit 3-D primitives for beam loads
    for (const item of beamItems) {
      const kindMax = item.kind === "beamPoint" ? maxBeamPointMag : maxBeamUniformMag;
      if (item.kind === "beamPoint") {
        const dir: [number, number, number] = [
          item.worldVec[0] / item.mag,
          item.worldVec[1] / item.mag,
          item.worldVec[2] / item.mag,
        ];
        const len = baseLen * 0.75 * (0.35 + 0.65 * (item.mag / (kindMax || 1)));
        const pt: [number, number, number] = [
          item.pStart[0] + item.xL * (item.pEnd[0] - item.pStart[0]),
          item.pStart[1] + item.xL * (item.pEnd[1] - item.pStart[1]),
          item.pStart[2] + item.xL * (item.pEnd[2] - item.pStart[2]),
        ];
        pushArrowToPoint(g, pt, dir, len, colourOf(palette.elementLoad, item.mag / (kindMax || 1)), item.mag / (kindMax || 1), false, false);
        beamPointCount++;
      } else {
        // Five ticks over the loaded span [aL, bL], each the load interpolated
        // linearly between its ends (a trapezoid; constant when uniform).
        const nTicks = 5;
        const [aL, bL] = item.span;
        const tails: { tip: [number, number, number]; dir: [number, number, number]; len: number }[] = [];
        for (let i = 0; i < nTicks; i++) {
          const w = i / (nTicks - 1);
          const u = aL + w * (bL - aL);
          const q: [number, number, number] = [
            item.worldVec[0] + w * (item.worldVecEnd[0] - item.worldVec[0]),
            item.worldVec[1] + w * (item.worldVecEnd[1] - item.worldVec[1]),
            item.worldVec[2] + w * (item.worldVecEnd[2] - item.worldVec[2]),
          ];
          const qMag = Math.hypot(q[0], q[1], q[2]);
          const pt: [number, number, number] = [
            item.pStart[0] + u * (item.pEnd[0] - item.pStart[0]),
            item.pStart[1] + u * (item.pEnd[1] - item.pStart[1]),
            item.pStart[2] + u * (item.pEnd[2] - item.pStart[2]),
          ];
          if (qMag <= 1e-30) {
            tails.push({ tip: pt, dir: [0, 0, 0], len: 0 });
            continue;
          }
          const dir: [number, number, number] = [q[0] / qMag, q[1] / qMag, q[2] / qMag];
          const len = baseLen * 0.75 * (0.35 + 0.65 * (qMag / (kindMax || 1)));
          tails.push({ tip: pt, dir, len });
          pushArrowToPoint(g, pt, dir, len, colourOf(palette.elementLoad, qMag / (kindMax || 1)), qMag / (kindMax || 1), false, false);
        }
        // Top profile bar connecting the comb arrow tails, wherever the renderer draws them
        for (let i = 0; i + 1 < tails.length; i++) {
          pushComb(g, tails[i]!, tails[i + 1]!, colourOf(palette.elementLoad, item.mag / (kindMax || 1)));
        }
        beamUniformCount++;
      }
    }

    // Emit 3-D primitives for surface pressure loads
    for (const item of surfaceItems) {
      const len = baseLen * 0.65 * (0.35 + 0.65 * (item.mag / (maxSurfacePressureMag || 1)));
      for (const pt of item.points) {
        pushArrowToPoint(g, pt, item.normal, len, colourOf(palette.elementLoad, item.mag / (maxSurfacePressureMag || 1)), item.mag / (maxSurfacePressureMag || 1), false, false);
      }
      surfacePressureCount++;
    }
  }

  const maxElementLoadMag = Math.max(maxBeamUniformMag, maxBeamPointMag, maxSurfacePressureMag);
  const skippedBeamDecls = [...skippedBeamSet];
  const skippedCount = skippedBeamDecls.length;
  const notice = joinNotices(seriesNotice(activePatterns), skippedBeamNotice(skippedCount), s.loads.showElementLoads ? undrawnNotice(activePatterns) : null);

  const arrows = new Float32Array(g.arrows);
  thinningLevels(arrows, radius);
  const elementLoadArrows = beamUniformCount * 5 + beamPointCount + surfacePressureCount;

  return {
    arrows,
    combs: new Float32Array(g.combs),
    refLen: baseLen,
    radius,
    nodalForcesCount,
    nodalMomentsCount,
    beamUniformCount,
    beamPointCount,
    surfacePressureCount,
    spCount,
    nodalForceArrows: nodalForcesCount,
    nodalMomentArrows: nodalMomentsCount,
    elementLoadArrows,
    spArrows: spCount,
    skippedUnorientedBeams: skippedCount,
    skippedBeamDecls,
    notice,
    maxForceMag,
    maxMomentMag,
    maxElementLoadMag,
    maxBeamUniformMag,
    maxBeamPointMag,
    maxSurfacePressureMag,
    maxSpMag,
    maxSpTranslationMag,
    maxSpRotationMag,
    maxBaseExcitationMag,
    units,
  };
}
