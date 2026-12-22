// Reactions: the recorded reaction components and the 3-D reaction arrow builder (split from state/loads.ts, VR4-a).

import { nodalFields, sampleCmap } from "./contour.ts";
import type { BlobStore } from "./blobs.ts";
import type { State } from "./types.ts";
import { loadsColourPalette, loadsUnitsOf } from "./loadsCore.ts";
import { ARROW, ARROW_STRIDE, BAR, pushArrowToPoint, thinningLevelsByNode, type BuildLoads3DOptions, type GlyphBuffers, type Vec3 } from "./loadArrows.ts";
import { buildNodeCoordsMap } from "./kernels/nodeCoords.ts";
import { supportedNodesOf } from "./supports.ts";

// ---- Reactions -----------------------------------------------------------------

/**
 * The components of one reaction kind a results stage records, x, y, z in that order; null for none. The names are
 * apeGmsh's (`reaction_<kind>_x`) or a `.ladruno` file's (`REACTION_FORCE/RFx`, `REACTION_MOMENT/RMx`), read by
 * contour.ts `nodalFields`; so a `.ladruno` moment group holding only `RMz` (ndm 2, perhaps a pore pressure) is no axis.
 */
function recordedReactionOf(s: State, kind: "force" | "moment"): readonly (string | null)[] | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results) return null;
  const stage = s.results.stages[at.stage];
  const groups = [`reaction_${kind}`, `REACTION_${kind.toUpperCase()}`];
  // A refused axis (a partial write) refuses the kind: a resultant of the axes that survived is a guessed value.
  const refused = (stage?.refusedNodal ?? []).some((r) => groups.some((g) => r.component === g || r.component.startsWith(`${g}/`) || r.component.startsWith(`${g}_`)));
  if (refused) return null;
  const field = nodalFields(stage?.nodal ?? []).find((f) => groups.includes(f.name));
  const comps = ["x", "y", "z"].map((c) => field?.components.find((k) => !k.magnitude && k.label === c)?.key ?? null);
  return comps.some((c) => c !== null) ? comps : null;
}

/** The reaction-force components a results stage records (`reaction_force_x` or `REACTION_FORCE/RFx`, then y, z); null for none. */
export const reactionComponentsOf = (s: State): readonly (string | null)[] | null => recordedReactionOf(s, "force");

/** The reaction-moment components a results stage records (`reaction_moment_x` or `REACTION_MOMENT/RMx`, then y, z); null for none. */
export const reactionMomentComponentsOf = (s: State): readonly (string | null)[] | null => recordedReactionOf(s, "moment");

/** A reaction glyph below this fraction of its kind's largest in the step is solver noise, not drawn. */
export const REACTION_FLOOR = 1e-6;

export interface Reactions3D {
  /** One record per force arrow, `ARROW_STRIDE` floats, its mark `BAR.tick`. */
  readonly arrows: Float32Array;
  /** One record per moment arc, `ARROW_STRIDE` floats: the tip is the node, the direction the moment axis (right-hand rule), the mark `BAR.tick`. */
  readonly arcs: Float32Array;
  /** Force arrows drawn: one per node for the resultant or one axis, up to three for `xyz`. */
  readonly count: number;
  /** Moment arcs drawn, counted the same way. */
  readonly arcCount: number;
  /** The step's largest force arrow (resultant or component, in the display units), which sets the longest arrow. */
  readonly maxMag: number;
  /** The step's largest moment arc, likewise. */
  readonly maxMoment: number;
}

/**
 * The reaction glyphs of one results step, at each node with a finite,
 * non-zero reaction: force arrows, and moment arcs (a half circle about the
 * moment axis, renderer/loads.ts `ARC_VERTEX`), along the resultant or along
 * the global axes as `s.reactions.component` asks (all three, or one; one axis
 * a kind does not record draws that kind's resultant only when no kind records
 * it, else nothing of that kind). Each
 * arrow's tip is on the node, pointing along its force (so it points at the
 * support from outside); each glyph carries the 45° reaction tick. Each kind's
 * lengths follow its own largest glyph, as the load arrows follow their peak,
 * so components compare with one another. `nodal` and `nodeIds` are the
 * step's rows and the stage's node ids.
 */
export function buildReactions3D(
  s: State,
  blobs: BlobStore,
  nodal: Readonly<Record<string, Float64Array>>,
  nodeIds: Float64Array,
  opts?: BuildLoads3DOptions,
): Reactions3D {
  const empty = new Float32Array(0);
  const none: Reactions3D = { arrows: empty, arcs: empty, count: 0, arcCount: 0, maxMag: 0, maxMoment: 0 };
  if (!s.mesh) return none;
  const rowsOf = (comps: readonly (string | null)[] | null, on: boolean) => (on && comps ? comps.map((c) => (c ? nodal[c] : undefined)) : null);
  const forceComps = reactionComponentsOf(s);
  const momentComps = reactionMomentComponentsOf(s);
  const forceRows = rowsOf(forceComps, s.reactions.forces);
  const momentRows = rowsOf(momentComps, s.reactions.moments);
  const has = (rows: (Float64Array | undefined)[] | null): rows is (Float64Array | undefined)[] => rows !== null && rows.some((r) => r);
  if (!has(forceRows) && !has(momentRows)) return none;
  const units = loadsUnitsOf(s);
  const nodeCoords = buildNodeCoordsMap(s, blobs, opts);
  // By default only the supports: a free node's residual or a constraint's force is not a reaction to draw.
  const supported = s.reactions.allNodes ? null : supportedNodesOf(s);
  const want = s.reactions.component;
  const picked = want === "xyz" ? [0, 1, 2] : want === "x" ? [0] : want === "y" ? [1] : want === "z" ? [2] : null;
  // A single axis a kind does not record (z on a 2-D model) draws that kind's resultant, as the card then shows.
  const anyRecords = (a: number) => !!forceComps?.[a] || !!momentComps?.[a];
  const axesFor = (comps: readonly (string | null)[] | null): number[] | null => {
    if (!picked || picked.length !== 1 || comps?.[picked[0]!]) return picked;
    // Not recorded by this kind: the resultant when no kind records the axis (the card does not offer it
    // then), else nothing of this kind (Z on a 2-D frame draws Mz, not the in-plane force).
    return anyRecords(picked[0]!) ? [] : null;
  };
  type Item = { tip: Vec3; vec: Vec3; mag: number; node: number; arc: boolean };
  const items: Item[] = [];
  const max = { force: 0, moment: 0 };
  let node = -1;
  const read = (rows: (Float64Array | undefined)[], i: number, factor: number): Vec3 | null => {
    const v = rows.map((r) => (r ? r[i]! : 0));
    return v.every(Number.isFinite) ? [v[0]! * factor, v[1]! * factor, v[2]! * factor] : null;
  };
  const add = (tip: Vec3, vec: Vec3, arc: boolean) => {
    const mag = Math.hypot(...vec);
    if (mag <= 1e-30) return;
    items.push({ tip, vec, mag, node, arc });
    const k = arc ? "moment" : "force";
    if (mag > max[k]) max[k] = mag;
  };
  for (let i = 0; i < nodeIds.length; i++) {
    if (supported && !supported.has(nodeIds[i]!)) continue;
    const tip = nodeCoords.get(nodeIds[i]!);
    if (!tip) continue;
    node++;
    for (const [rows, comps, factor, arc] of [[forceRows, forceComps, units.force.factor, false], [momentRows, momentComps, units.moment.factor, true]] as const) {
      if (!has(rows)) continue;
      const vec = read(rows, i, factor);
      if (!vec) continue;
      const axes = axesFor(comps);
      if (!axes) add(tip, vec, arc);
      else for (const a of axes) add(tip, [a === 0 ? vec[0] : 0, a === 1 ? vec[1] : 0, a === 2 ? vec[2] : 0], arc);
    }
  }
  // Solver noise is not a reaction: a component near 1e-12 where the true value is 0 would otherwise get
  // the shortest glyph, 35 % of the longest. Anything under 1e-6 of its kind's largest is left out.
  const kept = items.filter((it) => it.mag >= REACTION_FLOOR * (it.arc ? max.moment : max.force));
  items.length = 0;
  items.push(...kept);
  if (items.length === 0) return none;
  const radius = s.mesh.radius > 0 && Number.isFinite(s.mesh.radius) ? s.mesh.radius : 1;
  const baseLen = Math.max(radius * 0.22, 1e-4) * s.reactions.scale;
  const palette = loadsColourPalette(opts?.theme ?? "dark");
  const forces: GlyphBuffers = { arrows: [], combs: [] };
  const moments: GlyphBuffers = { arrows: [], combs: [] };
  const recordOf: number[] = [];
  for (const it of items) {
    const ratio = it.mag / (it.arc ? max.moment : max.force);
    const rgb = s.reactions.colorBy === "type" ? palette.reaction : s.reactions.colorBy === "magnitude" ? sampleCmap("jet", ratio) : palette.mono;
    const dir: Vec3 = [it.vec[0] / it.mag, it.vec[1] / it.mag, it.vec[2] / it.mag];
    const g = it.arc ? moments : forces;
    pushArrowToPoint(g, it.tip, dir, baseLen * (0.35 + 0.65 * ratio), rgb, ratio);
    g.arrows[g.arrows.length - ARROW_STRIDE + ARROW.bar] = BAR.tick;
    recordOf.push(g.arrows.length / ARROW_STRIDE - 1);
  }
  const arrows = new Float32Array(forces.arrows);
  const arcs = new Float32Array(moments.arrows);
  const recordAt = (i: number) => (items[i]!.arc ? arcs : arrows).subarray(recordOf[i]! * ARROW_STRIDE, (recordOf[i]! + 1) * ARROW_STRIDE);
  thinningLevelsByNode(items.map((_, i) => recordAt(i)), items.map((it) => it.node), radius);
  return { arrows, arcs, count: arrows.length / ARROW_STRIDE, arcCount: arcs.length / ARROW_STRIDE, maxMag: max.force, maxMoment: max.moment };
}
