// Pure 3-D structural loading and prescribed-SP selector & geometry builder.
//
// Pure: no three.js and no DOM, so every function runs in Node tests.
// Reads both `/opensees/patterns` (global and staged) and neutral
// `/loads/{nodal,element,sp}/{case}` tables, applies stage activation,
// `remove_sp`, `role="support_reaction"` filtering, optional `timeSeries`
// scaling λ(t), fail-closed 3-D beam `vecxz` checks, and `baseUnits`
// conversion (`resolveFieldUnits`).

import { elementTransformVecxzFromState } from "./lineDiagram.ts";
import { evaluatePatternFactor } from "./timeSeries.ts";
import type { DeclPath, DefObject, Definitions, State } from "./types.ts";
import { collectResolvedPatterns, isNonBeamTarget, joinNotices, nodesPerElement, seriesNotice, skippedBeamNotice, undrawnNotice, type LoadsSummary } from "./loadsCore.ts";
import { memoSelector } from "./memo.ts";

export { ARROW_STRIDE, ARROW, ANCHOR, BAR, COMB_STRIDE, THIN_LEVELS, pushArrowToPoint, thinningLevels, thinningLevelsByNode, expandArrows, buildNodeCoordsMap, buildLoads3D } from "./loadArrows.ts";
export type { GlyphBuffers, Vec3, Loads3DGeometry, BuildLoads3DOptions } from "./loadArrows.ts";
export { reactionComponentsOf, reactionMomentComponentsOf, REACTION_FLOOR, buildReactions3D } from "./reactions.ts";
export type { Reactions3D } from "./reactions.ts";
export { supportedNodesOf, supportsOf, buildSupports3D } from "./supports.ts";
export type { Supports3D } from "./supports.ts";
export { loadsColourPalette, loadsUnitsOf } from "./loadsCore.ts";
export type { ResolvedUnits, LoadsUnitLabels, LoadPatternCounts, LoadPatternEntry, LoadsPeaks, LoadsSummary } from "./loadsCore.ts";

// ---- Time Series Evaluation λ(t) --------------------------------------------

/**
 * The factor OpenSees applies to `pat`'s loads at step time `time`, `series(t)
 * * scaleFactor`, from the one evaluator (state/timeSeries.ts). `1` when `time`
 * is `null`: off a results step the loads are drawn at their nominal size.
 * Throws, naming the cause, when the factor cannot be evaluated: no model
 * definitions, no resolvable series, a series the viewer does not evaluate,
 * or a non-finite `time`. It never falls back to 1 there.
 */
export function evaluatePatternSeriesFactor(defs: Definitions | null, pat: DefObject, time: number | null): number {
  if (time === null) return 1;
  if (!defs) throw new Error(`pattern '${pat.groupName}' has no /opensees definitions to evaluate its timeSeries against`);
  const res = evaluatePatternFactor(defs, pat, time);
  if (!res.ok) throw new Error(res.reason);
  return res.factor;
}

/**
 * A step that leaves every series factor alone leaves the summary alone, but for its time.
 * `reads` names every part of the State `loadsSummaryOf` reads (it carries them): the key is
 * built on them, and test/state/memo.test.ts fails when the selector reads a part missing from it.
 */
const summaryOf = memoSelector(
  (s: State, resolved: ReturnType<typeof collectResolvedPatterns>) => {
    const { contour: c } = s;
    return [resolved.parsed, resolved.activeStageLabel, c.declaredUnits, c.sourceUnits, c.targetUnits, ...resolved.patterns.flatMap((p) => [p.entry.seriesFactor, p.entry.seriesRefusal])];
  },
  (_key, s, resolved) => summarize(s, resolved),
  { name: "loadsSummaryOf", reads: ["blocks", "contour", "decls", "definitions", "loads", "ndm", "neutralLoads", "phase", "results", "sequence", "stage"] },
);

/**
 * Pure summary of all load patterns and neutral load cases in `s`, their active
 * status for the current phase/stage, converted peak magnitudes per load kind,
 * and unit labels.
 */
export function loadsSummaryOf(s: State): LoadsSummary {
  const resolved = collectResolvedPatterns(s);
  return { ...summaryOf(s, resolved), time: resolved.time };
}
loadsSummaryOf.reads = summaryOf.reads;

function summarize(s: State, resolved: ReturnType<typeof collectResolvedPatterns>): Omit<LoadsSummary, "time"> {
  const { patterns, activeStageIndex, activeStageLabel, units } = resolved;
  const entries = patterns.map((p) => p.entry);
  const activeResolved = patterns.filter((p) => p.entry.active);
  const activePatterns = activeResolved.map((p) => p.entry);
  const is2D = s.ndm.ndm === 2;

  let nodalForces = 0;
  let nodalMoments = 0;
  let elementLoads = 0;
  let beamUniform = 0;
  let beamPoint = 0;
  let surfacePressure = 0;
  let sps = 0;
  let spTranslations = 0;
  let spRotations = 0;
  let baseExcitations = 0;

  const nodalForcesByNode = new Map<number, [number, number, number]>();
  const nodalMomentsByNode = new Map<number, [number, number, number]>();
  const spVecByNode = new Map<number, { trans: [number, number, number]; rot: [number, number, number] }>();

  let peakBeamUniform = 0;
  let peakBeamPoint = 0;
  let peakSurfacePressure = 0;
  let peakBaseExcitation = 0;
  const skippedBeamSet = new Set<DeclPath>();
  const targetSkips = new Map<string, number>();
  const skipTarget = (title: string, kind: string): void => {
    const key = `${kind} in ${title}`;
    targetSkips.set(key, (targetSkips.get(key) ?? 0) + 1);
  };

  // Element lookup maps: where each element load lands, and the 3-D beam vecxz check
  const byOpsTag = new Map<number, DeclPath>();
  const byFemId = new Map<number, DeclPath>();
  const byPgName = new Map<string, DeclPath[]>();
  if (s.loads.showElementLoads) {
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
  }

  for (const pat of activeResolved) {
    const p = pat.entry;
    const factor = p.seriesFactor;
    if (s.loads.showNodalForces) {
      nodalForces += p.counts.nodalForces;
      for (const nl of pat.nodalLoads) {
        const fx = nl.force[0] * factor * units.force.factor;
        const fy = nl.force[1] * factor * units.force.factor;
        const fz = nl.force[2] * factor * units.force.factor;
        if (Math.hypot(fx, fy, fz) > 0) {
          const cur = nodalForcesByNode.get(nl.nodeId) ?? [0, 0, 0];
          nodalForcesByNode.set(nl.nodeId, [cur[0] + fx, cur[1] + fy, cur[2] + fz]);
        }
      }
    }
    if (s.loads.showNodalMoments) {
      nodalMoments += p.counts.nodalMoments;
      for (const nl of pat.nodalLoads) {
        const mx = nl.moment[0] * factor * units.moment.factor;
        const my = nl.moment[1] * factor * units.moment.factor;
        const mz = nl.moment[2] * factor * units.moment.factor;
        if (Math.hypot(mx, my, mz) > 0) {
          const cur = nodalMomentsByNode.get(nl.nodeId) ?? [0, 0, 0];
          nodalMomentsByNode.set(nl.nodeId, [cur[0] + mx, cur[1] + my, cur[2] + mz]);
        }
      }
    }
    if (s.loads.showElementLoads) {
      elementLoads += p.counts.elementLoads;
      for (const el of pat.elementLoads) {
        const targetDecls: DeclPath[] = [];
        for (const eid of el.elementIds) {
          const decl =
            el.idSpace === "ops_tag"
              ? (byOpsTag.get(eid) ?? byFemId.get(eid))
              : (byFemId.get(eid) ?? byOpsTag.get(eid));
          if (decl) targetDecls.push(decl);
        }
        if (targetDecls.length === 0 && el.pgName) {
          targetDecls.push(...(byPgName.get(el.pgName) ?? []));
        }
        // What the drawing cannot place is named here, the notice the panel shows.
        if (targetDecls.some((dp) => isNonBeamTarget(s, el, dp))) {
          skipTarget(p.title, `${el.kind} on an element that is not a beam-column`);
          const beams = targetDecls.filter((dp) => !isNonBeamTarget(s, el, dp));
          targetDecls.length = 0;
          targetDecls.push(...beams);
        } else if (targetDecls.length === 0) {
          skipTarget(p.title, "element load on no element in the mesh");
        } else if (el.kind === "bodyForce" && targetDecls.some((dp) => nodesPerElement(s, dp) < 3)) {
          skipTarget(p.title, "bodyForce on a line element");
        } else if (el.kind === "surfacePressure" && targetDecls.some((dp) => nodesPerElement(s, dp) < 3)) {
          // The arrows place a pressure on a face (tris, else 3+ nodes): a line element gets none.
          skipTarget(p.title, "surfacePressure on a line element");
          const faces = targetDecls.filter((dp) => nodesPerElement(s, dp) >= 3);
          targetDecls.length = 0;
          targetDecls.push(...faces);
        }
        // A row the arrows skip on every target (the rule above) draws nothing, so it is
        // neither counted nor in the peak: it reaches the panel as the notice only (#3181).
        if (targetDecls.length > 0) {
          if (el.kind === "beamUniform") {
            beamUniform++;
            const rawMag = el.globalVector
              ? Math.max(Math.hypot(...el.globalVector), el.globalVectorEnd ? Math.hypot(...el.globalVectorEnd) : 0)
              : Math.max(Math.hypot(el.wy, el.wz, el.wx), el.localEnd ? Math.hypot(...el.localEnd) : 0);
            const conv = rawMag * Math.abs(factor) * units.beamLoad.factor;
            if (conv > peakBeamUniform) peakBeamUniform = conv;
          } else if (el.kind === "beamPoint") {
            beamPoint++;
            const rawMag = Math.hypot(el.wy, el.wz, el.wx);
            const conv = rawMag * Math.abs(factor) * units.force.factor;
            if (conv > peakBeamPoint) peakBeamPoint = conv;
          } else {
            surfacePressure++;
            const rawMag = el.globalVector
              ? Math.hypot(el.globalVector[0], el.globalVector[1], el.globalVector[2])
              : Math.abs(el.pressure);
            const conv = rawMag * Math.abs(factor) * units.surfacePressure.factor;
            if (conv > peakSurfacePressure) peakSurfacePressure = conv;
          }
        }
        if (
          !is2D &&
          (el.kind === "beamUniform" || el.kind === "beamPoint") &&
          !el.globalVector &&
          (Math.abs(el.wy) > 0 || Math.abs(el.wz) > 0 || (el.localEnd != null && (Math.abs(el.localEnd[0]) > 0 || Math.abs(el.localEnd[1]) > 0)))
        ) {
          for (const decl of targetDecls) {
            const d = s.decls[decl];
            if (!d) continue;
            const vecxz = elementTransformVecxzFromState(s.decls, d);
            if (!vecxz || Math.hypot(vecxz[0], vecxz[1], vecxz[2]) < 1e-6) {
              skippedBeamSet.add(decl);
            }
          }
        }
      }
    }
    if (s.loads.showSp) {
      sps += p.counts.sps + (s.loads.includeSupportReactions ? p.counts.spHolds : 0);
      for (const sp of pat.sps) {
        const entry = spVecByNode.get(sp.nodeId) ?? { trans: [0, 0, 0], rot: [0, 0, 0] };
        const val = sp.value * factor;
        const isRot = is2D ? sp.dof === 3 : sp.dof >= 4 && sp.dof <= 6;
        if (isRot) {
          spRotations++;
          if (is2D) entry.rot[2] += val * units.rotation.factor;
          else entry.rot[sp.dof - 4]! += val * units.rotation.factor;
        } else if (sp.dof >= 1 && sp.dof <= (is2D ? 2 : 3)) {
          spTranslations++;
          entry.trans[sp.dof - 1]! += val * units.displacement.factor;
        }
        spVecByNode.set(sp.nodeId, entry);
      }
      if (pat.excitationDirection !== null) {
        baseExcitations++;
        const excMag = Math.abs(factor) * units.acceleration.factor;
        if (excMag > peakBaseExcitation) peakBaseExcitation = excMag;
      }
    }
  }

  let peakNodalForce = 0;
  for (const f of nodalForcesByNode.values()) {
    const m = Math.hypot(f[0], f[1], f[2]);
    if (m > peakNodalForce) peakNodalForce = m;
  }
  let peakNodalMoment = 0;
  for (const mVec of nodalMomentsByNode.values()) {
    const m = Math.hypot(mVec[0], mVec[1], mVec[2]);
    if (m > peakNodalMoment) peakNodalMoment = m;
  }
  let peakSpTranslation = 0;
  let peakSpRotation = 0;
  for (const sp of spVecByNode.values()) {
    const mt = Math.hypot(sp.trans[0], sp.trans[1], sp.trans[2]);
    const mr = Math.hypot(sp.rot[0], sp.rot[1], sp.rot[2]);
    if (mt > peakSpTranslation) peakSpTranslation = mt;
    if (mr > peakSpRotation) peakSpRotation = mr;
  }

  const skippedCount = skippedBeamSet.size;
  const notice = joinNotices(
    seriesNotice(activeResolved),
    skippedBeamNotice(skippedCount),
    s.loads.showElementLoads ? undrawnNotice(activeResolved, [...targetSkips].map(([k, n]) => `${n} ${k}`)) : null,
  );

  const hasLoads = entries.some((e) => e.counts.total > 0);
  return {
    hasLoads,
    patterns: entries,
    activePatterns,
    activeStageIndex,
    activeStageLabel,
    units,
    counts: {
      nodalForces,
      nodalMoments,
      elementLoads,
      beamUniform,
      beamPoint,
      surfacePressure,
      sps,
      spTranslations,
      spRotations,
      baseExcitations,
      total: nodalForces + nodalMoments + elementLoads + sps,
    },
    peaks: {
      nodalForce: peakNodalForce,
      nodalMoment: peakNodalMoment,
      beamUniform: peakBeamUniform,
      beamPoint: peakBeamPoint,
      surfacePressure: peakSurfacePressure,
      spTranslation: peakSpTranslation,
      spRotation: peakSpRotation,
      baseExcitation: peakBaseExcitation,
    },
    skippedUnorientedBeams: skippedCount,
    notice,
  };
}

