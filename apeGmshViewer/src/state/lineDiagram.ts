// Pure state, orientation, geometry, hover-needle, and multi-beam chain helpers
// for 1-D beam internal-force and section-deformation diagrams (Escalón 2).
//
// Pure: no three.js and no DOM, so every function runs in Node tests.
// Parity targets:
// - `src/apeGmsh/viewers/diagrams/_beam_geometry.py` (`compute_beam_local_axes`,
//   `default_vecxz`, `build_beam_diagram_geometry`),
// - `src/apeGmsh/viewers/diagrams/_line_force.py` (`LineForceDiagram`),
// - `src/apeGmsh/opensees/_response_catalog.py` (`local_force_station_signs`).

import {
  LINE_STATION_COMPONENTS,
  normalizeLineStationComponent,
  quaternionToZRec,
  type LineStationComponent,
} from "../schema/lineStation.ts";
import { climOf, type Clim } from "./contour.ts";
import {
  LINE_DIAGRAM_FIELDS,
  LINE_DIAGRAM_PREFERRED_COMPONENTS,
  type LineDiagramField,
} from "./lineDiagramFields.ts";
import {
  isBeamForceComponent,
  joinLadrunoElements,
  reconstructElementSpanDiagram,
  reconstructSpanDiagramsForStep,
  type BeamClosureCheckOptions,
  type LadrunoElementJoin,
} from "./spanLoads.ts";
import type {
  BeamChain,
  BeamChainJoint,
  BeamChainSpan,
  BeamChainStationPoint,
  LineDiagramBeamSummary,
  LineDiagramCmap,
  LineDiagramHoverReadout,
  LineDiagramPlane,
  LineDiagramState,
  State,
} from "./types.ts";

export {
  isBeamForceComponent,
  joinLadrunoElements,
  reconstructElementSpanDiagram,
  reconstructSpanDiagramsForStep,
  type BeamClosureCheckOptions,
  type LadrunoElementJoin,
};

export {
  LINE_STATION_COMPONENTS,
  normalizeLineStationComponent,
  quaternionToZRec,
  type BeamChain,
  type BeamChainJoint,
  type BeamChainSpan,
  type BeamChainStationPoint,
  type LineDiagramBeamSummary,
  type LineDiagramCmap,
  type LineDiagramHoverReadout,
  type LineDiagramPlane,
  type LineDiagramState,
  type LineStationComponent,
};

export {
  LINE_DIAGRAM_CMAP_NAMES,
  LINE_DIAGRAM_COMPONENT_META,
  LINE_DIAGRAM_FIELDS,
  LINE_DIAGRAM_PREFERRED_COMPONENTS,
  type LineDiagramComponentMeta,
  type LineDiagramField,
  type LineDiagramFieldName,
  defaultFlipSignFor,
  effectiveFlipSign,
  localAxisForComponent,
  requires3dFrame,
} from "./lineDiagramFields.ts";

export {
  type ElementJointOffset,
  beamLocalAxes,
  collectTransformJntOffsets,
  declTransformVecxz,
  defaultVecxz,
  elementTransformVecxzFromState,
  resolveElementJointOffset,
  screenExtrusionDirection,
} from "./beamAxes.ts";

export {
  type BeamDiagramSpan3D,
  type BuildLineDiagram3DOptions,
  type DiagramLabelAnchor,
  type LineDiagram3DGeometry,
  SIGN_NEG_RGB,
  SIGN_POS_RGB,
  SIGN_ZERO_RGB,
  type ZRecSource,
  buildLineDiagram3D,
  colorForValue,
  getLineDiagram3DBuildCount,
  resetLineDiagram3DBuildCount,
  signRampCss,
  stateObjectDigest,
  visibleLineDigest,
} from "./lineDiagram3D.ts";

export {
  type BeamChainInputSpan,
  type ChainableBeamSpan,
  type HoverNeedleResult,
  type HoverableBeamSpan,
  buildBeamChains,
  buildSelectedBeamChainsFromState,
  interpolateStationValue,
  projectHoverNeedle,
} from "./beamChains.ts";



export const initialLineDiagramState: LineDiagramState = {
  on: false,
  component: null,
  scale: 1,
  plane: "local",
  cmap: "sign",
  fill: true,
  flipSign: null,
  range: "history",
  fixed: null,
  stepRange: null,
  scan: null,
  notice: null,
  drawnBeams: [],
  chains: [],
  hover: null,
};

/** Default auto-picked component for a stage's `lineStations` (`Mz, My, Vy, Vz, N, T, ...`), or null when none is available. */
export function defaultLineDiagramComponent(available?: readonly string[]): LineStationComponent | null {
  if (!available || available.length === 0) return null;
  const set = new Set<LineStationComponent>();
  for (const raw of available) {
    const c = normalizeLineStationComponent(raw);
    if (c) set.add(c);
  }
  for (const pref of LINE_DIAGRAM_PREFERRED_COMPONENTS) {
    if (set.has(pref)) return pref;
  }
  return null;
}

/** Filter `LINE_DIAGRAM_FIELDS` to the components available in a `.ladruno` stage. */
export function lineDiagramFieldsOf(available: readonly string[]): LineDiagramField[] {
  const set = new Set<LineStationComponent>();
  for (const raw of available) {
    const c = normalizeLineStationComponent(raw);
    if (c) set.add(c);
  }
  const out: LineDiagramField[] = [];
  for (const f of LINE_DIAGRAM_FIELDS) {
    const comps = f.components.filter((c) => set.has(c.key));
    if (comps.length > 0) out.push({ ...f, components: comps });
  }
  return out;
}


/** Step and history-scan keys for a line-diagram component on a results stage. */
export function lineDiagramKeys(
  path: string,
  stageId: string,
  step: number,
  component: LineStationComponent,
): { step: string; scan: string } {
  const scan = `${path}|${stageId}|line:${component}`;
  return { scan, step: `${scan}|${step}` };
}

/** Current state's line-diagram step and scan keys, or null when not on a results step with a picked component. */
export function lineDiagramKeysOf(s: State): { step: string; scan: string } | null {
  const at = s.phase.at;
  const ld = s.lineDiagram;
  if (at?.kind !== "results" || !s.results || ld.component === null) return null;
  const st = s.results.stages[at.stage];
  if (!st || !st.lineStations?.includes(ld.component)) return null;
  return lineDiagramKeys(s.results.path, st.id, at.step, ld.component);
}

/** Current state's line-diagram colour range (`Clim`). */
export function lineDiagramClimOf(s: State): Clim {
  const keys = lineDiagramKeysOf(s);
  const ld = s.lineDiagram;
  if (!keys) return climOf(ld, null, null, "");
  const stepRange = ld.stepRange !== null && ld.stepRange.key === keys.step ? ld.stepRange : null;
  const clim = climOf(ld, stepRange, ld.scan, keys.scan);
  if (
    clim.mode === "history" &&
    stepRange !== null &&
    clim.min !== null &&
    clim.max !== null &&
    stepRange.min !== null &&
    stepRange.max !== null &&
    Number.isFinite(stepRange.min) &&
    Number.isFinite(stepRange.max)
  ) {
    return { ...clim, min: Math.min(clim.min, stepRange.min), max: Math.max(clim.max, stepRange.max) };
  }
  return clim;
}

