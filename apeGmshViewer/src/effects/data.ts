// VR4-e: the read and data helpers of the effects (refusal parse, blob refs, model extras, step data, derived reads). Moved from effects.ts unchanged; imports nothing from it.

import type { ModelFile } from "../model/types.ts";
import type { LadrunoHingeStep, LadrunoLineStationStep, LadrunoSpringStep } from "../reader/ladruno.ts";
import { GEOMETRY_TARGET, NEUTRAL_TARGET, OPENSEES_TARGET, PROVENANCE_TARGET, ZONE_FLOOR } from "../reader/read.ts";
import type { BlobStore } from "../state/blobs.ts";
import type { loadModel } from "../state/load.ts";
import type { ElementComponent } from "./../state/contour.ts";
import { derivedGroupValues, planeMapOf, type DerivedName, type PlaneRecovery, type TensorGroup } from "../state/tensor.ts";
import type { VertexDisplacement } from "../state/deform.ts";
import type { BlobRef, Lineage, ResultsStage, StageElements, State, ZoneStatus } from "../state/types.ts";

const TARGET = { neutral: NEUTRAL_TARGET, opensees: OPENSEES_TARGET, geometry: GEOMETRY_TARGET, provenance: PROVENANCE_TARGET } as const;

/**
 * A reader refusal, from the message the reader throws (`<zone>_schema_version
 * <version>: <reason>`): the zone, its version, the range this app accepts
 * (the zone's floor through the current major, from the reader's one floor
 * table; a later minor is read with a banner, so it is not a refusal) and
 * whether the file is ahead of this app (a newer major) or below the floor.
 * Any other message is a plain load failure. (#1303 owns the reader's policy;
 * a structured refusal across the bridge would retire this parse.)
 */
export function parseRefusal(error: string): { zone: string; version: string; accepted: string; newer: boolean; reason: string } | null {
  const m = /^(neutral|opensees|geometry|provenance)_schema_version (\d+)\.(\d+)\.(\d+): (.+)$/.exec(error);
  if (!m) return null;
  // `/sequence` is not here: its refusal is a zone status (`SequenceZone`), never a thrown message.
  const zone = m[1] as keyof typeof TARGET;
  const major = Number(m[2]);
  const t = TARGET[zone];
  const accepted = `${t.major}.${ZONE_FLOOR[zone]} and any later ${t.major}.x`;
  return { zone, version: `${major}.${m[3]}.${m[4]}`, accepted, newer: major > t.major, reason: m[5]! };
}

/** Every BlobRef the state holds (what the BlobStore keeps after a load). */
export function blobRefsOf(s: State): BlobRef[] {
  const out: BlobRef[] = [];
  for (const r of s.materialTest.runs) if (r.curves) out.push(r.curves.strain, r.curves.stress, r.curves.tangent);
  if (s.mesh) {
    const m = s.mesh;
    out.push(m.linePositions, m.triPositions, m.edgePositions, m.lineElement, m.triElement, m.lineGroup, m.triGroup);
    if (m.frameExtrusion) {
      const f = m.frameExtrusion;
      out.push(
        f.triPositions,
        f.triNodes,
        f.triSegments,
        f.triElementIds,
        f.triElement,
        f.triGroup,
        f.edgePositions,
        f.edgeNodes,
        f.edgeSegments,
        f.extrudedSegmentMask,
        f.clearLinePositions,
        f.offsetLinePositions,
        f.offsetLineNodes,
        f.offsetLineSegments,
        f.offsetJointPositions,
        f.offsetJointNodes,
        f.offsetJointSegments,
      );
    }
    if (m.shellThickness) out.push(m.shellThickness.tri);
  }
  for (const d of Object.values(s.decls)) if (d.group) out.push(d.group.ids);
  for (const b of s.blocks) out.push(b.connectivity);
  if (s.geometry) out.push(s.geometry.curvePositions, s.geometry.surfacePositions, s.geometry.pointPositions);
  // V4c1: the node tag of every drawn vertex, and each results stage's nodal `_ids`.
  if (s.mesh) out.push(s.mesh.vertexNodes.line, s.mesh.vertexNodes.tri, s.mesh.vertexNodes.edge);
  for (const st of s.results?.stages ?? []) if (st.nodeIds) out.push(st.nodeIds);
  // V4c2a: each gauss group's element ids (a verified file only).
  for (const st of s.results?.stages ?? []) for (const g of st.gauss) if (g.elementIds) out.push(g.elementIds);
  for (const st of s.results?.stages ?? []) for (const g of st.layers ?? []) for (const r of [g.elementIds, g.quaternions, g.recorded, g.thickness]) if (r) out.push(r);
  // V4e3: every node, interior ones too (the cut face's points).
  if (s.mesh?.nodes) out.push(s.mesh.nodes.ids, s.mesh.nodes.xyz);
  // opensees 2.41.0: the geometry nodes the deformed shape places.
  const gn = s.mesh?.geometryNodes;
  if (gn) out.push(gn.tags, gn.diaphragm, ...gn.diaphragms.map((d) => d.nodes));
  return out;
}

/**
 * V4e3: a model load with its node table in the mesh (`MeshInfo.nodes`): the
 * cut face of a solid meets interior nodes no drawn face has, so the caps
 * need every node's position, not the drawn vertices'.
 */
export function withNodes<L extends ReturnType<typeof loadModel>>(load: L, model: ModelFile, blobs: BlobStore): L {
  const n = model.nodeIds.length;
  if (model.nodeCoords.length !== 3 * n) throw new RangeError(`model: ${model.nodeCoords.length} coordinates for ${n} nodes`);
  const nodes = { ids: blobs.put("model/nodes/ids", model.nodeIds), xyz: blobs.put("model/nodes/xyz", model.nodeCoords, [n, 3]) };
  // opensees 2.41.0: the mesh nodes the deck does not declare, which the deformed shape places from the analysis nodes.
  const gn = model.opensees?.geometryNodes;
  const geometryNodes = gn && gn.tags.length
    ? {
        tags: blobs.put("model/geometryNodes/tags", gn.tags),
        diaphragm: blobs.put("model/geometryNodes/diaphragm", gn.diaphragm),
        diaphragms: gn.diaphragms.map((d, i) => ({ perp: d.perp, nodes: blobs.put(`model/geometryNodes/diaphragm${i}`, d.nodes) })),
      }
    : null;
  return { ...load, mesh: { ...load.mesh, nodes, ...(geometryNodes ? { geometryNodes } : {}) } };
}


/**
 * A /provenance read error as the model artifact's zone status; the model
 * loads either way. A version refusal is `refused` ("written by an older /
 * newer apeGmsh"); any other error (a bad sha256, a backslash path, a broken
 * table) is `malformed`, with the reader's message, which names the path.
 */
export function provenanceStatus(a: { ok: false; error: string }): ZoneStatus {
  const r = parseRefusal(a.error);
  if (r && r.zone === "provenance") return { status: "refused", version: r.version, accepted: r.accepted, newer: r.newer, reason: r.reason };
  return { status: "malformed", reason: a.error };
}

/**
 * The V4b parts of an `openModel` answer as `loadModel` takes them: a lineage
 * or element-tag read that failed is a loud warning, and the model loads
 * without it (results then do not pair, or activation is not applied, and
 * the banner says why).
 */
export function modelExtras(res: {
  lineage?: { ok: true; lineage: Lineage | null } | { ok: false; error: string };
  stageElements?: { ok: true; sets: Record<string, number[]> } | { ok: false; error: string };
}): { lineage: Lineage | null; stageElements: StageElements; warnings: string[] } {
  const warnings: string[] = [];
  const l = res.lineage;
  if (l && !l.ok) warnings.push(`/meta/lineage could not be read (results cannot pair with this model): ${l.error}`);
  const e = res.stageElements;
  const stageElements: StageElements = !e ? { status: "none" } : e.ok ? { status: "ready", sets: e.sets } : { status: "error", reason: e.error };
  return { lineage: l?.ok ? l.lineage : null, stageElements, warnings };
}

/**
 * V4d: the displacement of every drawn-or-not vertex at the step shown,
 * through the vertex node ids (state/deform.ts), and the key it is for
 * (selectors `deformView(...).keys.disp`). Kept here, outside the store.
 */
/** Element-wise equality of two arrays (beam stations compared step to step). */
export function sameArray(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
}

export interface DisplacementData {
  key: string;
  line: VertexDisplacement;
  tri: VertexDisplacement;
  /** the outline edges (2 vertices each), through their own node ids */
  edge: VertexDisplacement;
  frameTri?: VertexDisplacement;
  frameEdge?: VertexDisplacement;
  offsetLine?: VertexDisplacement;
  offsetJoint?: VertexDisplacement;
  /** the step's nodal rows and their columns, for what is placed between nodes (state/gaussPoints.ts) */
  nodal?: { column: ReadonlyMap<number, number>; rows: readonly [Float64Array, Float64Array, Float64Array | null] };
}

/** The current results step's data: kept here, outside the store, and only the latest one (D5). */
export interface StepData {
  stage: number;
  step: number;
  nodal: Record<string, Float64Array>;
  /**
   * V4c2a: the element component fetched with the step, or null; and its values by gauss group, (E * G,) element-major.
   * VA6d: a derived scalar's key (`von_mises_stress`), its values computed from the step's tensor read.
   */
  element: string | null;
  gauss: Record<string, Float64Array>;
  /** The Principal card's tensor components fetched with the step, by component then group; absent with none asked */
  tensor?: Record<string, Record<string, Float64Array>>;
  /** The Cracks card's layered-shell values fetched with the step, by group (main/results.ts `StepAnswer.layers`) */
  layers?: Record<string, { values: Float64Array; layers: number[] }>;
  /** Line diagram component fetched with the step, or null */
  lineDiagram?: LadrunoLineStationStep | null;
  /** Refusal message when the step's line-station read failed while nodal/gauss succeeded */
  lineDiagramError?: string | null;
  /** The zero-length springs' force, fetched while the Springs card is on (absent: not asked; null: the read failed) */
  springs?: LadrunoSpringStep | null;
  /** Why the springs' read failed */
  springsError?: string | null;
  /** The beams' `hingeSummary`, fetched while the Hinges card is on (absent: not asked; null: the read failed) */
  hinges?: LadrunoHingeStep | null;
  hingesError?: string | null;
  /** The deformed shape's baseline step and its nodal rows, read with the step while one is set (`DeformState.baseline`) */
  baseline?: { step: number; nodal: Record<string, Float64Array> };
}

/**
 * VA6d: what a derived scalar reads with a step: its tensor components, and
 * for each group its tensor slots, value count and the out-of-plane recovery
 * (its element ids and the model's plane map, F1).
 */
export interface DerivedRead {
  name: DerivedName;
  components: string[];
  groups: { group: TensorGroup; n: number; plane: PlaneRecovery }[];
}

/** The read a derived element component needs, or null for a stored one; a group the stage does not list, or without its element ids, is an error. */
export function derivedReadOf(component: ElementComponent, st: ResultsStage, s: State, blobs: BlobStore): DerivedRead | null {
  const d = component.derived;
  if (!d) return null;
  const map = planeMapOf(s.decls);
  return {
    name: d.name,
    components: d.tensor.components,
    groups: d.tensor.groups.map((group) => {
      const g = st.gauss.find((x) => x.id === group.id);
      if (!g) throw new Error(`${d.name}: stage ${st.id} has no gauss group ${group.id}`);
      const eids = g.elementIds ? blobs.get(g.elementIds) : undefined;
      if (!(eids instanceof Float64Array)) throw new Error(`${d.name}: the element ids of group ${group.id} are not loaded`);
      return { group, n: g.nElements * g.nGauss, plane: { map, eids, nGauss: g.nGauss } };
    }),
  };
}

/** A derived scalar's values by gauss group, from one step's tensor read (state/tensor.ts `derivedGroupValues`). */
export function derivedBlocks(d: DerivedRead, tensor: Readonly<Record<string, Readonly<Record<string, Float64Array>>>>): Record<string, Float64Array> {
  const out: Record<string, Float64Array> = {};
  for (const { group, n, plane } of d.groups) out[group.id] = derivedGroupValues(d.name, group, n, tensor, plane);
  return out;
}
