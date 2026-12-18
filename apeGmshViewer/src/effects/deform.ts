// The displacement of the step shown, and the count of drawn nodes without one,
// as a Job (ADR 0145 D5, S9c). What the job replaced in effects.ts: the
// `disp` field (a one-entry cache served for whatever key it held), `countedFor`
// (the remembered last key counted) and the `queueMicrotask` that dispatched the
// count; a throw in any of them was left to the store's listener guard, and
// nothing said so on the state.
//
// The job's value is the displacement at every vertex together with its count;
// `Effects.currentDisplacement()` serves it for the store's current key only. The
// state's `deform.measured` slot (the count, for the key counted) is the job's
// status, as `resultStep` is the step job's: `deliver` dispatches the count, so
// `jobs` never holds this job. A displacement that could not be made lands in the
// same slot with its reason (`measured.error`), and `deformView` says `refused`
// with it: the mesh is drawn undeformed and the banner says why, never `loading`.

import type { BlobStore } from "../state/blobs.ts";
import { columnOf } from "../state/contour.ts";
import { missingDrawnNodes } from "../state/deform.ts";
import { columnExtender, withGeometryNodes, type NodalRows } from "../state/geometryNodes.ts";
import { vertexDisplacements } from "../state/kernels/deform.ts";
import { elementMaskOf, visibleMaps } from "../state/kernels/visible.ts";
import { deformOf } from "../state/selectors.ts";
import type { MeshInfo, State } from "../state/types.ts";
import type { DisplacementData, StepData } from "./data.ts";
import { Refusal, type JobSpec } from "./job.ts";

/** The displacement of the step shown, and how many of the nodes drawn have none. */
export interface DeformRead {
  disp: DisplacementData;
  drawn: number;
  missing: number;
}

/**
 * The count key of the displacement wanted, or null when none is: the toggle off, no results step shown (or not
 * landed yet), or nothing to deform by (`deformOf`). The step's data is the step job's value, read through `step`;
 * it is for the step the slot names, so the slot's status is the read.
 */
function wanted(s: State, step: () => StepData | null): string | null {
  if (!s.deform.on) return null;
  const at = s.phase.at;
  if (at?.kind !== "results" || s.resultStep?.status !== "ready") return null;
  const data = step();
  if (!data || data.stage !== at.stage || data.step !== at.step) return null;
  const d = deformOf(s);
  return d.ok ? d.draw.keys.count : null;
}

/** The step's nodal rows with the model's geometry nodes placed (state/geometryNodes.ts); the rows as read when it has none. */
function withGeometry(mesh: MeshInfo, blobs: BlobStore, rec: NodalRows, triNodes: Float64Array, extend: ReturnType<typeof columnExtender>): NodalRows {
  const gn = mesh.geometryNodes;
  if (!gn || !mesh.nodes) return rec;
  const table = {
    tags: blobs.get(gn.tags) as Float64Array,
    diaphragm: blobs.get(gn.diaphragm) as Float64Array,
    diaphragms: gn.diaphragms.map((d) => ({ perp: d.perp, nodes: blobs.get(d.nodes) as Float64Array })),
  };
  const nodes = { ids: blobs.get(mesh.nodes.ids) as Float64Array, xyz: blobs.get(mesh.nodes.xyz) as Float64Array };
  return withGeometryNodes(rec, table, nodes, triNodes, extend);
}

/** The deform job over the BlobStore the node ids and connectivity are read from; `step` serves the step job's data. */
export function deformJob(blobs: BlobStore, step: () => StepData | null): JobSpec<DeformRead> {
  /** The displacement made for a step's data, with the mesh it was made over: a count asked again (the hidden set changed) reuses it, as a hide always did. */
  const made = new WeakMap<StepData, { mesh: MeshInfo; disp: DisplacementData }>();
  // Each stage's node columns, one table for all its steps, and that table with the geometry nodes a step places, the same
  // while they are: what is looked up in either (renderer/sceneInputs.ts `Slots`) holds from step to step.
  const extend = columnExtender();
  const columns = new WeakMap<Float64Array, ReadonlyMap<number, number>>();
  const columnFor = (ids: Float64Array): ReadonlyMap<number, number> => {
    let c = columns.get(ids);
    if (!c) columns.set(ids, (c = columnOf(ids)));
    return c;
  };
  return {
    name: "deform",
    // `wanted`'s and `run`'s reads (probed in test/contract/deformRead.test.ts).
    reads: [
      "deform.on",
      "deform.scale",
      "deform.ghost",
      "phase.at",
      "stage",
      "resultStep.status",
      // `deformOf` (the key): what pairs the results with the model, and the axes of the stage shown.
      "variants.difference",
      "variants.shown",
      "visibility.colourBy",
      "contour.source",
      "contour.reads",
      "artifacts",
      "results",
      "ndm",
      "definitions",
      "lineage",
      // The drawn set (`elementMaskOf`, `visibleMaps`): the hidden set (the key names it), the groups and elements of the mesh, and the stage activation shown.
      "visibility.hidden",
      "mesh",
      "decls",
      "sequence",
      "stageElements",
      // A pinned reference: the displacement key names it (state/reference.ts).
      "reference",
    ],
    // The key names the results read, the step, the mesh (its blob ids) and the hidden set; what it cannot name is the model's reads the drawn set is made
    // from (`elementMaskOf` -> `inactiveElements` -> `activationNow`): the groups and elements, and the stage activation. (`lineage` and the model's zone
    // statuses only change with the mesh.) A replaced read counts the nodes again; the displacement is made again only for another mesh.
    invalidatedBy: ["mesh", "decls", "sequence", "stageElements", "definitions"],
    key: (s) => wanted(s, step),
    run: (s, key) => {
      const d = deformOf(s);
      if (!d.ok || d.draw.keys.count !== key) throw new Refusal("the displacement asked for is no longer the one shown");
      const data = step();
      if (!data) throw new Refusal("the step shown is not read");
      const mesh = s.mesh!;
      const kept = made.get(data);
      let disp: DisplacementData;
      if (kept && kept.mesh === mesh && kept.disp.key === d.draw.keys.disp) disp = kept.disp;
      else {
        const [dx, dy, dz] = d.draw.datasets;
        const row = (name: string): Float64Array => {
          const r = data.nodal[name];
          if (!(r instanceof Float64Array)) throw new Refusal(`the step data has no ${name}`);
          return r;
        };
        const recordedRows = [row(dx), row(dy), dz === null ? null : row(dz)] as const;
        const ids = blobs.get(d.draw.nodeIds);
        if (!(ids instanceof Float64Array)) throw new TypeError(`deformed shape: ${d.draw.nodeIds.id} is not f64`);
        const lineNodes = blobs.get(mesh.vertexNodes.line) as Float64Array;
        const triNodes = blobs.get(mesh.vertexNodes.tri) as Float64Array;
        // opensees 2.41.0: the geometry nodes (no OpenSees node, so never recorded) are placed from the analysis nodes, never counted missing.
        const { column, rows } = withGeometry(mesh, blobs, { column: columnFor(ids), rows: recordedRows }, triNodes, extend);
        const edgeNodes = blobs.get(mesh.vertexNodes.edge) as Float64Array;
        const fe = mesh.frameExtrusion;
        disp = {
          key: d.draw.keys.disp,
          line: vertexDisplacements(lineNodes, column, rows),
          tri: vertexDisplacements(triNodes, column, rows),
          edge: vertexDisplacements(edgeNodes, column, rows),
          nodal: { column, rows },
          ...(fe
            ? {
                frameTri: vertexDisplacements(blobs.get(fe.triNodes) as Float64Array, column, rows),
                frameEdge: vertexDisplacements(blobs.get(fe.edgeNodes) as Float64Array, column, rows),
                offsetLine: vertexDisplacements(blobs.get(fe.offsetLineNodes) as Float64Array, column, rows),
                offsetJoint: vertexDisplacements(blobs.get(fe.offsetJointNodes) as Float64Array, column, rows),
              }
            : {}),
        };
        made.set(data, { mesh, disp });
      }
      const lineNodes = blobs.get(mesh.vertexNodes.line) as Float64Array;
      const triNodes = blobs.get(mesh.vertexNodes.tri) as Float64Array;
      // The drawn set is the one the scene draws: the hidden set, the stage activation and the step's own element activity (#3408).
      const { lineMap, triMap } = visibleMaps(mesh.legend, s.visibility.hidden, blobs.i32(mesh.lineGroup), blobs.i32(mesh.triGroup), elementMaskOf(s, mesh, blobs, data.elementActive ?? null));
      const n = missingDrawnNodes(lineNodes, triNodes, disp.line.missing, disp.tri.missing, lineMap, triMap);
      return { disp, drawn: n.drawn, missing: n.missing };
    },
    // A transient blob or reader fault is tried again at once; two in a row fail the displacement with their reason.
    attempts: 2,
    what: "the deformed shape's displacement threw",
    // `deform.measured` is the job's status (the count, or the reason it failed), for the key counted.
    slot: (s) => {
      const m = s.deform.measured;
      return m ? { key: m.key, status: m.error === undefined ? "ready" : "failed", ...(m.error !== undefined ? { reason: m.error } : {}) } : null;
    },
    deliver: (key, o) => [o.ok ? { type: "deformMeasured", key, drawn: o.value.drawn, missing: o.value.missing } : { type: "deformMeasured", key, drawn: 0, missing: 0, error: o.reason }],
  };
}
