// The D3 manifest (ADR 0128 D3, INV-6): the numbers behind every still. An
// agent reports a value from here, never by reading pixels.
//
// `manifestEntry` builds one shot's entry from the state and the shot. It is
// pure, knows nothing of Electron or of the render job, and reads the step's
// values and the mesh's arrays through what it is handed, so the batch stills
// (renderer/agentRender.ts) and a snapshot of the human's window (D6) state a
// view the same way. It throws when it cannot state what the view shows: a
// value with no position, step data of another step. The render mode builds
// the entry before it writes the PNG and refuses the shot on a throw, so no
// still ever stands without its entry.
//
// What the numbers mean:
// - `extrema.recorded` is over every value the file records for the field at
//   the step, drawn or not: the values the `step` range is measured on, and
//   what Python's `Results` reads (tests/viewers/test_agent_manifest_oracle.py).
// - `extrema.drawn` keeps only what the visible primitives show: a solid's
//   interior node, a hidden group and an inactive element are left out.
//   With a section plane cutting it is null, and `drawn_reason` says why: what
//   a cut shows (its caps, the coordinates they cut at) is not computed here,
//   and a number from a part the still has cut away must not stand as drawn.
// - `no_data` counts the visible nodes (a nodal or an averaged field) or cells
//   (a flat or a discrete field) the field gives no finite value. A deformed
//   shape's counts are of drawn nodes too. With a plane cutting, each carries
//   a `limit`: they are counted before the cut.
// - A tie takes the lowest id, so the answer never depends on row order.
// - `deform.scale_auto` is true when the spec left the scale out (G3, VA6c
//   #2765): `scale` is then the auto scale of the step drawn
//   (state/deform.ts `autoDeformScale`, Python's `_auto_deform_scale`), and
//   the entry recomputes it from the step's values and refuses a view drawn
//   at any other scale.
// - `position` is the reference position, in the model's coordinates, also
//   under a deformed shape: a node's position, or the mean of an element's
//   nodes. A discrete field names the element and its corner's node, and
//   gives that node's position.
//
// Only `timing` varies between two runs of one spec on one machine: paths of
// stills are relative to the manifest, and every number comes from the files.

import { userResultOnHand, type CombinationColumnOf, type DifferenceColumnOf, type StepValues, type UserResultColumnOf } from "../renderer/contour.ts";
import { elementMaskOf, visibleMaps } from "../state/kernels/visible.ts";
import type { BlobStore } from "../state/blobs.ts";
import { columnOf, gaussCellValues, isNodeTopology, meshFemIds, specCmapOf, vertexValues } from "../state/contour.ts";
import { autoDeformScale } from "../state/deform.ts";
import { applyPlan, cellLookup, planFor } from "../state/extrapolation.ts";
import type { PlaneStatement } from "../state/tensor.ts";
import { activeCount, contourView, deformView, derivedPlaneOf, type ContourView } from "../state/selectors.ts";
import type { ArtifactInfo, BuiltinCmap, CameraPose, ContourScan, MeshInfo, State } from "../state/types.ts";
import { bannerLines, describeSet } from "./describe.ts";
import type { SpecShot, ViewSpec } from "./spec.ts";

export const MANIFEST_VERSION = "apegmsh-manifest/1";
export const MANIFEST_FILE = "manifest.json";

type Vec3 = [number, number, number];

/** One end of a field's range: the value, and what holds it. */
interface ManifestPoint {
  value: number;
  /** the node holding the value; null when an element does (a flat element field) */
  node: number | null;
  /** the element holding the value; null when a node does (a nodal or an averaged field) */
  element: number | null;
  /** the reference position (see the header) */
  position: Vec3;
}

export interface ManifestExtrema {
  min: ManifestPoint;
  max: ManifestPoint;
}

/** A contour as the entry states it; `drawn: false` is the sentence the legend gives instead. */
type ManifestContour =
  | { drawn: false; reason: string }
  | {
      drawn: true;
      field: string;
      /** the dataset name, or the app's magnitude key */
      component: string;
      /** what the legend shows for the component */
      label: string;
      /** VU7b-2: `combination` is a User Combination's nodal value (`combination` names it) */
      source: "nodal" | "element" | "combination" | "difference" | "user";
      /** VU7b-2, a combination's contour only: which, and whether it may draw as a deformed shape */
      combination?: { name: string; signed: boolean };
      /** VU10, a difference's contour only: the window variant minus the compare variant, by label */
      difference?: { window: string; compare: string };
      /**
       * VU16, a user result's contour only: the `.user.h5` entry (`field` too) and its basis (A6 judged it current).
       * VF2-d (#2956): a compare variant's user result (VU19) states `compare`, its variant and its entry apart;
       * `name` is then the display string the legend shows (`<variant>: <entry>`), which can equal a window
       * entry of that literal name, so a reader tells the two apart by `compare`, never by `name`
       */
      user?: { name: string; basis: string; compare?: { variant: string; entry: string } };
      /**
       * VA6d, a derived scalar's contour only (`von_mises_stress`): the stored tensor components it is
       * computed from, and what its out-of-plane normal is, by element (state/tensor.ts `planeStatement`);
       * `warning` names the elements whose zz is left at 0 without the model saying it is 0 (v1 warns on them), else null
       */
      derived?: { from: string[]; plane: PlaneStatement; warning: string | null };
      /** element fields: how the values reach the screen (`element_mean`, `gauss_node`, ...); nodal: `nodal` */
      topology: string;
      /**
       * VF (#2940), only when some groups are not drawn as `topology` says: `topology` is `gauss_node` (`asked`),
       * and `groups` have no natural coordinates (a `.ladruno` group with no QUADRATURE/GP_PARAM, or a PARAM_DOMAIN or
       * "bary" frame reader/ladrunoElements.ts cannot convert; a "bary" BezierTet10 has them since #2706), so each of their
       * elements gives its mean to its corners (`drawn`: `cell_averaged`); every other group is extrapolated.
       * `reason` is the verdict that refused them
       */
      topology_fallback?: { asked: string; drawn: string; groups: string[]; reason: string };
      /** the spec's colormap, as `view.json` names it (state/contour.ts `specCmapOf`): levels and a custom map are a snapshot's `outside` */
      cmap: BuiltinCmap;
      range: {
        min: number | null;
        max: number | null;
        /** VU7b-2: `state` is a User Combination's own range (one state: no step, no history) */
        mode: "history" | "step" | "fixed" | "state";
        label: string;
        /** the whole-history scan of this field, and how far it got; `none` when none ran */
        history_scan: { status: ContourScan["status"] | "none"; done: number; total: number };
      };
      /** `recorded` null: no value is finite; `drawn` null: `drawn_reason` says why */
      extrema: { recorded: ManifestExtrema | null; drawn: ManifestExtrema | null; drawn_reason: string | null };
      /** `limit`: why the count is not of what the still shows, or null when it is */
      no_data: { kind: "nodes" | "cells"; count: number; of: number; limit: string | null };
    };

type ManifestDeform =
  | { state: "unavailable" | "refused"; reason: string }
  | {
      state: "loading" | "ready" | "partial";
      scale: number;
      /** G3: the spec left the scale out, so `scale` is the auto scale of the step drawn */
      scale_auto: boolean;
      ghost: boolean;
      drawn: number | null;
      undeformed: number | null;
      limit: string | null;
    };

interface ManifestFile {
  path: string;
  status: ArtifactInfo["status"];
  size: number;
}

interface ManifestFiles {
  model: (ManifestFile & { model_hash: string | null; fem_hash: string | null }) | null;
  geometry: ManifestFile | null;
  results: (ManifestFile & { model_hash: string | null; fem_hash: string | null; results_hash: string | null }) | null;
}

interface ManifestCamera extends CameraPose {
  /** the vertical field of view, in degrees; null for an orthographic projection */
  fov: number | null;
}

export interface ManifestEntry {
  name: string;
  status: "ok" | "refused";
  reason: string | null;
  /** the still, relative to the manifest; null for a refused shot */
  png: string | null;
  /** the still's size in pixels; null for a refused shot */
  image: [number, number] | null;
  theme: string;
  /** the shot as applied, every default resolved */
  shot: SpecShot;
  /** as resolved after the view was drawn; null for a refused shot */
  camera: ManifestCamera | null;
  files: ManifestFiles;
  pairing: { state: string; reason: string | null };
  stage: { index: number; id: string; name: string } | null;
  step: number | null;
  time: number | null;
  contour: ManifestContour | null;
  deform: ManifestDeform | null;
  /** every banner line on screen, shown or hidden by a layer (D9) */
  banner: string[];
  /** the DOM check (D9): the viewport's box and the panels left in the layout; null when no still was laid out */
  layout: { viewport: [number, number, number, number]; panels: string[] } | null;
}

export interface Manifest {
  manifest: typeof MANIFEST_VERSION;
  spec: string;
  size: [number, number];
  theme: string;
  shots: ManifestEntry[];
  /** the only part that varies between two runs; main adds `written_at` */
  timing: { shots: Record<string, { ms: number; shown_ms: number | null }> };
}

/** What an entry states that the state does not hold: the still and the camera, and the arrays to read. */
export interface EntryInput {
  shot: SpecShot;
  /** the still's file name, relative to the manifest */
  png: string;
  image: [number, number];
  camera: ManifestCamera;
  layout: ManifestEntry["layout"];
  blobs: BlobStore;
  /** the step data on screen (`effects.currentStep()`); null on the mesh */
  step: StepValues | null;
  /** VU7b-2: the User Combination column on screen (renderer/contour.ts `CombinationFeed.held`); a combination contour without it cannot be stated */
  combination?: CombinationColumnOf | null;
  /** VU10: the difference column on screen (renderer/contour.ts `VariantRunner.heldDifference`); a difference contour without it cannot be stated */
  difference?: DifferenceColumnOf | null;
  /** VU16: the user-result column on screen (renderer/contour.ts `UserResultFeed.held`); a user-result contour without it cannot be stated */
  userResult?: UserResultColumnOf | null;
}

function filesOf(s: State): ManifestFiles {
  const a = s.artifacts;
  const file = (x: ArtifactInfo): ManifestFile => ({ path: x.path, status: x.status, size: x.sizeBytes });
  return {
    model: a.model ? { ...file(a.model), model_hash: s.lineage?.modelHash ?? null, fem_hash: s.lineage?.femHash ?? null } : null,
    geometry: a.geometry ? file(a.geometry) : null,
    results: a.results
      ? { ...file(a.results), model_hash: s.results?.lineage?.modelHash ?? null, fem_hash: s.results?.lineage?.femHash ?? null, results_hash: s.results?.lineage?.resultsHash ?? null }
      : null,
  };
}

// -- extrema ---------------------------------------------------------------------

/** One candidate of a field: its value (NaN: no data), and what holds it. */
interface Candidates {
  count: number;
  value(i: number): number;
  node(i: number): number | null;
  element(i: number): number | null;
  /** on a visible primitive */
  visible(i: number): boolean;
}

/** Lower than `b` in the tie order: the element's id, then the node's. */
function ranksFirst(c: Candidates, a: number, b: number): boolean {
  const ea = c.element(a) ?? 0, eb = c.element(b) ?? 0;
  return ea !== eb ? ea < eb : (c.node(a) ?? 0) < (c.node(b) ?? 0);
}

function extremaOf(c: Candidates, keep: (i: number) => boolean, position: (i: number) => Vec3): ManifestExtrema | null {
  let lo = -1;
  let hi = -1;
  for (let i = 0; i < c.count; i++) {
    const v = c.value(i);
    if (!Number.isFinite(v) || !keep(i)) continue;
    if (lo < 0 || v < c.value(lo) || (v === c.value(lo) && ranksFirst(c, i, lo))) lo = i;
    if (hi < 0 || v > c.value(hi) || (v === c.value(hi) && ranksFirst(c, i, hi))) hi = i;
  }
  if (lo < 0) return null;
  const point = (i: number): ManifestPoint => ({ value: c.value(i), node: c.node(i), element: c.element(i), position: position(i) });
  return { min: point(lo), max: point(hi) };
}

/** The reference position of a model node; a node the model does not have is an error, never a guess. */
function nodePosition(mesh: MeshInfo, blobs: BlobStore): (id: number) => Vec3 {
  if (!mesh.nodes) throw new Error("manifest: the mesh was built without its node table, so an extremum has no position");
  const ids = blobs.get(mesh.nodes.ids);
  const xyz = blobs.get(mesh.nodes.xyz);
  if (!(ids instanceof Float64Array)) throw new TypeError(`manifest: ${mesh.nodes.ids.id} is not f64`);
  return (id) => {
    const i = ids.indexOf(id);
    if (i < 0) throw new Error(`manifest: node ${id} has a value, and the model has no such node`);
    return [xyz[3 * i]!, xyz[3 * i + 1]!, xyz[3 * i + 2]!];
  };
}

/**
 * What the visible primitives show: their nodes, and their elements as indices into `mesh.elements` with those elements' FEM ids.
 * `step` is the step data on screen: what it deactivates is not drawn (#3408, as SceneInputs.drawn).
 */
function visibleOf(s: State, mesh: MeshInfo, blobs: BlobStore, step: StepValues | null): { nodes: Set<number>; elements: Set<number>; femIds: Float64Array } {
  const { lineMap, triMap } = visibleMaps(mesh.legend, s.visibility.hidden, blobs.i32(mesh.lineGroup), blobs.i32(mesh.triGroup), elementMaskOf(s, mesh, blobs, step?.elementActive ?? null));
  const nodes = new Set<number>();
  const elements = new Set<number>();
  const take = (map: Int32Array, per: number, vertexNodes: ArrayLike<number>, primElement: Int32Array) => {
    for (let k = 0; k < map.length; k++) {
      const p = map[k]!;
      elements.add(primElement[p]!);
      for (let v = 0; v < per; v++) nodes.add(vertexNodes[p * per + v]!);
    }
  };
  take(lineMap, 2, blobs.get(mesh.vertexNodes.line), blobs.i32(mesh.lineElement));
  take(triMap, 3, blobs.get(mesh.vertexNodes.tri), blobs.i32(mesh.triElement));
  return { nodes, elements, femIds: meshFemIds(mesh.elements, s.decls) };
}

type DrawnContour = Extract<ContourView, { state: "ready" | "element" }>;
/** A field's numbers before the section planes (`drawnContour` applies them). */
interface Evidence {
  extrema: { recorded: ManifestExtrema | null; drawn: ManifestExtrema | null };
  no_data: { kind: "nodes" | "cells"; count: number; of: number };
}

/** Whether a section plane or a building cut is cutting the view, as the renderer's cuts read it (state/clip.ts `halfSpacesOf`). */
const cutting = (s: State): boolean => s.clip.applyCuts && activeCount(s.clip) > 0;
const CUT_EXTREMA = "section planes or a building view's cut are cutting this view, and the manifest does not compute what a cut shows; `extrema.recorded` stands, `shot.clip` names the section planes, and `outside` names a building cut (apegmsh-view/1 has no key for one)";
const CUT_COUNT = "counted before the section planes and the building view's cut: a node or cell they cut away is still counted";

function row(step: StepValues, key: string): Float64Array {
  const r = step.nodal[key];
  if (!(r instanceof Float64Array)) throw new Error(`manifest: the step data has no ${key}`);
  return r;
}

function nodalEvidence(v: Extract<ContourView, { state: "ready" }>, mesh: MeshInfo, blobs: BlobStore, step: StepValues, seen: ReturnType<typeof visibleOf>): Evidence {
  const ids = blobs.get(v.nodeIds);
  if (!(ids instanceof Float64Array)) throw new TypeError(`manifest: ${v.nodeIds.id} is not f64`);
  const column = columnOf(ids);
  const values = vertexValues(
    ids,
    column,
    v.component.datasets.map((d) => row(step, d)),
    v.component.magnitude,
  );
  const c: Candidates = { count: ids.length, value: (i) => values[i]!, node: (i) => ids[i]!, element: () => null, visible: (i) => seen.nodes.has(ids[i]!) };
  const at = nodePosition(mesh, blobs);
  let missing = 0;
  for (const id of seen.nodes) {
    const j = column.get(id);
    if (j === undefined || !Number.isFinite(values[j]!)) missing++;
  }
  return {
    extrema: { recorded: extremaOf(c, () => true, (i) => at(ids[i]!)), drawn: extremaOf(c, c.visible, (i) => at(ids[i]!)) },
    no_data: { kind: "nodes", count: missing, of: seen.nodes.size },
  };
}

function gaussBlocks(v: Extract<ContourView, { state: "element" }>, step: StepValues): Float64Array[] {
  if (step.element !== v.component.key || !step.gauss) throw new Error(`manifest: the step data holds ${step.element ?? "no element component"}, not ${v.component.key}`);
  return v.groups.map((g) => {
    const vals = step.gauss![g.id];
    if (!(vals instanceof Float64Array)) throw new Error(`manifest: the step data has no ${v.component.key} for group ${g.id}`);
    return vals;
  });
}

/** How many visible cells have no finite value, given the value of each FEM id that has one. */
function missingCells(seen: ReturnType<typeof visibleOf>, hasValue: ReadonlySet<number>): number {
  let missing = 0;
  for (const e of seen.elements) if (!hasValue.has(seen.femIds[e]!)) missing++;
  return missing;
}

function elementEvidence(s: State, v: Extract<ContourView, { state: "element" }>, mesh: MeshInfo, blobs: BlobStore, step: StepValues, seen: ReturnType<typeof visibleOf>): Evidence {
  const blocks = gaussBlocks(v, step);
  const at = nodePosition(mesh, blobs);
  const cells = new Set<number>();
  for (const e of seen.elements) cells.add(seen.femIds[e]!);
  const eids = v.groups.map((g) => {
    const x = blobs.get(g.eids);
    if (!(x instanceof Float64Array)) throw new TypeError(`manifest: ${g.eids.id} is not f64`);
    return x;
  });
  if (isNodeTopology(v.topology)) {
    const plan = planFor({ ...v, topology: v.topology }, s, blobs);
    const r = applyPlan(plan, blocks);
    if (r.nodal) {
      const nodal = r.nodal;
      const slot = plan.nodeIds;
      const c: Candidates = { count: slot.length, value: (i) => nodal[i]!, node: (i) => slot[i]!, element: () => null, visible: (i) => seen.nodes.has(slot[i]!) };
      const column = columnOf(slot);
      let missing = 0;
      for (const id of seen.nodes) {
        const j = column.get(id);
        if (j === undefined || !Number.isFinite(nodal[j]!)) missing++;
      }
      return {
        extrema: { recorded: extremaOf(c, () => true, (i) => at(slot[i]!)), drawn: extremaOf(c, c.visible, (i) => at(slot[i]!)) },
        no_data: { kind: "nodes", count: missing, of: seen.nodes.size },
      };
    }
    // Discrete: every corner of every element keeps its own value.
    const corner = r.corner;
    const owner = new Float64Array(corner.length);
    const withValue = new Set<number>();
    plan.groups.forEach((g, gi) => {
      for (let e = 0; e < g.nElements; e++) {
        owner.fill(eids[gi]![e]!, g.start[e]!, g.start[e + 1]!);
        if (g.start[e + 1]! > g.start[e]! && Number.isFinite(corner[g.start[e]!]!)) withValue.add(eids[gi]![e]!);
      }
    });
    const nodeAt = (i: number) => plan.nodeIds[plan.cornerSlot[i]!]!;
    const c: Candidates = { count: corner.length, value: (i) => corner[i]!, node: nodeAt, element: (i) => owner[i]!, visible: (i) => cells.has(owner[i]!) && seen.nodes.has(nodeAt(i)) };
    return {
      extrema: { recorded: extremaOf(c, () => true, (i) => at(nodeAt(i))), drawn: extremaOf(c, c.visible, (i) => at(nodeAt(i))) },
      no_data: { kind: "cells", count: missingCells(seen, withValue), of: seen.elements.size },
    };
  }
  // Flat: one value per element, the row's own or the mean of its Gauss points.
  const owner: number[] = [];
  const values: number[] = [];
  v.groups.forEach((g, gi) => {
    const cellValues = gaussCellValues(blocks[gi]!, g.nElements, g.nGauss);
    for (let e = 0; e < g.nElements; e++) {
      owner.push(eids[gi]![e]!);
      values.push(cellValues[e]!);
    }
  });
  const withValue = new Set(owner.filter((_, i) => Number.isFinite(values[i]!)));
  const cell = cellLookup(s.decls, s.blocks, blobs);
  const centroid = (i: number): Vec3 => {
    const hit = cell(owner[i]!);
    if (!hit) throw new Error(`manifest: element ${owner[i]} has a value, and the model has no such cell`);
    const sum: Vec3 = [0, 0, 0];
    for (let n = 0; n < hit.nodes.length; n++) {
      const p = at(hit.nodes[n]!);
      sum[0] += p[0], sum[1] += p[1], sum[2] += p[2];
    }
    return [sum[0] / hit.nodes.length, sum[1] / hit.nodes.length, sum[2] / hit.nodes.length];
  };
  const c: Candidates = { count: owner.length, value: (i) => values[i]!, node: () => null, element: (i) => owner[i]!, visible: (i) => cells.has(owner[i]!) };
  return {
    extrema: { recorded: extremaOf(c, () => true, centroid), drawn: extremaOf(c, c.visible, centroid) },
    no_data: { kind: "cells", count: missingCells(seen, withValue), of: seen.elements.size },
  };
}

function contourOf(s: State, blobs: BlobStore, step: StepValues | null, combination: CombinationColumnOf | null, difference: DifferenceColumnOf | null, userResult: UserResultColumnOf | null): ManifestContour | null {
  const v = contourView(s);
  if (v.state === "off") return null;
  if (v.state === "unavailable" || v.state === "refused" || v.state === "not-yet") return { drawn: false, reason: v.reason };
  if (v.state === "combination") return combinationContour(s, v, blobs, step, combination);
  if (v.state === "difference") {
    // VU10: the window variant minus the compare variant at the step shown, from the column on screen.
    if (!difference || difference.key !== v.key) throw new Error(`manifest: the difference column on hand is not the read the view shows (${difference ? difference.key : "none"})`);
    const c = columnContour(s, v, blobs, step, difference.ids, difference.values);
    return c.drawn ? { ...c, source: "difference", difference: { window: v.window, compare: v.compare }, range: { ...c.range, mode: v.clim.mode === "fixed" ? "fixed" : "step" } } : c;
  }
  if (v.state === "user") {
    // VU16: a state-free user result, from the column on screen.
    const held = userResultOnHand(v, userResult);
    if (!held) throw new Error(`manifest: the user-result column on hand is not the read the view shows (${v.key}, read ${v.read})`);
    const c = columnContour(s, v, blobs, step, held.ids, held.values);
    return c.drawn ? { ...c, source: "user", user: { name: v.name, basis: v.basis, ...(v.compare === null ? {} : { compare: { variant: v.compare.variant, entry: v.compare.entry } }) } } : c;
  }
  return drawnContour(s, v, blobs, step);
}

/** VU7b-2: a User Combination's contour, from the column on screen (one state: no step, no history scan). */
function combinationContour(s: State, v: Extract<ContourView, { state: "combination" }>, blobs: BlobStore, step: StepValues | null, held: CombinationColumnOf | null): ManifestContour {
  if (!held || held.key !== v.key) throw new Error(`manifest: the combination column on hand is not the read the view shows (${held ? held.key : "none"})`);
  return columnContour(s, v, blobs, step, held.column.ids, held.column.values);
}

/** A contour from a column of node values on screen (a User Combination's, VU10's difference): no step data and no history scan. */
function columnContour(s: State, v: Extract<ContourView, { state: "combination" | "difference" | "user" }>, blobs: BlobStore, step: StepValues | null, ids: Float64Array, values: Float64Array): ManifestContour {
  const mesh = s.mesh;
  if (!mesh) throw new Error("manifest: a contour is drawn with no mesh");
  const seen = visibleOf(s, mesh, blobs, step);
  const column = columnOf(ids);
  const c: Candidates = { count: ids.length, value: (i) => values[i]!, node: (i) => ids[i]!, element: () => null, visible: (i) => seen.nodes.has(ids[i]!) };
  const at = nodePosition(mesh, blobs);
  let missing = 0;
  for (const id of seen.nodes) {
    const j = column.get(id);
    if (j === undefined || !Number.isFinite(values[j]!)) missing++;
  }
  const drawn = extremaOf(c, c.visible, (i) => at(ids[i]!));
  const cut = cutting(s);
  return {
    drawn: true,
    field: v.field,
    component: v.component.key,
    label: v.component.label,
    source: "combination",
    ...(v.state === "combination" ? { combination: { name: v.name, signed: v.signed } } : {}),
    topology: "nodal",
    cmap: specCmapOf(v.cmap),
    // One state: the range is the user's (fixed) or the combination's own, never a step's or a history's.
    range: { min: v.clim.min, max: v.clim.max, mode: v.clim.mode === "fixed" ? "fixed" : "state", label: v.clim.label, history_scan: { status: "none", done: 0, total: 0 } },
    extrema: {
      recorded: extremaOf(c, () => true, (i) => at(ids[i]!)),
      drawn: cut ? null : drawn,
      drawn_reason: cut ? CUT_EXTREMA : drawn ? null : "no drawn value is finite",
    },
    no_data: { kind: "nodes", count: missing, of: seen.nodes.size, limit: cut ? CUT_COUNT : null },
  };
}

/** VA6d: a derived contour's components and its out-of-plane statement (never silent on a zz left at 0 unclassified), built by selectors `derivedPlaneOf`. */
function derivedOf(s: State, blobs: BlobStore): NonNullable<Extract<ManifestContour, { drawn: true }>["derived"]> {
  const d = derivedPlaneOf(s, blobs);
  if (!d) throw new Error("manifest: the contour drawn is not a derived element contour");
  return d;
}

/** VF2 (#2924 item 6): the banner's lines as panels/banner.ts draws them: the state's, then a derived contour's plane line. */
function bannerOf(s: State, blobs: BlobStore): string[] {
  const plane = derivedPlaneOf(s, blobs)?.warning ?? null;
  return [...bannerLines(s), ...(plane === null ? [] : [plane])];
}

function drawnContour(s: State, v: DrawnContour, blobs: BlobStore, step: StepValues | null): ManifestContour {
  const at = s.phase.at;
  if (at?.kind !== "results" || !step || step.stage !== at.stage || step.step !== at.step) {
    throw new Error(`manifest: the step data on hand is not the step the view shows (${step ? `stage ${step.stage} step ${step.step}` : "none"})`);
  }
  const mesh = s.mesh;
  if (!mesh) throw new Error("manifest: a contour is drawn with no mesh");
  const seen = visibleOf(s, mesh, blobs, step);
  const evidence = v.state === "ready" ? nodalEvidence(v, mesh, blobs, step, seen) : elementEvidence(s, v, mesh, blobs, step, seen);
  const scan = s.contour.scan?.key === v.keys.scan ? s.contour.scan : null;
  const cut = cutting(s);
  return {
    drawn: true,
    field: v.field,
    component: v.component.key,
    label: v.component.label,
    source: v.state === "ready" ? "nodal" : "element",
    // VA6d: a derived scalar names the stored components it was computed from at each Gauss point.
    ...(v.state === "element" && v.component.derived ? { derived: derivedOf(s, blobs) } : {}),
    topology: v.state === "ready" ? "nodal" : v.topology,
    // VF (#2940): the groups of a gauss_node pick drawn cell_averaged, and why.
    ...(v.state === "element" && v.fallback ? { topology_fallback: { asked: v.fallback.asked, drawn: v.fallback.drawn, groups: [...v.fallback.groups], reason: v.fallback.reason } } : {}),
    cmap: specCmapOf(v.cmap),
    range: {
      min: v.clim.min,
      max: v.clim.max,
      mode: v.clim.mode,
      label: v.clim.label,
      history_scan: { status: scan?.status ?? "none", done: scan?.done ?? 0, total: scan?.total ?? 0 },
    },
    extrema: {
      recorded: evidence.extrema.recorded,
      drawn: cut ? null : evidence.extrema.drawn,
      drawn_reason: cut ? CUT_EXTREMA : evidence.extrema.drawn ? null : "no drawn value is finite",
    },
    no_data: { ...evidence.no_data, limit: cut ? CUT_COUNT : null },
  };
}

/**
 * G3: the auto scale of the step on hand, which the view must be drawn at:
 * recomputed here from the step's displacement rows and every model node, so a
 * view drawn at another scale (the base view's 1, a stale step's) cannot stand
 * as the auto scale.
 */
function autoScaleOf(s: State, datasets: readonly [string, string, string | null], blobs: BlobStore, step: StepValues | null): number {
  const at = s.phase.at;
  if (at?.kind !== "results" || !step || step.stage !== at.stage || step.step !== at.step) {
    throw new Error(`manifest: the auto deform scale needs the step the view shows, and the step data on hand is ${step ? `stage ${step.stage} step ${step.step}` : "none"}`);
  }
  const nodes = s.mesh?.nodes;
  if (!nodes) throw new Error("manifest: the auto deform scale needs every model node's position, and the model's nodes are not read");
  const [x, y, z] = datasets;
  const auto = autoDeformScale([row(step, x), row(step, y), z === null ? null : row(step, z)], blobs.get(nodes.xyz));
  if (s.deform.scale !== auto) throw new Error(`manifest: the deformed shape is drawn at scale ${s.deform.scale}, not the auto scale ${auto} of the step shown`);
  return auto;
}

function deformOf(s: State, shot: SpecShot, blobs: BlobStore, step: StepValues | null): ManifestDeform | null {
  const v = deformView(s);
  const limit = cutting(s) ? CUT_COUNT : null;
  const auto = shot.deform !== null && shot.deform.scale === null;
  switch (v.state) {
    case "off":
      return null;
    case "unavailable":
    case "refused":
      return { state: v.state, reason: v.reason };
    case "loading":
    case "ready":
    case "partial": {
      const scale = auto ? autoScaleOf(s, v.datasets, blobs, step) : v.scale;
      const counts = v.state === "loading" ? { drawn: null, undeformed: null } : { drawn: v.drawn, undeformed: v.state === "partial" ? v.missing : 0 };
      return { state: v.state, scale, scale_auto: auto, ghost: v.ghost, ...counts, limit };
    }
    default: {
      const unknown: never = v;
      throw new Error(`manifest: unknown deformed view ${JSON.stringify(unknown)}`);
    }
  }
}

function placeOf(s: State): Pick<ManifestEntry, "stage" | "step" | "time"> {
  const at = s.phase.at;
  if (at?.kind !== "results") return { stage: null, step: null, time: null };
  const st = s.results?.stages[at.stage];
  if (!st) throw new Error(`manifest: results stage ${at.stage} is not in the file`);
  const time = st.time[at.step];
  if (time === undefined) throw new Error(`manifest: stage ${st.name || st.id} has no step ${at.step}`);
  return { stage: { index: at.stage, id: st.id, name: st.name }, step: at.step, time };
}

/**
 * One drawn view's D3 entry, from the state and the shot (ADR 0128 D3). The
 * state must be the view being captured: `step` is the step on screen, and
 * the shot says what was asked for. Throws when it cannot state what the view
 * shows, before any still is written (see the header).
 */
export function manifestEntry(s: State, input: EntryInput): ManifestEntry {
  return {
    name: input.shot.name,
    status: "ok",
    reason: null,
    png: input.png,
    image: input.image,
    theme: s.theme,
    shot: input.shot,
    camera: input.camera,
    files: filesOf(s),
    pairing: describeSet(s, []).pairing,
    ...placeOf(s),
    contour: contourOf(s, input.blobs, input.step, input.combination ?? null, input.difference ?? null, input.userResult ?? null),
    deform: deformOf(s, input.shot, input.blobs, input.step),
    banner: bannerOf(s, input.blobs),
    layout: input.layout,
  };
}

/**
 * A refused shot's entry (D2): the app's reason and no still. A shot that
 * compiled names the stage and step it asked for, and the banner of its view:
 * the lines an ok entry states (`bannerOf`, so a derived contour's plane line
 * too; VF3 #2959). One that did not (`at` null) applied nothing, so it has no
 * view to report. A banner that cannot be stated (a drawn derived contour's
 * element ids not on hand) throws, and the message carries the refusal's own
 * reason, so the caller's catch keeps why the shot was refused.
 */
export function refusedEntry(
  s: State,
  shot: SpecShot,
  reason: string,
  at: { stage: ManifestEntry["stage"]; step: number | null; time: number | null } | null,
  blobs: BlobStore,
): ManifestEntry {
  let banner: string[] = [];
  if (at) {
    try {
      banner = bannerOf(s, blobs);
    } catch (err) {
      throw new Error(`manifest: the refused shot's banner cannot be stated (${err instanceof Error ? err.message : String(err)}); the shot was refused: ${reason}`);
    }
  }
  return {
    name: shot.name,
    status: "refused",
    reason,
    png: null,
    image: null,
    theme: s.theme,
    shot,
    camera: null,
    files: filesOf(s),
    pairing: describeSet(s, []).pairing,
    stage: at?.stage ?? null,
    step: at?.step ?? null,
    time: at?.time ?? null,
    contour: null,
    deform: null,
    banner,
    layout: null,
  };
}

/** The run's manifest; main adds the app's version and the time it was written. */
export function manifestOf(spec: ViewSpec, shots: readonly { entry: ManifestEntry; ms: number; shownMs: number | null }[]): Manifest {
  return {
    manifest: MANIFEST_VERSION,
    spec: spec.spec,
    size: spec.size,
    theme: spec.theme,
    shots: shots.map((x) => x.entry),
    timing: { shots: Object.fromEntries(shots.map((x) => [x.entry.name, { ms: x.ms, shown_ms: x.shownMs }])) },
  };
}

/**
 * The manifest of a spec refused whole (D2): the key and the reason, and no
 * shot. `spec` is null: the document was not a valid spec. `app` is what
 * `appVersion` (./job.ts) read, at startup, before any window.
 */
export function refusedManifest(specPath: string, key: string, reason: string, app: { version: string | null; version_reason: string | null }, writtenAt: string): string {
  return JSON.stringify({ manifest: MANIFEST_VERSION, spec: null, spec_file: specPath, refused: { key, reason }, shots: [], app, timing: { shots: {}, written_at: writtenAt } }, null, 2);
}
