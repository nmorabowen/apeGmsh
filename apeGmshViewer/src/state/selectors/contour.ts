// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type BlobRef, type Decl, type DeclPath, type ElementJoinVerdict, type ResultsInfo, type ResultsStage, type State } from "../types.ts";
import { type CrackField, crackFieldOf as stageCrackField } from "../cracks.ts";
import { type ElementComponent, type ElementField, type ElementTopology, type FieldComponent, type NodalField, climOf, componentName, rangeShownOf, componentOf, contourKeysOf, elementComponentOf, elementContourFields, elementTopology, fieldsOf, gaussFields, isNodeTopology, rampParts, topologyLabel, withLevels } from "../contour.ts";
import { type PlaneStatement, type TensorField, planeStatementOf, planeWarning, tensorFields } from "../tensor.ts";
import { type ShellCrackField, shellCrackFieldOf as stageShellCrackField } from "../shellCracks.ts";
import { activationNow, resultsPairing } from "../activation.ts";
import { memoSelector } from "../memo.ts";
import { hiddenElementsOf } from "../search.ts";
import { meanFallbackGroups, usesMatrix } from "../extrapolation.ts";
import { solidShapeOf } from "../slice.ts";
import { type ContourView, type ElementGroupDraw, baseName } from "./base.ts";
import { combinationFieldsOf } from "./combination.ts";
import { combinationContour, compareUserContour, differenceContour, userResultContour, stepReadFailure } from "./internal.ts";

/** VA6d / VF2: a derived contour's stored components, its out-of-plane statement by element, and the line it warns with (null: none). */
export interface DerivedPlane {
  from: string[];
  /** shared and frozen: tensor.ts `planeStatementOf` computes it once per model, set and family, not per step */
  plane: Readonly<PlaneStatement>;
  warning: string | null;
}

/**
 * VF2 (#2924 item 6): what the derived contour on screen (`von_mises_*`) says
 * about its out-of-plane normal, built once for the manifest's
 * `contour.derived` and the banner's warning line (tensor.ts `planeWarning`
 * words it). Null when the contour is not a drawn derived element contour.
 * The groups' element ids are blobs, so the caller hands the store's lookup
 * (a panel never holds the BlobStore: renderer/app.ts closes over it). A
 * drawn element view has its element ids on hand (its join read them), so one
 * missing here throws rather than counting fewer elements.
 */
export function derivedPlaneOf(s: State, blobs: { get(ref: BlobRef): unknown }): DerivedPlane | null {
  const v = contourView(s);
  if (v.state !== "element" || !v.component.derived) return null;
  const t = v.component.derived.tensor;
  const groups = t.groups.map((group) => {
    const g = v.groups.find((x) => x.id === group.id);
    const eids = g ? blobs.get(g.eids) : undefined;
    if (!(eids instanceof Float64Array)) throw new Error(`derivedPlaneOf: the element ids of group ${group.id} are not on hand`);
    return { group, eids };
  });
  const plane = planeStatementOf(t.family, groups, s.decls);
  return { from: [...t.components], plane, warning: planeWarning(t.family, plane) };
}

/** A results file's element-id verdict; a results info without one is unverified (fail closed). */
export function elementVerdictOf(info: ResultsInfo): { verified: true } | { verified: false; reason: string } {
  return info.elementIndex ?? { verified: false, reason: "this results info carries no element-index verdict" };
}

/** The stress and strain fields of a verified file's results stage on screen; a field with no group that makes a tensor is kept, for its refusals. */
export function principalFieldsOf(s: State): TensorField[] {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results || !s.mesh || !elementVerdictOf(s.results).verified) return [];
  const st = s.results.stages[at.stage];
  return st ? tensorFields(st.gauss) : [];
}

/** The field the Principal card draws: the one picked, else the first stress that can draw, then the first field that can; null when the stage has none. */
export function principalFieldOf(s: State): TensorField | null {
  const fields = principalFieldsOf(s);
  const drawable = fields.filter((f) => f.groups.length > 0);
  return fields.find((f) => f.name === s.principal.field) ?? drawable.find((f) => f.family === "stress") ?? drawable[0] ?? fields[0] ?? null;
}

/** The Cracks card's layered shells: the shell crack pattern of a verified file's results stage on screen; null when it records none. */
export function shellCrackFieldOf(s: State): ShellCrackField | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results || !s.mesh || !elementVerdictOf(s.results).verified) return null;
  const st = s.results.stages[at.stage];
  return st?.layers ? stageShellCrackField(st.layers) : null;
}

/** The Cracks card's field: the crack pattern of a verified file's results stage on screen; null when the stage records none. */
export function crackFieldOf(s: State): CrackField | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results || !s.mesh || !elementVerdictOf(s.results).verified) return null;
  const st = s.results.stages[at.stage];
  return st ? stageCrackField(st.gauss) : null;
}

/**
 * The key of an element field's join to the mesh (V4c2a): the results read
 * (a re-read is joined again), the file, the stage, the field, the mesh and
 * the groups' element-id blobs. Null when no verified element field is picked.
 */
export function elementJoinKey(s: State): string | null {
  const at = s.phase.at;
  const c = s.contour;
  if (c.source !== "element" || c.field === null || at?.kind !== "results" || !s.results || !s.mesh || !elementVerdictOf(s.results).verified) return null;
  const st = s.results.stages[at.stage];
  const f = st ? gaussFields(st.gauss).find((x) => x.name === c.field) : undefined;
  if (!st || !f || f.refused !== null) return null;
  const ids = f.groups.map((gid) => st.gauss.find((g) => g.id === gid)?.elementIds?.id ?? "?");
  return `read ${c.reads}|${s.results.path}|${st.id}|elem:${f.name}|mesh ${s.mesh.triElement.id}|${ids.join(",")}`;
}

/**
 * What an element field colours, before the scale is decided (ADR 0145 S9b): the component and
 * the rest the view adds the keys and the scale to. It reads the pick, the rows and their join,
 * never the scan or the ranges, so the step read can ask which component is shown without
 * its key following every scan update.
 */
type ElementFallback = Exclude<Extract<ContourView, { state: "element" }>["fallback"], null>;

interface ElementHead {
  state: "head";
  c: State["contour"];
  hit: { field: ElementField; component: ElementComponent };
  topology: ElementTopology;
  fallback: ElementFallback | null;
  groups: ElementGroupDraw[];
  joinKey: string;
  j: Extract<ElementJoinVerdict, { ok: true }>;
  label: string;
}

/** What an element field colours (V4c2a), or why it cannot; `contourView` calls it once the stage is known. */
function elementView(s: State, st: ResultsStage, label: string): ContourView {
  const h = elementHead(s, st, label);
  return h.state === "head" ? elementDrawn(s, h) : h;
}

function elementHead(s: State, st: ResultsStage, label: string): ContourView | ElementHead {
  const c = s.contour;
  if (c.field === null || c.component === null) return { state: "unavailable", reason: "pick a field" };
  const hit = elementComponentOf(st, c.field, c.component);
  if (!hit) return { state: "unavailable", reason: `stage ${label} has no element field ${c.field} ${componentName(c.component)}` };
  const v = elementVerdictOf(s.results!);
  if (!v.verified) {
    return {
      state: "refused",
      code: "unverified",
      reason: `${baseName(s.results!.path)} does not prove which elements its rows are, so its element results are not drawn (${v.reason})`,
    };
  }
  if (hit.field.refused !== null) return { state: "refused", code: "components", reason: `element field ${c.field}: ${hit.field.refused}` };
  const topology = elementTopology(c.gauss, hit.field.nGauss);
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  const groups: ElementGroupDraw[] = [];
  for (const gid of hit.field.groups) {
    const g = st.gauss.find((x) => x.id === gid)!;
    if (!g.elementIds) return { state: "unavailable", reason: `the element ids of group ${gid} are not loaded` };
    groups.push({ id: g.id, nElements: g.nElements, nGauss: g.nGauss, eids: g.elementIds, naturalCoords: g.naturalCoords });
  }
  const joinKey = elementJoinKey(s)!;
  const j = c.join;
  if (!j || j.key !== joinKey) return { state: "unavailable", reason: "the element rows are being joined to the mesh" };
  if (!j.ok) return { state: "refused", code: j.code, reason: `element field ${c.field}: ${j.reason}` };
  // V4c2b: a node-located topology the field's types or natural coordinates cannot carry reads "unsupported", never a guess.
  // VF (#2940, the owner's rulings on #2924 item 2): the groups of a gauss_node field refused only because they have no
  // natural coordinates (a .ladruno group with no GP_PARAM, or a domain or "bary" frame the reader cannot convert) draw
  // their element means (cell_averaged), per group; every
  // other group is still extrapolated, and the banner and the manifest name the groups that were not.
  const meanGroups = topology === "gauss_node" ? meanFallbackGroups(groups, j.extrapolation) : null;
  const fallback = meanGroups ? { asked: "gauss_node" as const, drawn: "cell_averaged" as const, groups: meanGroups, reason: j.extrapolation.matrix! } : null;
  if (isNodeTopology(topology) && !fallback) {
    const why = j.extrapolation.corners ?? (usesMatrix(topology) ? j.extrapolation.matrix : null);
    if (why !== null) return { state: "refused", code: "unsupported", reason: `element field ${c.field}: ${topology} is unsupported: ${why}` };
  }
  return { state: "head", c, hit, topology, fallback, groups, joinKey, j, label };
}

/** The element field drawn: the head, with the keys and the scale the scan and the step range decide. */
function elementDrawn(s: State, h: ElementHead): ContourView {
  const { c, hit, topology, fallback, groups, joinKey, j, label } = h;
  const keys = contourKeysOf(s)!;
  const { measured, failed } = stepRangeOf(c, keys.step);
  return {
    state: "element",
    field: c.field!,
    component: hit.component,
    topology,
    topologyLabel: topologyLabel(topology, hit.field.nGauss) + (fallback ? `; group(s) ${fallback.groups.join(", ")}: each element's mean (cell_averaged), no natural coordinates` : ""),
    fallback,
    nGauss: hit.field.nGauss,
    groups,
    stageName: label,
    keys,
    joinKey,
    clim: climOf(rangeShownOf(s), measured ? c.stepRange : null, c.scan, keys.scan),
    cmap: c.cmap,
    stepMeasured: measured,
    stepFailed: failed,
    reads: c.reads,
  };
}

/** VR5-j8: whether the stored step range is the step shown's, measured or failed (with why). */
function stepRangeOf(c: State["contour"], key: string): { measured: boolean; failed: string | null } {
  const r = c.stepRange?.key === key ? c.stepRange : null;
  return { measured: r !== null && r.error === null, failed: r?.error ?? null };
}

/** What the contour colours, or why it cannot (V4c1; V4c2a adds element fields). */
export function contourView(s: State): ContourView {
  const v = contourViewOf(s, false);
  // The levels band whatever is drawn: the view carries the ramp as drawn (state/contour.ts `withLevels`).
  return "cmap" in v && s.contour.levels > 0 ? { ...v, cmap: withLevels(rampParts(v.cmap).cmap, s.contour.levels) } : v;
}

/**
 * The element component the contour colours (ADR 0145 S9b), or null: the one `contourView` shows when its
 * state is "element", decided without the scan or the ranges, which change as they are measured.
 */
export function elementShownOf(s: State): ElementComponent | null {
  const v = contourViewOf(s, true);
  return v.state === "head" ? v.hit.component : null;
}

const OFF: ContourView = { state: "off" };

function contourViewOf(s: State, head: false): ContourView;
function contourViewOf(s: State, head: true): ContourView | ElementHead | NodalHead;
function contourViewOf(s: State, head: boolean): ContourView | ElementHead | NodalHead {
  if (s.visibility.colourBy !== "contour") return OFF;
  // `head` asks only which field is measured (`elementShownOf`, `contourMeasureOf`): every view that is not a nodal or element field's is "off" to it.
  if (s.variants.difference) return head ? OFF : differenceContour(s);
  // VU19: a compare user result has no state either, so it is shown whatever phase is on screen.
  if (s.variants.shown !== null) return head ? OFF : compareUserContour(s, s.variants.shown);
  if (s.phase.at?.kind === "combination") return head ? OFF : combinationContour(s, s.phase.at.name);
  // VU16: a user result has no state, so it is shown whatever phase is on screen, with or without results.
  if (s.contour.source === "user") return head ? OFF : userResultContour(s);
  const p = resultsPairing(s);
  if (!s.results || p.state !== "paired") return { state: "unavailable", reason: "no results file pairs with this model, so there is no field to colour by" };
  const at = s.phase.at;
  if (at?.kind !== "results") return { state: "unavailable", reason: "contours colour a results step: choose results in the phase bar" };
  const st = s.results.stages[at.stage];
  if (!st) return { state: "unavailable", reason: `results stage ${at.stage} is not in the file` };
  const label = st.name || st.id;
  if (s.contour.source === "element") return head ? elementHead(s, st, label) : elementView(s, st, label);
  const n = nodalHead(s, st, label);
  if (head) return n;
  if (n.state !== "nodalHead") return n;
  const { keys, hit } = n;
  const { measured, failed } = stepRangeOf(s.contour, keys.step);
  const clim = climOf(rangeShownOf(s), measured ? s.contour.stepRange : null, s.contour.scan, keys.scan);
  return {
    state: "ready",
    field: n.field,
    component: hit.component,
    stageName: label,
    keys,
    clim,
    cmap: s.contour.cmap,
    nodeIds: n.nodeIds,
    stepMeasured: measured,
    stepFailed: failed,
    reads: s.contour.reads,
  };
}

/** What a nodal field colours, before the scale is decided: the pick and its keys, never the scan or the ranges (ADR 0145 S9d). */
interface NodalHead {
  state: "nodalHead";
  field: string;
  hit: NonNullable<ReturnType<typeof componentOf>>;
  keys: { step: string; scan: string };
  nodeIds: BlobRef;
}

function nodalHead(s: State, st: ResultsStage, label: string): ContourView | NodalHead {
  if (fieldsOf(st).length === 0) return { state: "unavailable", reason: `stage ${label} records no nodal results` };
  const c = s.contour;
  if (c.field === null || c.component === null) return { state: "unavailable", reason: "pick a field" };
  const hit = componentOf(st, c.field, c.component);
  if (!hit) return { state: "unavailable", reason: `stage ${label} has no ${c.field} ${componentName(c.component)}` };
  if (!st.nodeIds) return { state: "unavailable", reason: `the node ids of stage ${label} are not loaded` };
  if (!s.mesh) return { state: "unavailable", reason: "no mesh is loaded" };
  return { state: "nodalHead", field: c.field, hit, keys: contourKeysOf(s)!, nodeIds: st.nodeIds };
}

/**
 * What the contour on screen is measured on (ADR 0145 S9d): the step range and the history scan are made for it.
 * It decides the same as `contourView` that the field is a drawn nodal or element one, without reading the scan or
 * the ranges they report to; null for every other view (off, refused, a combination, a difference, a user result).
 */
type ContourMeasure =
  | { state: "ready"; component: FieldComponent; keys: { step: string; scan: string } }
  | { state: "element"; component: ElementComponent; topology: ElementTopology; fallback: ElementFallback | null; groups: ElementGroupDraw[]; joinKey: string; keys: { step: string; scan: string } };

export function contourMeasureOf(s: State): ContourMeasure | null {
  const v = contourViewOf(s, true);
  if (v.state === "nodalHead") return { state: "ready", component: v.hit.component, keys: v.keys };
  if (v.state !== "head") return null;
  return { state: "element", component: v.hit.component, topology: v.topology, fallback: v.fallback, groups: v.groups, joinKey: v.joinKey, keys: contourKeysOf(s)! };
}

/**
 * The range a pick of "fixed" starts from, on the legend's scale and in the
 * command palette alike (VF2-d, #2956): the stored fixed range, else the range
 * the contour shows when it is a finite, non-empty one, else null (there is
 * nothing to start from, and the pick changes nothing).
 */
export function fixedRangeFrom(s: State): { min: number; max: number } | null {
  if (s.contour.fixed) return s.contour.fixed;
  const c = contourView(s);
  if (c.state !== "ready" && c.state !== "element" && c.state !== "combination" && c.state !== "difference" && c.state !== "user") return null;
  const { min, max } = c.clim;
  return min !== null && max !== null && min < max ? { min, max } : null;
}

/**
 * The field picker's rows: the nodal fields of the results stage shown, and
 * the refused components; V4c2a: its element fields (a refused one says why;
 * VA6d: with the derived scalars of each field's tensor, `elementContourFields`),
 * and whether the file's element rows are verified.
 */
export function contourFieldsOf(s: State): {
  fields: NodalField[];
  refused: { component: string; reason: string }[];
  elements: ElementField[];
  elementsVerified: boolean;
} | null {
  const at = s.phase.at;
  // VU7b-2: a User Combination offers the nodal quantities of the cases it reaches, each component alone.
  if (at?.kind === "combination") {
    const f = combinationFieldsOf(s, at.name);
    return f.ok ? { fields: f.fields, refused: [], elements: [], elementsVerified: false } : null;
  }
  const st = at?.kind === "results" ? s.results?.stages[at.stage] : undefined;
  return st ? { fields: fieldsOf(st), refused: st.refusedNodal, elements: elementContourFields(st.gauss), elementsVerified: elementVerdictOf(s.results!).verified } : null;
}

/** V4e3: why a mesh gets no cut-face cap: it has no volumetric cell. */
export const NO_SOLID_CELLS = "No cap: this mesh has no volumetric cells (shells, beams or 2-D), so a cut has no inside to fill.";

export const NO_NODE_TABLE = "No cap: the model was read without its node table, so the cut face cannot be built.";
export const ALL_SOLIDS_HIDDEN = "No cap: every volumetric cell is hidden.";

/** The colour group of a cell: the smallest element-side physical group holding it, ties by name (mesh/build.ts `colourGroups`). */
function colourGroupOf(d: Decl, decls: Readonly<Record<DeclPath, Decl>>): DeclPath | null {
  let best: Decl | null = null;
  for (const p of d.element?.groups ?? []) {
    const g = decls[p];
    if (!g?.group) continue;
    if (!best || g.group.count < best.group!.count || (g.group.count === best.group!.count && g.name.localeCompare(best.name) < 0)) best = g;
  }
  return best?.path ?? null;
}

/** Whether a cell is off the drawing (its element or colour group hidden, or inactive at this stage); null when every cell is on it. */
function cellHiddenTest(s: State): ((d: Decl) => boolean) | null {
  const hidden = new Set(s.visibility.hidden);
  const a = activationNow(s)?.activation;
  const inactive = a?.state === "filtered" ? a.inactiveTags : null;
  if (!hidden.size && !inactive?.size) return null;
  const hiddenElems = hidden.size ? hiddenElementsOf(s) : null;
  return (d) => {
    const g = hidden.size ? colourGroupOf(d, s.decls) : null;
    return (hiddenElems !== null && hiddenElems.has(d.path)) || (g !== null && hidden.has(g)) || (inactive !== null && (d.element?.metas ?? []).some((m) => inactive.has(m.tag)));
  };
}

const allSolidsHiddenOf = memoSelector(
  (s: State, _off: (d: Decl) => boolean) => [s.decls, s.blocks, s.visibility.hidden, activationNow(s)?.activation ?? null] as const,
  (_key, s, off) => {
    let solids = 0, shown = 0;
    for (const d of Object.values(s.decls)) {
      const cell = d.element?.cell;
      if (!cell || solidShapeOf(s.blocks[cell.block]?.code ?? 0) === null) continue;
      solids++;
      if (!off(d)) {
        shown++;
        break;
      }
    }
    return solids > 0 && shown === 0;
  },
);

function allSolidsHidden(s: State): boolean {
  const off = cellHiddenTest(s);
  return off ? allSolidsHiddenOf(s, off) : false;
}

/** #3412: why a contoured cap has no step to colour by (renderer/caps.ts `capInputs` and `cutFaceNote`), or null. */
export function capStepReadNote(s: State): string | null {
  const failed = stepReadFailure(s);
  return failed === null ? null : `No cap: the results step could not be read: ${failed}`;
}

/** V4e3: what the planes panel says under "Contour on cut face": why no cap can be drawn, or null when one can (or no mesh is loaded). */
export function cutFaceNote(s: State): string | null {
  if (!s.mesh) return null;
  if (s.mesh.counts.solidCells === 0) return NO_SOLID_CELLS;
  if (!s.mesh.nodes) return NO_NODE_TABLE;
  // VR5-j8: a contour step whose range could not be measured gets no cap (renderer/caps.ts `capInputs`, the same sentence).
  if (s.visibility.colourBy === "contour") {
    const v = contourView(s);
    if ((v.state === "ready" || v.state === "element") && v.stepFailed !== null) return `No cap: the contour's step range could not be measured: ${v.stepFailed}`;
    const unread = v.state === "ready" || v.state === "element" ? capStepReadNote(s) : null;
    if (unread !== null) return unread;
  }
  return allSolidsHidden(s) ? ALL_SOLIDS_HIDDEN : null;
}
