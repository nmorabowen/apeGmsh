// The pure reducer: `reduce(state, event)` returns the next state and never
// mutates its arguments (test/store.test.ts freezes the input and checks).
// The event union is exhaustive: the `never` check at the end of the switch
// fails to compile when an event is added without a case, and an event the
// code does not know raises at run time.
//
// A slice whose events write only its own part of the state has its own
// sub-reducer under reduce/, the way the clip events call `reduceClip`: each
// takes its sub-state, and what it reads of the rest as explicit inputs, and
// returns the same object when nothing changed. The model's events and the
// cases that read or write several slices (the files, the selection, the
// phase, the results, the contour and the deformed shape) stay here, as do
// the follow-ups a delegated event needs from another slice (`withPhase`,
// `withLineDiagramPick`, `syncLineDiagramDerived`).

import { reduceClip } from "./clip.ts";
import { clipForBuilding, reduceBuildingView } from "./buildingView.ts";
import { reduceAem } from "./aem.ts";
import { particleSystemOf, reduceParticles } from "./results.ts";
import { componentName, contourKeysOf, defaultPick, hasPick, isContourCmap, isLevels, MAX_LEVELS } from "./contour.ts";
import { defaultLineDiagramComponent, lineDiagramKeysOf } from "./lineDiagram.ts";
import { NODE_SIZE_MAX, NODE_SIZE_MIN } from "./nodes.ts";
import { initialCamera, reduceCamera } from "./reduce/camera.ts";
import { initialState } from "./reduce/initial.ts";
import { pickLineDiagram, reduceLineDiagram } from "./reduce/lineDiagram.ts";
import { materialTestForAnotherModel, reduceMaterialTest } from "./reduce/materialTest.ts";
import { reduceOffers } from "./reduce/offers.ts";
import { reduceOverlays } from "./reduce/overlays.ts";
import { reduceUser } from "./reduce/user.ts";
import { reduceVariants } from "./reduce/variants.ts";
import { reduceWindows } from "./reduce/windows.ts";
import { reduceWorkspace, workspaceForAnotherModel } from "./reduce/workspace.ts";
import { savedSets, setTargets } from "./workspace.ts";
import { colouredBy, elementsOfDecl, hiddenByIsolate, selectedElementsOf } from "./search.ts";
import {
  combinationFieldsOf,
  combinationRequestOf,
  deformOf,
  compareUserRequestOf,
  differencePlanOf,
  elementJoinKey,
  geometryPairing,
  resultsPairing,
  stageCount,
  stageIdentity,
  syncLineDiagramDerived,
  userResultPickOf,
  userResultRequestOf,
} from "./selectors.ts";
import { initialSearch, initialSpotlight } from "./spotlight.ts";
import { THEME_MODES } from "../theme/tokens.ts";
import { SET_KINDS, TARGET_KINDS } from "./types.ts";
import type { ArtifactInfo, ArtifactKind, ContourState, DeclPath, Event, JobName, JobStatus, MeshInfo, PhaseKey, Pick, State, UnitSystemId } from "./types.ts";
import { UNIT_SYSTEM_IDS } from "./units.ts";

export { canonicalPose, initialCamera, ROLL_TOLERANCE } from "./reduce/camera.ts";
export { emptyRecord, initialContour, initialDeform, initialLineDiagram, initialState } from "./reduce/initial.ts";
export { initialOffers, MAX_OFFERS } from "./reduce/offers.ts";
export { initialCracks, initialHinges, initialLoads, initialPrincipal, initialReactions, initialSprings, initialSupports, initialVectors } from "./reduce/overlays.ts";
export { NO_USER_FILE, userEventOf, userInfoOf, userPathOf, userReadable } from "./reduce/user.ts";
export { initialVariants } from "./reduce/variants.ts";
export { initialWorkspace } from "./reduce/workspace.ts";

type Markers = { on: boolean; size: number | null; auto: boolean };

/** On while the size is automatic asks for it to be chosen again (null); the user's own size stays. */
function markersOn<M extends Markers>(m: M, on: boolean): M {
  if (m.on === on) return m;
  return { ...m, on, size: on && m.auto ? null : m.size };
}

/** A user's size (clamped), the effects' choice (`auto`), or null to choose again. */
function markerSize<M extends Markers>(m: M, size: number | null, auto: boolean | undefined): M {
  if (size === null) return { ...m, size: null, auto: true };
  if (!Number.isFinite(size)) return m;
  return { ...m, size: Math.max(NODE_SIZE_MIN, Math.min(NODE_SIZE_MAX, size)), auto: auto === true };
}

/** The opacity a model opens on: solids translucent when they would hide beams, else opaque. */
export function defaultOpacity(mesh: MeshInfo): number {
  const hasLines = mesh.counts.lineCells > 0 || mesh.counts.opsOnly > 0;
  return mesh.counts.solidCells > 0 && hasLines ? 0.35 : 1;
}

function syncContourUnits(c: ContourState, declaredUnits: UnitSystemId | null, keepManual: boolean): ContourState {
  if (declaredUnits !== null) {
    const targetUnits = keepManual && c.declaredUnits === declaredUnits && c.targetUnits !== "as_stored" ? c.targetUnits : declaredUnits;
    return { ...c, declaredUnits, sourceUnits: declaredUnits, targetUnits };
  }
  if (!keepManual || c.declaredUnits !== null) {
    return { ...c, declaredUnits: null, sourceUnits: null, targetUnits: "as_stored" };
  }
  return { ...c, declaredUnits: null };
}

/** The jobs' statuses without `name`'s: the same object when it has none. */
function withoutJob(jobs: State["jobs"], name: JobName): State["jobs"] {
  if (!jobs[name]) return jobs;
  const { [name]: _dropped, ...rest } = jobs;
  return rest;
}

/** The element kind emptied; the active kind and the node kind stay (ADR 0138 D2). */
const noElements = (sel: State["selection"]): State["selection"] => ({ ...sel, decls: [], picks: [] });

/** A node tag as a selection holds it: a non-negative integer (a FEM id). */
function nodeTag(t: unknown, where: string): number {
  if (typeof t !== "number" || !Number.isInteger(t) || t < 0) throw new RangeError(`${where}: ${JSON.stringify(t)} is not a node tag`);
  return t;
}

/**
 * The node kind's tags after one edit, in pick order (ADR 0138 D2, D9). One
 * pass over each list, through a set, so an edit costs what its lists hold.
 */
export function editNodes(now: readonly number[], tags: readonly number[], mode: "replace" | "add" | "toggle" | "remove"): number[] {
  for (const t of tags) nodeTag(t, "selectNodes");
  if (mode === "replace") return [...new Set(tags)];
  if (mode === "remove") {
    const drop = new Set(tags);
    return now.filter((t) => !drop.has(t));
  }
  const have = new Set(now);
  if (mode === "add") return [...now, ...[...new Set(tags)].filter((t) => !have.has(t))];
  const flip = new Set(tags);
  return [...now.filter((t) => !flip.has(t)), ...[...flip].filter((t) => !have.has(t))];
}

/**
 * The element kind without the elements of `decls` (ADR 0138 D6). A selected
 * group, label or material that holds one of them gives way to its other
 * elements, so taking one element out of a selected group works. One pass over
 * the selection and the groups it names.
 */
function withoutElements(s: State, decls: readonly DeclPath[]): State["selection"] {
  const out = new Set<DeclPath>();
  for (const d of decls) for (const m of elementsOfDecl(s, d)) out.add(m);
  const sel = s.selection;
  const have = new Set(sel.decls);
  const next: DeclPath[] = [], picks: Pick[] = [];
  sel.decls.forEach((d, i) => {
    if (out.has(d)) return;
    const members = s.decls[d]?.kind === "element" ? null : elementsOfDecl(s, d);
    if (members === null || !members.some((m) => out.has(m))) {
      next.push(d);
      picks.push(sel.picks[i]!);
      return;
    }
    for (const m of members) {
      if (out.has(m) || have.has(m)) continue;
      have.add(m);
      next.push(m);
      picks.push({ decl: m, at: null, nodes: null });
    }
  });
  return { ...sel, decls: next, picks };
}

function opened(path: string): ArtifactInfo {
  return {
    path,
    status: "opened",
    error: null,
    stale: false,
    sizeBytes: 0,
    readMs: 0,
    zones: {},
    warnings: [],
    counts: { nodes: 0, cells: 0, opsOnly: 0 },
    sessionId: null,
  };
}

function samePhase(a: PhaseKey, b: PhaseKey): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === "stage" && b.kind === "stage") return a.index === b.index;
  // The same results stage is the same phase; the step is the position within it.
  if (a.kind === "results" && b.kind === "results") return a.stage === b.stage;
  if (a.kind === "combination" && b.kind === "combination") return a.name === b.name;
  return true;
}

/**
 * Why User Combination `name` cannot be shown now, or null when it can: the
 * mesh is loaded and the set's `.user.h5` lists it (a refused row is never
 * shown). While the file is read again the combination stays (`pending`), so a
 * re-read does not drop the state the user picked; its old value is not shown.
 */
function combinationProblem(s: State, name: string): string | null {
  if (!s.mesh) return "no mesh is loaded";
  const u = s.user;
  if (u === null) return "the set has no .user.h5";
  if (u.status === "reading") return null;
  if (u.status === "failed") return `the user file is refused: ${u.error}`;
  const c = u.info.combinations;
  if (c === null) return `${u.path} holds no User Combination`;
  if (!c.ok) return `/combinations is refused: ${c.reason}`;
  if (c.items.some((x) => x.name === name)) return null;
  const r = c.refused.find((x) => x.name === name);
  return r ? `User Combination ${JSON.stringify(name)} is refused: ${r.reason} (${r.detail})` : `the user file lists no User Combination ${JSON.stringify(name)}`;
}

/** The steps of results stage `stage`, or 0 when there is no such stage. */
const stepsOf = (s: State, stage: number): number => s.results?.stages[stage]?.time.length ?? 0;

function checkStep(s: State, stage: number, step: number, who: string): void {
  const n = stepsOf(s, stage);
  if (!Number.isInteger(step) || step < 0 || step >= n) {
    throw new RangeError(`${who}: step ${JSON.stringify(step)} is outside results stage ${stage} (0..${n - 1})`);
  }
}

function artifactAt(s: State, path: string): ArtifactKind | null {
  for (const k of ["geometry", "model", "results"] as const) if (s.artifacts[k]?.path === path) return k;
  return null;
}

const uniq = (a: readonly DeclPath[]): DeclPath[] => [...new Set(a)];

/**
 * The phase axis from what is loaded: geometry when the sibling may be drawn
 * (it pairs with the model, or there is no model), then the mesh. The phase
 * shown stays where it was while it is still on the axis; otherwise it is the
 * mesh, or the geometry when there is no mesh.
 */
function withPhase(s: State, preserveLineNotice = false): State {
  const axis: PhaseKey[] = [];
  if (geometryPairing(s).draw) axis.push({ kind: "geometry" });
  if (s.mesh) axis.push({ kind: "mesh" });
  // V4b: one entry per results stage, only while the results pair with the
  // model by content (a mismatch draws nothing of them).
  if (s.mesh && s.results && resultsPairing(s).state === "paired") {
    s.results.stages.forEach((_, i) => axis.push({ kind: "results", stage: i, step: 0 }));
  }
  const prev = s.phase.at;
  // VU7b-2: a User Combination is off the axis; it stays shown while the user file still lists it.
  const kept = prev !== null && (prev.kind === "combination" ? combinationProblem(s, prev.name) === null : axis.some((k) => samePhase(k, prev)));
  let at = kept ? prev : (axis.find((k) => k.kind === "mesh") ?? axis[0] ?? null);
  // A results position keeps its step while the stage still has it; a stage
  // that shrank (a re-read) clamps it to its last step.
  if (at?.kind === "results") {
    const n = stepsOf(s, at.stage);
    if (n === 0) at = axis.find((k) => k.kind === "mesh") ?? null;
    else if (at.step >= n) at = { ...at, step: n - 1 };
  }
  const resultStep = at?.kind === "results" && s.resultStep && s.resultStep.stage === at.stage && s.resultStep.step === at.step ? s.resultStep : null;
  // A combination's read belongs to the combination shown, and to nothing after it.
  const combination = at?.kind === "combination" ? s.combination : null;
  // The reference stays pinned while its stage is still on the axis under the same id and still has its step.
  const r = s.reference;
  const reference = r && axis.some((k) => k.kind === "results" && k.stage === r.stage) && s.results?.stages[r.stage]?.id === r.stageId && r.step < stepsOf(s, r.stage) ? r : null;
  return withLineDiagramPick(withContourPick({ ...s, phase: { axis, at }, resultStep, combination, reference }), preserveLineNotice);
}

/** The stage a contour pick is checked against: the results stage shown. */
const shownStage = (s: State) => (s.phase.at?.kind === "results" ? s.results?.stages[s.phase.at.stage] : undefined);

/**
 * Colouring by contour with nothing picked, on a results stage: its first
 * field and component (V4c1). Not after a re-read cleared the pick: the
 * notice stands, and the user picks again (`setContourField` clears it).
 */
function withContourPick(s: State): State {
  if (s.phase.at?.kind === "combination") return withCombinationPick(s, s.phase.at.name);
  if (s.visibility.colourBy !== "contour" || s.contour.field !== null || s.contour.notice !== null) return s;
  const pick = defaultPick(shownStage(s));
  return pick ? { ...s, contour: { ...s.contour, ...pick } } : s;
}

/**
 * VU7b-2: on a User Combination, a pick it offers stays; any other is replaced
 * by its first component (a stage's `DISPLACEMENT/Ux` carries over, because a
 * case names its columns as a `.ladruno` stage does). A combination colours by
 * one nodal component; it never offers a magnitude.
 */
function withCombinationPick(s: State, name: string): State {
  if (s.visibility.colourBy !== "contour") return s;
  const f = combinationFieldsOf(s, name);
  if (!f.ok) return s;
  const c = s.contour;
  if (c.source === "nodal" && f.fields.some((x) => x.name === c.field && x.components.some((y) => y.key === c.component))) return s;
  const first = f.fields[0]!;
  return { ...s, contour: { ...c, source: "nodal", field: first.name, component: first.components[0]!.key, join: null, notice: null } };
}

/**
 * Auto-pick a line-station component when landing on a results stage with
 * `lineStations` and `lineDiagram.component` is null or absent from the stage
 * (reduce/lineDiagram.ts `pickLineDiagram`), then re-derive the chains and the
 * hover from the selection when it asks.
 */
function withLineDiagramPick(s: State, preserveNotice = false): State {
  const { ld, sync } = pickLineDiagram(s.lineDiagram, shownStage(s), () => lineDiagramKeysOf(s), preserveNotice);
  const t = ld === s.lineDiagram ? s : { ...s, lineDiagram: ld };
  return sync ? syncLineDiagramDerived(t) : t;
}

export function reduce(s: State, e: Event): State {
  let next = reduceEvent(s, e);
  if (SELECTION_EDITS.has(e.type)) next = withSelectionStep(s, next);
  return e.type === "setContourField" ? withoutCompareUser(next) : next;
}

/** ADR 0138 D6: the events that edit a selection, each one step of its undo. */
const SELECTION_EDITS: ReadonlySet<Event["type"]> = new Set(["select", "selectAdd", "selectDecls", "clearSelection", "selectNodes", "selectSet"]);

/** How many selection edits undo keeps. Steps share the store's immutable arrays, so a step costs a few references. */
export const SELECTION_UNDO_LIMIT = 100;

const sameList = <T>(a: readonly T[], b: readonly T[]) => a === b || (a.length === b.length && a.every((x, i) => x === b[i]));

/** `next` with the members `prev` held pushed onto the selection's undo, when the edit changed them; redo is cleared. */
function withSelectionStep(prev: State, next: State): State {
  const a = prev.selection, b = next.selection;
  const elements = !sameList(a.decls, b.decls), nodes = !sameList(a.nodes, b.nodes);
  if (!elements && !nodes) return next;
  const step = { kind: elements ? ("element" as const) : ("node" as const), decls: a.decls, picks: a.picks, nodes: a.nodes };
  return { ...next, selectionUndo: { past: [...prev.selectionUndo.past, step].slice(-SELECTION_UNDO_LIMIT), future: [] } };
}

/** Undo (`from` past, `to` future) or redo (the reverse): the members put back, the current ones kept for the other way. */
function stepSelection(s: State, from: "past" | "future"): State {
  const to = from === "past" ? "future" : "past";
  const list = s.selectionUndo[from], step = list.at(-1);
  if (!step) return s;
  const sel = s.selection;
  const back = { kind: step.kind, decls: sel.decls, picks: sel.picks, nodes: sel.nodes };
  return syncLineDiagramDerived({
    ...s,
    selection: { ...sel, active: step.kind, decls: step.decls, picks: step.picks, nodes: step.nodes },
    selectionUndo: { ...s.selectionUndo, [from]: list.slice(0, -1), [to]: [...s.selectionUndo[to], back] } as State["selectionUndo"],
  });
}

/** The variants reducer's inputs for a Hide: `showCompareUser` with no pick reads none of them. */
const HIDE_INPUTS = {
  differenceKey: () => {
    throw new Error("showCompareUser (Hide) asked for the difference key");
  },
  compareUserKey: () => {
    throw new Error("showCompareUser (Hide) asked for the compare user key");
  },
};

/**
 * VF (#2943, #2902 item 3): a contour field pick replaces a compare user
 * result drawn, as the panel's Hide does. One contour at a time, and
 * `contourView` draws the compare result before the pick, so leaving it would
 * keep it on screen whatever field the legend picked. A pick the reducer
 * refused threw before this, so the compare result stays.
 */
function withoutCompareUser(s: State): State {
  if (s.variants.shown === null) return s;
  return { ...s, variants: reduceVariants(s.variants, { type: "showCompareUser", pick: null }, HIDE_INPUTS) };
}

function reduceEvent(s: State, e: Event): State {
  switch (e.type) {
    case "fileOpened": {
      const prev = s.artifacts[e.artifact];
      // The same path again (a reload after fileChanged) keeps what was read until the new read lands.
      // A read of the results that is out when the path is asked again is that read: a change that arrived during it stays unread (the request joins a read that predates it).
      const joins = e.artifact === "results" && prev?.path === e.path && prev.reading === true;
      const info: ArtifactInfo = { ...(prev && prev.path === e.path ? { ...prev, stale: joins ? prev.stale : false, error: null } : opened(e.path)), reading: true };
      // Another results file: the metadata read from the old one goes with it.
      const clearedResults = e.artifact === "results" && !(prev && prev.path === e.path);
      const results = clearedResults ? null : s.results;
      const contour = clearedResults ? syncContourUnits(s.contour, s.units, s.artifacts.model?.status === "ready") : s.contour;
      const lineDiagram = clearedResults
        ? { ...s.lineDiagram, stepRange: null, scan: null, drawnBeams: [], chains: [], hover: null }
        : s.lineDiagram;
      // VA1: opening another model drops the camera of the one shown; the same path again (a reload, a retry after a failed read) keeps it.
      const anotherModel = e.artifact === "model" && !(prev && prev.path === e.path);
      const camera = anotherModel ? { ...initialCamera, seq: s.camera.seq } : s.camera;
      // VU9a: another model's set has another workspace; the last one's read is never edited against it.
      const workspace = anotherModel ? workspaceForAnotherModel(s.workspace) : s.workspace;
      // ADR 0135: a tester run belongs to the model it read.
      const materialTest = anotherModel ? materialTestForAnotherModel(s.materialTest) : s.materialTest;
      return withPhase({ ...s, artifacts: { ...s.artifacts, [e.artifact]: info }, results, contour, lineDiagram, camera, workspace, materialTest });
    }
    case "fileLoaded": {
      // A fileChanged that arrived while this read ran keeps the artifact
      // stale, so the effects read it once more.
      const prev = s.artifacts[e.artifact];
      const info: ArtifactInfo = { ...e.load.info, stale: prev !== null && prev.path === e.load.info.path && prev.stale };
      if (e.artifact === "geometry") {
        return withPhase({ ...s, artifacts: { ...s.artifacts, geometry: info }, geometry: e.load.geometry });
      }
      const { decls, names, blocks, mesh, provenance, provenanceOrigin, definitions, sequence, lineage, stageElements } = e.load;
      // A model read for the first time opens on the mesh. A re-read of the
      // same file (D1 rewrites it every run) keeps the phase shown only while
      // that phase is still on the axis: a re-read model with a new
      // session_id no longer pairs with the old geometry, so the geometry
      // phase leaves the axis. That is why a D1 re-run re-reads the model and
      // its geometry together and lands them in one `setLoaded`.
      const reread = prev !== null && prev.status === "ready" && prev.path === info.path;
      // The stage selection survives a re-read only while its row still
      // names the same stage; a new file, or a changed row, clears it.
      const keep = reread && s.stage !== null && stageIdentity(s.sequence, s.stage) === stageIdentity(sequence, s.stage);
      const modelUnits = e.load.units ?? null;
      const declaredUnits = modelUnits ?? s.results?.units ?? null;
      const opacity = reread ? s.visibility.opacity : defaultOpacity(mesh);
      const extrudeFrames = reread ? s.visibility.extrudeFrames : false;
      const showOffsets = reread ? s.visibility.showOffsets : Boolean(mesh.frameExtrusion?.hasJointOffsets);
      return withPhase({
        ...s,
        phase: reread ? s.phase : { ...s.phase, at: null },
        artifacts: { ...s.artifacts, model: info },
        decls,
        names,
        blocks,
        mesh,
        provenance,
        provenanceOrigin,
        definitions,
        neutralLoads: e.load.neutralLoads ?? null,
        sequence,
        building: e.load.building,
        // ADR 0143 S3: the registration's planes; a re-read keeps the building view its new registration still has, another model shows the full model.
        clip: clipForBuilding(s.clip, e.load.building, reread),
        lineage,
        stageElements,
        ndm: e.load.ndm ?? { ndm: null, reason: "the model's /meta/ndm was not read" },
        units: modelUnits,
        contour: syncContourUnits(s.contour, declaredUnits, reread || s.results !== null),
        loads: reread ? s.loads : { ...s.loads, selectedPatterns: null },
        stage: keep ? s.stage : null,
        selection: { ...s.selection, decls: [], picks: [], nodes: [] },
        // A step could name a declaration the new read no longer has.
        selectionUndo: { past: [], future: [] },
        hover: null,
        visibility: { ...s.visibility, hidden: [], opacity, extrudeFrames, showOffsets },
        // A chosen size belongs to the model it was chosen for; the user's own stays.
        nodes: { ...s.nodes, on: reread ? s.nodes.on : false, size: s.nodes.auto ? null : s.nodes.size },
        hinges: { ...s.hinges, on: reread ? s.hinges.on : false, size: s.hinges.auto ? null : s.hinges.size, element: reread ? s.hinges.element : null, history: null, notice: null },
        // The history is dropped above, so the job's outcome with it: the store no longer holds one, and the job reads the history again (ADR 0145 D5).
        jobs: withoutJob(s.jobs, "hingeHistory"),
        gaussPoints: { ...s.gaussPoints, on: reread ? s.gaussPoints.on : false, size: s.gaussPoints.auto ? null : s.gaussPoints.size, measured: null },
        inspector: { pinned: [] },
        spotlight: reread ? s.spotlight : { ...initialSpotlight, seq: s.spotlight.seq },
        search: reread ? s.search : { ...initialSearch, seq: s.search.seq },
        // The request count survives the re-read (see State.source).
        source: { seq: s.source.seq, request: null, last: null },
        // VA1: a read of the path already read keeps the view (a re-read, and a
        // retry after a failed re-read). A path never read opens framed: a pose
        // moved while it loaded, or after its first read failed, is not its own.
        camera: s.camera.read === info.path ? s.camera : { ...initialCamera, seq: s.camera.seq, read: info.path },
      });
    }
    case "setLoaded": {
      // Geometry first, then the model: the pairing is judged once, on the pair.
      let t = s;
      if (e.geometry) t = reduce(t, { type: "fileLoaded", artifact: "geometry", load: e.geometry });
      if (e.model) t = reduce(t, { type: "fileLoaded", artifact: "model", load: e.model });
      return t;
    }
    case "fileFailed": {
      const prev = s.artifacts[e.artifact];
      // A fileChanged that arrived during the failed read keeps the artifact
      // stale (the read may have hit a half-written file); the effects retry.
      const stale = prev !== null && prev.path === e.path && prev.stale;
      const info: ArtifactInfo = { ...(prev && prev.path === e.path ? prev : opened(e.path)), status: "failed", error: e.error, stale, reading: false };
      if (e.artifact === "geometry") return withPhase({ ...s, artifacts: { ...s.artifacts, geometry: info }, geometry: null });
      if (e.artifact === "results") {
        return withPhase({
          ...s,
          artifacts: { ...s.artifacts, results: info },
          results: null,
          contour: syncContourUnits(s.contour, s.units, s.artifacts.model?.status === "ready"),
          lineDiagram: { ...s.lineDiagram, stepRange: null, scan: null, drawnBeams: [], chains: [], hover: null },
        });
      }
      // The model is gone with its derivations; the failure is shown instead.
      // The results stay read (they re-pair when a model loads).
      return withPhase({
        ...initialState,
        artifacts: { ...s.artifacts, model: info },
        visibility: s.visibility,
        windows: s.windows,
        geometry: s.geometry,
        results: s.results,
        // ADR 0130: the .user.h5 is the set's; renderer/app.ts opens and closes it with the set.
        user: s.user,
        // ADR 0134 D5: the particles are the set's, not the model's (a particle set draws with no model).
        particles: s.particles,
        particleSet: s.particleSet,
        // ADR 0137 D4: the memory warning of the load stays with its path (selectors.ts `noticesOf` matches it).
        memory: s.memory,
        // ADR 0137 H1: tool windows are the window's, not the model's; so is the bug report (a failed load is when one is saved).
        tools: s.tools,
        bug: s.bug,
        // The runs leave with the model, the ids go on: a late answer of a run the switch cancelled cannot finish a new run (architecture review 2026-11-24, finding 8).
        materialTest: materialTestForAnotherModel(s.materialTest),
        contour: syncContourUnits({ ...initialState.contour, reads: s.contour.reads }, s.results?.units ?? particleSystemOf(s.particles), false),
        spotlight: { ...initialSpotlight, seq: s.spotlight.seq },
        search: { ...initialSearch, seq: s.search.seq },
        source: { ...initialState.source, seq: s.source.seq },
        // V4d: the user's deformed-shape settings stand; the count was for the old model.
        deform: { ...s.deform, measured: null },
        // V4e1: the section planes stand too (the slider re-derives its range from the next mesh); ADR 0143 S3: the building view and its planes go with the model.
        clip: clipForBuilding(s.clip, { status: "absent" }, false),
        // VA1: the theme is the window's. The camera stands through a failed
        // re-read of the model shown; a failed first read of a path drops a
        // pose moved while it loaded (the model shown then was another one),
        // and the path stays unread (camera.read), so its retry opens framed.
        camera: s.camera.read === e.path ? s.camera : { ...initialCamera, seq: s.camera.seq },
        theme: s.theme,
        // VA5: offers last for the window session (ADR 0128 D5).
        offers: s.offers,
        // VU10: the study and the compare set are the window's, not the model's (a switch loads another model).
        variants: s.variants,
        // VU9a: a failed read of the model leaves no workspace edited against it; a read that lands reads it again.
        workspace: workspaceForAnotherModel(s.workspace),
        lineDiagram: { ...s.lineDiagram, stepRange: null, scan: null, drawnBeams: [], chains: [], hover: null },
        loads: { ...s.loads, selectedPatterns: null },
      });
    }
    case "fileClosed": {
      if (!s.artifacts[e.artifact]) return s;
      if (e.artifact === "geometry") return withPhase({ ...s, artifacts: { ...s.artifacts, geometry: null }, geometry: null });
      if (e.artifact === "results") {
        return withPhase({
          ...s,
          artifacts: { ...s.artifacts, results: null },
          results: null,
          contour: syncContourUnits(s.contour, s.units, s.artifacts.model?.status === "ready"),
          lineDiagram: { ...s.lineDiagram, stepRange: null, scan: null, drawnBeams: [], chains: [], hover: null },
        });
      }
      return withPhase({
        ...initialState,
        artifacts: { ...s.artifacts, model: null },
        visibility: s.visibility,
        windows: s.windows,
        geometry: s.geometry,
        results: s.results,
        user: s.user,
        particles: s.particles,
        particleSet: s.particleSet,
        // ADR 0137 D4: the memory warning of the load stays with its path (selectors.ts `noticesOf` matches it).
        memory: s.memory,
        // ADR 0137 H1: tool windows are the window's, not the model's; so is the bug report (a failed load is when one is saved).
        tools: s.tools,
        bug: s.bug,
        // The runs leave with the model, the ids go on: a late answer of a run the switch cancelled cannot finish a new run (architecture review 2026-11-24, finding 8).
        materialTest: materialTestForAnotherModel(s.materialTest),
        contour: syncContourUnits({ ...initialState.contour, reads: s.contour.reads }, s.results?.units ?? particleSystemOf(s.particles), false),
        spotlight: { ...initialSpotlight, seq: s.spotlight.seq },
        search: { ...initialSearch, seq: s.search.seq },
        source: { ...initialState.source, seq: s.source.seq },
        // V4d: the user's deformed-shape settings stand; the count was for the old model.
        deform: { ...s.deform, measured: null },
        // V4e1: the section planes stand too (the slider re-derives its range from the next mesh); ADR 0143 S3: the building view and its planes go with the model.
        clip: clipForBuilding(s.clip, { status: "absent" }, false),
        // VA1: the camera and the theme are the window's, not the model's.
        camera: s.camera,
        theme: s.theme,
        // VA5: offers last for the window session (ADR 0128 D5).
        offers: s.offers,
        // VU10: the study and the compare set are the window's, not the model's (a switch loads another model).
        variants: s.variants,
        // VU9a: the closed set's workspace leaves; the pick kind and the request count are the window's.
        workspace: workspaceForAnotherModel(s.workspace),
        lineDiagram: { ...s.lineDiagram, stepRange: null, scan: null, drawnBeams: [], chains: [], hover: null },
        loads: { ...s.loads, selectedPatterns: null },
      });
    }
    case "fileChanged": {
      const k = artifactAt(s, e.path);
      if (!k) return s;
      // Only marks the file stale: the sequence shown is still the one read,
      // so the stage selection stands until the re-read lands (fileLoaded
      // keeps it only if that row still names the same stage).
      return { ...s, artifacts: { ...s.artifacts, [k]: { ...s.artifacts[k]!, stale: true } } };
    }
    case "memoryStatus":
      return { ...s, memory: e.status };
    case "layerFailures":
      return { ...s, layerFailures: e.failures };
    // ADR 0137 H1: the tool windows. The request is the effect's (renderer/tools.ts); the statuses and the pause are main's.
    case "openTool":
      return { ...s, tools: { ...s.tools, request: { tool: e.tool, seq: (s.tools.request?.seq ?? 0) + 1, newWindow: e.newWindow === true } } };
    case "toolStatus":
      return { ...s, tools: { ...s.tools, windows: { ...s.tools.windows, [e.status.window]: e.status } } };
    case "toolsPaused":
      return e.paused === s.tools.paused ? s : { ...s, tools: { ...s.tools, paused: e.paused } };
    case "saveBug":
      return s.bug === null || s.bug.status === "saving" ? s : { ...s, bug: { status: "saving", note: null } };
    case "bugStatus":
      return { ...s, bug: e.status };
    case "setPlaying":
      return e.on === s.playing ? s : { ...s, playing: e.on };
    case "jobStatus": {
      // ADR 0145 D5: a job's key and status (src/effects/job.ts); the same status again changes nothing.
      const was = s.jobs[e.job];
      if (e.status === null) {
        if (!was) return s;
        const jobs: Partial<Record<JobName, JobStatus>> = { ...s.jobs };
        delete jobs[e.job];
        return { ...s, jobs };
      }
      if (was && was.key === e.status.key && was.status === e.status.status && was.reason === e.status.reason) return s;
      return { ...s, jobs: { ...s.jobs, [e.job]: e.status } };
    }
    case "zoneRefused": {
      const prev = s.artifacts[e.artifact];
      if (!prev) throw new Error(`zoneRefused for ${e.artifact} before fileOpened`);
      const zones = {
        ...prev.zones,
        [e.zone]: { status: "refused" as const, version: e.version, accepted: e.accepted, newer: e.newer, reason: e.reason },
      };
      return { ...s, artifacts: { ...s.artifacts, [e.artifact]: { ...prev, zones } } };
    }
    case "select":
      if (!(e.pick.decl in s.decls)) throw new Error(`select: ${e.pick.decl} is not a declaration of the loaded model`);
      return syncLineDiagramDerived({ ...s, selection: { ...s.selection, decls: [e.pick.decl], picks: [e.pick] } });
    case "selectAdd": {
      if (!(e.pick.decl in s.decls)) throw new Error(`selectAdd: ${e.pick.decl} is not a declaration of the loaded model`);
      const sel = s.selection;
      if (sel.decls.includes(e.pick.decl)) {
        const decls = sel.decls.filter((d) => d !== e.pick.decl);
        const picks = sel.picks.filter((p) => p.decl !== e.pick.decl);
        return syncLineDiagramDerived({ ...s, selection: { ...sel, decls, picks } });
      }
      // An element selected through a group, label or material it belongs to: Shift+click takes it out, and
      // each such declaration is replaced by its other elements (ADR 0138 Context: the group stayed selected).
      if (selectedElementsOf(s).includes(e.pick.decl)) return syncLineDiagramDerived({ ...s, selection: withoutElements(s, [e.pick.decl]) });
      return syncLineDiagramDerived({
        ...s,
        selection: { ...sel, decls: [...sel.decls, e.pick.decl], picks: [...sel.picks, e.pick] },
      });
    }
    case "selectDecls": {
      for (const d of e.decls) {
        if (!(d in s.decls)) throw new Error(`selectDecls: ${d} is not a declaration of the loaded model`);
      }
      // ADR 0138 D6: Ctrl takes the declarations' elements out, wherever they were selected from.
      if (e.remove) return syncLineDiagramDerived({ ...s, selection: withoutElements(s, e.decls) });
      const next = uniq(e.add ? [...s.selection.decls, ...e.decls] : e.decls);
      // One map of the picks already held: a lookup per declaration made adding to a large selection quadratic.
      const held = new Map(s.selection.picks.map((p) => [p.decl, p] as const));
      const picks = next.map((decl) => held.get(decl) ?? { decl, at: null, nodes: null });
      return syncLineDiagramDerived({ ...s, selection: { ...s.selection, decls: next, picks } });
    }
    case "clearSelection": {
      const kind = e.kind ?? s.selection.active;
      if (!(TARGET_KINDS as readonly string[]).includes(kind)) throw new RangeError(`clearSelection: ${JSON.stringify(kind)} is not a target kind`);
      if (kind === "node") return s.selection.nodes.length === 0 ? s : { ...s, selection: { ...s.selection, nodes: [] } };
      return s.selection.decls.length === 0 ? s : syncLineDiagramDerived({ ...s, selection: noElements(s.selection) });
    }
    case "selectNodes": {
      if (!["replace", "add", "toggle", "remove"].includes(e.mode)) throw new RangeError(`selectNodes: ${JSON.stringify(e.mode)} is not replace, add, toggle or remove`);
      const nodes = editNodes(s.selection.nodes, e.tags, e.mode);
      const same = nodes.length === s.selection.nodes.length && nodes.every((t, i) => t === s.selection.nodes[i]);
      return same ? s : { ...s, selection: { ...s.selection, nodes } };
    }
    case "setSelectThrough":
      if (typeof (e as { on: unknown }).on !== "boolean") throw new TypeError(`setSelectThrough: ${JSON.stringify((e as { on: unknown }).on)} is not a boolean`);
      return s.selection.through === e.on ? s : { ...s, selection: { ...s.selection, through: e.on } };
    case "setSelectLasso":
      if (typeof (e as { on: unknown }).on !== "boolean") throw new TypeError(`setSelectLasso: ${JSON.stringify((e as { on: unknown }).on)} is not a boolean`);
      return s.selection.lasso === e.on ? s : { ...s, selection: { ...s.selection, lasso: e.on } };
    case "selectSet": {
      if (!["replace", "add", "remove"].includes(e.mode)) throw new RangeError(`selectSet: ${JSON.stringify(e.mode)} is not replace, add or remove`);
      const set = savedSets(s).find((x) => x.row === e.row);
      if (!set) throw new Error(`selectSet: the workspace read holds no set at row ${e.row}`);
      const t = setTargets(s, set);
      const active = { ...s, selection: { ...s.selection, active: t.kind } };
      if (t.kind === "node") return reduceEvent(active, { type: "selectNodes", tags: t.nodes, mode: e.mode });
      if (e.mode === "replace" && t.decls.length === 0) return reduceEvent(active, { type: "clearSelection", kind: "element" });
      return reduceEvent(active, { type: "selectDecls", decls: t.decls, add: e.mode === "add", remove: e.mode === "remove" });
    }
    case "undoSelection":
      return stepSelection(s, "past");
    case "redoSelection":
      return stepSelection(s, "future");
    case "setWorkspaceKind": {
      // The sets panel's toggle is the active kind (ADR 0138 D2): one value, read by the click and by a new set.
      if (!(SET_KINDS as readonly string[]).includes(e.kind)) throw new RangeError(`setWorkspaceKind: ${JSON.stringify(e.kind)} is not nodes or elements`);
      const active = e.kind === "nodes" ? "node" : "element";
      return s.selection.active === active ? s : { ...s, selection: { ...s.selection, active } };
    }
    case "hover":
      return syncLineDiagramDerived({ ...s, hover: e.at });
    case "setHidden": {
      if (e.hidden) return { ...s, visibility: { ...s.visibility, hidden: uniq([...s.visibility.hidden, ...e.decls]) } };
      // Showing a group shows all it colours, also what an isolate hid by name.
      const shown = new Set(e.decls);
      for (const d of e.decls) if (s.decls[d]?.kind === "physical_group") for (const el of colouredBy(s, d)) shown.add(el);
      return { ...s, visibility: { ...s.visibility, hidden: s.visibility.hidden.filter((d) => !shown.has(d)) } };
    }
    case "isolate": {
      const allGroups = e.decls.length > 0 && e.decls.every((d) => s.decls[d]?.kind === "physical_group");
      if (allGroups) return { ...s, visibility: { ...s.visibility, hidden: hiddenByIsolate(s, e.decls) } };
      const keepElems = new Set<DeclPath>();
      for (const d of e.decls) {
        for (const el of elementsOfDecl(s, d)) keepElems.add(el);
      }
      const allElems = s.mesh ? s.mesh.elements : Object.values(s.decls).filter((d) => d.kind === "element").map((d) => d.path);
      return { ...s, visibility: { ...s.visibility, hidden: allElems.filter((p) => !keepElems.has(p)) } };
    }
    case "showAll":
      return { ...s, visibility: { ...s.visibility, hidden: [] } };
    case "setEdges":
      return { ...s, visibility: { ...s.visibility, edges: e.on } };
    case "setOpacity":
      if (!Number.isFinite(e.value)) throw new RangeError(`setOpacity: ${e.value} is not a number`);
      return { ...s, visibility: { ...s.visibility, opacity: Math.min(1, Math.max(0, e.value)) } };
    case "setColourBy":
      if (e.by !== "group" && e.by !== "role" && e.by !== "contour") throw new RangeError(`setColourBy: ${JSON.stringify(e.by)}`);
      return s.visibility.colourBy === e.by ? s : withContourPick({ ...s, visibility: { ...s.visibility, colourBy: e.by } });
    case "toggleExtrudeFrames": {
      const next = e.on !== undefined ? Boolean(e.on) : !s.visibility.extrudeFrames;
      return s.visibility.extrudeFrames === next ? s : { ...s, visibility: { ...s.visibility, extrudeFrames: next } };
    }
    case "toggleShowOffsets": {
      const next = e.on !== undefined ? Boolean(e.on) : !s.visibility.showOffsets;
      return s.visibility.showOffsets === next ? s : { ...s, visibility: { ...s.visibility, showOffsets: next } };
    }
    case "setNodes": {
      const nodes = markersOn(s.nodes, e.on);
      return nodes === s.nodes ? s : { ...s, nodes };
    }
    case "setNodeSize": {
      const nodes = markerSize(s.nodes, e.size, e.auto);
      return nodes === s.nodes ? s : { ...s, nodes };
    }
    case "setGaussPoints": {
      const gaussPoints = markersOn(s.gaussPoints, e.on);
      return gaussPoints === s.gaussPoints ? s : { ...s, gaussPoints };
    }
    case "setGaussSize": {
      const gaussPoints = markerSize(s.gaussPoints, e.size, e.auto);
      return gaussPoints === s.gaussPoints ? s : { ...s, gaussPoints };
    }
    case "gaussMeasured": {
      if (!Number.isInteger(e.count) || e.count < 0) throw new RangeError(`gaussMeasured: ${e.count} points`);
      return { ...s, gaussPoints: { ...s.gaussPoints, measured: { stage: e.stage, count: e.count, refused: e.refused, notes: e.notes } } };
    }
    case "setPhase":
      if (e.at.kind === "combination") {
        if (typeof e.at.name !== "string") throw new RangeError(`setPhase: a combination is named by a string; got ${JSON.stringify(e.at)}`);
        const why = combinationProblem(s, e.at.name);
        if (why !== null) throw new Error(`setPhase: User Combination ${JSON.stringify(e.at.name)} cannot be shown: ${why}`);
        // The user file must be read: a pending re-read keeps a combination shown, it does not open one.
        if (s.user?.status !== "ready") throw new Error(`setPhase: User Combination ${JSON.stringify(e.at.name)} cannot be shown: the user file is not read yet`);
      } else if (!s.phase.axis.some((k) => samePhase(k, e.at))) throw new Error(`setPhase: ${JSON.stringify(e.at)} is not on the phase axis`);
      if (e.at.kind === "results") checkStep(s, e.at.stage, e.at.step, "setPhase");
      return withPhase({
        ...s,
        phase: { ...s.phase, at: e.at },
        ...(e.at.kind !== "results" ? { lineDiagram: { ...s.lineDiagram, notice: null } } : {}),
      });
    case "setResultStep": {
      if (!s.phase.axis.some((k) => k.kind === "results")) throw new Error("setResultStep: the phase axis has no results");
      const at = s.phase.at;
      if (at?.kind !== "results") throw new Error("setResultStep: the phase shown is not a results stage (setPhase to one first)");
      checkStep(s, at.stage, e.step, "setResultStep");
      if (at.step === e.step) return s;
      return withPhase({ ...s, phase: { ...s.phase, at: { kind: "results", stage: at.stage, step: e.step } } });
    }
    case "setReference": {
      if (e.at === null) return s.reference === null ? s : { ...s, reference: null };
      if (!s.phase.axis.some((k) => k.kind === "results" && k.stage === e.at!.stage)) throw new Error(`setReference: results stage ${JSON.stringify(e.at.stage)} is not on the phase axis`);
      checkStep(s, e.at.stage, e.at.step, "setReference");
      const stageId = s.results!.stages[e.at.stage]!.id;
      const r = s.reference;
      if (r && r.stage === e.at.stage && r.step === e.at.step && r.stageId === stageId) return s;
      return { ...s, reference: { stage: e.at.stage, stageId, step: e.at.step } };
    }
    case "resultsLoaded": {
      const prev = s.artifacts.results;
      if (!prev || prev.path !== e.info.path) throw new Error(`resultsLoaded: ${e.info.path} is not the open results artifact`);
      const info: ArtifactInfo = {
        ...prev,
        status: "ready",
        reading: false,
        error: null,
        sizeBytes: e.sizeBytes,
        readMs: e.readMs,
        zones: { results: { status: "ready", version: e.info.version } },
        warnings: [...e.warnings, ...(e.info.partial ? [`${e.info.path.split(/[\\/]/).pop()}: ${e.info.partial}; it is read as it stands`] : [])],
      };
      // A re-read keeps the results position only while that index still
      // names the same stage (its id and program name; W4d #2843: a display
      // rename re-stamped onto the file is a label, not another stage);
      // otherwise the phase leaves it.
      const at = s.phase.at;
      const old = at?.kind === "results" ? s.results?.stages[at.stage] : undefined;
      const now = at?.kind === "results" ? e.info.stages[at.stage] : undefined;
      const keep = !old || (now !== undefined && now.id === old.id && now.programName === old.programName);
      const declaredUnits = s.units ?? e.info.units ?? null;
      const rereadResults = prev.status === "ready";
      const firstLineStage = e.info.stages.find((st) => (st.lineStations?.length ?? 0) > 0);
      const curComp = s.lineDiagram.component;
      const validOnAny =
        curComp !== null && e.info.stages.some((st) => st.lineStations?.includes(curComp));
      // Mixed continuum + beam stages (`gauss.length > 0`, e.g. 3-D floor slabs
      // on horizontal girders with `vecxz = +Z`, #2142) carry vertical gravity
      // bending in `My` (bending about local y in the XZ plane) rather than
      // weak-axis `Mz`, so initial load prefers `My` when both are recorded.
      const preferSlabMy =
        (firstLineStage?.gauss.length ?? 0) > 0 &&
        Boolean(firstLineStage?.lineStations?.includes("My")) &&
        Boolean(firstLineStage?.lineStations?.includes("Mz"));
      const nextLineComp = validOnAny
        ? curComp
        : preferSlabMy
          ? "My"
          : defaultLineDiagramComponent(firstLineStage?.lineStations);
      const fileName = e.info.path.split(/[\\/]/).pop() ?? e.info.path;
      const lineSwitchNotice =
        curComp !== null && nextLineComp !== curComp
          ? nextLineComp !== null
            ? `${fileName} has no ${curComp} line stations; switched to ${nextLineComp}.`
            : `${fileName} has no ${curComp} line stations; the line-diagram pick was cleared.`
          : null;
      // V4c1: a re-read invalidates the measured ranges (the same path, other
      // data); a pick the re-read stage no longer has is cleared, with a notice.
      const next = withPhase(
        {
          ...s,
          artifacts: { ...s.artifacts, results: info },
          results: e.info,
          // #3412: a failed step read was of the file replaced; the step is asked again.
          resultStep: s.resultStep?.status === "failed" ? null : s.resultStep,
          phase: keep ? s.phase : { ...s.phase, at: null },
          // V4c2a: the element join is checked again on the re-read's rows.
          contour: syncContourUnits(
            { ...s.contour, stepRange: null, scan: null, join: null, reads: s.contour.reads + 1 },
            declaredUnits,
            rereadResults || s.artifacts.model?.status === "ready",
          ),
          lineDiagram: {
            ...s.lineDiagram,
            component: nextLineComp,
            flipSign: nextLineComp === curComp ? s.lineDiagram.flipSign : null,
            stepRange: null,
            scan: null,
            notice: lineSwitchNotice,
            drawnBeams: [],
            chains: [],
            hover: null,
          },
        },
        lineSwitchNotice !== null,
      );
      const c = next.contour;
      // VU16: a user result is the user file's, not the results'; a re-read of the results keeps it.
      if (c.field === null || c.component === null || c.source === "user") return next;
      const field = c.field, component = c.component;
      const stage = shownStage(next);
      const has = stage ? hasPick(stage, c.source, field, component) : e.info.stages.some((st) => hasPick(st, c.source, field, component));
      if (has) return next;
      const notice =
        `The re-read ${e.info.path.split(/[\\/]/).pop()} has no ${field} ${componentName(component)}` +
        `${stage ? ` in stage ${stage.name || stage.id}` : ""}: the contour pick was cleared.`;
      return { ...next, contour: { ...c, field: null, component: null, notice } };
    }
    case "setContourField": {
      const source = e.source ?? "nodal";
      if (source !== "nodal" && source !== "element" && source !== "user") throw new RangeError(`setContourField: source ${JSON.stringify(source)}`);
      const at = s.phase.at;
      if (source === "user") {
        // VU16: a state-free ON_NODES user result the set's .user.h5 lists, and one of its columns. A stale one is
        // picked, and the contour refuses it with A6's reason (selectors `userResultContour`).
        if (at?.kind === "combination") throw new RangeError(`setContourField: User Combination ${JSON.stringify(at.name)} is shown; a user result is not drawn over it`);
        const p = userResultPickOf(s, e.field);
        if (!p.ok) throw new RangeError(`setContourField: ${p.reason}`);
        if (!p.entry.components.includes(e.component)) {
          throw new RangeError(`setContourField: user result ${JSON.stringify(e.field)} has no component ${JSON.stringify(e.component)}; its components are ${p.entry.components.join(", ")}`);
        }
        const c = s.contour;
        if (c.source === source && c.field === e.field && c.component === e.component && c.notice === null) return s;
        return { ...s, contour: { ...c, source, field: e.field, component: e.component, join: null, notice: null } };
      }
      if (at?.kind === "combination") {
        // VU7b-2: what the combination offers: one nodal component of the cases it reaches.
        const f = combinationFieldsOf(s, at.name);
        if (!f.ok) throw new RangeError(`setContourField: User Combination ${JSON.stringify(at.name)} offers no field: ${f.reason}`);
        if (source !== "nodal" || !f.fields.some((x) => x.name === e.field && x.components.some((y) => y.key === e.component))) {
          throw new RangeError(`setContourField: ${e.field} / ${e.component} is not a ${source} component User Combination ${JSON.stringify(at.name)} offers`);
        }
        const c = s.contour;
        if (c.source === source && c.field === e.field && c.component === e.component && c.notice === null) return s;
        return { ...s, contour: { ...c, source, field: e.field, component: e.component, join: null, notice: null } };
      }
      const stage = shownStage(s);
      const ok = stage ? hasPick(stage, source, e.field, e.component) : (s.results?.stages ?? []).some((st) => hasPick(st, source, e.field, e.component));
      if (!ok) throw new RangeError(`setContourField: ${e.field} / ${e.component} is not a ${source} field component of ${stage ? `stage ${stage.id}` : "the results"}`);
      const c = s.contour;
      if (c.source === source && c.field === e.field && c.component === e.component && c.notice === null) return s;
      // Another field is joined to the mesh again (its groups can differ).
      const join = c.source === source && c.field === e.field ? c.join : null;
      return { ...s, contour: { ...c, source, field: e.field, component: e.component, join, notice: null } };
    }
    case "setContourGauss":
      if (e.mode !== "cell" && e.mode !== "cell_averaged" && e.mode !== "node" && e.mode !== "node_discrete") throw new RangeError(`setContourGauss: ${JSON.stringify(e.mode)}`);
      return s.contour.gauss === e.mode ? s : { ...s, contour: { ...s.contour, gauss: e.mode } };
    case "contourElementJoin":
      // Only for the field, file read and mesh shown: a late verdict for another is dropped.
      if (elementJoinKey(s) !== e.verdict.key) return s;
      return { ...s, contour: { ...s.contour, join: e.verdict } };
    case "setContourRange": {
      if (e.range !== "history" && e.range !== "step" && e.range !== "fixed") throw new RangeError(`setContourRange: ${JSON.stringify(e.range)}`);
      let fixed = s.contour.fixed;
      if (e.range === "fixed") {
        fixed = e.fixed ?? s.contour.fixed;
        if (!fixed || !Number.isFinite(fixed.min) || !Number.isFinite(fixed.max) || !(fixed.min < fixed.max)) {
          throw new RangeError(`setContourRange: a fixed range needs a finite min below a finite max; got ${JSON.stringify(fixed)}`);
        }
      }
      return { ...s, contour: { ...s.contour, range: e.range, fixed } };
    }
    case "setContourCmap":
      if (!isContourCmap(e.cmap)) throw new RangeError(`setContourCmap: ${JSON.stringify(e.cmap)}`);
      return s.contour.cmap === e.cmap ? s : { ...s, contour: { ...s.contour, cmap: e.cmap } };
    case "setContourLevels":
      if (!isLevels(e.levels)) throw new RangeError(`setContourLevels: ${JSON.stringify(e.levels)} is not 0 or 2..${MAX_LEVELS}`);
      return s.contour.levels === e.levels ? s : { ...s, contour: { ...s.contour, levels: e.levels } };
    case "setContourUnits": {
      const hasSource = e.source !== undefined || e.sourceUnits !== undefined;
      const rawSource = e.source !== undefined ? e.source : e.sourceUnits;
      if (rawSource !== undefined && rawSource !== null && !UNIT_SYSTEM_IDS.includes(rawSource)) {
        throw new RangeError(`setContourUnits: source ${JSON.stringify(rawSource)}`);
      }
      const targetUnits = e.target ?? e.targetUnits ?? s.contour.targetUnits;
      if (targetUnits !== "as_stored" && !UNIT_SYSTEM_IDS.includes(targetUnits)) {
        throw new RangeError(`setContourUnits: target ${JSON.stringify(targetUnits)}`);
      }
      const sourceUnits = s.contour.declaredUnits ?? (hasSource ? (rawSource ?? null) : s.contour.sourceUnits);
      if (s.contour.sourceUnits === sourceUnits && s.contour.targetUnits === targetUnits) return s;
      return { ...s, contour: { ...s.contour, sourceUnits, targetUnits } };
    }
    case "contourStepRange": {
      // Only the step and component on screen: a late answer for another is dropped.
      if (contourKeysOf(s)?.step !== e.key) return s;
      // VR5-j8: a measure that threw is a failure for its key, with no range.
      const error: unknown = e.error ?? null;
      if (error !== null && typeof error !== "string") throw new RangeError(`contourStepRange: error ${JSON.stringify(error)}`);
      const stepRange = error === null ? { key: e.key, min: e.min, max: e.max, error } : { key: e.key, min: null, max: null, error: error || "unknown error" };
      return { ...s, contour: { ...s.contour, stepRange } };
    }
    case "contourScan":
      // ADR 0145 S9d: null takes a scan that no one wants any more out of the slot.
      if (e.scan === null) return s.contour.scan === null ? s : { ...s, contour: { ...s.contour, scan: null } };
      if (contourKeysOf(s)?.scan !== e.scan.key) return s;
      return { ...s, contour: { ...s.contour, scan: e.scan } };
    case "setDeform": {
      const on: unknown = e.on;
      if (typeof on !== "boolean") throw new RangeError(`setDeform: ${JSON.stringify(on)}`);
      return s.deform.on === on ? s : { ...s, deform: { ...s.deform, on } };
    }
    case "setDeformScale":
      if (typeof e.scale !== "number" || !Number.isFinite(e.scale) || e.scale <= 0) {
        throw new RangeError(`setDeformScale: the scale must be a finite number above 0; got ${JSON.stringify(e.scale)}`);
      }
      return s.deform.scale === e.scale ? s : { ...s, deform: { ...s.deform, scale: e.scale } };
    case "setReferenceGhost": {
      const on: unknown = e.on;
      if (typeof on !== "boolean") throw new RangeError(`setReferenceGhost: ${JSON.stringify(on)}`);
      return s.deform.ghost === on ? s : { ...s, deform: { ...s.deform, ghost: on } };
    }
    case "deformMeasured": {
      // A count for anything but what is shown now (another step, a re-read, another hidden set) is stale.
      const d = deformOf(s);
      if (!d.ok || d.draw.keys.count !== e.key) return s;
      if (!Number.isInteger(e.drawn) || !Number.isInteger(e.missing) || e.missing < 0 || e.missing > e.drawn) {
        throw new RangeError(`deformMeasured: ${e.missing} missing of ${e.drawn} drawn nodes`);
      }
      if (e.error !== undefined && (typeof e.error !== "string" || e.drawn !== 0 || e.missing !== 0)) {
        throw new RangeError(`deformMeasured: a failed displacement counts no nodes and says why; got ${JSON.stringify(e)}`);
      }
      return { ...s, deform: { ...s.deform, measured: { key: e.key, drawn: e.drawn, missing: e.missing, ...(e.error !== undefined ? { error: e.error } : {}) } } };
    }
    case "resultStep": {
      // A status for a step that is no longer shown is dropped (the effects
      // also drop replies that are not their latest request).
      const at = s.phase.at;
      if (at?.kind !== "results" || at.stage !== e.status.stage || at.step !== e.status.step) return s;
      return { ...s, resultStep: e.status };
    }
    case "inspectorPin":
      if (!(e.decl in s.decls)) throw new Error(`inspectorPin: ${e.decl} is not a declaration of the loaded model`);
      if (s.inspector.pinned.includes(e.decl)) return s;
      return { ...s, inspector: { pinned: [...s.inspector.pinned, e.decl] } };
    case "inspectorUnpin":
      return { ...s, inspector: { pinned: s.inspector.pinned.filter((d) => d !== e.decl) } };
    case "requestSource": {
      // A declaration, or a /provenance record the app has no declaration
      // for (a synthesised series or pattern, from the sources listing).
      if (!(e.decl in s.decls) && !s.provenance.some((p) => p.key === e.decl)) {
        throw new Error(`requestSource: ${e.decl} is not a declaration or a /provenance record of the loaded model`);
      }
      const seq = s.source.seq + 1;
      return { ...s, source: { seq, request: { decl: e.decl, seq }, last: null } };
    }
    case "sourceResult":
      return { ...s, source: { ...s.source, last: { decl: e.decl, ok: e.ok, reason: e.reason } } };
    case "frameSelection":
      if (!s.mesh) return s;
      return { ...s, view: { frameSeq: s.view.frameSeq + 1 } };
    case "setCamera":
    case "cameraMoved": {
      // ADR 0134 D5 / ADR 0142 D5: standalone particles or AEM blocks are drawn scenes to frame too.
      const particles = s.particles?.status === "ready" && s.particles.on && s.particles.stages.length > 0;
      const aem = s.aem?.status === "ready" && s.aem.on && s.aem.stages.length > 0;
      const camera = reduceCamera(s.camera, e, { drawn: s.mesh !== null || s.geometry !== null || particles || aem, nothingSelected: () => selectedElementsOf(s).length === 0 });
      return camera === s.camera ? s : { ...s, camera };
    }
    case "setTheme":
      if (!(THEME_MODES as readonly string[]).includes(e.theme)) throw new RangeError(`setTheme: ${JSON.stringify(e.theme)} is not a theme (${THEME_MODES.join(", ")})`);
      return s.theme === e.theme ? s : { ...s, theme: e.theme };
    case "selectStage": {
      if (e.index === null) return s.stage === null ? s : { ...s, stage: null };
      const n = stageCount(s.sequence);
      if (!Number.isInteger(e.index) || e.index < 0 || e.index >= n) {
        throw new RangeError(`selectStage: ${JSON.stringify(e.index)} is not a /sequence/stages row (the loaded model has ${n})`);
      }
      return s.stage === e.index ? s : { ...s, stage: e.index };
    }
    case "addClipPlane":
    case "removeClipPlane":
    case "setClipActive":
    case "setClipFlipped":
    case "setClipOffset":
    case "setClipNormal":
    case "setApplyCuts":
    case "setClipPose":
    case "setShowGizmos":
    case "setClipGizmo":
    case "setCutFace": {
      // V4e1: planes are world-space; a new one passes through the reference (undeformed) mesh centre.
      const clip = reduceClip(s.clip, e, s.mesh?.center ?? [0, 0, 0]);
      return clip === s.clip ? s : { ...s, clip };
    }
    case "chooseBuildingView":
    case "clearBuildingView":
    case "setBuildingDepth":
    case "setBuildingOffset":
    case "setBuildingOtherSide":
    case "setShowGrid": {
      // ADR 0143 S3: the Building card's view; the model's diagonal sizes a slab with no neighbour (Amendment 2).
      const clip = reduceBuildingView(s.clip, e, s.building, s.mesh ? 2 * s.mesh.radius : null);
      return clip === s.clip ? s : { ...s, clip };
    }
    case "setLineDiagram":
    case "setLineDiagramComponent":
    case "setLineDiagramScale":
    case "setLineDiagramPlane":
    case "setLineDiagramCmap":
    case "setLineDiagramFill":
    case "setLineDiagramFlipSign":
    case "setLineDiagramRange":
    case "lineDiagramStepRange":
    case "lineDiagramScan": {
      const lineDiagram = reduceLineDiagram(s.lineDiagram, e, { stage: () => shownStage(s), keys: () => lineDiagramKeysOf(s) });
      if (lineDiagram === s.lineDiagram) return s;
      const t = { ...s, lineDiagram };
      // Turned on, it picks a component for the stage shown; a new scale, sign or drawn set re-derives the chains and the hover.
      if (e.type === "setLineDiagram") return syncLineDiagramDerived(withLineDiagramPick(t));
      return e.type === "setLineDiagramScale" || e.type === "setLineDiagramFlipSign" || e.type === "lineDiagramStepRange" ? syncLineDiagramDerived(t) : t;
    }
    case "setSupports":
    case "setPrincipal":
    case "setCracks":
    case "setReactions":
    case "setSprings":
    case "setHinges":
    case "setVectors":
    case "setLoads": {
      const cur = { supports: s.supports, principal: s.principal, cracks: s.cracks, reactions: s.reactions, springs: s.springs, hinges: s.hinges, vectors: s.vectors, loads: s.loads };
      const next = reduceOverlays(cur, e);
      return next === cur ? s : { ...s, ...next };
    }
    case "openWindow":
    case "closeWindow":
    case "openSpotlight":
    case "closeSpotlight":
    case "setSpotlightMode":
    case "setSpotlightQuery":
    case "addSpotlightClause":
    case "removeSpotlightClause":
    case "clearSpotlightClauses":
    case "setSearchText":
    case "addSearchClause":
    case "removeSearchClause":
    case "clearSearch":
    case "setMaterialsFilter":
    case "showMoreMaterials": {
      const cur = { windows: s.windows, spotlight: s.spotlight, search: s.search };
      const next = reduceWindows(cur, e);
      return next === cur ? s : { ...s, ...next };
    }
    case "materialTestRequested":
    case "materialTestFinished":
    case "materialTestCleared":
    case "materialTestRemoved":
    case "materialTestSaveRequested":
    case "materialTestSaved":
    case "materialTestFormSet": {
      const materialTest = reduceMaterialTest(s, e);
      return materialTest === s.materialTest ? s : { ...s, materialTest };
    }
    case "offerReceived":
    case "offerAssessed":
    case "applyOffer":
    case "backOffer":
    case "offerApplied":
    case "offerRefused":
    case "offerBackDone": {
      // INV-5: an offer event touches the offers and nothing else of the state.
      const offers = reduceOffers(s.offers, e);
      return offers === s.offers ? s : { ...s, offers };
    }
    case "userOpened":
    case "userRead":
    case "userClosed":
    case "combinationRead":
    case "userResultRead": {
      const cur = { user: s.user, combination: s.combination, userResult: s.userResult };
      const next = reduceUser(cur, e, { combinationKey: () => combinationRequestOf(s)?.key, userResultKey: () => userResultRequestOf(s)?.key });
      if (next === cur) return s;
      const t = { ...s, ...next };
      // VU7b-2: another user file state leaves a User Combination shown that the file no longer lists (withPhase); off a combination the phase is not touched.
      const fileChanged = e.type === "userOpened" || e.type === "userRead" || e.type === "userClosed";
      return fileChanged && s.phase.at?.kind === "combination" ? withPhase(t) : t;
    }
    case "particleSetNamed":
      return s.particleSet === e.path ? s : { ...s, particleSet: e.path };
    case "particlesOpened":
    case "particlesLoaded":
    case "particlesFailed":
    case "particlesClosed":
    case "setParticleStage":
    case "setParticleOutput":
    case "setParticleColour":
    case "setParticleGrid":
    case "setParticlesOn":
    case "particleFrame":
    case "setParticleByBody":
    case "setParticleBodyShown":
    case "pickParticles":
    case "setParticleHistory":
    case "setParticleHistoryRelative":
    case "particlePick":
    case "particleHistory": {
      const particles = reduceParticles(s.particles, e);
      if (particles === s.particles) return s;
      // The header's Native units: the model's, else the results', else the particle stage's UNIT_SYSTEM (ADR 0134 D5).
      const declared = s.units ?? s.results?.units ?? particleSystemOf(particles);
      const contour = declared === s.contour.declaredUnits ? s.contour : syncContourUnits(s.contour, declared, true);
      return { ...s, particles, contour };
    }
    case "aemOpened":
    case "aemLoaded":
    case "aemFailed":
    case "aemClosed":
    case "setAemStage":
    case "setAemOutput":
    case "setAemColour":
    case "setAemOn":
    case "aemFrame": {
      const wasInitialized = s.aem?.initialized === true;
      const aem = reduceAem(s.aem, e);
      if (aem === s.aem) return s;
      // On the first load of a new standalone AEM path (never on same-path re-reads / live tails),
      // enable deformed motion at true scale (1.0) and show interface cracks when present.
      if (e.type === "aemLoaded" && !wasInitialized && aem && aem.stages.length > 0 && s.mesh === null) {
        const st0 = aem.stages[aem.stage];
        const deform = s.deform.on && s.deform.scale === 1 ? s.deform : { ...s.deform, on: true, scale: 1 };
        const cracks = st0?.hasInterfaces && !s.cracks.on ? { ...s.cracks, on: true } : s.cracks;
        return { ...s, aem, deform, cracks };
      }
      return { ...s, aem };
    }
    case "variantsRead":
    case "variantSwitch":
    case "variantSwitched":
    case "variantCompare":
    case "compareOpened":
    case "setDifference":
    case "differenceRead":
    case "compareModelRead":
    case "compareUserRead":
    case "showCompareUser":
    case "compareUserResultRead": {
      const differenceKey = () => {
        const p = differencePlanOf(s);
        return p !== null && p.ok ? p.key : null;
      };
      const variants = reduceVariants(s.variants, e, { differenceKey, compareUserKey: () => compareUserRequestOf(s)?.key ?? null });
      return variants === s.variants ? s : { ...s, variants };
    }
    case "workspaceReading":
    case "workspaceRead":
    case "workspaceSave":
    case "workspaceSaved":
    case "workspacePreview":
    case "dismissWorkspaceAside": {
      // VU9a: a workspace event touches the workspace slice and nothing else.
      const workspace = reduceWorkspace(s.workspace, e);
      return workspace === s.workspace ? s : { ...s, workspace };
    }
    default: {
      const unknown: never = e;
      throw new Error(`reduce: unknown event ${JSON.stringify(unknown)}`);
    }
  }
}
